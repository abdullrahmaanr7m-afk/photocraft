//! Generative tools for this fork: a contextual task bar on an active selection with a prompt, **Generate** (fill the
//! selection from the prompt and its surroundings), **Remove** (fill it from the surroundings only) and the variations
//! of the last result, plus **Generative Expand** from the Crop tool's bar, which fills the canvas a crop added.
//!
//! The pictures come from image servers on the local network (configurable in the bar's settings): an
//! inpaint/outpaint server for Generate and Expand, and a LaMa server for Remove. A request runs on a worker thread;
//! the bar shows progress and keeps the canvas usable meanwhile. A result becomes a new pixel layer above the active
//! one, masked to the selection, so the original pixels are never touched. Desktop only.
//!
//! Like the other task bars it can be dragged by its grip and pinned (⋯ › Pin bar position); a pinned bar keeps its
//! place, top left of the canvas for instance, for every contextual task bar.

use std::sync::{Mutex, OnceLock, mpsc};
use std::time::Duration;

use base64::Engine as _;
use craft::behavior::kurbo::Point;
use craft::ui::buttons::Button;
use craft::ui::canvas_controls::TaskBar;
use craft::ui::contract::{Bind, Show as _};
use craft::ui::runtime::env::Label;
use craft::ui::text::TextField;
use photocraft_doc::{Layer, LayerId, LayerMask};
use photocraft_engine::EngineError;
use photocraft_geom::Rect;
use photocraft_raster::Surface;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::state::{TaskBarContext, Tool};

/// Where the servers are and how many variations to ask for. Saved in the user's home folder.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
struct Settings {
    /// The inpaint/outpaint server (`/inpaint`, `/outpaint`).
    generate_url: String,
    /// The LaMa server for Remove (IOPaint's `/api/v1/inpaint`).
    remove_url: String,
    /// Variations per request.
    count: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self { generate_url: "http://192.168.1.13:8082".into(), remove_url: "http://192.168.1.13:8080".into(), count: 3 }
    }
}

fn settings_path() -> Option<std::path::PathBuf> {
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
    Some(std::path::PathBuf::from(home).join(".photocraft-generative.json"))
}

fn load_settings() -> Settings {
    settings_path().and_then(|p| std::fs::read_to_string(p).ok()).and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
}

fn save_settings(s: &Settings) {
    if let (Some(path), Ok(text)) = (settings_path(), serde_json::to_string_pretty(s)) {
        let _ = std::fs::write(path, text);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Generate,
    Remove,
    Expand,
}

impl Kind {
    fn layer_name(self) -> &'static str {
        match self {
            Kind::Generate => "Generated",
            Kind::Remove => "Removed",
            Kind::Expand => "Expanded",
        }
    }
}

/// What a request is for: where its pictures go when they come back.
#[derive(Clone)]
struct Plan {
    kind: Kind,
    doc: u64,
    /// Document pixels the returned pictures cover.
    rect: Rect,
    /// The new layer's mask (the selection), if any.
    mask: Option<Surface>,
    /// What was sent, to send again for more variations.
    request: Request,
}

#[derive(Clone)]
struct Request {
    url: String,
    body: Value,
    /// The server answers with the picture's bytes, not JSON (IOPaint).
    raw: bool,
}

struct Job {
    rx: mpsc::Receiver<Result<Vec<Vec<u8>>, String>>,
    plan: Plan,
    /// The variations go to this layer instead of a new one.
    into_layer: Option<u64>,
}

/// The variations of the last result and the layer showing one of them.
struct Variants {
    plan: Plan,
    layer: u64,
    /// RGBA8, each `plan.rect` sized.
    images: Vec<Vec<u8>>,
    current: usize,
}

#[derive(Default)]
struct Gen {
    prompt: String,
    settings: Option<Settings>,
    settings_open: bool,
    job: Option<Job>,
    variants: Option<Variants>,
    error: Option<String>,
    /// The Crop bar asked for Generative Expand this frame.
    expand_asked: bool,
}

fn state() -> std::sync::MutexGuard<'static, Gen> {
    static STATE: OnceLock<Mutex<Gen>> = OnceLock::new();
    let m = STATE.get_or_init(|| Mutex::new(Gen::default()));
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn settings(g: &mut Gen) -> Settings {
    g.settings.get_or_insert_with(load_settings).clone()
}

fn label(s: &str) -> Label {
    Label::from(s.to_owned())
}

// ---------------------------------------------------------------- pictures

fn png_encode(width: u32, height: u32, data: &[u8], gray: bool) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, width, height);
        enc.set_color(if gray { png::ColorType::Grayscale } else { png::ColorType::Rgba });
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().map_err(|e| e.to_string())?;
        w.write_image_data(data).map_err(|e| e.to_string())?;
    }
    Ok(out)
}

/// Any 8-bit (or 16-bit, stripped) PNG as RGBA8 with its size.
fn png_decode(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let mut dec = png::Decoder::new(std::io::Cursor::new(bytes));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = dec.read_info().map_err(|e| format!("the server's picture is not a PNG: {e}"))?;
    let mut buf = vec![0; reader.output_buffer_size().ok_or("the server's picture is too large")?];
    let info = reader.next_frame(&mut buf).map_err(|e| e.to_string())?;
    let (w, h) = (info.width, info.height);
    let n = (w * h) as usize;
    let src = &buf[..info.buffer_size()];
    let mut rgba = Vec::with_capacity(n * 4);
    match info.color_type {
        png::ColorType::Rgba => rgba.extend_from_slice(&src[..n * 4]),
        png::ColorType::Rgb => src.chunks_exact(3).take(n).for_each(|p| rgba.extend_from_slice(&[p[0], p[1], p[2], 255])),
        png::ColorType::GrayscaleAlpha => src.chunks_exact(2).take(n).for_each(|p| rgba.extend_from_slice(&[p[0], p[0], p[0], p[1]])),
        png::ColorType::Grayscale => src.iter().take(n).for_each(|v| rgba.extend_from_slice(&[*v, *v, *v, 255])),
        png::ColorType::Indexed => return Err("unexpected indexed PNG".into()),
    }
    Ok((w, h, rgba))
}

fn b64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// The visible picture of the active document over `rect`, as a PNG.
fn composite_png(doc: &photocraft_doc::Document, rect: Rect) -> Result<Vec<u8>, String> {
    let img = photocraft_compose::render(doc, rect).to_rgba8();
    png_encode(img.width, img.height, &img.pixels, false)
}

/// The selection over `rect` as a black and white PNG (white: inside).
fn mask_png(sel: &Surface, rect: Rect) -> Result<Vec<u8>, String> {
    let n = sel.channels().max(1);
    let data = sel.read_region(rect);
    let gray: Vec<u8> = data.chunks(n).map(|p| if p[0] > 0.5 { 255 } else { 0 }).collect();
    png_encode(rect.width(), rect.height(), &gray, true)
}

// ---------------------------------------------------------------- requests

fn post(req: &Request) -> Result<Vec<Vec<u8>>, String> {
    let config = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(900))).http_status_as_error(false).build();
    let agent = ureq::Agent::new_with_config(config);
    let mut resp = agent
        .post(&req.url)
        .header("Content-Type", "application/json")
        .send(req.body.to_string())
        .map_err(|e| format!("Could not reach the image server at {} ({e}). Is it running?", req.url))?;
    let status = resp.status().as_u16();
    let bytes = resp.body_mut().with_config().limit(512 * 1024 * 1024).read_to_vec().map_err(|e| e.to_string())?;
    if status != 200 {
        let msg = serde_json::from_slice::<Value>(&bytes)
            .ok()
            .and_then(|v| v.get("error").and_then(Value::as_str).map(str::to_owned))
            .unwrap_or_else(|| String::from_utf8_lossy(&bytes).chars().take(300).collect());
        return Err(format!("The image server answered {status}: {msg}"));
    }
    if req.raw {
        return Ok(vec![bytes]);
    }
    let v: Value = serde_json::from_slice(&bytes).map_err(|e| format!("bad answer from the image server: {e}"))?;
    let images = v.get("images").and_then(Value::as_array).ok_or("the image server sent no images")?;
    images
        .iter()
        .map(|s| {
            let s = s.as_str().unwrap_or_default();
            let s = s.split_once(',').map_or(s, |(_, b)| b);
            base64::engine::general_purpose::STANDARD.decode(s).map_err(|e| e.to_string())
        })
        .collect()
}

fn start(g: &mut Gen, ctx: &egui::Context, plan: Plan, into_layer: Option<u64>) {
    let (tx, rx) = mpsc::channel();
    let req = plan.request.clone();
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let _ = tx.send(post(&req));
        ctx.request_repaint();
    });
    g.error = None;
    g.job = Some(Job { rx, plan, into_layer });
}

/// Starts Generate or Remove on the active document's selection.
fn start_on_selection(app: &PhotocraftApp, g: &mut Gen, ctx: &egui::Context, kind: Kind) -> Result<(), String> {
    let st = app.session.active().ok_or("no document open")?;
    let doc = &st.doc;
    if doc.mode != photocraft_color::ColorMode::Rgb {
        return Err("Generate works on RGB documents".into());
    }
    let sel = doc.selection.clone().ok_or("make a selection first")?;
    let b = sel.content_bounds().intersect(&doc.bounds());
    if b.is_empty() {
        return Err("the selection is empty".into());
    }
    // Some surroundings for context, as much again as the selection, at least 64 px.
    let pad = (b.width().max(b.height()) / 2).max(64) as i32;
    let rect = b.inflate(pad).intersect(&doc.bounds());
    let image = b64(&composite_png(doc, rect)?);
    let mask = b64(&mask_png(&sel, rect)?);
    let s = settings(g);
    let request = match kind {
        Kind::Remove => Request {
            url: format!("{}/api/v1/inpaint", s.remove_url.trim_end_matches('/')),
            body: json!({"image": format!("data:image/png;base64,{image}"), "mask": format!("data:image/png;base64,{mask}")}),
            raw: true,
        },
        _ => Request {
            url: format!("{}/inpaint", s.generate_url.trim_end_matches('/')),
            body: json!({"image": image, "mask": mask, "prompt": g.prompt.trim(), "count": s.count.clamp(1, 4)}),
            raw: false,
        },
    };
    let plan = Plan { kind, doc: doc.id.0, rect, mask: Some(sel), request };
    start(g, ctx, plan, None);
    Ok(())
}

// ---------------------------------------------------------------- results

/// Writes one RGBA8 picture into `layer`'s pixels over `rect`, in the surface's own channels.
fn write_rgba(surface: &mut Surface, rect: Rect, rgba: &[u8]) {
    let n = surface.channels();
    let mut data = Vec::with_capacity(rgba.len() / 4 * n);
    for p in rgba.chunks_exact(4) {
        let [r, g, b, a] = [p[0], p[1], p[2], p[3]].map(|v| f32::from(v) / 255.0);
        match n {
            4 => data.extend_from_slice(&[r, g, b, a]),
            3 => data.extend_from_slice(&[r, g, b]),
            2 => data.extend_from_slice(&[0.299 * r + 0.587 * g + 0.114 * b, a]),
            _ => data.push(0.299 * r + 0.587 * g + 0.114 * b),
        }
    }
    surface.write_region(rect, &data);
}

/// A new layer above the active one holding `rgba`, masked by the plan's mask. Its id.
fn place(app: &mut PhotocraftApp, plan: &Plan, rgba: &[u8]) -> Result<u64, String> {
    let (doc_id, rect, mask, kind) = (plan.doc, plan.rect, plan.mask.clone(), plan.kind);
    let id = app
        .session
        .edit(kind.layer_name(), |doc, active| {
            if doc.id.0 != doc_id {
                return Err(EngineError::Other("the document changed while generating".into()));
            }
            let mut layer = Layer::raster(kind.layer_name(), doc.pixel_format());
            let surface = layer.surface_mut().ok_or_else(|| EngineError::Other("a new pixel layer has no pixels".into()))?;
            write_rgba(surface, rect, rgba);
            if let Some(sel) = mask {
                let format = sel.format().with_sample(doc.depth);
                let surface = if sel.format() == format { sel } else { sel.try_convert(format).map_err(|e| EngineError::Other(e.to_string()))? };
                layer.mask = Some(LayerMask { surface, ..LayerMask::reveal_all() });
            }
            let id = photocraft_engine::layer_place::insert_new(doc, *active, layer, photocraft_engine::layer_place::Place::Auto);
            *active = Some(id);
            Ok(id)
        })
        .map_err(|e| e.to_string())?;
    Ok(id.0)
}

/// Shows variation `index` in the result layer.
fn show_variant(app: &mut PhotocraftApp, v: &Variants, index: usize) -> Result<(), String> {
    let Some(rgba) = v.images.get(index) else { return Ok(()) };
    let (layer, rect) = (LayerId(v.layer), v.plan.rect);
    app.session
        .edit("Change Variation", |doc, _| {
            let l = doc.layer_mut(layer).ok_or(EngineError::NoLayer(layer))?;
            let surface = l.surface_mut().ok_or_else(|| EngineError::Other("the result layer has no pixels".into()))?;
            write_rgba(surface, rect, rgba);
            Ok(())
        })
        .map_err(|e| e.to_string())
}

/// Takes a finished request's pictures: a new layer, or more variations in the result layer.
fn finish(app: &mut PhotocraftApp, g: &mut Gen) {
    let Some(job) = &g.job else { return };
    let answer = match job.rx.try_recv() {
        Ok(a) => a,
        Err(mpsc::TryRecvError::Empty) => return,
        Err(mpsc::TryRecvError::Disconnected) => Err("the request stopped".into()),
    };
    let Some(job) = g.job.take() else { return };
    let rect = job.plan.rect;
    let decoded: Result<Vec<Vec<u8>>, String> = answer.and_then(|pngs| {
        pngs.iter()
            .map(|p| {
                let (w, h, rgba) = png_decode(p)?;
                if (w, h) != (rect.width(), rect.height()) {
                    return Err(format!("the server sent {w}×{h}, expected {}×{}", rect.width(), rect.height()));
                }
                Ok(rgba)
            })
            .collect()
    });
    let images = match decoded {
        Ok(images) if !images.is_empty() => images,
        Ok(_) => return g.error = Some("the server sent no pictures".into()),
        Err(e) => return g.error = Some(e),
    };
    // More variations for the layer showing the last result.
    if let (Some(layer), Some(v)) = (job.into_layer, g.variants.as_mut())
        && v.layer == layer
    {
        let first_new = v.images.len();
        v.images.extend(images);
        v.current = first_new;
        let v = g.variants.take();
        if let Some(v) = v {
            if let Err(e) = show_variant(app, &v, first_new) {
                g.error = Some(e);
            }
            g.variants = Some(v);
        }
        return;
    }
    match place(app, &job.plan, &images[0]) {
        Ok(layer) => g.variants = Some(Variants { plan: job.plan, layer, images, current: 0 }),
        Err(e) => g.error = Some(e),
    }
}

// ---------------------------------------------------------------- the bar

/// The selection's bounds as the bar's anchor, when the bar can show.
fn anchor(app: &PhotocraftApp) -> Option<(u64, [Point; 4])> {
    if !app.ui.panels.context_task_bar
        || app.ui.tool == Tool::Crop
        || app.ui.transform.is_some()
        || app.transform_preview.is_some()
        || app.dialog_open()
        || crate::canvas::tools::in_gesture(app)
        || crate::shape_task_bar::eligible(app)
    {
        return None;
    }
    let st = app.session.active()?;
    let b = st.doc.selection.as_ref()?.content_bounds().intersect(&st.doc.bounds());
    if b.is_empty() {
        return None;
    }
    let (x0, y0, x1, y1) = (f64::from(b.x0), f64::from(b.y0), f64::from(b.x1), f64::from(b.y1));
    Some((st.doc.id.0, [Point::new(x0, y0), Point::new(x1, y0), Point::new(x1, y1), Point::new(x0, y1)]))
}

/// What the bar's members asked for in one run.
#[derive(Default)]
struct Asked {
    generate: bool,
    remove: bool,
    more: bool,
    step: Option<isize>,
    cancel: bool,
}

/// Shows the generative bar inside `area` (the canvas body's rect), and takes finished requests. Under the selection
/// while there is one; at the canvas's top edge while a request runs or an Expand result is shown without one.
pub fn show(app: &mut PhotocraftApp, ui: &mut egui::Ui, area: egui::Rect) {
    let ctx = ui.ctx().clone();
    let mut g = state();
    finish(app, &mut g);
    if std::mem::take(&mut g.expand_asked)
        && let Err(e) = start_expand(app, &mut g, &ctx)
    {
        g.error = Some(e);
    }
    if let Some(e) = g.error.take() {
        app.ui.status = e;
        app.ui.status_error = true;
    }
    settings_window(&ctx, &mut g);
    let active_doc = app.session.active().map(|st| st.doc.id.0);
    let on_selection = anchor(app);
    let result_shown = g.variants.as_ref().is_some_and(|v| Some(v.plan.doc) == active_doc && v.plan.kind == Kind::Expand);
    if on_selection.is_none() && g.job.is_none() && !result_shown {
        return;
    }
    if !app.ui.panels.context_task_bar || app.dialog_open() {
        return;
    }
    let busy = g.job.as_ref().map(|j| j.plan.kind);
    let mut asked = Asked::default();
    let gen_ref = &mut *g;
    let body = |ui: &mut egui::Ui, asked: &mut Asked, gen_ref: &mut Gen, selection: bool| {
        if let Some(kind) = busy {
            ui.add_sized([20.0, 22.0], egui::Spinner::new());
            let text = match kind {
                Kind::Remove => "Removing…",
                Kind::Expand => "Expanding…",
                Kind::Generate => "Generating…",
            };
            ui.add_sized([96.0, 22.0], egui::Label::new(text).selectable(false));
            if Button::new(label(tl!("Cancel"))).show(ui).clicked() {
                asked.cancel = true;
            }
            return;
        }
        TextField::new(label(tl!("Prompt")), Bind::bound(&mut gen_ref.prompt))
            .placeholder(label(tl!("Describe what to generate (optional)")))
            .width_chars(28)
            .show(ui);
        if selection {
            if Button::new(label(tl!("Generate"))).show(ui).clicked() {
                asked.generate = true;
            }
            if Button::new(label(tl!("Remove"))).show(ui).clicked() {
                asked.remove = true;
            }
        }
        if let Some(v) = &gen_ref.variants {
            if v.images.len() > 1 {
                if Button::new(label("‹")).show(ui).clicked() {
                    asked.step = Some(-1);
                }
                // A fixed size: a plain label would take the bar's whole height.
                ui.add_sized([36.0, 22.0], egui::Label::new(format!("{}/{}", v.current + 1, v.images.len())).selectable(false));
                if Button::new(label("›")).show(ui).clicked() {
                    asked.step = Some(1);
                }
            }
            if v.plan.kind != Kind::Remove && Button::new(label(tl!("More variations"))).show(ui).clicked() {
                asked.more = true;
            }
        }
        if Button::new(label("⚙")).show(ui).clicked() {
            gen_ref.settings_open = !gen_ref.settings_open;
        }
    };
    if let Some((doc, anchor)) = on_selection {
        app.ui.enter_task_bar_context(TaskBarContext::Generate { doc });
        let mut place = app.ui.panels.task_bar;
        let shown = TaskBar::new(label(tl!("Generative Task Bar")), &anchor, Bind::bound(&mut place)).show(ui, area, |ui, cx| {
            body(ui, &mut asked, gen_ref, true);
            cx.more_menu(ui);
        });
        app.ui.panels.task_bar = place;
        if shown.output.hide {
            app.ui.panels.context_task_bar = false;
        }
    } else {
        let _ = TaskBar::at_edge(label(tl!("Generative Task Bar")), craft::behavior::overlay::Align::Start).show(ui, area, |ui, _| {
            body(ui, &mut asked, gen_ref, false);
        });
    }
    if asked.cancel {
        // The worker finishes on its own; its answer is dropped.
        g.job = None;
    }
    let result = if asked.generate {
        start_on_selection(app, &mut g, &ctx, Kind::Generate)
    } else if asked.remove {
        start_on_selection(app, &mut g, &ctx, Kind::Remove)
    } else if asked.more {
        if let Some((mut plan, layer)) = g.variants.as_ref().map(|v| (v.plan.clone(), v.layer)) {
            let seed = web_time::SystemTime::now().duration_since(web_time::UNIX_EPOCH).map_or(7, |d| d.as_secs() % 100_000);
            if let Some(body) = plan.request.body.as_object_mut() {
                body.insert("seed".into(), json!(seed));
                body.insert("prompt".into(), json!(g.prompt.trim()));
            }
            start(&mut g, &ctx, plan, Some(layer));
        }
        Ok(())
    } else if let Some(step) = asked.step {
        match g.variants.take() {
            Some(mut v) => {
                let n = v.images.len() as isize;
                let i = (v.current as isize + step).rem_euclid(n.max(1)) as usize;
                let r = show_variant(app, &v, i);
                v.current = i;
                g.variants = Some(v);
                r
            }
            None => Ok(()),
        }
    } else {
        Ok(())
    };
    if let Err(e) = result {
        g.error = Some(e);
    }
}

/// The servers and the number of variations, in a small window opened by the bar's ⚙.
fn settings_window(ctx: &egui::Context, g: &mut Gen) {
    if !g.settings_open {
        return;
    }
    let mut s = settings(g);
    let mut open = true;
    let mut save = false;
    egui::Window::new("Generative settings").open(&mut open).collapsible(false).resizable(false).show(ctx, |ui| {
        ui.label("Generate / Expand server");
        ui.text_edit_singleline(&mut s.generate_url);
        ui.label("Remove server (LaMa)");
        ui.text_edit_singleline(&mut s.remove_url);
        ui.add(egui::Slider::new(&mut s.count, 1..=4).text("variations"));
        save = ui.button("Save").clicked();
    });
    if save {
        save_settings(&s);
        open = false;
    }
    g.settings = Some(s);
    g.settings_open = open;
}

// ---------------------------------------------------------------- Generative Expand

/// The Crop bar's Generative Expand: shown while the frame reaches past the canvas.
pub fn expand_offered(app: &PhotocraftApp) -> bool {
    let (Some(frame), Some(st)) = (crate::crop_ui::frame(app), app.session.active()) else { return false };
    let c = frame.corners();
    let (w, h) = (f64::from(st.doc.size.width), f64::from(st.doc.size.height));
    c.iter().any(|p| p.x < -0.5 || p.y < -0.5 || p.x > w + 0.5 || p.y > h + 0.5)
}

/// Asks for Generative Expand at the next run of the generative bar (the Crop bar is mid-show when it is clicked).
pub fn ask_expand() {
    state().expand_asked = true;
}

/// Applies the pending crop and fills the canvas it added.
fn start_expand(app: &mut PhotocraftApp, g: &mut Gen, ctx: &egui::Context) -> Result<(), String> {
    let frame = crate::crop_ui::frame(app).ok_or("draw a crop frame past the canvas first")?;
    let c = frame.corners();
    let (x0, x1) = c.iter().fold((f64::MAX, f64::MIN), |(a, b), p| (a.min(p.x), b.max(p.x)));
    let (y0, y1) = c.iter().fold((f64::MAX, f64::MIN), |(a, b), p| (a.min(p.y), b.max(p.y)));
    if c.iter().any(|p| (p.x - x0).abs() > 0.5 && (p.x - x1).abs() > 0.5) {
        return Err("Generative Expand needs an upright crop frame".into());
    }
    let (w, h) = {
        let st = app.session.active().ok_or("no document open")?;
        if st.doc.mode != photocraft_color::ColorMode::Rgb {
            return Err("Generative Expand works on RGB documents".into());
        }
        (st.doc.size.width as i32, st.doc.size.height as i32)
    };
    let (fx0, fy0, fx1, fy1) = (x0.round() as i32, y0.round() as i32, x1.round() as i32, y1.round() as i32);
    let (left, top, right, bottom) = ((-fx0).max(0), (-fy0).max(0), (fx1 - w).max(0), (fy1 - h).max(0));
    if left + top + right + bottom == 0 {
        return Err("the crop frame does not reach past the canvas".into());
    }
    if !crate::crop_ui::apply(app) {
        return Err("the crop could not be applied".into());
    }
    let st = app.session.active().ok_or("no document open")?;
    let doc = &st.doc;
    let (nw, nh) = (doc.size.width as i32, doc.size.height as i32);
    if (nw - (fx1 - fx0)).abs() > 2 || (nh - (fy1 - fy0)).abs() > 2 {
        return Err("the crop resized the picture: clear the crop's width, height and resolution, then try again".into());
    }
    let keep = Rect::new(left, top, nw - right, nh - bottom);
    if keep.is_empty() {
        return Err("nothing of the picture is left inside the frame".into());
    }
    let image = b64(&composite_png(doc, keep)?);
    let s = settings(g);
    let request = Request {
        url: format!("{}/outpaint", s.generate_url.trim_end_matches('/')),
        body: json!({"image": image, "left": left, "right": right, "top": top, "bottom": bottom, "prompt": g.prompt.trim(), "count": s.count.clamp(1, 4)}),
        raw: false,
    };
    let plan = Plan { kind: Kind::Expand, doc: doc.id.0, rect: Rect::new(0, 0, nw, nh), mask: None, request };
    start(g, ctx, plan, None);
    Ok(())
}
