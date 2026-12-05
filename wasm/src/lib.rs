//! model-exper's REPL in the browser: the same commands as the terminal and the
//! `--serve` playground, run on the CPU in WebAssembly, normally inside a Web Worker
//! (`web/wasm/worker.js`).
//!
//! Events reach JavaScript as JSON strings through the callback each call takes:
//! `out` text, `token` telemetry, `cmd`, `error`. A `:gen` runs one token per call so
//! the worker can stream tokens and take a Stop between them: [`Playground::exec`]
//! returns true while one is part-way through, and [`Playground::resume`] carries on.

use std::sync::Arc;

use candle_core::{DType, Device};
use model_exper::persona::PersonaData;
use model_exper::repl::{self, Ctx};
use model_exper::{Model, Session, Tok, steering};
use wasm_bindgen::prelude::*;

#[wasm_bindgen(start)]
fn start() {
    console_error_panic_hook::set_once();
}

fn js_err(e: anyhow::Error) -> JsError {
    JsError::new(&format!("{e:#}"))
}

/// Send the REPL's events to `f` for the length of one call.
fn route(f: &js_sys::Function) {
    let f = f.clone();
    repl::set_sink(Some(Box::new(move |ev| {
        let _ = f.call1(&JsValue::NULL, &JsValue::from_str(&ev.to_string()));
    })));
}

#[wasm_bindgen]
pub struct Playground {
    s: Session,
    c: Ctx,
}

#[wasm_bindgen]
impl Playground {
    /// A model from its files' bytes: config.json's text, model.safetensors and
    /// tokenizer.json. Weights are converted to f32 for the CPU.
    #[wasm_bindgen(constructor)]
    pub fn new(name: &str, config: &str, weights: Vec<u8>, tokenizer: &[u8]) -> Result<Playground, JsError> {
        let model = Model::from_bytes(config, weights, &Device::Cpu, DType::F32).map_err(js_err)?;
        let tok = Tok::from_bytes(tokenizer).map_err(js_err)?;
        let mut s = Session::new(Arc::new(model));
        for id in &tok.eos {
            if !s.eos.contains(id) {
                s.eos.push(*id);
            }
        }
        // The terminal's defaults.
        s.sampler.temperature = 0.7;
        s.sampler.top_p = 0.9;
        s.sampler.repeat_penalty = 1.0;
        s.sampler.reseed(42);
        let mut c = Ctx::new(tok, name, false);
        c.set_gen_budget(Some(1));
        Ok(Playground { s, c })
    }

    /// A saved direction (one vector per site), shown as a steering slider.
    pub fn add_direction(&mut self, name: &str, safetensors: &[u8]) -> Result<(), JsError> {
        let d = steering::load_directions_bytes(safetensors, &Device::Cpu).map_err(js_err)?;
        self.c.add_direction(name, d);
        Ok(())
    }

    /// A saved persona space: persona.json's text and persona.safetensors.
    pub fn set_persona(&mut self, json: &str, safetensors: &[u8]) -> Result<(), JsError> {
        let data = PersonaData::from_bytes(json, safetensors).map_err(js_err)?;
        self.c.set_persona(data).map_err(js_err)
    }

    /// The canonical key space shared by several models (canonical.json's text and
    /// canonical.safetensors), and its map of known subjects (atlas.json, atlas.safetensors),
    /// for `:canon embed`. Only this model reads keys here.
    pub fn set_canonical(&mut self, json: &str, safetensors: &[u8], atlas_json: &str, atlas: &[u8]) -> Result<(), JsError> {
        let space = model_exper::canonical::Canonical::from_bytes(json, safetensors).map_err(js_err)?;
        let atlas = model_exper::atlas::Atlas::from_bytes(atlas_json, atlas).map_err(js_err)?;
        repl::set_canonical(&mut self.c, space, atlas);
        Ok(())
    }

    /// Say CLIP can be fetched for pictures (the page then offers Picture…).
    pub fn offer_pictures(&mut self) {
        repl::offer_pictures(&mut self.c);
    }

    /// Whether CLIP is loaded for `:canon picture`.
    pub fn pictures_loaded(&self) -> bool {
        repl::pictures_loaded(&self.c)
    }

    /// CLIP's image tower (clip_vision.safetensors, f16) and the picture map
    /// (pictures.json's text, pictures.safetensors), for `:canon picture`.
    pub fn set_pictures(&mut self, json: &str, safetensors: &[u8], clip: Vec<u8>) -> Result<(), JsError> {
        let map = model_exper::vision::PictureMap::from_bytes(json, safetensors).map_err(js_err)?;
        let clip = model_exper::vision::ClipVision::from_bytes(clip, &Device::Cpu).map_err(js_err)?;
        repl::set_pictures(&mut self.c, clip, map).map_err(js_err)
    }

    /// Keep an uploaded file's bytes; returns the path commands use for it
    /// (`:canon picture upload:1/cat.jpg`).
    pub fn put_file(&mut self, name: &str, bytes: Vec<u8>) -> String {
        self.c.put_file(name, bytes)
    }

    /// Run one REPL line. Returns true if it started a `:gen` that is not finished.
    pub fn exec(&mut self, line: &str, on_event: &js_sys::Function) -> bool {
        route(on_event);
        repl::clear_stop();
        repl::emit(|| serde_json::json!({"t": "cmd", "line": line}));
        if let Err(e) = repl::exec(&mut self.s, &mut self.c, line) {
            repl::emit(|| serde_json::json!({"t": "error", "text": format!("{e:#}")}));
        }
        repl::set_sink(None);
        self.c.generating()
    }

    /// The next token of a `:gen` in progress. Returns whether more are left.
    pub fn resume(&mut self, on_event: &js_sys::Function) -> bool {
        route(on_event);
        let more = match repl::continue_gen(&mut self.s, &mut self.c) {
            Ok(more) => more,
            Err(e) => {
                repl::emit(|| serde_json::json!({"t": "error", "text": format!("{e:#}")}));
                false
            }
        };
        repl::set_sink(None);
        more
    }

    /// Stop a `:gen` in progress.
    pub fn cancel(&mut self, on_event: &js_sys::Function) {
        route(on_event);
        repl::cancel_gen(&self.s, &mut self.c);
        repl::set_sink(None);
    }

    /// The whole context as the page draws it, as JSON.
    pub fn state(&self) -> Result<String, JsError> {
        Ok(repl::state(&self.s, &self.c).map_err(js_err)?.to_string())
    }

    /// The next-token look-ahead, as JSON.
    pub fn next(&mut self, steps: usize, k: usize) -> Result<String, JsError> {
        Ok(repl::next_compare(&mut self.s, &self.c, steps, k).map_err(js_err)?.to_string())
    }
}
