//! Exchange editable sessions with the same-origin WebOS desktop. Each frame
//! owns one document; a Files launch starts without opening the browser's OPFS session.
use std::cell::RefCell;
use std::sync::Arc;

use soundcraft_engine::{Engine, io};
use soundcraft_model::Session;
use wasm_bindgen::prelude::*;

#[derive(Default)]
struct Document {
    pending: Option<(String, Vec<u8>)>,
    revisions: Option<crate::revisions::Revisions<Session>>,
    opened: bool,
    sequence: u32,
}

thread_local! { static DOCUMENT: RefCell<Document> = RefCell::new(Document::default()); }

fn post(kind: &str, fields: &[(&str, JsValue)]) -> Result<(), JsValue> {
    let window = web_sys::window().ok_or("No browser window")?;
    let parent = window.parent()?.ok_or("No workspace window")?;
    if parent == window {
        return Err("Open the session in WebOS".into());
    }
    let message = js_sys::Object::new();
    js_sys::Reflect::set(&message, &"type".into(), &format!("freedawm:{kind}").into())?;
    for (key, value) in fields {
        js_sys::Reflect::set(&message, &JsValue::from_str(key), value)?;
    }
    parent.post_message(&message, &window.location().origin()?)
}

pub fn enabled() -> bool {
    super::web::query().trim_start_matches('?').split('&').any(|flag| flag == "webos" || flag == "webos-file")
}

pub fn bound() -> bool {
    super::web::query().trim_start_matches('?').split('&').any(|flag| flag == "webos-file")
}

#[wasm_bindgen(js_name = openWorkspaceSession)]
pub fn open(name: String, bytes: &[u8]) -> Result<(), JsValue> {
    if !bound() || !name.to_ascii_lowercase().ends_with(".fdawmz") || bytes.len() > 128 * 1024 * 1024 {
        return Err("Choose a FreeDAWm session in Files".into());
    }
    DOCUMENT.with_borrow_mut(|doc| {
        if doc.opened || doc.pending.is_some() {
            return Err("Open each session in its own window".into());
        }
        doc.pending = Some((name, bytes.to_vec()));
        Ok(())
    })
}

pub fn observe(engine: &mut Engine) {
    DOCUMENT.with_borrow_mut(|doc| {
        if let Some((name, bytes)) = doc.pending.take() {
            match io::open_session_bytes(engine, &name, &bytes) {
                Ok(_) => {
                    doc.opened = true;
                    doc.revisions = None;
                    let _ = post("opened", &[]);
                }
                Err(err) => {
                    let _ = post("failed", &[("error", err.to_string().into())]);
                }
            }
        }
    });
    refresh(engine);
}

/// Capture changes from commands and UI gestures before returning control to JS.
pub fn refresh(engine: &Engine) {
    DOCUMENT.with_borrow_mut(|doc| {
        let state = doc.revisions.get_or_insert_with(|| crate::revisions::Revisions::new(engine.session_arc(), soundcraft_engine::same_document));
        if let Some(dirty) = state.observe(engine.session_arc()) {
            let _ = post("dirty", &[("dirty", dirty.into())]);
        }
    });
}

pub fn save(name: &str, bytes: &[u8], sent: Arc<Session>) -> Result<(), String> {
    if bytes.len() > 128 * 1024 * 1024 {
        return Err("The session exceeds the WebOS file size limit".into());
    }
    let buffer = js_sys::Uint8Array::from(bytes).buffer();
    DOCUMENT.with_borrow_mut(|doc| {
        let state = doc.revisions.as_mut().ok_or("The session is still opening")?;
        doc.sequence = doc.sequence.wrapping_add(1);
        post("save", &[("id", doc.sequence.to_string().into()), ("name", name.into()), ("bytes", buffer.into())])
            .map_err(|_| "FreeDAWm could not send the session to WebOS".to_owned())?;
        state.sent(doc.sequence, sent);
        Ok(())
    })
}

/// Save the editor's current session using the same portable archive as File › Save.
#[wasm_bindgen(js_name = saveWorkspaceSession)]
pub fn save_current() -> Result<(), JsValue> {
    if !enabled() {
        return Err("Open FreeDAWm in WebOS".into());
    }
    let session = DOCUMENT.with_borrow(|doc| doc.revisions.as_ref().map(|state| state.current.clone())).ok_or("The session is still opening")?;
    let (bytes, _) = io::session_bundle(&session).map_err(|err| err.to_string())?;
    save(&format!("{}.fdawmz", session.name), &bytes, session).map_err(Into::into)
}

#[wasm_bindgen(js_name = confirmWorkspaceSave)]
pub fn confirm(id: &str) {
    DOCUMENT.with_borrow_mut(|doc| {
        if let Some(dirty) = doc.revisions.as_mut().and_then(|state| state.confirm(id)) {
            let _ = post("dirty", &[("dirty", dirty.into())]);
        }
    });
}
