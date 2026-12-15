//! Browser storage, the engine's own saves and asynchronous Files writes have independent baselines.
use std::sync::Arc;

pub(crate) struct Revisions<T> {
    pub(crate) current: Arc<T>,
    saved: Arc<T>,
    sent: Option<(u32, Arc<T>)>,
    dirty: bool,
    same_document: fn(&T, &T) -> bool,
}

impl<T> Revisions<T> {
    pub(crate) fn new(current: Arc<T>, same_document: fn(&T, &T) -> bool) -> Self {
        Self { saved: current.clone(), current, sent: None, dirty: false, same_document }
    }

    fn changed(&self) -> bool {
        !Arc::ptr_eq(&self.saved, &self.current) && !(self.same_document)(&self.saved, &self.current)
    }

    /// Only notify on transitions. A pointer change may be playback, a real edit, or undo.
    pub(crate) fn observe(&mut self, current: Arc<T>) -> Option<bool> {
        if Arc::ptr_eq(&self.current, &current) {
            return None;
        }
        self.current = current;
        let dirty = self.changed();
        if dirty == self.dirty {
            return None;
        }
        self.dirty = dirty;
        Some(dirty)
    }

    pub(crate) fn sent(&mut self, id: u32, state: Arc<T>) {
        self.sent = Some((id, state));
    }

    /// Only the latest matching receipt advances the baseline. Always answer it, even
    /// when already clean, because Files marks the document dirty on every write.
    pub(crate) fn confirm(&mut self, id: &str) -> Option<bool> {
        if self.sent.as_ref()?.0.to_string() != id {
            return None;
        }
        self.saved = self.sent.take()?.1;
        self.dirty = self.changed();
        Some(self.dirty)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Session = (u8, u8); // Document content and playback position.
    fn state(content: u8, playhead: u8) -> Arc<Session> {
        Arc::new((content, playhead))
    }
    fn open() -> Revisions<Session> {
        Revisions::new(state(1, 0), |a, b| a.0 == b.0)
    }

    #[test]
    fn playback_edit_undo_redo() {
        let mut doc = open();
        assert_eq!(doc.observe(doc.current.clone()), None);
        assert_eq!(doc.observe(state(1, 60)), None);
        assert_eq!(doc.observe(state(2, 60)), Some(true));
        assert_eq!(doc.observe(state(2, 0)), None);
        assert_eq!(doc.observe(state(1, 0)), Some(false));
        assert_eq!(doc.observe(state(2, 0)), Some(true));
    }

    #[test]
    fn playback_during_and_after_save_stays_clean() {
        let mut doc = open();
        doc.sent(1, doc.current.clone());
        assert_eq!(doc.observe(state(1, 5)), None);
        assert_eq!(doc.confirm("1"), Some(false));
        assert_eq!(doc.observe(state(1, 0)), None);
        assert_eq!(doc.confirm("1"), None);
    }

    #[test]
    fn late_receipt_never_clears_a_new_edit() {
        let mut doc = open();
        assert_eq!(doc.observe(state(2, 0)), Some(true));
        doc.sent(1, doc.current.clone());
        assert_eq!(doc.observe(state(3, 0)), None);
        assert_eq!(doc.confirm("1"), Some(true));
        assert_eq!(doc.observe(state(2, 15)), Some(false));
        assert_eq!(doc.observe(state(1, 15)), Some(true));
    }

    #[test]
    fn stale_receipt_and_missing_ack_do_not_advance_the_baseline() {
        let mut doc = open();
        doc.sent(1, state(2, 0));
        doc.sent(2, state(3, 0));
        assert_eq!(doc.confirm("1"), None);
        assert_eq!(doc.observe(state(2, 0)), Some(true));
        assert_eq!(doc.observe(state(1, 0)), Some(false));
        assert_eq!(doc.confirm("2"), Some(true));
        assert_eq!(doc.observe(state(3, 1)), Some(false));
        assert_eq!(doc.confirm("1"), None);
    }

    #[test]
    fn file_save_can_serialize_a_newer_state_than_the_last_frame() {
        let mut doc = open();
        doc.sent(1, state(2, 0));
        assert_eq!(doc.observe(state(2, 0)), Some(true));
        assert_eq!(doc.confirm("1"), Some(false));
        assert_eq!(doc.observe(state(1, 0)), Some(true));
    }
}
