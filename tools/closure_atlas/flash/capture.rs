
// Web only. The same AVM observer is shared with the archived headless recordings.
// Exactly one root player occupies a WebAssembly instance. Inputs are captured at
// the backend's PlayerEvent boundary, including physical keys and scaled positions.
use crate::PlayerEvent;
thread_local! {
    pub static QUOTA: Cell<Option<u32>> = const { Cell::new(None) };
    pub static FRAMES: Cell<u32> = const { Cell::new(0) };
    pub static REPLAY: Cell<bool> = const { Cell::new(false) };
    pub static INPUT: RefCell<Vec<PlayerEvent>> = const { RefCell::new(Vec::new()) };
}
pub fn start(data: &[u8]) {
    begin(data);
    QUOTA.set(None);
    INPUT.with_borrow_mut(Vec::clear);
    REPLAY.set(false);
}
pub fn loaded() -> bool {
    !SOURCE.get().0.is_null()
}
pub fn accept(event: &PlayerEvent) -> bool {
    if REPLAY.get() { return false; }
    if loaded() { INPUT.with_borrow_mut(|v| v.push(event.clone())); }
    true
}
