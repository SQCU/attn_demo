//! Local observation hook for the pinned, headless Ruffle build only.
use std::cell::{Cell, RefCell};
thread_local! {
    static UNIT: Cell<u32> = const { Cell::new(0) };
    static TAPE: RefCell<Vec<[u32;5]>> = const { RefCell::new(Vec::new()) };
    static OVER: Cell<bool> = const { Cell::new(false) };
}
pub(crate) fn next_unit() -> u32 {
    UNIT.with(|n| { n.set(n.get()+1); n.get() })
}
pub fn begin() {
    UNIT.set(0);
    TAPE.with_borrow_mut(Vec::clear);
    OVER.set(false);
}
#[inline]
pub(crate) fn event(kind:u32, unit:u32, entry:u32, at:usize, result:usize) {
    TAPE.with_borrow_mut(|tape| {
        if tape.len() < 1 << 19 {
            tape.push([kind,unit,entry,at as u32,result as u32]);
        } else {
            OVER.set(true);
        }
    });
}
pub fn take() -> (Vec<[u32;5]>, bool) {
    (TAPE.take(), OVER.replace(false))
}
