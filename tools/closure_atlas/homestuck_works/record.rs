//! Local observation hook for the pinned, headless Ruffle build only.
use std::cell::{Cell, RefCell};
thread_local! {
    static SOURCE: Cell<(*const u8, usize)> = const { Cell::new((std::ptr::null(),0)) };
    static UNIT: Cell<u32> = const { Cell::new(0) };
    static TAPE: RefCell<Vec<[u32;5]>> = const { RefCell::new(Vec::new()) };
    static OVER: Cell<bool> = const { Cell::new(false) };
}
// Compare identity of the live Arc-backed tag buffer. Never put a process
// address in the observation, and exclude Ruffle's own bootstrap programs.
pub(crate) fn is_source(data:&[u8]) -> bool {
    SOURCE.get()==(data.as_ptr(),data.len())
}
pub(crate) fn next_unit(data:&[u8]) -> u32 {
    if !is_source(data) {return 0;}
    UNIT.with(|n| { n.set(n.get()+1); n.get() })
}
pub fn begin(data:&[u8]) {
    SOURCE.set((data.as_ptr(),data.len()));
    UNIT.set(0);
    TAPE.with_borrow_mut(Vec::clear);
    OVER.set(false);
}
#[inline]
pub(crate) fn event(kind:u32, unit:u32, entry:u32, at:usize, result:usize) {
    if kind>2 && unit==0 {return;}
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
