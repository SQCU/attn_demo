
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
    CHILDREN.with_borrow_mut(Movies::clear);
    LINKS.with_borrow_mut(Vec::clear);
    NEXT.set(0);
    QUOTA.set(None);
    INPUT.with_borrow_mut(Vec::clear);
    POINTER.with_borrow_mut(Vec::clear);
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

// A child is identified by its load ordinal, never a heap address. A weak
// reference checks identity without retaining the movie after unload.
type Movies = std::collections::HashMap<(*const u8, usize),(u32,std::sync::Weak<(Vec<u8>,u8)>)>;
thread_local! {
    static CHILDREN: RefCell<Movies> = RefCell::new(Movies::new());
    static NEXT: Cell<u32> = const { Cell::new(0) };
    pub static LINKS: RefCell<Vec<(u32,String)>> = const { RefCell::new(Vec::new()) };
}
pub fn child(movie: &crate::tag_utils::SwfMovieData) {
    let id = NEXT.get()+1;
    NEXT.set(id);
    LINKS.with_borrow_mut(|urls| urls.push((id,movie.url().to_string())));
    let data=movie.data();
    CHILDREN.with_borrow_mut(|m| {
        m.retain(|_,(_,w)| w.strong_count()>0);
        m.insert((data.as_ptr(),data.len()),(id,movie.trace_buffer()));
    });
}
pub fn asset(data: &[u8]) -> Option<u32> {
    if is_source(data) { return Some(0); }
    CHILDREN.with_borrow(|m| m.get(&(data.as_ptr(),data.len()))
        .filter(|(_,w)| w.strong_count()>0).map(|(id,_)| *id))
}
pub fn unit(data: &[u8]) -> u32 {
    if is_source(data) { return next_unit(data); }
    if let Some(child)=asset(data) {
        let n=UNIT.get()+1;
        UNIT.set(n);
        event(7,n,child,0,0);
        n
    } else { 0 }
}

// Ruffle accounts for pointer entrance separately from PlayerEvent. Preserve
// its place among the other inputs, as well as the resolved multi-click count.
thread_local! {
    pub static POINTER: RefCell<Vec<(usize,bool)>> = const { RefCell::new(Vec::new()) };
}
pub fn pointer(inside:bool) -> bool {
    if REPLAY.get() { return false; }
    if loaded() { POINTER.with_borrow_mut(|p| p.push((INPUT.with_borrow(Vec::len), inside))); }
    true
}
pub fn click_index(n:usize) {
    INPUT.with_borrow_mut(|v| {
        if let Some(PlayerEvent::MouseDown {index, ..})=v.last_mut() { *index=Some(n); }
    });
}
