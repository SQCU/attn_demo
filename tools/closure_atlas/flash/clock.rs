
// Compiled into ruffle_web. Live play leaves the browser's scheduler intact.
// Reproduction supplies its observed frame count as well as its elapsed time,
// so differences in monitor refresh, audio skew and renderer cost don't reslice ticks.
#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = window)]
    fn atlasPlan() -> JsValue;
    #[wasm_bindgen(js_namespace = window)]
    fn atlasObserve(control: JsValue, events: &[u32], children: JsValue);
    #[wasm_bindgen(js_namespace = window)]
    fn atlasPending(cycle: u32) -> u32;
    #[wasm_bindgen(js_namespace = window)]
    fn atlasNavigate(url: &str);
}

fn atlas_tick(core: &mut Player, mut dt: f64) {
    use ruffle_core::record;
    use serde::Serialize;
    if !record::loaded() || !core.is_playing() {
        core.tick(FloatDuration::from_millis(dt));
        return;
    }
    let plan = atlasPlan();
    if plan.is_undefined() { return; } // Playback waiting for its next archived release.
    record::REPLAY.set(!plan.is_null());
    record::QUOTA.set(None);
    if !plan.is_null() {
        let (elapsed, n, width, height, scale, events, pointers, hold):
            (f64, Option<u32>, u32, u32, f64, Vec<PlayerEvent>, Vec<(usize,bool)>, bool) =
            serde_wasm_bindgen::from_value(plan).expect("clock supplied by the local port");
        dt = elapsed;
        record::QUOTA.set(n);
        let vp = core.viewport_dimensions();
        if width != 0 && (vp.width, vp.height, vp.scale_factor) != (width, height, scale) {
            core.set_viewport_dimensions(ViewportDimensions {width, height, scale_factor: scale});
        }
        record::INPUT.with_borrow_mut(Vec::clear);
        record::POINTER.with_borrow_mut(Vec::clear);
        record::REPLAY.set(false);
        let mut p=pointers.into_iter().peekable();
        for (i,e) in events.into_iter().enumerate() {
            while let Some((_,inside))=p.next_if(|v|v.0==i) { core.set_mouse_in_stage(inside); }
            core.handle_event(e);
        }
        for (_,inside) in p { core.set_mouse_in_stage(inside); }
        record::REPLAY.set(hold);
    }
    record::FRAMES.set(0);
    let vp = core.viewport_dimensions();
    core.tick(FloatDuration::from_millis(dt));
    let actions = record::take();
    let control = (dt, record::FRAMES.get(), vp.width, vp.height, vp.scale_factor,
                   record::INPUT.take(), record::POINTER.take(), core.current_frame())
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .expect("serializable player inputs");
    let children=serde_wasm_bindgen::to_value(&record::LINKS.take()).unwrap();
    atlasObserve(control, actions.as_flattened(), children);
}
