//! C-ABI surface for the browser. Strings cross the boundary as (ptr, len);
//! results are written to a shared output buffer read via `out_ptr()`.

use crate::geom::{self, Mask};
use crate::scheduler::Scheduler;
use crate::sim::{Model, Simulation};
use serde::Deserialize;
use serde_json::json;
use std::cell::RefCell;

thread_local! {
    static SIM: RefCell<Option<Simulation>> = const { RefCell::new(None) };
    static OUT: RefCell<String> = const { RefCell::new(String::new()) };
}

fn put(s: String) -> usize {
    OUT.with(|o| {
        let n = s.len();
        *o.borrow_mut() = s;
        n
    })
}

fn with_sim<T>(f: impl FnOnce(&mut Simulation) -> T) -> Option<T> {
    SIM.with(|s| s.borrow_mut().as_mut().map(f))
}

unsafe fn input<'a>(ptr: *const u8, len: usize) -> &'a str {
    std::str::from_utf8(unsafe { std::slice::from_raw_parts(ptr, len) }).unwrap_or("")
}

#[unsafe(no_mangle)]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(len);
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dealloc(ptr: *mut u8, len: usize) {
    drop(unsafe { Vec::from_raw_parts(ptr, 0, len) });
}

#[unsafe(no_mangle)]
pub extern "C" fn out_ptr() -> *const u8 {
    OUT.with(|o| o.borrow().as_ptr())
}

#[derive(Deserialize)]
struct Init {
    n: usize,
    rounds: usize,
    seed: u64,
    #[serde(default)]
    model: Option<String>,
}

fn model_of(s: &Option<String>) -> Option<Model> {
    s.as_deref().map_or(Some(Model::Immediate), Model::parse)
}

/// `{"n":3,"rounds":2,"seed":1,"model":"imm"|"atomic"|"collect"}`. Returns 1 on success.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_new(ptr: *const u8, len: usize) -> usize {
    match serde_json::from_str::<Init>(unsafe { input(ptr, len) }) {
        Ok(i) if (2..=6).contains(&i.n) && (1..=6).contains(&i.rounds) => match model_of(&i.model) {
            Some(m) => {
                SIM.with(|s| *s.borrow_mut() = Some(Simulation::with_model(i.n, i.rounds, i.seed, m)));
                1
            }
            None => 0,
        },
        _ => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_set_scheduler(ptr: *const u8, len: usize) -> usize {
    match serde_json::from_str::<Scheduler>(unsafe { input(ptr, len) }) {
        Ok(sch) => with_sim(|s| s.set_scheduler(sch)).map_or(0, |_| 1),
        Err(_) => 0,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sim_step(i: usize) -> usize {
    with_sim(|s| s.step_proc(i)).flatten().map_or(0, |e| put(serde_json::to_string(&e).unwrap()))
}

/// Collect model: `p_i` reads register `j`; same return convention as `sim_step`.
#[unsafe(no_mangle)]
pub extern "C" fn sim_step_read(i: usize, j: usize) -> usize {
    with_sim(|s| s.step_proc_read(i, j)).flatten().map_or(0, |e| put(serde_json::to_string(&e).unwrap()))
}

#[unsafe(no_mangle)]
pub extern "C" fn sim_crash(i: usize) -> usize {
    with_sim(|s| s.crash_proc(i)).flatten().map_or(0, |e| put(serde_json::to_string(&e).unwrap()))
}

#[unsafe(no_mangle)]
pub extern "C" fn sim_auto_step() -> usize {
    with_sim(|s| s.auto_step()).flatten().map_or(0, |e| put(serde_json::to_string(&e).unwrap()))
}

#[unsafe(no_mangle)]
pub extern "C" fn sim_state() -> usize {
    with_sim(|s| put(s.state_json())).unwrap_or(0)
}

/// Outcomes the run can still reach without further crashes (single-round simulations).
#[unsafe(no_mangle)]
pub extern "C" fn sim_reach() -> usize {
    with_sim(|s| s.reach_json()).flatten().map_or(0, put)
}

#[derive(Deserialize)]
struct ComplexReq {
    n: usize,
    depth: usize,
}

/// `{"n":3,"depth":2}` → `{"partitions":[[[ids],..],..],"levels":[[{path,pos}],..]}`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn complex(ptr: *const u8, len: usize) -> usize {
    let Ok(r) = serde_json::from_str::<ComplexReq>(unsafe { input(ptr, len) }) else { return 0 };
    if !(2..=4).contains(&r.n) || r.depth == 0 || geom::fubini(r.n).pow(r.depth as u32) > 20_000 {
        return 0;
    }
    let parts: Vec<Vec<Vec<usize>>> = geom::ordered_partitions(geom::full(r.n))
        .iter()
        .map(|p| p.iter().map(|&b| geom::bits(b).collect()).collect())
        .collect();
    let round = |x: f64| (x * 1e6).round() / 1e6;
    let levels: Vec<Vec<_>> = geom::complex(r.n, r.depth)
        .into_iter()
        .map(|lv| {
            lv.into_iter()
                .map(|f| json!([f.path, f.pos.iter().map(|v| v.iter().map(|&x| round(x)).collect::<Vec<_>>()).collect::<Vec<_>>()]))
                .collect()
        })
        .collect();
    put(json!({ "partitions": parts, "levels": levels }).to_string())
}

#[derive(Deserialize)]
struct FacetsReq {
    n: usize,
    #[serde(default)]
    model: Option<String>,
}

/// `{"n":3,"model":"collect"}` → `[{"views":[[ids],..],"cls":"is"|"as"|"c"},..]`: the facets of
/// the one-round protocol complex. `cls` is the smallest of the nested complexes
/// immediate ⊂ atomic snapshot ⊂ collect that contains the facet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn facets(ptr: *const u8, len: usize) -> usize {
    let Ok(r) = serde_json::from_str::<FacetsReq>(unsafe { input(ptr, len) }) else { return 0 };
    if !(2..=4).contains(&r.n) {
        return 0;
    }
    let fs: Vec<Vec<Mask>> = match model_of(&r.model) {
        Some(Model::Snapshot) => geom::snapshot_facets(r.n),
        Some(Model::Collect) => geom::collect_facets(r.n),
        Some(Model::Immediate) => geom::ordered_partitions(geom::full(r.n)).iter().map(|p| geom::views_of(p, r.n).into_iter().map(Option::unwrap).collect()).collect(),
        None => return 0,
    };
    let out: Vec<_> = fs
        .iter()
        .map(|v| {
            let opt: Vec<Option<Mask>> = v.iter().map(|&m| Some(m)).collect();
            let cls = if geom::is_immediate(&opt) { "is" } else if geom::is_comparable(&opt) { "as" } else { "c" };
            json!({ "views": v.iter().map(|&m| geom::bits(m).collect::<Vec<_>>()).collect::<Vec<_>>(), "cls": cls })
        })
        .collect();
    put(serde_json::to_string(&out).unwrap())
}

#[derive(Deserialize)]
struct ViewsSchedReq {
    n: usize,
    #[serde(default)]
    model: Option<String>,
    views: Vec<Vec<usize>>,
}

/// `{"n":3,"model":"atomic","views":[[0,1],[0,1,2],[0,1,2]]}` → `[[p, r], …]`: at each step the
/// process that moves and, in the collect model, the register it reads (`null` otherwise).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn schedule_for_views(ptr: *const u8, len: usize) -> usize {
    let Ok(r) = serde_json::from_str::<ViewsSchedReq>(unsafe { input(ptr, len) }) else { return 0 };
    let views: Vec<Mask> = r.views.iter().map(|b| b.iter().fold(0, |a, &i| a | 1 << i)).collect();
    let plain = |v: Vec<usize>| v.into_iter().map(|p| (p, None)).collect::<Vec<(usize, Option<usize>)>>();
    let opt: Vec<Option<Mask>> = views.iter().map(|&m| Some(m)).collect();
    let sched = match model_of(&r.model) {
        Some(Model::Snapshot) if geom::is_comparable(&opt) => plain(geom::atomic_schedule_for(r.n, &views)),
        Some(Model::Collect) => match geom::collect_schedule_for(r.n, &views) {
            Some(s) => s,
            None => return 0,
        },
        Some(Model::Immediate) => match geom::partition_of(&opt) {
            Some(part) if geom::is_immediate(&opt) => plain(geom::schedule_for(r.n, &[part])),
            _ => return 0,
        },
        _ => return 0,
    };
    put(serde_json::to_string(&sched).unwrap())
}

#[derive(Deserialize)]
struct SchedReq {
    n: usize,
    /// One ordered partition per round, each a list of blocks of process ids.
    rounds: Vec<Vec<Vec<usize>>>,
}

/// `{"n":3,"rounds":[[[1],[0,2]],[[0,1,2]]]}` → `[1,1,1,…]`, the process stepping at each step.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn schedule_for(ptr: *const u8, len: usize) -> usize {
    let Ok(r) = serde_json::from_str::<SchedReq>(unsafe { input(ptr, len) }) else { return 0 };
    let rounds: Vec<Vec<geom::Mask>> = r
        .rounds
        .iter()
        .map(|p| p.iter().map(|b| b.iter().fold(0, |a, &i| a | 1 << i)).collect())
        .collect();
    put(serde_json::to_string(&geom::schedule_for(r.n, &rounds)).unwrap())
}
