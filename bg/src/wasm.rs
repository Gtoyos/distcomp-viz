//! C-ABI surface for the browser. Strings cross the boundary as (ptr, len);
//! results are written to a shared output buffer read via `out_ptr()`.

use crate::scheduler::Scheduler;
use crate::sim::{Delta, Simulation, MAXM, MAXN};
use serde::Deserialize;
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
    t: usize,
    inputs: Vec<u8>,
    seed: u64,
    #[serde(default)]
    delta: Delta,
}

/// `{"n":3,"t":1,"inputs":[0,1],"seed":1,"delta":"min"}`: n simulated processes, resilience t,
/// one input per simulator, decision map δ ("min" | "own" | "late"). Returns 1 on success.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_new(ptr: *const u8, len: usize) -> usize {
    match serde_json::from_str::<Init>(unsafe { input(ptr, len) }) {
        Ok(i) if (1..=MAXN).contains(&i.n) && i.t < i.n && (1..=MAXM).contains(&i.inputs.len()) => {
            SIM.with(|s| *s.borrow_mut() = Some(Simulation::new(i.n, i.t, &i.inputs, i.seed).with_delta(i.delta)));
            1
        }
        _ => 0,
    }
}

/// `{"kind":"round_robin"}` | `{"kind":"weighted","weights":[..]}` | `{"kind":"solo","proc":0}`
/// | `{"kind":"pattern","seq":["0","1","x2"]}`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_set_scheduler(ptr: *const u8, len: usize) -> usize {
    match serde_json::from_str::<Scheduler>(unsafe { input(ptr, len) }) {
        Ok(sch) => with_sim(|s| s.set_scheduler(sch)).map_or(0, |_| 1),
        Err(_) => 0,
    }
}

/// Step simulator `i`; writes the event JSON to the output buffer, returns its length (0 = no step).
#[unsafe(no_mangle)]
pub extern "C" fn sim_step(i: usize) -> usize {
    with_sim(|s| s.step_sim(i))
        .flatten()
        .map_or(0, |e| put(serde_json::to_string(&e).unwrap()))
}

/// Crash simulator `i`; same return convention as `sim_step`.
#[unsafe(no_mangle)]
pub extern "C" fn sim_crash(i: usize) -> usize {
    with_sim(|s| s.crash_sim(i))
        .flatten()
        .map_or(0, |e| put(serde_json::to_string(&e).unwrap()))
}

/// Let the scheduler pick and step; same return convention as `sim_step`.
#[unsafe(no_mangle)]
pub extern "C" fn sim_auto_step() -> usize {
    with_sim(|s| s.auto_step())
        .flatten()
        .map_or(0, |e| put(serde_json::to_string(&e).unwrap()))
}

#[unsafe(no_mangle)]
pub extern "C" fn sim_state() -> usize {
    with_sim(|s| put(s.state_json())).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn sim_events(from: usize) -> usize {
    with_sim(|s| put(s.events_json(from))).unwrap_or(0)
}
