use of_sim::scheduler::Scheduler;
use of_sim::sim::{Core, Outcome, Simulation};
use std::collections::HashSet;

/// Register operations in one uninterrupted round: (read D, read H, write H when optimizing),
/// write/collect A, write/collect B.
fn steps_per_round(n: usize, opt: bool) -> usize {
    (if opt { 3 } else { 0 }) + 2 + 2 * (n - 1)
}

/// BFS over every interleaving up to `depth` actions (steps, plus crashes if `crashes`).
/// At each reachable state check agreement, validity, and that each process that can still
/// move decides when run solo (obstruction-freedom, with any crashed processes' registers
/// left behind).
fn check(proposals: &[u8], depth: usize, opt: bool, crashes: bool) -> usize {
    let n = proposals.len();
    let mut seen: HashSet<Core> = HashSet::new();
    let mut frontier = vec![Core::with_options(proposals, opt)];
    seen.insert(frontier[0].clone());

    for _ in 0..=depth {
        let mut next = vec![];
        for core in &frontier {
            let decided: Vec<u8> = core.procs.iter().filter_map(|p| p.decided).collect();
            assert!(decided.windows(2).all(|w| w[0] == w[1]), "agreement violated: {core:?}");
            assert!(decided.iter().all(|d| proposals.contains(d)), "validity violated: {core:?}");

            let max_round = core.procs.iter().map(|p| p.round).max().unwrap();
            let bound = (max_round + 3) * steps_per_round(n, opt);
            for i in 0..n {
                if core.is_done(i) {
                    continue;
                }
                let mut c = core.clone();
                let mut k = 0;
                while c.step(i).is_some() {
                    k += 1;
                    assert!(k <= bound, "p{i} did not decide solo within {bound} steps from {core:?}");
                }
                let d = c.procs[i].decided.expect("solo run must decide");
                assert!(decided.iter().all(|&x| x == d), "solo decision {d} disagrees from {core:?}");
            }

            for i in 0..n {
                let mut c = core.clone();
                if c.step(i).is_some() && seen.insert(c.clone()) {
                    next.push(c);
                }
                if crashes {
                    let mut c = core.clone();
                    if c.crash(i).is_some() && seen.insert(c.clone()) {
                        next.push(c);
                    }
                }
            }
        }
        if next.is_empty() {
            break;
        }
        frontier = next;
    }
    seen.len()
}

#[test]
fn two_processes_conflicting() {
    println!("n=2 [0,1]: {} states", check(&[0, 1], 44, true, false));
}

#[test]
fn two_processes_same() {
    check(&[1, 1], 16, true, false);
}

#[test]
fn three_processes_binary() {
    println!("n=3 [0,1,0]: {} states", check(&[0, 1, 0], 24, true, false));
}

#[test]
fn three_processes_distinct() {
    println!("n=3 [0,1,2]: {} states", check(&[0, 1, 2], 24, true, false));
}

#[test]
fn without_optimizations_two() {
    println!("no D/H n=2: {} states", check(&[0, 1], 44, false, false));
}

#[test]
fn without_optimizations_three() {
    println!("no D/H n=3: {} states", check(&[0, 1, 2], 26, false, false));
}

#[test]
fn crashes_two() {
    println!("crashes n=2: {} states", check(&[0, 1], 36, true, true));
    println!("crashes, no D/H, n=2: {} states", check(&[0, 1], 36, false, true));
}

#[test]
fn crashes_three() {
    println!("crashes n=3: {} states", check(&[0, 1, 0], 18, true, true));
    println!("crashes, no D/H, n=3: {} states", check(&[0, 1, 2], 18, false, true));
}

#[test]
fn solo_decides_in_one_round() {
    for opt in [true, false] {
        for n in 1..=4 {
            let mut sim = Simulation::with_options(&vec![7; n], 1, opt);
            sim.set_scheduler(Scheduler::Solo { proc: 0 });
            let mut k = 0;
            while sim.auto_step().is_some() {
                k += 1;
            }
            // with the shortcuts on, the committer also writes D
            assert_eq!(k, steps_per_round(n, opt) + opt as usize, "n={n} opt={opt}");
            assert_eq!(sim.core.procs[0].decided, Some(7));
        }
    }
}

#[test]
fn lockstep_livelocks() {
    for opt in [true, false] {
        let mut sim = Simulation::with_options(&[0, 1], 1, opt);
        sim.set_scheduler(Scheduler::RoundRobin);
        for _ in 0..10_000 {
            sim.auto_step();
        }
        assert!(!sim.core.procs.iter().any(|p| p.decided.is_some()));
        assert!(sim.core.procs[0].round > 500);
    }
}

#[test]
fn random_scheduler_terminates() {
    for opt in [true, false] {
        for seed in 0..200 {
            let mut sim = Simulation::with_options(&[0, 1, 1], seed, opt);
            sim.set_scheduler(Scheduler::Weighted { weights: vec![1.0, 1.0, 1.0] });
            for _ in 0..100_000 {
                if sim.auto_step().is_none() {
                    break;
                }
            }
            assert!(sim.core.all_done(), "seed {seed} opt {opt} did not terminate");
            let d: Vec<_> = sim.core.procs.iter().map(|p| p.decided).collect();
            assert!(d.windows(2).all(|w| w[0] == w[1]));
        }
    }
}

#[test]
fn committer_broadcasts_decision() {
    let mut sim = Simulation::new(&[0, 1], 1);
    while sim.step_proc(0).is_some() {}
    assert_eq!(sim.core.d, Some(0));
    let e = sim.step_proc(1).unwrap();
    assert_eq!(e.step.outcome, Some(Outcome::Learn { value: 0 }));
    assert!(sim.core.all_done());
    assert_eq!(sim.core.procs[1].decided, Some(0));
}

#[test]
fn laggard_jumps_to_later_round() {
    let mut sim = Simulation::new(&[0, 1, 0], 1);
    for k in 0..200 {
        sim.step_proc(k % 2);
    }
    assert!(sim.core.procs[0].decided.is_none());
    sim.step_proc(2).unwrap(); // read D
    let e = sim.step_proc(2).unwrap(); // read H
    match e.step.outcome {
        Some(Outcome::Jump { from_round: 0, to_round, .. }) => assert!(to_round > 8, "to_round={to_round}"),
        o => panic!("expected jump, got {o:?}"),
    }
    assert!(sim.core.procs[2].round > 8);
}

#[test]
fn no_shortcut_registers_when_disabled() {
    let mut sim = Simulation::with_options(&[0, 1, 1], 5, false);
    sim.set_scheduler(Scheduler::Weighted { weights: vec![1.0; 3] });
    while sim.auto_step().is_some() {}
    assert!(sim.core.all_done());
    assert_eq!(sim.core.d, None);
    assert_eq!(sim.core.h, None);
}

#[test]
fn crashed_process_never_steps() {
    let mut sim = Simulation::new(&[0, 1], 1);
    assert!(sim.crash_proc(1).is_some());
    assert!(sim.step_proc(1).is_none());
    assert!(sim.crash_proc(1).is_none());
    sim.set_scheduler(Scheduler::RoundRobin);
    while sim.auto_step().is_some() {}
    assert!(sim.core.all_done());
    assert_eq!(sim.core.procs[0].decided, Some(0));
    assert_eq!(sim.core.procs[1].decided, None);
}

#[test]
fn committer_crashes_before_announcing() {
    let mut sim = Simulation::new(&[0, 1], 1);
    loop {
        let e = sim.step_proc(0).unwrap();
        if matches!(e.step.outcome, Some(Outcome::Commit { .. })) {
            break;
        }
    }
    assert_eq!(sim.core.d, None, "D is written one step after the commit");
    sim.crash_proc(0).unwrap();
    sim.set_scheduler(Scheduler::Solo { proc: 1 });
    while sim.auto_step().is_some() {}
    assert_eq!(sim.core.procs[1].decided, Some(0), "p1 must still agree with the crashed committer");
}

fn run(proposals: &[u8], opt: bool, sched: Scheduler, steps: usize) -> Simulation {
    let mut sim = Simulation::with_options(proposals, 1, opt);
    sim.set_scheduler(sched);
    for _ in 0..steps {
        if sim.auto_step().is_none() {
            break;
        }
    }
    sim
}

#[test]
fn pattern_scheduler() {
    let pat = |t: &[&str]| Scheduler::Pattern { seq: t.iter().map(|s| s.to_string()).collect() };
    let lock = run(&[0, 1], true, pat(&["0", "1"]), 2000);
    assert!(lock.core.procs.iter().all(|p| p.decided.is_none()));

    let solo = run(&[0, 1], true, pat(&["0"]), 100);
    assert_eq!(solo.core.procs[0].decided, Some(0));

    // a crash token fires once; afterwards p0 runs alone
    let crash = run(&[0, 1], true, pat(&["x1", "0"]), 100);
    assert!(crash.core.procs[1].crashed);
    assert_eq!(crash.core.procs[0].decided, Some(0));
}
