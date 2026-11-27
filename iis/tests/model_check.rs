//! Exhaustive checks of the Borowsky–Gafni IIS implementation and of the subdivision geometry.

use iis_sim::geom::{self, Mask, bits, full, popcount};
use iis_sim::sim::{Core, Model};
use std::collections::{BTreeSet, HashSet};

/// Immediate-snapshot properties for the views returned in one round.
fn check_round(views: &[Option<Mask>], ctx: &str) {
    for (p, v) in views.iter().enumerate() {
        let Some(v) = *v else { continue };
        assert!(v >> p & 1 == 1, "{ctx}: self-inclusion fails for p{p}");
        for (q, w) in views.iter().enumerate() {
            let Some(w) = *w else { continue };
            assert!(v & w == v || v & w == w, "{ctx}: views of p{p} and p{q} not comparable");
            if v >> q & 1 == 1 {
                assert!(w & v == w, "{ctx}: immediacy fails: p{q} ∈ V(p{p}) but V(p{q}) ⊄ V(p{p})");
            }
        }
    }
}

fn round_views(c: &Core, r: usize) -> Vec<Option<Mask>> {
    c.procs.iter().map(|p| p.views.get(r).copied()).collect()
}

struct Stats {
    states: usize,
    /// Crash-free terminal runs, as the sequence of ordered partitions.
    runs: BTreeSet<Vec<Vec<Mask>>>,
}

/// DFS over every interleaving (and, if `crashes`, every crash point) with state memoisation.
fn explore(n: usize, rounds: usize, crashes: usize) -> Stats {
    let mut seen: HashSet<(Core, usize)> = HashSet::new();
    let mut st = Stats { states: 0, runs: BTreeSet::new() };
    let mut stack = vec![(Core::new(n, rounds), crashes)];
    while let Some((c, k)) = stack.pop() {
        if !seen.insert((c.clone(), k)) {
            continue;
        }
        st.states += 1;
        for r in 0..rounds {
            check_round(&round_views(&c, r), &format!("n={n} r={r}"));
        }
        if c.all_done() {
            if c.procs.iter().all(|p| !p.crashed) {
                let run: Vec<Vec<Mask>> = (0..rounds)
                    .map(|r| geom::partition_of(&round_views(&c, r)).expect("chain"))
                    .collect();
                st.runs.insert(run);
            }
            continue;
        }
        for i in 0..n {
            if c.is_done(i) {
                continue;
            }
            let mut d = c.clone();
            d.step(i).unwrap();
            stack.push((d, k));
            if k > 0 {
                let mut d = c.clone();
                d.crash(i).unwrap();
                stack.push((d, k - 1));
            }
        }
    }
    st
}

#[test]
fn fubini_numbers() {
    let f: Vec<usize> = (1..=5).map(geom::fubini).collect();
    assert_eq!(f, vec![1, 3, 13, 75, 541]);
}

#[test]
fn ordered_partitions_are_partitions() {
    for n in 1..=5 {
        for part in geom::ordered_partitions(full(n)) {
            assert_eq!(part.iter().fold(0, |a, &b| a | b), full(n));
            assert_eq!(part.iter().map(|&b| popcount(b)).sum::<usize>(), n);
            assert_eq!(geom::partition_of(&geom::views_of(&part, n)).unwrap(), part);
        }
    }
}

#[test]
fn one_round_every_interleaving() {
    for n in 2..=4 {
        let st = explore(n, 1, if n <= 3 { n - 1 } else { 0 });
        let all: BTreeSet<Vec<Vec<Mask>>> = geom::ordered_partitions(full(n)).into_iter().map(|p| vec![p]).collect();
        assert_eq!(st.runs, all, "n={n}: reachable partitions ≠ all ordered partitions");
        eprintln!("n={n}, 1 round: {} states, {} facets", st.states, st.runs.len());
    }
}

#[test]
fn two_rounds_every_interleaving() {
    for n in 2..=3 {
        let st = explore(n, 2, 1);
        assert_eq!(st.runs.len(), geom::fubini(n).pow(2), "n={n}");
        eprintln!("n={n}, 2 rounds: {} states, {} facets", st.states, st.runs.len());
    }
}

#[test]
fn schedule_for_realises_every_facet() {
    for n in 2..=4 {
        let parts = geom::ordered_partitions(full(n));
        for a in &parts {
            for b in &parts {
                let mut c = Core::new(n, 2);
                for p in geom::schedule_for(n, &[a.clone(), b.clone()]) {
                    c.step(p).expect("scheduled process can step");
                }
                assert!(c.all_done(), "n={n}: schedule left work undone");
                assert_eq!(geom::partition_of(&round_views(&c, 0)).unwrap(), *a);
                assert_eq!(geom::partition_of(&round_views(&c, 1)).unwrap(), *b);
            }
        }
    }
}

fn det3(a: &[f64], b: &[f64], c: &[f64]) -> f64 {
    a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
}

/// In barycentric coordinates, the signed volume of a facet relative to Δ is det[pos].
fn rel_volume(pos: &[Vec<f64>]) -> f64 {
    match pos.len() {
        2 => pos[1][1] - pos[0][1],
        3 => det3(&pos[0], &pos[1], &pos[2]),
        4 => {
            let m = |r: usize, skip: usize| -> Vec<f64> { (0..4).filter(|&c| c != skip).map(|c| pos[r][c]).collect() };
            (0..4)
                .map(|k| {
                    let s = if k % 2 == 0 { 1.0 } else { -1.0 };
                    s * pos[0][k] * det3(&m(1, k), &m(2, k), &m(3, k))
                })
                .sum()
        }
        _ => unreachable!(),
    }
}

#[test]
fn embedding_tiles_the_simplex() {
    for (n, depth) in [(2, 4), (3, 3), (4, 2)] {
        for (k, level) in geom::complex(n, depth).iter().enumerate() {
            let vols: Vec<f64> = level.iter().map(|f| rel_volume(&f.pos)).collect();
            let total: f64 = vols.iter().map(|v| v.abs()).sum();
            assert!((total - 1.0).abs() < 1e-9, "n={n} depth={}: |volumes| sum to {total}", k + 1);
            assert!(vols.iter().all(|v| v.abs() > 1e-12), "degenerate facet");
            // every vertex lies in the simplex
            for f in level {
                for x in &f.pos {
                    assert!(x.iter().all(|&c| c >= -1e-12) && (x.iter().sum::<f64>() - 1.0).abs() < 1e-9);
                }
            }
        }
    }
}

#[test]
fn simulated_vertices_match_complex() {
    // A run produced by `schedule_for` lands exactly on the facet with that path.
    let n = 3;
    let parts = geom::ordered_partitions(full(n));
    let cx = geom::complex(n, 2);
    for f in &cx[1] {
        let mut c = Core::new(n, 2);
        for p in geom::schedule_for(n, &[parts[f.path[0]].clone(), parts[f.path[1]].clone()]) {
            c.step(p);
        }
        let v = c.vertices();
        for p in 0..n {
            let x = v[1][p].as_ref().unwrap();
            assert!(x.iter().zip(&f.pos[p]).all(|(a, b)| (a - b).abs() < 1e-12));
        }
    }
    let _ = bits(0);
}

fn brute_outcomes(c: &Core, out: &mut BTreeSet<Vec<Option<Mask>>>, seen: &mut HashSet<Core>) {
    if !seen.insert(c.clone()) {
        return;
    }
    if c.all_done() {
        out.insert(c.procs.iter().map(|p| p.views.first().copied()).collect());
        return;
    }
    for i in 0..c.n {
        for mv in c.moves(i) {
            let mut d = c.clone();
            d.apply(i, mv);
            brute_outcomes(&d, out, seen);
        }
    }
}

#[test]
fn reachable_outcomes_match_brute_force() {
    use iis_sim::scheduler::Rng;
    use iis_sim::sim::Reach;
    for n in 2..=4 {
        let mut reach = Reach::new(n);
        let start = Core::new(n, 1);
        let all: BTreeSet<_> = reach.reachable(&start).into_iter().collect();
        assert_eq!(all.len(), geom::fubini(n), "n={n}: from the start every facet is reachable");
        let mut rng = Rng::new(n as u64);
        for _trial in 0..(if n == 4 { 40 } else { 300 }) {
            let mut c = Core::new(n, 1);
            let mut prev = all.clone();
            let mut crashed_last = false;
            loop {
                let got: BTreeSet<_> = reach.reachable(&c).into_iter().collect();
                if n <= 3 || rng.next_u64() % 8 == 0 {
                    let mut want = BTreeSet::new();
                    brute_outcomes(&c, &mut want, &mut HashSet::new());
                    assert_eq!(got, want, "n={n}");
                }
                // a step can only rule outcomes out (a crash turns facets into faces instead)
                assert!(crashed_last || got.is_subset(&prev), "n={n}: reachable set grew");
                assert!(!got.is_empty());
                prev = got;
                let live: Vec<usize> = (0..n).filter(|&i| !c.is_done(i)).collect();
                if live.is_empty() {
                    assert_eq!(prev.len(), 1);
                    break;
                }
                let i = live[(rng.next_u64() % live.len() as u64) as usize];
                crashed_last = rng.next_u64() % 25 == 0;
                if crashed_last { c.crash(i); } else { c.step(i); }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The atomic (non-immediate) snapshot model: write, then one atomic scan.

fn explore_atomic(n: usize, crashes: usize) -> BTreeSet<Vec<Mask>> {
    let mut seen: HashSet<(Core, usize)> = HashSet::new();
    let mut runs = BTreeSet::new();
    let mut stack = vec![(Core::with_model(n, 1, Model::Snapshot), crashes)];
    while let Some((c, k)) = stack.pop() {
        if !seen.insert((c.clone(), k)) {
            continue;
        }
        let views = round_views(&c, 0);
        // self-inclusion and containment always hold
        for (p, v) in views.iter().enumerate() {
            let Some(v) = *v else { continue };
            assert!(v >> p & 1 == 1, "n={n}: self-inclusion");
            for w in views.iter().flatten() {
                assert!(v & w == v || v & w == *w, "n={n}: containment");
            }
        }
        if c.all_done() {
            if c.procs.iter().all(|p| !p.crashed) {
                runs.insert(views.iter().map(|v| v.unwrap()).collect());
            }
            continue;
        }
        for i in 0..n {
            if c.is_done(i) {
                continue;
            }
            let mut d = c.clone();
            d.step(i).unwrap();
            stack.push((d, k));
            if k > 0 {
                let mut d = c.clone();
                d.crash(i).unwrap();
                stack.push((d, k - 1));
            }
        }
    }
    runs
}

#[test]
fn atomic_snapshot_reaches_exactly_the_snapshot_complex() {
    for (n, total, extra) in [(2, 3, 0), (3, 19, 6), (4, 207, 132)] {
        let facets = geom::snapshot_facets(n);
        assert_eq!(facets.len(), total, "n={n}");
        let imm = facets.iter().filter(|v| geom::is_immediate(&v.iter().map(|&m| Some(m)).collect::<Vec<_>>())).count();
        assert_eq!(facets.len() - imm, extra, "n={n}");
        let runs = explore_atomic(n, if n <= 3 { n - 1 } else { 0 });
        let want: BTreeSet<Vec<Mask>> = facets.into_iter().collect();
        assert_eq!(runs, want, "n={n}: reachable outcomes ≠ snapshot facets");
    }
}

#[test]
fn atomic_schedule_for_realises_every_facet() {
    for n in 2..=4 {
        for views in geom::snapshot_facets(n) {
            let mut c = Core::with_model(n, 1, Model::Snapshot);
            for p in geom::atomic_schedule_for(n, &views) {
                c.step(p).expect("scheduled process can step");
            }
            assert!(c.all_done());
            assert_eq!(round_views(&c, 0), views.iter().map(|&m| Some(m)).collect::<Vec<_>>());
        }
    }
}

#[test]
fn atomic_reachability_matches_brute_force() {
    use iis_sim::scheduler::Rng;
    use iis_sim::sim::Reach;
    for n in 2..=4 {
        let mut reach = Reach::new(n);
        let start = Core::with_model(n, 1, Model::Snapshot);
        assert_eq!(reach.reachable(&start).len(), geom::snapshot_facets(n).len());
        let mut rng = Rng::new(7 + n as u64);
        for trial in 0..(if n == 4 { 15 } else { 200 }) {
            let mut c = Core::with_model(n, 1, Model::Snapshot);
            let mut step = 0;
            loop {
                let got: BTreeSet<_> = reach.reachable(&c).into_iter().collect();
                step += 1;
                if n < 4 || (step + trial) % 6 == 0 {
                    let mut want = BTreeSet::new();
                    brute_outcomes(&c, &mut want, &mut HashSet::new());
                    assert_eq!(got, want, "n={n}");
                }
                let live: Vec<usize> = (0..n).filter(|&i| !c.is_done(i)).collect();
                if live.is_empty() { break; }
                let i = live[(rng.next_u64() % live.len() as u64) as usize];
                if rng.next_u64() % 10 == 0 { c.crash(i); } else { c.step(i); }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The collect model: write, then read the other registers one by one in any order.

fn explore_collect(n: usize, crashes: usize) -> BTreeSet<Vec<Mask>> {
    let mut seen: HashSet<(Core, usize)> = HashSet::new();
    let mut runs = BTreeSet::new();
    let mut stack = vec![(Core::with_model(n, 1, Model::Collect), crashes)];
    while let Some((c, k)) = stack.pop() {
        if !seen.insert((c.clone(), k)) {
            continue;
        }
        let views = round_views(&c, 0);
        for (p, v) in views.iter().enumerate() {
            if let Some(v) = *v {
                assert!(v >> p & 1 == 1, "n={n}: self-inclusion");
            }
        }
        // no two returned processes miss each other
        for (p, v) in views.iter().enumerate() {
            for (q, w) in views.iter().enumerate() {
                if let (Some(v), Some(w)) = (v, w) {
                    assert!(p == q || v >> q & 1 == 1 || w >> p & 1 == 1, "n={n}: p{p} and p{q} miss each other");
                }
            }
        }
        if c.all_done() {
            if c.procs.iter().all(|p| !p.crashed) {
                runs.insert(views.iter().map(|v| v.unwrap()).collect());
            }
            continue;
        }
        for i in 0..n {
            for mv in c.moves(i) {
                let mut d = c.clone();
                d.apply(i, mv).unwrap();
                stack.push((d, k));
            }
            if k > 0 && !c.is_done(i) {
                let mut d = c.clone();
                d.crash(i).unwrap();
                stack.push((d, k - 1));
            }
        }
    }
    runs
}

#[test]
fn collect_reaches_exactly_the_collect_complex() {
    for (n, total) in [(2, 3), (3, 25), (4, 543)] {
        let facets = geom::collect_facets(n);
        assert_eq!(facets.len(), total, "n={n}");
        // immediate ⊂ atomic snapshot ⊂ collect
        let snap: BTreeSet<Vec<Mask>> = geom::snapshot_facets(n).into_iter().collect();
        let want: BTreeSet<Vec<Mask>> = facets.into_iter().collect();
        assert!(snap.is_subset(&want));
        let runs = explore_collect(n, if n <= 3 { n - 1 } else { 0 });
        assert_eq!(runs, want, "n={n}: reachable outcomes ≠ collect facets");
    }
}

#[test]
fn collect_schedule_for_realises_every_facet() {
    for n in 2..=4 {
        for views in geom::collect_facets(n) {
            let mut c = Core::with_model(n, 1, Model::Collect);
            for (p, r) in geom::collect_schedule_for(n, &views).expect("acyclic") {
                c.apply(p, r).expect("scheduled step is possible");
            }
            assert!(c.all_done());
            assert_eq!(round_views(&c, 0), views.iter().map(|&m| Some(m)).collect::<Vec<_>>());
        }
    }
}

#[test]
fn collect_reachability_matches_brute_force() {
    use iis_sim::scheduler::Rng;
    use iis_sim::sim::Reach;
    for n in 2..=3 {
        let mut reach = Reach::new(n);
        assert_eq!(reach.reachable(&Core::with_model(n, 1, Model::Collect)).len(), geom::collect_facets(n).len());
        let mut rng = Rng::new(11 + n as u64);
        for _ in 0..200 {
            let mut c = Core::with_model(n, 1, Model::Collect);
            loop {
                let got: BTreeSet<_> = reach.reachable(&c).into_iter().collect();
                let mut want = BTreeSet::new();
                brute_outcomes(&c, &mut want, &mut HashSet::new());
                assert_eq!(got, want, "n={n}");
                let live: Vec<usize> = (0..n).filter(|&i| !c.is_done(i)).collect();
                if live.is_empty() { break; }
                let i = live[(rng.next_u64() % live.len() as u64) as usize];
                if rng.next_u64() % 10 == 0 { c.crash(i); continue; }
                let mv = c.moves(i);
                let m = mv[(rng.next_u64() % mv.len() as u64) as usize];
                c.apply(i, m);
            }
        }
    }
}

#[test]
fn double_collect_is_wait_free_and_linearizable() {
    // Exhaustively (n ≤ 3, with crashes): no scan needs more than n + 1 collects, and every
    // returned view equals the set of written registers at some instant during that scan.
    use iis_sim::sim::Phase;
    let written = |c: &Core| (0..c.n).filter(|&j| c.val[0][j].is_some()).fold(0u32, |a, j| a | 1 << j);
    for n in 2..=3 {
        // state: the core and, per process, the written-sets observed since its scan began (a bitset over masks)
        let start = Core::with_model(n, 1, Model::Snapshot);
        let mut seen: HashSet<(Core, Vec<u64>)> = HashSet::new();
        let mut stack = vec![(start, vec![0u64; n])];
        let mut returns = 0;
        while let Some((c, obs)) = stack.pop() {
            if !seen.insert((c.clone(), obs.clone())) { continue; }
            for i in 0..n {
                if let Phase::Scan { pass, .. } = c.procs[i].phase {
                    assert!(pass as usize <= n + 1, "n={n}: scan needs more than n+1 collects");
                }
                if c.is_done(i) { continue; }
                let mut d = c.clone();
                let was_scanning = matches!(c.procs[i].phase, Phase::Scan { .. });
                let (_, _, view) = d.step(i).unwrap();
                let w = written(&d);
                let mut o = obs.clone();
                if !was_scanning && matches!(d.procs[i].phase, Phase::Scan { .. }) { o[i] = 1 << w; } // scan begins after the write
                for (j, oj) in o.iter_mut().enumerate() {
                    if matches!(c.procs[j].phase, Phase::Scan { .. }) || j == i && was_scanning { *oj |= 1 << w; }
                }
                if let Some(v) = view {
                    assert!(o[i] >> v & 1 == 1, "n={n}: p{i} returned {v:b}, never the content of V during its scan");
                    returns += 1;
                }
                stack.push((d, o));
                let mut d = c.clone();
                d.crash(i);
                stack.push((d, obs.clone()));
            }
        }
        assert!(returns > 0);
    }
}
