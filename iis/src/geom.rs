//! Combinatorics and geometry of the iterated standard chromatic subdivision.
//!
//! A process set is a bitmask (`Mask`). One immediate-snapshot round is an *ordered partition*
//! of the participating set into concurrency classes `B1, B2, …, Bm`: everyone in `Bj` returns
//! the view `B1 ∪ … ∪ Bj`. Ordered partitions of an `n`-set are in bijection with the facets of
//! `Ch(Δ^{n-1})`, so `k` rounds give `Fubini(n)^k` facets of `Ch^k(Δ^{n-1})`.
//!
//! Embedding: a vertex is a pair (process `p`, view `V`). In barycentric coordinates it sits at
//! `(x_p + 2·Σ_{q ∈ V∖{p}} x_q) / (2|V| − 1)`, where `x_q` is the position of `q`'s vertex in the
//! previous round (the corner `e_q` in round 0). A solo view keeps `p` where it was; larger views
//! pull `p` towards the others, so that `p` ends up *closer to the others than to itself*.

pub type Mask = u32;

pub fn bits(m: Mask) -> impl Iterator<Item = usize> {
    (0..32).filter(move |&i| m >> i & 1 == 1)
}

pub fn popcount(m: Mask) -> usize {
    m.count_ones() as usize
}

pub fn full(n: usize) -> Mask {
    if n >= 32 { !0 } else { (1 << n) - 1 }
}

/// All ordered partitions of `set`, each as its list of blocks (in temporal order).
/// The order is deterministic: by first block (ascending mask), then recursively.
pub fn ordered_partitions(set: Mask) -> Vec<Vec<Mask>> {
    if set == 0 {
        return vec![vec![]];
    }
    let mut out = Vec::new();
    // enumerate non-empty subsets of `set` in ascending numeric order
    let mut subs: Vec<Mask> = Vec::new();
    let mut s = set;
    loop {
        subs.push(s);
        if s == 0 {
            break;
        }
        s = (s - 1) & set;
    }
    subs.retain(|&s| s != 0);
    subs.sort_by_key(|&s| (popcount(s), s));
    for first in subs {
        for rest in ordered_partitions(set & !first) {
            let mut p = vec![first];
            p.extend(rest);
            out.push(p);
        }
    }
    out
}

/// Fubini number (ordered Bell number): the number of ordered partitions of an `n`-set.
pub fn fubini(n: usize) -> usize {
    ordered_partitions(full(n)).len()
}

/// Per-process view of an ordered partition: `views[p]` is `None` for non-members.
pub fn views_of(partition: &[Mask], n: usize) -> Vec<Option<Mask>> {
    let mut v = vec![None; n];
    let mut acc = 0;
    for &b in partition {
        acc |= b;
        for p in bits(b) {
            v[p] = Some(acc);
        }
    }
    v
}

/// Reconstruct the ordered partition from per-process views (members only).
/// Returns `None` if the views are not those of an immediate snapshot.
pub fn partition_of(views: &[Option<Mask>]) -> Option<Vec<Mask>> {
    let mut distinct: Vec<Mask> = views.iter().flatten().copied().collect();
    distinct.sort_by_key(|&m| (popcount(m), m));
    distinct.dedup();
    let mut out = Vec::new();
    let mut prev = 0;
    for v in distinct {
        if v & prev != prev {
            return None; // views not a chain
        }
        let block: Mask = views
            .iter()
            .enumerate()
            .filter(|(_, w)| **w == Some(v))
            .fold(0, |a, (p, _)| a | 1 << p);
        // immediacy: the new members of the view are exactly the processes with this view
        // (when every member of the view returned)
        out.push(block);
        prev = v;
    }
    Some(out)
}

pub fn corner(n: usize, p: usize) -> Vec<f64> {
    let mut x = vec![0.0; n];
    x[p] = 1.0;
    x
}

/// Position of `p`'s vertex given its view and everyone's previous positions.
pub fn place(p: usize, view: Mask, prev: &[Option<Vec<f64>>]) -> Vec<f64> {
    let me = prev[p].as_ref().expect("process has a previous vertex");
    let n = me.len();
    let k = popcount(view) as f64;
    let mut x: Vec<f64> = me.clone();
    for q in bits(view).filter(|&q| q != p) {
        let o = prev[q].as_ref().expect("view member has a previous vertex");
        for i in 0..n {
            x[i] += 2.0 * o[i];
        }
    }
    for xi in &mut x {
        *xi /= 2.0 * k - 1.0;
    }
    x
}

/// A facet of `Ch^k(Δ^{n-1})`: the ordered partition (as an index into `ordered_partitions(full)`)
/// chosen in each round, and the barycentric position of each process's vertex.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Facet {
    pub path: Vec<usize>,
    pub pos: Vec<Vec<f64>>,
}

/// All facets of `Ch^1 … Ch^depth`, grouped by depth (`out[k-1]` = facets of `Ch^k`).
pub fn complex(n: usize, depth: usize) -> Vec<Vec<Facet>> {
    let parts = ordered_partitions(full(n));
    let mut levels: Vec<Vec<Facet>> = Vec::new();
    let root = Facet { path: vec![], pos: (0..n).map(|p| corner(n, p)).collect() };
    let mut frontier = vec![root];
    for _ in 0..depth {
        let mut next = Vec::with_capacity(frontier.len() * parts.len());
        for f in &frontier {
            let prev: Vec<Option<Vec<f64>>> = f.pos.iter().cloned().map(Some).collect();
            for (i, part) in parts.iter().enumerate() {
                let views = views_of(part, n);
                let pos = (0..n).map(|p| place(p, views[p].unwrap(), &prev)).collect();
                let mut path = f.path.clone();
                path.push(i);
                next.push(Facet { path, pos });
            }
        }
        levels.push(next.clone());
        frontier = next;
    }
    levels
}

/// Immediacy: `q ∈ V_p` implies `V_q ⊆ V_p` (for processes that have a view).
pub fn is_immediate(views: &[Option<Mask>]) -> bool {
    views.iter().all(|v| {
        let Some(v) = *v else { return true };
        bits(v).all(|q| views.get(q).copied().flatten().is_none_or(|w| w & v == w))
    }) && views.iter().enumerate().all(|(p, v)| v.is_none_or(|v| v >> p & 1 == 1))
}

/// Facets of the one-shot atomic-snapshot complex: every assignment of views with
/// self-inclusion and containment (all of them are reachable). Immediate ones come first,
/// in the order of `ordered_partitions`.
pub fn snapshot_facets(n: usize) -> Vec<Vec<Mask>> {
    let mut out: Vec<Vec<Mask>> = ordered_partitions(full(n))
        .iter()
        .map(|p| views_of(p, n).into_iter().map(Option::unwrap).collect())
        .collect();
    let mut cur = vec![0 as Mask; n];
    fn rec(p: usize, n: usize, cur: &mut Vec<Mask>, out: &mut Vec<Vec<Mask>>) {
        if p == n {
            let vs: Vec<Option<Mask>> = cur.iter().map(|&m| Some(m)).collect();
            if !is_immediate(&vs) {
                out.push(cur.clone());
            }
            return;
        }
        for m in 1..(1 as Mask) << n {
            if m >> p & 1 == 1 && cur[..p].iter().all(|&w| w & m == w || w & m == m) {
                cur[p] = m;
                rec(p + 1, n, cur, out);
            }
        }
    }
    rec(0, n, &mut cur, &mut out);
    out
}

/// Containment: any two views are comparable.
pub fn is_comparable(views: &[Option<Mask>]) -> bool {
    let vs: Vec<Mask> = views.iter().flatten().copied().collect();
    vs.iter().all(|&a| vs.iter().all(|&b| a & b == a || a & b == b))
}

/// The relation "p misses q" (q ∉ V_p) is acyclic: a topological order of it, or None.
pub fn miss_order(views: &[Mask]) -> Option<Vec<usize>> {
    let n = views.len();
    let misses = |p: usize, q: usize| p != q && views[p] >> q & 1 == 0;
    let mut indeg: Vec<usize> = (0..n).map(|q| (0..n).filter(|&p| misses(p, q)).count()).collect();
    let mut order = Vec::new();
    let mut done = vec![false; n];
    while order.len() < n {
        let p = (0..n).find(|&p| !done[p] && indeg[p] == 0)?;
        done[p] = true;
        order.push(p);
        for q in 0..n {
            if misses(p, q) {
                indeg[q] -= 1;
            }
        }
    }
    Some(order)
}

/// Facets of the one-shot collect complex: self-inclusion and an acyclic "misses" relation
/// (every such assignment is reachable). Ordered: immediate ones, then the other atomic-snapshot
/// ones, then the rest.
pub fn collect_facets(n: usize) -> Vec<Vec<Mask>> {
    let mut out = snapshot_facets(n);
    let mut cur = vec![0 as Mask; n];
    fn rec(p: usize, n: usize, cur: &mut Vec<Mask>, out: &mut Vec<Vec<Mask>>) {
        if p == n {
            let vs: Vec<Option<Mask>> = cur.iter().map(|&m| Some(m)).collect();
            if !is_comparable(&vs) && miss_order(cur).is_some() {
                out.push(cur.clone());
            }
            return;
        }
        for m in 1..(1 as Mask) << n {
            if m >> p & 1 == 1 {
                cur[p] = m;
                rec(p + 1, n, cur, out);
            }
        }
    }
    rec(0, n, &mut cur, &mut out);
    out
}

/// A collect-model schedule producing exactly `views`: writes in an order compatible with the
/// "misses" relation; a read that must miss happens just before the write it misses, and all
/// other reads happen after every write. Steps are `(process, register read or None for a write)`.
pub fn collect_schedule_for(n: usize, views: &[Mask]) -> Option<Vec<(usize, Option<usize>)>> {
    let order = miss_order(views)?;
    let mut out = Vec::new();
    let mut wrote = 0 as Mask;
    for &q in &order {
        for p in 0..n {
            if wrote >> p & 1 == 1 && p != q && views[p] >> q & 1 == 0 {
                out.push((p, Some(q)));
            }
        }
        out.push((q, None));
        wrote |= 1 << q;
    }
    for p in 0..n {
        for q in 0..n {
            if p != q && views[p] >> q & 1 == 1 {
                out.push((p, Some(q)));
            }
        }
    }
    Some(out)
}

/// A schedule for the atomic-snapshot model that produces exactly `views` (one round):
/// along the chain of distinct views, write the processes a view adds, then let the processes
/// holding that view take their snapshot: two clean collects of `n − 1` reads each, run solo.
pub fn atomic_schedule_for(n: usize, views: &[Mask]) -> Vec<usize> {
    let mut chain: Vec<Mask> = views.to_vec();
    chain.sort_by_key(|&m| (popcount(m), m));
    chain.dedup();
    let (mut out, mut written) = (Vec::new(), 0 as Mask);
    for s in chain {
        out.extend(bits(s & !written));
        written |= s;
        for p in (0..n).filter(|&p| views[p] == s) {
            out.extend(std::iter::repeat_n(p, 2 * (n - 1)));
        }
    }
    out
}

/// A schedule (one process id per register operation) that makes the Borowsky–Gafni
/// implementation in `sim` produce exactly the given ordered partitions, round after round.
/// Each concurrency class runs in lockstep: all members write their value, then for each level
/// all members write the level before any of them reads.
pub fn schedule_for(n: usize, rounds: &[Vec<Mask>]) -> Vec<usize> {
    let mut out = Vec::new();
    for part in rounds {
        let mut seen = 0;
        for &block in part {
            seen |= block;
            let members: Vec<usize> = bits(block).collect();
            out.extend(&members);
            let s = popcount(seen);
            for _level in (s..=n).rev() {
                out.extend(&members);
                for &p in &members {
                    out.extend(std::iter::repeat_n(p, n - 1));
                }
            }
        }
    }
    out
}
