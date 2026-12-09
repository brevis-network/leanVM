//! WHIR's levels in the node: what a level reads, the queries it cuts from its challenges, and each query's leaf and
//! Merkle path to the level's root.
//!
//! A fold row is one fold: the four scalars it reads, its two challenges, and the claim it leaves.
//! A level row calls its folds, walks its out-of-domain sample (through `skip`, until it has tables), reads the next
//! level's root, and hands its queries to the bit rows.
//! A bit row is one challenge the queries are cut from: its 128 bits, pushed one by one to whoever reads them.
//! A query row takes its position's bits from them, a path row a bit a level, and the leaf rows hash the leaf the
//! path starts from.
//! A query's path ends in a digest the query row compares with the level's root.
//!
//! A path row also adds up its query's position from the bits, the point `x` the query is at, and the subspace
//! rows turn `x` into the values the folds and the weights read: 32 rows a query, so that a row's index tells which
//! value it holds and the constants of the recurrence are structure columns.
//!
//! What a query's leaf folds to is not checked yet, so the claim a level hands the next is a free value, as is the
//! claim the first level starts from.
//! Nor are a level's query count, word count and domain checked: they are free values of the level row until the
//! shape table binds them.

use keccak256::STATE_LANES;
use verifier::circuit::{
    CallOutput, Count, Direction, Expr, TableBuilder, TableKind, gpow, keccak_inputs, keccak_output_part,
    keccak_outputs,
};
use verifier::{E, K, MerklePath};

use super::ext::{Ext, define};
use super::skip::{LevelScript, Skip};
use super::transcript::{Grind, Sponge, Tr};
use super::{Bus, Trace, g_inv, next_ids, row_ids};
use crate::programs::common::{
    PAD_FIRST, PAD_LAST, RATE_LANES, Requests, SharedChannels, one_block_expr, one_block_lanes,
};

/// Bits of a challenge.
const WORD: usize = 128;
/// The identifiers a bit row keeps to itself: its bits'.
const BIT_RANGE: u64 = 256;
/// Lanes a digest's reader pulls: the first two output tuples, of which the digest is the first four lanes.
const READ: usize = 16;
/// Lanes of a digest.
const DIGEST: usize = 4;
/// Blocks of a leaf of 64 words, and of one of 32.
const BLOCKS: [u64; 2] = [2, 4];
/// Folds of a level after the first, and of the first.
const FOLDS: [usize; 2] = [verifier::SUBSEQUENT_FOLDING_FACTOR, verifier::INITIAL_FOLDING_FACTOR];
/// Scalars a fold reads.
const FOLD_SCALARS: usize = 4;
/// The log of the rows a query takes in the subspace table: a row a subspace value, more than a domain has bits.
const GROUP_LOG: usize = 5;
/// The rows a query takes in the subspace table.
const GROUP: usize = 1 << GROUP_LOG;

const _: () = assert!(verifier::MAX_STACKED_LOG < GROUP);

/// The folds' table: a row a fold.
#[derive(Clone, Debug)]
pub struct Folds {
    /// Its index among the circuit's tables.
    pub table: usize,
    claim: Ext,
    sid: Expr,
    cid: Expr,
    cnt: Expr,
    ret: Expr,
    act: Expr,
    cont: Expr,
    last: Expr,
    scalars: [Ext; FOLD_SCALARS],
    alpha: Ext,
    beta: Ext,
    products: [Ext; 3],
    claim_next: Ext,
}

/// The levels' table.
#[derive(Clone, Debug)]
pub struct Levels {
    /// Its index among the circuit's tables.
    pub table: usize,
    sid: Expr,
    cid: Expr,
    left: Expr,
    root: [Expr; DIGEST],
    first: Expr,
    claim: Ext,
    ret: Expr,
    act: Expr,
    cont: Expr,
    last: Expr,
    entries: [Expr; 5],
    counts: [Expr; 3],
    folds: Expr,
    claim_folded: Ext,
    /// The folds' challenges, `alpha` then `beta`, by how many folds follow.
    challenges: [[Ext; 2]; FOLDS[1]],
    after_folds: [Expr; 2],
    after_poly: [Expr; 2],
    next_root: [Ext; 2],
    after_middle: [Expr; 2],
    queries: Expr,
    per_word: Expr,
    depth: Expr,
    mu: Expr,
    after_queries: [Expr; 2],
    after_tail: [Expr; 2],
    claim_next: Ext,
}

/// The bit rows' table: a row a challenge.
#[derive(Clone, Debug)]
pub struct Bits {
    /// Its index among the circuit's tables.
    pub table: usize,
    sid: Expr,
    cid: Expr,
    left: Expr,
    per_word: Expr,
    depth: Expr,
    mu: Expr,
    root: [Expr; DIGEST],
    level0: Expr,
    first: Expr,
    ret: Expr,
    act: Expr,
    value: Ext,
    bits: Vec<Expr>,
    used: Vec<Expr>,
    sid_next: Expr,
    full: Expr,
    taken: Expr,
    left_next: Expr,
    entry: Expr,
    cont: Expr,
    last: Expr,
}

/// The queries' table: a row a query.
#[derive(Clone, Debug)]
pub struct Queries {
    /// Its index among the circuit's tables.
    pub table: usize,
    key: Expr,
    depth: Expr,
    mu: Expr,
    root: [Expr; DIGEST],
    level0: Expr,
    cnt: Expr,
    ret: Expr,
    act: Expr,
    entries: [Expr; 3],
    leaf: Expr,
    top: Expr,
    x: Expr,
    lanes: [Expr; READ],
    blocks: Expr,
    key_next: Expr,
    cont: Expr,
    last: Expr,
}

/// The paths' table: a row a level of a query's Merkle path.
#[derive(Clone, Debug)]
pub struct Paths {
    /// Its index among the circuit's tables.
    pub table: usize,
    requests: u64,
    child: Expr,
    key: Expr,
    cnt: Expr,
    ret: Expr,
    act: Expr,
    x: Expr,
    power: Expr,
    x_next: Expr,
    node: [Expr; READ],
    sibling: [Expr; DIGEST],
    bit: Expr,
    cont: Expr,
    last: Expr,
}

/// The subspace table: a row a subspace value of a query's point, 32 rows a query.
#[derive(Clone, Debug)]
pub struct Subspace {
    /// Its index among the circuit's tables.
    pub table: usize,
    basis: Expr,
    what: Expr,
    basis_next: Expr,
    cnt: Expr,
    ret: Expr,
    act: Expr,
}

/// The leaves' table: a row a Keccak-256 block of a leaf.
#[derive(Clone, Debug)]
pub struct Leaves {
    /// Its index among the circuit's tables.
    pub table: usize,
    requests: u64,
    cnt: Expr,
    level0: Expr,
    ret: Expr,
    act: Expr,
    first: Expr,
    message: [Expr; RATE_LANES],
    state: [Expr; STATE_LANES],
    not_first: Expr,
    last_wide: Expr,
    last_narrow: Expr,
    cont: Expr,
    last: Expr,
}

/// WHIR's tables.
#[derive(Clone, Debug)]
pub struct Whir {
    /// The levels.
    pub levels: Levels,
    /// The folds.
    pub folds: Folds,
    /// The challenges the queries are cut from.
    pub bits: Bits,
    /// The queries.
    pub queries: Queries,
    /// The Merkle paths.
    pub paths: Paths,
    /// The subspace values of the queries' points.
    pub subspace: Subspace,
    /// The leaves' hashes.
    pub leaves: Leaves,
}

fn c(channel: K) -> Expr {
    Expr::constant(channel)
}

impl Whir {
    /// The seven tables, their rows `rows` in the order levels, bits, queries, paths, leaves, folds, subspace.
    pub fn build(
        tables: &mut Vec<TableKind>,
        shared: &SharedChannels,
        bus: &Bus,
        requests: &mut Requests,
        rows: [Count; 7],
    ) -> Self {
        let [levels, bits, queries, paths, leaves, folds, subspace] = rows;
        Self {
            levels: Levels::build(tables, bus, levels),
            bits: Bits::build(tables, bus, bits),
            queries: Queries::build(tables, shared, bus, queries),
            paths: Paths::build(tables, shared, bus, requests, paths),
            leaves: Leaves::build(tables, shared, bus, requests, leaves),
            folds: Folds::build(tables, bus, folds),
            subspace: Subspace::build(tables, bus, subspace),
        }
    }

    /// Walk WHIR's levels for the caller `ret`, from the commitment's root `root` and the batched claim `claim`:
    /// `script` says what each level reads, and `openings` holds each level's queries' paths, as the native verifier
    /// read them.
    ///
    /// # Panics
    ///
    /// If a query is not the position the native verifier opened, a path does not reach its level's root, or a query
    /// of the last level does not fold to the final polynomial's value.
    #[allow(clippy::too_many_arguments)]
    pub fn walk(
        &self,
        skip: &Skip,
        tr: &Tr,
        grind: &Grind,
        trace: &mut Trace,
        sponge: &mut Sponge,
        next: &mut dyn FnMut() -> E,
        script: &[LevelScript],
        openings: &[Vec<MerklePath>],
        mut root: [u64; DIGEST],
        mut claim: E,
        ret: u64,
    ) {
        assert_eq!(script.len(), openings.len(), "an opening a level");
        let lv = &self.levels;
        for (level, (l, paths)) in script.iter().zip(openings).enumerate() {
            let level0 = level == 0;
            assert_eq!(l.rounds, FOLDS[usize::from(level0)], "six folds, then four a level");
            let id = gpow(trace.len(lv.table) as u64).0;
            let mut row = trace.row(lv.table);
            row.set(&lv.sid, sponge.sid());
            row.set(&lv.cid, sponge.cid());
            row.set(&lv.left, gpow((script.len() - level) as u64).0);
            for (column, &lane) in lv.root.iter().zip(&root) {
                row.set(column, lane);
            }
            row.set(&lv.first, u64::from(level0));
            row.set_ext(&lv.claim, claim);
            row.set(&lv.ret, ret);
            row.set(&lv.act, 1);
            row.set(&lv.cont, u64::from(l.root));
            row.set(&lv.last, u64::from(!l.root));
            let counters = |row: &mut super::ext::Row, columns: &[Expr; 2], sponge: &Sponge| {
                row.set(&columns[0], sponge.sid());
                row.set(&columns[1], sponge.cid());
            };

            // The folds: each leaves a claim and its two challenges.
            row.set(&lv.entries[0], gpow(trace.len(self.folds.table) as u64).0);
            row.set(&lv.folds, gpow(l.rounds as u64).0);
            let rounds = self
                .folds
                .walk(tr, grind, trace, sponge, next, &mut claim, l.rounds, id);
            row.set_ext(&lv.claim_folded, claim);
            for (follow, &(alpha, beta)) in rounds.iter().rev().enumerate() {
                row.set_ext(&lv.challenges[follow][0], alpha);
                row.set_ext(&lv.challenges[follow][1], beta);
            }
            counters(&mut row, &lv.after_folds, sponge);

            // The final polynomial on the last level; elsewhere the next root and the out-of-domain sample.
            let mut poly = Vec::new();
            if !l.root {
                row.set(&lv.entries[1], gpow(trace.len(skip.table) as u64).0);
                row.set(&lv.counts[0], gpow(l.poly.len() as u64).0);
                poly = skip.walk(tr, grind, trace, sponge, next, &l.poly, id, 4);
            }
            counters(&mut row, &lv.after_poly, sponge);
            let mut next_root = root;
            let mut middle = Vec::new();
            if l.root {
                for (half, column) in lv.next_root.iter().enumerate() {
                    let value = next();
                    tr.absorb(grind, trace, sponge, value, false);
                    row.set_ext(column, value);
                    next_root[2 * half..2 * half + 2].copy_from_slice(&[value.c0, value.c1]);
                }
                row.set(&lv.entries[2], gpow(trace.len(skip.table) as u64).0);
                row.set(&lv.counts[1], gpow(l.middle.len() as u64).0);
                middle = skip.walk(tr, grind, trace, sponge, next, &l.middle, id, 2);
            }
            counters(&mut row, &lv.after_middle, sponge);

            // The queries: their challenges, and each one's leaf and path.
            let per_word = WORD / l.depth;
            row.set(&lv.queries, gpow(l.count as u64).0);
            row.set(&lv.per_word, gpow(per_word as u64).0);
            row.set(&lv.depth, gpow(l.depth as u64).0);
            row.set(&lv.mu, gpow(l.mu as u64).0);
            row.set(&lv.entries[3], gpow(trace.len(self.bits.table) as u64).0);
            assert_eq!(paths.len(), l.count, "a path a query");
            self.walk_queries(tr, grind, trace, sponge, next, l, paths, root, level0, id);
            counters(&mut row, &lv.after_queries, sponge);

            // `lambda`, or the last level's sumcheck.
            row.set(&lv.entries[4], gpow(trace.len(skip.table) as u64).0);
            row.set(&lv.counts[2], gpow(l.tail.len() as u64).0);
            let tail = skip.walk(tr, grind, trace, sponge, next, &l.tail, id, 3);
            counters(&mut row, &lv.after_tail, sponge);

            // What the queries fold to, on the values: the claim the next level starts from, or on the last level
            // the final polynomial's value at each query.
            let subspace = verifier::Subspace::new(l.mu);
            let folded = |path: &MerklePath| {
                let x = K(path.leaf_index);
                (fold_row(lanes_of(&path.leaf, level0), x, &rounds), subspace.at(x))
            };
            if l.root {
                let (high, ood_value, lambda) = (&middle[..l.rounds], middle[middle.len() - 1], tail[0]);
                let mut batched = E::ZERO;
                let mut weight = E::ONE;
                for path in paths {
                    let (value, what) = folded(path);
                    batched += weight * (value + novel_eval(high, &what) * what[l.mu]);
                    weight *= lambda;
                }
                claim += lambda * ood_value + lambda * lambda * batched;
                row.set_ext(&lv.claim_next, claim);
            } else {
                for path in paths {
                    let (value, what) = folded(path);
                    assert_eq!(value, novel_eval(&poly, &what), "a query of the final polynomial");
                }
            }
            trace.push(lv.table, row);
            root = next_root;
        }
    }

    /// A level's bit rows and, under each, the queries it gives.
    #[allow(clippy::too_many_arguments)]
    fn walk_queries(
        &self,
        tr: &Tr,
        grind: &Grind,
        trace: &mut Trace,
        sponge: &mut Sponge,
        next: &mut dyn FnMut() -> E,
        l: &LevelScript,
        paths: &[MerklePath],
        root: [u64; DIGEST],
        level0: bool,
        ret: u64,
    ) {
        let b = &self.bits;
        let per_word = WORD / l.depth;
        let mut left = l.count;
        for sample in 0..l.samples {
            let z = trace.len(b.table) as u64;
            let id = gpow(z).0;
            let mut row = trace.row(b.table);
            row.set(&b.sid, sponge.sid());
            row.set(&b.cid, sponge.cid());
            row.set(&b.left, gpow(left as u64).0);
            row.set(&b.per_word, gpow(per_word as u64).0);
            row.set(&b.depth, gpow(l.depth as u64).0);
            row.set(&b.mu, gpow(l.mu as u64).0);
            for (column, &lane) in b.root.iter().zip(&root) {
                row.set(column, lane);
            }
            row.set(&b.level0, u64::from(level0));
            row.set(&b.first, u64::from(sample == 0));
            row.set(&b.ret, ret);
            row.set(&b.act, 1);
            // The first challenge is the one the query grind's permutation gives.
            let value = if sample == 0 {
                let nonce = next();
                tr.grind(grind, trace, sponge, nonce, verifier::QUERY_GRINDING_BITS)
            } else {
                tr.challenge(grind, trace, sponge)
            };
            row.set_ext(&b.value, value);
            row.set(&b.sid_next, sponge.sid());
            let word = u128::from(value.c0) | u128::from(value.c1) << 64;
            let taken = per_word.min(left);
            for i in 0..WORD {
                row.set(&b.bits[i], (word >> i & 1) as u64);
                row.set(&b.used[i], u64::from(i < taken * l.depth));
            }
            row.set(&b.full, u64::from(taken == per_word));
            row.set(&b.taken, gpow(taken as u64).0);
            row.set(&b.left_next, gpow((left - taken) as u64).0);
            row.set(&b.entry, gpow(trace.len(self.queries.table) as u64).0);
            row.set(&b.cont, u64::from(left > taken));
            row.set(&b.last, u64::from(left == taken));
            let first = l.count - left;
            for chunk in 0..taken {
                let position = (word >> (chunk * l.depth)) as u64 & ((1 << l.depth) - 1);
                let path = &paths[first + chunk];
                assert_eq!(path.leaf_index, position, "a query the native verifier opened");
                let key = BIT_RANGE * z + (chunk * l.depth) as u64;
                self.walk_query(trace, path, key, l, root, level0, taken - chunk, id);
            }
            trace.push(b.table, row);
            left -= taken;
        }
        assert_eq!(left, 0, "every query cut");
    }

    /// One query: its row, its leaf's blocks, its path's levels and its point's subspace values. `key` is the exponent
    /// of the identifier of its position's first bit, and `left` the queries its bit row still gives, this one among
    /// them.
    #[allow(clippy::too_many_arguments)]
    fn walk_query(
        &self,
        trace: &mut Trace,
        path: &MerklePath,
        key: u64,
        l: &LevelScript,
        root: [u64; DIGEST],
        level0: bool,
        left: usize,
        ret: u64,
    ) {
        let q = &self.queries;
        let depth = l.depth;
        let id = gpow(trace.len(q.table) as u64).0;
        let mut row = trace.row(q.table);
        row.set(&q.key, gpow(key).0);
        row.set(&q.depth, gpow(depth as u64).0);
        row.set(&q.mu, gpow(l.mu as u64).0);
        for (column, &lane) in q.root.iter().zip(&root) {
            row.set(column, lane);
        }
        row.set(&q.level0, u64::from(level0));
        row.set(&q.cnt, gpow(left as u64).0);
        row.set(&q.ret, ret);
        row.set(&q.act, 1);
        row.set(&q.cont, u64::from(left > 1));
        row.set(&q.last, u64::from(left == 1));
        row.set(&q.blocks, gpow(BLOCKS[usize::from(level0)]).0);
        row.set(&q.key_next, gpow(key + depth as u64).0);

        // The leaf: its words in blocks of the rate, then the padding.
        row.set(&q.entries[0], gpow(trace.len(self.leaves.table) as u64).0);
        let (leaf_req, mut node) = self.leaves.walk(trace, &path.leaf, level0, id);
        row.set(&q.leaf, leaf_req);

        // The path: a level a row, the node hashed beside its sibling, the position added up bit by bit.
        row.set(&q.entries[1], gpow(trace.len(self.paths.table) as u64).0);
        assert_eq!(path.siblings.len(), depth, "a sibling a level");
        let p = &self.paths;
        let mut child = leaf_req;
        let mut x = 0u64;
        for (level, sibling) in path.siblings.iter().enumerate() {
            let req = gpow(p.requests + trace.len(p.table) as u64).0;
            let mut step = trace.row(p.table);
            step.set(&p.child, child);
            step.set(&p.key, gpow(key + level as u64).0);
            step.set(&p.cnt, gpow((depth - level) as u64).0);
            step.set(&p.ret, id);
            step.set(&p.act, 1);
            step.set(&p.cont, u64::from(level + 1 < depth));
            step.set(&p.last, u64::from(level + 1 == depth));
            for (column, &lane) in p.node.iter().zip(&node[..READ]) {
                step.set(column, lane);
            }
            let sibling = verifier::Digest(*sibling).words();
            for (column, &lane) in p.sibling.iter().zip(&sibling) {
                step.set(column, lane);
            }
            let bit = path.leaf_index >> level & 1;
            step.set(&p.bit, bit);
            step.set(&p.x, x);
            step.set(&p.power, 1 << level);
            x |= bit << level;
            step.set(&p.x_next, x);
            let own: [u64; DIGEST] = std::array::from_fn(|i| node[i]);
            let (left, right) = if bit == 0 { (own, sibling) } else { (sibling, own) };
            let message: Vec<u64> = left.into_iter().chain(right).collect();
            node = trace.call(req, one_block_lanes(&message), true, false);
            trace.push(p.table, step);
            child = req;
        }
        assert_eq!(node[..DIGEST], root, "a path to its level's root");
        assert_eq!(x, path.leaf_index, "the position, bit by bit");
        row.set(&q.top, child);
        row.set(&q.x, x);
        for (column, &lane) in q.lanes.iter().zip(&node[..READ]) {
            row.set(column, lane);
        }

        // The point's subspace values.
        row.set(&q.entries[2], gpow(trace.len(self.subspace.table) as u64).0);
        let what = self.subspace.walk(trace, K(x), l.mu, id);
        assert_eq!(
            what[..=l.mu],
            verifier::Subspace::new(l.mu).at(K(x)),
            "the native subspace values"
        );
        trace.push(q.table, row);
    }
}

/// The lanes a leaf's words are: a level-0 leaf's words reversed, a deeper leaf's two words a lane.
fn lanes_of(leaf: &[K], level0: bool) -> Vec<E> {
    if level0 {
        leaf.iter().rev().map(|&word| E::from(word)).collect()
    } else {
        (leaf.as_chunks::<2>().0.iter())
            .map(|&[c0, c1]| E::new(c0.0, c1.0))
            .collect()
    }
}

/// A row of lanes folded by a level's rounds at the query `x`: the native verifier's `fold_row`.
fn fold_row(mut values: Vec<E>, x: K, rounds: &[(E, E)]) -> E {
    for &(alpha, beta) in rounds {
        let (affine, half) = (alpha + beta * x, values.len() / 2);
        for i in 0..half {
            values[i] = values[2 * i + 1] + affine * values[2 * i];
        }
        values.truncate(half);
    }
    assert_eq!(values.len(), 1, "a round a lane variable");
    values[0]
}

/// A polynomial in the novel basis at the point whose subspace values are `what`: the native `novel_eval`.
fn novel_eval(coefficients: &[E], what: &[K]) -> E {
    let mut basis = vec![K(1)];
    for &value in what {
        if basis.len() >= coefficients.len() {
            break;
        }
        let doubled: Vec<K> = basis.iter().map(|&b| b * value).collect();
        basis.extend(doubled);
    }
    assert!(
        basis.len() >= coefficients.len(),
        "a subspace value a bit of the indices"
    );
    (coefficients.iter().zip(basis)).fold(E::ZERO, |acc, (&c, b)| acc + c * b)
}

impl Folds {
    fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node whir folds", rows);
        let claim = Ext::committed(&mut t, "claim");
        let [sid, cid, cnt, ret, act] = ["sid", "cid", "cnt", "ret", "act"].map(|name| t.committed(name));
        let [cont, last] = ["cont", "last"].map(|name| t.boolean(name));
        let scalars: [Ext; FOLD_SCALARS] = ["u0", "w", "c0", "c1"].map(|name| Ext::committed(&mut t, name));
        let alpha = Ext::committed(&mut t, "alpha");
        let beta = Ext::committed(&mut t, "beta");
        let [u0, w, c0, c1] = &scalars;
        // `u0 + beta c0 + alpha (u0 + claim + alpha w + beta (c0 + c1))`.
        let products = [
            define(&mut t, "beta c0", &beta.times(c0)),
            define(&mut t, "alpha w", &alpha.times(w)),
            define(&mut t, "beta (c0 + c1)", &beta.times(&c0.plus(c1))),
        ];
        let inner = u0.plus(&claim).plus(&products[1]).plus(&products[2]);
        let claim_next = define(&mut t, "claim'", &u0.plus(&products[0]).plus(&alpha.times(&inner)));
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));

        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        t.pull(
            "whir fold: state",
            [
                vec![c(bus.fd_wire), id],
                claim.coords().to_vec(),
                vec![sid.clone(), cid.clone(), cnt.clone(), ret.clone(), act.clone()],
            ]
            .concat(),
        );
        for (i, scalar) in scalars.iter().enumerate() {
            t.pull(
                format!("whir fold: scalar {i}"),
                [vec![c(bus.scalar), &sid * gpow(i as u64)], scalar.coords().to_vec()].concat(),
            );
        }
        // The fold grind's nonce follows the scalars; `alpha` is the challenge its permutation gives.
        let sid_next = &sid * gpow(FOLD_SCALARS as u64 + 1);
        t.pull(
            "whir fold: alpha",
            [
                vec![c(bus.challenge), cid.clone(), sid_next.clone()],
                alpha.coords().to_vec(),
                vec![c(gpow(u64::from(verifier::FOLD_GRINDING_BITS)))],
            ]
            .concat(),
        );
        t.pull(
            "whir fold: beta",
            [
                vec![c(bus.challenge), &cid * gpow(1), sid_next.clone()],
                beta.coords().to_vec(),
                vec![Expr::one()],
            ]
            .concat(),
        );
        // The level reads the challenges, each named by the folds that follow it.
        t.push(
            "whir fold: challenges",
            [
                vec![c(bus.fd_chal), ret.clone(), cnt.clone()],
                alpha.coords().to_vec(),
                beta.coords().to_vec(),
            ]
            .concat(),
        );
        let after = vec![sid_next, &cid * gpow(2)];
        t.flush(
            Direction::Push,
            "whir fold: next state".into(),
            [
                vec![c(bus.fd_wire), next_id],
                claim_next.coords().to_vec(),
                after.clone(),
                vec![&cnt * g_inv(), ret.clone(), act.clone()],
            ]
            .concat(),
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "whir fold: return".into(),
            [vec![c(bus.fd_ret), ret.clone()], claim_next.coords().to_vec(), after].concat(),
            Some(&last),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            claim,
            sid,
            cid,
            cnt,
            ret,
            act,
            cont,
            last,
            scalars,
            alpha,
            beta,
            products,
            claim_next,
        }
    }

    /// Walk `rounds` folds from `claim` for the level `ret`: the claim past them, and each fold's `alpha` and `beta`.
    #[allow(clippy::too_many_arguments)]
    fn walk(
        &self,
        tr: &Tr,
        grind: &Grind,
        trace: &mut Trace,
        sponge: &mut Sponge,
        next: &mut dyn FnMut() -> E,
        claim: &mut E,
        rounds: usize,
        ret: u64,
    ) -> Vec<(E, E)> {
        let mut challenges = Vec::with_capacity(rounds);
        for round in 0..rounds {
            let left = rounds - round;
            let mut row = trace.row(self.table);
            row.set_ext(&self.claim, *claim);
            row.set(&self.sid, sponge.sid());
            row.set(&self.cid, sponge.cid());
            row.set(&self.cnt, gpow(left as u64).0);
            row.set(&self.ret, ret);
            row.set(&self.act, 1);
            row.set(&self.cont, u64::from(left > 1));
            row.set(&self.last, u64::from(left == 1));
            let scalars: [E; FOLD_SCALARS] = std::array::from_fn(|_| {
                let value = next();
                tr.absorb(grind, trace, sponge, value, false);
                value
            });
            let [u0, w, c0, c1] = scalars;
            let nonce = next();
            let alpha = tr.grind(grind, trace, sponge, nonce, verifier::FOLD_GRINDING_BITS);
            let beta = tr.challenge(grind, trace, sponge);
            let products = [beta * c0, alpha * w, beta * (c0 + c1)];
            *claim = u0 + products[0] + alpha * (u0 + *claim + products[1] + products[2]);
            for (column, &value) in self.scalars.iter().zip(&scalars) {
                row.set_ext(column, value);
            }
            row.set_ext(&self.alpha, alpha);
            row.set_ext(&self.beta, beta);
            for (column, &value) in self.products.iter().zip(&products) {
                row.set_ext(column, value);
            }
            row.set_ext(&self.claim_next, *claim);
            trace.push(self.table, row);
            challenges.push((alpha, beta));
        }
        challenges
    }
}

impl Levels {
    #[allow(clippy::too_many_lines)]
    fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node whir levels", rows);
        let mu = t.committed("mu");
        let [sid, cid, left, ret, act, queries, per_word, depth, folds] = [
            "sid", "cid", "left", "ret", "act", "queries", "per word", "depth", "folds",
        ]
        .map(|name| t.committed(name));
        let root: [Expr; DIGEST] = t.committed_array("root");
        let [first, cont, last] = ["first", "cont", "last"].map(|name| t.boolean(name));
        let claim = Ext::committed(&mut t, "claim");
        let claim_folded = Ext::committed(&mut t, "claim folded");
        let claim_next = Ext::committed(&mut t, "claim next");
        let challenges: [[Ext; 2]; FOLDS[1]] = std::array::from_fn(|follow| {
            ["alpha", "beta"].map(|name| Ext::committed(&mut t, &format!("{name} {follow}")))
        });
        let entries: [Expr; 5] = t.committed_array("entry");
        let counts: [Expr; 3] = t.committed_array("count");
        let pair =
            |t: &mut TableBuilder, name: &str| [t.committed(format!("sid {name}")), t.committed(format!("cid {name}"))];
        let after_folds = pair(&mut t, "folds");
        let after_poly = pair(&mut t, "poly");
        let next_root: [Ext; 2] = std::array::from_fn(|i| Ext::committed(&mut t, &format!("next root {i}")));
        let after_middle = pair(&mut t, "middle");
        let after_queries = pair(&mut t, "queries");
        let after_tail = pair(&mut t, "tail");
        let idle = |e: &Expr| &act + e;

        // The first level folds six times, the others four.
        let [narrow, wide] = FOLDS.map(|folds| gpow(folds as u64));
        t.constrain(&(&(&(&act * narrow) + &(&first * (narrow + wide))) + &folds));
        for pair in &challenges[FOLDS[0]..] {
            for value in pair.iter().flat_map(Ext::coords) {
                t.constrain(&(&idle(&first) * &value));
            }
        }
        // The last level is the row its counter ends on. It reads the final polynomial where the others read the
        // next root and the out-of-domain sample, and hands no claim on.
        t.constrain(&(&last * &(left.clone() + gpow(1))));
        for i in 0..2 {
            t.constrain(&(&cont * &(&after_poly[i] + &after_folds[i])));
            t.constrain(&(&last * &(&after_middle[i] + &after_poly[i])));
        }
        t.constrain(&(&cont * &entries[1]));
        t.constrain(&(&cont * &counts[0]));
        t.constrain(&(&last * &entries[2]));
        t.constrain(&(&last * &counts[1]));
        for value in next_root.iter().chain([&claim_next]).flat_map(Ext::coords) {
            t.constrain(&(&last * &value));
        }

        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        t.pull(
            "whir level: state",
            [
                vec![c(bus.lv_wire), id.clone(), sid.clone(), cid.clone(), left.clone()],
                root.to_vec(),
                vec![first.clone()],
                claim.coords().to_vec(),
                vec![ret.clone(), act.clone()],
            ]
            .concat(),
        );
        // The folds, from the level's claim.
        t.push(
            "whir level: folds",
            [
                vec![c(bus.fd_wire), entries[0].clone()],
                claim.coords().to_vec(),
                vec![sid.clone(), cid.clone(), folds.clone(), id.clone(), Expr::one()],
            ]
            .concat(),
        );
        t.pull(
            "whir level: folds return",
            [
                vec![c(bus.fd_ret), id.clone()],
                claim_folded.coords().to_vec(),
                after_folds.to_vec(),
            ]
            .concat(),
        );
        for (follow, pair) in challenges.iter().enumerate() {
            let tuple = [
                vec![c(bus.fd_chal), id.clone(), c(gpow(follow as u64 + 1))],
                pair.iter().flat_map(Ext::coords).collect(),
            ]
            .concat();
            let gate = (follow >= FOLDS[0]).then_some(&first);
            t.flush(Direction::Pull, format!("whir level: challenges {follow}"), tuple, gate);
        }
        t.flush(
            Direction::Push,
            "whir level: final polynomial".into(),
            Skip::call(
                bus,
                &entries[1],
                after_folds[0].clone(),
                after_folds[1].clone(),
                counts[0].clone(),
                &id,
                4,
            ),
            Some(&last),
        );
        t.flush(
            Direction::Pull,
            "whir level: final polynomial return".into(),
            Skip::returned(bus, &id, 4, &after_poly[0], &after_poly[1]),
            Some(&last),
        );
        for (half, value) in next_root.iter().enumerate() {
            t.flush(
                Direction::Pull,
                format!("whir level: next root {half}"),
                [
                    vec![c(bus.scalar), &after_folds[0] * gpow(half as u64)],
                    value.coords().to_vec(),
                ]
                .concat(),
                Some(&cont),
            );
        }
        t.flush(
            Direction::Push,
            "whir level: middle".into(),
            Skip::call(
                bus,
                &entries[2],
                &after_folds[0] * gpow(2),
                after_folds[1].clone(),
                counts[1].clone(),
                &id,
                2,
            ),
            Some(&cont),
        );
        t.flush(
            Direction::Pull,
            "whir level: middle return".into(),
            Skip::returned(bus, &id, 2, &after_middle[0], &after_middle[1]),
            Some(&cont),
        );
        // The queries. Level 0 is the first row; its leaves are of 64 words.
        t.push(
            "whir level: queries",
            [
                vec![
                    c(bus.bt_wire),
                    entries[3].clone(),
                    after_middle[0].clone(),
                    after_middle[1].clone(),
                    queries.clone(),
                    per_word.clone(),
                    depth.clone(),
                    mu.clone(),
                ],
                root.to_vec(),
                vec![first.clone(), Expr::one(), id.clone(), Expr::one()],
            ]
            .concat(),
        );
        t.pull(
            "whir level: queries return",
            vec![
                c(bus.bt_ret),
                id.clone(),
                after_queries[0].clone(),
                after_queries[1].clone(),
            ],
        );
        t.push(
            "whir level: tail",
            Skip::call(
                bus,
                &entries[4],
                after_queries[0].clone(),
                after_queries[1].clone(),
                counts[2].clone(),
                &id,
                3,
            ),
        );
        t.pull(
            "whir level: tail return",
            Skip::returned(bus, &id, 3, &after_tail[0], &after_tail[1]),
        );
        t.flush(
            Direction::Push,
            "whir level: next state".into(),
            [
                vec![
                    c(bus.lv_wire),
                    next_id,
                    after_tail[0].clone(),
                    after_tail[1].clone(),
                    &left * g_inv(),
                ],
                next_root.iter().flat_map(Ext::coords).collect(),
                vec![Expr::zero()],
                claim_next.coords().to_vec(),
                vec![ret.clone(), act.clone()],
            ]
            .concat(),
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "whir level: return".into(),
            vec![c(bus.lv_ret), ret.clone(), after_tail[0].clone(), after_tail[1].clone()],
            Some(&last),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            sid,
            cid,
            left,
            root,
            first,
            claim,
            ret,
            act,
            cont,
            last,
            entries,
            counts,
            folds,
            claim_folded,
            challenges,
            after_folds,
            after_poly,
            next_root,
            after_middle,
            queries,
            per_word,
            depth,
            mu,
            after_queries,
            after_tail,
            claim_next,
        }
    }
}

impl Bits {
    fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node whir bits", rows);
        let mu = t.committed("mu");
        let [
            sid,
            cid,
            left,
            per_word,
            depth,
            level0,
            first,
            ret,
            act,
            sid_next,
            taken,
            left_next,
            entry,
        ] = [
            "sid", "cid", "left", "per word", "depth", "level 0", "first", "ret", "act", "sid'", "taken", "left'",
            "entry",
        ]
        .map(|name| t.committed(name));
        let root: [Expr; DIGEST] = t.committed_array("root");
        let value = Ext::committed(&mut t, "value");
        let bits: Vec<Expr> = (0..WORD).map(|i| t.boolean(format!("bit {i}"))).collect();
        let used: Vec<Expr> = (0..WORD).map(|i| t.boolean(format!("used {i}"))).collect();
        let [full, cont, last] = ["full", "cont", "last"].map(|name| t.boolean(name));
        // The challenge is its bits, its low limb's first.
        for (half, limb) in [&value.0, &value.1].into_iter().enumerate() {
            let recomposed = (0..64).fold(Expr::zero(), |acc, i| &acc + &(&bits[64 * half + i] * K(1 << i)));
            t.constrain(&(&recomposed + limb));
        }
        // The first challenge of a level comes after the query grind's nonce.
        t.constrain(&(&(&sid * &(&act + &(&first * (K(1) + gpow(1))))) + &sid_next));
        // The row gives a word's worth of queries, or the queries left if they are fewer: more than a word holds
        // would read bits the row has not, and fewer than are left leaves the counter short of its end.
        t.constrain(&(&(&full * &(&taken + &per_word)) + &(&(&act + &full) * &(&taken + &left))));
        t.constrain(&(&(&left_next * &taken) + &left));
        t.constrain(&(&last * &(&left_next + &act)));

        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let base = t.structure("bit base", row_ids(0, BIT_RANGE));
        let state = |id: Expr, sid: Expr, cid: Expr, left: Expr, first: Expr| {
            [
                vec![
                    c(bus.bt_wire),
                    id,
                    sid,
                    cid,
                    left,
                    per_word.clone(),
                    depth.clone(),
                    mu.clone(),
                ],
                root.to_vec(),
                vec![level0.clone(), first, ret.clone(), act.clone()],
            ]
            .concat()
        };
        t.pull(
            "whir bits: state",
            state(id.clone(), sid.clone(), cid.clone(), left.clone(), first.clone()),
        );
        let grind = &act + &(&first * (K(1) + gpow(u64::from(verifier::QUERY_GRINDING_BITS))));
        t.pull(
            "whir bits: challenge",
            [
                vec![c(bus.challenge), cid.clone(), sid_next.clone()],
                value.coords().to_vec(),
                vec![grind],
            ]
            .concat(),
        );
        for (i, (bit, gate)) in bits.iter().zip(&used).enumerate() {
            t.flush(
                Direction::Push,
                format!("whir bits: bit {i}"),
                vec![c(bus.bit), &base * gpow(i as u64), bit.clone()],
                Some(gate),
            );
        }
        t.push(
            "whir bits: queries",
            [
                vec![c(bus.qr_wire), entry.clone(), base.clone(), depth.clone(), mu.clone()],
                root.to_vec(),
                vec![level0.clone(), taken.clone(), id.clone(), Expr::one()],
            ]
            .concat(),
        );
        t.pull("whir bits: queries return", vec![c(bus.qr_ret), id]);
        t.flush(
            Direction::Push,
            "whir bits: next state".into(),
            state(
                next_id,
                sid_next.clone(),
                &cid * gpow(1),
                left_next.clone(),
                Expr::zero(),
            ),
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "whir bits: return".into(),
            vec![c(bus.bt_ret), ret.clone(), sid_next.clone(), &cid * gpow(1)],
            Some(&last),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            sid,
            cid,
            left,
            per_word,
            depth,
            mu,
            root,
            level0,
            first,
            ret,
            act,
            value,
            bits,
            used,
            sid_next,
            full,
            taken,
            left_next,
            entry,
            cont,
            last,
        }
    }
}

impl Queries {
    fn build(tables: &mut Vec<TableKind>, shared: &SharedChannels, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node whir queries", rows);
        let [key, depth, mu, level0, cnt, ret, act, leaf, top, x, blocks, key_next] = [
            "key", "depth", "mu", "level 0", "cnt", "ret", "act", "leaf", "top", "x", "blocks", "key'",
        ]
        .map(|name| t.committed(name));
        let root: [Expr; DIGEST] = t.committed_array("root");
        let entries: [Expr; 3] = t.committed_array("entry");
        let lanes: [Expr; READ] = t.committed_array("top lane");
        let [cont, last] = ["cont", "last"].map(|name| t.boolean(name));
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));
        // A leaf of level 0 is 64 words, four blocks; a deeper one 32 words, two blocks.
        let [narrow, wide] = BLOCKS.map(gpow);
        t.constrain(&(&(&(&act * narrow) + &(&level0 * (narrow + wide))) + &blocks));
        // The next query's bits follow this one's.
        t.constrain(&(&(&key * &depth) + &key_next));
        // The path ends at the level's root.
        for (lane, word) in lanes.iter().zip(&root) {
            t.constrain(&(lane + word));
        }

        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let state = |id: Expr, key: Expr, cnt: Expr| {
            [
                vec![c(bus.qr_wire), id, key, depth.clone(), mu.clone()],
                root.to_vec(),
                vec![level0.clone(), cnt, ret.clone(), act.clone()],
            ]
            .concat()
        };
        t.pull("whir query: state", state(id.clone(), key.clone(), cnt.clone()));
        t.push(
            "whir query: leaf",
            vec![
                c(bus.lf_wire),
                entries[0].clone(),
                blocks.clone(),
                level0.clone(),
                id.clone(),
                Expr::one(),
                Expr::one(),
            ],
        );
        t.pull("whir query: leaf return", vec![c(bus.lf_ret), id.clone(), leaf.clone()]);
        // The path, from the leaf's digest; it adds the position up from zero, bit 0 first.
        t.push(
            "whir query: path",
            vec![
                c(bus.mk_wire),
                entries[1].clone(),
                leaf.clone(),
                key.clone(),
                depth.clone(),
                id.clone(),
                Expr::one(),
                Expr::zero(),
                Expr::one(),
            ],
        );
        t.pull(
            "whir query: path return",
            vec![c(bus.mk_ret), id.clone(), top.clone(), x.clone()],
        );
        keccak_output_part(&mut t, &shared.keccak, "whir query: top", &top, 0, &lanes[..2], None);
        keccak_output_part(&mut t, &shared.keccak, "whir query: top", &top, 1, &lanes[2..], None);
        // The subspace values of the query's point.
        t.push(
            "whir query: subspace",
            vec![
                c(bus.qg_wire),
                entries[2].clone(),
                x.clone(),
                mu.clone(),
                id,
                Expr::one(),
            ],
        );
        t.flush(
            Direction::Push,
            "whir query: next state".into(),
            state(next_id, key_next.clone(), &cnt * g_inv()),
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "whir query: return".into(),
            vec![c(bus.qr_ret), ret.clone()],
            Some(&last),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            key,
            depth,
            mu,
            root,
            level0,
            cnt,
            ret,
            act,
            entries,
            leaf,
            top,
            x,
            lanes,
            blocks,
            key_next,
            cont,
            last,
        }
    }
}

impl Paths {
    fn build(
        tables: &mut Vec<TableKind>,
        shared: &SharedChannels,
        bus: &Bus,
        requests: &mut Requests,
        rows: Count,
    ) -> Self {
        let base = requests.take();
        let mut t = TableBuilder::new("node whir paths", rows);
        let [child, key, cnt, ret, act, x, power, x_next] =
            ["child", "key", "cnt", "ret", "act", "x", "power", "x'"].map(|name| t.committed(name));
        let node: [Expr; READ] = t.committed_array("node");
        let sibling: [Expr; DIGEST] = t.committed_array("sibling");
        let [bit, cont, last] = ["bit", "cont", "last"].map(|name| t.boolean(name));
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));
        // The position, as an element of `K`: bit `l` weighs `x^l`, the word `1 << l`.
        t.constrain(&(&(&x + &(&bit * &power)) + &x_next));

        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let req = t.structure("req", row_ids(base, 1));
        t.pull(
            "whir path: state",
            vec![
                c(bus.mk_wire),
                id,
                child.clone(),
                key.clone(),
                cnt.clone(),
                ret.clone(),
                act.clone(),
                x.clone(),
                power.clone(),
            ],
        );
        // The node is the digest of the call below: the leaf's last block, or the level below's pair.
        keccak_output_part(&mut t, &shared.keccak, "whir path: node", &child, 0, &node[..2], None);
        keccak_output_part(&mut t, &shared.keccak, "whir path: node", &child, 1, &node[2..], None);
        t.pull("whir path: bit", vec![c(bus.bit), key.clone(), bit.clone()]);
        // The pair, the node on the side its position's bit says.
        let swap: [Expr; DIGEST] = std::array::from_fn(|i| &bit * &(&node[i] + &sibling[i]));
        let message: Vec<Expr> = (0..DIGEST)
            .map(|i| &node[i] + &swap[i])
            .chain((0..DIGEST).map(|i| &sibling[i] + &swap[i]))
            .collect();
        keccak_inputs(
            &mut t,
            &shared.keccak,
            "whir path: pair",
            &req,
            &one_block_expr(&message),
            None,
        );
        t.flush(
            Direction::Push,
            "whir path: next state".into(),
            vec![
                c(bus.mk_wire),
                next_id,
                req.clone(),
                &key * gpow(1),
                &cnt * g_inv(),
                ret.clone(),
                act.clone(),
                x_next.clone(),
                &power * K(2),
            ],
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "whir path: return".into(),
            vec![c(bus.mk_ret), ret.clone(), req, x_next.clone()],
            Some(&last),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            requests: base,
            child,
            key,
            cnt,
            ret,
            act,
            x,
            power,
            x_next,
            node,
            sibling,
            bit,
            cont,
            last,
        }
    }
}

impl Subspace {
    fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        // A row's place in its query's group is its index's low bits: the table is at least a group tall.
        let mut t = TableBuilder::with_height("node whir subspace", rows, GROUP_LOG);
        let [basis, what, basis_next, cnt, ret, act] =
            ["basis", "what", "basis'", "cnt", "ret", "act"].map(|name| t.committed(name));
        // The subspace's roots and their inverses, by the row's place: the native `Subspace::at`.
        let roots = verifier::subspace_roots(GROUP - 1);
        let inverses: Vec<K> = roots.iter().map(|root| root.inv()).collect();
        let root = t.structure("root", verifier::circuit::Structure::by_low_bits(&roots));
        let inverse = t.structure("inverse", verifier::circuit::Structure::by_low_bits(&inverses));
        t.constrain(&(&(&basis * &inverse) + &what));
        t.constrain(&(&(&(&basis * &basis) + &(&root * &basis)) + &basis_next));

        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        // Every row but a group's last hands the recurrence on.
        let not_end = t.structure(
            "not end",
            verifier::circuit::Recipe::constant(K(1)) + verifier::circuit::Recipe::pattern(GROUP as u64 - 1, GROUP_LOG),
        );
        t.pull(
            "whir subspace: state",
            vec![c(bus.qg_wire), id, basis.clone(), cnt.clone(), ret.clone(), act.clone()],
        );
        t.flush(
            Direction::Push,
            "whir subspace: next state".into(),
            vec![
                c(bus.qg_wire),
                next_id,
                basis_next.clone(),
                &cnt * g_inv(),
                ret.clone(),
                act.clone(),
            ],
            Some(&not_end),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            basis,
            what,
            basis_next,
            cnt,
            ret,
            act,
        }
    }

    /// The group of the query `ret` at the point `x`: its subspace values, a row each.
    fn walk(&self, trace: &mut Trace, x: K, mu: usize, ret: u64) -> Vec<K> {
        assert_eq!(
            trace.len(self.table) % GROUP,
            0,
            "a group starts at a multiple of its rows"
        );
        let roots = verifier::subspace_roots(GROUP - 1);
        let mut basis = x;
        let mut values = Vec::with_capacity(GROUP);
        for (i, &root) in roots.iter().enumerate() {
            let what = basis * root.inv();
            let next = basis.square() + root * basis;
            let mut row = trace.row(self.table);
            row.set(&self.basis, basis.0);
            row.set(&self.what, what.0);
            row.set(&self.basis_next, next.0);
            // The counter is `g^(mu - i)`: one on the row of the value past the last coordinate, `what[mu]`.
            let exponent = if i <= mu {
                (mu - i) as u64
            } else {
                u64::MAX - (i - mu) as u64
            };
            row.set(&self.cnt, gpow(exponent).0);
            row.set(&self.ret, ret);
            row.set(&self.act, 1);
            trace.push(self.table, row);
            values.push(what);
            basis = next;
        }
        values
    }
}

impl Leaves {
    fn build(
        tables: &mut Vec<TableKind>,
        shared: &SharedChannels,
        bus: &Bus,
        requests: &mut Requests,
        rows: Count,
    ) -> Self {
        let base = requests.take();
        let mut t = TableBuilder::new("node whir leaves", rows);
        let [cnt, level0, ret, act, first] = ["cnt", "level 0", "ret", "act", "first"].map(|name| t.committed(name));
        let message: [Expr; RATE_LANES] = t.committed_array("m");
        let state: [Expr; STATE_LANES] = t.committed_array("state");
        let [not_first, last_wide, last_narrow, cont, last] =
            ["not first", "last of 64", "last of 32", "cont", "last"].map(|name| t.boolean(name));
        t.constrain(&(&(&not_first + &first) + &act));
        for lane in &state {
            t.constrain(&(&first * lane));
        }
        // The last block: 13 words of a leaf of 64 or 15 of a leaf of 32, then the padding.
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));
        t.constrain(&(&(&last + &last_wide) + &last_narrow));
        t.constrain(&(&last_wide * &(&act + &level0)));
        t.constrain(&(&last_narrow * &level0));
        t.constrain(&(&last_wide * &(message[13].clone() + K(PAD_FIRST))));
        t.constrain(&(&last_wide * &message[14]));
        t.constrain(&(&last_wide * &message[15]));
        t.constrain(&(&last_narrow * &(message[15].clone() + K(PAD_FIRST))));
        t.constrain(&(&last * &(message[RATE_LANES - 1].clone() + K(PAD_LAST))));

        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let req = t.structure("req", row_ids(base, 1));
        let prev_req = t.structure("previous req", row_ids(base - 1, 1));
        let state_tuple = |id: Expr, cnt: Expr, first: Expr| {
            vec![c(bus.lf_wire), id, cnt, level0.clone(), ret.clone(), act.clone(), first]
        };
        t.pull("whir leaf: state", state_tuple(id, cnt.clone(), first.clone()));
        let input: [Expr; STATE_LANES] = std::array::from_fn(|l| match message.get(l) {
            Some(m) => &state[l] + m,
            None => state[l].clone(),
        });
        keccak_inputs(&mut t, &shared.keccak, "whir leaf: block", &req, &input, None);
        keccak_outputs(
            &mut t,
            &shared.keccak,
            "whir leaf: state",
            &prev_req,
            &CallOutput::Full(Box::new(state.clone())),
            Some(&not_first),
        );
        t.flush(
            Direction::Push,
            "whir leaf: next state".into(),
            state_tuple(next_id, &cnt * g_inv(), Expr::zero()),
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "whir leaf: return".into(),
            vec![c(bus.lf_ret), ret.clone(), req],
            Some(&last),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            requests: base,
            cnt,
            level0,
            ret,
            act,
            first,
            message,
            state,
            not_first,
            last_wide,
            last_narrow,
            cont,
            last,
        }
    }

    /// Hash a leaf's words for the query `ret`: the request identifier of its last block's call, and that call's
    /// output, whose first four lanes are the leaf's digest.
    fn walk(&self, trace: &mut Trace, words: &[K], level0: bool, ret: u64) -> (u64, [u64; STATE_LANES]) {
        let blocks = words.len() / RATE_LANES + 1;
        assert_eq!(
            blocks as u64,
            BLOCKS[usize::from(level0)],
            "a leaf of 64 words or of 32"
        );
        let mut stream: Vec<u64> = words.iter().map(|w| w.0).collect();
        stream.resize(blocks * RATE_LANES, 0);
        stream[words.len()] ^= PAD_FIRST;
        stream[blocks * RATE_LANES - 1] ^= PAD_LAST;
        let mut state = [0u64; STATE_LANES];
        let mut req = 0;
        for (b, block) in stream.chunks(RATE_LANES).enumerate() {
            let end = b + 1 == blocks;
            req = gpow(self.requests + trace.len(self.table) as u64).0;
            let mut row = trace.row(self.table);
            row.set(&self.cnt, gpow((blocks - b) as u64).0);
            row.set(&self.level0, u64::from(level0));
            row.set(&self.ret, ret);
            row.set(&self.act, 1);
            row.set(&self.first, u64::from(b == 0));
            row.set(&self.not_first, u64::from(b > 0));
            row.set(&self.cont, u64::from(!end));
            row.set(&self.last, u64::from(end));
            row.set(&self.last_wide, u64::from(end && level0));
            row.set(&self.last_narrow, u64::from(end && !level0));
            let mut input = state;
            for (l, (column, &lane)) in self.message.iter().zip(block).enumerate() {
                row.set(column, lane);
                input[l] ^= lane;
            }
            for (column, &lane) in self.state.iter().zip(&state) {
                row.set(column, lane);
            }
            state = trace.call(req, input, true, !end);
            trace.push(self.table, row);
        }
        (req, state)
    }
}
