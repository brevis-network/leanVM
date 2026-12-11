//! WHIR's levels in the node: what a level reads, the queries it cuts from its challenges, and each query's leaf and
//! Merkle path to the level's root.
//!
//! A fold row is one fold: the four scalars it reads, its two challenges, and the claim it leaves.
//! A level row calls its folds, walks its out-of-domain sample, reads the next level's root, and hands its queries
//! to the bit rows.
//! A bit row is one challenge the queries are cut from: its 128 bits, pushed one by one to whoever reads them.
//! A query row takes its position's bits from them, a path row a bit a level, and the leaf rows hash the leaf the
//! path starts from.
//! A query's path ends in a digest the query row compares with the level's root.
//!
//! A path row also adds up its query's position from the bits, the point `x` the query is at, and the subspace
//! rows turn `x` into the values the folds and the weights read: 32 rows a query, so that a row's index tells which
//! value it holds and the constants of the recurrence are structure columns.
//!
//! A query row then folds its leaf by the level's challenges, adds the folded polynomial's high part at `x`, and
//! adds the result, under its power of `lambda`, to the level's sum: what the next level's claim takes.
//! A level's challenges, its high part, `lambda` and the running sum ride beside the rows' states, from the level
//! row down the bit rows to each one's queries and back.
//!
//! A level's query count, the queries a challenge gives, the bits of a query, the variables its folds leave and
//! whether it is the last are WHIR's configuration at the child's rate and stack: the level's row reads them among
//! the node's kinds, by the rate, the stack and the level.
//!
//! Not checked: the zero words a level-0 leaf leads with, for the lanes the commitment leaves out. No stacked claim
//! but the out-of-domain one weighs those lanes, and WHIR proves its claims for any 64 lanes: the node accepts a
//! commitment with other words there, which the native verifier refuses, and what that commitment's proof claims of
//! the placed words holds.

use keccak256::STATE_LANES;
use verifier::circuit::{
    CallOutput, Count, Direction, Expr, TableBuilder, TableKind, keccak_inputs, keccak_output_part, keccak_outputs,
};

use super::gpow;
use verifier::{E, K, MerklePath};

use super::eq::EqProducts;
use super::ext::{Ext, Row, assert_eq, define};
use super::kinds::{self, Entry, Kinds};
use super::rounds::Plain;
use super::script::LevelScript;
use super::transcript::{Grind, Sponge, Tr};
use super::{Bus, Relay, Trace, g_inv, next_ids, row_ids};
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
/// Words of a leaf of a level after the first, and of the first.
const WORDS: [usize; 2] = [32, 64];
/// The folds whose challenges the first of the tuples beside a state carries, the last folds of a level.
const SIDE_FOLDS: usize = 3;
/// The exponent the identifiers of the table of queries of 64 words start from, clear of the other table's.
const WIDE_IDS: u64 = 1 << 40;
/// The lanes of a block a leaf row pushes first.
const HEAD_LANES: usize = 9;
/// The exponent the identifiers of the last sumchecks' points start from, a range a level row: past every child's
/// identifiers, which are below `2^62`.
const TAIL_IDS: u64 = (1 << 62) + (1 << 56);
/// The identifiers a level row keeps for its last sumcheck's point.
const TAIL_RANGE: u64 = 256;
/// The exponent that sets a level row's returns from the `eq` products and the plain rounds apart from a child
/// row's.
const SINK_RET: u64 = 1 << 47;
/// The least variables WHIR's last level leaves, and the most.
const RESIDUAL: [usize; 2] = [2, verifier::RESIDUAL_MAX_LOG];
/// Coefficients of the final polynomial at most: one a point of the residual cube, and one a fold of the level.
const POLY: usize = (1 << RESIDUAL[1]) + FOLDS[0];
/// Coefficients of the final polynomial one tuple beside a state carries.
const POLY_SIDE: usize = 6;
/// The subspace values a query reads by their place: the bits of an index of the final polynomial.
const PLACES: usize = 6;

const _: () = assert!(POLY <= 1 << PLACES && RESIDUAL[1] == RESIDUAL[0] + 3);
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
    entries: [Expr; 4],
    folds: Expr,
    claim_folded: Ext,
    /// The level's entry among the node's kinds, and the count the row reads it under.
    key: Expr,
    key_reads: Expr,
    /// The folds' challenges, `alpha` then `beta`, by how many folds follow.
    challenges: [[Ext; 2]; FOLDS[1]],
    after_folds: [Expr; 2],
    /// The final polynomial's coefficients, and whether the residual has at least 3, at least 4, and 5 variables.
    poly: Vec<Ext>,
    residual: [Expr; 3],
    after_poly: [Expr; 2],
    next_root: [Ext; 2],
    /// The folded polynomial's high part, a coefficient a fold.
    high: [Ext; FOLDS[1]],
    sid_high: Expr,
    after_middle: [Expr; 2],
    ood: Ext,
    sid_queries: Expr,
    queries: Expr,
    per_word: Expr,
    depth: Expr,
    mu: Expr,
    after_queries: [Expr; 2],
    lambda: Ext,
    after_tail: [Expr; 2],
    batched: Ext,
    weight_end: Ext,
    products: [Ext; 2],
    claim_next: Ext,
    claim_end: Ext,
    /// Where the last point's coordinates are on the relay channel: past the levels before, and past this one's.
    /// The channel holds the point in the stack's order of variables, the first level's coordinates last: that
    /// level's own are before `pid_top`.
    pid_in: Expr,
    pid: Expr,
    pid_top: Expr,
    /// How often each `alpha` was read, by how many folds follow.
    alpha_reads: [Expr; FOLDS[1]],
    /// The last sumcheck's challenges, and how often each was read.
    tail: [Ext; RESIDUAL[1]],
    tail_reads: [Expr; RESIDUAL[1]],
    /// The weights the out-of-domain claim and the queries' claims leave at the last point.
    ood_weight: Ext,
    query_weight: Ext,
    /// The weights the claims before this level left at the last point, the stacked claims' first, and with this
    /// level's.
    glued: Ext,
    glued_next: Ext,
    /// The last check: the kernel of the last sumcheck's point, the final polynomial's value there, and its product
    /// with the weights.
    tail_kernel: Vec<Ext>,
    final_value: Ext,
    terminal: Ext,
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
    deeper: Expr,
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
    challenges: [[Ext; 2]; FOLDS[1]],
    high: [Ext; FOLDS[1]],
    lambda: Ext,
    acc: Ext,
    weight: Ext,
    acc_out: Ext,
    weight_out: Ext,
    /// Where the last point's coordinates past the level start, and the queries' weight there, before the row's
    /// queries and after.
    pid: Expr,
    wacc: Ext,
    wacc_out: Ext,
    fin: Expr,
    poly: Vec<Ext>,
}

/// A queries' table: a row a query, of leaves of 32 words or of 64.
#[derive(Clone, Debug)]
pub struct Queries {
    /// Its index among the circuit's tables.
    pub table: usize,
    wide: bool,
    key: Expr,
    depth: Expr,
    mu: Expr,
    root: [Expr; DIGEST],
    cnt: Expr,
    ret: Expr,
    act: Expr,
    entries: [Expr; 3],
    leaf: Expr,
    top: Expr,
    x: Expr,
    lanes: [Expr; READ],
    key_next: Expr,
    cont: Expr,
    last: Expr,
    words: Vec<Expr>,
    /// The folds' challenges, `alpha` then `beta`, by how many folds follow.
    challenges: Vec<[Ext; 2]>,
    high: Vec<Ext>,
    lambda: Ext,
    acc: Ext,
    weight: Ext,
    /// The subspace values by their place, then the one past the last coordinate.
    what: Vec<Expr>,
    fin: Expr,
    /// In the table of 32 words: the final polynomial's coefficients, the products of subspace values its basis
    /// takes, by index, and its value at the query.
    poly: Vec<Ext>,
    powers: Vec<Option<Expr>>,
    poly_value: Option<Ext>,
    /// Each fold's `alpha + beta x`, by fold.
    affine: Vec<Ext>,
    /// What each fold leaves, by fold.
    folded: Vec<Vec<Ext>>,
    /// The products of subspace values the novel basis takes past the values themselves.
    basis: Vec<Expr>,
    novel: Ext,
    term: Ext,
    acc_next: Ext,
    weight_next: Ext,
    /// Where the last point's coordinates past the level start; the queries' weight there before this one; this
    /// one's, which its subspace rows multiply; and the weight after.
    pid: Expr,
    wacc: Ext,
    induced: Ext,
    wacc_next: Ext,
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
    top: Expr,
    /// Whether the query's claim leaves a weight and the row is not past its coordinates, and whether the row is
    /// one of the coordinates: it then reads the last point's and multiplies its factor in.
    alive: Expr,
    live: Expr,
    pid: Expr,
    reads: Expr,
    coordinate: Ext,
    term: Ext,
    product: Ext,
    product_next: Ext,
    /// The subspace's roots and their inverses, a pair a row of a group.
    constants: Vec<(K, K)>,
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
    /// The queries, of leaves of 32 words then of 64.
    pub queries: [Queries; 2],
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

/// The tuples beside a state, to the row `id`: the folds' challenges by how many folds follow them, the last three
/// folds' then the others'; the high part's coefficients; `lambda` with the running sum and weight, whether the
/// level is the last, and `more`; then the final polynomial's coefficients, six a tuple, where `poly` holds them.
#[allow(clippy::too_many_arguments)]
fn side(
    channels: &[K],
    id: &Expr,
    challenges: &[[Ext; 2]],
    high: &[Ext],
    lambda: &Ext,
    acc: &Ext,
    weight: &Ext,
    fin: &Expr,
    more: &[Expr],
    poly: &[Ext],
) -> Vec<Vec<Expr>> {
    let pairs = |folds: &[[Ext; 2]]| -> Vec<Expr> { folds.iter().flatten().flat_map(Ext::coords).collect() };
    let flat = |values: &[Ext]| -> Vec<Expr> { values.iter().flat_map(Ext::coords).collect() };
    let lead = |k: usize| vec![c(channels[k]), id.clone()];
    let mut tuples = vec![
        [lead(0), pairs(&challenges[..SIDE_FOLDS])].concat(),
        [lead(1), pairs(&challenges[SIDE_FOLDS..])].concat(),
        [lead(2), flat(high)].concat(),
        [
            lead(3),
            lambda.coords().to_vec(),
            acc.coords().to_vec(),
            weight.coords().to_vec(),
            vec![fin.clone()],
            more.to_vec(),
        ]
        .concat(),
    ];
    for (k, coefficients) in poly.chunks(POLY_SIDE).enumerate() {
        tuples.push([lead(4 + k), flat(coefficients)].concat());
    }
    tuples
}

/// The fields of a level's entry: `g` to its queries, to the queries a challenge gives, to the bits of a query and to
/// the variables its folds leave, and whether it is the last level.
fn level_fields(queries: usize, depth: usize, mu: usize, last: bool) -> [K; kinds::FIELDS] {
    [
        gpow(queries as u64),
        gpow((WORD / depth) as u64),
        gpow(depth as u64),
        gpow(mu as u64),
        K(u64::from(last)),
        K(0),
    ]
}

/// WHIR's configuration as entries of the node's kinds: one a level, of every rate and stack the verifier admits.
///
/// # Panics
///
/// If the verifier has no configuration for a rate and a stack it admits.
pub fn level_entries() -> Vec<Entry> {
    let mut entries = Vec::new();
    for log_inv_rate in verifier::MIN_LOG_INV_RATE..=verifier::MAX_LOG_INV_RATE {
        for stack_log in verifier::MIN_STACKED_LOG..=verifier::MAX_STACKED_LOG {
            let Ok(config) = verifier::derive_config(stack_log, log_inv_rate) else {
                panic!("a configuration for every admitted shape");
            };
            let last = config.folds.len() - 1;
            let mut mu = stack_log;
            for (level, (&fold, &rate)) in config.folds.iter().zip(&config.log_inv_rates).enumerate() {
                mu -= fold;
                entries.push(Entry {
                    at: kinds::level(log_inv_rate, level, stack_log),
                    fields: level_fields(config.queries[level], mu + rate, mu, level == last),
                });
            }
        }
    }
    entries
}

/// A challenge a level's queries are cut from, as the transcript gave it.
#[derive(Clone, Copy, Debug)]
struct Sample {
    sid: u64,
    cid: u64,
    sid_next: u64,
    value: E,
}

/// What a level's queries fold by: each fold's `alpha` and `beta` in the folds' order, the folded polynomial's high
/// part, and `lambda`; and what the last level's fold to.
#[derive(Clone, Debug)]
struct Constants {
    rounds: Vec<(E, E)>,
    high: Vec<E>,
    lambda: E,
    /// Whether the level is the last, and then the final polynomial's coefficients, zero past the ones it has.
    last: bool,
    poly: Vec<E>,
}

impl Whir {
    /// The eight tables, their rows `rows` in the order levels, bits, queries of 32 words, paths, leaves, folds,
    /// subspace, queries of 64 words.
    pub fn build(
        tables: &mut Vec<TableKind>,
        shared: &SharedChannels,
        bus: &Bus,
        requests: &mut Requests,
        rows: [Count; 8],
    ) -> Self {
        let [levels, bits, narrow, paths, leaves, folds, subspace, wide] = rows;
        Self {
            levels: Levels::build(tables, bus, levels),
            bits: Bits::build(tables, bus, bits),
            queries: [
                Queries::build(tables, shared, bus, narrow, false),
                Queries::build(tables, shared, bus, wide, true),
            ],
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
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn walk(
        &self,
        products: &EqProducts,
        plain: &Plain,
        tr: &Tr,
        grind: &Grind,
        trace: &mut Trace,
        sponge: &mut Sponge,
        next: &mut dyn FnMut() -> E,
        script: &[LevelScript],
        openings: &[Vec<MerklePath>],
        mut root: [u64; DIGEST],
        mut claim: E,
        relay: &mut Relay,
        stacked: E,
        ret: u64,
        (config, log_inv_rate, stack_log): (&Kinds, usize, usize),
    ) -> usize {
        assert_eq!(script.len(), openings.len(), "an opening a level");
        let lv = &self.levels;
        // The last point, the relay's, is every fold's `alpha`, then the last sumcheck's challenges: the levels give
        // it as the walk goes, and the claims they leave read its later coordinates before the walk reaches them.
        let mut alphas: Vec<E> = Vec::new();
        let mut tail: Vec<E> = Vec::new();
        // The weights the claims leave at the last point: the stacked claims', `stacked`, then each level's.
        let mut glued = stacked;
        for (level, (l, paths)) in script.iter().zip(openings).enumerate() {
            let level0 = level == 0;
            assert_eq!(l.rounds, FOLDS[usize::from(level0)], "six folds, then four a level");
            let z = trace.len(lv.table) as u64;
            let id = gpow(z).0;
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
            row.set_ext(&lv.glued, glued);
            let counters = |row: &mut Row, columns: &[Expr; 2], sponge: &Sponge| {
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
            // The relay holds the point in the stack's order, the first level's coordinates last: the coordinates
            // past a level start `lanes` before where the transcript has them.
            let lanes = FOLDS[1] as u64;
            row.set(
                &lv.pid_in,
                (gpow(sponge.base + alphas.len() as u64) * gpow(u64::MAX - lanes)).0,
            );
            if level0 {
                row.set(&lv.pid_top, relay.id(relay.values.len()));
            }
            alphas.extend(rounds.iter().map(|&(alpha, _)| alpha));
            let past = alphas.len() - FOLDS[1];
            row.set(&lv.pid, relay.id(past));
            // Past the next root's two scalars and the high part's, where a level that has them reads them.
            row.set(&lv.sid_high, sponge.scalar_id(sponge.scalars + 2 + l.rounds as u64));

            // The final polynomial on the last level; elsewhere the next root, the folded polynomial's high part
            // and the out-of-domain sample.
            let mut poly = vec![E::ZERO; POLY];
            if !l.root {
                assert!(
                    (RESIDUAL[0]..=RESIDUAL[1]).contains(&l.mu),
                    "a residual of two to five variables"
                );
                assert_eq!(l.poly, (1 << l.mu) + l.rounds, "a coefficient a point, then one a fold");
                for (coefficient, column) in poly.iter_mut().zip(&lv.poly).take(l.poly) {
                    *coefficient = read(tr, grind, trace, sponge, next);
                    row.set_ext(column, *coefficient);
                }
                for (more, column) in lv.residual.iter().enumerate() {
                    row.set(column, u64::from(l.mu > RESIDUAL[0] + more));
                }
            }
            counters(&mut row, &lv.after_poly, sponge);
            let mut next_root = root;
            let mut high = vec![E::ZERO; l.rounds];
            let mut ood = E::ZERO;
            let mut ood_weight = E::ZERO;
            if l.root {
                for (half, column) in lv.next_root.iter().enumerate() {
                    let value = read(tr, grind, trace, sponge, next);
                    row.set_ext(column, value);
                    next_root[2 * half..2 * half + 2].copy_from_slice(&[value.c0, value.c1]);
                }
                for (coefficient, column) in high.iter_mut().zip(&lv.high) {
                    *coefficient = read(tr, grind, trace, sponge, next);
                    row.set_ext(column, *coefficient);
                }
                // The out-of-domain point: its first challenge is the one its grind's permutation gives. Its claim
                // leaves a weight at the last point, against the coordinates past this level's.
                let cid = sponge.cid();
                let nonce = next();
                let mut at = vec![tr.grind(grind, trace, sponge, nonce, verifier::OOD_GRINDING_BITS)];
                at.extend((1..l.mu).map(|_| tr.challenge(grind, trace, sponge)));
                row.set(&lv.entries[1], gpow(trace.len(products.table) as u64).0);
                ood_weight = products.walk(
                    trace,
                    relay,
                    &at,
                    cid,
                    sponge.sid(),
                    verifier::OOD_GRINDING_BITS,
                    past,
                    gpow(SINK_RET + z).0,
                );
                row.set_ext(&lv.ood_weight, ood_weight);
            }
            counters(&mut row, &lv.after_middle, sponge);
            if l.root {
                ood = read(tr, grind, trace, sponge, next);
                row.set_ext(&lv.ood, ood);
            }
            row.set(&lv.sid_queries, sponge.sid());

            // The queries' challenges, then `lambda` or the last level's sumcheck: the transcript first, since the
            // queries' rows take `lambda`, which is drawn after them.
            let per_word = WORD / l.depth;
            row.set(&lv.queries, gpow(l.count as u64).0);
            row.set(&lv.per_word, gpow(per_word as u64).0);
            row.set(&lv.depth, gpow(l.depth as u64).0);
            row.set(&lv.mu, gpow(l.mu as u64).0);
            let (key, key_reads, fields) = config.take(trace, kinds::level(log_inv_rate, level, stack_log));
            assert_eq!(
                fields,
                level_fields(l.count, l.depth, l.mu, !l.root),
                "the level's configuration"
            );
            row.set(&lv.key, key);
            row.set(&lv.key_reads, key_reads);
            row.set(&lv.entries[2], gpow(trace.len(self.bits.table) as u64).0);
            assert_eq!(paths.len(), l.count, "a path a query");
            let samples: Vec<Sample> = (0..l.samples)
                .map(|sample| {
                    let (sid, cid) = (sponge.sid(), sponge.cid());
                    // The first challenge is the one the query grind's permutation gives.
                    let value = if sample == 0 {
                        let nonce = next();
                        tr.grind(grind, trace, sponge, nonce, verifier::QUERY_GRINDING_BITS)
                    } else {
                        tr.challenge(grind, trace, sponge)
                    };
                    Sample {
                        sid,
                        cid,
                        sid_next: sponge.sid(),
                        value,
                    }
                })
                .collect();
            counters(&mut row, &lv.after_queries, sponge);
            let mut lambda = E::ZERO;
            if l.root {
                lambda = tr.challenge(grind, trace, sponge);
                row.set_ext(&lv.lambda, lambda);
            } else {
                // The last sumcheck, from the folded claim: its challenges are the last point's last coordinates.
                let point = TAIL_IDS + TAIL_RANGE * z;
                let mut end = claim;
                row.set(&lv.entries[3], gpow(trace.len(plain.table) as u64).0);
                tail = plain.walk(
                    tr,
                    grind,
                    trace,
                    sponge,
                    next,
                    &mut end,
                    l.mu,
                    false,
                    point,
                    gpow(SINK_RET + z).0,
                );
                row.set_ext(&lv.claim_end, end);
                for (column, &challenge) in lv.tail.iter().zip(&tail) {
                    row.set_ext(column, challenge);
                }
                // The last check: the final polynomial at the sumcheck's point, under the weights, is the claim
                // the sumcheck left.
                let mut padded = tail.clone();
                padded.resize(RESIDUAL[1], E::ZERO);
                let (kernel, cells) = super::weights::kernel_values(E::ONE, &padded);
                for (column, &cell) in lv.tail_kernel.iter().zip(&cells) {
                    row.set_ext(column, cell);
                }
                let value = (kernel.iter().zip(&poly)).fold(E::ZERO, |sum, (&weight, &value)| sum + weight * value);
                row.set_ext(&lv.final_value, value);
                row.set_ext(&lv.terminal, glued * value);
                assert_eq!(glued * value, end, "WHIR's last check");
            }
            counters(&mut row, &lv.after_tail, sponge);

            // The queries' rows: what each folds to, and the level's sum of them.
            let constants = Constants {
                rounds,
                high,
                lambda,
                last: !l.root,
                poly,
            };
            let (batched, weight_end, query_weight) =
                self.fill_queries(trace, l, paths, root, level0, id, &samples, &constants, relay, past);
            row.set_ext(&lv.batched, batched);
            row.set_ext(&lv.weight_end, weight_end);
            row.set_ext(&lv.query_weight, query_weight);
            if l.root {
                glued += lambda * ood_weight + lambda * lambda * query_weight;
            }
            row.set_ext(&lv.glued_next, glued);
            let products = [lambda * ood, lambda * lambda];
            row.set_ext(&lv.products[0], products[0]);
            row.set_ext(&lv.products[1], products[1]);
            claim += products[0] + products[1] * batched;
            row.set_ext(&lv.claim_next, claim);
            trace.push(lv.table, row);
            root = next_root;
        }

        let point = [alphas, tail].concat();
        assert_eq!(
            [&point[FOLDS[1]..], &point[..FOLDS[1]]].concat(),
            relay.values,
            "the point the native verifier ended on, the first level's coordinates last"
        );
        trace.len(lv.table) - script.len()
    }

    /// Close the last point's coordinates once every reader has read: each level's row, the first at `first_row`,
    /// takes its coordinates back under the count their readers left.
    pub fn close(&self, trace: &mut Trace, relay: &Relay, script: &[LevelScript], first_row: usize) {
        let lv = &self.levels;
        // Coordinate `j` of the point, as the transcript has it, is on the relay `lanes` before, or past the others
        // if it is the first level's.
        let (lanes, all) = (FOLDS[1], relay.values.len());
        let at = |j: usize| if j < lanes { all - lanes + j } else { j - lanes };
        let mut start = 0;
        for (level, l) in script.iter().enumerate() {
            let row = trace.row_mut(lv.table, first_row + level);
            for follow in 0..l.rounds {
                row.set(&lv.alpha_reads[follow], relay.left(at(start + l.rounds - 1 - follow)));
            }
            start += l.rounds;
            if !l.root {
                for i in 0..l.mu {
                    row.set(&lv.tail_reads[i], relay.left(at(start + i)));
                }
            }
        }
    }

    /// A level's bit rows and, under each, the queries it gives, over the challenges `samples` the transcript drew.
    /// Returns the level's sum, the weight past its last query, and the weight the queries induce at the last point.
    #[allow(clippy::too_many_arguments)]
    fn fill_queries(
        &self,
        trace: &mut Trace,
        l: &LevelScript,
        paths: &[MerklePath],
        root: [u64; DIGEST],
        level0: bool,
        ret: u64,
        samples: &[Sample],
        constants: &Constants,
        relay: &mut Relay,
        from: usize,
    ) -> (E, E, E) {
        let b = &self.bits;
        let k = usize::from(level0);
        let per_word = WORD / l.depth;
        let native = verifier::Subspace::new(l.mu);
        let mut left = l.count;
        let (mut acc, mut weight, mut induced) = (E::ZERO, E::ONE, E::ZERO);
        for (index, sample) in samples.iter().enumerate() {
            let z = trace.len(b.table) as u64;
            let id = gpow(z).0;
            let mut row = trace.row(b.table);
            row.set(&b.sid, sample.sid);
            row.set(&b.cid, sample.cid);
            row.set(&b.left, gpow(left as u64).0);
            row.set(&b.per_word, gpow(per_word as u64).0);
            row.set(&b.depth, gpow(l.depth as u64).0);
            row.set(&b.mu, gpow(l.mu as u64).0);
            for (column, &lane) in b.root.iter().zip(&root) {
                row.set(column, lane);
            }
            row.set(&b.level0, u64::from(level0));
            row.set(&b.deeper, u64::from(!level0));
            row.set(&b.first, u64::from(index == 0));
            row.set(&b.ret, ret);
            row.set(&b.act, 1);
            row.set_ext(&b.value, sample.value);
            row.set(&b.sid_next, sample.sid_next);
            for (follow, &(alpha, beta)) in constants.rounds.iter().rev().enumerate() {
                row.set_ext(&b.challenges[follow][0], alpha);
                row.set_ext(&b.challenges[follow][1], beta);
            }
            for (column, &coefficient) in b.high.iter().zip(&constants.high) {
                row.set_ext(column, coefficient);
            }
            row.set_ext(&b.lambda, constants.lambda);
            row.set(&b.fin, u64::from(constants.last));
            for (column, &coefficient) in b.poly.iter().zip(&constants.poly) {
                row.set_ext(column, coefficient);
            }
            row.set_ext(&b.acc, acc);
            row.set_ext(&b.weight, weight);
            row.set(&b.pid, relay.id(from));
            row.set_ext(&b.wacc, induced);
            let word = u128::from(sample.value.c0) | u128::from(sample.value.c1) << 64;
            let taken = per_word.min(left);
            for i in 0..WORD {
                row.set(&b.bits[i], (word >> i & 1) as u64);
                row.set(&b.used[i], u64::from(i < taken * l.depth));
            }
            row.set(&b.full, u64::from(taken == per_word));
            row.set(&b.taken, gpow(taken as u64).0);
            row.set(&b.left_next, gpow((left - taken) as u64).0);
            row.set(&b.entry, self.queries[k].id(trace.len(self.queries[k].table)));
            row.set(&b.cont, u64::from(left > taken));
            row.set(&b.last, u64::from(left == taken));
            let first = l.count - left;
            for chunk in 0..taken {
                let position = (word >> (chunk * l.depth)) as u64 & ((1 << l.depth) - 1);
                let path = &paths[first + chunk];
                assert_eq!(path.leaf_index, position, "a query the native verifier opened");
                let key = BIT_RANGE * z + (chunk * l.depth) as u64;
                (acc, weight, induced) = self.fill_query(
                    trace,
                    path,
                    key,
                    l,
                    root,
                    level0,
                    taken - chunk,
                    id,
                    constants,
                    (acc, weight, induced),
                    &native,
                    relay,
                    from,
                );
            }
            row.set_ext(&b.acc_out, acc);
            row.set_ext(&b.weight_out, weight);
            row.set_ext(&b.wacc_out, induced);
            trace.push(b.table, row);
            left -= taken;
        }
        assert_eq!(left, 0, "every query cut");
        (acc, weight, induced)
    }

    /// One query: its row, its leaf's blocks, its path's levels and its point's subspace values. `key` is the exponent
    /// of the identifier of its position's first bit, `left` the queries its bit row still gives, this one among
    /// them, and `sum` the level's sum and weight before it. Returns them after it, with the weight the query
    /// induces at the last point.
    #[allow(clippy::too_many_arguments)]
    fn fill_query(
        &self,
        trace: &mut Trace,
        path: &MerklePath,
        key: u64,
        l: &LevelScript,
        root: [u64; DIGEST],
        level0: bool,
        left: usize,
        ret: u64,
        constants: &Constants,
        sum: (E, E, E),
        native: &verifier::Subspace,
        relay: &mut Relay,
        from: usize,
    ) -> (E, E, E) {
        let q = &self.queries[usize::from(level0)];
        let depth = l.depth;
        let id = q.id(trace.len(q.table));
        let mut row = trace.row(q.table);
        row.set(&q.key, gpow(key).0);
        row.set(&q.depth, gpow(depth as u64).0);
        row.set(&q.mu, gpow(l.mu as u64).0);
        for (column, &lane) in q.root.iter().zip(&root) {
            row.set(column, lane);
        }
        row.set(&q.cnt, gpow(left as u64).0);
        row.set(&q.ret, ret);
        row.set(&q.act, 1);
        row.set(&q.cont, u64::from(left > 1));
        row.set(&q.last, u64::from(left == 1));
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
        let (what, induced) = self.subspace.walk(trace, relay, K(x), l.mu, id, from, !constants.last);
        assert_eq!(what[..=l.mu], native.at(K(x)), "the native subspace values");
        // The weight the query's claim leaves at the last point, under the query's power of `lambda`.
        let induced_next = sum.2 + sum.1 * induced;
        row.set(&q.pid, relay.id(from));
        row.set_ext(&q.wacc, sum.2);
        row.set_ext(&q.induced, induced);
        row.set_ext(&q.wacc_next, induced_next);
        // The fold, the high part's correction, and the level's sum.
        let (value, sum) = q.fill(&mut row, &path.leaf, K(x), &what, l.mu, constants, (sum.0, sum.1));
        let sum = (sum.0, sum.1, induced_next);
        assert_eq!(
            value,
            fold_row(lanes_of(&path.leaf, level0), K(x), &constants.rounds),
            "the native fold of the leaf"
        );
        if constants.last {
            assert_eq!(
                value,
                novel_eval(&constants.poly, &what),
                "a query of the final polynomial"
            );
        }
        trace.push(q.table, row);
        sum
    }
}

/// Read the proof's next scalar and absorb it.
fn read(tr: &Tr, grind: &Grind, trace: &mut Trace, sponge: &mut Sponge, next: &mut dyn FnMut() -> E) -> E {
    let value = next();
    tr.absorb(grind, trace, sponge, value, false);
    value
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
        // A row goes on or is its loop's last, and not both.
        t.constrain(&(&(&act + &cont) + &last));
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
        let [
            sid,
            cid,
            left,
            ret,
            act,
            queries,
            per_word,
            depth,
            mu,
            folds,
            sid_high,
            sid_queries,
        ] = [
            "sid",
            "cid",
            "left",
            "ret",
            "act",
            "queries",
            "per word",
            "depth",
            "mu",
            "folds",
            "sid high",
            "sid queries",
        ]
        .map(|name| t.committed(name));
        let [key, key_reads] = ["key", "key reads"].map(|name| t.committed(name));
        let root: [Expr; DIGEST] = t.committed_array("root");
        let [first, cont, last] = ["first", "cont", "last"].map(|name| t.boolean(name));
        // A row goes on or is its loop's last, and not both.
        t.constrain(&(&(&act + &cont) + &last));
        let claim = Ext::committed(&mut t, "claim");
        let claim_folded = Ext::committed(&mut t, "claim folded");
        let claim_next = Ext::committed(&mut t, "claim next");
        let challenges: [[Ext; 2]; FOLDS[1]] = std::array::from_fn(|follow| {
            ["alpha", "beta"].map(|name| Ext::committed(&mut t, &format!("{name} {follow}")))
        });
        let high: [Ext; FOLDS[1]] = std::array::from_fn(|j| Ext::committed(&mut t, &format!("high {j}")));
        let [ood, lambda, batched, weight_end] =
            ["ood", "lambda", "batched", "weight end"].map(|name| Ext::committed(&mut t, name));
        let entries: [Expr; 4] = t.committed_array("entry");
        let [pid_in, pid, pid_top] = ["pid in", "pid", "pid top"].map(|name| t.committed(name));
        let alpha_reads: [Expr; FOLDS[1]] = t.committed_array("alpha reads");
        let tail: [Ext; RESIDUAL[1]] = std::array::from_fn(|i| Ext::committed(&mut t, &format!("tail {i}")));
        let tail_reads: [Expr; RESIDUAL[1]] = t.committed_array("tail reads");
        let ood_weight = Ext::committed(&mut t, "ood weight");
        let query_weight = Ext::committed(&mut t, "query weight");
        let poly: Vec<Ext> = (0..POLY)
            .map(|j| Ext::committed(&mut t, &format!("poly {j}")))
            .collect();
        let residual: [Expr; 3] = std::array::from_fn(|more| t.boolean(format!("residual past {more}")));
        let claim_end = Ext::committed(&mut t, "claim end");
        let pair =
            |t: &mut TableBuilder, name: &str| [t.committed(format!("sid {name}")), t.committed(format!("cid {name}"))];
        let after_folds = pair(&mut t, "folds");
        let after_poly = pair(&mut t, "poly");
        let next_root: [Ext; 2] = std::array::from_fn(|i| Ext::committed(&mut t, &format!("next root {i}")));
        let after_middle = pair(&mut t, "middle");
        let after_queries = pair(&mut t, "queries");
        let after_tail = pair(&mut t, "tail");
        let idle = |e: &Expr| &act + e;

        // The first level folds six times, the others four: only the first has the two more challenges and the two
        // more coefficients of the high part.
        let [narrow, wide] = FOLDS.map(|folds| gpow(folds as u64));
        t.constrain(&(&(&(&act * narrow) + &(&first * (narrow + wide))) + &folds));
        for value in (challenges[FOLDS[0]..].iter().flatten())
            .chain(&high[FOLDS[0]..])
            .flat_map(Ext::coords)
        {
            t.constrain(&(&idle(&first) * &value));
        }
        // The last level is the row its counter ends on. It reads the final polynomial where the others read the
        // next root, the high part and the out-of-domain sample, and its sumcheck where the others draw `lambda`.
        t.constrain(&(&last * &(left.clone() + gpow(1))));
        for i in 0..2 {
            t.constrain(&(&last * &(&after_middle[i] + &after_poly[i])));
        }
        for free in [entries[3].clone()].into_iter().chain(claim_end.coords()) {
            t.constrain(&(&cont * &free));
        }
        for free in [entries[1].clone()].into_iter().chain(ood_weight.coords()) {
            t.constrain(&(&last * &free));
        }
        // The last point's coordinates are in a row on the relay channel: each level's `alpha`s, then the last
        // sumcheck's challenges. A level's own end where the levels before it do, and the rest start past them.
        t.constrain(&(&(&pid_in * &folds) + &pid));
        for reads in &alpha_reads[FOLDS[0]..] {
            t.constrain(&(&idle(&first) * reads));
        }
        // The final polynomial, on the last level: a coefficient a point of the residual cube, of two to five
        // variables, then one a fold. The flags say how far past two the variables go, and so which coefficients the
        // row reads; the others are zero.
        let more = |k: usize| RESIDUAL[0] + k;
        for (k, flag) in residual.iter().enumerate() {
            let below = if k == 0 { &last } else { &residual[k - 1] };
            t.constrain(&(flag * &idle(below)));
        }
        let variables = residual
            .iter()
            .enumerate()
            .fold(&act * gpow(more(0) as u64), |sum, (k, flag)| {
                &sum + &(flag * (gpow(more(k) as u64) + gpow(more(k + 1) as u64)))
            });
        t.constrain(&(&last * &(&mu + &variables)));
        // Coefficient `j` is read when the polynomial has more than `j`: `2^variables + 4` of them.
        let counts: Vec<usize> = (0..=residual.len()).map(|k| (1 << more(k)) + FOLDS[0]).collect();
        let reads = |j: usize| -> &Expr {
            match counts
                .iter()
                .position(|&count| j < count)
                .expect("a coefficient of the longest polynomial")
            {
                0 => &last,
                k => &residual[k - 1],
            }
        };
        for (j, coefficient) in poly.iter().enumerate() {
            for limb in coefficient.coords() {
                t.constrain(&(&idle(reads(j)) * &limb));
            }
        }
        // The last sumcheck has a challenge a variable of the residual: the row holds as many.
        let tail_gates: Vec<Expr> = (0..RESIDUAL[1])
            .map(|i| {
                if i < RESIDUAL[0] {
                    last.clone()
                } else {
                    residual[i - RESIDUAL[0]].clone()
                }
            })
            .collect();
        for ((challenge, reads), gate) in tail.iter().zip(&tail_reads).zip(&tail_gates) {
            for value in challenge.coords().into_iter().chain([reads.clone()]) {
                t.constrain(&(&idle(gate) * &value));
            }
        }
        // The last check, on the last level: the final polynomial at the last sumcheck's point, under the weights,
        // is the claim the sumcheck left. A residual of fewer than five variables has zero for the others'
        // coordinates, and the kernel is zero wherever one of their bits is set.
        let glued = Ext::committed(&mut t, "glued");
        let (kernel, tail_kernel) = super::weights::kernel(&mut t, "tail kernel", &act, &tail);
        let sum = (kernel.iter().zip(&poly)).fold(Ext::zero(), |sum, (weight, value)| sum.plus(&weight.times(value)));
        let final_value = define(&mut t, "final value", &sum);
        let terminal = define(&mut t, "terminal", &glued.times(&final_value));
        for limb in terminal.plus(&claim_end).coords() {
            t.constrain(&(&last * &limb));
        }
        // The scalars past the polynomial: none past the folds on a level that has no polynomial.
        let past = residual
            .iter()
            .enumerate()
            .fold(&cont + &(&last * gpow(counts[0] as u64)), |sum, (k, flag)| {
                &sum + &(flag * (gpow(counts[k] as u64) + gpow(counts[k + 1] as u64)))
            });
        t.constrain(&(&(&after_folds[0] * &past) + &after_poly[0]));
        t.constrain(&(&after_folds[1] + &after_poly[1]));
        for value in (next_root.iter().chain(&high[..FOLDS[0]]))
            .chain([&ood, &lambda])
            .flat_map(Ext::coords)
        {
            t.constrain(&(&last * &value));
        }
        // Past the next root's two scalars and the high part's, a coefficient a fold.
        let past = FOLDS.map(|folds| gpow(2 + folds as u64));
        t.constrain(&(&(&after_folds[0] * &(&(&act * past[0]) + &(&first * (past[0] + past[1])))) + &sid_high));
        // The out-of-domain point is drawn under a grind, whose nonce is a scalar.
        t.constrain(&(&cont * &(&after_middle[0] + &(&sid_high * gpow(1)))));
        // The queries come after the out-of-domain value, on a level that has one.
        t.constrain(&(&(&after_middle[0] * &(&act + &(&cont * (K(1) + gpow(1))))) + &sid_queries));
        // `lambda` is the one challenge after the queries, on a level that draws it.
        t.constrain(&(&cont * &(&after_tail[0] + &after_queries[0])));
        t.constrain(&(&cont * &(&after_tail[1] + &(&after_queries[1] * gpow(1)))));
        // The next level's claim: the out-of-domain claim under `lambda`, the queries' sum under its square.
        let products = [
            define(&mut t, "lambda ood", &lambda.times(&ood)),
            define(&mut t, "lambda lambda", &lambda.times(&lambda)),
        ];
        assert_eq(
            &mut t,
            &claim_next,
            &claim_folded.plus(&products[0]).plus(&products[1].times(&batched)),
        );
        // The weights the claims leave at the last point: this level's out-of-domain claim under `lambda` and its
        // queries' under `lambda^2`, as the next claim takes their values.
        let glued_next = define(
            &mut t,
            "glued'",
            &glued
                .plus(&lambda.times(&ood_weight))
                .plus(&products[1].times(&query_weight)),
        );

        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        // The row's name to the tables it calls: apart from a child row's, whose index it may share.
        let sink_ret = &id * gpow(SINK_RET);
        t.pull(
            "whir level: state",
            [
                vec![c(bus.lv_wire), id.clone(), sid.clone(), cid.clone(), left.clone()],
                root.to_vec(),
                vec![first.clone()],
                claim.coords().to_vec(),
                vec![pid_in.clone(), pid_top.clone(), ret.clone(), act.clone()],
            ]
            .concat(),
        );
        t.pull(
            "whir level: weights",
            [
                vec![c(bus.lv_side), id.clone()],
                glued.coords().to_vec(),
                vec![key.clone()],
            ]
            .concat(),
        );
        // The level's configuration, its entry among the node's kinds: what the row holds of it is what the entry
        // says. Whether the level is the last is the entry's too, so the levels are as many as the configuration has.
        let configuration = [
            queries.clone(),
            per_word.clone(),
            depth.clone(),
            mu.clone(),
            last.clone(),
            Expr::zero(),
        ];
        super::ext::nonzero(&mut t, &key_reads, &act);
        t.pull(
            "whir level: configuration",
            Kinds::read(bus, &key, key_reads.clone(), &configuration),
        );
        t.push(
            "whir level: configuration back",
            Kinds::read(bus, &key, &key_reads * gpow(1), &configuration),
        );
        // The row is where the last point's coordinates it holds are from: each goes on the relay channel under no
        // count, and comes back under the count its readers left.
        // The first level's coordinates are the stack's last variables, the lanes': theirs end at `pid_top`, where
        // every other level's end where the coordinates past it start.
        let own_end = &(&first * &pid_top) + &(&(&act + &first) * &pid);
        for (follow, reads) in alpha_reads.iter().enumerate() {
            let back = gpow(u64::MAX - 1 - follow as u64);
            // Only the first level has the last two, and a gated tuple is linear.
            let at = if follow < FOLDS[0] {
                &own_end * back
            } else {
                &pid_top * back
            };
            let gate = (follow >= FOLDS[0]).then_some(&first);
            let alpha = &challenges[follow][0];
            t.flush(
                Direction::Push,
                format!("whir level: alpha {follow}"),
                Relay::at(bus, &at, Expr::one(), alpha),
                gate,
            );
            t.flush(
                Direction::Pull,
                format!("whir level: alpha {follow} back"),
                Relay::at(bus, &at, reads.clone(), alpha),
                gate,
            );
        }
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
        for (j, coefficient) in poly.iter().enumerate() {
            t.flush(
                Direction::Pull,
                format!("whir level: final polynomial {j}"),
                [
                    vec![c(bus.scalar), &after_folds[0] * gpow(j as u64)],
                    coefficient.coords().to_vec(),
                ]
                .concat(),
                Some(reads(j)),
            );
        }
        // The next root, then the high part: scalars the row reads itself.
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
        for (j, coefficient) in high.iter().enumerate() {
            let gate = if j < FOLDS[0] { &cont } else { &first };
            t.flush(
                Direction::Pull,
                format!("whir level: high {j}"),
                [
                    vec![c(bus.scalar), &after_folds[0] * gpow(2 + j as u64)],
                    coefficient.coords().to_vec(),
                ]
                .concat(),
                Some(gate),
            );
        }
        // The out-of-domain point, whose challenges a product's rows read: it leaves the claim's weight at the last
        // point, against the coordinates past this level's. Then its value.
        t.flush(
            Direction::Push,
            "whir level: ood weight".into(),
            EqProducts::call(
                bus,
                &entries[1],
                after_folds[1].clone(),
                &sid_high * gpow(1),
                c(gpow(u64::from(verifier::OOD_GRINDING_BITS))),
                pid.clone(),
                mu.clone(),
                &sink_ret,
            ),
            Some(&cont),
        );
        t.flush(
            Direction::Pull,
            "whir level: ood weight return".into(),
            EqProducts::returned(bus, &sink_ret, &ood_weight, &after_middle[1]),
            Some(&cont),
        );
        t.flush(
            Direction::Pull,
            "whir level: ood value".into(),
            [vec![c(bus.scalar), after_middle[0].clone()], ood.coords().to_vec()].concat(),
            Some(&cont),
        );
        // The queries. Level 0 is the first row; its leaves are of 64 words.
        t.push(
            "whir level: queries",
            [
                vec![
                    c(bus.bt_wire),
                    entries[2].clone(),
                    sid_queries.clone(),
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
        // What the queries fold by, and their sum from zero, the first weight one.
        let one = Ext(Expr::one(), Expr::zero());
        for tuple in side(
            &bus.bt_side,
            &entries[2],
            &challenges,
            &high,
            &lambda,
            &Ext::zero(),
            &one,
            &last,
            // Where the last point's coordinates past the level start, and the queries' weight there from zero.
            &[pid.clone(), Expr::zero(), Expr::zero()],
            &poly,
        ) {
            t.push("whir level: queries' constants", tuple);
        }
        t.pull(
            "whir level: queries return",
            vec![
                c(bus.bt_ret),
                id.clone(),
                after_queries[0].clone(),
                after_queries[1].clone(),
            ],
        );
        t.pull(
            "whir level: queries' sum",
            [
                vec![c(bus.bt_side_ret), id.clone()],
                batched.coords().to_vec(),
                weight_end.coords().to_vec(),
                query_weight.coords().to_vec(),
            ]
            .concat(),
        );
        t.flush(
            Direction::Pull,
            "whir level: lambda".into(),
            [
                vec![c(bus.challenge), after_queries[1].clone(), after_queries[0].clone()],
                lambda.coords().to_vec(),
                vec![Expr::one()],
            ]
            .concat(),
            Some(&cont),
        );
        // The last sumcheck, of as many rounds as variables are left, from the folded claim; the row takes its
        // challenges off the point channel: they are the last point's last coordinates.
        let tail_point = t.structure("tail point", row_ids(TAIL_IDS, TAIL_RANGE));
        for (i, ((challenge, reads), gate)) in tail.iter().zip(&tail_reads).zip(&tail_gates).enumerate() {
            let at = &pid * gpow(i as u64);
            t.flush(
                Direction::Pull,
                format!("whir level: tail {i}"),
                [
                    vec![c(bus.point), &tail_point * gpow(i as u64)],
                    challenge.coords().to_vec(),
                ]
                .concat(),
                Some(gate),
            );
            t.flush(
                Direction::Push,
                format!("whir level: tail {i} out"),
                Relay::at(bus, &at, Expr::one(), challenge),
                Some(gate),
            );
            t.flush(
                Direction::Pull,
                format!("whir level: tail {i} back"),
                Relay::at(bus, &at, reads.clone(), challenge),
                Some(gate),
            );
        }
        t.flush(
            Direction::Push,
            "whir level: last sumcheck".into(),
            Plain::call(
                bus,
                &entries[3],
                &claim_folded,
                after_queries[0].clone(),
                after_queries[1].clone(),
                tail_point.clone(),
                mu.clone(),
                Expr::zero(),
                &sink_ret,
            ),
            Some(&last),
        );
        t.flush(
            Direction::Pull,
            "whir level: last sumcheck return".into(),
            Plain::returned(bus, &sink_ret, &claim_end, &after_tail[0], &after_tail[1]),
            Some(&last),
        );
        t.flush(
            Direction::Push,
            "whir level: next state".into(),
            [
                vec![
                    c(bus.lv_wire),
                    next_id.clone(),
                    after_tail[0].clone(),
                    after_tail[1].clone(),
                    &left * g_inv(),
                ],
                next_root.iter().flat_map(Ext::coords).collect(),
                vec![Expr::zero()],
                claim_next.coords().to_vec(),
                vec![pid.clone(), Expr::zero(), ret.clone(), act.clone()],
            ]
            .concat(),
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "whir level: next weights".into(),
            [
                vec![c(bus.lv_side), next_id],
                glued_next.coords().to_vec(),
                vec![&key * gpow(kinds::LEVEL_STEP)],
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
            folds,
            claim_folded,
            key,
            key_reads,
            challenges,
            after_folds,
            poly,
            residual,
            after_poly,
            next_root,
            high,
            sid_high,
            after_middle,
            ood,
            sid_queries,
            queries,
            per_word,
            depth,
            mu,
            after_queries,
            lambda,
            after_tail,
            batched,
            weight_end,
            products,
            claim_next,
            claim_end,
            pid_in,
            pid,
            pid_top,
            alpha_reads,
            tail,
            tail_reads,
            ood_weight,
            query_weight,
            glued,
            glued_next,
            tail_kernel,
            final_value,
            terminal,
        }
    }
}

impl Bits {
    #[allow(clippy::too_many_lines)]
    fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node whir bits", rows);
        let [
            sid,
            cid,
            left,
            per_word,
            depth,
            mu,
            first,
            ret,
            act,
            sid_next,
            taken,
            left_next,
            entry,
        ] = [
            "sid", "cid", "left", "per word", "depth", "mu", "first", "ret", "act", "sid'", "taken", "left'", "entry",
        ]
        .map(|name| t.committed(name));
        let root: [Expr; DIGEST] = t.committed_array("root");
        let value = Ext::committed(&mut t, "value");
        let bits: Vec<Expr> = (0..WORD).map(|i| t.boolean(format!("bit {i}"))).collect();
        let used: Vec<Expr> = (0..WORD).map(|i| t.boolean(format!("used {i}"))).collect();
        let [level0, deeper, full, cont, last] =
            ["level 0", "deeper", "full", "cont", "last"].map(|name| t.boolean(name));
        // A row goes on or is its loop's last, and not both.
        t.constrain(&(&(&act + &cont) + &last));
        let challenges: [[Ext; 2]; FOLDS[1]] = std::array::from_fn(|follow| {
            ["alpha", "beta"].map(|name| Ext::committed(&mut t, &format!("{name} {follow}")))
        });
        let high: [Ext; FOLDS[1]] = std::array::from_fn(|j| Ext::committed(&mut t, &format!("high {j}")));
        let [lambda, acc, weight, acc_out, weight_out] =
            ["lambda", "acc", "weight", "acc out", "weight out"].map(|name| Ext::committed(&mut t, name));
        let [wacc, wacc_out] = ["induced", "induced out"].map(|name| Ext::committed(&mut t, name));
        let pid = t.committed("pid");
        let carried = |wacc: &Ext| vec![pid.clone(), wacc.0.clone(), wacc.1.clone()];
        let fin = t.committed("last level");
        let poly: Vec<Ext> = (0..POLY)
            .map(|j| Ext::committed(&mut t, &format!("poly {j}")))
            .collect();
        // The challenge is its bits, its low limb's first.
        for (half, limb) in [&value.0, &value.1].into_iter().enumerate() {
            let recomposed = (0..64).fold(Expr::zero(), |acc, i| &acc + &(&bits[64 * half + i] * K(1 << i)));
            t.constrain(&(&recomposed + limb));
        }
        // The first challenge of a level comes after the query grind's nonce.
        t.constrain(&(&(&sid * &(&act + &(&first * (K(1) + gpow(1))))) + &sid_next));
        // The row gives a word's worth of queries, or the queries left if they are fewer: a full word where fewer
        // are left runs the counter past its end. Which bits a row uses, and whether it is full, the bus pins: every
        // bit a row puts on the channel is one a query takes.
        t.constrain(&(&(&full * &(&taken + &per_word)) + &(&(&act + &full) * &(&taken + &left))));
        t.constrain(&(&(&left_next * &taken) + &left));
        t.constrain(&(&last * &(&left_next + &act)));
        // A level's queries are of one of the two tables.
        t.constrain(&(&(&level0 + &deeper) + &act));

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
        for tuple in side(
            &bus.bt_side,
            &id,
            &challenges,
            &high,
            &lambda,
            &acc,
            &weight,
            &fin,
            &carried(&wacc),
            &poly,
        ) {
            t.pull("whir bits: constants", tuple);
        }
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
        // The row's queries, in the table of their leaves' width, with what they fold by and the sum so far.
        for (k, gate) in [&deeper, &level0].into_iter().enumerate() {
            t.flush(
                Direction::Push,
                format!("whir bits: queries {k}"),
                [
                    vec![
                        c(bus.qr_wire[k]),
                        entry.clone(),
                        base.clone(),
                        depth.clone(),
                        mu.clone(),
                    ],
                    root.to_vec(),
                    vec![taken.clone(), id.clone(), act.clone()],
                ]
                .concat(),
                Some(gate),
            );
            let folds = FOLDS[k];
            // The last level's queries are of 32 words: the other table takes no final polynomial.
            let final_poly = if k == 0 { &poly[..] } else { &[] };
            for tuple in side(
                &bus.qr_side[k],
                &entry,
                &challenges[..folds],
                &high[..folds],
                &lambda,
                &acc,
                &weight,
                &fin,
                &carried(&wacc),
                final_poly,
            ) {
                t.flush(
                    Direction::Push,
                    format!("whir bits: queries' constants {k}"),
                    tuple,
                    Some(gate),
                );
            }
            t.flush(
                Direction::Pull,
                format!("whir bits: queries return {k}"),
                [
                    vec![c(bus.qr_ret[k]), id.clone()],
                    acc_out.coords().to_vec(),
                    weight_out.coords().to_vec(),
                    wacc_out.coords().to_vec(),
                ]
                .concat(),
                Some(gate),
            );
        }
        t.flush(
            Direction::Push,
            "whir bits: next state".into(),
            state(
                next_id.clone(),
                sid_next.clone(),
                &cid * gpow(1),
                left_next.clone(),
                Expr::zero(),
            ),
            Some(&cont),
        );
        for tuple in side(
            &bus.bt_side,
            &next_id,
            &challenges,
            &high,
            &lambda,
            &acc_out,
            &weight_out,
            &fin,
            &carried(&wacc_out),
            &poly,
        ) {
            t.flush(Direction::Push, "whir bits: next constants".into(), tuple, Some(&cont));
        }
        t.flush(
            Direction::Push,
            "whir bits: return".into(),
            vec![c(bus.bt_ret), ret.clone(), sid_next.clone(), &cid * gpow(1)],
            Some(&last),
        );
        t.flush(
            Direction::Push,
            "whir bits: sum".into(),
            [
                vec![c(bus.bt_side_ret), ret.clone()],
                acc_out.coords().to_vec(),
                weight_out.coords().to_vec(),
                wacc_out.coords().to_vec(),
            ]
            .concat(),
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
            deeper,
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
            challenges,
            high,
            lambda,
            acc,
            weight,
            acc_out,
            weight_out,
            pid,
            wacc,
            wacc_out,
            fin,
            poly,
        }
    }
}

impl Queries {
    /// The identifier of row `z`: the two tables' are apart, since the leaves, the paths and the subspace values
    /// return to a query by it.
    fn id(&self, z: usize) -> u64 {
        gpow(if self.wide { WIDE_IDS } else { 0 } + z as u64).0
    }

    #[allow(clippy::too_many_lines)]
    fn build(tables: &mut Vec<TableKind>, shared: &SharedChannels, bus: &Bus, rows: Count, wide: bool) -> Self {
        let k = usize::from(wide);
        let (folds, n_words, blocks) = (FOLDS[k], WORDS[k], BLOCKS[k] as usize);
        let name = format!("node whir queries of {n_words} words");
        let mut t = TableBuilder::new(name, rows);
        let [key, depth, mu, cnt, ret, act, leaf, top, x, key_next] =
            ["key", "depth", "mu", "cnt", "ret", "act", "leaf", "top", "x", "key'"].map(|name| t.committed(name));
        let root: [Expr; DIGEST] = t.committed_array("root");
        let entries: [Expr; 3] = t.committed_array("entry");
        let lanes: [Expr; READ] = t.committed_array("top lane");
        let [cont, last] = ["cont", "last"].map(|name| t.boolean(name));
        // A row goes on or is its loop's last, and not both.
        t.constrain(&(&(&act + &cont) + &last));
        let words: Vec<Expr> = (0..n_words).map(|i| t.committed(format!("word {i}"))).collect();
        let challenges: Vec<[Ext; 2]> = (0..folds)
            .map(|follow| ["alpha", "beta"].map(|name| Ext::committed(&mut t, &format!("{name} {follow}"))))
            .collect();
        let high: Vec<Ext> = (0..folds)
            .map(|j| Ext::committed(&mut t, &format!("high {j}")))
            .collect();
        let [lambda, acc, weight] = ["lambda", "acc", "weight"].map(|name| Ext::committed(&mut t, name));
        let what: Vec<Expr> = (0..PLACES)
            .map(|i| format!("what {i}"))
            .chain(["what mu".into()])
            .map(|name| t.committed(name))
            .collect();
        let fin = t.committed("last level");
        // Only the table of 32 words holds the last level's queries, and so the final polynomial.
        let poly: Vec<Ext> = if wide {
            Vec::new()
        } else {
            (0..POLY)
                .map(|j| Ext::committed(&mut t, &format!("poly {j}")))
                .collect()
        };
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));
        // The next query's bits follow this one's.
        t.constrain(&(&(&key * &depth) + &key_next));
        // The path ends at the level's root.
        for (lane, word) in lanes.iter().zip(&root) {
            t.constrain(&(lane + word));
        }

        // The leaf's lanes: its 64 words reversed, or its 32 words two a lane.
        let mut values: Vec<Ext> = if wide {
            words.iter().rev().map(Ext::base).collect()
        } else {
            (words.as_chunks::<2>().0.iter())
                .map(|[c0, c1]| Ext(c0.clone(), c1.clone()))
                .collect()
        };
        // The folds, in their order: fold `r` is the one `folds - 1 - r` folds follow.
        let mut affine = Vec::with_capacity(folds);
        let mut folded = Vec::with_capacity(folds);
        for round in 0..folds {
            let [alpha, beta] = &challenges[folds - 1 - round];
            let a = define(&mut t, &format!("affine {round}"), &alpha.plus(&beta.times_base(&x)));
            values = (0..values.len() / 2)
                .map(|i| {
                    let pair = values[2 * i + 1].plus(&a.times(&values[2 * i]));
                    define(&mut t, &format!("fold {round}.{i}"), &pair)
                })
                .collect();
            affine.push(a);
            folded.push(values.clone());
        }
        // The high part at the point, in the novel basis `1, w0, w1, w0 w1, w2, w0 w2`, times the value past the last
        // coordinate; with the fold, the query's term of the level's sum.
        let mut basis = vec![t.committed("what 0 1")];
        t.constrain(&(&(&what[0] * &what[1]) + &basis[0]));
        if wide {
            basis.push(t.committed("what 0 2"));
            t.constrain(&(&(&what[0] * &what[2]) + &basis[1]));
        }
        let vectors: Vec<&Expr> = [&what[0], &what[1], &basis[0], &what[2]]
            .into_iter()
            .chain(basis.get(1))
            .collect();
        let at_point = (high[1..].iter().zip(&vectors)).fold(high[0].clone(), |sum, (coefficient, vector)| {
            sum.plus(&coefficient.times_base(vector))
        });
        let novel = define(&mut t, "high part", &at_point);
        let term = define(&mut t, "term", &values[0].plus(&novel.times_base(&what[PLACES])));
        let acc_next = define(&mut t, "acc'", &acc.plus(&weight.times(&term)));
        let weight_next = define(&mut t, "weight'", &weight.times(&lambda));
        // The weight the query's claim leaves at the last point, under the query's power of `lambda`.
        let pid = t.committed("pid");
        let [wacc, induced] = ["induced before", "induced"].map(|name| Ext::committed(&mut t, name));
        let wacc_next = define(&mut t, "induced'", &wacc.plus(&weight.times(&induced)));
        let carried = |wacc: &Ext| vec![pid.clone(), wacc.0.clone(), wacc.1.clone()];
        // On the last level the leaf folds to the final polynomial's value at the point: the polynomial in the novel
        // basis, whose vector `j` is the product of the subspace values at the bits of `j`.
        let mut powers: Vec<Option<Expr>> = vec![None; POLY];
        let mut poly_value = None;
        if !wide {
            let mut vectors: Vec<Expr> = vec![Expr::zero(); POLY];
            for j in 1..POLY {
                let top = j.ilog2() as usize;
                let rest = j - (1 << top);
                vectors[j] = if rest == 0 {
                    what[top].clone()
                } else {
                    let product = t.committed(format!("novel {j}"));
                    t.constrain(&(&(&vectors[rest] * &what[top]) + &product));
                    powers[j] = Some(product.clone());
                    product
                };
            }
            let at_point = (poly[1..].iter().zip(&vectors[1..])).fold(poly[0].clone(), |sum, (coefficient, vector)| {
                sum.plus(&coefficient.times_base(vector))
            });
            let value = define(&mut t, "final polynomial", &at_point);
            for limb in values[0].plus(&value).coords() {
                t.constrain(&(&fin * &limb));
            }
            poly_value = Some(value);
        }

        let base = if wide { WIDE_IDS } else { 0 };
        let id = t.structure("id", row_ids(base, 1));
        let next_id = t.structure("next id", row_ids(base + 1, 1));
        let state = |id: Expr, key: Expr, cnt: Expr| {
            [
                vec![c(bus.qr_wire[k]), id, key, depth.clone(), mu.clone()],
                root.to_vec(),
                vec![cnt, ret.clone(), act.clone()],
            ]
            .concat()
        };
        t.pull("whir query: state", state(id.clone(), key.clone(), cnt.clone()));
        for tuple in side(
            &bus.qr_side[k],
            &id,
            &challenges,
            &high,
            &lambda,
            &acc,
            &weight,
            &fin,
            &carried(&wacc),
            &poly,
        ) {
            t.pull("whir query: constants", tuple);
        }
        // The leaf: its blocks hashed, and their lanes read back, the padding where the words end.
        t.push(
            "whir query: leaf",
            vec![
                c(bus.lf_wire),
                entries[0].clone(),
                c(gpow(blocks as u64)),
                c(K(k as u64)),
                id.clone(),
                Expr::one(),
                Expr::one(),
            ],
        );
        t.pull("whir query: leaf return", vec![c(bus.lf_ret), id.clone(), leaf.clone()]);
        let lane = |at: usize| match words.get(at) {
            Some(word) => word.clone(),
            None => {
                let first = if at == n_words { PAD_FIRST } else { 0 };
                let last = if at == blocks * RATE_LANES - 1 { PAD_LAST } else { 0 };
                c(K(first | last))
            }
        };
        for block in 0..blocks {
            let tag = c(gpow((blocks - block) as u64));
            let lanes_of_block: Vec<Expr> = (0..RATE_LANES).map(|l| lane(RATE_LANES * block + l)).collect();
            let (head, tail) = lanes_of_block.split_at(HEAD_LANES);
            for (half, part) in [head, tail].into_iter().enumerate() {
                t.pull(
                    format!("whir query: block {block}.{half}"),
                    [vec![c(bus.words[half]), id.clone(), tag.clone()], part.to_vec()].concat(),
                );
            }
        }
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
        // The subspace values of the query's point. Their rows multiply the weight the query's claim leaves at the
        // last point, against the coordinates past the level: on every level but the last, which leaves none.
        t.push(
            "whir query: subspace",
            vec![
                c(bus.qg_wire),
                entries[2].clone(),
                x.clone(),
                mu.clone(),
                id.clone(),
                Expr::one(),
                Expr::one() + fin.clone(),
                pid.clone(),
                Expr::one(),
                Expr::zero(),
            ],
        );
        for (i, value) in what[..PLACES].iter().enumerate() {
            t.pull(
                format!("whir query: what {i}"),
                vec![c(bus.what), id.clone(), c(K(i as u64)), value.clone()],
            );
        }
        t.pull(
            "whir query: what past the coordinates",
            [
                vec![c(bus.what_top), id, what[PLACES].clone()],
                induced.coords().to_vec(),
            ]
            .concat(),
        );
        t.flush(
            Direction::Push,
            "whir query: next state".into(),
            state(next_id.clone(), key_next.clone(), &cnt * g_inv()),
            Some(&cont),
        );
        for tuple in side(
            &bus.qr_side[k],
            &next_id,
            &challenges,
            &high,
            &lambda,
            &acc_next,
            &weight_next,
            &fin,
            &carried(&wacc_next),
            &poly,
        ) {
            t.flush(Direction::Push, "whir query: next constants".into(), tuple, Some(&cont));
        }
        t.flush(
            Direction::Push,
            "whir query: return".into(),
            [
                vec![c(bus.qr_ret[k]), ret.clone()],
                acc_next.coords().to_vec(),
                weight_next.coords().to_vec(),
                wacc_next.coords().to_vec(),
            ]
            .concat(),
            Some(&last),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            wide,
            key,
            depth,
            mu,
            root,
            cnt,
            ret,
            act,
            entries,
            leaf,
            top,
            x,
            lanes,
            key_next,
            cont,
            last,
            words,
            challenges,
            high,
            lambda,
            acc,
            weight,
            what,
            fin,
            poly,
            powers,
            poly_value,
            affine,
            folded,
            basis,
            novel,
            term,
            acc_next,
            weight_next,
            pid,
            wacc,
            induced,
            wacc_next,
        }
    }

    /// Fill a query's fold: its leaf's words, what each fold leaves, the high part's correction and the level's sum
    /// past it. `what` holds its point's subspace values, and `sum` the level's sum and weight before it.
    /// Returns what the leaf folds to, and the sum and weight after.
    #[allow(clippy::too_many_arguments)]
    fn fill(
        &self,
        row: &mut Row,
        leaf: &[K],
        x: K,
        what: &[K],
        mu: usize,
        constants: &Constants,
        (acc, weight): (E, E),
    ) -> (E, (E, E)) {
        let folds = self.challenges.len();
        assert_eq!(leaf.len(), self.words.len(), "a leaf of the table's width");
        for (column, word) in self.words.iter().zip(leaf) {
            row.set(column, word.0);
        }
        for (follow, &(alpha, beta)) in constants.rounds.iter().rev().enumerate() {
            row.set_ext(&self.challenges[follow][0], alpha);
            row.set_ext(&self.challenges[follow][1], beta);
        }
        for (column, &coefficient) in self.high.iter().zip(&constants.high) {
            row.set_ext(column, coefficient);
        }
        row.set_ext(&self.lambda, constants.lambda);
        row.set_ext(&self.acc, acc);
        row.set_ext(&self.weight, weight);
        let past = what[mu];
        for (column, value) in self.what.iter().zip(what[..PLACES].iter().chain([&past])) {
            row.set(column, value.0);
        }
        row.set(&self.fin, u64::from(constants.last));
        if let Some(column) = &self.poly_value {
            // The novel basis' vectors, by index, and the final polynomial's value in it.
            let mut vectors = vec![K(1); POLY];
            for j in 1..POLY {
                let top = j.ilog2() as usize;
                vectors[j] = vectors[j - (1 << top)] * what[top];
                if let Some(product) = &self.powers[j] {
                    row.set(product, vectors[j].0);
                }
            }
            let value = (constants.poly.iter().zip(&vectors)).fold(E::ZERO, |sum, (&c, &v)| sum + c * v);
            for (coefficient, &c) in self.poly.iter().zip(&constants.poly) {
                row.set_ext(coefficient, c);
            }
            row.set_ext(column, value);
        }
        let mut values = lanes_of(leaf, self.wide);
        for round in 0..folds {
            let (alpha, beta) = constants.rounds[round];
            let affine = alpha + beta * x;
            row.set_ext(&self.affine[round], affine);
            values = (0..values.len() / 2)
                .map(|i| values[2 * i + 1] + affine * values[2 * i])
                .collect();
            for (column, &value) in self.folded[round].iter().zip(&values) {
                row.set_ext(column, value);
            }
        }
        let products = [what[0] * what[1], what[0] * what[2]];
        for (column, product) in self.basis.iter().zip(products) {
            row.set(column, product.0);
        }
        let vectors = [what[0], what[1], products[0], what[2], products[1]];
        let novel = (constants.high[1..].iter().zip(vectors)).fold(constants.high[0], |sum, (&c, v)| sum + c * v);
        let term = values[0] + novel * past;
        let (acc_next, weight_next) = (acc + weight * term, weight * constants.lambda);
        row.set_ext(&self.novel, novel);
        row.set_ext(&self.term, term);
        row.set_ext(&self.acc_next, acc_next);
        row.set_ext(&self.weight_next, weight_next);
        (values[0], (acc_next, weight_next))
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
        // A row goes on or is its loop's last, and not both.
        t.constrain(&(&(&act + &cont) + &last));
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
        let top = t.boolean("top");
        // The value past the last coordinate is the row's on which the counter, which starts at `g^mu`, is one.
        t.constrain(&(&top * &(&cnt + &act)));
        // The subspace's roots and their inverses, by the row's place: the native `Subspace::at`.
        let roots = verifier::subspace_roots(GROUP - 1);
        let inverses: Vec<K> = roots.iter().map(|root| root.inv()).collect();
        let root = t.structure("root", verifier::circuit::Structure::by_low_bits(&roots));
        let inverse = t.structure("inverse", verifier::circuit::Structure::by_low_bits(&inverses));
        t.constrain(&(&(&basis * &inverse) + &what));
        t.constrain(&(&(&(&basis * &basis) + &(&root * &basis)) + &basis_next));
        // The weight the query's claim leaves at the last point: `prod_k (1 + p_k (1 + what_k))` over the level's
        // coordinates, `p` the last point's past the level. A row of a coordinate reads its `p_k` on the relay
        // channel; the rows from the one past the coordinates on, and every row of a last level's query, read none.
        let [alive, pid, reads] = ["alive", "pid", "reads"].map(|name| t.committed(name));
        let live = t.boolean("live");
        t.constrain(&(&(&alive * &(&act + &top)) + &live));
        let [coordinate, product] = ["coordinate", "product"].map(|name| Ext::committed(&mut t, name));
        for value in coordinate.coords().into_iter().chain([reads.clone()]) {
            t.constrain(&(&(&act + &live) * &value));
        }
        let term = define(&mut t, "term", &coordinate.times_base(&(&act + &what)));
        let product_next = define(&mut t, "product'", &product.times(&Ext::base(&act).plus(&term)));

        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        // Every row but a group's last hands the recurrence on.
        let not_end = t.structure(
            "not end",
            verifier::circuit::Recipe::constant(K(1)) + verifier::circuit::Recipe::pattern(GROUP as u64 - 1, GROUP_LOG),
        );
        t.pull(
            "whir subspace: state",
            [
                vec![
                    c(bus.qg_wire),
                    id,
                    basis.clone(),
                    cnt.clone(),
                    ret.clone(),
                    act.clone(),
                    alive.clone(),
                    pid.clone(),
                ],
                product.coords().to_vec(),
            ]
            .concat(),
        );
        t.flush(
            Direction::Push,
            "whir subspace: next state".into(),
            [
                vec![
                    c(bus.qg_wire),
                    next_id,
                    basis_next.clone(),
                    &cnt * g_inv(),
                    ret.clone(),
                    act.clone(),
                    live.clone(),
                    &pid * gpow(1),
                ],
                product_next.coords().to_vec(),
            ]
            .concat(),
            Some(&not_end),
        );
        super::ext::nonzero_where(&mut t, &reads, &live, &act);
        t.flush(
            Direction::Pull,
            "whir subspace: coordinate".into(),
            Relay::at(bus, &pid, reads.clone(), &coordinate),
            Some(&live),
        );
        t.flush(
            Direction::Push,
            "whir subspace: coordinate back".into(),
            Relay::at(bus, &pid, &reads * gpow(1), &coordinate),
            Some(&live),
        );
        // The query reads the first values, each by its place, and the one past the last coordinate.
        for i in 0..PLACES as u64 {
            let here = t.structure(format!("place {i}"), verifier::circuit::Recipe::pattern(i, GROUP_LOG));
            t.flush(
                Direction::Push,
                format!("whir subspace: what {i}"),
                vec![c(bus.what), ret.clone(), c(K(i)), what.clone()],
                Some(&here),
            );
        }
        t.flush(
            Direction::Push,
            "whir subspace: what past the coordinates".into(),
            [
                vec![c(bus.what_top), ret.clone(), what.clone()],
                product.coords().to_vec(),
            ]
            .concat(),
            Some(&top),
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
            top,
            alive,
            live,
            pid,
            reads,
            coordinate,
            term,
            product,
            product_next,
            constants: roots.into_iter().zip(inverses).collect(),
        }
    }

    /// The group of the query `ret` at the point `x`: its subspace values, a row each, and the weight its claim
    /// leaves at the last point, against the coordinates from `from` on. A query of the last level, `glued` false,
    /// leaves none: its rows read nothing and the weight is one.
    fn walk(
        &self,
        trace: &mut Trace,
        relay: &mut Relay,
        x: K,
        mu: usize,
        ret: u64,
        from: usize,
        glued: bool,
    ) -> (Vec<K>, E) {
        assert_eq!(
            trace.len(self.table) % GROUP,
            0,
            "a group starts at a multiple of its rows"
        );
        let mut basis = x;
        let mut values = Vec::with_capacity(GROUP);
        let mut product = E::ONE;
        let mut weight = E::ONE;
        for (i, &(root, inverse)) in self.constants.iter().enumerate() {
            let what = basis * inverse;
            let next = basis.square() + root * basis;
            let mut row = trace.row(self.table);
            row.set(&self.alive, u64::from(glued && i <= mu));
            row.set(&self.live, u64::from(glued && i < mu));
            row.set(&self.pid, relay.id(from + i));
            row.set_ext(&self.product, product);
            if i == mu {
                weight = product;
            }
            if glued && i < mu {
                let (_, reads, coordinate) = relay.read(from + i);
                let term = coordinate * (K::ONE + what);
                row.set(&self.reads, reads);
                row.set_ext(&self.coordinate, coordinate);
                row.set_ext(&self.term, term);
                product *= E::ONE + term;
            }
            row.set_ext(&self.product_next, product);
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
            row.set(&self.top, u64::from(i == mu));
            trace.push(self.table, row);
            values.push(what);
            basis = next;
        }
        (values, weight)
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
        // A row goes on or is its loop's last, and not both.
        t.constrain(&(&(&act + &cont) + &last));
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
        // The query reads the block's lanes back, named by the blocks left.
        let (head, tail) = message.split_at(HEAD_LANES);
        for (half, part) in [head, tail].into_iter().enumerate() {
            t.push(
                format!("whir leaf: lanes {half}"),
                [vec![c(bus.words[half]), ret.clone(), cnt.clone()], part.to_vec()].concat(),
            );
        }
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
