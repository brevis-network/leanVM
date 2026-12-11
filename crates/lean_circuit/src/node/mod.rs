//! The recursion node as loop tables: the verifier of a child's proof, each table one kind of step of it, the
//! child's shape a matter of how many rows each loop takes.
//!
//! A node takes any number of children, a row of the child table each. A child's row calls the loops that walk its
//! proof, from the transcript's first scalar to WHIR's last check: the bus's GKR; the table sumcheck, from the claim
//! it starts from to its last check; the Keccak reduction; the ring switch; the batch of the stacked claims; and
//! WHIR. What depends on the child's kind, its constraints, its flushes' leaves, its structure columns and its
//! padding rows, is a program a table runs, a row a multiplication.
//! The node's public input is the hash of what it leads with, of the two lists of claims it states, a scheme each,
//! and of a DA digest, as a leaf's is. A child's row opens the child's public input and hashes the child's two
//! lists, which puts their claims on a channel; the node's statement hashes the lists the node states, which takes
//! theirs off. So a claim the node states is one a child it verified states, and the DA digest it states is one
//! child's, which that child's row hands to the statement.
//! Where a leaf's public input leads with a seed, a node's leads with a digest of its kind's IV and of one claim on
//! its table of kinds, a point and a value. A child of the node's own kind is verified under the IV the node
//! states, so the root's verifier, which checks that IV and that claim, checks every node's below it.
//!
//! The rows read what a step takes of the child's kind among the node's kinds, a table of constants: the kind's
//! programs, its tables, its flushes, its columns and its counts. WHIR's configuration is in that table too. The
//! child's tables' rows are counts of its parameters, the first scalars of its transcript, and a child of another
//! kind starts its transcript from that kind's IV.
//!
//! A child of the node's own kind has the node's table of kinds, whose constants no node can afford to evaluate.
//! Its proof gives their evaluations at one point, and it states a claim on the table itself: the node batches the
//! two, of every such child, into the one claim it states, by a sumcheck over the table. So the root's verifier
//! checks every node's.
//! Of any child, the node does not check the zero words a level-0 leaf leads with.
//!
//! The node is one kind of circuit: its parameters are its tables' rows, and one key takes children of every size.

mod columns;
mod copy;
mod eq;
mod evals;
mod ext;
mod flushes;
mod gkr;
mod interp;
mod keccak;
mod kinds;
mod numbers;
mod openings;
mod order;
mod power;
mod ring;
mod ring_weight;
mod rounds;
mod scans;
mod script;
mod selectors;
mod shape;
mod table_weights;
mod transcript;
mod weights;
mod whir;

use keccak256::STATE_LANES;
use primitives::field::{F64, F128};
use verifier::circuit::{
    CallOutput, Channels, Circuit, CircuitKind, CircuitLayout, Count, Direction, Expr, KeccakSpec, Recipe,
    TableBuilder, TableKind, bus_depth, keccak_call, keccak_component_kind, keccak_inputs, keccak_output_part,
    read_kind,
};
use verifier::{E, K};

use self::columns::{Columns, Run, STACK_SIDE};
use self::copy::Copy;
use self::eq::EqProducts;
use self::evals::Evals;
use self::ext::{Ext, Row, assert_eq, define};
use self::flushes::{FlushAt, Flushes};
use self::gkr::{Layers, Rounds};
use self::interp::Program;
use self::keccak::{BitWeights, KeccakLayers, mu_tuples};
use self::kinds::{Entry, Kinds, Section};
use self::numbers::Numbers;
use self::openings::KeccakOpenings;
use self::order::Order;
use self::power::Power;
use self::ring::Ring;
use self::ring_weight::RingWeight;
use self::rounds::Plain;
use self::scans::Scans;
use self::script::Script;
use self::selectors::Selectors;
use self::shape::{Shape, TableShape};
use self::table_weights::TableWeights;
use self::transcript::{Grind, Sponge, Tr};
use self::weights::KeccakWeights;
use self::whir::Whir;
use crate::programs::common::{
    CLAIM_LANES, ClaimList, ListRows, PAD_FIRST, PAD_LAST, RATE_LANES, Requests, SharedChannels, bytes_of,
    empty_list_digest, lanes, list_digest, one_block_expr, one_block_lanes, row_ids, statement_seed, statement_under,
};
use crate::witness::{CircuitWitness, KeccakCall};

/// The log of the identifiers a child keeps to itself on a channel: its scalars, its challenges, its points'
/// coordinates. A child's base is its index times that many, and below `2^62`, a table having `2^MAX_TABLE_LOG`
/// rows at most: the identifiers that are no child's, on a channel a child's reach, start at `2^62`.
const CHILD_RANGE_LOG: u32 = 32;

const _: () = assert!(CHILD_RANGE_LOG as usize + verifier::MAX_TABLE_LOG <= 62);
/// The exponent, past a child's base, its table sumcheck's point starts from: clear of its GKR's points.
const TABLE_POINT: u64 = 1 << 31;
/// The exponent that sets a child row's return from the sink of the table sumcheck's point apart from its return
/// from the sink of the GKR's.
const TABLE_SINK_RET: u64 = 1 << 46;
/// The exponent, past a child's base, its Keccak reduction's points start from: the first claim's, then each layer's.
const KECCAK_POINT: u64 = 1 << 30;
/// The exponent of a child row's return from the loop that puts the Keccak table's point on the point channel.
const KECCAK_SINK_RET: u64 = 1 << 43;
/// The coordinates of an instance of a pack: the low ones of the Keccak table's point.
const PACK_BITS: usize = verifier::keccak::PACK.trailing_zeros() as usize;
/// The exponents, past a child's base, the identifiers on the relay channel start from of the bus's point, of the
/// table sumcheck's challenges, and of the tables' weights by height: clear of the evaluations'.
const ZETA: u64 = 1 << 22;
const TABLE_CHALLENGES: u64 = 1 << 23;
const WEIGHTS: u64 = 1 << 24;
/// The exponent, past a child's base, its evaluations' identifiers on the relay channel start from: clear of the
/// coordinates of the point WHIR ends on.
const EVALS: u64 = 1 << 20;
/// The exponent, past a child's base, its numbers' identifiers on the relay channel start from: clear of the
/// evaluations'.
const NUMBERS: u64 = 1 << 21;
/// Where a child's flushes' program finds, past the child's base: the sums of the scans at the table sumcheck's
/// point, two a scan, and the values the program puts on the channel itself.
const TABLE_SCANS: u64 = 1 << 25;
const PUBLISHED: u64 = 1 << 26;
/// The variables of a slot of the Keccak states' block in a child's stack: the block is that many variables higher
/// than the Keccak table.
const SLOT_BITS: usize = 6;
/// And where the scans find each table's rows and height, and put their sums at the bus's point, two a scan.
const SHAPES: u64 = 1 << 27;
const SUFFIXES: u64 = 1 << 28;
/// Where `eq` of the table sumcheck's point and the point WHIR ends on is, by height.
const SAMES: u64 = 1 << 29;
/// The exponent the identifiers of the coordinates of the node's own point start from on the relay channel: past
/// every child's.
const OWN_POINT: u64 = 1 << 62;
/// The rates the verifier admits.
const RATES: usize = verifier::MAX_LOG_INV_RATE - verifier::MIN_LOG_INV_RATE + 1;
/// Bits of the number of a child's constraints.
const POWER_BITS: usize = 20;
/// Challenges the bus draws after its grind's: the rest of its weights, then `beta`.
const BUS_SAMPLES: u64 = 1 << verifier::layout::BUS_BITS;

/// `g^-1`: a counter's step down.
fn g_inv() -> K {
    gpow(u64::MAX - 1)
}

/// The identifier of the row after: `g^(z + 1)`.
fn next_ids() -> Recipe {
    row_ids(1, 1)
}

/// A point on the relay channel, on the values: its coordinates, the exponent their identifiers start from, and how
/// often each was read so far.
#[derive(Clone, Debug)]
pub struct Relay {
    from: u64,
    values: Vec<E>,
    reads: Vec<u64>,
}

impl Relay {
    fn new(from: u64, values: Vec<E>) -> Self {
        Self {
            from,
            reads: vec![0; values.len()],
            values,
        }
    }

    /// Read coordinate `j`: its identifier, the count the reader takes it under, and its value.
    fn read(&mut self, j: usize) -> (u64, u64, E) {
        let count = self.reads[j];
        self.reads[j] += 1;
        (gpow(self.from + j as u64).0, gpow(count).0, self.values[j])
    }

    /// The identifier of coordinate `j`, or the one it would have past the point's last.
    fn id(&self, j: usize) -> u64 {
        gpow(self.from + j as u64).0
    }

    /// The identifier before coordinate `j`'s: the one before the point's first, for `j` zero.
    fn below(&self, j: usize) -> u64 {
        (gpow(self.from + j as u64) * g_inv()).0
    }

    /// The count coordinate `j` is left under: the one the row it is of takes it back under.
    fn left(&self, j: usize) -> u64 {
        gpow(self.reads[j]).0
    }

    /// The channel's tuple: the value `value` of identifier `id` under `count`.
    fn at(bus: &Bus, id: &Expr, count: Expr, value: &Ext) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.relay), id.clone(), count],
            value.coords().to_vec(),
        ]
        .concat()
    }
}

/// The channels the node's tables talk on.
#[derive(Clone, Copy, Debug)]
pub struct Bus {
    /// A transcript's scalars, by index.
    scalar: K,
    /// A transcript's challenges, by index and by the scalars absorbed before.
    challenge: K,
    /// The transcript rows' state, and the end of a transcript.
    tr_wire: K,
    tr_end: K,
    /// A grind's ticket: the call whose third lane is a proof of work.
    grind: K,
    /// The sampling loop's state and return.
    sm_wire: K,
    sm_ret: K,
    /// The GKR's layers and rounds.
    gl_wire: K,
    gl_ret: K,
    gr_wire: K,
    gr_ret: K,
    /// The coordinates of the sumchecks' points, by index.
    point: K,
    /// The loop that takes the last point, until the phases after the GKR do.
    zs_wire: K,
    zs_ret: K,
    /// A child's tables' evaluations: the loop that reads them.
    ev_wire: K,
    ev_ret: K,
    /// The batch of the evaluations that are claims of the child's opening: from a row to the one before, what the
    /// claims after them leave, and the batch from the first on.
    ev_back: K,
    ev_tail: K,
    ev_head: K,
    /// The rounds of a sumcheck with no `eq` factor.
    pr_wire: K,
    pr_ret: K,
    /// The Keccak reduction's layers: their state, their return, and the instance weights beside the state.
    kl_wire: K,
    kl_ret: K,
    kl_mu: [K; 3],
    /// The Keccak claims' bit weights: the rows' state and the lane weights beside it, and the tuple a layer and its
    /// weights' row share.
    kw_wire: K,
    kw_lanes: [K; 4],
    kw_pair: K,
    /// The Keccak reduction's openings: their row's state and return, and what the row reads of the first and the
    /// last claim: the lane weights and the segment's coordinate of the first, the lane weights, the bit point and
    /// the instance weights of the last.
    ko_wire: K,
    ko_ret: K,
    ko_first: [K; 4],
    ko_sigma: K,
    ko_lanes: [K; 4],
    ko_point: K,
    kl_mu_end: [K; 3],
    /// The loop that puts the Keccak table's point on the point channel.
    ps_wire: K,
    ps_ret: K,
    /// The ring switch: its rows' state, the map's challenges beside it, its target's return, and the slices it
    /// hands the row that checks them.
    ring_wire: K,
    ring_ret: K,
    ring_side: [K; 3],
    ring_slice: K,
    /// The ring switch's weight: the point it weighs its claim at, a coordinate a tuple; the loop that copies a run
    /// of it; the weight's rows' states, a coordinate's and a row's; the products they hand on and hand over; and
    /// the lifted challenges the ring switch's rows hand on.
    rp: K,
    cp_wire: K,
    cp_ret: K,
    rw_head: K,
    rw_wire: K,
    rw_prod: K,
    ring_a: K,
    ring_g: K,
    /// A child's shape: its rows' state, the greatest height's return, and the Keccak table's height.
    sh_wire: K,
    sh_ret: K,
    sh_keccak: K,
    /// The table sumcheck's last check, which comes back up the shape's rows: from a row to the one before, the
    /// flushes' forms to the last row, and the whole from the first row to the child row.
    sh_back: K,
    sh_terminal: K,
    /// The rows that evaluate a child's constraints: their state, their return, and each table's sum.
    cn_wire: K,
    cn_ret: K,
    cn_sum: K,
    cn_leaf: K,
    cn_seed: K,
    /// The rows that evaluate a child's flushes' leaves: their state and their return.
    cf_wire: K,
    cf_ret: K,
    /// The tables' weights: their rows' state, the product that comes back up the rows, and their return.
    tw_wire: K,
    tw_back: K,
    tw_ret: K,
    /// A child's flushes: the loop over them.
    fl_wire: K,
    fl_ret: K,
    fl_forms: K,
    fl_first: K,
    fl_owed: K,
    /// The powers' rows' state and return.
    pw_wire: K,
    pw_ret: K,
    /// The numbers' rows' state and return.
    nm_wire: K,
    nm_ret: K,
    /// The entries of the node's kinds, which rows read as often as they ask.
    kinds: K,
    /// What the children's rows hand on beside their chain: the batch of the claims on the table of kinds.
    child_side: K,
    /// The DA digest of the child whose blobs the node states, from that child's row to the statement.
    da: K,
    /// The claims the children's lists put and the node's lists take.
    cover: K,
    /// The rows that scan a child's tables: their state, their sums beside it, and their return; and what a
    /// flush's padding rows add, from the program's rows to the flush's.
    sf_wire: K,
    sf_sums: K,
    sf_ret: K,
    cn_pad: K,
    /// The order of a child's blocks: its rows' state and return, a table's nodes, and the public tuple's.
    od_wire: K,
    od_ret: K,
    od_table: K,
    od_public: K,
    /// A node of a bus's tree, with its selector, and a node above blocks that shows its selector.
    sl_node: K,
    sl_show: K,
    sl_top: K,
    /// The rows that weigh the stacked columns: their state, in two tuples, their return, and a run of columns.
    cw_wire: K,
    cw_more: K,
    cw_ret: K,
    cw_run: K,
    /// A value rows read as often as they ask: a reader takes the tuple under a count and puts it back under the
    /// next, and the row the value is of puts it under no count and takes it back under the last.
    relay: K,
    /// The products of `eq` factors.
    eq_wire: K,
    eq_ret: K,
    /// WHIR: the levels, the bit rows and their bits, the queries, the paths and the leaves.
    lv_wire: K,
    lv_ret: K,
    /// Beside a level's state: the weights the claims so far leave at the last point.
    lv_side: K,
    fd_wire: K,
    fd_ret: K,
    fd_chal: K,
    bt_wire: K,
    bt_ret: K,
    bit: K,
    /// The query tables, of 32 words then of 64: their state, their return, and the tuples beside the state.
    qr_wire: [K; 2],
    qr_ret: [K; 2],
    qr_side: [[K; 10]; 2],
    /// The tuples beside a bit row's state, and the accumulators a level's bit rows return.
    bt_side: [K; 10],
    bt_side_ret: K,
    /// A leaf's words: a block's first nine lanes, and its last eight.
    words: [K; 2],
    /// A query's first subspace values, and the one past its last coordinate.
    what: K,
    what_top: K,
    mk_wire: K,
    mk_ret: K,
    qg_wire: K,
    lf_wire: K,
    lf_ret: K,
    /// The chain of the children's rows from the statement's: the row's `act`, the node's kind's IV, and the
    /// digest the batch's challenges come from.
    child: K,
}

/// The rows a witness walk fills, table by table, and the calls it makes.
#[derive(Clone, Debug)]
pub struct Trace {
    widths: Vec<usize>,
    rows: Vec<Vec<Row>>,
    keccak: Vec<KeccakCall>,
    /// How often each entry of the node's kinds was read so far.
    kinds: Vec<u64>,
    /// The rows each table held, and the reads each entry had, before this trace: a trace goes on from another's.
    before: Added,
}

/// What a walk adds to a trace: the rows of each table, and the reads of each entry of the node's kinds.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Added {
    rows: Vec<usize>,
    reads: Vec<u64>,
}

impl Added {
    fn and(&mut self, more: &Self) {
        for (rows, more) in self.rows.iter_mut().zip(&more.rows) {
            *rows += more;
        }
        for (reads, more) in self.reads.iter_mut().zip(&more.reads) {
            *reads += more;
        }
    }
}

impl Trace {
    /// A trace of tables of `widths` columns, which goes on from one that held `before`: its rows' indices and its
    /// entries' counts start there.
    fn after(widths: Vec<usize>, before: Added) -> Self {
        Self {
            rows: vec![Vec::new(); widths.len()],
            widths,
            keccak: Vec::new(),
            kinds: before.reads.clone(),
            before,
        }
    }

    /// What this trace added to the one it goes on from.
    fn added(&self) -> Added {
        Added {
            rows: self.rows.iter().map(Vec::len).collect(),
            reads: (self.kinds.iter().zip(&self.before.reads))
                .map(|(now, before)| now - before)
                .collect(),
        }
    }

    /// Append a trace that goes on from this one.
    ///
    /// # Panics
    ///
    /// If the trace goes on from another place.
    fn append(&mut self, more: Self) {
        for (table, rows) in more.rows.into_iter().enumerate() {
            assert_eq!(
                more.before.rows[table],
                self.len(table),
                "a trace that goes on from this one"
            );
            self.rows[table].extend(rows);
        }
        assert_eq!(
            more.before.reads, self.kinds,
            "a trace that goes on from this one's counts"
        );
        self.keccak.extend(more.keccak);
        self.kinds = more.kinds;
    }

    /// A row of `table`, zero everywhere, not yet in it.
    fn row(&self, table: usize) -> Row {
        Row::new(self.widths[table])
    }

    /// Append a row to `table`; its index.
    fn push(&mut self, table: usize, row: Row) -> usize {
        self.rows[table].push(row);
        self.len(table) - 1
    }

    /// The rows `table` holds so far: the index of its next row.
    fn len(&self, table: usize) -> usize {
        self.before.rows[table] + self.rows[table].len()
    }

    fn row_mut(&mut self, table: usize, row: usize) -> &mut Row {
        &mut self.rows[table][row - self.before.rows[table]]
    }

    /// Record a call of the Keccak component and return its output.
    fn call(&mut self, req: u64, input: [u64; STATE_LANES], wide: bool, full: bool) -> [u64; STATE_LANES] {
        let mut output = input;
        keccak256::keccak_f(&mut output);
        self.keccak.push(KeccakCall {
            req,
            input,
            wide,
            full,
            output,
        });
        output
    }

    fn calls(&self) -> usize {
        self.keccak.len()
    }

    fn call_mut(&mut self, call: usize) -> &mut KeccakCall {
        &mut self.keccak[call]
    }
}

/// A loop of one counter: its state columns.
#[derive(Clone, Debug)]
struct Loop {
    table: usize,
    cnt: Expr,
    ret: Expr,
    act: Expr,
    cont: Expr,
    last: Expr,
}

/// The sampling loop: a row draws one challenge.
#[derive(Clone, Debug)]
struct Samples {
    at: Loop,
    sid: Expr,
    cid: Expr,
    tag: Expr,
    rid: Expr,
    reads: Expr,
    value: Ext,
}

/// The loop that takes a point's coordinates off the point channel and puts them on the relay channel.
#[derive(Clone, Debug)]
struct Sink {
    at: Loop,
    rd: Expr,
    rid: Expr,
    reads: Expr,
    value: Ext,
}

/// The loop that puts a run of a relay's values on the point channel, the last first: the Keccak table's point,
/// which is the table sumcheck's from its last challenge back, as far as the table is high.
#[derive(Clone, Debug)]
struct Source {
    at: Loop,
    wr: Expr,
    rd: Expr,
    reads: Expr,
    value: Ext,
}

/// A child's row: its first permutation, what it reads before the GKR, and the calls of the loops.
#[derive(Clone, Debug)]
struct Child {
    table: usize,
    requests: u64,
    /// The request identifiers of the calls that open the children's public inputs, what the row's call leaves,
    /// and the child's two lists of claims, a scheme each.
    chain: u64,
    digest: [Expr; 16],
    lists: [ChildList; 2],
    /// The DA digest the child states, zero for none, and whether it is the one the node states.
    da: [Expr; 4],
    pick: Expr,
    /// The node's kind's IV, which the rows hand on from the statement's; and, of a child of that kind, the claim
    /// it states on its table of kinds, with the digest its statement leads with.
    node_iv: [Expr; 4],
    carried_value: Ext,
    carried_point: Vec<Ext>,
    tag: Tag,
    tag_requests: Vec<u64>,
    batch: Batch,
    iv: [Expr; 4],
    public: [Expr; 4],
    init_out: Ext,
    act: Expr,
    stack: Expr,
    depth: Expr,
    bus_bits: Expr,
    rate: Ext,
    /// Which rate the verifier admits the child's is, a flag each.
    rates: [Expr; RATES],
    root: [Ext; 2],
    ood_value: Ext,
    /// The weight the out-of-domain claim leaves at the point WHIR ends on.
    ood_weight: Ext,
    weight_first: Ext,
    shared: Ext,
    count: Ext,
    count_inv: Ext,
    entries: [Expr; 28],
    /// How many parameters the child's proof leads with and how many numbers its shape takes, as powers of `g`,
    /// and the identifier of the first scalar past the parameters.
    params: Expr,
    numbers: Expr,
    first: Expr,
    /// The child's kind among the node's: the identifier its entries there start from. And what the row reads of
    /// the kind's header: its IV, whether it is the node's own, where the Keccak table's output lanes' evaluations
    /// start past the child's base, and how often each entry of the header was read before.
    kind: Expr,
    kind_iv: [Expr; 4],
    own: Expr,
    outputs_from: Expr,
    /// How many constraints the kind has, as a word.
    constraints: Expr,
    header_reads: [Expr; interp::HEADER],
    cid_ood: Expr,
    cid_bus: Expr,
    sid_gkr: Expr,
    cid_gkr: Expr,
    xi: Ext,
    xi_ground: Expr,
    xi_bits: Expr,
    sid_xi: Expr,
    table_rounds: Expr,
    table_claim: Ext,
    table_end: Ext,
    sid_table: Expr,
    cid_table: Expr,
    evaluations_count: Expr,
    sid_keccak: Expr,
    cid_keccak: Expr,
    keccak_value: Ext,
    /// The Keccak reduction's committed outputs' word, and the batch of the stacked columns' evaluations and the
    /// claims after them: with the ring switch's target they are the claim WHIR starts from.
    keccak_word: Ext,
    stacked: Ext,
    keccak_low: Vec<Ext>,
    keccak_mu: Vec<Ext>,
    keccak_lanes: Vec<Ext>,
    keccak_sigma: Ext,
    outputs_at: Expr,
    keccak_len: Expr,
    keccak_end: Ext,
    sid_layers: Expr,
    cid_layers: Expr,
    keccak_point: Expr,
    ring_bits: Expr,
    ring_map: Vec<Ext>,
    gamma: Ext,
    ring_target: Ext,
    ring_weight: Ext,
    /// How many tables the child has, and `g` to its Keccak table's height.
    tables: Expr,
    keccak_height: Expr,
    /// How many steps the program of the child's constraints has, and how often its rows read `xi` and the constant
    /// one.
    program: Expr,
    weight_reads: Expr,
    xi_reads: Expr,
    one_reads: Expr,
    /// How many flushes the child has, and how many steps the program of their leaves and of its structure columns.
    flushes: Expr,
    leaf_program: Expr,
    /// How many rows scan the child's tables at the table sumcheck's point, and how many at the bus's.
    table_scans: Expr,
    scans: Expr,
    /// Whether a block lies under the second child of the root of each tree: the bus's two, and the stack's.
    tops: [Expr; 3],
    /// The public tuple's block in the push side's tree: its node, as a power of `g`, and its selector.
    public_node: Expr,
    public_selector: Ext,
    /// The Keccak states' block in the child's stack: its node, as a power of `g`; that squared six times, the node
    /// of its first slot; and its selector at the point WHIR ends on.
    states_node: Expr,
    states_slots: [Expr; SLOT_BITS],
    states_selector: Ext,
    /// The stacked columns' claims: how many rows weigh them, the power of the batching challenge the claim past
    /// them takes, and their batched weight at the point WHIR ends on.
    weights_rows: Expr,
    claims_power: Ext,
    columns_weight: Ext,
    /// The other claims' weights there. The word's: `eq` of its point and that point on the slots' variables, which
    /// the openings' row hands back; `eq` on the Keccak table's, which the row reads, with how often it was read;
    /// their product; and that under the states' selector. The ring switch's under the states' selector, the
    /// out-of-domain claim's under the batching challenge, and the two claims past the columns under their power.
    word_same: Ext,
    keccak_same: Ext,
    keccak_same_reads: Expr,
    word_weight: Ext,
    word_placed: Ext,
    ring_placed: Ext,
    ood_scaled: Ext,
    claims_tail: Ext,
    /// What the table sumcheck starts from: the bus's weights of the public tuple's words, which the row reads, and
    /// how often each was read before; the tuple's fingerprint; what the child's blocks owe the two trees; `xi`
    /// squared and to the number of the child's constraints; and what the tables owe the three trees, under `xi`'s
    /// powers.
    public_weights: [Ext; 4],
    public_reads: [Expr; 4],
    public_fingerprint: Ext,
    owed: [Ext; 2],
    xi_squared: Ext,
    xi_power: Ext,
    owed_all: Ext,
    /// `beta`, where the row reads it to put one more than it beside the evaluations, and how often that is read.
    beta: Ext,
    beta_at: Expr,
    one_beta_reads: Expr,
    sid_openings: Expr,
    cid_openings: Expr,
    keccak_committed: Ext,
    sid_head: Expr,
    cid_head: Expr,
    levels: Expr,
    target: Ext,
    whir_weight: Ext,
    sid_end: Expr,
    cid_end: Expr,
    values: [Ext; 3],
    point: Expr,
}

/// The node's statement: one row that hashes the lists of claims the node states into its public input.
#[derive(Clone, Debug)]
struct Statement {
    table: usize,
    /// The exponent of its call's request.
    request: u64,
    /// How many children the node has, as a power of `g`.
    count: Expr,
    /// Four lists, each of which takes its claims off the channel: the two the node states, a scheme each, then
    /// the two of the claims its children state beside those. A list's first row among the lists' rows, `g` to how
    /// many claims it has, and the request of its last call.
    entries: [Expr; 4],
    counts: [Expr; 4],
    requests: [Expr; 4],
    /// What the stated lists' last calls leave, their digests first, and what the statement's call leaves, the
    /// node's public input first.
    digests: [[Expr; 16]; 2],
    output: [Expr; 16],
    /// The first lanes the other two lists' last calls leave: every call's are taken.
    others: [[Expr; 2]; 2],
    /// The DA digest the node states, a child's, and whether it states one: zero if not.
    da: [Expr; 4],
    has_da: Expr,
    /// What the statement leads with: the node's kind's IV, and the claim the node states on its table of kinds, a
    /// value and a point, under one digest.
    iv: [Expr; 4],
    value: Ext,
    tag: Tag,
    tag_requests: Vec<u64>,
    /// The batch of its children's claims on the table of kinds: what the chain's end hands back, the state the
    /// challenges come from, and the sumcheck's rounds. The claim the node states is at the rounds' challenges.
    digest_end: [Expr; 4],
    power_end: Ext,
    target: Ext,
    weight: Ext,
    batch_requests: Vec<u64>,
    state: [Expr; STATE_LANES],
    rounds: Vec<BatchRound>,
}

/// A round of the statement's sumcheck: the message's constant and high coefficients, the state its challenge is
/// the first lanes of, the two products of the next claim, and how often the challenge was read.
#[derive(Clone, Debug)]
struct BatchRound {
    low: Ext,
    high: Ext,
    state: [Expr; STATE_LANES],
    partial: Ext,
    claim: Ext,
    reads: Expr,
}

/// The seed of the digest the children's rows chain.
fn chain_seed() -> [u64; 4] {
    lanes(&keccak256::hash(b"leanCircuit node chain v1"))
}

/// The seed of the state a batch's challenges come from.
fn batch_seed() -> [u64; 4] {
    lanes(&keccak256::hash(b"leanCircuit node batch v1"))
}

/// What a child's walk leaves for the batch: whether it is of the node's kind, the challenge its Keccak reduction
/// starts with, and, of a child of the node's kind, its table of kinds' constants at its point, that point, and the
/// claim it states: those are zeros of a child of another kind.
#[derive(Clone, Debug)]
struct Carried {
    own: bool,
    sigma: E,
    evals: Vec<E>,
    at_table: Vec<E>,
    point: Vec<E>,
    value: E,
}

/// A node's batch, as its prover has it: how many children are of the node's kind, the digest before each child
/// and past the last, the two challenges, the sumcheck's messages and challenges, the sum it starts from, and the
/// table's value at the challenges.
#[derive(Clone, Debug)]
struct Batched {
    owns: usize,
    digests: Vec<[u64; 4]>,
    mu: E,
    lambda: E,
    messages: Vec<(E, E)>,
    point: Vec<E>,
    target: E,
    weight: E,
    value: E,
}

/// The inverse of each of `values`, and zero of a zero: one inversion, and three multiplications a value.
fn inverses_of(values: &[K]) -> Vec<K> {
    let mut product = K::ONE;
    let before: Vec<K> = (values.iter())
        .map(|&value| {
            let so_far = product;
            if value != K::ZERO {
                product = product * value;
            }
            so_far
        })
        .collect();
    let mut inverse = product.inv();
    let mut inverses = vec![K::ZERO; values.len()];
    for ((slot, &value), &so_far) in inverses.iter_mut().zip(values).zip(&before).rev() {
        if value != K::ZERO {
            *slot = inverse * so_far;
            inverse = inverse * value;
        }
    }
    inverses
}

/// Pairs a task of a round of the batch's sumcheck takes.
const PAIRS_A_TASK: usize = 1 << 11;

/// `g^e`, as [`verifier::circuit::gpow`] has it, on the prover's field, whose products are the machine's: a walk
/// takes a power for most cells that hold an identifier.
pub(crate) fn gpow(e: u64) -> K {
    static SQUARES: std::sync::OnceLock<[F64; 64]> = std::sync::OnceLock::new();
    let squares = SQUARES.get_or_init(|| std::array::from_fn(|i| F64(verifier::circuit::gpow(1 << i).0)));
    let mut e = e % u64::MAX;
    let mut result = F64(1);
    while e > 0 {
        result *= squares[e.trailing_zeros() as usize];
        e &= e - 1;
    }
    K(result.0)
}

/// A round's message, of a table and weights on a cube: its constant coefficient and its highest. The batch's
/// sumcheck is on the prover's field, whose products are the machine's.
fn batch_sums(table: &[F128], weights: &[F128]) -> (F128, F128) {
    let pairs = table.len() / 2;
    parallel::map_reduce(
        pairs.div_ceil(PAIRS_A_TASK),
        || (F128::ZERO, F128::ZERO),
        |task| {
            (task * PAIRS_A_TASK..pairs.min((task + 1) * PAIRS_A_TASK)).fold(
                (F128::ZERO, F128::ZERO),
                |(low, high), pair| {
                    let (even, odd) = (2 * pair, 2 * pair + 1);
                    (
                        low + weights[even] * table[even],
                        high + (weights[even] + weights[odd]) * (table[even] + table[odd]),
                    )
                },
            )
        },
        |(low, high), (more_low, more_high)| (low + more_low, high + more_high),
    )
}

/// A cube with its low variable at `challenge`.
fn batch_fold(cube: &[F128], challenge: F128) -> Vec<F128> {
    parallel::map_collect(cube.len() / 2, |pair| {
        let (even, odd) = (cube[2 * pair], cube[2 * pair + 1]);
        even + challenge * (even + odd)
    })
}

/// `eq` of every index of a cube and `point`, from the low bit.
fn eq_cube(point: &[E]) -> Vec<F128> {
    let mut cube = vec![F128::ONE];
    for &coordinate in point {
        let coordinate = F128::from(coordinate);
        let high: Vec<F128> = cube.iter().map(|&low| low * coordinate).collect();
        for (low, &high) in cube.iter_mut().zip(&high) {
            *low += high;
        }
        cube.extend(high);
    }
    cube
}

/// What a child's row holds of the batch.
#[derive(Clone, Debug)]
struct Batch {
    request: u64,
    digest_before: [Expr; 4],
    digest: [Expr; 16],
    mu: Ext,
    lambda: Ext,
    power: Ext,
    target: Ext,
    weight: Ext,
    top: Expr,
    /// Read on the relay channel, a value and the count it is read under: the table of kinds' columns at the
    /// child's point, that point's coordinates, and the node's point's.
    evals: Vec<(Ext, Expr)>,
    at_table: Vec<(Ext, Expr)>,
    point: Vec<(Ext, Expr)>,
    /// The products, in the order the row defines them.
    eq_table: Vec<Ext>,
    lambdas: [Ext; 2],
    scaled: [Ext; kinds::COLUMNS_LOG],
    columns: [Ext; 2],
    eq_carried: Vec<Ext>,
    horner: Vec<Ext>,
    sums: [Ext; 7],
}

/// The cells of a child's row the batch reads.
struct BatchRow<'a> {
    own: &'a Expr,
    act: &'a Expr,
    id: &'a Expr,
    base: &'a Expr,
    table_rounds: &'a Expr,
    sigma: &'a Ext,
    node_iv: &'a [Expr; 4],
    carried_point: &'a [Ext],
    carried_value: &'a Ext,
}

impl Batch {
    /// The batch's part of a child's row. The row takes the chain's two tuples and hands them on: a child of the
    /// node's kind adds its challenge to the digest, and its two claims, under the next two powers of `mu`, to the
    /// sum and to the weight at the node's point.
    ///
    /// The child's proof gives the table of kinds' columns at the table sumcheck's point, `e_c`: its new claim is
    /// `sum_c lambda^c e_c`, of weight `eq(point, row) prod_b ((1 + y_b) + lambda^(2^b) y_b)` over a column's bits
    /// `y`. The claim it states is a value at a point, of weight `eq` of that point.
    #[allow(clippy::too_many_lines)]
    fn build(
        t: &mut TableBuilder,
        shared: &SharedChannels,
        bus: &Bus,
        requests: &mut Requests,
        row: &BatchRow,
        variables: usize,
    ) -> Self {
        let &BatchRow {
            own,
            act,
            id,
            base,
            table_rounds,
            sigma,
            node_iv,
            carried_point,
            carried_value,
        } = row;
        let height = variables - kinds::COLUMNS_LOG;
        let request = requests.take();
        let digest_before: [Expr; 4] = t.committed_array("batch digest before");
        let digest: [Expr; 16] = t.committed_array("batch digest");
        let [mu, lambda, power, target, weight] =
            ["mu", "lambda", "mu power", "batch target", "batch weight"].map(|name| Ext::committed(t, name));
        // The chain: the digest of the challenges of the children of the node's kind so far.
        t.pull(
            "child: from the row before",
            Statement::link(bus, id.clone(), act.clone(), node_iv, &digest_before),
        );
        let digest_after: [Expr; 4] =
            std::array::from_fn(|l| &digest_before[l] + &(own * &(&digest[l] + &digest_before[l])));
        t.push(
            "child: to the row after",
            Statement::link(bus, id * gpow(1), act.clone(), node_iv, &digest_after),
        );
        let message: Vec<Expr> = (chain_seed().iter().map(|&l| act * K(l)))
            .chain(digest_before.iter().cloned())
            .chain(sigma.coords())
            .collect();
        let req = t.structure("batch req", row_ids(request, 1));
        keccak_call(
            t,
            &shared.keccak,
            "child: batch digest",
            &req,
            &one_block_expr(&message),
            &CallOutput::Wide(Box::new(digest.clone())),
            None,
        );
        // What a child of the node's kind reads on the relay channel.
        let top = t.committed("last table challenge");
        t.constrain(&(&top + &(&(base * table_rounds) * gpow(TABLE_CHALLENGES - 1))));
        // A row of a child of another kind reads nothing: its cells are zero.
        let other = act + own;
        let read = |t: &mut TableBuilder, name: String, at: Expr| -> (Ext, Expr) {
            let value = Ext::committed(t, &name);
            let reads = t.committed(format!("{name} reads"));
            for cell in value.coords().iter().chain([&reads]) {
                t.constrain(&(&other * cell));
            }
            ext::nonzero_where(t, &reads, own, act);
            t.flush(
                Direction::Pull,
                format!("child: {name}"),
                Relay::at(bus, &at, reads.clone(), &value),
                Some(own),
            );
            t.flush(
                Direction::Push,
                format!("child: {name} back"),
                Relay::at(bus, &at, &reads * gpow(1), &value),
                Some(own),
            );
            (value, reads)
        };
        // The table of kinds is a node's first table: its identifiers' column and its fields' follow one committed
        // column. Its point is the table sumcheck's from its last challenge back.
        let evals: Vec<(Ext, Expr)> = (0..=kinds::FIELDS)
            .map(|column| {
                read(
                    t,
                    format!("kinds column {column}"),
                    base * gpow(EVALS + 1 + column as u64),
                )
            })
            .collect();
        let at_table: Vec<(Ext, Expr)> = (0..height)
            .map(|k| read(t, format!("kinds point {k}"), &top * gpow(u64::MAX - k as u64)))
            .collect();
        let point: Vec<(Ext, Expr)> = (0..variables)
            .map(|k| {
                let at = Expr::constant(gpow(OWN_POINT + k as u64));
                read(t, format!("node point {k}"), at)
            })
            .collect();
        // `eq` of two coordinates, on a row of a child of the node's kind.
        let one = Ext::base(own);
        let eq = |a: &Ext, b: &Ext| one.plus(a).plus(b);
        let mut eq_table = Vec::new();
        let mut running = eq(&at_table[0].0, &point[kinds::COLUMNS_LOG].0);
        for k in 1..height {
            let factor = eq(&at_table[k].0, &point[kinds::COLUMNS_LOG + k].0);
            running = define(t, &format!("batch table eq {k}"), &running.times(&factor));
            eq_table.push(running.clone());
        }
        let table_eq = running;
        let lambda2 = define(t, "lambda 2", &lambda.times(&lambda));
        let lambda4 = define(t, "lambda 4", &lambda2.times(&lambda2));
        let powers = [lambda.clone(), lambda2.clone(), lambda4.clone()];
        let scaled: [Ext; kinds::COLUMNS_LOG] =
            std::array::from_fn(|b| define(t, &format!("batch column {b}"), &powers[b].times(&point[b].0)));
        let factor = |b: usize| one.plus(&point[b].0).plus(&scaled[b]);
        let columns01 = define(t, "batch columns 01", &factor(0).times(&factor(1)));
        let columns = define(t, "batch columns", &columns01.times(&factor(2)));
        let mut eq_carried = Vec::new();
        let mut running = eq(&carried_point[0], &point[0].0);
        for k in 1..variables {
            let factor = eq(&carried_point[k], &point[k].0);
            running = define(t, &format!("batch carried eq {k}"), &running.times(&factor));
            eq_carried.push(running.clone());
        }
        let carried_eq = running;
        let mut horner = Vec::new();
        let mut sum = evals[kinds::FIELDS].0.clone();
        for column in (0..kinds::FIELDS).rev() {
            let above = define(t, &format!("batch evals {column}"), &lambda.times(&sum));
            sum = evals[column].0.plus(&above);
            horner.push(above);
        }
        let new_target = define(t, "batch new target", &power.times(&sum));
        let power1 = define(t, "mu power 1", &power.times(&mu));
        let carried_target = define(t, "batch carried target", &power1.times(carried_value));
        let power2 = define(t, "mu power 2", &power1.times(&mu));
        let table_weight = define(t, "batch table weight", &table_eq.times(&columns));
        let new_weight = define(t, "batch new weight", &power.times(&table_weight));
        let carried_weight = define(t, "batch carried weight", &power1.times(&carried_eq));
        // The sums, which only a child of the node's kind adds to.
        let adds = |before: &Ext, more: &Ext| -> [Expr; 2] {
            let (before, more) = (before.coords(), more.coords());
            std::array::from_fn(|i| &before[i] + &(own * &more[i]))
        };
        t.pull(
            "child: batch before",
            Statement::side(
                bus,
                id.clone(),
                &mu,
                &lambda,
                [power.coords(), target.coords(), weight.coords()],
            ),
        );
        t.push(
            "child: batch after",
            Statement::side(
                bus,
                id * gpow(1),
                &mu,
                &lambda,
                [
                    adds(&power, &power2.plus(&power)),
                    adds(&target, &new_target.plus(&carried_target)),
                    adds(&weight, &new_weight.plus(&carried_weight)),
                ],
            ),
        );
        Self {
            request,
            digest_before,
            digest,
            mu,
            lambda,
            power,
            target,
            weight,
            top,
            evals,
            at_table,
            point,
            eq_table,
            lambdas: [lambda2, lambda4],
            scaled,
            columns: [columns01, columns],
            eq_carried,
            horner,
            sums: [
                new_target,
                power1,
                carried_target,
                power2,
                table_weight,
                new_weight,
                carried_weight,
            ],
        }
    }

    /// Fill the batch's cells of the children's rows, the first row of `table` on, once the batch is known: each
    /// row's digest, the sums before it, and what a child of the node's kind reads and multiplies. The node's point
    /// is on the relay `relay`.
    fn fill(&self, trace: &mut Trace, table: usize, carried: &[Carried], batched: &Batched, relay: &mut Relay) {
        let (mu, lambda) = (batched.mu, batched.lambda);
        let (mut power, mut target, mut weight) = (E::ONE, E::ZERO, E::ZERO);
        for (z, child) in carried.iter().enumerate() {
            let before = batched.digests[z];
            let message: Vec<u64> = (chain_seed().into_iter())
                .chain(before)
                .chain([child.sigma.c0, child.sigma.c1])
                .collect();
            let request = gpow(self.request + z as u64).0;
            let digest = trace.call(request, one_block_lanes(&message), true, false);
            let one = if child.own { E::ONE } else { E::ZERO };
            let point: Vec<(u64, E)> = (0..self.point.len())
                .map(|k| {
                    if child.own {
                        let (_, reads, value) = relay.read(k);
                        (reads, value)
                    } else {
                        (0, E::ZERO)
                    }
                })
                .collect();
            let row = trace.row_mut(table, z);
            for (column, word) in self.digest_before.iter().zip(before) {
                row.set(column, word);
            }
            for (column, &lane) in self.digest.iter().zip(&digest[..16]) {
                row.set(column, lane);
            }
            row.set_ext(&self.mu, mu);
            row.set_ext(&self.lambda, lambda);
            row.set_ext(&self.power, power);
            row.set_ext(&self.target, target);
            row.set_ext(&self.weight, weight);
            for ((value, reads), &(count, coordinate)) in self.point.iter().zip(&point) {
                row.set_ext(value, coordinate);
                row.set(reads, count);
            }
            let columns = kinds::COLUMNS_LOG;
            let mut table_eq = one + child.at_table[0] + point[columns].1;
            for (k, cell) in self.eq_table.iter().enumerate() {
                table_eq *= one + child.at_table[1 + k] + point[columns + 1 + k].1;
                row.set_ext(cell, table_eq);
            }
            let lambda2 = lambda * lambda;
            let lambda4 = lambda2 * lambda2;
            row.set_ext(&self.lambdas[0], lambda2);
            row.set_ext(&self.lambdas[1], lambda4);
            let scaled: Vec<E> = ([lambda, lambda2, lambda4].iter().zip(&point))
                .map(|(&power, &(_, coordinate))| power * coordinate)
                .collect();
            for (cell, &value) in self.scaled.iter().zip(&scaled) {
                row.set_ext(cell, value);
            }
            let factor = |b: usize| one + point[b].1 + scaled[b];
            let columns01 = factor(0) * factor(1);
            let of_columns = columns01 * factor(2);
            row.set_ext(&self.columns[0], columns01);
            row.set_ext(&self.columns[1], of_columns);
            let mut carried_eq = one + child.point[0] + point[0].1;
            for (k, cell) in self.eq_carried.iter().enumerate() {
                carried_eq *= one + child.point[1 + k] + point[1 + k].1;
                row.set_ext(cell, carried_eq);
            }
            let mut sum = child.evals[kinds::FIELDS];
            for (cell, column) in self.horner.iter().zip((0..kinds::FIELDS).rev()) {
                let above = lambda * sum;
                row.set_ext(cell, above);
                sum = child.evals[column] + above;
            }
            let new_target = power * sum;
            let power1 = power * mu;
            let carried_target = power1 * child.value;
            let power2 = power1 * mu;
            let table_weight = table_eq * of_columns;
            let new_weight = power * table_weight;
            let carried_weight = power1 * carried_eq;
            let sums = [
                new_target,
                power1,
                carried_target,
                power2,
                table_weight,
                new_weight,
                carried_weight,
            ];
            for (cell, value) in self.sums.iter().zip(sums) {
                row.set_ext(cell, value);
            }
            if child.own {
                power = power2;
                target += new_target + carried_target;
                weight += new_weight + carried_weight;
            }
        }
        assert_eq!(target, batched.target, "the sum the batch starts from");
        assert_eq!(weight, batched.weight, "the batch's weight at the node's point");
    }
}

/// The digest a node's statement leads with, in a row: a sponge over the node's seed, an IV, a value and a point.
/// The state each block's call leaves but the last, and what the last leaves, the digest first.
#[derive(Clone, Debug)]
struct Tag {
    states: Vec<[Expr; STATE_LANES]>,
    digest: [Expr; 16],
}

/// The seed of the digest a node's statement leads with.
fn node_seed() -> [u64; 4] {
    lanes(&keccak256::hash(b"leanCircuit node v1"))
}

/// The lanes a node's digest hashes: the seed, the IV, the value and the point.
fn tag_message(iv: [u64; 4], point: &[E], value: E) -> Vec<u64> {
    (node_seed().into_iter())
        .chain(iv)
        .chain([value.c0, value.c1])
        .chain(point.iter().flat_map(|coordinate| [coordinate.c0, coordinate.c1]))
        .collect()
}

/// The blocks of a sponge over a message of `lanes` lanes, and the two lanes its padding marks.
fn tag_blocks(lanes: usize) -> (usize, usize, usize) {
    let blocks = lanes / RATE_LANES + 1;
    (blocks, lanes, blocks * RATE_LANES - 1)
}

/// The digest a node's statement leads with, of its kind's IV and of the claim it states on its table of kinds.
pub fn node_tag(iv: [u64; 4], point: &[E], value: E) -> [u64; 4] {
    let mut message = tag_message(iv, point, value);
    let (blocks, first, last) = tag_blocks(message.len());
    message.resize(blocks * RATE_LANES, 0);
    message[first] ^= PAD_FIRST;
    message[last] ^= PAD_LAST;
    let mut state = [0u64; STATE_LANES];
    for block in message.chunks(RATE_LANES) {
        for (lane, word) in state.iter_mut().zip(block) {
            *lane ^= word;
        }
        keccak256::keccak_f(&mut state);
    }
    [state[0], state[1], state[2], state[3]]
}

impl Tag {
    /// The sponge over `message` in the table `t`, a block a call of the requests `requests`. `one` is the unit of
    /// the padding's constants: one on the rows that hash, zero on padding rows.
    fn build(
        t: &mut TableBuilder,
        shared: &SharedChannels,
        name: &str,
        requests: &[Expr],
        message: &[Expr],
        one: &Expr,
    ) -> Self {
        let (blocks, first, last) = tag_blocks(message.len());
        assert_eq!(requests.len(), blocks, "a request a block");
        let mut padded = message.to_vec();
        padded.resize(blocks * RATE_LANES, Expr::zero());
        padded[first] = &padded[first] + &(one * K(PAD_FIRST));
        padded[last] = &padded[last] + &(one * K(PAD_LAST));
        let mut states: Vec<[Expr; STATE_LANES]> = Vec::new();
        let digest: [Expr; 16] = t.committed_array(&format!("{name} digest"));
        for (k, (block, request)) in padded.chunks(RATE_LANES).zip(requests).enumerate() {
            let input: [Expr; STATE_LANES] = std::array::from_fn(|l| {
                let carried = states.last().map_or_else(Expr::zero, |state| state[l].clone());
                if l < RATE_LANES { &carried + &block[l] } else { carried }
            });
            let output = if k + 1 < blocks {
                let state: [Expr; STATE_LANES] = t.committed_array(&format!("{name} state {k}"));
                states.push(state.clone());
                CallOutput::Full(Box::new(state))
            } else {
                CallOutput::Wide(Box::new(digest.clone()))
            };
            keccak_call(
                t,
                &shared.keccak,
                &format!("{name} {k}"),
                request,
                &input,
                &output,
                None,
            );
        }
        Self { states, digest }
    }

    /// Fill the sponge's cells in `row` for `message`, its calls of the requests `requests`. Returns the digest.
    fn fill(&self, trace: &mut Trace, row: &mut Row, requests: &[u64], message: &[u64]) -> [u64; 4] {
        let (blocks, first, last) = tag_blocks(message.len());
        let mut padded = message.to_vec();
        padded.resize(blocks * RATE_LANES, 0);
        padded[first] ^= PAD_FIRST;
        padded[last] ^= PAD_LAST;
        let mut state = [0u64; STATE_LANES];
        for (k, block) in padded.chunks(RATE_LANES).enumerate() {
            for (lane, word) in state.iter_mut().zip(block) {
                *lane ^= word;
            }
            let more = k + 1 < blocks;
            state = trace.call(requests[k], state, true, more);
            let cells: &[Expr] = if more { &self.states[k] } else { &self.digest };
            for (column, &lane) in cells.iter().zip(&state) {
                row.set(column, lane);
            }
        }
        [state[0], state[1], state[2], state[3]]
    }
}

/// What a child's row holds of one of the child's two lists of claims: whether the child has claims of the scheme;
/// `g` to how many; the list's first row among the lists' rows; the request of its last call; and what that call
/// leaves, the list's digest first, or the empty list's digest.
#[derive(Clone, Debug)]
struct ChildList {
    has: Expr,
    count: Expr,
    entry: Expr,
    request: Expr,
    out: [Expr; 16],
}

/// The lists' table in a witness walk, as the lists' rows.
struct TraceRows<'a> {
    trace: &'a mut Trace,
    table: usize,
}

impl ListRows for TraceRows<'_> {
    fn set(&mut self, row: usize, column: &Expr, value: u64) {
        while self.trace.len(self.table) <= row {
            let empty = self.trace.row(self.table);
            self.trace.push(self.table, empty);
        }
        self.trace.row_mut(self.table, row).set(column, value);
    }

    fn call(&mut self, req: u64, input: [u64; STATE_LANES], wide: bool, full: bool) -> [u64; STATE_LANES] {
        self.trace.call(req, input, wide, full)
    }
}

/// A claim's place in a list a node states: by its bytes, the public key's then the message's.
fn claim_bytes(claim: &[u64; CLAIM_LANES]) -> [[u8; 8]; CLAIM_LANES] {
    claim.map(u64::to_le_bytes)
}

/// The node: its kind, which reads no child's size, and its tables' columns.
#[derive(Clone, Debug)]
pub struct Node {
    /// The kind: its parameters are its tables' rows, a table each in the tables' order, but for the statement's
    /// one row and the Keccak table's, which are the calls the others make.
    pub kind: CircuitKind,
    statement: Statement,
    child: Child,
    tr: Tr,
    grind: Grind,
    samples: Samples,
    layers: Layers,
    rounds: Rounds,
    sink: Sink,
    evals: Evals,
    whir: Whir,
    plain: Plain,
    keccak: KeccakLayers,
    source: Source,
    weights: KeccakWeights,
    openings: KeccakOpenings,
    products: EqProducts,
    ring: Ring,
    copy: Copy,
    ring_weight: RingWeight,
    shape: Shape,
    constraints: Program,
    flushes: Flushes,
    leaves: Program,
    table_weights: TableWeights,
    order: Order,
    selectors: Selectors,
    power: Power,
    scans: Scans,
    columns: Columns,
    numbers: Numbers,
    lists: ClaimList,
    /// The kinds of child the node takes, as its table of entries holds them: its own kind first, whose IV is
    /// `iv`, then the others, each with its IV.
    kinds: Kinds,
    iv: verifier::Digest,
    others: Vec<(CircuitKind, verifier::Digest)>,
    /// The programs of each kind the node takes, by the kind's number among them: the witness walks every child of
    /// a kind by the same ones.
    programs: Vec<Programs>,
    /// How many of the Keccak table's committed columns ride the spare slots of the Keccak states' block.
    spare: usize,
    /// What the walk of a child adds to a trace, by the child's shape, as the walks so far found it: knowing it,
    /// the children's walks start where the ones before will end, and run side by side.
    shapes: Shapes,
    /// In each table, the cells that hold the inverse of a count a row reads under: the count's column, then the
    /// inverse's.
    inverses: Vec<Vec<(usize, usize)>>,
}

/// A child's shape: its kind's IV, its parameters, its rate as its transcript has it, and how many claims it states
/// of each scheme.
type ChildShape = ([u8; 32], Vec<u64>, E, [usize; 2]);
type Shapes = std::sync::Arc<std::sync::Mutex<std::collections::HashMap<ChildShape, std::sync::Arc<Added>>>>;
/// The shapes a node remembers the walks of: past that many it forgets them all, so that a node that meets a new
/// shape every time holds a bounded memory of them.
const SHAPES_KEPT: usize = 32;

/// What the native verifier reads of a child's proof: its parameters, its circuit, and the values it walked.
type Native = (Vec<u64>, Circuit, verifier::circuit::CircuitRead);

/// The programs the node runs for a child of a kind: the constraints', the flushes', and what the flushes' holds
/// past the flushes' leaves, with the scans and the numbers it reads.
#[derive(Clone, Debug)]
struct Programs {
    constraints: Vec<interp::Step>,
    leaves: Vec<interp::Step>,
    program: interp::KindProgram,
}

impl Programs {
    fn of(kind: &CircuitKind) -> Self {
        let program = interp::programs(kind);
        Self {
            constraints: interp::constraints(kind),
            leaves: [interp::flushes(kind), program.steps.clone()].concat(),
            program,
        }
    }
}

/// A child of the node: a kind of circuit, and a proof of an instance of it.
#[derive(Clone, Copy, Debug)]
pub struct ChildProof<'a> {
    /// The child's kind.
    pub kind: &'a CircuitKind,
    /// The IV the child's transcript starts from: the kind's.
    pub iv: verifier::Digest,
    /// The child's public input.
    pub public_input: [u8; 32],
    /// The child's proof, which leads with its parameters.
    pub proof: &'a [u8],
    /// The claims the child states, a list a scheme, as its statement hashes them.
    pub claims: [&'a [[u64; CLAIM_LANES]]; 2],
    /// Of a child of the node's own kind, the claim it states on its table of kinds: a point and the value there.
    pub deferred: Option<(&'a [E], E)>,
    /// The DA commitment the child states, if it states one.
    pub da: Option<[u8; 32]>,
}

/// A node's instance on its children: the circuit, its witness, its public input and its parameters.
#[derive(Clone, Debug)]
pub struct NodeInstance {
    /// The parameters: the tables' rows.
    pub params: Vec<u64>,
    /// The circuit, the kind's instance at the parameters.
    pub circuit: Circuit,
    /// The witness.
    pub witness: CircuitWitness,
    /// The node's public input.
    pub public: [u8; 32],
    /// The claims the node states, a list a scheme, in order, each once: those asked for, or all its children's.
    pub claims: [Vec<[u64; CLAIM_LANES]>; 2],
    /// The claim the node states on its table of kinds: a point and the value there.
    pub deferred: (Vec<E>, E),
    /// The DA commitment the node states: one child's, or none.
    pub da: Option<[u8; 32]>,
}

impl Node {
    /// The node that takes proofs of its own kind and of `others`, at any rate the verifier admits.
    ///
    /// The node's kind holds what it reads of each kind of child, its own among them. That data says nothing of
    /// the table that holds it but its rows, so the kind is built until it holds its own data.
    ///
    /// A kind of `others` is to have a leaf's statement, which this does not check: a public input that is the
    /// hash of the statement's seed, of the digests of its two lists of claims, a scheme each, and of the DA
    /// digest of blobs it proves or of zeros. The node states what its children's public inputs hold in those
    /// places.
    ///
    /// # Panics
    ///
    /// If a kind has a form the node's programs do not take.
    pub fn new(others: &[&CircuitKind]) -> Self {
        let ivs: Vec<verifier::Digest> = others.iter().map(|kind| kind.iv()).collect();
        let entries = |own: Option<&CircuitKind>| -> Vec<Entry> {
            let kinds = (own.map(|kind| (0, kind, None)).into_iter())
                .chain((others.iter().zip(&ivs).enumerate()).map(|(other, (&kind, &iv))| (1 + other, kind, Some(iv))));
            kinds
                .flat_map(|(number, kind, iv)| {
                    [
                        interp::header_entries(kind, number, iv),
                        interp::program_entries(kind, number),
                        interp::shape_entries(kind, number),
                        interp::scan_entries(kind, number),
                    ]
                    .concat()
                })
                .chain(whir::level_entries())
                .collect()
        };
        // The kind's data says how many rows its table has and, by the claim a node states on that table, how many
        // columns two of the node's tables have: a few builds settle both.
        let mut node = Self::build(entries(None));
        for _ in 0..4 {
            let own = entries(Some(&node.kind));
            if own == node.kinds.entries {
                break;
            }
            node = Self::build(own);
        }
        assert!(
            node.kinds.entries == entries(Some(&node.kind)),
            "the node's kind holds its own data"
        );
        // What the node's rows take as given of a kind. The public tuple is on the node's own public channel. A
        // registered column's values are checked by no program: the node's own, its table of kinds', are what its
        // batch is of, and another kind has none. And a header's mark is no other entry's.
        let registered = |kind: &CircuitKind| -> Vec<(usize, usize)> {
            (kind.tables.iter().enumerate())
                .flat_map(|(t, table)| {
                    (table.columns.iter().enumerate())
                        .filter(|(_, column)| match column {
                            verifier::circuit::ColumnKind::Structure(recipe) => recipe.registered.is_some(),
                            _ => false,
                        })
                        .map(move |(c, _)| (t, c))
                })
                .collect()
        };
        assert!(
            others.iter().all(|kind| registered(kind).is_empty()),
            "a kind with a registered column, whose values no node checks"
        );
        assert!(
            node.kinds.table == 0
                && registered(&node.kind) == (1..=1 + kinds::FIELDS).map(|c| (0, c)).collect::<Vec<_>>(),
            "the node's registered columns are its table of kinds', its first table's"
        );
        assert!(
            others
                .iter()
                .all(|kind| kind.public_channel == node.kind.public_channel),
            "every kind's public tuple on one channel"
        );
        // The stacked claims' weights take the Keccak table's columns after every other table's, as their batch
        // has them when the Keccak table is the last.
        assert!(
            (std::iter::once(&node.kind).chain(others.iter().copied()))
                .all(|kind| kind.keccak.table + 1 == kind.tables.len()),
            "a kind's Keccak table is its last"
        );
        let last = interp::HEADER as u64 - 1;
        assert!(
            node.kinds.entries.iter().all(|entry| {
                let marked = entry.fields[kinds::FIELDS - 1] == interp::HEADER_MARK;
                marked == kinds::is(entry.at, Section::Header, last)
            }),
            "a header's mark in a header's last entry and in no other"
        );
        node.iv = node.kind.iv();
        node.others = (others.iter().zip(ivs)).map(|(&kind, iv)| (kind.clone(), iv)).collect();
        node.programs = (std::iter::once(&node.kind).chain(others.iter().copied()))
            .map(Programs::of)
            .collect();
        node
    }

    /// The node whose table of kinds holds `entries`.
    fn build(entries: Vec<Entry>) -> Self {
        let mut channels = Channels::default();
        let shared = SharedChannels::new(&mut channels);
        let mut fresh = || channels.fresh();
        let bus = Bus {
            scalar: fresh(),
            challenge: fresh(),
            tr_wire: fresh(),
            tr_end: fresh(),
            grind: fresh(),
            sm_wire: fresh(),
            sm_ret: fresh(),
            gl_wire: fresh(),
            gl_ret: fresh(),
            gr_wire: fresh(),
            gr_ret: fresh(),
            point: fresh(),
            zs_wire: fresh(),
            zs_ret: fresh(),
            ev_wire: fresh(),
            ev_ret: fresh(),
            ev_back: fresh(),
            ev_tail: fresh(),
            ev_head: fresh(),
            pr_wire: fresh(),
            pr_ret: fresh(),
            kl_wire: fresh(),
            kl_ret: fresh(),
            kl_mu: [fresh(), fresh(), fresh()],
            kw_wire: fresh(),
            kw_lanes: [fresh(), fresh(), fresh(), fresh()],
            kw_pair: fresh(),
            ko_wire: fresh(),
            ko_ret: fresh(),
            ko_first: [fresh(), fresh(), fresh(), fresh()],
            ko_sigma: fresh(),
            ko_lanes: [fresh(), fresh(), fresh(), fresh()],
            ko_point: fresh(),
            kl_mu_end: [fresh(), fresh(), fresh()],
            ps_wire: fresh(),
            ps_ret: fresh(),
            ring_wire: fresh(),
            ring_ret: fresh(),
            ring_side: [fresh(), fresh(), fresh()],
            ring_slice: fresh(),
            rp: fresh(),
            cp_wire: fresh(),
            cp_ret: fresh(),
            rw_head: fresh(),
            rw_wire: fresh(),
            rw_prod: fresh(),
            ring_a: fresh(),
            ring_g: fresh(),
            sh_wire: fresh(),
            sh_ret: fresh(),
            sh_keccak: fresh(),
            sh_back: fresh(),
            sh_terminal: fresh(),
            cn_wire: fresh(),
            cn_ret: fresh(),
            cn_sum: fresh(),
            cn_leaf: fresh(),
            cn_seed: fresh(),
            cf_wire: fresh(),
            cf_ret: fresh(),
            tw_wire: fresh(),
            tw_back: fresh(),
            tw_ret: fresh(),
            fl_wire: fresh(),
            fl_ret: fresh(),
            fl_forms: fresh(),
            fl_first: fresh(),
            fl_owed: fresh(),
            pw_wire: fresh(),
            pw_ret: fresh(),
            nm_wire: fresh(),
            nm_ret: fresh(),
            kinds: fresh(),
            child_side: fresh(),
            da: fresh(),
            cover: fresh(),
            sf_wire: fresh(),
            sf_sums: fresh(),
            sf_ret: fresh(),
            cn_pad: fresh(),
            od_wire: fresh(),
            od_ret: fresh(),
            od_table: fresh(),
            od_public: fresh(),
            sl_node: fresh(),
            sl_show: fresh(),
            sl_top: fresh(),
            cw_wire: fresh(),
            cw_more: fresh(),
            cw_ret: fresh(),
            cw_run: fresh(),
            relay: fresh(),
            eq_wire: fresh(),
            eq_ret: fresh(),
            lv_wire: fresh(),
            lv_ret: fresh(),
            lv_side: fresh(),
            fd_wire: fresh(),
            fd_ret: fresh(),
            fd_chal: fresh(),
            bt_wire: fresh(),
            bt_ret: fresh(),
            bit: fresh(),
            qr_wire: [fresh(), fresh()],
            qr_ret: [fresh(), fresh()],
            qr_side: [std::array::from_fn(|_| fresh()), std::array::from_fn(|_| fresh())],
            bt_side: std::array::from_fn(|_| fresh()),
            bt_side_ret: fresh(),
            words: [fresh(), fresh()],
            what: fresh(),
            what_top: fresh(),
            mk_wire: fresh(),
            mk_ret: fresh(),
            qg_wire: fresh(),
            lf_wire: fresh(),
            lf_ret: fresh(),
            child: fresh(),
        };
        let mut requests = Requests::default();
        let mut tables = Vec::new();
        let rows = |param: usize| Count::Param(param);
        // The table of kinds is the first: its columns' places among a node's are then the same in every node.
        let kinds = Kinds::build(&mut tables, &bus, entries);
        let variables = kinds.variables();
        let lists = ClaimList::build_covered(&mut tables, &shared, &mut channels, bus.cover, &mut requests, rows(36));
        let statement = Statement::build(&mut tables, &shared, &bus, &mut requests, &lists, variables);
        // The Keccak component is every kind's: its committed columns ride the spare slots of the Keccak states'
        // block, as many as it has.
        let spare = (keccak_component_kind(&shared.keccak, Count::Const(1)).columns.iter())
            .filter(|column| matches!(column, verifier::circuit::ColumnKind::Committed))
            .count();
        assert!(
            spare <= verifier::layout::QKECCAK_SPARE,
            "the Keccak component's columns fit the spare slots"
        );
        let child = Child::build(
            &mut tables,
            &shared,
            &bus,
            &mut requests,
            rows(0),
            spare,
            &lists,
            variables,
        );
        let tr = Tr::build(&mut tables, &shared, &bus, &mut requests, rows(1));
        let grind = Grind::build(&mut tables, &shared, &bus, rows(2));
        let samples = Samples::build(&mut tables, &bus, rows(3));
        let layers = Layers::build(&mut tables, &bus, rows(4));
        let rounds = Rounds::build(&mut tables, &bus, rows(5));
        let sink = Sink::build(&mut tables, &bus, rows(6));
        let evals = Evals::build(&mut tables, &bus, rows(7));
        let whir = Whir::build(
            &mut tables,
            &shared,
            &bus,
            &mut requests,
            [8, 9, 10, 11, 12, 13, 14, 15].map(rows),
        );
        let plain = Plain::build(&mut tables, &bus, rows(16));
        let keccak_layers = KeccakLayers::build(&mut tables, &bus, rows(17));
        let source = Source::build(&mut tables, &bus, rows(18));
        let weights = KeccakWeights::build(&mut tables, &bus, rows(19));
        let openings = KeccakOpenings::build(&mut tables, &bus, rows(20));
        let products = EqProducts::build(&mut tables, &bus, rows(21));
        let ring = Ring::build(&mut tables, &bus, rows(22));
        let copy = Copy::build(&mut tables, &bus, rows(23));
        let ring_weight = RingWeight::build(&mut tables, &bus, rows(24));
        let shape = Shape::build(&mut tables, &bus, rows(25));
        let constraints = Program::build(&mut tables, &bus, rows(26), false);
        let flushes = Flushes::build(&mut tables, &bus, rows(27));
        let leaves = Program::build(&mut tables, &bus, rows(28), true);
        let table_weights = TableWeights::build(&mut tables, &bus, rows(29));
        let order = Order::build(&mut tables, &bus, rows(30));
        let selectors = Selectors::build(&mut tables, &bus, rows(31));
        let power = Power::build(&mut tables, &bus, rows(32));
        let scans = Scans::build(&mut tables, &bus, rows(33));
        let columns = Columns::build(&mut tables, &bus, rows(34));
        let numbers = Numbers::build(&mut tables, &bus, rows(35));
        // The calls: each child's first permutation, the one that opens its public input, its digest's and the
        // one that chains the batch's digest; a call a row of the transcript, the paths, the leaves and the lists
        // of claims; and the statement's, with its digest's and its batch's.
        let keccak = tables.len();
        let digest_calls = child.tag_requests.len();
        let statement_calls = 1 + digest_calls + statement.batch_requests.len();
        let calls = (0..=digest_calls).fold(
            rows(0) + rows(0) + rows(1) + rows(11) + rows(12) + rows(36) + statement_calls as u64,
            |calls, _| calls + rows(0),
        );
        tables.push(keccak_component_kind(&shared.keccak, calls));
        let inverses = (tables.iter())
            .map(|table: &TableKind| {
                (table.names.iter().enumerate())
                    .filter_map(|(inverse, name)| Some((name.strip_prefix(ext::INVERSE)?.parse().ok()?, inverse)))
                    .collect()
            })
            .collect();
        let kind = CircuitKind {
            name: "leanCircuit node v0".into(),
            params: 37,
            tables,
            keccak: KeccakSpec {
                table: keccak,
                channels: shared.keccak,
            },
            public_channel: shared.public,
        };
        Self {
            kind,
            statement,
            child,
            tr,
            grind,
            samples,
            layers,
            rounds,
            sink,
            evals,
            whir,
            plain,
            keccak: keccak_layers,
            source,
            weights,
            openings,
            products,
            ring,
            copy,
            ring_weight,
            shape,
            constraints,
            flushes,
            leaves,
            table_weights,
            order,
            selectors,
            power,
            scans,
            columns,
            numbers,
            lists,
            kinds,
            iv: verifier::Digest([0; 32]),
            others: Vec::new(),
            programs: Vec::new(),
            spare,
            shapes: Shapes::default(),
            inverses,
        }
    }

    /// Whether a child's public input is the one its claims, its DA commitment and its claim on the table of kinds
    /// give: a child of the node's kind states such a claim, at a point of the table's, and no other does.
    ///
    /// # Panics
    ///
    /// If the child is of no kind the node takes.
    fn states(&self, child: &ChildProof) -> bool {
        let lead = match (self.number(child) == 0, child.deferred) {
            (true, Some((point, value))) if point.len() == self.kinds.variables() => {
                node_tag(self.iv.words(), point, value)
            }
            (false, None) => statement_seed(),
            _ => return false,
        };
        let da = verifier::Digest(verifier::da::digest(child.da)).words();
        statement_under(lead, child.claims.map(list_digest), da) == child.public_input
    }

    /// Whether the node takes `child` as it is given: its public input is its claims', its claim on the table of
    /// kinds holds, its proof verifies, and it is of a size the node walks. What [`Self::try_instance_stating`]
    /// refuses a child for, without the rest of the instance.
    ///
    /// # Panics
    ///
    /// If the child is of no kind the node takes.
    pub fn takes(&self, child: &ChildProof) -> bool {
        let kind = match self.number(child) {
            0 => &self.kind,
            other => &self.others[other - 1].0,
        };
        self.states(child)
            && child
                .deferred
                .is_none_or(|(point, value)| self.kinds.value(point) == value)
            && read_kind(kind, child.iv, &child.public_input, child.proof).is_ok_and(|(_, circuit, _)| walked(&circuit))
    }

    /// The number of a child's kind among the node's: its own is the first.
    ///
    /// # Panics
    ///
    /// If the child is of no kind the node takes.
    fn number(&self, child: &ChildProof) -> usize {
        if child.iv == self.iv {
            return 0;
        }
        let other = (self.others.iter())
            .position(|(_, iv)| *iv == child.iv)
            .expect("a child of a kind the node takes");
        1 + other
    }

    /// The node's instance on its children, a row of the child table each: the walk of each child's proof. It
    /// states every claim its children state, and the DA commitment of the first child that states one.
    ///
    /// # Panics
    ///
    /// If a child's proof fails a check the walk makes, or is cut short, or there is no child.
    pub fn instance(&self, children: &[ChildProof]) -> NodeInstance {
        let da = children.iter().position(|child| child.da.is_some());
        self.instance_stating(children, None, da)
    }

    /// The node's instance on its children, stating the claims `stated`: a list a scheme, in the order of the
    /// claims' bytes with each claim once. With no `stated` it states every claim its children state. It states the
    /// DA commitment of child `da_child`, or none.
    ///
    /// # Panics
    ///
    /// As [`Self::instance`]; if a list of `stated` is out of order, has a claim twice or has a claim no child
    /// states; or if there is no child `da_child`, or it states no DA commitment.
    pub fn instance_stating(
        &self,
        children: &[ChildProof],
        stated: Option<[&[[u64; CLAIM_LANES]]; 2]>,
        da_child: Option<usize>,
    ) -> NodeInstance {
        self.try_instance_stating(children, stated, da_child)
            .unwrap_or_else(|child| panic!("child {child} is what it is given as, and its proof verifies"))
    }

    /// [`Self::instance_stating`], or the first child that is not what it is given as: whose claims, DA commitment
    /// and claim on the table of kinds do not give its public input, whose claim on the table does not hold, whose
    /// proof does not verify, or whose proof is of a size no node walks, as a node's proof of no child is.
    ///
    /// # Errors
    ///
    /// The index of that child.
    ///
    /// # Panics
    ///
    /// As [`Self::instance_stating`], but for such a child: if there is no child, a child is of a kind the node
    /// does not take, or what the node is asked to state is not its children's.
    pub fn try_instance_stating(
        &self,
        children: &[ChildProof],
        stated: Option<[&[[u64; CLAIM_LANES]]; 2]>,
        da_child: Option<usize>,
    ) -> Result<NodeInstance, usize> {
        assert!(!children.is_empty(), "a node of a child at least");
        self.instance_over(children, stated, da_child)
    }

    /// [`Self::try_instance_stating`], of any number of children. A node of no child states nothing, and its proof
    /// verifies; no node takes that proof.
    pub(crate) fn instance_over(
        &self,
        children: &[ChildProof],
        stated: Option<[&[[u64; CLAIM_LANES]]; 2]>,
        da_child: Option<usize>,
    ) -> Result<NodeInstance, usize> {
        // Each child, before any costly work: of a kind the node takes, with the public input its claims give, and
        // stating of the table of kinds what the table has. The node could not batch a claim that does not hold.
        if let Some(z) = (0..children.len()).find(|&z| !self.states(&children[z])) {
            return Err(z);
        }
        let own: Vec<usize> = (0..children.len())
            .filter(|&z| self.number(&children[z]) == 0)
            .collect();
        let holds = parallel::map_collect(own.len(), |i| {
            let (point, value) = children[own[i]]
                .deferred
                .expect("a child of the node's kind states a claim");
            self.kinds.value(point) == value
        });
        if let Some(i) = holds.iter().position(|&holds| !holds) {
            return Err(own[i]);
        }
        // What the node is to state. The blobs: a child's that states some.
        let da = da_child.map(|z| {
            let child = children.get(z).expect("a child to state the blobs of");
            child.da.expect("a child that states a DA commitment")
        });
        // The lists: the claims asked for, or its children's of each scheme, in order, each once. The others its
        // children state are taken beside them.
        let mut claims: [Vec<[u64; CLAIM_LANES]>; 2] = [Vec::new(), Vec::new()];
        let mut others: [Vec<[u64; CLAIM_LANES]>; 2] = [Vec::new(), Vec::new()];
        for scheme in 0..2 {
            let mut all: Vec<[u64; CLAIM_LANES]> = (children.iter())
                .flat_map(|child| child.claims[scheme].iter().copied())
                .collect();
            all.sort_unstable_by_key(claim_bytes);
            let asked = stated.map(|lists| lists[scheme]);
            if let Some(asked) = asked {
                let ordered = (asked.windows(2)).all(|pair| claim_bytes(&pair[0]) < claim_bytes(&pair[1]));
                assert!(ordered, "a list in order, each claim once");
            }
            for claim in all {
                let states = match asked {
                    Some(asked) => asked.get(claims[scheme].len()) == Some(&claim),
                    None => claims[scheme].last() != Some(&claim),
                };
                if states {
                    claims[scheme].push(claim);
                } else {
                    others[scheme].push(claim);
                }
            }
            if let Some(asked) = asked {
                assert_eq!(claims[scheme], asked, "a list of claims the children state");
            }
        }
        // The native verifier on every child, then the children's walks: side by side where the node knows where
        // each starts, one after another if a walk added what the node did not expect.
        let read = parallel::map_collect(children.len(), |z| {
            let child = &children[z];
            // Under the kind the node holds for the child's IV, whatever the child was given with.
            let kind = match self.number(child) {
                0 => &self.kind,
                other => &self.others[other - 1].0,
            };
            read_kind(kind, child.iv, &child.public_input, child.proof)
        });
        let mut natives: Vec<Native> = Vec::with_capacity(children.len());
        for (z, native) in read.into_iter().enumerate() {
            natives.push(native.ok().filter(|(_, circuit, _)| walked(circuit)).ok_or(z)?);
        }
        let (mut trace, carried) = (self.walks(children, &natives, true))
            .or_else(|| self.walks(children, &natives, false))
            .expect("walks one after another add what they add");
        self.kinds.fill(&mut trace);
        // The batch of the children's claims on the table of kinds, and what the children's rows hold of it.
        let batched = self.batch(&carried);
        let mut own_point = Relay::new(OWN_POINT, batched.point.clone());
        (self.child.batch).fill(&mut trace, self.child.table, &carried, &batched, &mut own_point);
        // The blobs the node states: that child's row hands its DA digest to the statement.
        if let Some(z) = da_child {
            trace.rows[self.child.table][z].0[verifier::circuit::single_column(&self.child.pick)] = 1;
        }
        let statement = (self.statement).fill(
            &mut trace,
            &self.lists,
            children.len(),
            [&claims, &others],
            da,
            self.iv.words(),
            (&batched, &own_point),
        );

        let params: Vec<u64> = [
            self.child.table,
            self.tr.table,
            self.grind.table,
            self.samples.at.table,
            self.layers.table,
            self.rounds.table,
            self.sink.at.table,
            self.evals.table,
            self.whir.levels.table,
            self.whir.bits.table,
            self.whir.queries[0].table,
            self.whir.paths.table,
            self.whir.leaves.table,
            self.whir.folds.table,
            self.whir.subspace.table,
            self.whir.queries[1].table,
            self.plain.table,
            self.keccak.table,
            self.source.at.table,
            self.weights.table,
            self.openings.table,
            self.products.table,
            self.ring.table,
            self.copy.table,
            self.ring_weight.table,
            self.shape.table,
            self.constraints.table,
            self.flushes.table,
            self.leaves.table,
            self.table_weights.table,
            self.order.table,
            self.selectors.table,
            self.power.table,
            self.scans.table,
            self.columns.table,
            self.numbers.table,
            self.lists.table,
        ]
        .iter()
        .map(|&t| trace.len(t) as u64)
        .collect();
        // A count a row reads under has its inverse beside it.
        for (rows, pairs) in trace.rows.iter_mut().zip(&self.inverses) {
            for &(count, inverse) in pairs {
                let counts: Vec<K> = rows.iter().map(|row| K(row.0[count])).collect();
                for (row, inverted) in rows.iter_mut().zip(inverses_of(&counts)) {
                    row.0[inverse] = inverted.0;
                }
            }
        }
        let circuit = self.kind.instantiate(&params).expect("a node its tables hold");
        let mut witness = CircuitWitness::zeros(&circuit);
        for (t, rows) in trace.rows.iter().enumerate() {
            for (z, row) in rows.iter().enumerate() {
                for (c, column) in witness.tables[t].columns.iter_mut().enumerate() {
                    if !column.is_empty() {
                        column[z] = row.0[c];
                    }
                }
            }
        }
        witness.keccak = trace.keccak;
        witness.finish_keccak(&circuit);
        Ok(NodeInstance {
            params,
            circuit,
            witness,
            public: statement,
            claims,
            deferred: (batched.point, batched.value),
            da,
        })
    }

    /// The children's walks, into one trace. A walk starts where the walks before it end. With `ahead`, a child is
    /// taken to add what a walk of its shape added, so the children's walks run side by side: a shape the node has
    /// not walked before is first walked from nothing, beside the other such shapes, for what it adds alone.
    /// Without, every child is walked in its turn. `None` if a walk added something else.
    fn walks(&self, children: &[ChildProof], natives: &[Native], ahead: bool) -> Option<(Trace, Vec<Carried>)> {
        let widths: Vec<usize> = self.kind.tables.iter().map(TableKind::width).collect();
        let nothing = Added {
            rows: vec![0; widths.len()],
            reads: vec![0; self.kinds.entries.len()],
        };
        let walk = |z: usize, before: &Added| {
            let mut trace = Trace::after(widths.clone(), before.clone());
            let carried = self.walk(&mut trace, &children[z], z, &natives[z]);
            (trace, carried)
        };
        let shapes: Vec<ChildShape> = (children.iter().zip(natives))
            .map(|(child, (params, _, read))| {
                // The rate is the scalar past the parameters.
                let rate = read.scalars.get(params.len()).copied().unwrap_or_default();
                (child.iv.0, params.clone(), rate, child.claims.map(<[_]>::len))
            })
            .collect();
        let known = |shape: &ChildShape| (self.shapes.lock().expect("the shapes")).get(shape).cloned();
        // A shape's walk is remembered until there are too many to keep.
        let learn = |shape: &ChildShape, added: std::sync::Arc<Added>| {
            let mut shapes = self.shapes.lock().expect("the shapes");
            if shapes.len() >= SHAPES_KEPT {
                shapes.clear();
            }
            shapes.insert(shape.clone(), added);
        };
        // The shapes not walked before, each by the first child that has it: walked from nothing, side by side, for
        // what a walk of the shape adds. That is taken to be the same wherever the walk starts, and every walk kept
        // is checked against it below. Child 0's walk, if its shape is among these, starts from nothing as it
        // should and is kept.
        let mut kept: Option<(Trace, Carried)> = None;
        if ahead {
            let mut firsts: Vec<usize> = Vec::new();
            for z in 0..children.len() {
                if known(&shapes[z]).is_none() && firsts.iter().all(|&first| shapes[first] != shapes[z]) {
                    firsts.push(z);
                }
            }
            let sized = parallel::map_collect(firsts.len(), |i| walk(firsts[i], &nothing));
            for (&z, own) in firsts.iter().zip(sized) {
                learn(&shapes[z], std::sync::Arc::new(own.0.added()));
                if z == 0 {
                    kept = Some(own);
                }
            }
        }
        // Where each child's walk starts, and what it is taken to add. Without `ahead`, a child is walked here, in
        // its turn.
        let mut before = nothing.clone();
        let mut starts = Vec::with_capacity(children.len());
        let mut walked: Vec<Option<(Trace, Carried)>> = Vec::with_capacity(children.len());
        let mut expected = Vec::with_capacity(children.len());
        for z in 0..children.len() {
            starts.push(before.clone());
            let taken = if ahead { known(&shapes[z]) } else { None };
            let (own, added) = match taken {
                Some(added) => (if z == 0 { kept.take() } else { None }, added),
                None => {
                    let own = walk(z, &before);
                    let added = std::sync::Arc::new(own.0.added());
                    learn(&shapes[z], added.clone());
                    (Some(own), added)
                }
            };
            walked.push(own);
            before.and(&added);
            expected.push(added);
        }
        // The others, side by side.
        let rest: Vec<usize> = (0..children.len()).filter(|&z| walked[z].is_none()).collect();
        let others = parallel::map_collect(rest.len(), |i| walk(rest[i], &starts[rest[i]]));
        for (&z, own) in rest.iter().zip(others) {
            walked[z] = Some(own);
        }
        let mut trace = Trace::after(widths.clone(), nothing);
        let mut carried = Vec::with_capacity(children.len());
        for (own, expected) in walked.into_iter().zip(&expected) {
            let (own, of_child) = own.expect("every child walked");
            if own.added() != **expected {
                return None;
            }
            trace.append(own);
            carried.push(of_child);
        }
        Some((trace, carried))
    }

    /// The batch of the children's claims on the table of kinds, as the node's prover runs it: the chain of the
    /// digest, the two challenges, and the sumcheck of the table times the claims' weights.
    fn batch(&self, carried: &[Carried]) -> Batched {
        let variables = self.kinds.variables();
        let columns = 1 << kinds::COLUMNS_LOG;
        let mut digests = vec![[0u64; 4]];
        for child in carried {
            let before = digests[digests.len() - 1];
            let mut after = before;
            if child.own {
                let message: Vec<u64> = (chain_seed().into_iter())
                    .chain(before)
                    .chain([child.sigma.c0, child.sigma.c1])
                    .collect();
                let mut state = one_block_lanes(&message);
                keccak256::keccak_f(&mut state);
                after.copy_from_slice(&state[..4]);
            }
            digests.push(after);
        }
        let seeded: Vec<u64> = (batch_seed().into_iter()).chain(digests[carried.len()]).collect();
        let mut state = one_block_lanes(&seeded);
        keccak256::keccak_f(&mut state);
        let (mu, lambda) = (F128::new(state[0], state[1]), F128::new(state[2], state[3]));
        // The claims' weights on the cube, and their sum: a child's new claim under a power of `mu`, the claim it
        // states under the next. A new claim's weight is a product of a column's part, the same for every child,
        // and a row's, which the children's add up to; a stated claim's is `eq` of its point, a product of its low
        // coordinates' part and its high ones'.
        let owns: Vec<&Carried> = carried.iter().filter(|child| child.own).collect();
        let (mut target, mut power) = (F128::ZERO, F128::ONE);
        let of_columns: Vec<F128> = std::iter::successors(Some(F128::ONE), |&above| Some(above * lambda))
            .take(columns)
            .collect();
        let mut of_rows = vec![
            F128::ZERO;
            if owns.is_empty() {
                0
            } else {
                1 << (variables - kinds::COLUMNS_LOG)
            }
        ];
        let split = variables / 2;
        let mut stated: Vec<[Vec<F128>; 2]> = Vec::with_capacity(owns.len());
        for child in &owns {
            for (of_row, &at_row) in of_rows.iter_mut().zip(&eq_cube(&child.at_table)) {
                *of_row += power * at_row;
            }
            let evals = (child.evals.iter().zip(&of_columns))
                .fold(F128::ZERO, |sum, (&eval, &column)| sum + column * F128::from(eval));
            target += power * evals;
            power *= mu;
            let low: Vec<F128> = eq_cube(&child.point[..split])
                .into_iter()
                .map(|low| power * low)
                .collect();
            stated.push([low, eq_cube(&child.point[split..])]);
            target += power * F128::from(child.value);
            power *= mu;
        }
        let mut weights: Vec<F128> = if owns.is_empty() {
            Vec::new()
        } else {
            parallel::map_collect(1 << variables, |x| {
                let new = of_columns[x % columns] * of_rows[x / columns];
                (stated.iter()).fold(new, |sum, [low, high]| sum + low[x % low.len()] * high[x >> split])
            })
        };
        // The rounds: a variable a round, from the cube's low bit.
        let mut table: Vec<F128> = if owns.is_empty() {
            Vec::new()
        } else {
            (self.kinds.cube().iter())
                .map(|constant| F128::new(constant.0, 0))
                .collect()
        };
        let (mut messages, mut point) = (Vec::with_capacity(variables), Vec::with_capacity(variables));
        let mut claim = target;
        for _ in 0..variables {
            let (low, high) = batch_sums(&table, &weights);
            for (lane, word) in state.iter_mut().zip([low.c0, low.c1, high.c0, high.c1]) {
                *lane ^= word;
            }
            keccak256::keccak_f(&mut state);
            let challenge = F128::new(state[0], state[1]);
            table = batch_fold(&table, challenge);
            weights = batch_fold(&weights, challenge);
            claim = low + challenge * (claim + high + high * challenge);
            messages.push((E::from(low), E::from(high)));
            point.push(E::from(challenge));
        }
        let (value, weight) = match (table.first(), weights.first()) {
            (Some(&value), Some(&weight)) => (E::from(value), E::from(weight)),
            _ => (self.kinds.value(&point), E::ZERO),
        };
        let (mu, lambda, target, claim) = (E::from(mu), E::from(lambda), E::from(target), E::from(claim));
        assert_eq!(
            value * weight,
            claim,
            "the table of kinds times the weights, at the batch's point"
        );
        Batched {
            owns: owns.len(),
            digests,
            mu,
            lambda,
            messages,
            point,
            target,
            weight,
            value,
        }
    }

    /// Forget what the walks so far found of the children's shapes: the next instance walks one child of each
    /// shape from nothing, beside the others, to learn what it adds, as a node that has seen none does.
    ///
    /// # Panics
    ///
    /// If a walk panicked while it held the shapes.
    pub fn forget(&self) {
        self.shapes.lock().expect("the shapes").clear();
    }

    /// The node's table of kinds, as one polynomial, at `point`: the value a claim on the table states there.
    ///
    /// # Panics
    ///
    /// If the point is not of the polynomial's variables, or if called from a task of the prover's pool.
    pub fn table_at(&self, point: &[E]) -> E {
        self.kinds.value(point)
    }

    /// Verify that `proof` shows the node, whose kind's IV is its key, on the `claims` it states, a list a scheme:
    /// each in the order of its claims' bytes, each claim once, and on the DA commitment `da` it states, if one.
    /// `deferred` is the claim the proof states on the node's table of kinds, a point and the value there, which is
    /// checked here.
    ///
    /// # Errors
    ///
    /// The first check the proof fails; a shape error if a list is out of order or states a claim twice, or if the
    /// table of kinds has another value at the point.
    pub fn verify(
        &self,
        claims: [&[[u64; CLAIM_LANES]]; 2],
        da: Option<[u8; 32]>,
        deferred: (&[E], E),
        proof: &[u8],
    ) -> Result<Vec<u64>, verifier::VerifierError> {
        let (point, value) = deferred;
        if point.len() != self.kinds.variables() {
            return Err(verifier::VerifierError::CircuitShape);
        }
        for list in claims {
            let ordered = list
                .windows(2)
                .all(|pair| claim_bytes(&pair[0]) < claim_bytes(&pair[1]));
            if !ordered {
                return Err(verifier::VerifierError::CircuitShape);
            }
        }
        let public = self.public_input(claims, da, deferred);
        let params = verifier::circuit::verify_kind(&self.kind, self.iv, &public, proof)?;
        // The claim on the table last: only a valid proof costs the table's evaluation.
        if self.kinds.value(point) != value {
            return Err(verifier::VerifierError::CircuitShape);
        }
        Ok(params)
    }

    /// The public input of a proof of the node that states `claims`, the DA commitment `da` and the claim
    /// `deferred` on its table of kinds.
    pub fn public_input(
        &self,
        claims: [&[[u64; CLAIM_LANES]]; 2],
        da: Option<[u8; 32]>,
        deferred: (&[E], E),
    ) -> [u8; 32] {
        let tag = node_tag(self.iv.words(), deferred.0, deferred.1);
        let da = verifier::Digest(verifier::da::digest(da)).words();
        statement_under(tag, claims.map(list_digest), da)
    }

    /// The coordinates of the point a proof states its claim on the table of kinds at.
    pub fn deferred_variables(&self) -> usize {
        self.kinds.variables()
    }

    /// One child's rows: its row `z` of the child table, and the rows of every loop it calls.
    fn walk(&self, trace: &mut Trace, child: &ChildProof, z: usize, native: &Native) -> Carried {
        let (tr, grind) = (&self.tr, &self.grind);
        let c = &self.child;
        let iv = child.iv.words();
        let public = verifier::Digest(child.public_input).words();
        // The native verifier first: the child's proof verifies, and what it read is what the rows hold.
        let (params, circuit, read) = native;
        let layout = CircuitLayout::new(circuit).expect("a verified circuit has a layout");
        let (stack_log, depth) = (layout.stack_log, bus_depth(circuit));
        // The program past the flushes' leaves, which reads the child's kind alone: the structure columns at the
        // point, what the padding rows add, and the tables' rows from the child's numbers, the parameters and those
        // the program binds to them.
        let programs = &self.programs[self.number(child)];
        let program = &programs.program;
        let numbers: Vec<u64> = (params.iter().copied())
            .chain(program.derived.iter().map(|number| number.eval(params)))
            .collect();
        let mut scalars = read.scalars.iter().copied();
        let mut next = || scalars.next().expect("a scalar the native verifier read");
        let id = gpow(z as u64).0;
        let base = (z as u64) << CHILD_RANGE_LOG;
        let number = self.number(child);
        let mut row = trace.row(c.table);
        row.set(&c.act, 1);
        row.set(&c.kind, gpow(kinds::base(number)).0);
        // The kind's header: the row's cells are to be what it says.
        let mut header = [[K(0); kinds::FIELDS]; interp::HEADER];
        for (j, fields) in header.iter_mut().enumerate() {
            let (_, reads, entry) = (self.kinds).take(trace, kinds::exponent(number, Section::Header, j as u64));
            row.set(&c.header_reads[j], reads);
            *fields = entry;
        }
        for (column, word) in c.kind_iv.iter().zip(header[0]) {
            row.set(column, word.0);
        }
        row.set(&c.own, header[0][4].0);
        row.set(&c.outputs_from, header[2][1].0);
        row.set(&c.constraints, header[3][0].0);
        for (column, value) in c.iv.iter().zip(iv).chain(c.public.iter().zip(public)) {
            row.set(column, value);
        }
        // The node's kind's IV, and the digest a child of that kind leads its statement with: of the IV its
        // transcript starts from, and of the claim it states on its table of kinds. A child of another kind leads
        // with the seed, and the row's digest is of no claim.
        let own = self.number(child) == 0;
        for (column, word) in c.node_iv.iter().zip(self.iv.words()) {
            row.set(column, word);
        }
        let nothing = vec![E::ZERO; c.carried_point.len()];
        let (carried_point, carried_value) = match (own, child.deferred) {
            (true, Some(deferred)) => deferred,
            (false, None) => (&nothing[..], E::ZERO),
            _ => panic!("a claim on the table of kinds, of a child of the node's kind and of no other"),
        };
        assert_eq!(carried_point.len(), nothing.len(), "a point of the table of kinds");
        row.set_ext(&c.carried_value, carried_value);
        for (column, &coordinate) in c.carried_point.iter().zip(carried_point) {
            row.set_ext(column, coordinate);
        }
        let tag_requests: Vec<u64> = (c.tag_requests.iter())
            .map(|&request| gpow(request + z as u64).0)
            .collect();
        let tag = (c.tag).fill(
            trace,
            &mut row,
            &tag_requests,
            &tag_message(iv, carried_point, carried_value),
        );
        // The child's two lists of claims, hashed by the lists' rows, which put the claims on the channel: a
        // list's digest is what its last call leaves, and a scheme the child has no claim of has the empty list's.
        let mut message: Vec<u64> = if own { tag.to_vec() } else { statement_seed().to_vec() };
        for (scheme, (cells, claims)) in c.lists.iter().zip(child.claims).enumerate() {
            let mut out = [0u64; 16];
            out[..4].copy_from_slice(&empty_list_digest());
            if !claims.is_empty() {
                let first = trace.len(self.lists.table);
                let mut rows = TraceRows {
                    trace: &mut *trace,
                    table: self.lists.table,
                };
                let (_, request) = (self.lists).fill_list(
                    &mut rows,
                    first,
                    claims,
                    gpow(z as u64).0,
                    Some((scheme as u64, false)),
                    true,
                );
                out.copy_from_slice(&trace.keccak.last().expect("the list's last call").output[..16]);
                row.set(&cells.has, 1);
                row.set(&cells.count, gpow(claims.len() as u64).0);
                row.set(&cells.entry, gpow(first as u64).0);
                row.set(&cells.request, request);
            }
            for (column, &lane) in cells.out.iter().zip(&out) {
                row.set(column, lane);
            }
            message.extend(&out[..4]);
        }
        // The child's public input is the hash of what it leads with, the two lists' digests and the DA digest.
        let da = verifier::Digest(verifier::da::digest(child.da)).words();
        for (column, &lane) in c.da.iter().zip(&da) {
            row.set(column, lane);
        }
        message.extend(da);
        let digest = trace.call(gpow(c.chain + z as u64).0, one_block_lanes(&message), true, false);
        assert_eq!(digest[..4], public, "the child's public input, of the claims it states");
        for (column, &value) in c.digest.iter().zip(&digest[..16]) {
            row.set(column, value);
        }
        // The permutation of the IV and the public input, from the zero state.
        let mut input = [0u64; STATE_LANES];
        input[..4].copy_from_slice(&iv);
        input[4..8].copy_from_slice(&public);
        let init_req = gpow(c.requests + z as u64).0;
        let state = trace.call(init_req, input, false, true);
        row.set_ext(&c.init_out, E::new(state[0], state[1]));
        let mut sponge = Sponge::new(tr, trace, base, state, init_req, id);
        row.set(&c.entries[0], gpow(sponge.first_row as u64).0);

        // The parameters the proof leads with: the first of the child's numbers.
        let first_number = trace.len(self.numbers.table);
        row.set(&c.entries[27], gpow(first_number as u64).0);
        row.set(&c.params, gpow(params.len() as u64).0);
        row.set(&c.numbers, gpow(numbers.len() as u64).0);
        let mut numbers = self.numbers.walk(
            tr,
            grind,
            trace,
            &mut sponge,
            &mut next,
            id,
            &numbers,
            params.len(),
            base + NUMBERS,
        );
        row.set(&c.first, sponge.sid());

        // The rate, the root, the out-of-domain point under its grind, and the value there.
        let read_scalar = |trace: &mut Trace, sponge: &mut Sponge, next: &mut dyn FnMut() -> E| {
            let value = next();
            tr.absorb(grind, trace, sponge, value, false);
            value
        };
        let rate = read_scalar(trace, &mut sponge, &mut next);
        let log_inv_rate = rate.c0 as usize;
        assert!(
            rate.c1 == 0 && (verifier::MIN_LOG_INV_RATE..=verifier::MAX_LOG_INV_RATE).contains(&log_inv_rate),
            "a rate the verifier admits"
        );
        row.set_ext(&c.rate, rate);
        row.set(&c.rates[log_inv_rate - verifier::MIN_LOG_INV_RATE], 1);
        for column in &c.root {
            row.set_ext(column, read_scalar(trace, &mut sponge, &mut next));
        }
        assert!(stack_log >= 2 && depth > 3, "a child of a circuit's size");
        row.set(&c.stack, gpow(stack_log as u64 - 1).0);
        row.set(&c.depth, gpow(depth as u64).0);
        // The out-of-domain point, a challenge a variable of the stack, the first under the grind. Its claim leaves
        // a weight at the point WHIR ends on, which the native verifier's walk gave: `eq` of the two, the last point
        // in the stack's order of variables, its first coordinates, the lanes', last. The relay holds it so.
        let lanes = verifier::INITIAL_FOLDING_FACTOR;
        let rotated = [&read.whir_point[lanes..], &read.whir_point[..lanes]].concat();
        let mut relay = Relay::new(base, rotated.clone());
        let cid = sponge.cid();
        let nonce = next();
        let mut ood_point = vec![tr.grind(grind, trace, &mut sponge, nonce, verifier::OOD_GRINDING_BITS)];
        ood_point.extend((1..stack_log).map(|_| tr.challenge(grind, trace, &mut sponge)));
        row.set(&c.entries[1], gpow(trace.len(self.products.table) as u64).0);
        let ood_weight = self.products.walk(
            trace,
            &mut relay,
            &ood_point,
            cid,
            sponge.sid(),
            verifier::OOD_GRINDING_BITS,
            0,
            id,
        );
        assert_eq!(
            ood_weight,
            verifier::eq_eval(&ood_point, &rotated),
            "the weight the out-of-domain claim leaves"
        );
        row.set_ext(&c.ood_weight, ood_weight);
        row.set(&c.cid_ood, sponge.cid());
        row.set_ext(&c.ood_value, read_scalar(trace, &mut sponge, &mut next));

        // The bus: its grind, its weights and `beta`, then the GKR from the trees' roots.
        let bus_bits = depth as u32 - 3;
        row.set(&c.bus_bits, gpow(u64::from(bus_bits)).0);
        let nonce = next();
        let weight_first = tr.grind(grind, trace, &mut sponge, nonce, bus_bits);
        row.set_ext(&c.weight_first, weight_first);
        row.set(&c.entries[2], gpow(trace.len(self.samples.at.table) as u64).0);
        let first_sample = trace.len(self.samples.at.table);
        let specials_at = base + EVALS - interp::SPECIALS as u64;
        let sampled = self
            .samples
            .walk(tr, grind, trace, &mut sponge, BUS_SAMPLES, id, 2, specials_at + 1);
        row.set(&c.cid_bus, sponge.cid());
        let shared = read_scalar(trace, &mut sponge, &mut next);
        let count = read_scalar(trace, &mut sponge, &mut next);
        row.set_ext(&c.shared, shared);
        row.set_ext(&c.count, count);
        assert_ne!(count, E::ZERO, "the child's bus count");
        row.set_ext(&c.count_inv, count.inv());
        let end = self.layers.walk(
            &self.rounds,
            tr,
            grind,
            trace,
            &mut sponge,
            &mut next,
            depth,
            [shared, shared, count],
            base,
            id,
        );
        row.set(&c.entries[3], end.entry);
        row.set(&c.sid_gkr, sponge.sid());
        row.set(&c.cid_gkr, sponge.cid());
        for (column, &value) in c.values.iter().zip(&end.values) {
            row.set_ext(column, value);
        }
        row.set(&c.point, gpow(end.point_exponent).0);

        // The table sumcheck: its challenge, under a grind if its batching needs one, then its rounds from the claim
        // the bus leaves. The point goes to the point channel, and a sink takes it off to the relay channel.
        let script = Script::after_gkr(circuit, &layout, log_inv_rate);
        let ground = script.xi_bits > 0;
        row.set(&c.xi_ground, u64::from(ground));
        row.set(&c.xi_bits, gpow(u64::from(script.xi_bits)).0);
        let xi = if ground {
            let nonce = next();
            tr.grind(grind, trace, &mut sponge, nonce, script.xi_bits)
        } else {
            tr.challenge(grind, trace, &mut sponge)
        };
        row.set_ext(&c.xi, xi);
        row.set(&c.sid_xi, sponge.sid());
        row.set(&c.table_rounds, gpow(script.table_rounds as u64).0);
        // The child's shape: each table's rows and height, with the least height its kind gives it.
        let keccak_table = circuit.keccak.table;
        let shapes: Vec<TableShape> = (circuit.tables.iter().enumerate())
            .map(|(t, table)| TableShape {
                rows: table.rows,
                log_height: table.log_height,
                least: child.kind.tables[t].min_log_height,
                keccak: t == keccak_table,
            })
            .collect();
        row.set(&c.tables, gpow(shapes.len() as u64).0);
        row.set(&c.keccak_height, gpow(shapes[keccak_table].log_height as u64).0);
        row.set_ext(&c.table_claim, read.table_target);
        row.set(&c.entries[7], gpow(trace.len(self.plain.table) as u64).0);
        let mut table_claim = read.table_target;
        let table_point = self.plain.walk(
            tr,
            grind,
            trace,
            &mut sponge,
            &mut next,
            &mut table_claim,
            script.table_rounds,
            true,
            base + TABLE_POINT,
            id,
        );
        assert_eq!(
            table_claim, read.table_terminal,
            "the claim the native table sumcheck ends in"
        );
        row.set_ext(&c.table_end, table_claim);
        row.set(&c.sid_table, sponge.sid());
        row.set(&c.cid_table, sponge.cid());
        // The sumcheck's challenges and the bus's point go on the relay channel: the tables' weights read both.
        let first_challenge = trace.len(self.sink.at.table);
        row.set(&c.entries[8], gpow(first_challenge as u64).0);
        let mut challenges = self.sink.walk(
            trace,
            base + TABLE_POINT,
            &table_point,
            gpow(TABLE_SINK_RET + z as u64).0,
            base + TABLE_CHALLENGES,
        );
        let first_zeta = trace.len(self.sink.at.table);
        row.set(&c.entries[4], gpow(first_zeta as u64).0);
        let mut zeta = self.sink.walk(trace, end.point_exponent, &end.point, id, base + ZETA);
        let first_weight = trace.len(self.table_weights.table);
        row.set(&c.entries[20], gpow(first_weight as u64).0);
        let (mut by_height, mut sames) = self.table_weights.walk(
            trace,
            id,
            &mut zeta,
            &mut challenges,
            &mut relay,
            base + WEIGHTS,
            base + SAMES,
        );

        // The tables' evaluations, a row each, on the relay channel: the Keccak table's output lanes' are among
        // them, which the first claim's value reads.
        row.set(&c.entries[5], gpow(trace.len(self.evals.table) as u64).0);
        row.set(&c.evaluations_count, gpow(script.evaluations as u64).0);
        let first_evaluation = trace.len(self.evals.table);
        let mut evaluations = self.evals.walk(
            tr,
            grind,
            trace,
            &mut sponge,
            &mut next,
            script.evaluations,
            base + EVALS,
            id,
            (&self.kinds, number),
        );
        row.set(&c.outputs_at, evaluations.id(script.outputs_at));
        // Of a child of the node's kind, what the batch reads: the table of kinds' constants at the table
        // sumcheck's point, and that point. The table is the child's first, its identifiers' column and its fields'
        // after one committed column, and its point the sumcheck's from its last challenge back.
        let last_challenge = script.table_rounds - 1;
        row.set(&c.batch.top, challenges.id(last_challenge));
        let height = self.kinds.variables() - kinds::COLUMNS_LOG;
        let (mut batch_evals, mut batch_at) = (vec![E::ZERO; 1 + kinds::FIELDS], vec![E::ZERO; height]);
        if own {
            for (column, (cell, reads)) in c.batch.evals.iter().enumerate() {
                let (_, count, value) = evaluations.read(1 + column);
                row.set_ext(cell, value);
                row.set(reads, count);
                batch_evals[column] = value;
            }
            for (k, (cell, reads)) in c.batch.at_table.iter().enumerate() {
                let (_, count, value) = challenges.read(last_challenge - k);
                row.set_ext(cell, value);
                row.set(reads, count);
                batch_at[k] = value;
            }
        }

        // The child's constraints and its flushes' leaves at the point, a row a multiplication of two programs: each
        // table's sum goes to its row of the shape, each leaf to its flush's row.
        // Beside the evaluations: one more than `beta`; the bus's weights past the first and `beta`, as the sampling
        // loop drew them; then the first weight, `xi` and the constant one.
        let beta = sampled[sampled.len() - 1];
        let mut specials = Relay::new(
            specials_at,
            [&[E::ONE + beta][..], &sampled[..], &[weight_first, xi, E::ONE]].concat(),
        );
        let (_, beta_at, _) = specials.read(interp::BETA);
        row.set_ext(&c.beta, beta);
        row.set(&c.beta_at, beta_at);
        // What the native verifier has at the point: each flush's leaf, the fingerprint of its tuple under the bus's
        // weights and `beta`, or one more than its gate times one more than that.
        let weights = [&[weight_first][..], &sampled[..sampled.len() - 1]].concat();
        let mut offset = 0;
        let mut native_leaves = Vec::new();
        let mut paddings_native = Vec::new();
        for (t, table) in circuit.tables.iter().enumerate() {
            let column = |c: usize| evaluations.values[offset + c];
            for flush in &table.flushes {
                let fingerprint =
                    (flush.coords.iter().zip(&weights)).fold(beta, |sum, (coord, &w)| sum + w * coord.eval(column));
                let leaf = match flush.gate {
                    None => fingerprint,
                    Some(gate) => E::ONE + column(gate) * (E::ONE + fingerprint),
                };
                let pull = flush.direction == verifier::circuit::Direction::Pull;
                native_leaves.push((t, pull, flush.gate.is_some(), leaf));
                paddings_native.push(verifier::circuit::padding_correction(
                    table,
                    flush,
                    &weights,
                    beta,
                    &end.point[..table.log_height],
                ));
            }
            offset += table.width();
        }
        // Each flush's block in its side's tree, the largest first, and its selector: `eq` of the block's place and
        // the bus's point past the block's variables. The push side's first block is the public tuple's.
        // A block's node in its tree's heap is its place under the root's leading one.
        let heights: Vec<usize> = shapes.iter().map(|shape| shape.log_height).collect();
        assert_eq!(end.point.len(), depth, "the bus's point is as long as the bus is deep");
        let selector_at = |place: u64, size: usize| {
            (end.point[size..].iter().enumerate()).fold(E::ONE, |product, (bit, &zeta)| {
                product * if place >> bit & 1 == 1 { zeta } else { E::ONE + zeta }
            })
        };
        let mut selectors = vec![E::ZERO; native_leaves.len()];
        let mut block_nodes = vec![0u64; native_leaves.len()];
        let mut public_block = (0u64, E::ZERO);
        for side in [false, true] {
            let own: Vec<usize> = (0..native_leaves.len())
                .filter(|&f| native_leaves[f].1 == side)
                .collect();
            let mut sizes: Vec<usize> = if side { Vec::new() } else { vec![0] };
            sizes.extend(own.iter().map(|&f| heights[native_leaves[f].0]));
            let (offsets, _) = verifier::stack_offsets(&sizes);
            if !side {
                public_block = ((1 << depth) + offsets[0], selector_at(offsets[0], 0));
            }
            for (b, &f) in own.iter().enumerate() {
                let b = b + usize::from(!side);
                let place = offsets[b] >> sizes[b];
                selectors[f] = selector_at(place, sizes[b]);
                block_nodes[f] = (1 << (depth - sizes[b])) + place;
            }
        }
        // The last check, a table at a time from the last: the flushes' forms, the push side's under `xi^N` and the
        // pull side's under `xi^(N+1)` for `N` constraints in all, are what the tables' constraints start from.
        let point: Vec<E> = table_point.iter().rev().copied().collect();
        let table_weights = verifier::table_weights(&heights, &point, &end.point);
        let forms = (native_leaves.iter().zip(&selectors)).fold(E::ZERO, |sum, (&(t, pull, _, leaf), &selector)| {
            sum + table_weights[t] * selector * leaf * if pull { xi } else { E::ONE }
        });
        let mut chain = vec![(E::ZERO, E::ZERO, E::ZERO); shapes.len()];
        let mut after = forms;
        let mut offset: usize = circuit.tables.iter().map(verifier::circuit::Table::width).sum();
        for (t, table) in circuit.tables.iter().enumerate().rev() {
            offset -= table.width();
            let column = |c: usize| evaluations.values[offset + c];
            let seed = after * table_weights[t].inv();
            let handed =
                (table.constraints.iter().rev()).fold(seed, |sum, constraint| sum * xi + constraint.eval(column));
            chain[t] = (after, seed, handed);
            after = table_weights[t] * handed;
        }
        assert_eq!(after, read.table_terminal, "the table sumcheck's last check");

        // The two programs, a row a multiplication: each table's constraints, by Horner's rule from its seed, go to
        // its row of the shape, each flush's leaf to the flush's row.
        let seeds: Vec<E> = chain.iter().map(|link| link.1).collect();
        let steps = &programs.constraints;
        row.set(&c.program, gpow(steps.len() as u64).0);
        row.set(&c.entries[17], gpow(trace.len(self.constraints.table) as u64).0);
        let sums = self.constraints.walk(
            trace,
            id,
            steps,
            &mut evaluations,
            &mut specials,
            &seeds,
            None,
            (&self.kinds, number, base, 0),
        );
        for (t, (&sum, link)) in sums.iter().zip(&chain).enumerate() {
            assert_eq!(sum, link.2, "table {t}: its constraints at the point, from its seed");
        }
        // The flushes' leaves, then the child's structure columns at the point, which must be the evaluations the
        // proof gave, and what the blocks' padding rows add. Both read scans of the tables: each table's rows less
        // one and height go on the relay channel, the scans read them and a point's coordinates, the bus's or the
        // table sumcheck's, and the program's units read the scans' sums.
        let mut on_channel = Relay::new(
            base + SHAPES,
            (shapes.iter())
                .map(|shape| E {
                    c0: shape.rows - 1,
                    c1: gpow(shape.log_height as u64).0,
                })
                .collect(),
        );
        row.set(&c.entries[24], gpow(trace.len(self.scans.table) as u64).0);
        row.set(&c.scans, gpow(program.scans[0].len() as u64).0);
        let (mut bus_sums, bus_lasts) = self.scans.walk(
            trace,
            id,
            &mut zeta,
            &|bit| bit,
            gpow(1),
            &mut on_channel,
            &program.scans[0],
            base + SUFFIXES,
            (&self.kinds, number, Section::BusScans, base),
        );
        // The table sumcheck's point is on the channel from its last coordinate, the first bit's, down.
        row.set(&c.entries[23], gpow(trace.len(self.scans.table) as u64).0);
        row.set(&c.table_scans, gpow(program.scans[1].len() as u64).0);
        let rounds = script.table_rounds;
        let (mut table_sums, table_lasts) = self.scans.walk(
            trace,
            id,
            &mut challenges,
            &|bit| rounds - 1 - bit,
            g_inv(),
            &mut on_channel,
            &program.scans[1],
            base + TABLE_SCANS,
            (&self.kinds, number, Section::TableScans, base),
        );
        // Then the tables' rows, as powers of `g`: a table's row of the shape reads its own, a number's power or a
        // value the program puts on the channel.
        let mut published = Relay::new(base + PUBLISHED, vec![E::ZERO; program.published]);
        let rows_read: Vec<(u64, u64, E)> = (program.rows.iter().zip(&shapes))
            .map(|(&value, shape)| {
                let (at, reads, _) = match value {
                    interp::Value::Number(index) => numbers.read(index),
                    interp::Value::Published(number) => published.read(number),
                    _ => unreachable!("a table's rows are a number's power or one the program puts on the channel"),
                };
                (at, reads, E::from(gpow(shape.rows)))
            })
            .collect();
        let steps = &programs.leaves;
        row.set(&c.leaf_program, gpow(steps.len() as u64).0);
        row.set(&c.entries[19], gpow(trace.len(self.leaves.table) as u64).0);
        let mut sources = interp::Sources {
            challenges: &mut challenges,
            rounds: script.table_rounds,
            scans: [&mut bus_sums, &mut table_sums],
            numbers: &mut numbers,
            published,
            paddings: Vec::new(),
        };
        let handed = self.leaves.walk(
            trace,
            id,
            steps,
            &mut evaluations,
            &mut specials,
            &[],
            Some(&mut sources),
            (
                &self.kinds,
                number,
                base,
                base + TABLE_CHALLENGES + script.table_rounds as u64 - 1,
            ),
        );
        // The rows the program derived are the tables'.
        for (t, (&value, read)) in program.rows.iter().zip(&rows_read).enumerate() {
            let derived = match value {
                interp::Value::Number(index) => sources.numbers.values[index],
                interp::Value::Published(number) => sources.published.values[number],
                _ => unreachable!("a table's rows are a number's power or one the program puts on the channel"),
            };
            assert_eq!(derived, read.2, "table {t}: its rows, from the child's numbers");
        }
        // What the program hands a flush is the native verifier's sum; where it has no unit, that sum is zero.
        let mut handed_paddings = vec![None; native_leaves.len()];
        for (flush, padding) in std::mem::take(&mut sources.paddings) {
            handed_paddings[flush] = Some(padding);
        }
        for (at, (&native, handed)) in paddings_native.iter().zip(&handed_paddings).enumerate() {
            assert_eq!(
                handed.unwrap_or(E::ZERO),
                native,
                "flush {at}: what its padding rows add"
            );
        }
        self.scans.close(trace, &bus_sums, &bus_lasts);
        self.scans.close(trace, &table_sums, &table_lasts);
        // The program hands out a leaf less its last term, the one of a gated leaf or `beta`. A flush's row weighs its
        // leaf by its block's selector, and a table's last hands the table's two sums to its row of the shape.
        assert_eq!(handed.len(), native_leaves.len(), "a leaf a flush");
        // The blocks' nodes, by the rows that walk the tables in the trees' order, and their selectors, by the rows
        // that walk the trees down from their roots: both are the native verifier's.
        let mut per_table = vec![[0u64; 2]; shapes.len()];
        for &(table, pull, _, _) in &native_leaves {
            per_table[table][usize::from(pull)] += 1;
        }
        let blocks: Vec<(usize, [u64; 2])> = heights.iter().copied().zip(per_table).collect();
        row.set(&c.entries[21], gpow(trace.len(self.order.table) as u64).0);
        let (table_nodes, public_node) = self.order.walk(trace, id, 0, depth, &blocks, 0);
        // The stack's blocks, by the same order: each table's columns that take a block of their own, and the Keccak
        // states' block. Their nodes are the layout's.
        let (states, _) = layout.keccak;
        assert_eq!(
            states.variables,
            heights[circuit.keccak.table] + SLOT_BITS,
            "the Keccak states' block is as many slots of the Keccak table's height"
        );
        let own_columns: Vec<Vec<u64>> = (layout.placements.iter().enumerate())
            .map(|(t, columns)| {
                let inside = |index: u64| index >> states.variables == states.index >> states.variables;
                (columns.iter().flatten())
                    .filter(|p| !(t == circuit.keccak.table && inside(p.index)))
                    .map(|p| (1 << (stack_log - p.variables)) + (p.index >> p.variables))
                    .collect()
            })
            .collect();
        let stacked: Vec<(usize, [u64; 2])> = (heights.iter().zip(&own_columns))
            .map(|(&height, columns)| (height, [columns.len() as u64, 0]))
            .collect();
        row.set(&c.entries[25], gpow(trace.len(self.order.table) as u64).0);
        let (stack_nodes, states_node) = self.order.walk(trace, id, 1, stack_log, &stacked, states.variables);
        assert_eq!(
            states_node,
            (1 << (stack_log - states.variables)) + (states.index >> states.variables),
            "the Keccak states' node"
        );
        for (t, columns) in own_columns.iter().enumerate() {
            let walked: Vec<u64> = (stack_nodes[t][0][0]..stack_nodes[t][1][0]).collect();
            assert_eq!(&walked, columns, "table {t}: its columns' nodes in the stack");
        }
        row.set(&c.states_node, gpow(states_node).0);
        let slots_first = states_node << SLOT_BITS;
        assert_eq!(public_node, public_block.0, "the public tuple's node");
        let mut sides = [vec![public_node], Vec::new()];
        for (f, &(_, pull, _, _)) in native_leaves.iter().enumerate() {
            sides[usize::from(pull)].push(block_nodes[f]);
        }
        let walked = [0, 1].map(|side| {
            let (walked, top) = self
                .selectors
                .walk(trace, id, &mut zeta, depth, side as u64, &sides[side], &[]);
            row.set(&c.tops[side], u64::from(top));
            walked
        });
        assert_eq!(walked[0][&public_node].1, public_block.1, "the public tuple's selector");
        row.set(&c.public_node, gpow(public_node).0);
        row.set_ext(&c.public_selector, public_block.1);
        let flushes: Vec<FlushAt> = (handed.iter().zip(&native_leaves).enumerate())
            .map(|(at, (&handed, &(table, pull, gated, native)))| {
                let leaf = handed + if gated { E::ONE } else { beta };
                assert_eq!(leaf, native, "flush {at}: its leaf at the point");
                let (level, selector) = walked[usize::from(pull)][&block_nodes[at]];
                assert_eq!(selector, selectors[at], "flush {at}: its block's selector");
                assert_eq!(level, zeta.below(heights[table]), "flush {at}: its block's level");
                FlushAt {
                    table,
                    pull,
                    gated,
                    leaf,
                    node: block_nodes[at],
                    level: zeta.below(heights[table]),
                    selector,
                    padding: handed_paddings[at],
                }
            })
            .collect();
        row.set(&c.flushes, gpow(flushes.len() as u64).0);
        row.set(&c.entries[18], gpow(trace.len(self.flushes.table) as u64).0);
        let mut table_forms = vec![None; shapes.len()];
        let (per_table, owed) = (self.flushes).walk(trace, id, &flushes, beta, &table_nodes, (&self.kinds, number));
        for (table, sums) in per_table {
            table_forms[table] = Some(sums);
        }
        // What the table sumcheck starts from: what the tables owe the trees, under `xi`'s powers from the number of
        // the child's constraints on.
        let words = circuit.public_tuple(&child.public_input).map(E::from);
        let mut fingerprint = beta + weight_first * words[0];
        for j in 0..4 {
            let (_, reads, weight) = specials.read(1 + j);
            row.set_ext(&c.public_weights[j], weight);
            row.set(&c.public_reads[j], reads);
            fingerprint += weight * words[1 + j];
        }
        row.set_ext(&c.public_fingerprint, fingerprint);
        for (column, &sum) in c.owed.iter().zip(&owed) {
            row.set_ext(column, sum);
        }
        let n_constraints: usize = circuit.tables.iter().map(|table| table.constraints.len()).sum();
        row.set(&c.entries[22], gpow(trace.len(self.power.table) as u64).0);
        assert_eq!(K(n_constraints as u64), header[3][0], "the kind's header 3, field 0");
        let xi_power = self.power.walk(trace, id, xi, n_constraints as u64, POWER_BITS);
        let owed_all = end.values[0]
            + E::ONE
            + owed[0]
            + public_block.1 * (fingerprint + E::ONE)
            + xi * (end.values[1] + E::ONE + owed[1])
            + xi.square() * (end.values[2] + E::ONE);
        row.set_ext(&c.xi_squared, xi.square());
        row.set_ext(&c.xi_power, xi_power);
        row.set_ext(&c.owed_all, owed_all);
        assert_eq!(
            xi_power * owed_all,
            read.table_target,
            "what the table sumcheck starts from"
        );
        row.set(&c.entries[16], gpow(trace.len(self.shape.table) as u64).0);
        let (greatest, read_weights, terminal) = self.shape.walk(
            trace,
            id,
            &shapes,
            &chain,
            &table_forms,
            &table_nodes,
            &stack_nodes,
            &on_channel,
            &rows_read,
            &mut by_height,
            &mut || specials.read(interp::XI),
            (&self.kinds, number),
        );
        let counts: Vec<u64> = (0..interp::SPECIALS).map(|j| specials.left(j)).collect();
        row.set(&c.one_beta_reads, counts[interp::ONE_BETA]);
        self.samples.close(trace, first_sample, &counts[1..=sampled.len()]);
        row.set(&c.weight_reads, counts[sampled.len() + 1]);
        row.set(&c.xi_reads, counts[sampled.len() + 2]);
        row.set(&c.one_reads, counts[sampled.len() + 3]);
        assert_eq!(greatest, script.table_rounds, "the table sumcheck's rounds");
        assert_eq!(read_weights, table_weights, "the tables' weights");
        assert_eq!(
            terminal, read.table_terminal,
            "the last check the shape's rows put together"
        );
        row.set(&c.sid_keccak, sponge.sid());
        row.set(&c.cid_keccak, sponge.cid());

        // The Keccak reduction's first claim: the segment's challenge under its grind, the lanes', and the scalar
        // the claim adds, the committed state's, which the outputs' opening starts from.
        let first = &read.keccak;
        assert_eq!(first.layers.len(), script.keccak_layers, "a layer a round of a segment");
        let sigma = if script.first_bits > 0 {
            let nonce = next();
            tr.grind(grind, trace, &mut sponge, nonce, script.first_bits)
        } else {
            tr.challenge(grind, trace, &mut sponge)
        };
        row.set_ext(&c.keccak_sigma, sigma);
        let lane_challenges: Vec<E> = (0..verifier::keccak::LANE_BITS)
            .map(|_| tr.challenge(grind, trace, &mut sponge))
            .collect();
        let lane_challenges = &lane_challenges[..];
        for (column, &challenge) in c.keccak_lanes.iter().zip(lane_challenges) {
            row.set_ext(column, challenge);
        }
        let committed = next();
        tr.absorb(grind, trace, &mut sponge, committed, false);
        row.set_ext(&c.keccak_committed, committed);

        // Its point is the Keccak table's past the coordinates of an instance of a pack, then the segment's
        // challenge; its instance weights are those coordinates' kernel. The table's point is the table sumcheck's
        // from its last challenge back, as far as the table is high: a loop takes it from the relay channel to the
        // point channel.
        let len = first.first_point.len();
        assert_eq!(
            sigma,
            first.first_point[len - 1],
            "the segment's coordinate of the first claim's point"
        );
        let instance: Vec<E> = table_point.iter().rev().take(len - 1 + PACK_BITS).copied().collect();
        assert_eq!(
            instance[PACK_BITS..],
            first.first_point[..len - 1],
            "the first claim's point"
        );
        let (mu, mu_cells) = weights::kernel_values(E::ONE, &instance[..PACK_BITS]);
        assert_eq!(mu, first.first_mu, "the first claim's instance weights");
        for (column, &coordinate) in c.keccak_low.iter().zip(&instance) {
            row.set_ext(column, coordinate);
        }
        for (column, &cell) in c.keccak_mu.iter().zip(&mu_cells) {
            row.set_ext(column, cell);
        }
        row.set_ext(&c.keccak_value, first.first_value);
        row.set(&c.keccak_len, gpow(len as u64).0);
        row.set(&c.entries[10], gpow(trace.len(self.source.at.table) as u64).0);
        self.source.walk(
            trace,
            base + KECCAK_POINT,
            &mut challenges,
            script.table_rounds - 1,
            instance.len(),
            gpow(KECCAK_SINK_RET + z as u64).0,
        );
        row.set(&c.entries[9], gpow(trace.len(self.keccak.table) as u64).0);
        let keccak_end = self.keccak.walk(
            &self.rounds,
            &self.plain,
            tr,
            grind,
            trace,
            &mut sponge,
            &mut next,
            first.first_value,
            first.first_point.clone(),
            first.first_mu.clone(),
            BitWeights::first(lane_challenges),
            base + KECCAK_POINT + PACK_BITS as u64,
            &first.layers,
            id,
        );
        // The claims' bit weights, a row a layer: the two numbers each layer takes of them are the native verifier's.
        row.set(&c.entries[13], gpow(trace.len(self.weights.table) as u64).0);
        let derived = self.weights.walk(trace, id, lane_challenges, &keccak_end.layers);
        for (layer, (&(iota, at), native)) in derived.iter().zip(&first.layers).enumerate() {
            assert_eq!(iota, native.iota, "layer {layer}: the weights at iota's bits");
            assert_eq!(at, native.at_local, "layer {layer}: the weights at the bit position");
        }
        row.set_ext(&c.keccak_end, keccak_end.value);
        row.set(&c.sid_layers, sponge.sid());
        row.set(&c.cid_layers, sponge.cid());
        row.set(&c.keccak_point, gpow(keccak_end.point_exponent).0);
        // The last claim's point but its last coordinate, which the openings read, is the middle run of the point
        // the ring switch weighs its claim at.
        let short = keccak_end.point.len() - 1;
        assert!(short > 0, "a pack's coordinate before the segment's");
        row.set(&c.entries[11], gpow(trace.len(self.copy.table) as u64).0);
        self.copy.walk(
            trace,
            id,
            &keccak_end.point[..short],
            keccak_end.point_exponent,
            PACK_BITS,
        );

        // The two openings, a row.
        row.set(&c.entries[14], gpow(trace.len(self.openings.table) as u64).0);
        let opened = self.openings.walk(
            &self.plain,
            tr,
            grind,
            trace,
            &mut sponge,
            &mut next,
            id,
            committed,
            &BitWeights::first(lane_challenges),
            sigma,
            &keccak_end,
            gpow(keccak_end.point_exponent + short as u64).0,
            &mut evaluations,
            script.outputs_at,
            &mut relay,
            heights[circuit.keccak.table],
        );
        assert_eq!(opened.first_value, first.first_value, "the first claim's value");
        row.set(&c.sid_openings, sponge.sid());
        row.set(&c.cid_openings, sponge.cid());

        // The ring switch: the map's challenges under the batching grind, the batching challenge, and the target, a
        // row a slice.
        let nonce = next();
        let mut map = vec![tr.grind(grind, trace, &mut sponge, nonce, script.ring_bits)];
        map.extend((1..2 * ring::MAP).map(|_| tr.challenge(grind, trace, &mut sponge)));
        let gamma = tr.challenge(grind, trace, &mut sponge);
        row.set(&c.ring_bits, gpow(u64::from(script.ring_bits)).0);
        for (column, &challenge) in c.ring_map.iter().zip(&map) {
            row.set_ext(column, challenge);
        }
        row.set_ext(&c.gamma, gamma);
        // Its weight at the point WHIR ends on: the products over the coordinates of the inputs' point, a power
        // each, which the ring switch's rows then weigh by the map's coefficients.
        let (f, g) = map.split_at(ring::MAP);
        let inputs = [&opened.low[..], &keccak_end.point[..short], &opened.slot[..]].concat();
        row.set(&c.entries[15], gpow(trace.len(self.ring_weight.table) as u64).0);
        let products = self.ring_weight.walk(trace, &mut relay, id, &inputs);
        row.set(&c.entries[12], gpow(trace.len(self.ring.table) as u64).0);
        let (ring_target, ring_weight) = self
            .ring
            .walk(trace, id, &opened.slices, opened.slices_id, f, g, &products);
        assert_eq!(ring_target, read.ring_target, "the ring switch's target");
        assert_eq!(
            ring_weight,
            verifier::ring_weight(&inputs, &rotated[..inputs.len()], &verifier::ring_coefficients(f, g)),
            "the ring switch's weight"
        );
        row.set_ext(&c.ring_target, ring_target);
        row.set_ext(&c.ring_weight, ring_weight);
        // The claim WHIR starts from: the opening's claims under the powers of the batching challenge. The
        // evaluations' rows batch those of the columns in the child's stack, from the claims after them.
        let placed: Vec<bool> = (layout.placements.iter())
            .flat_map(|table| table.iter().map(Option::is_some))
            .collect();
        let ood_value = E {
            c0: row.get(&c.ood_value.0),
            c1: row.get(&c.ood_value.1),
        };
        let stacked = self.evals.batch(
            trace,
            &evaluations,
            first_evaluation,
            &placed,
            gamma,
            opened.word + gamma * ood_value,
        );
        row.set_ext(&c.keccak_word, opened.word);
        row.set_ext(&c.stacked, stacked);
        // The stacked columns' weights at the point WHIR ends on, under the same powers: a run a table, then the
        // two runs of the Keccak table's columns in the Keccak states' slots.
        let keccak_table = circuit.keccak.table;
        assert_eq!(keccak_table + 1, heights.len(), "the Keccak table is the child's last");
        assert!(
            own_columns[keccak_table].is_empty(),
            "the Keccak table's columns ride the states' slots"
        );
        let lanes = STATE_LANES as u64;
        let spare_from = verifier::layout::QKECCAK_SLOTS as u64;
        for (j, cell) in c.states_slots.iter().enumerate() {
            row.set(cell, gpow(states_node << (j + 1)).0);
        }
        let mut runs: Vec<Run> = (heights.iter().zip(&stack_nodes))
            .map(|(&height, nodes)| Run {
                height,
                first: nodes[0][0],
                past: nodes[1][0],
            })
            .collect();
        for (first, past) in [(0, lanes), (spare_from, spare_from + self.spare as u64)] {
            runs.push(Run {
                height: heights[keccak_table],
                first: slots_first + first,
                past: slots_first + past,
            });
        }
        let planned: Vec<(Run, Vec<columns::Step>, Vec<u64>)> = (runs.iter())
            .map(|run| {
                let (steps, taken) = columns::plan(run);
                (*run, steps, taken)
            })
            .collect();
        let taken: Vec<u64> = planned.iter().flat_map(|(_, _, taken)| taken.iter().copied()).collect();
        let (stack_selectors, stack_top) =
            self.selectors
                .walk(trace, id, &mut relay, stack_log, STACK_SIDE.0, &taken, &[states_node]);
        row.set(&c.tops[2], u64::from(stack_top));
        assert!(
            stack_top || stack_log == verifier::MIN_STACKED_LOG,
            "the stack is as deep as its blocks need"
        );
        row.set_ext(&c.states_selector, stack_selectors[&states_node].1);
        let steps: Vec<(Run, Vec<columns::Step>)> = planned.into_iter().map(|(run, steps, _)| (run, steps)).collect();
        row.set(&c.entries[26], gpow(trace.len(self.columns.table) as u64).0);
        row.set(
            &c.weights_rows,
            gpow(steps.iter().map(|(_, steps)| steps.len() as u64).sum()).0,
        );
        let (claims_power, columns_weight) =
            self.columns
                .walk(trace, id, &steps, gamma, &mut relay, &mut sames, &|node| {
                    stack_selectors[&node]
                });
        row.set_ext(&c.claims_power, claims_power);
        row.set_ext(&c.columns_weight, columns_weight);
        // The native weights, a claim a column in the stack: `eq` of the column's point in the stack and the point
        // WHIR ends on, under the claim's power.
        let table_point: Vec<E> = challenges.values.iter().rev().copied().collect();
        let (mut power, mut native) = (gamma, E::ZERO);
        for (t, columns) in layout.placements.iter().enumerate() {
            for placement in columns.iter().flatten() {
                let at = placement.stack_point(&table_point[..heights[t]], stack_log);
                native += power * verifier::eq_eval(&at, &rotated);
                power *= gamma;
            }
        }
        assert_eq!(columns_weight, native, "the stacked columns' batched weight");
        assert_eq!(claims_power, power, "the power of the claim past the columns");
        // The whole batched weight: the ring switch's claim and the word's under the Keccak states' selector, the
        // columns', and the out-of-domain claim's last.
        let states_selector = stack_selectors[&states_node].1;
        assert_eq!(
            states_selector,
            layout.keccak.0.eq_above(&rotated),
            "the Keccak states' selector"
        );
        let (_, keccak_same_reads, keccak_same) = sames.read(heights[keccak_table]);
        let ood_weight = E {
            c0: row.get(&c.ood_weight.0),
            c1: row.get(&c.ood_weight.1),
        };
        let word_weight = keccak_same * opened.word_same;
        let claims_tail = claims_power * (states_selector * word_weight + gamma * ood_weight);
        row.set_ext(&c.word_same, opened.word_same);
        row.set_ext(&c.keccak_same, keccak_same);
        row.set(&c.keccak_same_reads, keccak_same_reads);
        row.set_ext(&c.word_weight, word_weight);
        row.set_ext(&c.word_placed, states_selector * word_weight);
        row.set_ext(&c.ring_placed, states_selector * ring_weight);
        row.set_ext(&c.ood_scaled, gamma * ood_weight);
        row.set_ext(&c.claims_tail, claims_tail);
        assert_eq!(
            states_selector * ring_weight + columns_weight + claims_tail,
            read.whir_weight,
            "the stacked claims' batched weight"
        );
        assert_eq!(
            ring_target + gamma * stacked,
            read.whir_target,
            "the claim WHIR starts from"
        );
        row.set(&c.sid_head, sponge.sid());
        row.set(&c.cid_head, sponge.cid());

        // WHIR: each level's reads, and its queries' leaves and paths, from the commitment's root.
        let root: Vec<u64> = (c.root.iter())
            .flat_map(|half| [row.get(&half.0), row.get(&half.1)])
            .collect();
        row.set(&c.entries[6], gpow(trace.len(self.whir.levels.table) as u64).0);
        row.set(&c.levels, gpow(script.levels.len() as u64).0);
        row.set_ext(&c.target, read.whir_target);
        row.set_ext(&c.whir_weight, read.whir_weight);
        let first_level = self.whir.walk(
            &self.products,
            &self.plain,
            tr,
            grind,
            trace,
            &mut sponge,
            &mut next,
            &script.levels,
            &read.openings,
            root.try_into().expect("a root of four lanes"),
            read.whir_target,
            &mut relay,
            read.whir_weight,
            id,
            (&self.kinds, log_inv_rate, layout.stack_log),
        );
        self.whir.close(trace, &relay, &script.levels, first_level);
        self.evals.close(trace, &evaluations, first_evaluation);
        self.sink.close(trace, &challenges, first_challenge);
        self.sink.close(trace, &zeta, first_zeta);
        self.table_weights.close(trace, &by_height, &sames, first_weight);
        self.numbers.close(trace, &numbers, first_number);
        row.set(&c.sid_end, sponge.sid());
        row.set(&c.cid_end, sponge.cid());
        tr.finish(trace, &sponge);
        assert!(scalars.next().is_none(), "every scalar the native verifier read");

        // What the walk found of the child's kind is what the kind's header says.
        let held = [
            vec![
                &c.params,
                &c.numbers,
                &c.tables,
                &c.flushes,
                &c.evaluations_count,
                &c.program,
            ],
            vec![
                &c.leaf_program,
                &c.outputs_from,
                &c.xi_ground,
                &c.xi_bits,
                &c.ring_bits,
                &c.table_scans,
            ],
        ];
        assert_eq!(K(row.get(&c.scans)), header[0][5], "the kind's header 0, field 5");
        for (j, columns) in held.iter().enumerate() {
            for (f, column) in columns.iter().enumerate() {
                assert_eq!(
                    K(row.get(column)),
                    header[1 + j][f],
                    "the kind's header {}, field {f}",
                    1 + j
                );
            }
        }
        trace.push(c.table, row);
        Carried {
            own,
            sigma,
            evals: batch_evals,
            at_table: batch_at,
            point: carried_point.to_vec(),
            value: carried_value,
        }
    }
}

impl Loop {
    /// The loop's own columns: its counter, its caller, whether the row is the loop's, and whether it goes on or is
    /// the last.
    fn columns(t: &mut TableBuilder) -> (Expr, Expr, Expr, Expr, Expr) {
        let [cnt, ret, act] = ["cnt", "ret", "act"].map(|name| t.committed(name));
        let [cont, last] = ["cont", "last"].map(|name| t.boolean(name));
        // A row goes on or is its loop's last, and not both.
        t.constrain(&(&(&act + &cont) + &last));
        // The loop ends on the row its counter reaches one.
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));
        (cnt, ret, act, cont, last)
    }

    /// Fill a row's loop columns: `left` rows are left, this one among them.
    fn fill(&self, row: &mut Row, left: u64, ret: u64) {
        row.set(&self.cnt, gpow(left).0);
        row.set(&self.ret, ret);
        row.set(&self.act, 1);
        row.set(&self.cont, u64::from(left > 1));
        row.set(&self.last, u64::from(left == 1));
    }
}

impl Samples {
    fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node samples", rows);
        let (cnt, ret, act, cont, last) = Loop::columns(&mut t);
        let [sid, cid, tag, rid, reads] = ["sid", "cid", "tag", "rid", "reads"].map(|name| t.committed(name));
        let value = Ext::committed(&mut t, "value");
        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let state = |id: Expr, cid: Expr, cnt: Expr, rid: Expr| {
            vec![
                c(bus.sm_wire),
                id,
                sid.clone(),
                cid,
                cnt,
                ret.clone(),
                tag.clone(),
                act.clone(),
                rid,
            ]
        };
        t.pull("samples: state", state(id, cid.clone(), cnt.clone(), rid.clone()));
        // The row is where its challenge is from, for the rows that read it on the relay channel.
        t.push("samples: out", Relay::at(bus, &rid, Expr::one(), &value));
        t.pull("samples: back", Relay::at(bus, &rid, reads.clone(), &value));
        t.pull(
            "samples: challenge",
            [
                vec![c(bus.challenge), cid.clone(), sid.clone()],
                value.coords().to_vec(),
                vec![act.clone()],
            ]
            .concat(),
        );
        t.flush(
            Direction::Push,
            "samples: next state".into(),
            state(next_id, &cid * gpow(1), &cnt * g_inv(), &rid * gpow(1)),
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "samples: return".into(),
            vec![c(bus.sm_ret), ret.clone(), tag.clone(), &cid * gpow(1)],
            Some(&last),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            at: Loop {
                table,
                cnt,
                ret,
                act,
                cont,
                last,
            },
            sid,
            cid,
            tag,
            rid,
            reads,
            value,
        }
    }

    /// Draw `count` challenges for the caller `ret`, its call tagged `tag`: they go on the relay channel from the
    /// identifier of exponent `rid` on. Returns them.
    #[allow(clippy::too_many_arguments)]
    fn walk(
        &self,
        tr: &Tr,
        grind: &Grind,
        trace: &mut Trace,
        sponge: &mut Sponge,
        count: u64,
        ret: u64,
        tag: u64,
        rid: u64,
    ) -> Vec<E> {
        let mut values = Vec::with_capacity(count as usize);
        for left in (1..=count).rev() {
            let mut row = trace.row(self.at.table);
            self.at.fill(&mut row, left, ret);
            row.set(&self.sid, sponge.sid());
            row.set(&self.cid, sponge.cid());
            row.set(&self.tag, tag);
            row.set(&self.rid, gpow(rid + count - left).0);
            let value = tr.challenge(grind, trace, sponge);
            row.set_ext(&self.value, value);
            trace.push(self.at.table, row);
            values.push(value);
        }
        values
    }

    /// Close the challenges once every reader has read: row `first_row + j` takes its own back under the count
    /// `counts[j]`.
    fn close(&self, trace: &mut Trace, first_row: usize, counts: &[u64]) {
        for (j, &count) in counts.iter().enumerate() {
            trace.row_mut(self.at.table, first_row + j).set(&self.reads, count);
        }
    }
}

impl Sink {
    fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node point relay", rows);
        let (cnt, ret, act, cont, last) = Loop::columns(&mut t);
        let [rd, rid, reads] = ["rd", "rid", "reads"].map(|name| t.committed(name));
        let value = Ext::committed(&mut t, "value");
        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let state =
            |id: Expr, rd: Expr, cnt: Expr, rid: Expr| vec![c(bus.zs_wire), id, rd, cnt, ret.clone(), act.clone(), rid];
        t.pull("point relay: state", state(id, rd.clone(), cnt.clone(), rid.clone()));
        t.pull(
            "point relay: coordinate",
            [vec![c(bus.point), rd.clone()], value.coords().to_vec()].concat(),
        );
        // The row is where the coordinate is from, for the rows that read it on the relay channel.
        t.push("point relay: out", Relay::at(bus, &rid, Expr::one(), &value));
        t.pull("point relay: back", Relay::at(bus, &rid, reads.clone(), &value));
        t.flush(
            Direction::Push,
            "point relay: next state".into(),
            state(next_id, &rd * gpow(1), &cnt * g_inv(), &rid * gpow(1)),
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "point relay: return".into(),
            vec![c(bus.zs_ret), ret.clone()],
            Some(&last),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            at: Loop {
                table,
                cnt,
                ret,
                act,
                cont,
                last,
            },
            rd,
            rid,
            reads,
            value,
        }
    }

    /// Take the coordinates of `point`, whose identifiers on the point channel start at exponent `from`, to the
    /// relay channel, from the identifier of exponent `rid` on. Returns them there, read by no row yet.
    fn walk(&self, trace: &mut Trace, from: u64, point: &[E], ret: u64, rid: u64) -> Relay {
        for (k, &value) in point.iter().enumerate() {
            let mut row = trace.row(self.at.table);
            self.at.fill(&mut row, (point.len() - k) as u64, ret);
            row.set(&self.rd, gpow(from + k as u64).0);
            row.set(&self.rid, gpow(rid + k as u64).0);
            row.set_ext(&self.value, value);
            trace.push(self.at.table, row);
        }
        Relay::new(rid, point.to_vec())
    }

    /// Close a point once every reader has read: the rows, the first at `first_row`, take their coordinates back
    /// under the counts their readers left.
    fn close(&self, trace: &mut Trace, relay: &Relay, first_row: usize) {
        for j in 0..relay.values.len() {
            trace
                .row_mut(self.at.table, first_row + j)
                .set(&self.reads, relay.left(j));
        }
    }
}

impl Source {
    fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node point source", rows);
        let (cnt, ret, act, cont, last) = Loop::columns(&mut t);
        let [wr, rd, reads] = ["wr", "rd", "reads"].map(|name| t.committed(name));
        let value = Ext::committed(&mut t, "value");
        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let state =
            |id: Expr, wr: Expr, rd: Expr, cnt: Expr| vec![c(bus.ps_wire), id, wr, rd, cnt, ret.clone(), act.clone()];
        t.pull("source: state", state(id, wr.clone(), rd.clone(), cnt.clone()));
        ext::nonzero(&mut t, &reads, &act);
        t.pull("source: the relay's value", Relay::at(bus, &rd, reads.clone(), &value));
        t.push(
            "source: the relay's value back",
            Relay::at(bus, &rd, &reads * gpow(1), &value),
        );
        t.push(
            "source: coordinate",
            [vec![c(bus.point), wr.clone()], value.coords().to_vec()].concat(),
        );
        t.flush(
            Direction::Push,
            "source: next state".into(),
            state(next_id, &wr * gpow(1), &rd * g_inv(), &cnt * g_inv()),
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "source: return".into(),
            vec![c(bus.ps_ret), ret.clone()],
            Some(&last),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            at: Loop {
                table,
                cnt,
                ret,
                act,
                cont,
                last,
            },
            wr,
            rd,
            reads,
            value,
        }
    }

    /// Put `count` of the relay's values on the point channel, from its value `last` back, their identifiers there
    /// from exponent `from` on.
    fn walk(&self, trace: &mut Trace, from: u64, relay: &mut Relay, last: usize, count: usize, ret: u64) {
        for k in 0..count {
            let (rd, reads, value) = relay.read(last - k);
            let mut row = trace.row(self.at.table);
            self.at.fill(&mut row, (count - k) as u64, ret);
            row.set(&self.wr, gpow(from + k as u64).0);
            row.set(&self.rd, rd);
            row.set(&self.reads, reads);
            row.set_ext(&self.value, value);
            trace.push(self.at.table, row);
        }
    }
}

impl Child {
    #[allow(clippy::too_many_lines)]
    fn build(
        tables: &mut Vec<TableKind>,
        shared: &SharedChannels,
        bus: &Bus,
        requests: &mut Requests,
        rows: Count,
        spare: usize,
        claim_lists: &ClaimList,
        variables: usize,
    ) -> Self {
        let base_req = requests.take();
        let chain_req = requests.take();
        let mut t = TableBuilder::new("node child", rows);
        let iv: [Expr; 4] = t.committed_array("iv");
        let public: [Expr; 4] = t.committed_array("public");
        let digest: [Expr; 16] = t.committed_array("digest");
        let lists: [ChildList; 2] = std::array::from_fn(|scheme| ChildList {
            has: t.boolean(format!("list {scheme}")),
            count: t.committed(format!("list {scheme} claims")),
            entry: t.committed(format!("list {scheme} entry")),
            request: t.committed(format!("list {scheme} request")),
            out: t.committed_array(&format!("list {scheme} digest")),
        });
        let init_out = Ext::committed(&mut t, "init out");
        let [
            act,
            stack,
            depth,
            bus_bits,
            cid_ood,
            cid_bus,
            sid_gkr,
            cid_gkr,
            evaluations_count,
        ] = [
            "act",
            "stack",
            "depth",
            "bus bits",
            "cid ood",
            "cid bus",
            "sid gkr",
            "cid gkr",
            "evaluations_count",
        ]
        .map(|name| t.committed(name));
        let [sid_head, cid_head, levels, sid_end, cid_end, point] =
            ["sid head", "cid head", "levels", "sid end", "cid end", "point"].map(|name| t.committed(name));
        let entries: [Expr; 28] = t.committed_array("entry");
        let [params_count, numbers_count, first] =
            ["parameters", "numbers", "first scalar"].map(|name| t.committed(name));
        // The child's kind among the node's, as the identifier its entries start from, and what the row reads of
        // the kind's header there: the kind's IV, whether the kind is the node's own, and where the Keccak table's
        // output lanes' evaluations start, past the child's base. The prover names the kind: the header's last
        // entry carries a mark no other entry has, so what it names is a kind's base.
        let kind_base = t.committed("kind");
        let kind_iv: [Expr; 4] = t.committed_array("kind's iv");
        let own = t.boolean("own kind");
        let [outputs_from, constraints_word] = ["outputs from", "constraints"].map(|name| t.committed(name));
        let header_reads: [Expr; interp::HEADER] = t.committed_array("header reads");
        // A child of another kind starts its transcript from that kind's IV. The node's own kind's IV is not in
        // the kind: a free value still.
        for (own_word, kind_word) in iv.iter().zip(&kind_iv) {
            t.constrain(&(&(&act + &own) * &(own_word + kind_word)));
        }
        // The Keccak reduction's first claim: the challenge that weighs its segments and those that weigh its
        // output's lanes.
        let keccak_sigma = Ext::committed(&mut t, "keccak sigma");
        let keccak_lanes: Vec<Ext> = (0..verifier::keccak::LANE_BITS)
            .map(|i| Ext::committed(&mut t, &format!("keccak lane {i}")))
            .collect();
        let outputs_at = t.committed("outputs at");
        let [
            sid_keccak,
            cid_keccak,
            keccak_len,
            sid_layers,
            cid_layers,
            keccak_point,
            ring_bits,
            sid_openings,
            cid_openings,
        ] = [
            "sid keccak",
            "cid keccak",
            "keccak len",
            "sid layers",
            "cid layers",
            "keccak point",
            "ring bits",
            "sid openings",
            "cid openings",
        ]
        .map(|name| t.committed(name));
        let keccak_value = Ext::committed(&mut t, "keccak value");
        let [keccak_word, stacked] = ["keccak word", "stacked"].map(|name| Ext::committed(&mut t, name));
        let keccak_committed = Ext::committed(&mut t, "keccak committed");
        // The ring switch: its map's challenges, `f` then `g`, the batching challenge drawn after them, and its
        // target.
        let ring_map: Vec<Ext> = (0..2 * ring::MAP)
            .map(|j| Ext::committed(&mut t, &format!("ring map {j}")))
            .collect();
        let [gamma, ring_target, ring_weight] =
            ["gamma", "ring target", "ring weight"].map(|name| Ext::committed(&mut t, name));
        let [
            tables_count,
            keccak_height,
            program_steps,
            weight_reads,
            xi_reads,
            one_reads,
            flushes_count,
            leaf_steps,
            beta_at,
            one_beta_reads,
        ] = [
            "tables",
            "keccak height",
            "program",
            "weight reads",
            "xi reads",
            "one reads",
            "flushes",
            "leaf program",
            "beta at",
            "one beta reads",
        ]
        .map(|name| t.committed(name));
        let beta = Ext::committed(&mut t, "beta");
        let table_scans_count = t.committed("table scans");
        let scans_count = t.committed("bus scans");
        let public_node = t.committed("public node");
        let tops: [Expr; 3] = t.committed_array("top");
        let states_node = t.committed("states node");
        let states_slots: [Expr; SLOT_BITS] = t.committed_array("states slots");
        let weights_rows = t.committed("column weights");
        let [states_selector, claims_power, columns_weight, word_same, keccak_same] = [
            "states selector",
            "claims power",
            "columns weight",
            "word same",
            "keccak same",
        ]
        .map(|name| Ext::committed(&mut t, name));
        let keccak_same_reads = t.committed("keccak same reads");
        let public_selector = Ext::committed(&mut t, "public selector");
        let public_weights: [Ext; 4] =
            std::array::from_fn(|j| Ext::committed(&mut t, &format!("public weight {}", j + 1)));
        let public_reads: [Expr; 4] = t.committed_array("public weight reads");
        let [owed_push, owed_pull, xi_power] =
            ["owed push", "owed pull", "xi power"].map(|name| Ext::committed(&mut t, name));
        let owed = [owed_push, owed_pull];
        let keccak_end = Ext::committed(&mut t, "keccak end");
        // The coordinates of the Keccak table's point that say which instance of a pack: the first claim's instance
        // weights are their kernel.
        let keccak_low: Vec<Ext> = (0..PACK_BITS)
            .map(|i| Ext::committed(&mut t, &format!("keccak low {i}")))
            .collect();
        let (mu, keccak_mu) = weights::kernel(&mut t, "keccak mu", &act, &keccak_low);
        let [xi_bits, sid_xi, table_rounds, sid_table, cid_table] =
            ["xi bits", "sid xi", "table rounds", "sid table", "cid table"].map(|name| t.committed(name));
        let xi_ground = t.boolean("xi ground");
        let [xi, table_claim, table_end] = ["xi", "table claim", "table end"].map(|name| Ext::committed(&mut t, name));
        // The batched claim WHIR starts from, and the stacked claims' batched weight at the point it ends on.
        let target = Ext::committed(&mut t, "whir target");
        let whir_weight = Ext::committed(&mut t, "whir weight");
        let rate = Ext::committed(&mut t, "rate");
        let rates: [Expr; RATES] = std::array::from_fn(|k| t.boolean(format!("rate {k}")));
        let root: [Ext; 2] = std::array::from_fn(|i| Ext::committed(&mut t, &format!("root {i}")));
        let ood_value = Ext::committed(&mut t, "ood value");
        let ood_weight = Ext::committed(&mut t, "ood weight");
        let weight_first = Ext::committed(&mut t, "weight first");
        let shared_root = Ext::committed(&mut t, "shared");
        let count = Ext::committed(&mut t, "count");
        let count_inv = Ext::committed(&mut t, "count inverse");
        let values: [Ext; 3] = std::array::from_fn(|i| Ext::committed(&mut t, &format!("value {i}")));

        // The rate is one the verifier admits, which one flag says: their sum is the row's `act`, and no two are set.
        // The bus's count is not zero; the bus's grind is of its depth less three bits.
        t.constrain(&rates.iter().fold(act.clone(), |sum, flag| &sum + flag));
        for (k, flag) in rates.iter().enumerate() {
            for other in &rates[..k] {
                t.constrain(&(flag * other));
            }
        }
        let by_rate = |of: &dyn Fn(usize) -> K| {
            (rates.iter().enumerate()).fold(Expr::zero(), |sum, (k, flag)| {
                &sum + &(flag * of(verifier::MIN_LOG_INV_RATE + k))
            })
        };
        assert_eq(
            &mut t,
            &rate,
            &Ext::base(&by_rate(&|log_inv_rate| K(log_inv_rate as u64))),
        );
        assert_eq(&mut t, &count.times(&count_inv), &Ext::base(&act));
        t.constrain(&(&(&bus_bits * gpow(3)) + &depth));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        // The child's identifiers: scalars, challenges and points' coordinates, each from `g^(z 2^32)`.
        let base = t.structure("base", row_ids(0, 1 << CHILD_RANGE_LOG));
        // The proof leads with the child's parameters: the scalars the row reads come after them, and how many
        // they are is the child's kind's to say.
        t.constrain(&(&(&base * &params_count) + &first));
        let at = |k: u64| &first * gpow(k);
        t.push(
            "child: numbers",
            Numbers::call(
                bus,
                &entries[27],
                &id,
                numbers_count.clone(),
                params_count.clone(),
                base.clone(),
                &base * gpow(NUMBERS),
            ),
        );
        t.pull("child: numbers return", Numbers::returned(bus, &id));
        // The kind's header, a few entries among the node's kinds: what the row holds of the kind is what they say.
        t.constrain(&(&(&base * &outputs_from) + &outputs_at));
        let header: [Vec<Expr>; interp::HEADER] = [
            [&kind_iv[..], &[own.clone(), scans_count.clone()]].concat(),
            vec![
                params_count.clone(),
                numbers_count.clone(),
                tables_count.clone(),
                flushes_count.clone(),
                evaluations_count.clone(),
                program_steps.clone(),
            ],
            vec![
                leaf_steps.clone(),
                outputs_from.clone(),
                xi_ground.clone(),
                xi_bits.clone(),
                ring_bits.clone(),
                table_scans_count.clone(),
            ],
            vec![
                constraints_word.clone(),
                Expr::zero(),
                Expr::zero(),
                Expr::zero(),
                Expr::zero(),
                &act * interp::HEADER_MARK,
            ],
        ];
        for (j, (fields, reads)) in header.iter().zip(&header_reads).enumerate() {
            let at = &kind_base * gpow(j as u64);
            ext::nonzero(&mut t, reads, &act);
            t.pull(
                format!("child: kind's header {j}"),
                Kinds::read(bus, &at, reads.clone(), fields),
            );
            t.push(
                format!("child: kind's header {j} back"),
                Kinds::read(bus, &at, reads * gpow(1), fields),
            );
        }
        // The children's rows are a chain from the statement's row, which each takes its `act` on, and the node's
        // kind's IV. A child of that kind starts its transcript from it.
        let node_iv: [Expr; 4] = t.committed_array("node's iv");
        for (word, node_word) in iv.iter().zip(&node_iv) {
            t.constrain(&(&own * &(word + node_word)));
        }
        // The digest a node's statement leads with: of the IV the child's transcript starts from, and of a claim on
        // its table of kinds, a value and a point. Every row hashes one, and a child of the node's kind leads its
        // statement with it.
        let carried_value = Ext::committed(&mut t, "carried value");
        let carried_point: Vec<Ext> = (0..variables)
            .map(|i| Ext::committed(&mut t, &format!("carried {i}")))
            .collect();
        let tag_message: Vec<Expr> = (node_seed().iter().map(|&l| &act * K(l)))
            .chain(iv.iter().cloned())
            .chain(carried_value.coords())
            .chain(carried_point.iter().flat_map(Ext::coords))
            .collect();
        let tag_requests: Vec<u64> = (0..tag_blocks(tag_message.len()).0).map(|_| requests.take()).collect();
        let tag_ids: Vec<Expr> = (tag_requests.iter().enumerate())
            .map(|(k, &request)| t.structure(format!("digest req {k}"), row_ids(request, 1)))
            .collect();
        let tag = Tag::build(&mut t, shared, "child: digest", &tag_ids, &tag_message, &act);
        // The batch of the claims on the table of kinds, which the chain carries from row to row.
        let batch = Batch::build(
            &mut t,
            shared,
            bus,
            requests,
            &BatchRow {
                own: &own,
                act: &act,
                id: &id,
                base: &base,
                table_rounds: &table_rounds,
                sigma: &keccak_sigma,
                node_iv: &node_iv,
                carried_point: &carried_point,
                carried_value: &carried_value,
            },
            variables,
        );
        // The child's two lists of claims, a scheme each. A list the child has is hashed by the lists' rows, which
        // put its claims on the channel, and its digest is what its last call leaves; a scheme the child has no
        // claim of has the empty list's digest, and no row of the lists.
        let empty = empty_list_digest();
        for (scheme, list) in lists.iter().enumerate() {
            let none = &act + &list.has;
            for (l, lane) in list.out.iter().enumerate() {
                let constant = empty.get(l).copied().unwrap_or(0);
                t.constrain(&(&none * &(lane.clone() + K(constant))));
            }
            for unused in [&list.count, &list.entry, &list.request] {
                t.constrain(&(&none * unused));
            }
            let of = Expr::constant(K(scheme as u64));
            t.flush(
                Direction::Push,
                format!("child: list {scheme}"),
                claim_lists.start_at(&list.entry, &id, list.count.clone(), of.clone(), Expr::zero()),
                Some(&list.has),
            );
            t.flush(
                Direction::Pull,
                format!("child: list {scheme}'s end"),
                claim_lists.end_of(&id, of, Expr::zero(), list.request.clone()),
                Some(&list.has),
            );
            verifier::circuit::keccak_outputs(
                &mut t,
                &shared.keccak,
                &format!("child: list {scheme}'s digest"),
                &list.request,
                &CallOutput::Wide(Box::new(list.out.clone())),
                Some(&list.has),
            );
        }
        // The child's public input is the hash of what its statement leads with, its two lists' digests and its DA
        // digest: a leaf leads with the statement's seed, a child of the node's kind with its digest. The node
        // states the blobs of one child at most, whose row hands its DA digest to the statement.
        let da: [Expr; 4] = t.committed_array("da digest");
        let pick = t.boolean("da pick");
        t.constrain(&(&pick * &(act.clone() + K(1))));
        t.flush(
            Direction::Push,
            "child: da digest".into(),
            [vec![Expr::constant(bus.da)], da.to_vec()].concat(),
            Some(&pick),
        );
        let leads = (statement_seed().into_iter().zip(&tag.digest))
            .map(|(seed, lane)| &(&(&act + &own) * K(seed)) + &(&own * lane));
        let message: Vec<Expr> = leads
            .chain(lists.iter().flat_map(|list| list.out[..4].to_vec()))
            .chain(da.iter().cloned())
            .collect();
        let chain = t.structure("chain req", row_ids(chain_req, 1));
        keccak_call(
            &mut t,
            &shared.keccak,
            "child: statement",
            &chain,
            &one_block_expr(&message),
            &CallOutput::Wide(Box::new(digest.clone())),
            None,
        );
        for (opened, word) in digest.iter().zip(&public) {
            t.constrain(&(opened + word));
        }
        // The first permutation: the IV and the public input over the zero state.
        let req = t.structure("req", row_ids(base_req, 1));
        let input: [Expr; STATE_LANES] = std::array::from_fn(|l| match l {
            0..4 => iv[l].clone(),
            4..8 => public[l - 4].clone(),
            _ => Expr::zero(),
        });
        keccak_inputs(&mut t, &shared.keccak, "child: first permutation", &req, &input, None);
        keccak_output_part(
            &mut t,
            &shared.keccak,
            "child: first permutation",
            &req,
            0,
            &init_out.coords(),
            None,
        );
        t.push(
            "child: transcript",
            vec![
                c(bus.tr_wire),
                entries[0].clone(),
                base.clone(),
                base.clone(),
                Expr::one(),
                req,
                id.clone(),
                Expr::one(),
            ],
        );
        // What the row reads itself, past the parameters. Scalars 3 and 5 are the two grinds' nonces, which nobody
        // reads.
        let scalars: [(u64, &Ext); 6] = [
            (0, &rate),
            (1, &root[0]),
            (2, &root[1]),
            (4, &ood_value),
            (6, &shared_root),
            (7, &count),
        ];
        for (k, value) in scalars {
            t.pull(
                format!("child: scalar {k}"),
                [vec![c(bus.scalar), at(k)], value.coords().to_vec()].concat(),
            );
        }
        // The out-of-domain point, a challenge a variable of the stack, the first under the grind: rows that multiply
        // `eq` factors read it, against the point WHIR ends on in the stack's order of variables, as the relay
        // channel holds it. The product is the weight the out-of-domain claim leaves there.
        let challenge = |cid: Expr, scalars: u64, value: &Ext, bits: Expr| {
            [
                vec![c(bus.challenge), cid, at(scalars)],
                value.coords().to_vec(),
                vec![bits],
            ]
            .concat()
        };
        t.push(
            "child: ood weight",
            EqProducts::call(
                bus,
                &entries[1],
                base.clone(),
                at(4),
                c(gpow(u64::from(verifier::OOD_GRINDING_BITS))),
                base.clone(),
                // `stack` counts the stack's variables less one.
                &stack * gpow(1),
                &id,
            ),
        );
        t.pull(
            "child: ood weight return",
            EqProducts::returned(bus, &id, &ood_weight, &cid_ood),
        );
        let call = |entry: &Expr, scalars: u64, cid: Expr, count: Expr, tag: u64| {
            vec![
                c(bus.sm_wire),
                entry.clone(),
                at(scalars),
                cid,
                count,
                id.clone(),
                c(K(tag)),
                Expr::one(),
                // The challenges go on the relay channel, beside the child's evaluations, past one more than `beta`.
                &base * gpow(EVALS - interp::SPECIALS as u64 + 1),
            ]
        };
        // The bus: the first weight under its grind, the other weights and `beta` by the sampling loop.
        t.pull(
            "child: weight first",
            challenge(cid_ood.clone(), 6, &weight_first, bus_bits.clone()),
        );
        t.push(
            "child: bus samples",
            call(&entries[2], 6, &cid_ood * gpow(1), c(gpow(BUS_SAMPLES)), 2),
        );
        t.pull(
            "child: bus samples return",
            vec![c(bus.sm_ret), id.clone(), c(K(2)), cid_bus.clone()],
        );
        // The GKR, from the trees' roots: the push and pull trees share theirs.
        t.push(
            "child: gkr",
            [
                vec![
                    c(bus.gl_wire),
                    entries[3].clone(),
                    depth.clone(),
                    Expr::one(),
                    at(8),
                    cid_bus.clone(),
                ],
                shared_root.coords().to_vec(),
                shared_root.coords().to_vec(),
                count.coords().to_vec(),
                vec![base.clone(), base.clone(), Expr::one(), id.clone()],
            ]
            .concat(),
        );
        t.pull(
            "child: gkr return",
            [
                vec![c(bus.gl_ret), id.clone(), sid_gkr.clone(), cid_gkr.clone()],
                values.iter().flat_map(Ext::coords).collect(),
                vec![point.clone()],
            ]
            .concat(),
        );
        // The table sumcheck's challenge: under a grind, whose nonce is one more scalar, if the row says so. Whether
        // it is, and of how many bits, is the child's kind's to say: its header's.
        t.constrain(&(&(&act + &xi_ground) * &(&xi_bits + &act)));
        t.constrain(&(&(&sid_gkr * &(&act + &(&xi_ground * (K(1) + gpow(1))))) + &sid_xi));
        t.pull(
            "child: xi",
            [
                vec![c(bus.challenge), cid_gkr.clone(), sid_xi.clone()],
                xi.coords().to_vec(),
                vec![xi_bits.clone()],
            ]
            .concat(),
        );
        let table_point = &base * gpow(TABLE_POINT);
        // The child's shape, a row a table: the greatest height is the rounds the table sumcheck runs, and the
        // Keccak table's is how long the Keccak reduction's points are, less the coordinates of an instance of a
        // pack and with the segment's. How many tables the child has is its kind's: its header's.
        t.push(
            "child: shape",
            Shape::call(
                bus,
                &entries[16],
                &id,
                tables_count.clone(),
                &base * gpow(WEIGHTS),
                &base * gpow(EVALS - 2),
                &base * gpow(SHAPES),
                &kind_base * kinds::section(Section::Tables),
            ),
        );
        t.pull("child: shape return", Shape::returned(bus, &id, &table_rounds));
        // The table sumcheck's last check: the tables' constraints and the flushes' forms at the point, under the
        // powers of `xi` and the tables' weights, are the claim the rounds left. The shape's rows put it together.
        t.pull("child: last check", Shape::terminal(bus, &id, &table_end));
        t.pull(
            "child: keccak table's height",
            Shape::keccak_height(bus, &id, &keccak_height),
        );
        t.constrain(&(&(&keccak_len * gpow(PACK_BITS as u64 - 1)) + &keccak_height));
        t.push(
            "child: table sumcheck",
            Plain::call(
                bus,
                &entries[7],
                &table_claim,
                sid_xi.clone(),
                &cid_gkr * gpow(1),
                table_point.clone(),
                table_rounds.clone(),
                Expr::one(),
                &id,
            ),
        );
        t.pull(
            "child: table sumcheck return",
            Plain::returned(bus, &id, &table_end, &sid_table, &cid_table),
        );
        let table_sink = &id * gpow(TABLE_SINK_RET);
        t.push(
            "child: table point",
            vec![
                c(bus.zs_wire),
                entries[8].clone(),
                table_point,
                table_rounds.clone(),
                table_sink.clone(),
                Expr::one(),
                &base * gpow(TABLE_CHALLENGES),
            ],
        );
        t.pull("child: table point return", vec![c(bus.zs_ret), table_sink]);
        // The tables' weights in the sumcheck's last check, a row a round: from the bus's point and the sumcheck's
        // challenges, the last first. The shape's rows read their tables' by height.
        t.push(
            "child: table weights",
            TableWeights::call(
                bus,
                &entries[20],
                &id,
                table_rounds.clone(),
                &base * gpow(ZETA),
                &(&base * &table_rounds) * gpow(TABLE_CHALLENGES - 1),
                &base * gpow(WEIGHTS),
                base.clone(),
                &base * gpow(SAMES),
            ),
        );
        t.pull("child: table weights return", vec![c(bus.tw_ret), id.clone()]);
        // The tables' evaluations, a row each, as many as the kind's header says: they go on the relay channel, by
        // their column's index among the child's. The first claim's value reads those of the Keccak table's output
        // lanes, at an index that is the header's too.
        t.push(
            "child: evaluations",
            Evals::call(
                bus,
                &entries[5],
                sid_table.clone(),
                &base * gpow(EVALS),
                evaluations_count.clone(),
                &id,
                &gamma,
                &kind_base * kinds::section(Section::Columns),
            ),
        );
        // The claim WHIR starts from: the claims of the child's one opening, each under a power of the batching
        // challenge. The ring switch's is first; the stacked columns' evaluations follow, which their rows batch from
        // the last; then the Keccak reduction's committed outputs' word; and the out-of-domain value is last.
        t.push(
            "child: the claims past the evaluations",
            Evals::tail(bus, &id, &keccak_word.plus(&gamma.times(&ood_value))),
        );
        t.pull("child: the evaluations' batch", Evals::head(bus, &id, &stacked));
        assert_eq(&mut t, &target, &ring_target.plus(&gamma.times(&stacked)));
        t.pull("child: evaluations return", Evals::returned(bus, &id, &sid_keccak));
        // The child's constraints and flushes at the table sumcheck's point, a row a multiplication of the kind's
        // program: how long the program is is the kind's, its header's. The rows read the bus's weights and
        // `beta`, `xi` and the constant one beside the evaluations: this row puts the first weight, `xi` and one
        // there, and the sampling loop the others.
        let before = |back: u64| &base * gpow(EVALS - back);
        let one = Ext(act.clone(), Expr::zero());
        // A gated flush's leaf takes one more than `beta`: the row reads `beta`, the last the sampling loop drew.
        let beta_id = before(4);
        ext::nonzero(&mut t, &beta_at, &act);
        t.pull("child: beta", Relay::at(bus, &beta_id, beta_at.clone(), &beta));
        t.push("child: beta back", Relay::at(bus, &beta_id, &beta_at * gpow(1), &beta));
        let one_beta = Ext(&act + &beta.0, beta.1.clone());
        for (at, value, reads) in [
            (before(interp::SPECIALS as u64), &one_beta, &one_beta_reads),
            (before(3), &weight_first, &weight_reads),
            (before(2), &xi, &xi_reads),
            (before(1), &one, &one_reads),
        ] {
            t.push("child: a program's value", Relay::at(bus, &at, Expr::one(), value));
            t.pull(
                "child: a program's value back",
                Relay::at(bus, &at, reads.clone(), value),
            );
        }
        t.push(
            "child: constraints",
            Program::call(
                bus,
                false,
                &entries[17],
                &id,
                program_steps.clone(),
                &[base.clone(), &kind_base * kinds::section(Section::Constraints)],
            ),
        );
        t.pull("child: constraints return", Program::returned(bus, false, &id));
        t.push(
            "child: flushes' leaves",
            Program::call(
                bus,
                true,
                &entries[19],
                &id,
                leaf_steps.clone(),
                &[
                    base.clone(),
                    &(&base * &table_rounds) * gpow(TABLE_CHALLENGES - 1),
                    &kind_base * kinds::section(Section::Leaves),
                ],
            ),
        );
        t.pull("child: flushes' leaves return", Program::returned(bus, true, &id));
        // The child's structure columns at the point are units of that program too, each the evaluation the proof
        // gave, and so is what the blocks' padding rows add. The scans of the child's tables they read are other
        // rows', called a point at a time: the bus's, whose coordinates are on the relay channel from a table's
        // first bit's up, and the table sumcheck's, from its last coordinate, the first bit's, down. How many rows
        // each call takes is the kind's, as its header says.
        for (label, entry, count, point, step, section) in [
            (
                "bus",
                &entries[24],
                &scans_count,
                &base * gpow(ZETA),
                gpow(1),
                Section::BusScans,
            ),
            (
                "table",
                &entries[23],
                &table_scans_count,
                &(&base * &table_rounds) * gpow(TABLE_CHALLENGES - 1),
                g_inv(),
                Section::TableScans,
            ),
        ] {
            let scans = &kind_base * kinds::section(section);
            for (tuple, part) in Scans::call(bus, entry, &id, count.clone(), point, step, base.clone(), scans)
                .into_iter()
                .zip(["state", "sums"])
            {
                t.push(format!("child: {label} scans' {part}"), tuple);
            }
            t.pull(
                format!("child: {label} scans return"),
                Scans::returned(bus, &id, &Expr::constant(step)),
            );
        }
        // The child's flushes, a row each, take the leaves the program hands out: how many is the kind's.
        t.push(
            "child: flushes",
            Flushes::call(
                bus,
                &entries[18],
                &id,
                flushes_count.clone(),
                &beta,
                &kind_base * kinds::section(Section::Flushes),
            ),
        );
        t.push("child: flushes owe nothing", Flushes::owes_nothing(bus, &entries[18]));
        t.pull("child: flushes return", Flushes::returned(bus, &id, &owed));
        // What the table sumcheck starts from: what the tables owe the bus's three trees, the push side's, the pull
        // side's and the count's under `xi^N`, `xi^(N+1)` and `xi^(N+2)`, `N` the child's constraints.
        // A tree is owed its value at the bus's point and one, the blocks' selectors under one more than what their
        // padding rows add, and on the push side the public tuple's selector under one more than its leaf: the
        // tuple is the public channel and the public input's four words, under the bus's first five weights.
        for (j, (weight, reads)) in public_weights.iter().zip(&public_reads).enumerate() {
            let at = &base * gpow(EVALS - interp::SPECIALS as u64 + 1 + j as u64);
            ext::nonzero(&mut t, reads, &act);
            t.pull("child: public weight", Relay::at(bus, &at, reads.clone(), weight));
            t.push(
                "child: public weight back",
                Relay::at(bus, &at, reads * gpow(1), weight),
            );
        }
        let fingerprint = (public_weights.iter().zip(&public)).fold(
            beta.plus(&weight_first.times_base(&(&act * shared.public))),
            |sum, (weight, word)| sum.plus(&weight.times_base(word)),
        );
        let public_fingerprint = define(&mut t, "public fingerprint", &fingerprint);
        let xi_squared = define(&mut t, "xi squared", &xi.times(&xi));
        let one = Ext::base(&act);
        let owed_all = define(
            &mut t,
            "owed",
            &values[0]
                .plus(&one)
                .plus(&owed[0])
                .plus(&public_selector.times(&public_fingerprint.plus(&one)))
                .plus(&xi.times(&values[1].plus(&one).plus(&owed[1])))
                .plus(&xi_squared.times(&values[2].plus(&one))),
        );
        t.push(
            "child: xi's power",
            Power::call(bus, &entries[22], &id, c(gpow(POWER_BITS as u64)), &xi),
        );
        // The exponent is how many constraints the child's kind has, as the kind's header says.
        t.pull(
            "child: xi's power return",
            Power::returned(bus, &id, &xi_power, &constraints_word),
        );
        assert_eq(&mut t, &table_claim, &xi_power.times(&owed_all));
        // The blocks of the bus's two trees: the rows that order them walk the heights from the bus's depth down and
        // the child's tables, and hand back the public tuple's node. A block's selector comes down its tree from the
        // root, whose selector is one and which splits on the bus's last variable; the public tuple's block is one
        // leaf of the push side's.
        t.push(
            "child: blocks' order",
            Order::call(
                bus,
                &entries[21],
                &id,
                Expr::zero(),
                &depth * &tables_count,
                depth.clone(),
                c(gpow(1)),
            ),
        );
        t.pull("child: blocks' order return", Order::returned(bus, &id, &Expr::zero()));
        t.pull(
            "child: public tuple's node",
            Order::public(bus, &id, &Expr::zero(), &public_node),
        );
        // The child's stack lays its blocks the same way, from its own depth, which is one more than the row holds:
        // each table's committed columns, and the Keccak states' block, which is six variables higher than the Keccak
        // table.
        t.push(
            "child: stack's order",
            Order::call(
                bus,
                &entries[25],
                &id,
                Expr::one(),
                &(&stack * &tables_count) * gpow(1),
                &stack * gpow(1),
                &keccak_height * gpow(SLOT_BITS as u64 + 1),
            ),
        );
        t.pull("child: stack's order return", Order::returned(bus, &id, &Expr::one()));
        t.pull(
            "child: keccak states' node",
            Order::public(bus, &id, &Expr::one(), &states_node),
        );
        // The stacked columns' weights at the point WHIR ends on, batched as their claims are. The stack's tree is
        // walked from its root over that point, whose last coordinate is the root's variable. A table's columns are
        // a run its row of the shape gives; the Keccak table's ride slots of the Keccak states' block, the states'
        // lanes the first 25 and its committed columns from the 50th on, which are two runs after the tables'.
        t.push(
            "child: stack's root",
            Selectors::node(
                bus,
                &id,
                &c(STACK_SIDE),
                &c(gpow(1)),
                &(&base * &stack),
                &Ext::base(&Expr::one()),
                &Expr::one(),
            ),
        );
        t.pull(
            "child: keccak states' selector",
            Selectors::shown(bus, &id, &c(STACK_SIDE), &states_node, &states_selector),
        );
        for (j, slot) in states_slots.iter().enumerate() {
            let before = if j == 0 { &states_node } else { &states_slots[j - 1] };
            t.constrain(&(slot + &(before * before)));
        }
        let slots = &states_slots[SLOT_BITS - 1];
        let lanes = STATE_LANES as u64;
        let spare_from = verifier::layout::QKECCAK_SLOTS as u64;
        for (number, (first, past)) in [(0, lanes), (spare_from, spare_from + spare as u64)]
            .into_iter()
            .enumerate()
        {
            t.push(
                "child: a run of the keccak states' slots",
                Columns::run(
                    bus,
                    &id,
                    &tables_count * gpow(number as u64),
                    keccak_height.clone(),
                    &(slots * gpow(first)),
                    &(slots * gpow(past)),
                ),
            );
        }
        let [weights_places, weights_values] = Columns::call(
            bus,
            &entries[26],
            &id,
            weights_rows.clone(),
            &gamma,
            base.clone(),
            &base * gpow(SAMES),
        );
        t.push("child: column weights", weights_places);
        t.push("child: column weights' values", weights_values);
        t.pull(
            "child: column weights return",
            Columns::returned(bus, &id, &claims_power, &columns_weight),
        );
        // The stacked claims' batched weight at the point WHIR ends on, which its last check takes: the ring
        // switch's under the Keccak states' selector; the columns'; then, under the power past the columns, the
        // word's, `eq` of its point and that point under the states' selector, and the out-of-domain claim's under
        // one power more.
        let same_at = &(&base * &keccak_height) * gpow(SAMES);
        ext::nonzero(&mut t, &keccak_same_reads, &act);
        t.pull(
            "child: keccak table's eq",
            Relay::at(bus, &same_at, keccak_same_reads.clone(), &keccak_same),
        );
        t.push(
            "child: keccak table's eq back",
            Relay::at(bus, &same_at, &keccak_same_reads * gpow(1), &keccak_same),
        );
        let word_weight = define(&mut t, "word weight", &keccak_same.times(&word_same));
        let word_placed = define(&mut t, "word placed", &states_selector.times(&word_weight));
        let ring_placed = define(&mut t, "ring placed", &states_selector.times(&ring_weight));
        let ood_scaled = define(&mut t, "ood scaled", &gamma.times(&ood_weight));
        let claims_tail = define(
            &mut t,
            "claims tail",
            &claims_power.times(&word_placed.plus(&ood_scaled)),
        );
        assert_eq(
            &mut t,
            &whir_weight,
            &ring_placed.plus(&columns_weight).plus(&claims_tail),
        );
        let top = &(&base * &depth) * gpow(ZETA - 1);
        for side in [Expr::zero(), Expr::one()] {
            t.push(
                "child: a tree's root",
                Selectors::node(
                    bus,
                    &id,
                    &side,
                    &c(gpow(1)),
                    &top,
                    &Ext::base(&Expr::one()),
                    &Expr::one(),
                ),
            );
        }
        // The trees are no deeper than their blocks need. The bus is as deep as the deeper of its two sides: one of
        // them has a block past its first half. The stack is as deep as its blocks, or the least a commitment takes.
        for (side, on) in [Expr::zero(), Expr::one(), c(STACK_SIDE)].iter().zip(&tops) {
            t.pull("child: a root's second child", Selectors::top(bus, &id, side, on));
        }
        t.constrain(&(&(&act + &tops[0]) * &(&act + &tops[1])));
        t.constrain(&(&(&act + &tops[2]) * &(stack.clone() + gpow(verifier::MIN_STACKED_LOG as u64 - 1))));
        t.pull(
            "child: public tuple's selector",
            Selectors::node(
                bus,
                &id,
                &Expr::zero(),
                &public_node,
                &(&base * gpow(ZETA - 1)),
                &public_selector,
                &Expr::one(),
            ),
        );
        // The evaluations are scalars: no challenge is drawn among them.
        t.constrain(&(&cid_table + &cid_keccak));
        // The Keccak reduction's first claim. Its challenges: the segment's, under a grind if its bits ask for one,
        // whose nonce then counts as a scalar; then the lanes'. The scalar it adds, the committed state's, follows
        // them.
        let first_bits = verifier::grinding_bits((1 + verifier::keccak::LANE_BITS) as u128);
        let sid_first = &sid_keccak * gpow(u64::from(first_bits > 0));
        t.pull(
            "child: keccak segment",
            [
                vec![c(bus.challenge), cid_keccak.clone(), sid_first.clone()],
                keccak_sigma.coords().to_vec(),
                vec![c(gpow(u64::from(first_bits)))],
            ]
            .concat(),
        );
        for (i, lane) in keccak_lanes.iter().enumerate() {
            t.pull(
                format!("child: keccak lane {i}"),
                [
                    vec![c(bus.challenge), &cid_keccak * gpow(1 + i as u64), sid_first.clone()],
                    lane.coords().to_vec(),
                    vec![Expr::one()],
                ]
                .concat(),
            );
        }
        t.pull(
            "child: keccak committed",
            [
                vec![c(bus.scalar), sid_first.clone()],
                keccak_committed.coords().to_vec(),
            ]
            .concat(),
        );
        // Its point: the Keccak table's point past the coordinates of an instance of a pack, then the segment's
        // challenge. The table's point is the table sumcheck's from its last challenge back: a loop takes it from
        // the relay channel to the point channel. The layers read the claim's point there and write each its own
        // past it.
        let instance = &base * gpow(KECCAK_POINT);
        let first_point = &instance * gpow(PACK_BITS as u64);
        let short = &keccak_len * gpow(u64::MAX - 1);
        let point_loop = &id * gpow(KECCAK_SINK_RET);
        t.push(
            "child: keccak instance",
            vec![
                c(bus.ps_wire),
                entries[10].clone(),
                instance.clone(),
                &(&base * &table_rounds) * gpow(TABLE_CHALLENGES - 1),
                &short * gpow(PACK_BITS as u64),
                point_loop.clone(),
                Expr::one(),
            ],
        );
        t.pull("child: keccak instance return", vec![c(bus.ps_ret), point_loop.clone()]);
        for (i, coordinate) in keccak_low.iter().enumerate() {
            t.pull(
                format!("child: keccak instance {i}"),
                [
                    vec![c(bus.point), &instance * gpow(i as u64)],
                    coordinate.coords().to_vec(),
                ]
                .concat(),
            );
        }
        t.push(
            "child: keccak segment's coordinate",
            [
                vec![c(bus.point), &first_point * &short],
                keccak_sigma.coords().to_vec(),
            ]
            .concat(),
        );
        // The layers, from the claim: its value is the openings' row's to derive, with the lane weights it holds.
        t.push(
            "child: keccak layers",
            [
                vec![c(bus.kl_wire), entries[9].clone()],
                keccak_value.coords().to_vec(),
                vec![
                    &sid_first * gpow(1),
                    &cid_keccak * gpow(1 + verifier::keccak::LANE_BITS as u64),
                    first_point.clone(),
                    &first_point * &keccak_len,
                    c(gpow(verifier::layout::KECCAK_DEPTH as u64)),
                    keccak_len.clone(),
                    id.clone(),
                    Expr::one(),
                ],
            ]
            .concat(),
        );
        for tuple in mu_tuples(&bus.kl_mu, &entries[9], &mu) {
            t.push("child: keccak instance weights", tuple);
        }
        t.push(
            "child: keccak bit weights",
            KeccakWeights::call(bus, &entries[13], &id, &keccak_lanes),
        );
        t.pull(
            "child: keccak layers return",
            [
                vec![c(bus.kl_ret), id.clone()],
                keccak_end.coords().to_vec(),
                vec![sid_layers.clone(), cid_layers.clone(), keccak_point.clone()],
            ]
            .concat(),
        );
        // The last claim's point: its last coordinate, its segment's, is the openings' to read; the others are the
        // middle run of the point the ring switch weighs its claim at, past the pack's coordinates.
        let pack = gpow(PACK_BITS as u64);
        t.push(
            "child: keccak last point",
            Copy::call(bus, &entries[11], keccak_point.clone(), c(pack), short.clone(), &id),
        );
        t.pull("child: keccak last point return", vec![c(bus.cp_ret), id.clone()]);
        // The two openings: the outputs' from the scalar the first claim added, the inputs' from the last claim.
        t.push(
            "child: keccak openings",
            KeccakOpenings::call(
                bus,
                &entries[14],
                &id,
                sid_layers.clone(),
                cid_layers.clone(),
                &keccak_committed,
                &keccak_end,
                &keccak_point * &short,
                outputs_at.clone(),
                &short * pack,
                &base * &keccak_height,
            ),
        );
        t.pull(
            "child: keccak openings return",
            KeccakOpenings::returned(
                bus,
                &id,
                &sid_openings,
                &cid_openings,
                &keccak_value,
                &keccak_word,
                &word_same,
            ),
        );
        // The ring switch. Its map's challenges are drawn under the batching grind, whose nonce is a scalar and whose
        // bits the stacked claims' count sets, which is the kind's: its header's. The batching
        // challenge follows them.
        let sid_ring = &sid_openings * gpow(1);
        for (j, challenge) in ring_map.iter().chain([&gamma]).enumerate() {
            let bits = if j == 0 { ring_bits.clone() } else { Expr::one() };
            t.pull(
                format!("child: ring challenge {j}"),
                [
                    vec![c(bus.challenge), &cid_openings * gpow(j as u64), sid_ring.clone()],
                    challenge.coords().to_vec(),
                    vec![bits],
                ]
                .concat(),
            );
        }
        t.constrain(&(&sid_ring + &sid_head));
        t.constrain(&(&(&cid_openings * gpow(2 * ring::MAP as u64 + 1)) + &cid_head));
        // Its target, a row a slice from the last, which is the scalar before the openings' end.
        t.push(
            "child: ring switch",
            Ring::call(bus, &entries[12], &id, &sid_openings * g_inv()),
        );
        for tuple in Ring::side(bus, &entries[12], &ring_map) {
            t.push("child: ring map", tuple);
        }
        t.pull(
            "child: ring target and weight",
            Ring::returned(bus, &id, &ring_target, &ring_weight),
        );
        // The claim's weight at the point WHIR ends on, but for the Keccak states' place in the stack: over the
        // coordinates of the point the inputs' opening left, the pack's, the last claim's own and the slots'.
        let slots = gpow(PACK_BITS as u64 + 6);
        t.push(
            "child: ring weight",
            RingWeight::call(bus, &entries[15], &id, base.clone(), &short * slots),
        );
        // WHIR, from the commitment's root: as many levels as its configuration has, which the levels' rows read.
        t.push(
            "child: whir",
            [
                vec![
                    c(bus.lv_wire),
                    entries[6].clone(),
                    sid_head.clone(),
                    cid_head.clone(),
                    levels.clone(),
                ],
                root.iter().flat_map(Ext::coords).collect(),
                vec![Expr::one()],
                target.coords().to_vec(),
                // Where the last point's coordinates are on the relay channel, which holds them in the stack's order
                // of variables: the first level's start a lanes' worth before the others, and end past them all.
                vec![
                    &base * gpow(u64::MAX - verifier::INITIAL_FOLDING_FACTOR as u64),
                    &(&base * &stack) * gpow(1),
                    id.clone(),
                    Expr::one(),
                ],
            ]
            .concat(),
        );
        // The levels add the weights their claims leave to the stacked claims'.
        t.push(
            "child: whir weight",
            [
                vec![c(bus.lv_side), entries[6].clone()],
                whir_weight.coords().to_vec(),
                // The first level's entry of WHIR's configuration, at the child's rate and stack.
                vec![&stack * &by_rate(&|log_inv_rate| gpow(kinds::level(log_inv_rate, 0, 1)))],
            ]
            .concat(),
        );
        t.pull(
            "child: whir return",
            vec![c(bus.lv_ret), id.clone(), sid_end.clone(), cid_end.clone()],
        );
        t.pull(
            "child: transcript end",
            vec![c(bus.tr_end), id.clone(), sid_end.clone(), cid_end.clone()],
        );
        t.push(
            "child: point sink",
            vec![
                c(bus.zs_wire),
                entries[4].clone(),
                point.clone(),
                depth.clone(),
                id.clone(),
                Expr::one(),
                &base * gpow(ZETA),
            ],
        );
        t.pull("child: point sink return", vec![c(bus.zs_ret), id]);
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            requests: base_req,
            chain: chain_req,
            digest,
            lists,
            da,
            pick,
            node_iv,
            carried_value,
            carried_point,
            tag,
            tag_requests,
            batch,
            iv,
            public,
            init_out,
            act,
            stack,
            depth,
            bus_bits,
            rate,
            rates,
            root,
            ood_value,
            ood_weight,
            weight_first,
            shared: shared_root,
            count,
            count_inv,
            entries,
            params: params_count,
            numbers: numbers_count,
            first,
            kind: kind_base,
            kind_iv,
            own,
            outputs_from,
            constraints: constraints_word,
            header_reads,
            cid_ood,
            cid_bus,
            sid_gkr,
            cid_gkr,
            xi,
            xi_ground,
            xi_bits,
            sid_xi,
            table_rounds,
            table_claim,
            table_end,
            sid_table,
            cid_table,
            evaluations_count,
            sid_keccak,
            cid_keccak,
            keccak_value,
            keccak_word,
            stacked,
            keccak_low,
            keccak_mu,
            keccak_lanes,
            keccak_sigma,
            outputs_at,
            keccak_len,
            keccak_end,
            sid_layers,
            cid_layers,
            keccak_point,
            ring_bits,
            ring_map,
            gamma,
            ring_target,
            ring_weight,
            tables: tables_count,
            keccak_height,
            program: program_steps,
            weight_reads,
            xi_reads,
            one_reads,
            flushes: flushes_count,
            leaf_program: leaf_steps,
            table_scans: table_scans_count,
            scans: scans_count,
            tops,
            public_node,
            public_selector,
            states_node,
            states_slots,
            states_selector,
            weights_rows,
            claims_power,
            columns_weight,
            word_same,
            keccak_same,
            keccak_same_reads,
            word_weight,
            word_placed,
            ring_placed,
            ood_scaled,
            claims_tail,
            public_weights,
            public_reads,
            public_fingerprint,
            owed,
            xi_squared,
            xi_power,
            owed_all,
            beta,
            beta_at,
            one_beta_reads,
            sid_openings,
            cid_openings,
            keccak_committed,
            sid_head,
            cid_head,
            levels,
            target,
            whir_weight,
            sid_end,
            cid_end,
            values,
            point,
        }
    }
}

impl Statement {
    /// The node's statement, one row. A node's public input is the hash of what it leads with, the digests of the
    /// two lists of claims it states and the DA digest of the blobs it states. The row starts the lists that take the stated claims off the
    /// channel, and two more that take what the children state beside them.
    fn build(
        tables: &mut Vec<TableKind>,
        shared: &SharedChannels,
        bus: &Bus,
        requests: &mut Requests,
        lists: &ClaimList,
        variables: usize,
    ) -> Self {
        let request = requests.take();
        let mut t = TableBuilder::new("node statement", 1);
        let count = t.committed("children");
        let iv: [Expr; 4] = t.committed_array("iv");
        let value = Ext::committed(&mut t, "value");
        let digest_end: [Expr; 4] = t.committed_array("batch digest");
        let [power_end, target, weight] =
            ["mu power", "batch target", "batch weight"].map(|name| Ext::committed(&mut t, name));
        let entries: [Expr; 4] = t.committed_array("list entry");
        let counts: [Expr; 4] = t.committed_array("list claims");
        let list_requests: [Expr; 4] = t.committed_array("list request");
        let digests: [[Expr; 16]; 2] = std::array::from_fn(|scheme| t.committed_array(&format!("digest {scheme}")));
        let output: [Expr; 16] = t.committed_array("statement");
        let others: [[Expr; 2]; 2] = std::array::from_fn(|scheme| t.committed_array(&format!("other {scheme}")));
        // The blobs the node states are a child's: that child's row hands its DA digest over.
        let da: [Expr; 4] = t.committed_array("da digest");
        let has_da = t.boolean("has da");
        for lane in &da {
            t.constrain(&(&(has_da.clone() + K(1)) * lane));
        }
        t.flush(
            Direction::Pull,
            "node statement: da digest".into(),
            [vec![Expr::constant(bus.da)], da.to_vec()].concat(),
            Some(&has_da),
        );
        t.pull(
            "node statement: public",
            [vec![Expr::constant(shared.public)], output[..4].to_vec()].concat(),
        );
        // The children's rows are a chain from this row to the row past the last, which hands on the node's kind's
        // IV.
        let nothing: [Expr; 4] = std::array::from_fn(|_| Expr::zero());
        t.push(
            "node statement: the first child",
            Self::link(bus, Expr::one(), Expr::one(), &iv, &nothing),
        );
        t.pull(
            "node statement: past the last child",
            Self::link(bus, count.clone(), Expr::one(), &iv, &digest_end),
        );
        let constant = |value: u64| Expr::constant(K(value));
        // The batch of the children's claims on the table of kinds. Its two challenges come from the digest the
        // chain ends on, of the challenges of the children of the node's kind: each of those is drawn after the
        // child's point and evaluations, and under the claim the child states.
        let batch_requests: Vec<u64> = (0..=variables).map(|_| requests.take()).collect();
        let state: [Expr; STATE_LANES] = t.committed_array("batch state");
        let seeded: Vec<Expr> = (batch_seed().iter().map(|&l| constant(l)))
            .chain(digest_end.iter().cloned())
            .collect();
        keccak_call(
            &mut t,
            &shared.keccak,
            "node statement: batch",
            &Expr::constant(gpow(batch_requests[0])),
            &one_block_expr(&seeded),
            &CallOutput::Full(Box::new(state.clone())),
            None,
        );
        let mu = Ext(state[0].clone(), state[1].clone());
        let lambda = Ext(state[2].clone(), state[3].clone());
        // The chain's other tuple: the two challenges, the power of `mu` the next claim takes, and the claims' sum
        // and their weight at the node's point so far.
        let (zero, one) = (Ext::zero().coords(), Ext::base(&Expr::one()).coords());
        t.push(
            "node statement: batch from nothing",
            Self::side(bus, Expr::one(), &mu, &lambda, [one, zero.clone(), zero]),
        );
        t.pull(
            "node statement: the batch",
            Self::side(
                bus,
                count.clone(),
                &mu,
                &lambda,
                [power_end.coords(), target.coords(), weight.coords()],
            ),
        );
        // The sumcheck of the table of kinds times the claims' weights, from the claims' sum: a round's message is
        // of degree two, its linear coefficient the claim's, and its challenge the first lanes of the state past
        // its two other coefficients. The challenges are the node's point, which its children's rows read.
        let mut rounds: Vec<BatchRound> = Vec::with_capacity(variables);
        let (mut before, mut claim) = (state.clone(), target.clone());
        for i in 0..variables {
            let low = Ext::committed(&mut t, &format!("batch low {i}"));
            let high = Ext::committed(&mut t, &format!("batch high {i}"));
            let absorbed = [low.coords(), high.coords()].concat();
            let input: [Expr; STATE_LANES] = std::array::from_fn(|l| match absorbed.get(l) {
                Some(lane) => &before[l] + lane,
                None => before[l].clone(),
            });
            let next: [Expr; STATE_LANES] = t.committed_array(&format!("batch state {i}"));
            keccak_call(
                &mut t,
                &shared.keccak,
                &format!("node statement: batch round {i}"),
                &Expr::constant(gpow(batch_requests[1 + i])),
                &input,
                &CallOutput::Full(Box::new(next.clone())),
                None,
            );
            let challenge = Ext(next[0].clone(), next[1].clone());
            let partial = define(
                &mut t,
                &format!("batch partial {i}"),
                &claim.plus(&high).plus(&high.times(&challenge)),
            );
            let after = define(
                &mut t,
                &format!("batch claim {i}"),
                &low.plus(&challenge.times(&partial)),
            );
            let reads = t.committed(format!("batch point reads {i}"));
            let at = Expr::constant(gpow(OWN_POINT + i as u64));
            t.push(
                format!("node statement: point {i}"),
                Relay::at(bus, &at, Expr::one(), &challenge),
            );
            t.pull(
                format!("node statement: point {i} back"),
                Relay::at(bus, &at, reads.clone(), &challenge),
            );
            rounds.push(BatchRound {
                low,
                high,
                state: next.clone(),
                partial,
                claim: after.clone(),
                reads,
            });
            (before, claim) = (next, after);
        }
        // The sumcheck ends on the table's value at the node's point times the claims' weight there: that value is
        // the claim the node states.
        assert_eq(&mut t, &value.times(&weight), &claim);
        // What the statement leads with: the digest of the IV and of the claim on the table of kinds.
        let tag_message: Vec<Expr> = (node_seed().iter().map(|&l| constant(l)))
            .chain(iv.iter().cloned())
            .chain(value.coords())
            .chain(rounds.iter().flat_map(|round| round.state[..2].to_vec()))
            .collect();
        let tag_requests: Vec<u64> = (0..tag_blocks(tag_message.len()).0).map(|_| requests.take()).collect();
        let tag_ids: Vec<Expr> = (tag_requests.iter())
            .map(|&request| Expr::constant(gpow(request)))
            .collect();
        let tag = Tag::build(
            &mut t,
            shared,
            "node statement: digest",
            &tag_ids,
            &tag_message,
            &Expr::one(),
        );
        for i in 0..4 {
            let (scheme, caller) = (constant(i as u64 % 2), constant(i as u64 / 2));
            t.push(
                format!("node statement: list {i}"),
                lists.start_at(&entries[i], &caller, counts[i].clone(), scheme.clone(), Expr::one()),
            );
            t.pull(
                format!("node statement: list {i}'s end"),
                lists.end_of(&caller, scheme, Expr::one(), list_requests[i].clone()),
            );
        }
        for (scheme, digest) in digests.iter().enumerate() {
            verifier::circuit::keccak_outputs(
                &mut t,
                &shared.keccak,
                &format!("node statement: list {scheme}'s digest"),
                &list_requests[scheme],
                &CallOutput::Wide(Box::new(digest.clone())),
                None,
            );
        }
        for (scheme, lanes) in others.iter().enumerate() {
            keccak_output_part(
                &mut t,
                &shared.keccak,
                &format!("node statement: the other list {scheme}'s last call"),
                &list_requests[2 + scheme],
                0,
                lanes,
                None,
            );
        }
        let message: Vec<Expr> = (tag.digest[..4].iter().cloned())
            .chain(digests.iter().flat_map(|digest| digest[..4].to_vec()))
            .chain(da.iter().cloned())
            .collect();
        keccak_call(
            &mut t,
            &shared.keccak,
            "node statement",
            &Expr::constant(gpow(request)),
            &one_block_expr(&message),
            &CallOutput::Wide(Box::new(output.clone())),
            None,
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            request,
            count,
            entries,
            counts,
            requests: list_requests,
            digests,
            output,
            others,
            da,
            has_da,
            iv,
            value,
            tag,
            tag_requests,
            digest_end,
            power_end,
            target,
            weight,
            batch_requests,
            state,
            rounds,
        }
    }

    /// The chain's tuple before the child of identifier `id`: the `act` a child's row takes, the node's kind's
    /// IV, and the digest of the challenges of the children of the node's kind before it.
    fn link(bus: &Bus, id: Expr, act: Expr, iv: &[Expr; 4], digest: &[Expr; 4]) -> Vec<Expr> {
        [vec![Expr::constant(bus.child), id, act], iv.to_vec(), digest.to_vec()].concat()
    }

    /// The chain's other tuple before the child of identifier `id`: the batch's two challenges, then the power of
    /// `mu` the next claim takes, the claims' sum and their weight at the node's point.
    fn side(bus: &Bus, id: Expr, mu: &Ext, lambda: &Ext, sums: [[Expr; 2]; 3]) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.child_side), id],
            mu.coords().to_vec(),
            lambda.coords().to_vec(),
            sums.concat(),
        ]
        .concat()
    }

    /// Fill the row for `children` children: the lists of the claims the node states, a scheme each, and of the
    /// others its children state; the DA commitment it states, a child's; the node's kind's IV; and the claim it
    /// states on its table of kinds, a point and the value there. Returns the node's public input.
    fn fill(
        &self,
        trace: &mut Trace,
        lists: &ClaimList,
        children: usize,
        [stated, others]: [&[Vec<[u64; CLAIM_LANES]>; 2]; 2],
        da: Option<[u8; 32]>,
        iv: [u64; 4],
        (batched, relay): (&Batched, &Relay),
    ) -> [u8; 32] {
        let (point, value) = (&batched.point[..], batched.value);
        let mut row = trace.row(self.table);
        let da_digest = verifier::Digest(verifier::da::digest(da)).words();
        row.set(&self.has_da, u64::from(da.is_some()));
        for (column, &lane) in self.da.iter().zip(&da_digest) {
            row.set(column, lane);
        }
        row.set(&self.count, gpow(children as u64).0);
        for (column, word) in self.iv.iter().zip(iv) {
            row.set(column, word);
        }
        row.set_ext(&self.value, value);
        // The batch: the digest the chain ends on, the state its challenges come from, and the sumcheck's rounds.
        let digest_end = batched.digests[children];
        for (column, word) in self.digest_end.iter().zip(digest_end) {
            row.set(column, word);
        }
        row.set_ext(&self.target, batched.target);
        row.set_ext(&self.weight, batched.weight);
        let power_end = (0..2 * batched.owns).fold(E::ONE, |power, _| power * batched.mu);
        row.set_ext(&self.power_end, power_end);
        let seeded: Vec<u64> = batch_seed().into_iter().chain(digest_end).collect();
        let mut state = trace.call(gpow(self.batch_requests[0]).0, one_block_lanes(&seeded), true, true);
        for (column, &lane) in self.state.iter().zip(&state) {
            row.set(column, lane);
        }
        assert_eq!(
            (E::new(state[0], state[1]), E::new(state[2], state[3])),
            (batched.mu, batched.lambda),
            "the batch's challenges"
        );
        let mut claim = batched.target;
        for (i, (round, &(low, high))) in self.rounds.iter().zip(&batched.messages).enumerate() {
            row.set_ext(&round.low, low);
            row.set_ext(&round.high, high);
            for (lane, word) in state.iter_mut().zip([low.c0, low.c1, high.c0, high.c1]) {
                *lane ^= word;
            }
            state = trace.call(gpow(self.batch_requests[1 + i]).0, state, true, true);
            for (column, &lane) in round.state.iter().zip(&state) {
                row.set(column, lane);
            }
            let challenge = E::new(state[0], state[1]);
            assert_eq!(challenge, point[i], "the batch's point");
            let partial = claim + high + high * challenge;
            claim = low + challenge * partial;
            row.set_ext(&round.partial, partial);
            row.set_ext(&round.claim, claim);
            row.set(&round.reads, relay.left(i));
        }
        assert_eq!(value * batched.weight, claim, "the batch's last check");
        let tag_requests: Vec<u64> = self.tag_requests.iter().map(|&request| gpow(request).0).collect();
        let tag = (self.tag).fill(trace, &mut row, &tag_requests, &tag_message(iv, point, value));
        let mut message: Vec<u64> = tag.to_vec();
        for (i, claims) in stated.iter().chain(others).enumerate() {
            let first = trace.len(lists.table);
            let mut rows = TraceRows {
                trace: &mut *trace,
                table: lists.table,
            };
            let cover = Some((i as u64 % 2, true));
            let (_, request) = lists.fill_list(&mut rows, first, claims, i as u64 / 2, cover, i < 2);
            row.set(&self.entries[i], gpow(first as u64).0);
            row.set(&self.counts[i], gpow(claims.len() as u64).0);
            row.set(&self.requests[i], request);
            let out = trace.keccak.last().expect("the list's last call").output;
            if i < 2 {
                for (column, &lane) in self.digests[i].iter().zip(&out[..16]) {
                    row.set(column, lane);
                }
                message.extend(&out[..4]);
            } else {
                for (column, &lane) in self.others[i - 2].iter().zip(&out[..2]) {
                    row.set(column, lane);
                }
            }
        }
        message.extend(da_digest);
        let out = trace.call(gpow(self.request).0, one_block_lanes(&message), true, false);
        for (column, &lane) in self.output.iter().zip(&out[..16]) {
            row.set(column, lane);
        }
        trace.push(self.table, row);
        bytes_of([out[0], out[1], out[2], out[3]])
    }
}

/// Whether a node walks a proof of `circuit`: each of its tables has a row, its Keccak table more calls than one
/// pack, and its stack and bus are as deep as a walk's rows count on. A proof can verify and be none of that: a
/// node's of no child, a signature circuit's of no signature.
fn walked(circuit: &Circuit) -> bool {
    let Ok(layout) = CircuitLayout::new(circuit) else {
        return false;
    };
    circuit.tables.iter().all(|table| table.rows > 0)
        && 1 << layout.keccak.1.log_steps > verifier::keccak::PACK
        && layout.stack_log >= 2
        && bus_depth(circuit) > 3
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::programs::xmss::XmssCircuit;

    /// The node's powers of `g` are the verifier's.
    #[test]
    fn powers_are_the_verifiers() {
        for e in [0, 1, 2, 63, 64, 1 << 32, 0x0123_4567_89ab_cdef, u64::MAX - 1, u64::MAX] {
            assert_eq!(gpow(e), verifier::circuit::gpow(e), "g^{e}");
        }
    }

    /// A node's proof of no child states nothing and verifies. No node takes it, alone or beside a leaf: a walk of
    /// it would find tables of no rows.
    #[test]
    fn a_proof_of_no_child_is_no_child() {
        let node = Node::new(&[&XmssCircuit::kind()]);
        let Ok(empty) = node.instance_over(&[], None, None) else {
            panic!("no child to refuse");
        };
        let (proof, _) = crate::prove_kind(
            node.kind.iv(),
            &empty.params,
            &empty.circuit,
            &empty.witness,
            &empty.public,
            1,
        )
        .expect("the node proves");
        let deferred = (&empty.deferred.0[..], empty.deferred.1);
        assert!(
            node.verify([&[], &[]], None, deferred, &proof).is_ok(),
            "it states nothing"
        );
        let child = ChildProof {
            kind: &node.kind,
            iv: node.kind.iv(),
            public_input: empty.public,
            proof: &proof,
            claims: [&[], &[]],
            deferred: Some(deferred),
            da: None,
        };
        assert!(!node.takes(&child));
        assert_eq!(node.try_instance_stating(&[child], None, None).err(), Some(0));
    }

    /// A walk that adds something else than its shape's did: the children are walked again, one after another.
    #[test]
    fn a_walk_off_its_shape_is_walked_again() {
        let signers = aggregation::signers_cache::get_signers::<lean_vm_core::StableProver>(2)[..2].to_vec();
        let xmss = XmssCircuit::new(2);
        let (witness, public) = xmss.witness(&signers);
        let iv = xmss.kind.iv();
        let (proof, _) = crate::prove_kind(iv, &[2], &xmss.circuit, &witness, &public, 2).expect("the leaf proves");
        let claims = XmssCircuit::claims(&signers);
        let child = ChildProof {
            kind: &xmss.kind,
            iv,
            public_input: public,
            proof: &proof,
            claims: [&claims, &[]],
            deferred: None,
            da: None,
        };
        let node = Node::new(&[&xmss.kind]);
        // A node that has seen no shape walks children of two shapes side by side all the same, each shape sized
        // first, and keeps the walks: what a walk adds is the same wherever it starts.
        let one = XmssCircuit::new(1);
        let (witness, other_public) = one.witness(&signers[..1]);
        let (other_proof, _) =
            crate::prove_kind(iv, &[1], &one.circuit, &witness, &other_public, 2).expect("the leaf proves");
        let other = ChildProof {
            public_input: other_public,
            proof: &other_proof,
            claims: [&claims[..1], &[]],
            ..child
        };
        for children in [[child, other], [other, child]] {
            node.forget();
            assert!(
                node.walks(&children, &natives_of(&children), true).is_some(),
                "walks side by side, of shapes sized first"
            );
        }
        node.forget();
        let first = node.instance(&[child, child]);
        // What the node remembers of the shape, made wrong: the walks side by side start at the wrong rows.
        for added in node.shapes.lock().expect("the shapes").values_mut() {
            let mut wrong = (**added).clone();
            wrong.rows[node.child.table] += 1;
            *added = std::sync::Arc::new(wrong);
        }
        assert!(
            node.walks(&[child, child], &natives_of(&[child, child]), true)
                .is_none(),
            "walks side by side from the wrong rows"
        );
        let again = node.instance(&[child, child]);
        assert_eq!((again.public, &again.params), (first.public, &first.params));
        crate::check(&again.circuit, &again.witness, &again.public).expect("walked again, one after another");
    }

    /// The native verifier on each child.
    fn natives_of(children: &[ChildProof]) -> Vec<Native> {
        (children.iter())
            .map(|child| {
                read_kind(child.kind, child.iv, &child.public_input, child.proof).expect("the child's proof verifies")
            })
            .collect()
    }
}
