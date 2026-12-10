//! What the programs share: lanes of hash inputs, request identifiers, the claim list's sponge and the statement.
//!
//! A program's public input is its statement, the leanVM aggregate's shape without the deferred bytecode claim.
//! It is the Keccak-256 of a domain seed, the leanXMSS claim list's digest, the leanSPHINCS one's and the DA digest, 32
//! bytes each.
//! A claim list's digest is the Keccak-256 of its claims, 64 bytes each, as the leanVM guest hashes it.

use keccak256::{RATE, STATE_LANES};
use verifier::K;
use verifier::circuit::{
    CallOutput, Channels, Count, Direction, Expr, KeccakChannels, Recipe, Scalar, TableBuilder, TableKind, gpow,
    keccak_call, single_column,
};

use crate::witness::{CircuitWitness, TableWitness};

/// Keccak-256's first padding byte, in the low byte of its lane.
pub const PAD_FIRST: u64 = 0x01;
/// Keccak-256's last padding byte, the high byte of the rate's last lane.
pub const PAD_LAST: u64 = 0x80 << 56;
/// Lanes of the rate.
pub const RATE_LANES: usize = RATE / 8;

/// The 64-bit little-endian lanes of `bytes`, zero past them.
pub fn lanes<const N: usize>(bytes: &[u8]) -> [u64; N] {
    std::array::from_fn(|l| {
        let mut word = [0u8; 8];
        for (i, slot) in word.iter_mut().enumerate() {
            *slot = bytes.get(8 * l + i).copied().unwrap_or(0);
        }
        u64::from_le_bytes(word)
    })
}

/// The 32 bytes of four lanes.
pub fn bytes_of(lanes: [u64; 4]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (chunk, lane) in out.as_chunks_mut::<8>().0.iter_mut().zip(lanes) {
        *chunk = lane.to_le_bytes();
    }
    out
}

/// A Keccak-256 input that fits one block: `message` lanes, then the padding at byte `8 * message.len()`.
pub fn one_block<T: Clone>(message: &[T], constant: impl Fn(u64) -> T) -> [T; STATE_LANES] {
    assert!(message.len() < RATE_LANES, "a one-block message");
    let pad = |l: usize| {
        let first = if l == message.len() { PAD_FIRST } else { 0 };
        let last = if l == RATE_LANES - 1 { PAD_LAST } else { 0 };
        first | last
    };
    std::array::from_fn(|l| match message.get(l) {
        Some(lane) => lane.clone(),
        None => constant(pad(l)),
    })
}

/// A one-block input of polynomials.
pub fn one_block_expr(message: &[Expr]) -> [Expr; STATE_LANES] {
    one_block(message, |c| Expr::constant(K(c)))
}

/// A one-block input of values.
pub fn one_block_lanes(message: &[u64]) -> [u64; STATE_LANES] {
    one_block(message, |c| c)
}

/// Disjoint ranges of request identifiers: every call of a circuit is `g^e` for an `e` no other call shares.
/// A range is `2^REQUEST_RANGE_LOG` exponents, more than a table's rows times the calls a row makes, and where it
/// starts depends on no size: the ranges are those of a circuit's kind, the same for every instance.
/// The first range starts past 0, so every range's `e - 1` is an exponent too.
#[derive(Debug)]
pub struct Requests {
    next: u64,
}

/// The log of the exponents a range of request identifiers holds.
pub const REQUEST_RANGE_LOG: usize = 44;

const _: () = assert!(verifier::MAX_TABLE_LOG + 8 <= REQUEST_RANGE_LOG);

impl Default for Requests {
    fn default() -> Self {
        Self { next: 1 }
    }
}

impl Requests {
    /// The first exponent of a fresh range.
    pub fn take(&mut self) -> u64 {
        let base = self.next << REQUEST_RANGE_LOG;
        self.next += 1;
        assert!(self.next < 1 << (63 - REQUEST_RANGE_LOG), "ranges within the exponents");
        base
    }
}

/// `g^(base + stride z)`, the identifier of row `z`'s call among `stride` a row, as a structure column.
pub fn row_ids(base: u64, stride: u64) -> Recipe {
    Recipe::gpow_rows(base, stride)
}

/// The indicator of the rows other than row 0.
pub fn not_first() -> Recipe {
    Recipe::constant(K(1)) + Recipe::at(Count::Const(0))
}

/// The channels the programs share.
#[derive(Clone, Copy, Debug)]
pub struct SharedChannels {
    /// The public tuple's channel.
    pub public: K,
    /// The Keccak component's channels.
    pub keccak: KeccakChannels,
}

impl SharedChannels {
    /// Fresh channels.
    pub fn new(channels: &mut Channels) -> Self {
        Self {
            public: channels.fresh(),
            keccak: KeccakChannels::new(channels),
        }
    }
}

/// The claim list's sponge, a loop table: a row a Keccak-256 block of a list's `64 n` bytes, the list's length a
/// count its rows keep, so that one table holds lists of every length.
///
/// A row holds its block's 17 lanes, the 7 lanes after them (a claim may run into the next block) and the state
/// entering the block. A claim is 8 lanes, so the claims start at lane `(8 - b) mod 8` of block `b`, the row's class,
/// and every 8 lanes after: three in a row of class 0, two in another. The rows carry the class, the claims left and
/// the index of the next claim. A row hands out every claim that starts in it while claims are left. The row that
/// leaves a place unused ends the list: the padding starts where its last claim ends, and it returns its call's
/// request, whose output holds the list's digest.
///
/// A leaf's list hands each claim out by its index, for the signature of that index to take. A node's lists hand
/// theirs out by their scheme alone, and a list either puts its claims on the channel or takes them off: the lists
/// that take are the ones the node states and the ones of the claims its children state beside those, and what they
/// take is what its children's lists put.
#[derive(Clone, Debug)]
pub struct ClaimList {
    /// The number of claims, of a leaf's one list.
    pub claims: Count,
    /// The number of Keccak-256 blocks, and rows.
    pub blocks: Count,
    /// The request identifier exponent of row 0's call, row `b`'s the `b`-th after it.
    pub requests: u64,
    /// The sponge's table.
    pub table: usize,
    /// The channels a list starts on and returns on.
    wire: K,
    back: K,
    message: [Expr; RATE_LANES],
    next: [Expr; 7],
    state: [Expr; STATE_LANES],
    act: Expr,
    ret: Expr,
    starts: Expr,
    chained: Expr,
    cont: Expr,
    stop: Expr,
    classes: [Expr; CLASSES],
    emits: [Expr; 3],
    left: Expr,
    left_next: Expr,
    index: Expr,
    index_next: Expr,
    ends: [Expr; RATE_LANES],
    slots: [[Expr; CLAIM_LANES]; 2],
    cover: Option<Cover>,
}

/// What a node's lists hold past a leaf's: the list's scheme, whether it takes its claims off the channel, and for
/// each place a row hands a claim out from, whether the claim is taken and whether it is put.
#[derive(Clone, Debug)]
struct Cover {
    scheme: Expr,
    pulls: Expr,
    taken: [Expr; 3],
    put: [Expr; 3],
}

/// What a list's rows do with its claims.
#[derive(Clone, Copy, Debug)]
enum Claims {
    /// Put each on the channel by its index.
    Indexed(K),
    /// Put each on the channel by the list's scheme, or take it off, as the list's state says.
    Covered(K),
}

/// Where a list's rows are filled: a table's cells, and the calls the rows make.
pub trait ListRows {
    /// Set `column` of row `row`.
    fn set(&mut self, row: usize, column: &Expr, value: u64);
    /// Record a call and return its output.
    fn call(&mut self, req: u64, input: [u64; STATE_LANES], wide: bool, full: bool) -> [u64; STATE_LANES];
}

/// A table of a circuit's witness, as a list's rows.
struct WitnessRows<'a> {
    witness: &'a mut CircuitWitness,
    table: usize,
}

impl ListRows for WitnessRows<'_> {
    fn set(&mut self, row: usize, column: &Expr, value: u64) {
        self.witness.tables[self.table].set(row, column, value);
    }

    fn call(&mut self, req: u64, input: [u64; STATE_LANES], wide: bool, full: bool) -> [u64; STATE_LANES] {
        self.witness.keccak(req, input, wide, full)
    }
}

/// Lanes a claim takes: the public key, then the message.
pub const CLAIM_LANES: usize = 8;
/// The classes of a block: where its first claim starts, a lane less a block.
const CLASSES: usize = 8;

const _: () = assert!(RATE_LANES % CLAIM_LANES == 1 && CLASSES == CLAIM_LANES);

/// The lane a block of `class` has its first claim start at.
const fn first_claim(class: usize) -> usize {
    (CLASSES - class) % CLASSES
}

impl ClaimList {
    /// The Keccak-256 blocks of a list of `claims` claims.
    pub fn blocks_of(claims: u64) -> u64 {
        8 * CLAIM_LANES as u64 * claims / RATE as u64 + 1
    }

    /// A leaf's sponge over its `claims` claims: its table, appended to `tables`. A claim goes on `claim_channel`
    /// by its index.
    /// The table is one of a kind: only its rows read the number of claims.
    pub fn build(
        tables: &mut Vec<TableKind>,
        shared: &SharedChannels,
        channels: &mut Channels,
        claim_channel: K,
        requests: &mut Requests,
        claims: &Count,
    ) -> Self {
        let stream = claims.clone() * CLAIM_LANES as u64;
        let blocks = (stream * 8) / RATE as u64 + 1;
        let mut list = Self::table(
            tables,
            shared,
            channels,
            requests,
            "claim list",
            blocks,
            Claims::Indexed(claim_channel),
        );
        list.claims = claims.clone();
        list
    }

    /// A node's lists, of `rows` rows in all: their table, appended to `tables`. A list puts its claims on
    /// `cover_channel` by its scheme, or takes them off.
    pub fn build_covered(
        tables: &mut Vec<TableKind>,
        shared: &SharedChannels,
        channels: &mut Channels,
        cover_channel: K,
        requests: &mut Requests,
        rows: Count,
    ) -> Self {
        Self::table(
            tables,
            shared,
            channels,
            requests,
            "node claim lists",
            rows,
            Claims::Covered(cover_channel),
        )
    }

    #[allow(clippy::too_many_lines)]
    fn table(
        tables: &mut Vec<TableKind>,
        shared: &SharedChannels,
        channels: &mut Channels,
        requests: &mut Requests,
        name: &str,
        blocks: Count,
        claims: Claims,
    ) -> Self {
        let base = requests.take();
        let [wire, back, lanes_wire] = std::array::from_fn(|_| channels.fresh());
        let mut t = TableBuilder::new(name, blocks.clone());
        let message: [Expr; RATE_LANES] = t.committed_array("m");
        let next: [Expr; 7] = t.committed_array("next");
        let state: [Expr; STATE_LANES] = t.committed_array("state");
        let [act, ret, left, left_next, index, index_next] =
            ["act", "ret", "left", "left'", "index", "index'"].map(|name| t.committed(name));
        let [starts, chained, cont, stop] = ["starts", "chained", "cont", "stop"].map(|name| t.boolean(name));
        let classes: [Expr; CLASSES] = std::array::from_fn(|c| t.boolean(format!("class {c}")));
        let emits: [Expr; 3] = std::array::from_fn(|k| t.boolean(format!("emit {k}")));
        let sum = |terms: &[Expr]| terms.iter().fold(Expr::zero(), |sum, term| &sum + term);

        // A row has one class, and is its list's first or follows another; it goes on unless it stops.
        t.constrain(&(&sum(&classes) + &act));
        t.constrain(&(&(&chained + &starts) + &act));
        t.constrain(&(&(&cont + &stop) + &act));
        // The claims a row hands out are its first places, and the third place is class 0's alone.
        t.constrain(&(&emits[1] * &(&act + &emits[0])));
        t.constrain(&(&emits[2] * &(&act + &emits[1])));
        t.constrain(&(&emits[2] * &(&act + &classes[0])));
        // It stops when it leaves a place unused: the second, or class 0's third.
        let unused = &(&(&act + &emits[1]) + &(&emits[1] * &classes[0])) + &emits[2];
        t.constrain(&(&unused + &stop));
        // The claims left go down by those handed out, the next claim's index up: `g` to the number of a row's
        // first places is linear in them.
        let step = |g: K| {
            let power = |e: u64| (0..e).fold(K(1), |power, _| power * g);
            (0..3).fold(act.clone(), |sum, k| {
                &sum + &(&emits[k] * (power(k as u64 + 1) + power(k as u64)))
            })
        };
        t.constrain(&(&(&left * &step(gpow(u64::MAX - 1))) + &left_next));
        t.constrain(&(&(&index * &step(gpow(1))) + &index_next));
        // A row stops only with no claim left: so it hands out every claim it can, and the list ends where its
        // claims do.
        t.constrain(&(&stop * &(&left_next + &act)));
        // A list's first block starts from the zero state, and no lane comes after its last.
        for lane in &state {
            t.constrain(&(&starts * lane));
        }
        for lane in &next {
            t.constrain(&(&stop * lane));
        }

        // Where the claims of a stopping row end, the lanes its block has before its first claim and those of the
        // claims it hands out: a product of its class and of how many it hands out, which is zero on a row that
        // goes on. The padding starts there: the first padding byte, nothing after it, and the last padding byte
        // in the block's last lane.
        let ends: [Expr; RATE_LANES] = std::array::from_fn(|l| t.committed(format!("ends at {l}")));
        for (l, end) in ends.iter().enumerate() {
            let (class, handed) = match l / CLAIM_LANES {
                0 => ((CLASSES - l) % CLASSES, &act + &emits[0]),
                1 => ((2 * CLASSES - l) % CLASSES, &emits[0] + &emits[1]),
                _ => (0, &emits[1] + &emits[2]),
            };
            assert_eq!(first_claim(class) + CLAIM_LANES * (l / CLAIM_LANES), l, "lane {l}");
            t.constrain(&(&(&classes[class] * &handed) + end));
        }
        for (l, lane) in message.iter().enumerate() {
            let past = sum(&ends[..=l]);
            let last = if l == RATE_LANES - 1 { PAD_LAST } else { 0 };
            t.constrain(&(&(&past * &(lane.clone() + K(last))) + &(&ends[l] * K(PAD_FIRST))));
        }
        // A node's list has a scheme, and puts its claims or takes them: a place's claim is one or the other.
        let cover = match claims {
            Claims::Indexed(_) => None,
            Claims::Covered(_) => {
                let scheme = t.committed("scheme");
                let pulls = t.boolean("pulls");
                let taken: [Expr; 3] = std::array::from_fn(|k| t.boolean(format!("claim {k} taken")));
                let put: [Expr; 3] = std::array::from_fn(|k| t.boolean(format!("claim {k} put")));
                for k in 0..3 {
                    t.constrain(&(&(&emits[k] * &pulls) + &taken[k]));
                    t.constrain(&(&(&emits[k] + &taken[k]) + &put[k]));
                }
                Some(Cover {
                    scheme,
                    pulls,
                    taken,
                    put,
                })
            }
        };

        // The rows of a list: the state a row takes from the row before, or from who starts the list.
        let ids = t.structure("id", row_ids(0, 1));
        let next_ids = t.structure("next id", row_ids(1, 1));
        let class_word = |shift: usize| {
            (classes.iter().enumerate()).fold(Expr::zero(), |word, (c, class)| {
                &word + &(class * K(1 << ((c + shift) % CLASSES)))
            })
        };
        let c = Expr::constant;
        let kept: Vec<Expr> = (cover.iter())
            .flat_map(|cover| [cover.scheme.clone(), cover.pulls.clone()])
            .collect();
        let state_tuple = |id: &Expr, starts: Expr, class: Expr, left: &Expr, index: &Expr| {
            [
                vec![
                    c(wire),
                    id.clone(),
                    ret.clone(),
                    act.clone(),
                    starts,
                    class,
                    left.clone(),
                    index.clone(),
                ],
                kept.clone(),
            ]
            .concat()
        };
        t.pull(
            "claim list: state",
            state_tuple(&ids, starts.clone(), class_word(0), &left, &index),
        );
        t.flush(
            Direction::Push,
            "claim list: next state".into(),
            state_tuple(&next_ids, Expr::zero(), class_word(1), &left_next, &index_next),
            Some(&cont),
        );
        // The seven lanes after a block are the next block's first seven.
        let wire_tuple = |id: &Expr, lanes: &[Expr]| [vec![c(lanes_wire), id.clone()], lanes.to_vec()].concat();
        t.flush(
            Direction::Push,
            "claim list: next lanes".into(),
            wire_tuple(&next_ids, &next),
            Some(&cont),
        );
        t.flush(
            Direction::Pull,
            "claim list: first lanes".into(),
            wire_tuple(&ids, &message[..7]),
            Some(&chained),
        );

        // The sponge: block b's call absorbs its lanes into the state the previous call left.
        let req = t.structure("req", row_ids(base, 1));
        let prev_req = t.structure("previous req", row_ids(base - 1, 1));
        let input: [Expr; STATE_LANES] = std::array::from_fn(|l| match message.get(l) {
            Some(m) => &state[l] + m,
            None => state[l].clone(),
        });
        verifier::circuit::keccak_inputs(&mut t, &shared.keccak, "claim list: block", &req, &input, None);
        let full = CallOutput::Full(Box::new(state.clone()));
        verifier::circuit::keccak_outputs(
            &mut t,
            &shared.keccak,
            "claim list: state",
            &prev_req,
            &full,
            Some(&chained),
        );

        // The claims: the first two places start where the row's class says, the third at lane 16.
        let extended: Vec<Expr> = message.iter().chain(&next).cloned().collect();
        let slots: [[Expr; CLAIM_LANES]; 2] = std::array::from_fn(|k| {
            std::array::from_fn(|j| {
                let lane = t.committed(format!("claim {k} lane {j}"));
                let placed = (classes.iter().enumerate()).fold(Expr::zero(), |sum, (class, is)| {
                    &sum + &(is * &extended[first_claim(class) + CLAIM_LANES * k + j])
                });
                t.constrain(&(&placed + &lane));
                lane
            })
        });
        for (k, emit) in emits.iter().enumerate() {
            let lanes = match slots.get(k) {
                Some(slot) => slot.to_vec(),
                None => extended[2 * CLAIM_LANES..].to_vec(),
            };
            match (claims, &cover) {
                (Claims::Covered(channel), Some(cover)) => {
                    let tuple = [vec![c(channel), cover.scheme.clone()], lanes].concat();
                    t.flush(
                        Direction::Push,
                        format!("claim {k} put"),
                        tuple.clone(),
                        Some(&cover.put[k]),
                    );
                    t.flush(
                        Direction::Pull,
                        format!("claim {k} taken"),
                        tuple,
                        Some(&cover.taken[k]),
                    );
                }
                (Claims::Indexed(channel), _) => {
                    let key = &index * gpow(k as u64);
                    t.flush(
                        Direction::Push,
                        format!("claim {k}"),
                        [vec![c(channel), key], lanes].concat(),
                        Some(emit),
                    );
                }
                (Claims::Covered(_), None) => unreachable!("a covered list's cells"),
            }
        }
        // The list's end: the request of its last call, to who started it.
        t.flush(
            Direction::Push,
            "claim list: end".into(),
            [vec![c(back), ret.clone()], kept, vec![req]].concat(),
            Some(&stop),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            claims: Count::Const(0),
            blocks,
            requests: base,
            table,
            wire,
            back,
            message,
            next,
            state,
            act,
            ret,
            starts,
            chained,
            cont,
            stop,
            classes,
            emits,
            left,
            left_next,
            index,
            index_next,
            ends,
            slots,
            cover,
        }
    }

    /// The request identifier of the last block's call, whose first four output lanes are the list's digest.
    pub fn final_request(&self) -> Count {
        self.blocks.clone() + (self.requests - 1)
    }

    /// The tuple that starts a leaf's list of `count` claims, a power of `g`, at the table's first row.
    fn start(&self, count: Expr) -> Vec<Expr> {
        vec![
            Expr::constant(self.wire),
            Expr::one(),
            Expr::zero(),
            Expr::one(),
            Expr::one(),
            Expr::one(),
            count,
            Expr::one(),
        ]
    }

    /// The tuple a leaf's list returns: its last call's request.
    fn end(&self, req: Expr) -> Vec<Expr> {
        vec![Expr::constant(self.back), Expr::zero(), req]
    }

    /// The tuple that starts one of a node's lists at row `entry` for the caller `ret`: `count` claims, a power
    /// of `g`, of `scheme`, which the list takes off the channel if `pulls`, and puts there otherwise.
    pub fn start_at(&self, entry: &Expr, ret: &Expr, count: Expr, scheme: Expr, pulls: Expr) -> Vec<Expr> {
        vec![
            Expr::constant(self.wire),
            entry.clone(),
            ret.clone(),
            Expr::one(),
            Expr::one(),
            Expr::one(),
            count,
            Expr::one(),
            scheme,
            pulls,
        ]
    }

    /// The tuple one of a node's lists returns to the caller `ret`: its last call's request.
    pub fn end_of(&self, ret: &Expr, scheme: Expr, pulls: Expr, req: Expr) -> Vec<Expr> {
        vec![Expr::constant(self.back), ret.clone(), scheme, pulls, req]
    }

    /// Fill a leaf's sponge from the claims' lanes and record its calls.
    /// Returns the digest's lanes.
    pub fn fill(&self, witness: &mut CircuitWitness, claims: &[[u64; CLAIM_LANES]]) -> [u64; 4] {
        let mut rows = WitnessRows {
            witness,
            table: self.table,
        };
        self.fill_list(&mut rows, 0, claims, 0, None, true).0
    }

    /// Fill a list's rows, from row `first` on, from the claims' lanes, and record its calls: the list returns to
    /// `ret`; a node's list has a scheme and takes its claims or puts them, as `cover` says; and `read` says whether
    /// its digest is read off its last call.
    /// Returns the digest's lanes, and the request of the list's last call.
    pub fn fill_list(
        &self,
        rows: &mut dyn ListRows,
        first: usize,
        claims: &[[u64; CLAIM_LANES]],
        ret: u64,
        cover: Option<(u64, bool)>,
        read: bool,
    ) -> ([u64; 4], u64) {
        assert_eq!(cover.is_some(), self.cover.is_some(), "a node's list in a node's table");
        let mut bytes: Vec<u8> = claims.iter().flatten().flat_map(|l| l.to_le_bytes()).collect();
        let digest = keccak256::hash(&bytes);
        let n = bytes.len();
        let blocks = Self::blocks_of(claims.len() as u64) as usize;
        bytes.resize(blocks * RATE + 7 * 8, 0);
        bytes[n] ^= PAD_FIRST as u8;
        bytes[blocks * RATE - 1] ^= 0x80;
        // The lanes past the last block are zero.
        bytes[blocks * RATE..].fill(0);
        let mut state = [0u64; STATE_LANES];
        let mut handed = 0;
        let mut last_req = 0;
        for b in 0..blocks {
            let row = first + b;
            let block: [u64; RATE_LANES] = lanes(&bytes[b * RATE..]);
            let next: [u64; 7] = lanes(&bytes[(b + 1) * RATE..]);
            let extended: Vec<u64> = block.iter().chain(&next).copied().collect();
            let class = b % CLASSES;
            let start = first_claim(class);
            // The claims that start in the block, while claims are left.
            let places = (RATE_LANES - start).div_ceil(CLAIM_LANES);
            let emitted = places.min(claims.len() - handed);
            let stops = emitted < places;
            for (lane, &v) in self.message.iter().zip(&block) {
                rows.set(row, lane, v);
            }
            for (lane, &v) in self.next.iter().zip(&next) {
                rows.set(row, lane, v);
            }
            for (lane, &v) in self.state.iter().zip(&state) {
                rows.set(row, lane, v);
            }
            rows.set(row, &self.act, 1);
            rows.set(row, &self.ret, ret);
            rows.set(row, &self.starts, u64::from(b == 0));
            rows.set(row, &self.chained, u64::from(b > 0));
            rows.set(row, &self.cont, u64::from(!stops));
            rows.set(row, &self.stop, u64::from(stops));
            rows.set(row, &self.classes[class], 1);
            for emit in &self.emits[..emitted] {
                rows.set(row, emit, 1);
            }
            if let (Some(cells), Some((scheme, pulls))) = (&self.cover, cover) {
                rows.set(row, &cells.scheme, scheme);
                rows.set(row, &cells.pulls, u64::from(pulls));
                let gates = if pulls { &cells.taken } else { &cells.put };
                for gate in &gates[..emitted] {
                    rows.set(row, gate, 1);
                }
            }
            let left = (claims.len() - handed) as u64;
            rows.set(row, &self.left, gpow(left).0);
            rows.set(row, &self.left_next, gpow(left - emitted as u64).0);
            rows.set(row, &self.index, gpow(handed as u64).0);
            rows.set(row, &self.index_next, gpow((handed + emitted) as u64).0);
            if stops {
                rows.set(row, &self.ends[start + CLAIM_LANES * emitted], 1);
            }
            for (k, slot) in self.slots.iter().enumerate() {
                for (j, lane) in slot.iter().enumerate() {
                    rows.set(row, lane, extended[start + CLAIM_LANES * k + j]);
                }
            }
            handed += emitted;
            let mut input = state;
            for (slot, &m) in input.iter_mut().zip(&block) {
                *slot ^= m;
            }
            assert_eq!(stops, b + 1 == blocks, "the list ends on its last block");
            last_req = gpow(self.requests + row as u64).0;
            state = rows.call(last_req, input, read || !stops, !stops);
        }
        assert_eq!(handed, claims.len(), "every claim handed out");
        let out = lanes::<4>(&digest);
        assert_eq!(&state[..4], &out, "the sponge is Keccak-256");
        (out, last_req)
    }
}

/// What a part of the statement is: a constant, or a digest pulled from a call.
#[derive(Clone, Debug)]
pub enum Part {
    Constant([u64; 4]),
    /// The exponent of the request identifier of the call.
    List(Count),
    /// A claim list's digest: the statement starts the list, which returns its last call's request.
    Claims(Box<ClaimList>),
}

/// The statement: one row that pulls the public tuple and the claim lists' digests and hashes them.
#[derive(Clone, Debug)]
pub struct Statement {
    /// The statement's table.
    pub table: usize,
    /// The request identifier exponent of its call.
    pub request: u64,
    parts: [Part; 3],
    pulled: Vec<[Expr; 16]>,
    /// The request a claim list returned, a column a list.
    returned: Vec<Expr>,
    output: [Expr; 16],
}

/// The statement's first 32 bytes: a domain seed.
pub fn statement_seed() -> [u64; 4] {
    lanes(&keccak256::hash(b"leanCircuit statement v1"))
}

/// The digest of the empty claim list.
pub fn empty_list_digest() -> [u64; 4] {
    lanes(&keccak256::hash(&[]))
}

impl Statement {
    /// The statement over the leanXMSS list's digest, the leanSPHINCS list's and the DA digest.
    pub fn build(
        tables: &mut Vec<TableKind>,
        shared: &SharedChannels,
        requests: &mut Requests,
        parts: [Part; 3],
    ) -> Self {
        let request = requests.take();
        let mut t = TableBuilder::new("statement", 1);
        let output: [Expr; 16] = t.committed_array("statement");
        let mut public = vec![Expr::constant(shared.public)];
        public.extend(output[..4].iter().cloned());
        t.pull("statement: public", public);
        let mut pulled = Vec::new();
        let mut returned = Vec::new();
        let mut message: Vec<Expr> = statement_seed().map(|l| Expr::constant(K(l))).to_vec();
        for (p, part) in parts.iter().enumerate() {
            let req = match part {
                Part::Constant(lanes) => {
                    message.extend(lanes.map(|l| Expr::constant(K(l))));
                    continue;
                }
                Part::List(req) => t.structure(format!("list request {p}"), Recipe::scalar(Scalar::Gpow(req.clone()))),
                Part::Claims(list) => {
                    // The list's length is the kind's parameter: the statement starts the list from it, and the
                    // list says which call is its last.
                    let count = Recipe::scalar(Scalar::Gpow(list.claims.clone()));
                    let count = t.structure(format!("list length {p}"), count);
                    let req = t.committed(format!("list request {p}"));
                    t.push("statement: list's start", list.start(count));
                    t.pull("statement: list's end", list.end(req.clone()));
                    returned.push(req.clone());
                    req
                }
            };
            let digest: [Expr; 16] = t.committed_array(&format!("digest {p}"));
            let wide = CallOutput::Wide(Box::new(digest.clone()));
            verifier::circuit::keccak_outputs(&mut t, &shared.keccak, "statement: list", &req, &wide, None);
            message.extend(digest[..4].iter().cloned());
            pulled.push(digest);
        }
        let req = Expr::constant(gpow(request));
        let input = one_block_expr(&message);
        keccak_call(
            &mut t,
            &shared.keccak,
            "statement",
            &req,
            &input,
            &CallOutput::Wide(Box::new(output.clone())),
            None,
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            request,
            parts,
            pulled,
            returned,
            output,
        }
    }

    /// Fill the row from the parts' digests and record the call, in the instance at `params`.
    /// Returns the public input.
    pub fn fill(&self, witness: &mut CircuitWitness, digests: [[u64; 4]; 3], params: &[u64]) -> [u8; 32] {
        let mut message: Vec<u64> = statement_seed().to_vec();
        let mut pulled = self.pulled.iter();
        let mut returned = self.returned.iter();
        for (part, digest) in self.parts.iter().zip(digests) {
            message.extend(digest);
            let req = match part {
                Part::Constant(lanes) => {
                    assert_eq!(*lanes, digest, "a constant part is what it says");
                    continue;
                }
                Part::List(req) => req.clone(),
                Part::Claims(list) => list.final_request(),
            };
            let columns = pulled.next().expect("a column set per list");
            let req = gpow(req.eval(params).expect("the instance's parameters")).0;
            if matches!(part, Part::Claims(_)) {
                let column = returned.next().expect("a column per claim list");
                witness.tables[self.table].set(0, column, req);
            }
            let call = witness
                .keccak
                .iter()
                .find(|c| c.req == req)
                .expect("the list was filled first");
            let out = call.output;
            fill_lanes(&mut witness.tables[self.table], 0, columns, &out[..16]);
        }
        let out = witness.keccak(gpow(self.request).0, one_block_lanes(&message), true, false);
        fill_lanes(&mut witness.tables[self.table], 0, &self.output, &out[..16]);
        bytes_of([out[0], out[1], out[2], out[3]])
    }
}

/// Set `columns` of row `row` to `values`.
pub fn fill_lanes(table: &mut TableWitness, row: usize, columns: &[Expr], values: &[u64]) {
    for (c, &v) in columns.iter().zip(values) {
        table.columns[single_column(c)][row] = v;
    }
}

/// The digest of a claim list, as the circuit's sponge computes it: the Keccak-256 of the claims' bytes.
pub fn list_digest(claims: &[[u64; CLAIM_LANES]]) -> [u64; 4] {
    let bytes: Vec<u8> = claims.iter().flatten().flat_map(|l| l.to_le_bytes()).collect();
    lanes(&keccak256::hash(&bytes))
}

/// A claim's lanes: the public key's 32 bytes, then the message's.
pub fn claim_lanes(public_key: &[u8; 32], message: &[u8; 32]) -> [u64; CLAIM_LANES] {
    lanes(&[&public_key[..], &message[..]].concat())
}

/// The statement a verifier recomputes from the claims, the public input of their proof.
pub fn native_statement(lists: [[u64; 4]; 2], da: [u64; 4]) -> [u8; 32] {
    statement_under(statement_seed(), lists, da)
}

/// The statement that leads with `lead` where a leaf's has its seed.
pub fn statement_under(lead: [u64; 4], lists: [[u64; 4]; 2], da: [u64; 4]) -> [u8; 32] {
    let mut message: Vec<u64> = lead.to_vec();
    message.extend(lists.iter().flatten());
    message.extend(da);
    let mut state = one_block_lanes(&message);
    keccak256::keccak_f(&mut state);
    bytes_of([state[0], state[1], state[2], state[3]])
}
