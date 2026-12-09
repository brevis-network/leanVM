//! The transcript events the node does not check yet, walked as they are: a row reads a scalar, or draws a
//! challenge, and uses neither.
//!
//! The phases between the bus's GKR and the end of the proof come table by table.
//! Until a phase has its tables, its reads and draws pass through here, so the transcript runs to its end and the
//! phases after it draw the challenges the native verifier draws.
//! Nothing here is sound: the number of events and each grind's bits are free values.

use keccak256::STATE_LANES;
use verifier::circuit::{Circuit, CircuitLayout, Column, Count, Direction, Expr, TableBuilder, TableKind, gpow};
use verifier::keccak::LANE_BITS;
use verifier::{E, K};

use super::ext::Ext;
use super::transcript::{Grind, Sponge, Tr};
use super::{Bus, Trace, g_inv, next_ids, row_ids};

/// One event of a transcript.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// A scalar read and absorbed.
    Scalar,
    /// A challenge drawn.
    Challenge,
    /// A grind of that many bits: its nonce, and the challenge its permutation gives.
    Grind(u32),
}

/// What a WHIR level reads, in the segments the node's level row walks.
#[derive(Clone, Debug, Default)]
pub struct LevelScript {
    /// The folds: each four scalars, then a challenge under the fold grind, then a challenge.
    pub rounds: usize,
    /// The variables the folds leave.
    pub mu: usize,
    /// On the last level, the coefficients of the final polynomial.
    pub poly: usize,
    /// Whether the next level's root follows: on every level but the last.
    pub root: bool,
    /// The out-of-domain point, under its grind. None on the last level.
    pub middle: Vec<Event>,
    /// The challenges the queries are cut from, the first under the query grind.
    pub samples: usize,
    /// The log of the level's domain: the bits of a query, and the height of its Merkle tree.
    pub depth: usize,
    /// The queries.
    pub count: usize,
    /// The words of a leaf.
    pub leaf_words: usize,
}

/// The events of a circuit's proof after its bus's GKR, in order.
#[derive(Clone, Debug, Default)]
pub struct Script {
    /// The bits of the grind the table sumcheck's challenge is drawn under: none for no grind.
    pub xi_bits: u32,
    /// The rounds of the table sumcheck.
    pub table_rounds: usize,
    /// The tables' evaluations before those of the Keccak table's output lanes.
    pub head: Vec<Event>,
    /// The tables' evaluations after them.
    pub middle: Vec<Event>,
    /// The bits of the grind the Keccak reduction's first challenge is under.
    pub first_bits: u32,
    /// The Keccak reduction's layers.
    pub keccak_layers: usize,
    /// The ring switch's challenges and the batching challenge.
    pub tail: Vec<Event>,
    /// WHIR, level by level.
    pub levels: Vec<LevelScript>,
}

fn scalars(events: &mut Vec<Event>, count: usize) {
    events.extend(std::iter::repeat_n(Event::Scalar, count));
}

/// `count` challenges, the first under a grind of `bits` bits: no grind at all for no bit.
fn challenges(events: &mut Vec<Event>, bits: u32, count: usize) {
    if count == 0 {
        assert_eq!(bits, 0, "a grind is followed by a challenge");
        return;
    }
    events.push(if bits > 0 { Event::Grind(bits) } else { Event::Challenge });
    events.extend(std::iter::repeat_n(Event::Challenge, count - 1));
}

impl Script {
    /// The events after the GKR of a proof of `circuit` at rate `2^-log_inv_rate`, as the native verifier walks them
    /// (`verify_circuit_with_iv`, `verify_keccak`, `ring_switch`, `verify_whir`).
    ///
    /// # Panics
    ///
    /// If the circuit has no layout or the commitment no configuration: no proof of it verifies.
    pub fn after_gkr(circuit: &Circuit, layout: &CircuitLayout, log_inv_rate: usize) -> Self {
        let mut head = Vec::new();
        let s = &mut head;
        // The table sumcheck, its challenge and its rounds of degree three, has its rows. Every column's evaluation
        // follows it.
        let constraints: usize = circuit.tables.iter().map(|t| t.constraints.len()).sum();
        let powers = constraints + verifier::N_BUS_TREES;
        let xi_bits = verifier::grinding_bits(powers as u128 - 1);
        let table_rounds = circuit.tables.iter().map(|t| t.log_height).max().unwrap_or(0);
        // The output lanes' evaluations, which the Keccak reduction's first claim reads, are apart from the others.
        let table = &circuit.tables[circuit.keccak.table];
        let first_output = (table.columns.iter())
            .position(|column| matches!(column, Column::KeccakOut(0)))
            .expect("a Keccak table's output lanes");
        for lane in 0..STATE_LANES {
            assert!(
                matches!(table.columns[first_output + lane], Column::KeccakOut(l) if l == lane),
                "the output lanes' columns in a row, by lane"
            );
        }
        let widths: Vec<usize> = circuit.tables.iter().map(|t| t.width()).collect();
        let before = widths[..circuit.keccak.table].iter().sum::<usize>() + first_output;
        let after = widths.iter().sum::<usize>() - before - STATE_LANES;
        assert!(
            before > 0 && after > 0,
            "evaluations on both sides of the output lanes'"
        );
        scalars(s, before);
        let mut middle = Vec::new();
        scalars(&mut middle, after);

        // The Keccak reduction has its rows: the first claim's challenges and the scalar it adds are the child row's
        // to read, then a layer per round of a segment, then the two openings.
        let shape = layout.keccak.1;
        let segments = shape.segments();
        let first_bits = verifier::grinding_bits((1 + LANE_BITS) as u128);
        assert!(
            segments == 2 && shape.slot_bits() == 6,
            "two segments, a committed state between them"
        );
        assert_eq!(verifier::grinding_bits(2), 0, "a layer's last challenge takes no grind");
        let mut tail = Vec::new();
        let s = &mut tail;

        // The ring switch under the batching grind, then the batching challenge.
        let claims = verifier::circuit::stacked_claims(layout);
        challenges(s, verifier::batch_grinding_bits(claims), 16);
        challenges(s, 0, 1);

        // WHIR, level by level.
        let config = verifier::derive_config(layout.stack_log, log_inv_rate).expect("a commitment's configuration");
        let last = config.folds.len() - 1;
        let mut folded = 0;
        let mut levels = Vec::with_capacity(last + 1);
        for (level, (&fold, &rate)) in config.folds.iter().zip(&config.log_inv_rates).enumerate() {
            let mut l = LevelScript {
                rounds: fold,
                ..LevelScript::default()
            };
            folded += fold;
            let mu = layout.stack_log - folded;
            l.mu = mu;
            l.depth = mu + rate;
            l.count = config.queries[level];
            l.samples = l.count.div_ceil(128 / l.depth);
            // Level 0 commits the witness in `K`, a word a lane; a deeper level a folded one in `E`, two words.
            l.leaf_words = if level == 0 { 1 << fold } else { 2 << fold };
            if level == last {
                l.poly = (1 << mu) + fold;
            } else {
                // The level's row reads the folded polynomial's high part, the out-of-domain value and `lambda`
                // itself: the out-of-domain point alone passes through here.
                l.root = true;
                challenges(&mut l.middle, verifier::OOD_GRINDING_BITS, mu);
            }
            levels.push(l);
        }
        Self {
            xi_bits,
            table_rounds,
            head,
            middle,
            first_bits,
            keccak_layers: shape.depth,
            tail,
            levels,
        }
    }
}

/// The table: a row an event.
#[derive(Clone, Debug)]
pub struct Skip {
    /// Its index among the circuit's tables.
    pub table: usize,
    sid: Expr,
    cid: Expr,
    sid_next: Expr,
    cid_next: Expr,
    cnt: Expr,
    ret: Expr,
    tag: Expr,
    act: Expr,
    gbits: Expr,
    scalar: Expr,
    nonce: Expr,
    challenge: Expr,
    cont: Expr,
    last: Expr,
    value: Ext,
}

impl Skip {
    /// The table, of `rows` events.
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node skip", rows);
        let [sid, cid, sid_next, cid_next, cnt, ret, tag, act, gbits] =
            ["sid", "cid", "sid'", "cid'", "cnt", "ret", "tag", "act", "grind bits"].map(|name| t.committed(name));
        let [scalar, nonce, challenge, cont, last] =
            ["scalar", "nonce", "challenge", "cont", "last"].map(|name| t.boolean(name));
        let value = Ext::committed(&mut t, "value");
        // A row reads a scalar, or lets a nonce by, or neither; and it draws a challenge or not.
        t.constrain(&(&scalar * &nonce));
        t.constrain(&(&scalar * &challenge));
        // A row that draws no challenge has no grind to name.
        t.constrain(&(&(&act + &challenge) * &(&gbits + &act)));
        let absorbed = &scalar + &nonce;
        t.constrain(&(&(&sid * &(&act + &(&absorbed * (K(1) + gpow(1))))) + &sid_next));
        t.constrain(&(&(&cid * &(&act + &(&challenge * (K(1) + gpow(1))))) + &cid_next));
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        t.pull(
            "skip: state",
            vec![
                c(bus.sk_wire),
                id,
                sid.clone(),
                cid.clone(),
                cnt.clone(),
                ret.clone(),
                tag.clone(),
                act.clone(),
            ],
        );
        t.flush(
            Direction::Pull,
            "skip: scalar".into(),
            [vec![c(bus.scalar), sid.clone()], value.coords().to_vec()].concat(),
            Some(&scalar),
        );
        t.flush(
            Direction::Pull,
            "skip: challenge".into(),
            [
                vec![c(bus.challenge), cid.clone(), sid_next.clone()],
                value.coords().to_vec(),
                vec![gbits.clone()],
            ]
            .concat(),
            Some(&challenge),
        );
        t.flush(
            Direction::Push,
            "skip: next state".into(),
            vec![
                c(bus.sk_wire),
                next_id,
                sid_next.clone(),
                cid_next.clone(),
                &cnt * g_inv(),
                ret.clone(),
                tag.clone(),
                act.clone(),
            ],
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "skip: return".into(),
            vec![
                c(bus.sk_ret),
                ret.clone(),
                tag.clone(),
                sid_next.clone(),
                cid_next.clone(),
            ],
            Some(&last),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            sid,
            cid,
            sid_next,
            cid_next,
            cnt,
            ret,
            tag,
            act,
            gbits,
            scalar,
            nonce,
            challenge,
            cont,
            last,
            value,
        }
    }

    /// The tuple that calls the table at row `entry` for `count` events, from the counters `sid` and `cid`.
    pub fn call(bus: &Bus, entry: &Expr, sid: Expr, cid: Expr, count: Expr, ret: &Expr, tag: u64) -> Vec<Expr> {
        vec![
            Expr::constant(bus.sk_wire),
            entry.clone(),
            sid,
            cid,
            count,
            ret.clone(),
            Expr::constant(K(tag)),
            Expr::one(),
        ]
    }

    /// The tuple the table returns to the caller `ret` of the call tagged `tag`: the counters past the events.
    pub fn returned(bus: &Bus, ret: &Expr, tag: u64, sid: &Expr, cid: &Expr) -> Vec<Expr> {
        vec![
            Expr::constant(bus.sk_ret),
            ret.clone(),
            Expr::constant(K(tag)),
            sid.clone(),
            cid.clone(),
        ]
    }

    /// Walk `events` for the caller `ret`, its call tagged `tag`, over the scalars `next` gives.
    /// Returns each event's value, in order: the scalar read or the challenge drawn.
    #[allow(clippy::too_many_arguments)]
    pub fn walk(
        &self,
        tr: &Tr,
        grind: &Grind,
        trace: &mut Trace,
        sponge: &mut Sponge,
        next: &mut dyn FnMut() -> E,
        events: &[Event],
        ret: u64,
        tag: u64,
    ) -> Vec<E> {
        let mut values = Vec::with_capacity(events.len());
        for (i, &event) in events.iter().enumerate() {
            let left = (events.len() - i) as u64;
            let mut row = trace.row(self.table);
            row.set(&self.sid, sponge.sid());
            row.set(&self.cid, sponge.cid());
            row.set(&self.cnt, gpow(left).0);
            row.set(&self.ret, ret);
            row.set(&self.tag, tag);
            row.set(&self.act, 1);
            row.set(&self.cont, u64::from(left > 1));
            row.set(&self.last, u64::from(left == 1));
            row.set(&self.gbits, 1);
            let value = match event {
                Event::Scalar => {
                    let value = next();
                    tr.absorb(grind, trace, sponge, value, false);
                    row.set(&self.scalar, 1);
                    value
                }
                Event::Challenge => {
                    row.set(&self.challenge, 1);
                    tr.challenge(grind, trace, sponge)
                }
                Event::Grind(bits) => {
                    row.set(&self.nonce, 1);
                    row.set(&self.challenge, 1);
                    row.set(&self.gbits, gpow(u64::from(bits)).0);
                    let nonce = next();
                    tr.grind(grind, trace, sponge, nonce, bits)
                }
            };
            values.push(value);
            row.set_ext(&self.value, value);
            row.set(&self.sid_next, sponge.sid());
            row.set(&self.cid_next, sponge.cid());
            trace.push(self.table, row);
        }
        values
    }
}
