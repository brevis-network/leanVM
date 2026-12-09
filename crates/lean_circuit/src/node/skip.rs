//! The transcript events the node does not check yet, walked as they are: a row reads a scalar, or draws a
//! challenge, and uses neither.
//!
//! The phases between the bus's GKR and the end of the proof come table by table.
//! Until a phase has its tables, its reads and draws pass through here, so the transcript runs to its end and the
//! phases after it draw the challenges the native verifier draws.
//! Nothing here is sound: the number of events and each grind's bits are free values.

use verifier::circuit::{Circuit, CircuitLayout, Count, Direction, Expr, TableBuilder, TableKind, gpow};
use verifier::keccak::{LANE_BITS, LOCAL_BITS, PACK, PRODUCT_BITS};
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

/// The challenges a WHIR level cuts its queries from.
#[derive(Clone, Copy, Debug)]
pub struct QueryRun {
    /// The index of the first, among the script's challenges.
    pub first: usize,
    /// How many challenges.
    pub samples: usize,
    /// The log of the level's domain: the bits of a query.
    pub depth: usize,
    /// The queries.
    pub count: usize,
}

/// The events of a circuit's proof after its bus's GKR, in order, and where the WHIR queries are drawn.
#[derive(Clone, Debug, Default)]
pub struct Script {
    /// The events.
    pub events: Vec<Event>,
    /// Per WHIR level, its queries' challenges.
    pub queries: Vec<QueryRun>,
    challenges: usize,
}

impl Script {
    fn scalars(&mut self, count: usize) {
        self.events.extend(std::iter::repeat_n(Event::Scalar, count));
    }

    /// `count` challenges, the first under a grind of `bits` bits: no grind at all for no bit.
    fn challenges(&mut self, bits: u32, count: usize) {
        if count == 0 {
            assert_eq!(bits, 0, "a grind is followed by a challenge");
            return;
        }
        let first = if bits > 0 { Event::Grind(bits) } else { Event::Challenge };
        self.events.push(first);
        self.events.extend(std::iter::repeat_n(Event::Challenge, count - 1));
        self.challenges += count;
    }

    /// A sumcheck of `rounds` rounds, each `scalars` scalars and a challenge.
    fn sumcheck(&mut self, rounds: usize, scalars: usize) {
        for _ in 0..rounds {
            self.scalars(scalars);
            self.challenges(0, 1);
        }
    }

    /// The events after the GKR of a proof of `circuit` at rate `2^-log_inv_rate`, as the native verifier walks them
    /// (`verify_circuit_with_iv`, `verify_keccak`, `ring_switch`, `verify_whir`).
    ///
    /// # Panics
    ///
    /// If the circuit has no layout or the commitment no configuration: no proof of it verifies.
    pub fn after_gkr(circuit: &Circuit, layout: &CircuitLayout, log_inv_rate: usize) -> Self {
        let mut s = Self::default();
        // The table sumcheck: a message of degree three a round, then every column's evaluation.
        let constraints: usize = circuit.tables.iter().map(|t| t.constraints.len()).sum();
        let powers = constraints + verifier::N_BUS_TREES;
        s.challenges(verifier::grinding_bits(powers as u128 - 1), 1);
        let rounds = circuit.tables.iter().map(|t| t.log_height).max().unwrap_or(0);
        s.sumcheck(rounds, 3);
        s.scalars(circuit.tables.iter().map(|t| t.width()).sum());

        // The Keccak reduction: the segment and the lane, then a layer per round of a segment, then the openings.
        let shape = layout.keccak.1;
        let segments = shape.segments();
        let segment_bits = segments.next_power_of_two().trailing_zeros() as usize;
        let pack_bits = PACK.trailing_zeros() as usize;
        s.challenges(
            verifier::grinding_bits((segment_bits + LANE_BITS) as u128),
            segment_bits,
        );
        s.challenges(0, LANE_BITS);
        s.scalars(usize::from(segments > 1));
        for _ in 0..shape.depth {
            s.scalars(PRODUCT_BITS);
            s.challenges(verifier::grinding_bits(PRODUCT_BITS as u128 - 1), 1);
            s.sumcheck(shape.log_steps - pack_bits + segment_bits, 2);
            s.sumcheck(LOCAL_BITS, 3);
            s.scalars(3);
            s.challenges(verifier::grinding_bits(2), 1);
        }
        if segments > 1 {
            s.sumcheck(shape.slot_bits(), 2);
            s.scalars(1);
        }
        s.sumcheck(pack_bits, 2);
        s.sumcheck(shape.slot_bits(), 2);
        s.scalars(verifier::layout::K_BITS);

        // The ring switch under the batching grind, then the batching challenge.
        let claims = verifier::circuit::stacked_claims(layout);
        s.challenges(verifier::batch_grinding_bits(claims), 16);
        s.challenges(0, 1);

        // WHIR, level by level.
        let config = verifier::derive_config(layout.stack_log, log_inv_rate).expect("a commitment's configuration");
        let levels = config.folds.len();
        let mut folded = 0;
        for (level, (&fold, &rate)) in config.folds.iter().zip(&config.log_inv_rates).enumerate() {
            for _ in 0..fold {
                s.scalars(4);
                s.challenges(verifier::FOLD_GRINDING_BITS, 1);
                s.challenges(0, 1);
            }
            folded += fold;
            let mu = layout.stack_log - folded;
            let depth = mu + rate;
            let count = config.queries[level];
            let samples = count.div_ceil(128 / depth);
            let run = |s: &Self| QueryRun {
                first: s.challenges,
                samples,
                depth,
                count,
            };
            if level + 1 == levels {
                s.scalars((1 << mu) + fold);
                s.queries.push(run(&s));
                s.challenges(verifier::QUERY_GRINDING_BITS, samples);
                s.sumcheck(mu, 2);
            } else {
                s.scalars(2 + fold);
                s.challenges(verifier::OOD_GRINDING_BITS, mu);
                s.scalars(1);
                s.queries.push(run(&s));
                s.challenges(verifier::QUERY_GRINDING_BITS, samples);
                s.challenges(0, 1);
            }
        }
        s
    }

    /// The queries a level cuts from the script's challenges, as `sample_queries` does.
    pub fn queries_of(run: &QueryRun, challenges: &[E]) -> Vec<u64> {
        let per_word = 128 / run.depth;
        let mut out = Vec::with_capacity(run.count);
        for sample in &challenges[run.first..run.first + run.samples] {
            let word = u128::from(sample.c0) | u128::from(sample.c1) << 64;
            for chunk in 0..per_word.min(run.count - out.len()) {
                out.push((word >> (chunk * run.depth)) as u64 & ((1 << run.depth) - 1));
            }
        }
        out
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
        let [sid, cid, sid_next, cid_next, cnt, ret, act, gbits] =
            ["sid", "cid", "sid'", "cid'", "cnt", "ret", "act", "grind bits"].map(|name| t.committed(name));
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
                act.clone(),
            ],
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "skip: return".into(),
            vec![c(bus.sk_ret), ret.clone(), sid_next.clone(), cid_next.clone()],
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

    /// Walk `events` for the caller `ret`, over the scalars `next` gives. Returns the challenges, in order.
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
    ) -> Vec<E> {
        let mut challenges = Vec::new();
        for (i, &event) in events.iter().enumerate() {
            let left = (events.len() - i) as u64;
            let mut row = trace.row(self.table);
            row.set(&self.sid, sponge.sid());
            row.set(&self.cid, sponge.cid());
            row.set(&self.cnt, gpow(left).0);
            row.set(&self.ret, ret);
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
            if event != Event::Scalar {
                challenges.push(value);
            }
            row.set_ext(&self.value, value);
            row.set(&self.sid_next, sponge.sid());
            row.set(&self.cid_next, sponge.cid());
            trace.push(self.table, row);
        }
        challenges
    }
}
