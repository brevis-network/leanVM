//! The tables' evaluations the node does not check yet, walked as they are: a row reads a scalar and uses nothing of
//! it.
//!
//! Until the tables' claims have their rows, the evaluations pass through here, so the transcript runs to its end.
//! Nothing here is sound: how many scalars a walk reads is a free value.
//! The module also holds the script of a child's proof past its bus's GKR: what each phase reads, by the child's
//! shape.

use keccak256::STATE_LANES;
use verifier::circuit::{Circuit, CircuitLayout, Column, Count, Direction, Expr, TableBuilder, TableKind, gpow};
use verifier::keccak::LANE_BITS;
use verifier::{E, K};

use super::ext::Ext;
use super::transcript::{Grind, Sponge, Tr};
use super::{Bus, Trace, g_inv, next_ids, row_ids};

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
    pub head: usize,
    /// The tables' evaluations after them.
    pub middle: usize,
    /// The bits of the grind the Keccak reduction's first challenge is under.
    pub first_bits: u32,
    /// The Keccak reduction's layers.
    pub keccak_layers: usize,
    /// The bits of the grind the ring switch's challenges and the batching challenge are under.
    pub ring_bits: u32,
    /// WHIR, level by level.
    pub levels: Vec<LevelScript>,
}

impl Script {
    /// The events after the GKR of a proof of `circuit` at rate `2^-log_inv_rate`, as the native verifier walks them
    /// (`verify_circuit_with_iv`, `verify_keccak`, `ring_switch`, `verify_whir`).
    ///
    /// # Panics
    ///
    /// If the circuit has no layout or the commitment no configuration: no proof of it verifies.
    pub fn after_gkr(circuit: &Circuit, layout: &CircuitLayout, log_inv_rate: usize) -> Self {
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
        let (head, middle) = (before, after);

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
        // The ring switch's challenges under the batching grind, then the batching challenge: the child row's to read.
        let ring_bits = verifier::batch_grinding_bits(verifier::circuit::stacked_claims(layout));
        assert!(ring_bits > 0, "a batching grind");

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
                // itself, and the out-of-domain point has its rows.
                l.root = true;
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
            ring_bits,
            levels,
        }
    }
}

/// The table: a row a scalar.
#[derive(Clone, Debug)]
pub struct Skip {
    /// Its index among the circuit's tables.
    pub table: usize,
    sid: Expr,
    cnt: Expr,
    ret: Expr,
    tag: Expr,
    act: Expr,
    cont: Expr,
    last: Expr,
    value: Ext,
}

impl Skip {
    /// The table, of `rows` scalars.
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node skip", rows);
        let [sid, cnt, ret, tag, act] = ["sid", "cnt", "ret", "tag", "act"].map(|name| t.committed(name));
        let [cont, last] = ["cont", "last"].map(|name| t.boolean(name));
        let value = Ext::committed(&mut t, "value");
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let state =
            |id: Expr, sid: Expr, cnt: Expr| vec![c(bus.sk_wire), id, sid, cnt, ret.clone(), tag.clone(), act.clone()];
        t.pull("skip: state", state(id, sid.clone(), cnt.clone()));
        t.pull(
            "skip: scalar",
            [vec![c(bus.scalar), sid.clone()], value.coords().to_vec()].concat(),
        );
        t.flush(
            Direction::Push,
            "skip: next state".into(),
            state(next_id, &sid * gpow(1), &cnt * g_inv()),
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "skip: return".into(),
            vec![c(bus.sk_ret), ret.clone(), tag.clone(), &sid * gpow(1)],
            Some(&last),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            sid,
            cnt,
            ret,
            tag,
            act,
            cont,
            last,
            value,
        }
    }

    /// The tuple that calls the table at row `entry` for `count` scalars, from the index `sid`.
    pub fn call(bus: &Bus, entry: &Expr, sid: Expr, count: Expr, ret: &Expr, tag: u64) -> Vec<Expr> {
        vec![
            Expr::constant(bus.sk_wire),
            entry.clone(),
            sid,
            count,
            ret.clone(),
            Expr::constant(K(tag)),
            Expr::one(),
        ]
    }

    /// The tuple the table returns to the caller `ret` of the call tagged `tag`: the index past the scalars.
    pub fn returned(bus: &Bus, ret: &Expr, tag: u64, sid: &Expr) -> Vec<Expr> {
        vec![
            Expr::constant(bus.sk_ret),
            ret.clone(),
            Expr::constant(K(tag)),
            sid.clone(),
        ]
    }

    /// Walk `count` scalars for the caller `ret`, its call tagged `tag`, over the scalars `next` gives.
    #[allow(clippy::too_many_arguments)]
    pub fn walk(
        &self,
        tr: &Tr,
        grind: &Grind,
        trace: &mut Trace,
        sponge: &mut Sponge,
        next: &mut dyn FnMut() -> E,
        count: usize,
        ret: u64,
        tag: u64,
    ) {
        for i in 0..count {
            let left = (count - i) as u64;
            let mut row = trace.row(self.table);
            row.set(&self.sid, sponge.sid());
            row.set(&self.cnt, gpow(left).0);
            row.set(&self.ret, ret);
            row.set(&self.tag, tag);
            row.set(&self.act, 1);
            row.set(&self.cont, u64::from(left > 1));
            row.set(&self.last, u64::from(left == 1));
            let value = next();
            tr.absorb(grind, trace, sponge, value, false);
            row.set_ext(&self.value, value);
            trace.push(self.table, row);
        }
    }
}
