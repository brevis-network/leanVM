//! A child's tables' evaluations in the node: a row an evaluation.
//!
//! After the table sumcheck a proof gives every column of every table at the sumcheck's point.
//! A row reads one from the transcript and puts it on the relay channel, by the column's index among the child's
//! columns, where whatever uses it reads it as often as it asks: the Keccak reduction's first claim reads the Keccak
//! table's output lanes there, and the rows that evaluate the child's constraints and flushes read the others.
//!
//! The evaluations of the columns in the child's stack are claims of its one opening, which batches them by the
//! powers of a challenge: the claim WHIR starts from is `sum_i s^i value_i` over the ring switch's claim, these, the
//! Keccak reduction's claim on its committed outputs, and the out-of-domain one. The rows sum their part from the
//! last: a row takes what the claims after it leave, `A`, and leaves `value + s A` where its column is in the
//! stack, `A` where it is not.
//!
//! Which columns are in the stack is the child's kind's: a row reads its column's entry among the node's kinds.

use verifier::circuit::{Count, Direction, Expr, TableBuilder, TableKind};

use super::gpow;
use verifier::{E, K};

use super::ext::{Ext, define};
use super::kinds::{self, Kinds, Section};
use super::transcript::{Grind, Sponge, Tr};
use super::{Bus, Relay, Trace, g_inv, next_ids, row_ids};

/// The evaluations' table.
#[derive(Clone, Debug)]
pub struct Evals {
    /// Its index among the circuit's tables.
    pub table: usize,
    sid: Expr,
    eid: Expr,
    reads: Expr,
    cnt: Expr,
    ret: Expr,
    act: Expr,
    cont: Expr,
    last: Expr,
    value: Ext,
    /// Whether the row is the first, or past it, and whether its column is in the child's stack.
    first: Expr,
    later: Expr,
    placed: Expr,
    /// The batching challenge, what the claims after the row leave, that times the challenge, and what the row
    /// leaves.
    scale: Ext,
    after: Ext,
    scaled: Ext,
    batched: Ext,
    /// The column's entry among the node's kinds: its identifier, and how often it was read before.
    entry: Expr,
    entry_reads: Expr,
}

impl Evals {
    /// The table, of `rows` evaluations.
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node evaluations", rows);
        let [sid, eid, reads, cnt, ret, act] =
            ["sid", "eid", "reads", "cnt", "ret", "act"].map(|name| t.committed(name));
        let [cont, last, first, later, placed] =
            ["cont", "last", "first", "later", "placed"].map(|name| t.boolean(name));
        // A row goes on or is its loop's last, and not both.
        t.constrain(&(&(&act + &cont) + &last));
        let [value, scale, after] = ["value", "scale", "after"].map(|name| Ext::committed(&mut t, name));
        let scaled = define(&mut t, "scaled", &scale.times(&after));
        let batched = define(
            &mut t,
            "batched",
            &after.plus(&value.plus(&scaled).plus(&after).times_base(&placed)),
        );
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));
        t.constrain(&(&(&first + &act) + &later));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let previous_id = t.structure("previous id", row_ids(u64::MAX - 1, 1));
        let [entry, entry_reads] = ["entry", "entry reads"].map(|name| t.committed(name));
        let state = |id: Expr, sid: Expr, eid: Expr, cnt: Expr, later: Expr, entry: Expr| {
            [
                vec![c(bus.ev_wire), id, sid, eid, cnt, ret.clone(), act.clone(), later],
                scale.coords().to_vec(),
                vec![entry],
            ]
            .concat()
        };
        t.pull(
            "evaluation: state",
            state(
                id.clone(),
                sid.clone(),
                eid.clone(),
                cnt.clone(),
                later.clone(),
                entry.clone(),
            ),
        );
        // The column's entry among the node's kinds says whether the column is in the stack.
        let fields = std::slice::from_ref(&placed);
        super::ext::nonzero(&mut t, &entry_reads, &act);
        t.pull(
            "evaluation: column's entry",
            Kinds::read(bus, &entry, entry_reads.clone(), fields),
        );
        t.push(
            "evaluation: column's entry back",
            Kinds::read(bus, &entry, &entry_reads * gpow(1), fields),
        );
        // The batch comes back up the rows: a row takes what the row after leaves, the last what the claims past the
        // evaluations do, and the first hands the whole to the caller.
        let back = |id: Expr, value: &Ext| [vec![c(bus.ev_back), id], value.coords().to_vec()].concat();
        t.flush(
            Direction::Pull,
            "evaluation: from the row after".into(),
            back(id, &after),
            Some(&cont),
        );
        t.flush(
            Direction::Pull,
            "evaluation: the claims after".into(),
            Self::tail(bus, &ret, &after),
            Some(&last),
        );
        t.flush(
            Direction::Push,
            "evaluation: to the row before".into(),
            back(previous_id, &batched),
            Some(&later),
        );
        t.flush(
            Direction::Push,
            "evaluation: the batch".into(),
            Self::head(bus, &ret, &batched),
            Some(&first),
        );
        t.pull(
            "evaluation: scalar",
            [vec![c(bus.scalar), sid.clone()], value.coords().to_vec()].concat(),
        );
        // The row is where the evaluation is from: it goes on the relay channel under no count, and comes back under
        // the count its readers left.
        t.push("evaluation: out", Relay::at(bus, &eid, Expr::one(), &value));
        t.pull("evaluation: back", Relay::at(bus, &eid, reads.clone(), &value));
        t.flush(
            Direction::Push,
            "evaluation: next state".into(),
            state(
                next_id,
                &sid * gpow(1),
                &eid * gpow(1),
                &cnt * g_inv(),
                Expr::one(),
                &entry * gpow(1),
            ),
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "evaluation: return".into(),
            Self::returned(bus, &ret, &(&sid * gpow(1))),
            Some(&last),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            sid,
            eid,
            reads,
            cnt,
            ret,
            act,
            cont,
            last,
            value,
            first,
            later,
            placed,
            scale,
            after,
            scaled,
            batched,
            entry,
            entry_reads,
        }
    }

    /// The tuple that calls the table at row `entry` for the caller `ret`: `count` evaluations from the scalar `sid`
    /// on, the first on the relay channel at the identifier `eid`, batched by the powers of `scale`. The columns'
    /// entries among the node's kinds start at the identifier `entries`.
    #[allow(clippy::too_many_arguments)]
    pub fn call(
        bus: &Bus,
        entry: &Expr,
        sid: Expr,
        eid: Expr,
        count: Expr,
        ret: &Expr,
        scale: &Ext,
        entries: Expr,
    ) -> Vec<Expr> {
        [
            vec![
                Expr::constant(bus.ev_wire),
                entry.clone(),
                sid,
                eid,
                count,
                ret.clone(),
                Expr::one(),
                Expr::zero(),
            ],
            scale.coords().to_vec(),
            vec![entries],
        ]
        .concat()
    }

    /// The tuple that gives the rows of the caller `ret` what the claims past the evaluations leave the batch.
    pub fn tail(bus: &Bus, ret: &Expr, after: &Ext) -> Vec<Expr> {
        [vec![Expr::constant(bus.ev_tail), ret.clone()], after.coords().to_vec()].concat()
    }

    /// The tuple that hands the caller `ret` the batch from the first evaluation on.
    pub fn head(bus: &Bus, ret: &Expr, batched: &Ext) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.ev_head), ret.clone()],
            batched.coords().to_vec(),
        ]
        .concat()
    }

    /// The tuple the table returns to the caller `ret`: the scalars' index past the evaluations.
    pub fn returned(bus: &Bus, ret: &Expr, sid: &Expr) -> Vec<Expr> {
        vec![Expr::constant(bus.ev_ret), ret.clone(), sid.clone()]
    }

    /// Walk `count` evaluations for the caller `ret`, over the scalars `next` gives, the first at the relay
    /// identifier of exponent `eid`. Returns the evaluations on the relay channel, read by no row yet.
    #[allow(clippy::too_many_arguments)]
    pub fn walk(
        &self,
        tr: &Tr,
        grind: &Grind,
        trace: &mut Trace,
        sponge: &mut Sponge,
        next: &mut dyn FnMut() -> E,
        count: usize,
        eid: u64,
        ret: u64,
        entries: (&Kinds, usize),
    ) -> Relay {
        let mut values = Vec::with_capacity(count);
        for i in 0..count {
            let left = (count - i) as u64;
            let mut row = trace.row(self.table);
            row.set(&self.sid, sponge.sid());
            row.set(&self.eid, gpow(eid + i as u64).0);
            row.set(&self.cnt, gpow(left).0);
            row.set(&self.ret, ret);
            row.set(&self.act, 1);
            row.set(&self.cont, u64::from(left > 1));
            row.set(&self.last, u64::from(left == 1));
            row.set(&self.first, u64::from(i == 0));
            row.set(&self.later, u64::from(i > 0));
            let (kinds, number) = entries;
            let (entry, entry_reads, _) = kinds.take(trace, kinds::exponent(number, Section::Columns, i as u64));
            row.set(&self.entry, entry);
            row.set(&self.entry_reads, entry_reads);
            let value = next();
            tr.absorb(grind, trace, sponge, value, false);
            row.set_ext(&self.value, value);
            trace.push(self.table, row);
            values.push(value);
        }
        Relay::new(eid, values)
    }

    /// Batch the evaluations, the first at `first_row`, once the challenge `scale` is drawn: `placed` says which
    /// columns are in the child's stack, and `tail` is what the claims past the evaluations leave.
    /// Returns the batch from the first evaluation on.
    pub fn batch(&self, trace: &mut Trace, relay: &Relay, first_row: usize, placed: &[bool], scale: E, tail: E) -> E {
        assert_eq!(placed.len(), relay.values.len(), "a column an evaluation");
        let mut after = tail;
        for j in (0..relay.values.len()).rev() {
            let row = trace.row_mut(self.table, first_row + j);
            row.set(&self.placed, u64::from(placed[j]));
            row.set_ext(&self.scale, scale);
            row.set_ext(&self.after, after);
            row.set_ext(&self.scaled, scale * after);
            if placed[j] {
                after = relay.values[j] + scale * after;
            }
            row.set_ext(&self.batched, after);
        }
        after
    }

    /// Close the evaluations once every reader has read: each row, the first at `first_row`, takes its evaluation
    /// back under the count its readers left.
    pub fn close(&self, trace: &mut Trace, relay: &Relay, first_row: usize) {
        for j in 0..relay.values.len() {
            trace.row_mut(self.table, first_row + j).set(&self.reads, relay.left(j));
        }
    }
}
