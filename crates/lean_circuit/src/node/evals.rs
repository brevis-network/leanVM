//! A child's tables' evaluations in the node: a row an evaluation.
//!
//! After the table sumcheck a proof gives every column of every table at the sumcheck's point.
//! A row reads one from the transcript and puts it on the relay channel, by the column's index among the child's
//! columns, where whatever uses it reads it as often as it asks: the Keccak reduction's first claim reads the Keccak
//! table's output lanes there, and the rows that evaluate the child's constraints will read the others.
//!
//! How many evaluations a child has is its kind's: a free value for now.

use verifier::circuit::{Count, Direction, Expr, TableBuilder, TableKind, gpow};
use verifier::{E, K};

use super::ext::Ext;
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
}

impl Evals {
    /// The table, of `rows` evaluations.
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node evaluations", rows);
        let [sid, eid, reads, cnt, ret, act] =
            ["sid", "eid", "reads", "cnt", "ret", "act"].map(|name| t.committed(name));
        let [cont, last] = ["cont", "last"].map(|name| t.boolean(name));
        let value = Ext::committed(&mut t, "value");
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let state = |id: Expr, sid: Expr, eid: Expr, cnt: Expr| {
            vec![c(bus.ev_wire), id, sid, eid, cnt, ret.clone(), act.clone()]
        };
        t.pull("evaluation: state", state(id, sid.clone(), eid.clone(), cnt.clone()));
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
            state(next_id, &sid * gpow(1), &eid * gpow(1), &cnt * g_inv()),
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
        }
    }

    /// The tuple that calls the table at row `entry` for the caller `ret`: `count` evaluations from the scalar `sid`
    /// on, the first on the relay channel at the identifier `eid`.
    pub fn call(bus: &Bus, entry: &Expr, sid: Expr, eid: Expr, count: Expr, ret: &Expr) -> Vec<Expr> {
        vec![
            Expr::constant(bus.ev_wire),
            entry.clone(),
            sid,
            eid,
            count,
            ret.clone(),
            Expr::one(),
        ]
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
            let value = next();
            tr.absorb(grind, trace, sponge, value, false);
            row.set_ext(&self.value, value);
            trace.push(self.table, row);
            values.push(value);
        }
        Relay::new(eid, values)
    }

    /// Close the evaluations once every reader has read: each row, the first at `first_row`, takes its evaluation
    /// back under the count its readers left.
    pub fn close(&self, trace: &mut Trace, relay: &Relay, first_row: usize) {
        for j in 0..relay.values.len() {
            trace.row_mut(self.table, first_row + j).set(&self.reads, relay.left(j));
        }
    }
}
