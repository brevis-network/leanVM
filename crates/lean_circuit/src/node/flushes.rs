//! A child's flushes in the node: a row a flush.
//!
//! A row takes its flush's leaf at the table sumcheck's point, which the rows of the child's program hand out.
//! The rows are to weigh the leaves by their blocks' selectors and add them up a table and a side of the bus, which
//! needs the child's shape: for now they hold the leaves.
//! A gated flush's leaf is `1 + gate (1 + fingerprint)`: the program hands out the product, and the row adds the one.

use verifier::circuit::{Count, Direction, Expr, TableBuilder, TableKind, gpow};
use verifier::{E, K};

use super::ext::Ext;
use super::interp::Program;
use super::{Bus, Trace, g_inv, next_ids, row_ids};

/// The flushes' table.
#[derive(Clone, Debug)]
pub struct Flushes {
    /// Its index among the circuit's tables.
    pub table: usize,
    ret: Expr,
    cnt: Expr,
    act: Expr,
    cont: Expr,
    last: Expr,
    index: Expr,
    gated: Expr,
    leaf: Ext,
}

impl Flushes {
    /// The table, of `rows` flushes.
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node flushes", rows);
        let [ret, cnt, act, index] = ["ret", "cnt", "act", "index"].map(|name| t.committed(name));
        let [cont, last, gated] = ["cont", "last", "gated"].map(|name| t.boolean(name));
        let leaf = Ext::committed(&mut t, "leaf");
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let state = |id: Expr, cnt: Expr, index: Expr| vec![c(bus.fl_wire), id, ret.clone(), cnt, act.clone(), index];
        t.pull("flush: state", state(id, cnt.clone(), index.clone()));
        // A gated flush's leaf is one more than what the program hands out: whether a flush is gated is the kind's,
        // a free value for now.
        let handed = Ext(&leaf.0 + &gated, leaf.1.clone());
        t.pull("flush: leaf", Program::flush_leaf(bus, &ret, index.clone(), &handed));
        t.flush(
            Direction::Push,
            "flush: next state".into(),
            state(next_id, &cnt * g_inv(), &index * gpow(1)),
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "flush: return".into(),
            vec![c(bus.fl_ret), ret.clone()],
            Some(&last),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            ret,
            cnt,
            act,
            cont,
            last,
            index,
            gated,
            leaf,
        }
    }

    /// The tuple that calls the table at row `entry` for the caller `ret`, over `count` flushes.
    pub fn call(bus: &Bus, entry: &Expr, ret: &Expr, count: Expr) -> Vec<Expr> {
        vec![
            Expr::constant(bus.fl_wire),
            entry.clone(),
            ret.clone(),
            count,
            Expr::one(),
            Expr::one(),
        ]
    }

    /// Walk a child's flushes for the caller `ret`, each with its leaf and whether it is gated.
    pub fn walk(&self, trace: &mut Trace, ret: u64, leaves: &[(E, bool)]) {
        for (i, &(leaf, gated)) in leaves.iter().enumerate() {
            let left = (leaves.len() - i) as u64;
            let mut row = trace.row(self.table);
            row.set(&self.ret, ret);
            row.set(&self.cnt, gpow(left).0);
            row.set(&self.act, 1);
            row.set(&self.cont, u64::from(left > 1));
            row.set(&self.last, u64::from(left == 1));
            row.set(&self.index, gpow(i as u64).0);
            row.set(&self.gated, u64::from(gated));
            row.set_ext(&self.leaf, leaf);
            trace.push(self.table, row);
        }
    }
}
