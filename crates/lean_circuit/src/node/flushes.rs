//! A child's flushes in the node: a row a flush.
//!
//! A flush is a block of one of the bus's two trees. The table sumcheck's last check takes each table's flushes'
//! leaves at the point, each under its block's selector, summed a side of the bus.
//! A row takes its flush's leaf, which the rows of the child's program hand out, multiplies it by the selector, and
//! adds it to its side's sum; the last of a table's rows hands the two sums to the table's row of the shape.
//!
//! The program hands a leaf out less its last term, which the row adds: `beta`, the fingerprint's, for a flush with
//! no gate, and the one of `1 + gate (1 + fingerprint)` for a gated one.
//!
//! Not sound yet: a flush's selector is a free value, until the child's shape gives the blocks their places; so are
//! which table a flush is of, its side, and whether it is gated, which are the kind's.

use verifier::circuit::{Count, Direction, Expr, TableBuilder, TableKind, gpow};
use verifier::{E, K};

use super::ext::{Ext, define};
use super::interp::Program;
use super::{Bus, Trace, g_inv, next_ids, row_ids};

/// A child's flush, as the flushes' rows take it: its table, whether it pulls, whether it is gated, its leaf at the
/// point and its block's selector.
#[derive(Clone, Copy, Debug)]
pub struct FlushAt {
    pub table: usize,
    pub pull: bool,
    pub gated: bool,
    pub leaf: E,
    pub selector: E,
}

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
    /// The kind's: the flush's table, whether it pulls, whether it is gated, and whether it is its table's last.
    of: Expr,
    pull: Expr,
    gated: Expr,
    ends: Expr,
    /// Whether the next row is in the same table.
    keep: Expr,
    reset: Expr,
    beta: Ext,
    leaf: Ext,
    selector: Ext,
    weighted: Ext,
    /// The table's sums so far, the push side's and the pull side's, before the row and after.
    sums: [Ext; 2],
    sums_next: [Ext; 2],
}

impl Flushes {
    /// The table, of `rows` flushes.
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node flushes", rows);
        let [ret, cnt, act, index, of] = ["ret", "cnt", "act", "index", "of"].map(|name| t.committed(name));
        let [cont, last, pull, gated, ends, keep, reset] =
            ["cont", "last", "pull", "gated", "ends", "keep", "reset"].map(|name| t.boolean(name));
        let [beta, leaf, selector, pushed, pulled] =
            ["beta", "leaf", "selector", "pushed", "pulled"].map(|name| Ext::committed(&mut t, name));
        let weighted = define(&mut t, "weighted", &selector.times(&leaf));
        let sums = [pushed, pulled];
        let sums_next = [
            define(&mut t, "pushed'", &sums[0].plus(&weighted.times_base(&(&act + &pull)))),
            define(&mut t, "pulled'", &sums[1].plus(&weighted.times_base(&pull))),
        ];
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));
        // Only a table's last row names the table.
        t.constrain(&(&(&act + &ends) * &of));
        t.constrain(&(&(&cont * &ends) + &reset));
        t.constrain(&(&(&keep + &cont) + &reset));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let state = |id: Expr, cnt: Expr, index: Expr, sums: [&Ext; 2]| {
            [
                vec![c(bus.fl_wire), id, ret.clone(), cnt, act.clone(), index],
                sums[0].coords().to_vec(),
                sums[1].coords().to_vec(),
                beta.coords().to_vec(),
            ]
            .concat()
        };
        t.pull(
            "flush: state",
            state(id, cnt.clone(), index.clone(), [&sums[0], &sums[1]]),
        );
        // A gated flush's leaf is one more than what the program hands out, and another's `beta` more.
        let plain = &act + &gated;
        let handed = Ext(&(&leaf.0 + &gated) + &(&plain * &beta.0), &leaf.1 + &(&plain * &beta.1));
        t.pull("flush: leaf", Program::flush_leaf(bus, &ret, index.clone(), &handed));
        let nothing = Ext::zero();
        for (gate, label, carried) in [
            (&keep, "flush: next state", [&sums_next[0], &sums_next[1]]),
            (&reset, "flush: next table's state", [&nothing, &nothing]),
        ] {
            t.flush(
                Direction::Push,
                label.into(),
                state(next_id.clone(), &cnt * g_inv(), &index * gpow(1), carried),
                Some(gate),
            );
        }
        t.flush(
            Direction::Push,
            "flush: table's forms".into(),
            Self::forms(bus, &ret, of.clone(), &sums_next[0], &sums_next[1]),
            Some(&ends),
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
            of,
            pull,
            gated,
            ends,
            keep,
            reset,
            beta,
            leaf,
            selector,
            weighted,
            sums,
            sums_next,
        }
    }

    /// The tuple that calls the table at row `entry` for the caller `ret`, over `count` flushes, with the bus's
    /// `beta`.
    pub fn call(bus: &Bus, entry: &Expr, ret: &Expr, count: Expr, beta: &Ext) -> Vec<Expr> {
        [
            vec![
                Expr::constant(bus.fl_wire),
                entry.clone(),
                ret.clone(),
                count,
                Expr::one(),
                Expr::one(),
            ],
            vec![Expr::zero(); 4],
            beta.coords().to_vec(),
        ]
        .concat()
    }

    /// The tuple that hands the row of the caller `ret`'s table `of` its flushes' two sums.
    pub fn forms(bus: &Bus, ret: &Expr, of: Expr, pushed: &Ext, pulled: &Ext) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.fl_forms), ret.clone(), of],
            pushed.coords().to_vec(),
            pulled.coords().to_vec(),
        ]
        .concat()
    }

    /// Walk a child's flushes for the caller `ret`, a table's after another's, with the bus's `beta`.
    /// Returns, a table that has flushes, its index and its two sums.
    pub fn walk(&self, trace: &mut Trace, ret: u64, flushes: &[FlushAt], beta: E) -> Vec<(usize, [E; 2])> {
        let mut forms = Vec::new();
        let mut sums = [E::ZERO; 2];
        for (i, flush) in flushes.iter().enumerate() {
            let left = (flushes.len() - i) as u64;
            let ends = flushes.get(i + 1).is_none_or(|next| next.table != flush.table);
            let mut row = trace.row(self.table);
            row.set(&self.ret, ret);
            row.set(&self.cnt, gpow(left).0);
            row.set(&self.act, 1);
            row.set(&self.cont, u64::from(left > 1));
            row.set(&self.last, u64::from(left == 1));
            row.set(&self.index, gpow(i as u64).0);
            if ends {
                row.set(&self.of, gpow(flush.table as u64).0);
            }
            row.set(&self.pull, u64::from(flush.pull));
            row.set(&self.gated, u64::from(flush.gated));
            row.set(&self.ends, u64::from(ends));
            row.set(&self.keep, u64::from(left > 1 && !ends));
            row.set(&self.reset, u64::from(left > 1 && ends));
            row.set_ext(&self.beta, beta);
            row.set_ext(&self.leaf, flush.leaf);
            row.set_ext(&self.selector, flush.selector);
            let weighted = flush.selector * flush.leaf;
            row.set_ext(&self.weighted, weighted);
            for (column, &sum) in self.sums.iter().zip(&sums) {
                row.set_ext(column, sum);
            }
            sums[usize::from(flush.pull)] += weighted;
            for (column, &sum) in self.sums_next.iter().zip(&sums) {
                row.set_ext(column, sum);
            }
            if ends {
                forms.push((flush.table, sums));
                sums = [E::ZERO; 2];
            }
            trace.push(self.table, row);
        }
        forms
    }
}
