//! The tables' weights in the table sumcheck's last check: a row a variable of the sumcheck.
//!
//! The table sumcheck batches tables of different heights. A table of height `h` weighs its claims at the sumcheck's
//! point `p` by `eq(zeta, p)` on the `h` variables it uses and by the coordinate itself on each variable past them:
//! `prod_(v < h) (1 + zeta_v + p_v) prod_(v >= h) p_v`, `zeta` the bus's point.
//!
//! A row holds a variable. The product of the factors before it comes down the rows, the product of the coordinates
//! from it on comes back up them, and their product is the weight of a table as high as the row's index.
//! The row puts it on the relay channel, by that height, where the shape's rows read their tables': the last row
//! also puts the weight of a table as high as the sumcheck has rounds.

use verifier::circuit::{Count, Direction, Expr, TableBuilder, TableKind, gpow};
use verifier::{E, K};

use super::ext::{Ext, define};
use super::{Bus, Relay, Trace, g_inv, next_ids, row_ids};

/// The weights' table.
#[derive(Clone, Debug)]
pub struct TableWeights {
    /// Its index among the circuit's tables.
    pub table: usize,
    ret: Expr,
    cnt: Expr,
    act: Expr,
    cont: Expr,
    last: Expr,
    later: Expr,
    /// Where the row's coordinates of the two points and its weight are on the relay channel, and how often each was
    /// read: the weight's, and on the last row the top weight's, are the row's own counts.
    zeta_id: Expr,
    point_id: Expr,
    weight_id: Expr,
    zeta_reads: Expr,
    point_reads: Expr,
    weight_reads: Expr,
    top_reads: Expr,
    zeta: Ext,
    point: Ext,
    before: Ext,
    before_next: Ext,
    after_next: Ext,
    after: Ext,
    weight: Ext,
}

impl TableWeights {
    /// The table, of `rows` rows: one a round of a child's table sumcheck.
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node table weights", rows);
        let [
            ret,
            cnt,
            act,
            zeta_id,
            point_id,
            weight_id,
            zeta_reads,
            point_reads,
            weight_reads,
            top_reads,
        ] = [
            "ret",
            "cnt",
            "act",
            "zeta id",
            "point id",
            "weight id",
            "zeta reads",
            "point reads",
            "weight reads",
            "top reads",
        ]
        .map(|name| t.committed(name));
        let [cont, last, later] = ["cont", "last", "later"].map(|name| t.boolean(name));
        let [zeta, point, before, after_next] =
            ["zeta", "point", "before", "after next"].map(|name| Ext::committed(&mut t, name));
        let factor = Ext::base(&act).plus(&zeta).plus(&point);
        let before_next = define(&mut t, "before'", &before.times(&factor));
        let after = define(&mut t, "after", &point.times(&after_next));
        let weight = define(&mut t, "weight", &before.times(&after));
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));
        // Past the last variable there is no coordinate: the product from there on is one.
        for (limb, one) in after_next.coords().into_iter().zip([act.clone(), Expr::zero()]) {
            t.constrain(&(&last * &(&limb + &one)));
        }
        t.constrain(&(&cont * &top_reads));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let previous_id = t.structure("previous id", row_ids(u64::MAX - 1, 1));
        let state = |id: Expr, cnt: Expr, later: Expr, ids: [Expr; 3], before: &Ext| {
            [
                vec![c(bus.tw_wire), id, ret.clone(), cnt, act.clone(), later],
                ids.to_vec(),
                before.coords().to_vec(),
            ]
            .concat()
        };
        t.pull(
            "table weights: state",
            state(
                id.clone(),
                cnt.clone(),
                later.clone(),
                [zeta_id.clone(), point_id.clone(), weight_id.clone()],
                &before,
            ),
        );
        // The sumcheck's point is its challenges from the last to the first: the rows go down its identifiers.
        t.flush(
            Direction::Push,
            "table weights: next state".into(),
            state(
                next_id,
                &cnt * g_inv(),
                Expr::one(),
                [&zeta_id * gpow(1), &point_id * g_inv(), &weight_id * gpow(1)],
                &before_next,
            ),
            Some(&cont),
        );
        for (label, at, reads, value) in [
            ("zeta", &zeta_id, &zeta_reads, &zeta),
            ("point", &point_id, &point_reads, &point),
        ] {
            t.pull(
                format!("table weights: {label}"),
                Relay::at(bus, at, reads.clone(), value),
            );
            t.push(
                format!("table weights: {label} back"),
                Relay::at(bus, at, reads * gpow(1), value),
            );
        }
        // The product of the coordinates from a row on goes back up the rows.
        t.flush(
            Direction::Pull,
            "table weights: from the row after".into(),
            [vec![c(bus.tw_back), id], after_next.coords().to_vec()].concat(),
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "table weights: to the row before".into(),
            [vec![c(bus.tw_back), previous_id], after.coords().to_vec()].concat(),
            Some(&later),
        );
        // The row is where its weight is from.
        t.push("table weights: out", Relay::at(bus, &weight_id, Expr::one(), &weight));
        t.pull(
            "table weights: back",
            Relay::at(bus, &weight_id, weight_reads.clone(), &weight),
        );
        let top_id = &weight_id * gpow(1);
        t.flush(
            Direction::Push,
            "table weights: top out".into(),
            Relay::at(bus, &top_id, Expr::one(), &before_next),
            Some(&last),
        );
        t.flush(
            Direction::Pull,
            "table weights: top back".into(),
            Relay::at(bus, &top_id, top_reads.clone(), &before_next),
            Some(&last),
        );
        t.flush(
            Direction::Push,
            "table weights: return".into(),
            vec![c(bus.tw_ret), ret.clone()],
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
            later,
            zeta_id,
            point_id,
            weight_id,
            zeta_reads,
            point_reads,
            weight_reads,
            top_reads,
            zeta,
            point,
            before,
            before_next,
            after_next,
            after,
            weight,
        }
    }

    /// The tuple that calls the table at row `entry` for the caller `ret`, over `rounds` variables: `zeta_id` is the
    /// relay identifier of the first coordinate of the bus's point, `point_id` that of the sumcheck's last challenge,
    /// and `weight_id` that of the weight of a table of height zero.
    #[allow(clippy::too_many_arguments)]
    pub fn call(
        bus: &Bus,
        entry: &Expr,
        ret: &Expr,
        rounds: Expr,
        zeta_id: Expr,
        point_id: Expr,
        weight_id: Expr,
    ) -> Vec<Expr> {
        vec![
            Expr::constant(bus.tw_wire),
            entry.clone(),
            ret.clone(),
            rounds,
            Expr::one(),
            Expr::zero(),
            zeta_id,
            point_id,
            weight_id,
            Expr::one(),
            Expr::zero(),
        ]
    }

    /// Walk a child's rows for the caller `ret`: `zeta` is the bus's point and `challenges` the table sumcheck's, in
    /// the order drawn, both on the relay channel. Returns the weights by height, from zero to the rounds, on the
    /// relay channel from the identifier of exponent `weights_at` on.
    pub fn walk(
        &self,
        trace: &mut Trace,
        ret: u64,
        zeta: &mut Relay,
        challenges: &mut Relay,
        weights_at: u64,
    ) -> Relay {
        let rounds = challenges.values.len();
        // The point is the challenges from the last to the first.
        let point: Vec<E> = challenges.values.iter().rev().copied().collect();
        let mut after = vec![E::ONE; rounds + 1];
        for v in (0..rounds).rev() {
            after[v] = point[v] * after[v + 1];
        }
        let mut before = E::ONE;
        let mut weights = Vec::with_capacity(rounds + 1);
        for v in 0..rounds {
            let left = (rounds - v) as u64;
            let (zeta_id, zeta_reads, z) = zeta.read(v);
            let (point_id, point_reads, p) = challenges.read(rounds - 1 - v);
            assert_eq!(p, point[v], "the sumcheck's point, backwards");
            let mut row = trace.row(self.table);
            row.set(&self.ret, ret);
            row.set(&self.cnt, gpow(left).0);
            row.set(&self.act, 1);
            row.set(&self.cont, u64::from(left > 1));
            row.set(&self.last, u64::from(left == 1));
            row.set(&self.later, u64::from(v > 0));
            row.set(&self.zeta_id, zeta_id);
            row.set(&self.point_id, point_id);
            row.set(&self.weight_id, gpow(weights_at + v as u64).0);
            row.set(&self.zeta_reads, zeta_reads);
            row.set(&self.point_reads, point_reads);
            row.set_ext(&self.zeta, z);
            row.set_ext(&self.point, p);
            row.set_ext(&self.before, before);
            row.set_ext(&self.after_next, after[v + 1]);
            row.set_ext(&self.after, after[v]);
            weights.push(before * after[v]);
            row.set_ext(&self.weight, before * after[v]);
            before *= E::ONE + z + p;
            row.set_ext(&self.before_next, before);
            trace.push(self.table, row);
        }
        weights.push(before);
        Relay::new(weights_at, weights)
    }

    /// Close the weights once every reader has read: the rows, the first at `first_row`, take theirs back under the
    /// counts their readers left.
    pub fn close(&self, trace: &mut Trace, weights: &Relay, first_row: usize) {
        let rounds = weights.values.len() - 1;
        for v in 0..rounds {
            trace
                .row_mut(self.table, first_row + v)
                .set(&self.weight_reads, weights.left(v));
        }
        trace
            .row_mut(self.table, first_row + rounds - 1)
            .set(&self.top_reads, weights.left(rounds));
    }
}
