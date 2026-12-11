//! Products of `eq` factors in the node, a row a coordinate: `prod_i (1 + a_i + b_i)`, the `eq` of two points of the
//! field, for `a` a run of challenges the transcript drew and `b` a run of a point's coordinates.
//!
//! An out-of-domain sample leaves such a product: the weight of its claim at the point WHIR ends on, whose
//! coordinates past the sample's level pair with the sample's point.
//!
//! The row reads its challenge by its index, and its coordinate on the relay channel, where a value is read as
//! often as rows ask for it: a reader takes the tuple under a count and puts it back under the next.

use verifier::circuit::{Count, Direction, Expr, TableBuilder, TableKind};

use super::gpow;
use verifier::{E, K};

use super::ext::{Ext, define};
use super::{Bus, Relay, Trace, g_inv, next_ids, row_ids};

/// The products' table.
#[derive(Clone, Debug)]
pub struct EqProducts {
    /// Its index among the circuit's tables.
    pub table: usize,
    cid: Expr,
    sid: Expr,
    gbits: Expr,
    pid: Expr,
    cnt: Expr,
    ret: Expr,
    act: Expr,
    reads: Expr,
    cont: Expr,
    last: Expr,
    challenge: Ext,
    coordinate: Ext,
    product: Ext,
    product_next: Ext,
}

impl EqProducts {
    /// The table, of `rows` factors.
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node eq products", rows);
        let [cid, sid, gbits, pid, cnt, ret, act, reads] =
            ["cid", "sid", "grind bits", "pid", "cnt", "ret", "act", "reads"].map(|name| t.committed(name));
        let [cont, last] = ["cont", "last"].map(|name| t.boolean(name));
        // A row goes on or is its loop's last, and not both.
        t.constrain(&(&(&act + &cont) + &last));
        let [challenge, coordinate, product] =
            ["challenge", "coordinate", "product"].map(|name| Ext::committed(&mut t, name));
        let factor = Ext::base(&act).plus(&challenge).plus(&coordinate);
        let product_next = define(&mut t, "product'", &product.times(&factor));
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        t.pull(
            "eq product: state",
            [
                vec![
                    c(bus.eq_wire),
                    id,
                    cid.clone(),
                    sid.clone(),
                    gbits.clone(),
                    pid.clone(),
                    cnt.clone(),
                ],
                product.coords().to_vec(),
                vec![ret.clone(), act.clone()],
            ]
            .concat(),
        );
        t.pull(
            "eq product: challenge",
            [
                vec![c(bus.challenge), cid.clone(), sid.clone()],
                challenge.coords().to_vec(),
                vec![gbits.clone()],
            ]
            .concat(),
        );
        super::ext::nonzero(&mut t, &reads, &act);
        t.pull(
            "eq product: coordinate",
            Relay::at(bus, &pid, reads.clone(), &coordinate),
        );
        t.push(
            "eq product: coordinate back",
            Relay::at(bus, &pid, &reads * gpow(1), &coordinate),
        );
        // Only a run's first challenge may be a grind's.
        t.flush(
            Direction::Push,
            "eq product: next state".into(),
            [
                vec![
                    c(bus.eq_wire),
                    next_id,
                    &cid * gpow(1),
                    sid.clone(),
                    Expr::one(),
                    &pid * gpow(1),
                    &cnt * g_inv(),
                ],
                product_next.coords().to_vec(),
                vec![ret.clone(), act.clone()],
            ]
            .concat(),
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "eq product: return".into(),
            Self::returned(bus, &ret, &product_next, &(&cid * gpow(1))),
            Some(&last),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            cid,
            sid,
            gbits,
            pid,
            cnt,
            ret,
            act,
            reads,
            cont,
            last,
            challenge,
            coordinate,
            product,
            product_next,
        }
    }

    /// The tuple that calls the table at row `entry` for a product of `count` factors: the challenges from the
    /// index `cid` on, all past `sid` scalars and the first under a grind of `gbits`, against the coordinates from
    /// the identifier `pid` on.
    #[allow(clippy::too_many_arguments)]
    pub fn call(
        bus: &Bus,
        entry: &Expr,
        cid: Expr,
        sid: Expr,
        gbits: Expr,
        pid: Expr,
        count: Expr,
        ret: &Expr,
    ) -> Vec<Expr> {
        vec![
            Expr::constant(bus.eq_wire),
            entry.clone(),
            cid,
            sid,
            gbits,
            pid,
            count,
            Expr::one(),
            Expr::zero(),
            ret.clone(),
            Expr::one(),
        ]
    }

    /// The tuple the table returns to the caller `ret`: the product, and the challenges' index past its own.
    pub fn returned(bus: &Bus, ret: &Expr, product: &Ext, cid: &Expr) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.eq_ret), ret.clone()],
            product.coords().to_vec(),
            vec![cid.clone()],
        ]
        .concat()
    }

    /// Walk a product for the caller `ret`: the challenges `challenges`, drawn from the index `cid` on past the
    /// scalars `sid`, the first under a grind of `bits`, against the point's coordinates from `from` on.
    /// Returns the product.
    #[allow(clippy::too_many_arguments)]
    pub fn walk(
        &self,
        trace: &mut Trace,
        relay: &mut Relay,
        challenges: &[E],
        cid: u64,
        sid: u64,
        bits: u32,
        from: usize,
        ret: u64,
    ) -> E {
        let mut product = E::ONE;
        for (i, &challenge) in challenges.iter().enumerate() {
            let left = (challenges.len() - i) as u64;
            let (pid, reads, coordinate) = relay.read(from + i);
            let mut row = trace.row(self.table);
            row.set(&self.cid, (K(cid) * gpow(i as u64)).0);
            row.set(&self.sid, sid);
            row.set(&self.gbits, gpow(if i == 0 { u64::from(bits) } else { 0 }).0);
            row.set(&self.pid, pid);
            row.set(&self.cnt, gpow(left).0);
            row.set(&self.ret, ret);
            row.set(&self.act, 1);
            row.set(&self.reads, reads);
            row.set(&self.cont, u64::from(left > 1));
            row.set(&self.last, u64::from(left == 1));
            row.set_ext(&self.challenge, challenge);
            row.set_ext(&self.coordinate, coordinate);
            row.set_ext(&self.product, product);
            product *= E::ONE + challenge + coordinate;
            row.set_ext(&self.product_next, product);
            trace.push(self.table, row);
        }
        product
    }
}
