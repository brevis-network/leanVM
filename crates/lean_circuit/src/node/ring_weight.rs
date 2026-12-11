//! The ring switch's weight in the node: 64 rows a coordinate.
//!
//! The ring switch's claim weighs the committed Keccak states by `W(u) = Phi(eq(r, u))`, `r` the point the
//! reduction's inputs' opening left. At the point WHIR ends on, `r'`, that is
//! `sum_k c_k prod_n (1 + r_n^(2^k) + r'_n)` over the 64 Frobenius powers `k`.
//!
//! A coordinate `n` takes 64 rows, one a power: row `k` holds `r_n^(2^k)`, the square of the row before's, and
//! multiplies its factor into the product the row `k` of the coordinate before left.
//! The first of the 64 reads `r_n` from the ring switch's point and `r'_n` on the relay channel.
//! The last coordinate's rows hand their products to the ring switch's rows, which hold the coefficients `c_k`.

use verifier::circuit::{Count, Direction, Expr, Structure, TableBuilder, TableKind};

use super::gpow;
use verifier::layout::K_BITS;
use verifier::{E, K};

use super::copy::Copy;
use super::ext::{Ext, define};
use super::{Bus, Relay, Trace, g_inv, next_ids, row_ids};

/// The log of a coordinate's rows: one a Frobenius power.
const GROUP_LOG: usize = K_BITS.trailing_zeros() as usize;

/// The weight's table.
#[derive(Clone, Debug)]
pub struct RingWeight {
    /// Its index among the circuit's tables.
    pub table: usize,
    ret: Expr,
    index: Expr,
    pid: Expr,
    reads: Expr,
    cnt: Expr,
    act: Expr,
    later: Expr,
    cont: Expr,
    last: Expr,
    hop: Expr,
    power: Ext,
    power_next: Ext,
    other: Ext,
    product: Ext,
    product_next: Ext,
}

impl RingWeight {
    /// The table, of `rows` rows: 64 a coordinate.
    #[allow(clippy::too_many_lines)]
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::with_height("node ring weights", rows, GROUP_LOG);
        let [ret, index, pid, reads, cnt, act] =
            ["ret", "index", "pid", "reads", "cnt", "act"].map(|name| t.committed(name));
        let [later, cont, last, hop] = ["later", "cont", "last", "hop"].map(|name| t.boolean(name));
        // A row goes on or is its loop's last, and not both.
        t.constrain(&(&(&act + &cont) + &last));
        let [power, other, product] = ["power", "other", "product"].map(|name| Ext::committed(&mut t, name));
        let power_next = define(&mut t, "power'", &power.times(&power));
        let factor = Ext::base(&act).plus(&power).plus(&other);
        let product_next = define(&mut t, "product'", &product.times(&factor));
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));

        // A row's place among its coordinate's 64 is the power it holds.
        let by_place = |f: &dyn Fn(usize) -> u64| -> Structure {
            let values: Vec<K> = (0..K_BITS).map(|place| K(f(place))).collect();
            Structure::by_low_bits(&values)
        };
        let k = t.structure("power index", by_place(&|place| place as u64));
        let head = t.structure("head", by_place(&|place| u64::from(place == 0)));
        let not_head = t.structure("not head", by_place(&|place| u64::from(place != 0)));
        let not_end = t.structure("not end", by_place(&|place| u64::from(place + 1 < K_BITS)));
        let end = t.structure("end", by_place(&|place| u64::from(place + 1 == K_BITS)));
        // Only a coordinate's first row reads, and only its last hands the loop on: where another coordinate follows.
        t.constrain(&(&not_head * &reads));
        t.constrain(&(&(&end * &cont) + &hop));
        // The first coordinate's products start from one.
        for (limb, one) in product.coords().into_iter().zip([act.clone(), Expr::zero()]) {
            t.constrain(&(&(&act + &later) * &(&limb + &one)));
        }

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        // A coordinate's first row takes the loop's state and reads the two points; the others take the row
        // before's, with the power and the other point's coordinate.
        let loop_state = |id: Expr, index: Expr, pid: Expr, cnt: Expr, later: Expr| {
            vec![c(bus.rw_head), id, ret.clone(), index, pid, cnt, act.clone(), later]
        };
        t.flush(
            Direction::Pull,
            "ring weight: coordinate's state".into(),
            loop_state(id.clone(), index.clone(), pid.clone(), cnt.clone(), later.clone()),
            Some(&head),
        );
        t.flush(
            Direction::Pull,
            "ring weight: coordinate".into(),
            Copy::coordinate(bus, &ret, index.clone(), &power),
            Some(&head),
        );
        super::ext::nonzero_where(&mut t, &reads, &head, &act);
        t.flush(
            Direction::Pull,
            "ring weight: other coordinate".into(),
            Relay::at(bus, &pid, reads.clone(), &other),
            Some(&head),
        );
        t.flush(
            Direction::Push,
            "ring weight: other coordinate back".into(),
            Relay::at(bus, &pid, &reads * gpow(1), &other),
            Some(&head),
        );
        let row_state = |id: Expr, power: &Ext| {
            [
                vec![
                    c(bus.rw_wire),
                    id,
                    ret.clone(),
                    index.clone(),
                    pid.clone(),
                    cnt.clone(),
                    act.clone(),
                    later.clone(),
                    cont.clone(),
                    last.clone(),
                ],
                power.coords().to_vec(),
                other.coords().to_vec(),
            ]
            .concat()
        };
        t.flush(
            Direction::Pull,
            "ring weight: state".into(),
            row_state(id, &power),
            Some(&not_head),
        );
        t.flush(
            Direction::Push,
            "ring weight: next state".into(),
            row_state(next_id.clone(), &power_next),
            Some(&not_end),
        );
        t.flush(
            Direction::Push,
            "ring weight: next coordinate's state".into(),
            loop_state(next_id, &index * gpow(1), &pid * gpow(1), &cnt * g_inv(), Expr::one()),
            Some(&hop),
        );
        // The products, a power each: from the coordinate before, to the next, and from the last to the ring
        // switch's rows.
        let handed = |index: Expr, product: &Ext| {
            [
                vec![c(bus.rw_prod), ret.clone(), index, k.clone()],
                product.coords().to_vec(),
            ]
            .concat()
        };
        t.flush(
            Direction::Pull,
            "ring weight: product".into(),
            handed(index.clone(), &product),
            Some(&later),
        );
        t.flush(
            Direction::Push,
            "ring weight: next product".into(),
            handed(&index * gpow(1), &product_next),
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "ring weight: last product".into(),
            Self::product(bus, &ret, k, &product_next),
            Some(&last),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            ret,
            index,
            pid,
            reads,
            cnt,
            act,
            later,
            cont,
            last,
            hop,
            power,
            power_next,
            other,
            product,
            product_next,
        }
    }

    /// The tuple that calls the table at row `entry` for the caller `ret`: `count` coordinates, against the relay's
    /// from the identifier `pid` on.
    pub fn call(bus: &Bus, entry: &Expr, ret: &Expr, pid: Expr, count: Expr) -> Vec<Expr> {
        vec![
            Expr::constant(bus.rw_head),
            entry.clone(),
            ret.clone(),
            Expr::one(),
            pid,
            count,
            Expr::one(),
            Expr::zero(),
        ]
    }

    /// The tuple that hands the product of power `k` to the ring switch's rows of the caller `ret`.
    pub fn product(bus: &Bus, ret: &Expr, k: Expr, product: &Ext) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.ring_a), ret.clone(), k],
            product.coords().to_vec(),
        ]
        .concat()
    }

    /// Walk the weight's products for the caller `ret`: `point` is the ring switch's point, against the relay's
    /// coordinates from the first on. Returns the 64 products, a power each.
    pub fn walk(&self, trace: &mut Trace, relay: &mut Relay, ret: u64, point: &[E]) -> Vec<E> {
        assert_eq!(
            trace.len(self.table) % K_BITS,
            0,
            "a coordinate's rows start at a multiple of 64"
        );
        let mut products = vec![E::ONE; K_BITS];
        for (n, &coordinate) in point.iter().enumerate() {
            let left = (point.len() - n) as u64;
            let (pid, reads, other) = relay.read(n);
            let mut power = coordinate;
            for (k, product) in products.iter_mut().enumerate() {
                let end = k + 1 == K_BITS;
                let mut row = trace.row(self.table);
                row.set(&self.ret, ret);
                row.set(&self.index, gpow(n as u64).0);
                row.set(&self.pid, pid);
                row.set(&self.reads, if k == 0 { reads } else { 0 });
                row.set(&self.cnt, gpow(left).0);
                row.set(&self.act, 1);
                row.set(&self.later, u64::from(n > 0));
                row.set(&self.cont, u64::from(left > 1));
                row.set(&self.last, u64::from(left == 1));
                row.set(&self.hop, u64::from(end && left > 1));
                row.set_ext(&self.power, power);
                row.set_ext(&self.other, other);
                row.set_ext(&self.product, *product);
                *product *= E::ONE + power + other;
                power = power.square();
                row.set_ext(&self.power_next, power);
                row.set_ext(&self.product_next, *product);
                trace.push(self.table, row);
            }
        }
        products
    }
}
