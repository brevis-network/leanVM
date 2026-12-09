//! Products of powers of `g` at the table sumcheck's point in the node: a row a bit.
//!
//! A structure column that holds `g^(s (z >> b))` on row `z` has, from bit `b` up, the factors `(1, c), (1, c^2),
//! (1, c^4), ..`, with `c = g^s`. At the point `r` a table `h` high takes their product `prod_(b <= k < h)
//! (1 + r_k (1 + c^(2^(k - b))))`. Every table reads the same point, so the product up to a height is one value
//! whatever the table: the rows of a family, the bit and `c` it starts from, multiply a factor a bit and put the
//! product up to each height on the relay channel, where the rows of the structure columns' program read it.
//!
//! Not sound yet: the families are the child's kind's, and where a family starts is a free value here.

use verifier::circuit::{Count, Direction, Expr, TableBuilder, TableKind, gpow};
use verifier::{E, K};

use super::ext::{Ext, define};
use super::{Bus, Relay, Trace, g_inv, next_ids, row_ids};

/// The products' table.
#[derive(Clone, Debug)]
pub struct Tails {
    /// Its index among the circuit's tables.
    pub table: usize,
    ret: Expr,
    cnt: Expr,
    act: Expr,
    cont: Expr,
    last: Expr,
    /// Whether the row is its family's first or its last, and whether the next row is in the same family.
    starts: Expr,
    ends: Expr,
    keep: Expr,
    reset: Expr,
    /// The power of `g` at the row's bit, and its square, the next bit's.
    power: Expr,
    square: Expr,
    /// The point's coordinate at the bit: its identifier on the relay channel, how often it was read, and its value.
    at: Expr,
    reads: Expr,
    coordinate: Ext,
    /// Where the product up to past the bit goes on the channel, and how often it is read there.
    out: Expr,
    out_reads: Expr,
    product: Ext,
    step: Ext,
    product_next: Ext,
}

impl Tails {
    /// The table, of `rows` rows: one a bit of a family.
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node id products", rows);
        let [ret, cnt, act, power, square, at, reads, out, out_reads] = [
            "ret",
            "cnt",
            "act",
            "power",
            "square",
            "at",
            "reads",
            "out",
            "out reads",
        ]
        .map(|name| t.committed(name));
        let [cont, last, starts, ends, keep, reset] =
            ["cont", "last", "starts", "ends", "keep", "reset"].map(|name| t.boolean(name));
        let [coordinate, product] = ["coordinate", "product"].map(|name| Ext::committed(&mut t, name));
        t.constrain(&(&square + &(&power * &power)));
        // The factor at the bit is one more than the coordinate times one more than the power.
        let step = define(&mut t, "step", &coordinate.times_base(&(&act + &power)));
        let product_next = define(&mut t, "product'", &product.plus(&product.times(&step)));
        // A family's product starts from one.
        for (limb, one) in product.coords().into_iter().zip([Expr::one(), Expr::zero()]) {
            t.constrain(&(&starts * &(&limb + &one)));
        }
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));
        t.constrain(&(&(&cont * &ends) + &reset));
        t.constrain(&(&(&keep + &cont) + &reset));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let state = |id: Expr, cnt: Expr, power: Expr, at: Expr, out: Expr, product: [Expr; 2]| {
            [
                vec![c(bus.tl_wire), id, ret.clone(), cnt, act.clone(), power, at, out],
                product.to_vec(),
            ]
            .concat()
        };
        // A family's first row takes nothing from the row before.
        let carried = |e: &Expr| e * &(&act + &starts);
        t.pull(
            "id products: state",
            state(
                id,
                cnt.clone(),
                carried(&power),
                carried(&at),
                carried(&out),
                product.coords().map(|limb| carried(&limb)),
            ),
        );
        // The next bit's coordinate is the one before on the channel, where the sumcheck's last challenge is the
        // point's first coordinate.
        t.flush(
            Direction::Push,
            "id products: next state".into(),
            state(
                next_id.clone(),
                &cnt * g_inv(),
                square.clone(),
                &at * g_inv(),
                &out * gpow(1),
                product_next.coords(),
            ),
            Some(&keep),
        );
        let zero = Expr::zero;
        t.flush(
            Direction::Push,
            "id products: next family's state".into(),
            state(next_id, &cnt * g_inv(), zero(), zero(), zero(), [zero(), zero()]),
            Some(&reset),
        );
        t.pull(
            "id products: coordinate",
            Relay::at(bus, &at, reads.clone(), &coordinate),
        );
        t.push(
            "id products: coordinate back",
            Relay::at(bus, &at, &reads * gpow(1), &coordinate),
        );
        t.push(
            "id products: product on the channel",
            Relay::at(bus, &out, Expr::one(), &product_next),
        );
        t.pull(
            "id products: product back",
            Relay::at(bus, &out, out_reads.clone(), &product_next),
        );
        t.flush(
            Direction::Push,
            "id products: return".into(),
            vec![c(bus.tl_ret), ret.clone()],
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
            starts,
            ends,
            keep,
            reset,
            power,
            square,
            at,
            reads,
            coordinate,
            out,
            out_reads,
            product,
            step,
            product_next,
        }
    }

    /// The tuple that calls the table at row `entry` for the caller `ret`, over `count` rows.
    pub fn call(bus: &Bus, entry: &Expr, ret: &Expr, count: Expr) -> Vec<Expr> {
        [
            vec![
                Expr::constant(bus.tl_wire),
                entry.clone(),
                ret.clone(),
                count,
                Expr::one(),
            ],
            vec![Expr::zero(); 5],
        ]
        .concat()
    }

    /// Walk the families' products for the caller `ret`: `challenges` is the table sumcheck's point on the relay
    /// channel, of `rounds` coordinates, the last first; `families` holds each family's first bit and power; a
    /// family's products go on the channel from the exponent `from` and 64 times its number on.
    /// Returns each family's products on the channel, and its first row.
    ///
    /// # Panics
    ///
    /// If no family has a bit below the point's length: the table has no row then.
    pub fn walk(
        &self,
        trace: &mut Trace,
        ret: u64,
        challenges: &mut Relay,
        rounds: usize,
        families: &[(usize, K)],
        from: u64,
    ) -> (Vec<Relay>, Vec<usize>) {
        let total: usize = families.iter().map(|&(start, _)| rounds.saturating_sub(start)).sum();
        assert!(total > 0, "a family with a bit to multiply");
        let mut left = total as u64;
        let mut relays = Vec::with_capacity(families.len());
        let mut firsts = Vec::with_capacity(families.len());
        for (number, &(start, first_power)) in families.iter().enumerate() {
            let own = from + 64 * number as u64 + start as u64;
            let mut values = Vec::with_capacity(rounds.saturating_sub(start));
            let (mut power, mut product) = (first_power, E::ONE);
            firsts.push(trace.len(self.table));
            for bit in start..rounds {
                let (at, reads, coordinate) = challenges.read(rounds - 1 - bit);
                let (more, ends) = (left > 1, bit + 1 == rounds);
                let step = coordinate * (K(1) + power);
                let mut row = trace.row(self.table);
                row.set(&self.ret, ret);
                row.set(&self.cnt, gpow(left).0);
                row.set(&self.act, 1);
                row.set(&self.cont, u64::from(more));
                row.set(&self.last, u64::from(!more));
                row.set(&self.starts, u64::from(bit == start));
                row.set(&self.ends, u64::from(ends));
                row.set(&self.keep, u64::from(more && !ends));
                row.set(&self.reset, u64::from(more && ends));
                row.set(&self.power, power.0);
                row.set(&self.square, (power * power).0);
                row.set(&self.at, at);
                row.set(&self.reads, reads);
                row.set_ext(&self.coordinate, coordinate);
                row.set(&self.out, gpow(own + (bit - start) as u64).0);
                row.set_ext(&self.product, product);
                row.set_ext(&self.step, step);
                product += product * step;
                row.set_ext(&self.product_next, product);
                values.push(product);
                power = power * power;
                left -= 1;
                trace.push(self.table, row);
            }
            relays.push(Relay::new(own, values));
        }
        (relays, firsts)
    }

    /// Close the products' reads: each row takes its product back under the count its readers left.
    pub fn close(&self, trace: &mut Trace, relays: &[Relay], firsts: &[usize]) {
        for (relay, &first) in relays.iter().zip(firsts) {
            for number in 0..relay.values.len() {
                trace
                    .row_mut(self.table, first + number)
                    .set(&self.out_reads, relay.left(number));
            }
        }
    }
}
