//! Sums over a child's padding rows in the node: a row a bit of a table's height.
//!
//! A table's form sums its flushes' leaves on every row, the padding rows too, where a leaf is no identity: what
//! those rows add is taken off what the table sumcheck starts from. For a term `prod_k f_k(z_k)` of a table of `n`
//! rows that is `sum_(z >= n) eq(zeta, z) prod_k f_k(z_k)`, `zeta` the bus's point.
//!
//! A scan walks the table's bits from the lowest. It carries the sum over every value of the bits so far, and the
//! sum over the values above `n - 1`'s. A bit takes the weights `w_0 = (1 + zeta_k) f_k(0)` and `w_1 = zeta_k f_k(1)`:
//! where `n - 1` has the bit clear, a row above it either has the bit set, with any lower bits, or has it clear and
//! is above in the lower bits; where it is set, the row has it set and is above in the lower bits.
//! The scan's last row puts the sum on the relay channel, where the rows of the padding rows' program read it.
//!
//! The table's `n - 1` and its height are on the relay channel, from the table's row of the shape: the scan's bits
//! are `n - 1`'s, and it runs the height's rows.
//!
//! Not sound yet: which table a scan is of and the factors `f_k` are the child's kind's, and free values here.

use verifier::circuit::{Count, Direction, Expr, TableBuilder, TableKind, gpow};
use verifier::{E, K};

use super::ext::{Ext, define};
use super::interp::Scan;
use super::{Bus, Relay, Trace, g_inv, next_ids, row_ids};

/// The scans' table.
#[derive(Clone, Debug)]
pub struct Suffixes {
    /// Its index among the circuit's tables.
    pub table: usize,
    ret: Expr,
    cnt: Expr,
    act: Expr,
    cont: Expr,
    last: Expr,
    /// Whether the row is its scan's first or its last, and whether the next row is in the same scan.
    starts: Expr,
    ends: Expr,
    keep: Expr,
    reset: Expr,
    /// The bus's point on the relay channel: where its first coordinate is, where the row's is, how often that was
    /// read, and its value.
    zeta_id: Expr,
    at: Expr,
    reads: Expr,
    zeta: Ext,
    /// The table's row of the shape on the channel, which a scan's first row reads: where, how often it was read,
    /// and its values, the table's rows less one and `g` to its height.
    shape_at: Expr,
    shape_reads: Expr,
    word: Expr,
    top: Expr,
    /// The row's bit of the rows less one, `g` to the bit's place, what is left of the rows less one before the row
    /// and after, and `g` to the bits left.
    bit: Expr,
    weight: Expr,
    rest: Expr,
    rest_next: Expr,
    left: Expr,
    /// The term's factor at the bit.
    zero: Expr,
    one: Expr,
    /// The sum over every value of the bits before, and over the values above; each times the coordinate; the sum
    /// above where the bit is clear and where it is set; and the two sums with the bit.
    all: Ext,
    above: Ext,
    all_times: Ext,
    above_times: Ext,
    clear: Ext,
    set: Ext,
    all_next: Ext,
    above_next: Ext,
    /// Where the scan's sum goes on the channel, and how often it is read there.
    out: Expr,
    out_reads: Expr,
}

impl Suffixes {
    /// The table, of `rows` rows: one a bit of a scan.
    #[allow(clippy::too_many_lines)]
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node padding sums", rows);
        let [ret, cnt, act, zeta_id, at, reads, shape_at, shape_reads, word, top] = [
            "ret",
            "cnt",
            "act",
            "zeta id",
            "at",
            "reads",
            "shape at",
            "shape reads",
            "rows less one",
            "top",
        ]
        .map(|name| t.committed(name));
        let [weight, rest, rest_next, left, zero, one, out, out_reads] = [
            "weight",
            "rest",
            "rest'",
            "left",
            "factor at 0",
            "factor at 1",
            "out",
            "out reads",
        ]
        .map(|name| t.committed(name));
        let [cont, last, starts, ends, keep, reset, bit] =
            ["cont", "last", "starts", "ends", "keep", "reset", "bit"].map(|name| t.boolean(name));
        let [zeta, all, above] = ["zeta", "all", "above"].map(|name| Ext::committed(&mut t, name));
        let all_times = define(&mut t, "all times", &zeta.times(&all));
        let above_times = define(&mut t, "above times", &zeta.times(&above));
        // With `w_0 = (1 + zeta) f(0)` and `w_1 = zeta f(1)`: `w_1 all + w_0 above` where the bit is clear, and
        // `w_1 above` where it is set; and `(w_0 + w_1) all` for every value.
        let clear = define(
            &mut t,
            "clear",
            &all_times
                .times_base(&one)
                .plus(&above.plus(&above_times).times_base(&zero)),
        );
        let set = define(&mut t, "set", &above_times.times_base(&one));
        let above_next = define(&mut t, "above'", &clear.plus(&clear.plus(&set).times_base(&bit)));
        let all_next = define(
            &mut t,
            "all'",
            &all.plus(&all_times).times_base(&zero).plus(&all_times.times_base(&one)),
        );
        t.constrain(&(&rest_next + &(&rest + &(&bit * &weight))));
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));
        t.constrain(&(&(&cont * &ends) + &reset));
        t.constrain(&(&(&keep + &cont) + &reset));
        // A scan starts from the table's rows less one, at the first bit and the bus's first coordinate, with as
        // many bits left as the table is high, the sum over no bit one and nothing above.
        for (own, first) in [
            (&rest, &word),
            (&weight, &Expr::one()),
            (&left, &top),
            (&at, &zeta_id),
            (&all.0, &Expr::one()),
            (&all.1, &Expr::zero()),
            (&above.0, &Expr::zero()),
            (&above.1, &Expr::zero()),
        ] {
            t.constrain(&(&starts * &(own + first)));
        }
        // It ends on the height's last bit, with every bit of the rows less one taken.
        t.constrain(&(&ends * &(left.clone() + gpow(1))));
        t.constrain(&(&ends * &rest_next));
        // Only a scan's first row reads the shape, and only its last says where the sum goes.
        for unused in [&shape_at, &shape_reads, &word, &top] {
            t.constrain(&(&(&act + &starts) * unused));
        }
        for unused in [&out, &out_reads] {
            t.constrain(&(&(&act + &ends) * unused));
        }

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let state = |id: Expr, cnt: Expr, scan: [Expr; 8]| {
            [
                vec![c(bus.sf_wire), id, ret.clone(), cnt, act.clone(), zeta_id.clone()],
                scan.to_vec(),
            ]
            .concat()
        };
        // A scan's first row takes nothing from the row before.
        let carried = |e: &Expr| e * &(&act + &starts);
        t.pull(
            "padding sums: state",
            state(
                id,
                cnt.clone(),
                [&rest, &weight, &left, &at, &all.0, &all.1, &above.0, &above.1].map(carried),
            ),
        );
        t.flush(
            Direction::Push,
            "padding sums: next state".into(),
            state(
                next_id.clone(),
                &cnt * g_inv(),
                [
                    rest_next.clone(),
                    &weight * gpow(1),
                    &left * g_inv(),
                    &at * gpow(1),
                    all_next.0.clone(),
                    all_next.1.clone(),
                    above_next.0.clone(),
                    above_next.1.clone(),
                ],
            ),
            Some(&keep),
        );
        t.flush(
            Direction::Push,
            "padding sums: next scan's state".into(),
            state(next_id, &cnt * g_inv(), std::array::from_fn(|_| Expr::zero())),
            Some(&reset),
        );
        t.pull("padding sums: coordinate", Relay::at(bus, &at, reads.clone(), &zeta));
        t.push(
            "padding sums: coordinate back",
            Relay::at(bus, &at, &reads * gpow(1), &zeta),
        );
        let shape = Ext(word.clone(), top.clone());
        t.flush(
            Direction::Pull,
            "padding sums: table's shape".into(),
            Relay::at(bus, &shape_at, shape_reads.clone(), &shape),
            Some(&starts),
        );
        t.flush(
            Direction::Push,
            "padding sums: table's shape back".into(),
            Relay::at(bus, &shape_at, &shape_reads * gpow(1), &shape),
            Some(&starts),
        );
        t.flush(
            Direction::Push,
            "padding sums: sum on the channel".into(),
            Relay::at(bus, &out, Expr::one(), &above_next),
            Some(&ends),
        );
        t.flush(
            Direction::Pull,
            "padding sums: sum back".into(),
            Relay::at(bus, &out, out_reads.clone(), &above_next),
            Some(&ends),
        );
        t.flush(
            Direction::Push,
            "padding sums: return".into(),
            vec![c(bus.sf_ret), ret.clone()],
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
            zeta_id,
            at,
            reads,
            zeta,
            shape_at,
            shape_reads,
            word,
            top,
            bit,
            weight,
            rest,
            rest_next,
            left,
            zero,
            one,
            all,
            above,
            all_times,
            above_times,
            clear,
            set,
            all_next,
            above_next,
            out,
            out_reads,
        }
    }

    /// The tuple that calls the table at row `entry` for the caller `ret`, over `count` rows: the bus's point is on
    /// the relay channel from the identifier `zeta_id` on.
    pub fn call(bus: &Bus, entry: &Expr, ret: &Expr, count: Expr, zeta_id: Expr) -> Vec<Expr> {
        [
            vec![
                Expr::constant(bus.sf_wire),
                entry.clone(),
                ret.clone(),
                count,
                Expr::one(),
                zeta_id,
            ],
            vec![Expr::zero(); 8],
        ]
        .concat()
    }

    /// Walk the scans for the caller `ret`: `zeta` is the bus's point on the relay channel, `shapes` the tables'
    /// rows of the shape there, each a table's rows less one and `g` to its height, and the sums go on the channel
    /// from the exponent `from` on.
    /// Returns the sums on the channel, and each scan's last row.
    ///
    /// # Panics
    ///
    /// If there is no scan: the table has no row then.
    pub fn walk(
        &self,
        trace: &mut Trace,
        ret: u64,
        zeta: &mut Relay,
        shapes: &mut Relay,
        scans: &[Scan],
        from: u64,
    ) -> (Relay, Vec<usize>) {
        let total: usize = scans.iter().map(|scan| scan.factors.len()).sum();
        assert!(total > 0, "a scan to walk");
        let zeta_id = zeta.id(0);
        let mut left = total as u64;
        let mut sums = Vec::with_capacity(scans.len());
        let mut lasts = Vec::with_capacity(scans.len());
        for (number, scan) in scans.iter().enumerate() {
            let height = scan.factors.len();
            let (shape_at, shape_reads, shape) = shapes.read(scan.table);
            let (word, top) = (shape.c0, shape.c1);
            assert_eq!(top, gpow(height as u64).0, "a factor a bit of the table's height");
            let (mut rest, mut all, mut above) = (word, E::ONE, E::ZERO);
            for (k, &(zero, one)) in scan.factors.iter().enumerate() {
                let (at, reads, coordinate) = zeta.read(k);
                let (more, starts, ends) = (left > 1, k == 0, k + 1 == height);
                let bit = word >> k & 1;
                let mut row = trace.row(self.table);
                row.set(&self.ret, ret);
                row.set(&self.cnt, gpow(left).0);
                row.set(&self.act, 1);
                row.set(&self.cont, u64::from(more));
                row.set(&self.last, u64::from(!more));
                row.set(&self.starts, u64::from(starts));
                row.set(&self.ends, u64::from(ends));
                row.set(&self.keep, u64::from(more && !ends));
                row.set(&self.reset, u64::from(more && ends));
                row.set(&self.zeta_id, zeta_id);
                row.set(&self.at, at);
                row.set(&self.reads, reads);
                row.set_ext(&self.zeta, coordinate);
                if starts {
                    row.set(&self.shape_at, shape_at);
                    row.set(&self.shape_reads, shape_reads);
                    row.set(&self.word, word);
                    row.set(&self.top, top);
                }
                row.set(&self.bit, bit);
                row.set(&self.weight, 1 << k);
                row.set(&self.rest, rest);
                rest ^= bit << k;
                row.set(&self.rest_next, rest);
                row.set(&self.left, gpow((height - k) as u64).0);
                row.set(&self.zero, zero.0);
                row.set(&self.one, one.0);
                let (all_times, above_times) = (coordinate * all, coordinate * above);
                let clear = all_times * one + (above + above_times) * zero;
                let set = above_times * one;
                row.set_ext(&self.all, all);
                row.set_ext(&self.above, above);
                row.set_ext(&self.all_times, all_times);
                row.set_ext(&self.above_times, above_times);
                row.set_ext(&self.clear, clear);
                row.set_ext(&self.set, set);
                all = (all + all_times) * zero + all_times * one;
                above = if bit == 1 { set } else { clear };
                row.set_ext(&self.all_next, all);
                row.set_ext(&self.above_next, above);
                if ends {
                    row.set(&self.out, gpow(from + number as u64).0);
                    lasts.push(trace.len(self.table));
                }
                left -= 1;
                trace.push(self.table, row);
            }
            assert_eq!(rest, 0, "the rows less one fit the table's height");
            sums.push(above);
        }
        (Relay::new(from, sums), lasts)
    }

    /// Close the sums' reads: each scan's last row takes its sum back under the count its readers left.
    pub fn close(&self, trace: &mut Trace, sums: &Relay, lasts: &[usize]) {
        for (number, &row) in lasts.iter().enumerate() {
            trace.row_mut(self.table, row).set(&self.out_reads, sums.left(number));
        }
    }
}
