//! Powers in the node: a row a bit of an exponent.
//!
//! The rows take a base and hand back its power to an exponent, by the exponent's bits from the highest: a row
//! squares what the rows before it left and, where its bit is set, multiplies by the base.
//!
//! The rows hand the exponent back too, as the word its bits are: the caller holds what the exponent is to be.

use verifier::circuit::{Count, Direction, Expr, TableBuilder, TableKind};

use super::gpow;
use verifier::{E, K};

use super::ext::{Ext, define};
use super::{Bus, Trace, g_inv, next_ids, row_ids};

/// The powers' table.
#[derive(Clone, Debug)]
pub struct Power {
    /// Its index among the circuit's tables.
    pub table: usize,
    ret: Expr,
    cnt: Expr,
    act: Expr,
    cont: Expr,
    last: Expr,
    bit: Expr,
    /// The bits so far, as a word: the row's bit comes below them.
    exponent: Expr,
    base: Ext,
    /// The power the rows before left, its square, that times the base, and the one the row leaves.
    power: Ext,
    square: Ext,
    times: Ext,
    next: Ext,
}

impl Power {
    /// The table, of `rows` rows: one a bit of an exponent.
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node powers", rows);
        let [ret, cnt, act, exponent] = ["ret", "cnt", "act", "exponent"].map(|name| t.committed(name));
        let [cont, last, bit] = ["cont", "last", "bit"].map(|name| t.boolean(name));
        // A row goes on or is its loop's last, and not both.
        t.constrain(&(&(&act + &cont) + &last));
        let [base, power] = ["base", "power"].map(|name| Ext::committed(&mut t, name));
        let square = define(&mut t, "square", &power.times(&power));
        let times = define(&mut t, "times", &square.times(&base));
        let next = define(&mut t, "power'", &square.plus(&times.plus(&square).times_base(&bit)));
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let state = |id: Expr, cnt: Expr, power: &Ext, exponent: Expr| {
            [
                vec![c(bus.pw_wire), id, ret.clone(), cnt, act.clone()],
                base.coords().to_vec(),
                power.coords().to_vec(),
                vec![exponent],
            ]
            .concat()
        };
        // The word with the row's bit: the bits before a place up, since `g` is the word of the second bit.
        let with_bit = &(&exponent * gpow(1)) + &bit;
        t.pull("power: state", state(id, cnt.clone(), &power, exponent.clone()));
        t.flush(
            Direction::Push,
            "power: next state".into(),
            state(next_id, &cnt * g_inv(), &next, with_bit.clone()),
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "power: return".into(),
            Self::returned(bus, &ret, &next, &with_bit),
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
            bit,
            exponent,
            base,
            power,
            square,
            times,
            next,
        }
    }

    /// The tuple that calls the table at row `entry` for the caller `ret`: `base` to an exponent of `bits` bits, as
    /// a power of `g`.
    pub fn call(bus: &Bus, entry: &Expr, ret: &Expr, bits: Expr, base: &Ext) -> Vec<Expr> {
        [
            vec![
                Expr::constant(bus.pw_wire),
                entry.clone(),
                ret.clone(),
                bits,
                Expr::one(),
            ],
            base.coords().to_vec(),
            vec![Expr::one(), Expr::zero(), Expr::zero()],
        ]
        .concat()
    }

    /// The tuple that hands the caller `ret` the power, and the exponent as the word its bits are.
    pub fn returned(bus: &Bus, ret: &Expr, power: &Ext, exponent: &Expr) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.pw_ret), ret.clone()],
            power.coords().to_vec(),
            vec![exponent.clone()],
        ]
        .concat()
    }

    /// Walk `base` to the `exponent`, of `bits` bits, for the caller `ret`. Returns the power.
    ///
    /// # Panics
    ///
    /// If the exponent has more bits.
    pub fn walk(&self, trace: &mut Trace, ret: u64, base: E, exponent: u64, bits: usize) -> E {
        assert!(
            bits > 0 && exponent >> bits == 0,
            "an exponent of the bits the rows take"
        );
        let mut power = E::ONE;
        for i in (0..bits).rev() {
            let bit = exponent >> i & 1 == 1;
            let square = power.square();
            let times = square * base;
            let mut row = trace.row(self.table);
            row.set(&self.ret, ret);
            row.set(&self.cnt, gpow(i as u64 + 1).0);
            row.set(&self.act, 1);
            row.set(&self.cont, u64::from(i > 0));
            row.set(&self.last, u64::from(i == 0));
            row.set(&self.bit, u64::from(bit));
            row.set(&self.exponent, (exponent >> i) >> 1);
            row.set_ext(&self.base, base);
            row.set_ext(&self.power, power);
            row.set_ext(&self.square, square);
            row.set_ext(&self.times, times);
            power = if bit { times } else { square };
            row.set_ext(&self.next, power);
            trace.push(self.table, row);
        }
        power
    }
}
