//! Numbers in the node: a row a number of a child's shape, as its bits, as a word and as a power of `g`.
//!
//! The field has characteristic two, so the node counts in exponents: a number `n` is `g^n`, and a sum of numbers a
//! product. A proof gives its parameters as words, `sum_i b_i x^i` of a number's bits `b_i`, which is
//! `sum_i b_i g^i` since `g` is `x`. A row holds a number's bits and both forms of it, each bound to the bits: who
//! takes the power takes a number below `2^32`.
//!
//! A child's first rows are its parameters, the first scalars of its transcript: a row reads its word there, the
//! scalar's high half zero. Every row puts its power on the relay channel, for the rows that derive the child's
//! shape.
//!
//! How many parameters a child has is its kind's to say: the child's row reads it in the kind's header.

use verifier::circuit::{Count, Direction, Expr, PARAM_BITS, TableBuilder, TableKind};

use super::gpow;
use verifier::{E, K};

use super::ext::Ext;
use super::transcript::{Grind, Sponge, Tr};
use super::{Bus, Relay, Trace, g_inv, next_ids, row_ids};

/// Bits of a number.
const BITS: usize = PARAM_BITS as usize;

/// The numbers' table.
#[derive(Clone, Debug)]
pub struct Numbers {
    /// Its index among the circuit's tables.
    pub table: usize,
    ret: Expr,
    cnt: Expr,
    act: Expr,
    cont: Expr,
    last: Expr,
    /// Whether the number is a parameter; how many parameters are left, this one among them, as a power of `g`; and
    /// how many past the row.
    param: Expr,
    params: Expr,
    params_next: Expr,
    /// The scalar a parameter's row reads; where the row's power goes on the relay channel, and how often it is
    /// read there.
    sid: Expr,
    rid: Expr,
    reads: Expr,
    bits: [Expr; BITS],
    /// `g` to the number's bits up to bit `i + 1`: the last is the power.
    powers: Vec<Expr>,
}

impl Numbers {
    /// The table, of `rows` rows: one a number of a child.
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node numbers", rows);
        let [ret, cnt, act, params, params_next, sid, rid, reads] = [
            "ret",
            "cnt",
            "act",
            "parameters left",
            "parameters left'",
            "sid",
            "rid",
            "reads",
        ]
        .map(|name| t.committed(name));
        let [cont, last, param] = ["cont", "last", "param"].map(|name| t.boolean(name));
        // A row goes on or is its loop's last, and not both.
        t.constrain(&(&(&act + &cont) + &last));
        let bits: [Expr; BITS] = std::array::from_fn(|i| t.boolean(format!("bit {i}")));
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));
        // The word, and the power a bit at a time: bit `i` set multiplies by `g^(2^i)`.
        let word = (bits.iter().enumerate()).fold(Expr::zero(), |sum, (i, bit)| &sum + &(bit * K(1 << i)));
        let factor = |i: usize| &act + &(&bits[i] * (gpow(1 << i) + K(1)));
        let mut powers = Vec::with_capacity(BITS - 1);
        let mut power = factor(0);
        for i in 1..BITS {
            let next = t.committed(format!("power {i}"));
            t.constrain(&(&(&power * &factor(i)) + &next));
            powers.push(next.clone());
            power = next;
        }
        // The parameters come first: a row that is none has none left, a parameter's row leaves one less, and the
        // last row leaves none.
        t.constrain(&(&(&act + &param) * &(&params + &act)));
        t.constrain(&(&(&params * &(&act + &(&param * (g_inv() + K(1))))) + &params_next));
        t.constrain(&(&last * &(&params_next + &act)));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let state = |id: Expr, cnt: Expr, params: Expr, sid: Expr, rid: Expr| {
            vec![c(bus.nm_wire), id, ret.clone(), cnt, act.clone(), params, sid, rid]
        };
        t.pull(
            "numbers: state",
            state(id, cnt.clone(), params.clone(), sid.clone(), rid.clone()),
        );
        t.flush(
            Direction::Push,
            "numbers: next state".into(),
            state(
                next_id,
                &cnt * g_inv(),
                params_next.clone(),
                &sid * gpow(1),
                &rid * gpow(1),
            ),
            Some(&cont),
        );
        t.flush(
            Direction::Pull,
            "numbers: a parameter".into(),
            vec![c(bus.scalar), sid.clone(), word, Expr::zero()],
            Some(&param),
        );
        let value = Ext(power, Expr::zero());
        t.push("numbers: out", Relay::at(bus, &rid, Expr::one(), &value));
        t.pull("numbers: back", Relay::at(bus, &rid, reads.clone(), &value));
        t.flush(
            Direction::Push,
            "numbers: return".into(),
            Self::returned(bus, &ret),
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
            param,
            params,
            params_next,
            sid,
            rid,
            reads,
            bits,
            powers,
        }
    }

    /// The tuple that calls the table at row `entry` for the caller `ret`, over `count` numbers of which the first
    /// `params` are parameters, both powers of `g`: the parameters are the transcript's scalars from `sid` on, and
    /// the numbers' powers go on the relay channel from the identifier `rid` on.
    pub fn call(bus: &Bus, entry: &Expr, ret: &Expr, count: Expr, params: Expr, sid: Expr, rid: Expr) -> Vec<Expr> {
        vec![
            Expr::constant(bus.nm_wire),
            entry.clone(),
            ret.clone(),
            count,
            Expr::one(),
            params,
            sid,
            rid,
        ]
    }

    /// The tuple the rows return to the caller `ret`.
    pub fn returned(bus: &Bus, ret: &Expr) -> Vec<Expr> {
        vec![Expr::constant(bus.nm_ret), ret.clone()]
    }

    /// Walk a child's `numbers` for the caller `ret`: the first `params` are its parameters, which the rows absorb
    /// into its transcript as `next` gives them. Returns the numbers' powers on the relay channel, their
    /// identifiers from exponent `rid` on, read by no row yet.
    ///
    /// # Panics
    ///
    /// If a number has more bits than a row, or a parameter is not the scalar the proof leads with.
    #[allow(clippy::too_many_arguments)]
    pub fn walk(
        &self,
        tr: &Tr,
        grind: &Grind,
        trace: &mut Trace,
        sponge: &mut Sponge,
        next: &mut dyn FnMut() -> E,
        ret: u64,
        numbers: &[u64],
        params: usize,
        rid: u64,
    ) -> Relay {
        let mut values = Vec::with_capacity(numbers.len());
        for (j, &number) in numbers.iter().enumerate() {
            assert!(number >> BITS == 0, "a number of the bits a row holds");
            let left = (numbers.len() - j) as u64;
            let is_param = j < params;
            let mut row = trace.row(self.table);
            row.set(&self.ret, ret);
            row.set(&self.cnt, gpow(left).0);
            row.set(&self.act, 1);
            row.set(&self.cont, u64::from(left > 1));
            row.set(&self.last, u64::from(left == 1));
            row.set(&self.param, u64::from(is_param));
            row.set(&self.params, gpow(params.saturating_sub(j) as u64).0);
            row.set(&self.params_next, gpow(params.saturating_sub(j + 1) as u64).0);
            row.set(&self.sid, sponge.scalar_id(j as u64));
            row.set(&self.rid, gpow(rid + j as u64).0);
            if is_param {
                let scalar = next();
                assert_eq!(scalar, E::new(number, 0), "parameter {j}, as the proof leads with it");
                tr.absorb(grind, trace, sponge, scalar, false);
            }
            let mut power = K(1);
            for (i, bit) in self.bits.iter().enumerate() {
                let set = number >> i & 1;
                row.set(bit, set);
                if set == 1 {
                    power = power * gpow(1 << i);
                }
                if i > 0 {
                    row.set(&self.powers[i - 1], power.0);
                }
            }
            assert_eq!(power, gpow(number), "the power its bits give");
            trace.push(self.table, row);
            values.push(E::from(power));
        }
        Relay::new(rid, values)
    }

    /// Close the numbers once every reader has read: the rows, the first at `first_row`, take their powers back
    /// under the counts their readers left.
    pub fn close(&self, trace: &mut Trace, relay: &Relay, first_row: usize) {
        for j in 0..relay.values.len() {
            trace.row_mut(self.table, first_row + j).set(&self.reads, relay.left(j));
        }
    }
}
