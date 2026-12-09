//! A child's constraints at the table sumcheck's point in the node: a row a term.
//!
//! The table sumcheck leaves each table its constraints at the point, batched by the powers of `xi`:
//! `sum_i xi^i C_i(e)`, `e` the table's evaluations.
//! A constraint is a sum of terms, each a constant times one or two evaluations, so the sum is a program of
//! multiplications: a row multiplies two values and adds the product, under the term's constant, to a running sum.
//! Between two constraints a row multiplies the running sum by `xi`, which is Horner's rule from the last constraint
//! to the first. At a table's end the row hands the sum out and the next starts from zero.
//!
//! The values are on the relay channel: the child's evaluations by their columns' indices, and beside them `xi` and
//! the constant one, which a term of one evaluation or none multiplies by.
//!
//! Not sound yet: the program, which is the child's kind's, is free values here. It is to be the table's structure
//! columns, whose claims a parent defers.

use verifier::circuit::{Circuit, Count, Direction, Expr, Monomial, TableBuilder, TableKind, gpow};
use verifier::{E, K};

use super::ext::{Ext, define};
use super::{Bus, Relay, Trace, g_inv, next_ids, row_ids};

/// What a row multiplies first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum First {
    /// The running sum: the row is between two constraints, and the other value is `xi`.
    Sum,
    /// The constant one.
    One,
    /// The evaluation of that index among the child's.
    Evaluation(usize),
}

/// A row of a child's program: the two values it multiplies, the second an evaluation or the constant one, the
/// constant the product is under, and whether the row ends its table.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub first: First,
    pub second: Option<usize>,
    pub constant: K,
    pub ends: bool,
}

/// The program of `circuit`'s constraints: each table's from its last constraint to its first.
pub fn program(circuit: &Circuit) -> Vec<Step> {
    let mut steps = Vec::new();
    let mut offset = 0;
    for table in &circuit.tables {
        let start = steps.len();
        for (i, constraint) in table.constraints.iter().enumerate().rev() {
            if i + 1 < table.constraints.len() {
                steps.push(Step {
                    first: First::Sum,
                    second: None,
                    constant: K(1),
                    ends: false,
                });
            }
            for &(monomial, constant) in constraint.terms() {
                let (first, second) = match monomial {
                    Monomial::One => (First::One, None),
                    Monomial::Linear(a) => (First::Evaluation(offset + a), None),
                    Monomial::Quadratic(a, b) => (First::Evaluation(offset + a), Some(offset + b)),
                };
                steps.push(Step {
                    first,
                    second,
                    constant,
                    ends: false,
                });
            }
        }
        // A table of no term still hands out its sum, zero.
        if steps.len() == start {
            steps.push(Step {
                first: First::One,
                second: None,
                constant: K(0),
                ends: false,
            });
        }
        steps.last_mut().expect("a step a table at least").ends = true;
        offset += table.width();
    }
    steps
}

/// The constraints' table.
#[derive(Clone, Debug)]
pub struct Constraints {
    /// Its index among the circuit's tables.
    pub table: usize,
    ret: Expr,
    cnt: Expr,
    act: Expr,
    cont: Expr,
    last: Expr,
    /// The program: the two values' identifiers on the relay channel, the constant, whether the first value is the
    /// running sum, and whether the row ends a table.
    first_id: Expr,
    second_id: Expr,
    constant: Expr,
    fold: Expr,
    ends: Expr,
    /// Which of the child's tables the row is in.
    index: Expr,
    /// Whether the row reads its first value, and whether the next row goes on with the sum or starts from zero.
    fetch: Expr,
    keep: Expr,
    reset: Expr,
    first_reads: Expr,
    second_reads: Expr,
    first: Ext,
    second: Ext,
    product: Ext,
    sum: Ext,
    sum_next: Ext,
}

impl Constraints {
    /// The table, of `rows` rows: one a step of a child's program.
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node constraints", rows);
        let [
            ret,
            cnt,
            act,
            first_id,
            second_id,
            constant,
            index,
            first_reads,
            second_reads,
        ] = [
            "ret",
            "cnt",
            "act",
            "first id",
            "second id",
            "constant",
            "table index",
            "first reads",
            "second reads",
        ]
        .map(|name| t.committed(name));
        let [cont, last, fold, ends, fetch, keep, reset] =
            ["cont", "last", "fold", "ends", "fetch", "keep", "reset"].map(|name| t.boolean(name));
        let [first, second, sum] = ["first", "second", "sum"].map(|name| Ext::committed(&mut t, name));
        let product = define(&mut t, "product", &first.times(&second));
        // A row between two constraints multiplies the running sum, and the product replaces it; another adds its
        // product to it.
        for (own, running) in first.coords().iter().zip(sum.coords()) {
            t.constrain(&(&fold * &(own + &running)));
        }
        let kept = sum.times_base(&(&act + &fold));
        let sum_next = define(&mut t, "sum'", &kept.plus(&product.times_base(&constant)));
        t.constrain(&(&(&fetch + &act) + &fold));
        t.constrain(&(&fold * &first_reads));
        t.constrain(&(&fold * &first_id));
        t.constrain(&(&(&cont * &ends) + &reset));
        t.constrain(&(&(&keep + &cont) + &reset));
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        // The state carries which table the rows are in: the next table's rows are one on.
        let state = |id: Expr, cnt: Expr, index: Expr, sum: [Expr; 2]| {
            [
                vec![c(bus.cn_wire), id, ret.clone(), cnt, act.clone(), index],
                sum.to_vec(),
            ]
            .concat()
        };
        t.pull(
            "constraints: state",
            state(id, cnt.clone(), index.clone(), sum.coords()),
        );
        t.flush(
            Direction::Pull,
            "constraints: first value".into(),
            Relay::at(bus, &first_id, first_reads.clone(), &first),
            Some(&fetch),
        );
        t.flush(
            Direction::Push,
            "constraints: first value back".into(),
            Relay::at(bus, &first_id, &first_reads * gpow(1), &first),
            Some(&fetch),
        );
        t.pull(
            "constraints: second value",
            Relay::at(bus, &second_id, second_reads.clone(), &second),
        );
        t.push(
            "constraints: second value back",
            Relay::at(bus, &second_id, &second_reads * gpow(1), &second),
        );
        t.flush(
            Direction::Push,
            "constraints: next state".into(),
            state(next_id.clone(), &cnt * g_inv(), index.clone(), sum_next.coords()),
            Some(&keep),
        );
        t.flush(
            Direction::Push,
            "constraints: next table's state".into(),
            state(next_id, &cnt * g_inv(), &index * gpow(1), [Expr::zero(), Expr::zero()]),
            Some(&reset),
        );
        t.flush(
            Direction::Push,
            "constraints: table's sum".into(),
            Self::table_sum(bus, &ret, index.clone(), &sum_next),
            Some(&ends),
        );
        t.flush(
            Direction::Push,
            "constraints: return".into(),
            vec![c(bus.cn_ret), ret.clone()],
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
            first_id,
            second_id,
            constant,
            fold,
            ends,
            index,
            fetch,
            keep,
            reset,
            first_reads,
            second_reads,
            first,
            second,
            product,
            sum,
            sum_next,
        }
    }

    /// The tuple that calls the table at row `entry` for the caller `ret`, over `count` steps.
    pub fn call(bus: &Bus, entry: &Expr, ret: &Expr, count: Expr) -> Vec<Expr> {
        vec![
            Expr::constant(bus.cn_wire),
            entry.clone(),
            ret.clone(),
            count,
            Expr::one(),
            Expr::one(),
            Expr::zero(),
            Expr::zero(),
        ]
    }

    /// The tuple that hands the caller `ret` the constraints' sum of its table `index`.
    pub fn table_sum(bus: &Bus, ret: &Expr, index: Expr, sum: &Ext) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.cn_sum), ret.clone(), index],
            sum.coords().to_vec(),
        ]
        .concat()
    }

    /// Walk a child's program for the caller `ret`: `evaluations` are the child's on the relay channel, and
    /// `specials` holds `xi` and the constant one, in that order. Returns each table's sum.
    pub fn walk(
        &self,
        trace: &mut Trace,
        ret: u64,
        steps: &[Step],
        evaluations: &mut Relay,
        specials: &mut Relay,
    ) -> Vec<E> {
        let mut sums = Vec::new();
        let mut sum = E::ZERO;
        for (i, step) in steps.iter().enumerate() {
            let left = (steps.len() - i) as u64;
            let mut row = trace.row(self.table);
            row.set(&self.ret, ret);
            row.set(&self.cnt, gpow(left).0);
            row.set(&self.act, 1);
            row.set(&self.cont, u64::from(left > 1));
            row.set(&self.last, u64::from(left == 1));
            row.set(&self.constant, step.constant.0);
            row.set(&self.ends, u64::from(step.ends));
            row.set(&self.index, gpow(sums.len() as u64).0);
            row.set(&self.keep, u64::from(left > 1 && !step.ends));
            row.set(&self.reset, u64::from(left > 1 && step.ends));
            row.set_ext(&self.sum, sum);
            let fold = step.first == First::Sum;
            row.set(&self.fold, u64::from(fold));
            row.set(&self.fetch, u64::from(!fold));
            let first = match step.first {
                First::Sum => sum,
                First::One => {
                    let (id, reads, value) = specials.read(1);
                    row.set(&self.first_id, id);
                    row.set(&self.first_reads, reads);
                    value
                }
                First::Evaluation(at) => {
                    let (id, reads, value) = evaluations.read(at);
                    row.set(&self.first_id, id);
                    row.set(&self.first_reads, reads);
                    value
                }
            };
            let (id, reads, second) = match (step.second, fold) {
                (Some(at), _) => evaluations.read(at),
                (None, true) => specials.read(0),
                (None, false) => specials.read(1),
            };
            row.set(&self.second_id, id);
            row.set(&self.second_reads, reads);
            let product = first * second;
            row.set_ext(&self.first, first);
            row.set_ext(&self.second, second);
            row.set_ext(&self.product, product);
            sum = if fold { product } else { sum + product * step.constant };
            row.set_ext(&self.sum_next, sum);
            if step.ends {
                sums.push(sum);
                sum = E::ZERO;
            }
            trace.push(self.table, row);
        }
        sums
    }
}
