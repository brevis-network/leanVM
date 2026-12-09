//! A child's constraints and flushes at the table sumcheck's point in the node: a row a multiplication.
//!
//! The table sumcheck leaves each table two kinds of values at the point, in the table's evaluations `e`:
//! its constraints, batched by the powers of `xi`, `sum_i xi^i C_i(e)`; and each of its flushes' leaves, the
//! fingerprint `beta + sum_j w_j coord_j(e)` of the flush's tuple, or `1 + gate (1 + fingerprint)` under a gate.
//! Constraints and coordinates are sums of terms, each a constant times one or two evaluations, so all of it is a
//! program of multiplications.
//!
//! A row multiplies two values and adds the product, under a constant, to one of two running values or to both.
//! The first, the sum, gathers a constraint's terms; between two constraints a row multiplies it by `xi`, which is
//! Horner's rule from a table's last constraint to its first, and at the table's end the row hands it out.
//! The second, the leaf, gathers a flush's fingerprint a coordinate at a time, each under its weight; a coordinate of
//! several terms goes through the sum first. At the flush's end the row hands the leaf out.
//!
//! The values are on the relay channel: the child's evaluations by their columns' indices, and beside them the bus's
//! weights and `beta`, `xi`, and the constant one, which a term of one evaluation or none multiplies by.
//!
//! Not sound yet: the program, which is the child's kind's, is free values here. It is to be the table's structure
//! columns, whose claims a parent defers.

use verifier::circuit::{Circuit, Count, Direction, Expr, Monomial, TableBuilder, TableKind, gpow};
use verifier::layout::BUS_BITS;
use verifier::{E, K};

use super::ext::{Ext, define};
use super::{Bus, Relay, Trace, g_inv, next_ids, row_ids};

/// The values beside a child's evaluations, by their place among them: the bus's weights past the first and `beta`,
/// as the sampling loop draws them, then the first weight, `xi` and the constant one.
pub const SPECIALS: usize = (1 << BUS_BITS) + 3;
const BETA: usize = (1 << BUS_BITS) - 1;
const XI: usize = (1 << BUS_BITS) + 1;
const ONE: usize = (1 << BUS_BITS) + 2;

/// The place of the bus's weight `j`.
const fn weight(j: usize) -> usize {
    if j == 0 { 1 << BUS_BITS } else { j - 1 }
}

/// A value a row reads on the relay channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Value {
    /// The evaluation of that index among the child's.
    Evaluation(usize),
    /// The value of that place beside them.
    Special(usize),
}

/// What a row multiplies first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum First {
    /// The running sum.
    Sum,
    /// The running leaf.
    Leaf,
    /// A value it reads.
    Read(Value),
}

/// What a row hands out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ends {
    Nothing,
    /// Its table's constraints, the sum.
    Table,
    /// A flush's leaf.
    Flush,
}

/// A row of a child's program: the two values it multiplies; the constants the product is added under, to the sum
/// and to the leaf; whether each goes on from its value or from zero; and what the row hands out.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub first: First,
    pub second: Value,
    pub to_sum: K,
    pub to_leaf: K,
    pub keep_sum: bool,
    pub keep_leaf: bool,
    pub ends: Ends,
}

impl Step {
    const fn new(first: First, second: Value) -> Self {
        Self {
            first,
            second,
            to_sum: K(0),
            to_leaf: K(0),
            keep_sum: true,
            keep_leaf: true,
            ends: Ends::Nothing,
        }
    }
}

/// A term's two values: the constant one stands for an evaluation it lacks.
fn operands(monomial: Monomial, offset: usize) -> (Value, Value) {
    let one = Value::Special(ONE);
    match monomial {
        Monomial::One => (one, one),
        Monomial::Linear(a) => (Value::Evaluation(offset + a), one),
        Monomial::Quadratic(a, b) => (Value::Evaluation(offset + a), Value::Evaluation(offset + b)),
    }
}

/// The program of `circuit`'s flushes and constraints: a table at a time, its flushes' leaves, then its constraints
/// from the last to the first.
pub fn program(circuit: &Circuit) -> Vec<Step> {
    let one = Value::Special(ONE);
    let mut steps = Vec::new();
    let mut offset = 0;
    for table in &circuit.tables {
        for flush in &table.flushes {
            let start = steps.len();
            for (j, coord) in flush.coords.iter().enumerate() {
                let under = Value::Special(weight(j));
                match coord.terms() {
                    [] => {}
                    // A coordinate of one evaluation or none goes under its weight at once.
                    &[(monomial, constant)] if !matches!(monomial, Monomial::Quadratic(..)) => {
                        let (value, _) = operands(monomial, offset);
                        steps.push(Step {
                            to_leaf: constant,
                            ..Step::new(First::Read(value), under)
                        });
                    }
                    terms => {
                        for (i, &(monomial, constant)) in terms.iter().enumerate() {
                            let (first, second) = operands(monomial, offset);
                            steps.push(Step {
                                to_sum: constant,
                                keep_sum: i > 0,
                                ..Step::new(First::Read(first), second)
                            });
                        }
                        steps.push(Step {
                            to_leaf: K(1),
                            ..Step::new(First::Sum, under)
                        });
                    }
                }
            }
            // The fingerprint is `beta` more; a gate takes one more than it, times the gate, plus one.
            let plus = |second: Value| Step {
                to_leaf: K(1),
                ..Step::new(First::Read(one), second)
            };
            steps.push(plus(Value::Special(BETA)));
            if let Some(gate) = flush.gate {
                steps.push(plus(one));
                steps.push(Step {
                    to_leaf: K(1),
                    keep_leaf: false,
                    ..Step::new(First::Leaf, Value::Evaluation(offset + gate))
                });
                steps.push(plus(one));
            }
            steps[start].keep_leaf = false;
            steps.last_mut().expect("a flush's steps").ends = Ends::Flush;
        }
        let start = steps.len();
        for (i, constraint) in table.constraints.iter().enumerate().rev() {
            if i + 1 < table.constraints.len() {
                steps.push(Step {
                    to_sum: K(1),
                    keep_sum: false,
                    ..Step::new(First::Sum, Value::Special(XI))
                });
            }
            for &(monomial, constant) in constraint.terms() {
                let (first, second) = operands(monomial, offset);
                steps.push(Step {
                    to_sum: constant,
                    ..Step::new(First::Read(first), second)
                });
            }
        }
        // A table of no term still hands out its sum, zero.
        if steps.len() == start {
            steps.push(Step::new(First::Read(one), one));
        }
        steps[start].keep_sum = false;
        steps.last_mut().expect("a table's steps").ends = Ends::Table;
        offset += table.width();
    }
    steps
}

/// The program's table.
#[derive(Clone, Debug)]
pub struct Constraints {
    /// Its index among the circuit's tables.
    pub table: usize,
    ret: Expr,
    cnt: Expr,
    act: Expr,
    cont: Expr,
    last: Expr,
    /// The program: the two values' identifiers on the relay channel; the two constants; whether the first value is
    /// the sum or the leaf; whether each goes on from its value; and whether the row ends a table or a flush.
    first_id: Expr,
    second_id: Expr,
    to_sum: Expr,
    to_leaf: Expr,
    fold: Expr,
    fold_leaf: Expr,
    keep_sum: Expr,
    keep_leaf: Expr,
    ends: Expr,
    emits: Expr,
    /// Which of the child's tables the row is in, and which of its flushes.
    index: Expr,
    flush: Expr,
    /// Whether the row reads its first value, and which state the next row takes.
    fetch: Expr,
    keep: Expr,
    reset: Expr,
    hop: Expr,
    first_reads: Expr,
    second_reads: Expr,
    first: Ext,
    second: Ext,
    product: Ext,
    sum: Ext,
    sum_next: Ext,
    leaf: Ext,
    leaf_next: Ext,
}

impl Constraints {
    /// The table, of `rows` rows: one a step of a child's program.
    #[allow(clippy::too_many_lines)]
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node constraints", rows);
        let [
            ret,
            cnt,
            act,
            first_id,
            second_id,
            to_sum,
            to_leaf,
            index,
            flush,
            first_reads,
            second_reads,
        ] = [
            "ret",
            "cnt",
            "act",
            "first id",
            "second id",
            "to sum",
            "to leaf",
            "table index",
            "flush index",
            "first reads",
            "second reads",
        ]
        .map(|name| t.committed(name));
        let [
            cont,
            last,
            fold,
            fold_leaf,
            keep_sum,
            keep_leaf,
            ends,
            emits,
            fetch,
            keep,
            reset,
            hop,
        ] = [
            "cont",
            "last",
            "fold",
            "fold leaf",
            "keep sum",
            "keep leaf",
            "ends",
            "emits",
            "fetch",
            "keep",
            "reset",
            "hop",
        ]
        .map(|name| t.boolean(name));
        let [first, second, sum, leaf] = ["first", "second", "sum", "leaf"].map(|name| Ext::committed(&mut t, name));
        let product = define(&mut t, "product", &first.times(&second));
        // The first value is the sum, the leaf, or a value the row reads.
        for ((own, running), gathered) in first.coords().iter().zip(sum.coords()).zip(leaf.coords()) {
            t.constrain(&(&fold * &(own + &running)));
            t.constrain(&(&fold_leaf * &(own + &gathered)));
        }
        t.constrain(&(&(&(&fetch + &act) + &fold) + &fold_leaf));
        for unread in [&first_reads, &first_id] {
            t.constrain(&(&(&fold + &fold_leaf) * unread));
        }
        // The product goes to the sum and to the leaf, each under its constant, each from its value or from zero.
        let sum_next = define(
            &mut t,
            "sum'",
            &sum.times_base(&keep_sum).plus(&product.times_base(&to_sum)),
        );
        let leaf_next = define(
            &mut t,
            "leaf'",
            &leaf.times_base(&keep_leaf).plus(&product.times_base(&to_leaf)),
        );
        // The next row is in the same table and flush, or the next table, or the next flush.
        t.constrain(&(&(&cont * &ends) + &reset));
        t.constrain(&(&(&cont * &emits) + &hop));
        t.constrain(&(&(&(&keep + &cont) + &reset) + &hop));
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let state = |id: Expr, cnt: Expr, index: Expr, flush: Expr, sum: &Ext, leaf: &Ext| {
            [
                vec![c(bus.cn_wire), id, ret.clone(), cnt, act.clone(), index, flush],
                sum.coords().to_vec(),
                leaf.coords().to_vec(),
            ]
            .concat()
        };
        t.pull(
            "program: state",
            state(id, cnt.clone(), index.clone(), flush.clone(), &sum, &leaf),
        );
        t.flush(
            Direction::Pull,
            "program: first value".into(),
            Relay::at(bus, &first_id, first_reads.clone(), &first),
            Some(&fetch),
        );
        t.flush(
            Direction::Push,
            "program: first value back".into(),
            Relay::at(bus, &first_id, &first_reads * gpow(1), &first),
            Some(&fetch),
        );
        t.pull(
            "program: second value",
            Relay::at(bus, &second_id, second_reads.clone(), &second),
        );
        t.push(
            "program: second value back",
            Relay::at(bus, &second_id, &second_reads * gpow(1), &second),
        );
        let left = &cnt * g_inv();
        for (gate, label, next_index, next_flush) in [
            (&keep, "program: next state", index.clone(), flush.clone()),
            (&reset, "program: next table's state", &index * gpow(1), flush.clone()),
            (&hop, "program: next flush's state", index.clone(), &flush * gpow(1)),
        ] {
            t.flush(
                Direction::Push,
                label.into(),
                state(
                    next_id.clone(),
                    left.clone(),
                    next_index,
                    next_flush,
                    &sum_next,
                    &leaf_next,
                ),
                Some(gate),
            );
        }
        t.flush(
            Direction::Push,
            "program: table's sum".into(),
            Self::table_sum(bus, &ret, index.clone(), &sum_next),
            Some(&ends),
        );
        t.flush(
            Direction::Push,
            "program: flush's leaf".into(),
            Self::flush_leaf(bus, &ret, flush.clone(), &leaf_next),
            Some(&emits),
        );
        t.flush(
            Direction::Push,
            "program: return".into(),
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
            to_sum,
            to_leaf,
            fold,
            fold_leaf,
            keep_sum,
            keep_leaf,
            ends,
            emits,
            index,
            flush,
            fetch,
            keep,
            reset,
            hop,
            first_reads,
            second_reads,
            first,
            second,
            product,
            sum,
            sum_next,
            leaf,
            leaf_next,
        }
    }

    /// The tuple that calls the table at row `entry` for the caller `ret`, over `count` steps.
    pub fn call(bus: &Bus, entry: &Expr, ret: &Expr, count: Expr) -> Vec<Expr> {
        [
            vec![
                Expr::constant(bus.cn_wire),
                entry.clone(),
                ret.clone(),
                count,
                Expr::one(),
                Expr::one(),
                Expr::one(),
            ],
            vec![Expr::zero(); 4],
        ]
        .concat()
    }

    /// The tuple that hands the caller `ret` the constraints' sum of its table `index`.
    pub fn table_sum(bus: &Bus, ret: &Expr, index: Expr, sum: &Ext) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.cn_sum), ret.clone(), index],
            sum.coords().to_vec(),
        ]
        .concat()
    }

    /// The tuple that hands the caller `ret` the leaf of its flush `index`.
    pub fn flush_leaf(bus: &Bus, ret: &Expr, index: Expr, leaf: &Ext) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.cn_leaf), ret.clone(), index],
            leaf.coords().to_vec(),
        ]
        .concat()
    }

    /// Walk a child's program for the caller `ret`: `evaluations` are the child's on the relay channel, and
    /// `specials` the values beside them. Returns each table's sum and each flush's leaf.
    pub fn walk(
        &self,
        trace: &mut Trace,
        ret: u64,
        steps: &[Step],
        evaluations: &mut Relay,
        specials: &mut Relay,
    ) -> (Vec<E>, Vec<E>) {
        let (mut sums, mut leaves) = (Vec::new(), Vec::new());
        let (mut sum, mut leaf) = (E::ZERO, E::ZERO);
        let mut read = |value: Value| match value {
            Value::Evaluation(at) => evaluations.read(at),
            Value::Special(at) => specials.read(at),
        };
        for (i, step) in steps.iter().enumerate() {
            let left = (steps.len() - i) as u64;
            let more = left > 1;
            let mut row = trace.row(self.table);
            row.set(&self.ret, ret);
            row.set(&self.cnt, gpow(left).0);
            row.set(&self.act, 1);
            row.set(&self.cont, u64::from(more));
            row.set(&self.last, u64::from(!more));
            row.set(&self.to_sum, step.to_sum.0);
            row.set(&self.to_leaf, step.to_leaf.0);
            row.set(&self.keep_sum, u64::from(step.keep_sum));
            row.set(&self.keep_leaf, u64::from(step.keep_leaf));
            row.set(&self.ends, u64::from(step.ends == Ends::Table));
            row.set(&self.emits, u64::from(step.ends == Ends::Flush));
            row.set(&self.index, gpow(sums.len() as u64).0);
            row.set(&self.flush, gpow(leaves.len() as u64).0);
            row.set(&self.keep, u64::from(more && step.ends == Ends::Nothing));
            row.set(&self.reset, u64::from(more && step.ends == Ends::Table));
            row.set(&self.hop, u64::from(more && step.ends == Ends::Flush));
            row.set_ext(&self.sum, sum);
            row.set_ext(&self.leaf, leaf);
            row.set(&self.fold, u64::from(step.first == First::Sum));
            row.set(&self.fold_leaf, u64::from(step.first == First::Leaf));
            let first = match step.first {
                First::Sum => sum,
                First::Leaf => leaf,
                First::Read(value) => {
                    let (id, reads, value) = read(value);
                    row.set(&self.fetch, 1);
                    row.set(&self.first_id, id);
                    row.set(&self.first_reads, reads);
                    value
                }
            };
            let (id, reads, second) = read(step.second);
            row.set(&self.second_id, id);
            row.set(&self.second_reads, reads);
            let product = first * second;
            row.set_ext(&self.first, first);
            row.set_ext(&self.second, second);
            row.set_ext(&self.product, product);
            sum = if step.keep_sum { sum } else { E::ZERO } + product * step.to_sum;
            leaf = if step.keep_leaf { leaf } else { E::ZERO } + product * step.to_leaf;
            row.set_ext(&self.sum_next, sum);
            row.set_ext(&self.leaf_next, leaf);
            match step.ends {
                Ends::Nothing => {}
                Ends::Table => sums.push(sum),
                Ends::Flush => leaves.push(leaf),
            }
            trace.push(self.table, row);
        }
        (sums, leaves)
    }
}
