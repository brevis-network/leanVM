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

/// The values beside a child's evaluations, by their place among them: one more than `beta`; the bus's weights past
/// the first and `beta`, as the sampling loop draws them; then the first weight, `xi` and the constant one.
pub const SPECIALS: usize = (1 << BUS_BITS) + 4;
pub const ONE_BETA: usize = 0;
pub const BETA: usize = 1 << BUS_BITS;
pub const XI: usize = (1 << BUS_BITS) + 2;
const ONE: usize = (1 << BUS_BITS) + 3;

/// The place of the bus's weight `j`.
const fn weight(j: usize) -> usize {
    if j == 0 { (1 << BUS_BITS) + 1 } else { j }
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
    /// Whether the row is the first of a table's constraints: the sum is then the table's seed.
    pub starts: bool,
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
            starts: false,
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

/// The program of `circuit`'s flushes: each flush's leaf, a table at a time, less what the flush's row adds.
/// A flush with no gate hands out its fingerprint less `beta`, the coordinates under their weights; a gated one
/// `gate (1 + fingerprint)`, its leaf less one.
pub fn flushes(circuit: &Circuit) -> Vec<Step> {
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
            // A gate multiplies one more than the fingerprint, which is `beta` more than the coordinates' sum.
            assert!(steps.len() > start, "a flush of a coordinate at least");
            if let Some(gate) = flush.gate {
                steps.push(Step {
                    to_leaf: K(1),
                    ..Step::new(First::Read(one), Value::Special(ONE_BETA))
                });
                steps.push(Step {
                    to_leaf: K(1),
                    keep_leaf: false,
                    ..Step::new(First::Leaf, Value::Evaluation(offset + gate))
                });
            }
            steps[start].keep_leaf = false;
            steps.last_mut().expect("a flush's steps").ends = Ends::Flush;
        }
        offset += table.width();
    }
    steps
}

/// The program of `circuit`'s constraints: a table at a time, from its last constraint to its first, by Horner's
/// rule from a seed the table is given. A table of constraints `C_0 .. C_(n-1)` hands out
/// `sum_i xi^i C_i + xi^n seed`.
pub fn constraints(circuit: &Circuit) -> Vec<Step> {
    let one = Value::Special(ONE);
    let mut steps = Vec::new();
    let mut offset = 0;
    for table in &circuit.tables {
        let start = steps.len();
        for constraint in table.constraints.iter().rev() {
            steps.push(Step {
                to_sum: K(1),
                keep_sum: false,
                ..Step::new(First::Sum, Value::Special(XI))
            });
            for &(monomial, constant) in constraint.terms() {
                let (first, second) = operands(monomial, offset);
                steps.push(Step {
                    to_sum: constant,
                    ..Step::new(First::Read(first), second)
                });
            }
        }
        // A table of no constraint hands its seed on.
        if steps.len() == start {
            steps.push(Step::new(First::Read(one), one));
        }
        steps[start].starts = true;
        steps.last_mut().expect("a table's steps").ends = Ends::Table;
        offset += table.width();
    }
    steps
}

/// A table that runs a program: the constraints', or the flushes'.
#[derive(Clone, Debug)]
pub struct Program {
    /// Its index among the circuit's tables.
    pub table: usize,
    ret: Expr,
    cnt: Expr,
    act: Expr,
    cont: Expr,
    last: Expr,
    /// The program: the two values' identifiers on the relay channel; the sum's constant; whether the first value
    /// is the sum; whether the sum goes on from its value; and whether the row hands a value out.
    first_id: Expr,
    second_id: Expr,
    to_sum: Expr,
    fold: Expr,
    keep_sum: Expr,
    hands: Expr,
    /// Which table of the child's the row is in, or which flush.
    index: Expr,
    /// Whether the row reads its first value, and whether the next row is in the same table or flush.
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
    /// The flushes' table has the leaf too.
    leaf: Option<LeafCells>,
    /// The constraints' table has whether the row is a table's first, where the sum is the table's seed.
    starts: Option<Expr>,
}

/// The cells of the second running value: its constant, whether the first value is it, whether it goes on from its
/// value, and the value before and after the row.
#[derive(Clone, Debug)]
struct LeafCells {
    to_leaf: Expr,
    fold: Expr,
    keep: Expr,
    value: Ext,
    next: Ext,
}

impl Program {
    /// The table, of `rows` rows: one a step of a child's program, the constraints' or, with `leaves`, the
    /// flushes'.
    #[allow(clippy::too_many_lines)]
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count, leaves: bool) -> Self {
        let (name, wire, back) = if leaves {
            ("node flush program", bus.cf_wire, bus.cf_ret)
        } else {
            ("node constraint program", bus.cn_wire, bus.cn_ret)
        };
        let mut t = TableBuilder::new(name, rows);
        let [
            ret,
            cnt,
            act,
            first_id,
            second_id,
            to_sum,
            index,
            first_reads,
            second_reads,
        ] = [
            "ret",
            "cnt",
            "act",
            "first id",
            "second id",
            "to sum",
            "index",
            "first reads",
            "second reads",
        ]
        .map(|name| t.committed(name));
        let [cont, last, fold, keep_sum, hands, fetch, keep, reset] =
            ["cont", "last", "fold", "keep sum", "hands", "fetch", "keep", "reset"].map(|name| t.boolean(name));
        let [first, second, sum] = ["first", "second", "sum"].map(|name| Ext::committed(&mut t, name));
        let product = define(&mut t, "product", &first.times(&second));
        // The first value is the sum, the leaf where the table has one, or a value the row reads.
        for (own, running) in first.coords().iter().zip(sum.coords()) {
            t.constrain(&(&fold * &(own + &running)));
        }
        let sum_next = define(
            &mut t,
            "sum'",
            &sum.times_base(&keep_sum).plus(&product.times_base(&to_sum)),
        );
        let leaf = leaves.then(|| {
            let to_leaf = t.committed("to leaf");
            let [fold_leaf, keep_leaf] = ["fold leaf", "keep leaf"].map(|name| t.boolean(name));
            let value = Ext::committed(&mut t, "leaf");
            for (own, gathered) in first.coords().iter().zip(value.coords()) {
                t.constrain(&(&fold_leaf * &(own + &gathered)));
            }
            let next = define(
                &mut t,
                "leaf'",
                &value.times_base(&keep_leaf).plus(&product.times_base(&to_leaf)),
            );
            LeafCells {
                to_leaf,
                fold: fold_leaf,
                keep: keep_leaf,
                value,
                next,
            }
        });
        let starts = (!leaves).then(|| t.boolean("starts"));
        let folds = leaf.as_ref().map_or(fold.clone(), |l| &fold + &l.fold);
        t.constrain(&(&(&fetch + &act) + &folds));
        for unread in [&first_reads, &first_id] {
            t.constrain(&(&folds * unread));
        }
        // The next row is in the same table or flush, or the next.
        t.constrain(&(&(&cont * &hands) + &reset));
        t.constrain(&(&(&keep + &cont) + &reset));
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let state = |id: Expr, cnt: Expr, index: Expr, sum: &Ext, leaf: Option<&Ext>| {
            [
                vec![c(wire), id, ret.clone(), cnt, act.clone(), index],
                sum.coords().to_vec(),
                leaf.map_or(Vec::new(), |l| l.coords().to_vec()),
            ]
            .concat()
        };
        // A table's first row takes its sum from the table's seed, not from the row before.
        let carried = starts
            .as_ref()
            .map_or(sum.clone(), |starts| sum.times_base(&(&act + starts)));
        t.pull(
            "program: state",
            state(
                id,
                cnt.clone(),
                index.clone(),
                &carried,
                leaf.as_ref().map(|l| &l.value),
            ),
        );
        if let Some(starts) = &starts {
            t.flush(
                Direction::Pull,
                "program: table's seed".into(),
                Self::table_seed(bus, &ret, index.clone(), &sum),
                Some(starts),
            );
        }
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
        // The next table's rows start from its seed: the state carries no sum to them.
        let nothing = Ext::zero();
        let to_next_unit = if leaves { &sum_next } else { &nothing };
        for (gate, label, next_index, carried) in [
            (&keep, "program: next state", index.clone(), &sum_next),
            (&reset, "program: next unit's state", &index * gpow(1), to_next_unit),
        ] {
            t.flush(
                Direction::Push,
                label.into(),
                state(
                    next_id.clone(),
                    left.clone(),
                    next_index,
                    carried,
                    leaf.as_ref().map(|l| &l.next),
                ),
                Some(gate),
            );
        }
        // A table's constraints, or a flush's leaf, to the row that takes it.
        let handed = match &leaf {
            None => Self::table_sum(bus, &ret, index.clone(), &sum_next),
            Some(l) => Self::flush_leaf(bus, &ret, index.clone(), &l.next),
        };
        t.flush(Direction::Push, "program: a value out".into(), handed, Some(&hands));
        t.flush(
            Direction::Push,
            "program: return".into(),
            vec![c(back), ret.clone()],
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
            fold,
            keep_sum,
            hands,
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
            leaf,
            starts,
        }
    }

    /// The tuple that calls the constraints' table, or with `leaves` the flushes', at row `entry` for the caller
    /// `ret`, over `count` steps.
    pub fn call(bus: &Bus, leaves: bool, entry: &Expr, ret: &Expr, count: Expr) -> Vec<Expr> {
        let (wire, values) = if leaves { (bus.cf_wire, 4) } else { (bus.cn_wire, 2) };
        [
            vec![
                Expr::constant(wire),
                entry.clone(),
                ret.clone(),
                count,
                Expr::one(),
                Expr::one(),
            ],
            vec![Expr::zero(); values],
        ]
        .concat()
    }

    /// The tuple the constraints' table, or with `leaves` the flushes', returns to the caller `ret`.
    pub fn returned(bus: &Bus, leaves: bool, ret: &Expr) -> Vec<Expr> {
        let back = if leaves { bus.cf_ret } else { bus.cn_ret };
        vec![Expr::constant(back), ret.clone()]
    }

    /// The tuple that gives the rows of the caller `ret` the seed of its table `index`.
    pub fn table_seed(bus: &Bus, ret: &Expr, index: Expr, seed: &Ext) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.cn_seed), ret.clone(), index],
            seed.coords().to_vec(),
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

    /// Walk a child's program for the caller `ret`: `evaluations` are the child's on the relay channel, `specials`
    /// the values beside them, and `seeds` each table's seed, for the constraints' program.
    /// Returns what the rows hand out: each table's sum, or each flush's leaf.
    ///
    /// # Panics
    ///
    /// If the program is not the table's: a step of the leaf on the constraints' table, or the other way.
    pub fn walk(
        &self,
        trace: &mut Trace,
        ret: u64,
        steps: &[Step],
        evaluations: &mut Relay,
        specials: &mut Relay,
        seeds: &[E],
    ) -> Vec<E> {
        let mut handed = Vec::new();
        let (mut sum, mut leaf) = (E::ZERO, E::ZERO);
        let mut read = |value: Value| match value {
            Value::Evaluation(at) => evaluations.read(at),
            Value::Special(at) => specials.read(at),
        };
        let own = if self.leaf.is_some() { Ends::Flush } else { Ends::Table };
        for (i, step) in steps.iter().enumerate() {
            let left = (steps.len() - i) as u64;
            let more = left > 1;
            assert!(
                step.ends == Ends::Nothing || step.ends == own,
                "a step of the table's program"
            );
            let hands = step.ends == own;
            let mut row = trace.row(self.table);
            row.set(&self.ret, ret);
            row.set(&self.cnt, gpow(left).0);
            row.set(&self.act, 1);
            row.set(&self.cont, u64::from(more));
            row.set(&self.last, u64::from(!more));
            row.set(&self.to_sum, step.to_sum.0);
            row.set(&self.keep_sum, u64::from(step.keep_sum));
            row.set(&self.hands, u64::from(hands));
            row.set(&self.index, gpow(handed.len() as u64).0);
            row.set(&self.keep, u64::from(more && !hands));
            row.set(&self.reset, u64::from(more && hands));
            if let Some(starts) = &self.starts {
                row.set(starts, u64::from(step.starts));
                if step.starts {
                    sum = seeds[handed.len()];
                }
            } else {
                assert!(!step.starts, "a step of the flushes' program");
            }
            row.set_ext(&self.sum, sum);
            row.set(&self.fold, u64::from(step.first == First::Sum));
            if let Some(l) = &self.leaf {
                row.set(&l.to_leaf, step.to_leaf.0);
                row.set(&l.keep, u64::from(step.keep_leaf));
                row.set(&l.fold, u64::from(step.first == First::Leaf));
                row.set_ext(&l.value, leaf);
            } else {
                assert!(
                    step.first != First::Leaf && step.to_leaf == K(0),
                    "a step of the constraints' program"
                );
            }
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
            if let Some(l) = &self.leaf {
                row.set_ext(&l.next, leaf);
            }
            if hands {
                handed.push(if self.leaf.is_some() { leaf } else { sum });
            }
            trace.push(self.table, row);
        }
        handed
    }
}
