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
//! The flushes' table runs a third kind of unit: a child's structure columns at the point. A structure column is a
//! sum of terms, each a constant times a function of the row's low bits times a power of `g` in the bits above.
//! At the point a term is the constant times two values: `eq` of the point's low coordinates and a pattern of bits,
//! which a unit builds from the pattern one bit shorter and puts on the relay channel for every term that has it;
//! and the product, up to the table's height, of the factors of the power of `g`, which the rows of another table
//! put there by height. A column's unit sums its terms, adds the evaluation the proof gave, and must end in zero.
//!
//! And a fourth: what a block's padding rows add to what its table owes the bus. A flush's leaf, plus one, on a
//! padding row is a polynomial in the table's structure columns, the other columns at their padding values: its
//! sum over the padding rows is each monomial's sum there, which the rows of another table scan, under `beta` and
//! the bus's weights. A flush's unit sums those and hands the sum to the flush's row.
//!
//! And a fifth: the child's tables' rows, from its numbers. A table's rows are a count of the kind's parameters,
//! and the node counts in powers of `g`: a sum of counts is a product of their powers, a count times a constant a
//! power of its power, each multiplication a unit that puts its product on the relay channel. A quotient by a
//! constant is a number the prover gives, with its remainder, which a unit that must end in zero binds.
//!
//! Not sound yet: the program, which is the child's kind's, is free values here. It is to be the table's structure
//! columns, whose claims a parent defers.

use std::collections::BTreeMap;

use verifier::circuit::{
    Circuit, CircuitKind, Column, Count, Direction, Expr, Monomial, PARAM_BITS, Structure, TableBuilder, TableKind,
    gpow,
};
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Value {
    /// The evaluation of that index among the child's.
    Evaluation(usize),
    /// The value of that place beside them.
    Special(usize),
    /// That coordinate of the table sumcheck's point.
    Coordinate(usize),
    /// The value a row of the program put on the channel, by its number among them.
    Published(usize),
    /// A family's product of powers of `g`, by the family and by its number among the family's.
    Product(usize, usize),
    /// A scan's sum over a table's padding rows, by its number among the scans.
    Scan(usize),
    /// `g` to a number of the child's shape, by its index among the child's numbers.
    Number(usize),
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
    /// Nothing: the leaf goes on the relay channel, the value of that number among those the program puts there.
    Publish(usize),
    /// Nothing: the leaf is zero.
    Zero,
    /// What the padding rows of the flush of that index add.
    Padding(usize),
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

/// A run of a term's factors: the bit of the first, and the factors `(f_k(0), f_k(1))` from it on, as their words.
type Run = (usize, Vec<(u64, u64)>);

/// The program of `circuit`'s structure columns at the table sumcheck's point, and the families of products of powers
/// of `g` it reads: each by the bit it starts at and the power at that bit.
pub struct Structures {
    pub steps: Vec<Step>,
    pub families: Vec<(usize, K)>,
    /// How many values the program puts on the relay channel.
    pub published: usize,
}

/// The program of `circuit`'s structure columns: first the runs of factors the terms share, the shortest first, then
/// a unit a column.
///
/// A term of factors `(a_k, b_k)` at the point `r` is its constant times `prod_k (a_k + r_k (a_k + b_k))`.
/// From some bit on its factors are `(1, c), (1, c^2), (1, c^4), ..` up to the table's height: the family of that
/// bit and `c`. Below that bit, and from the first bit it reads, its factors are a run, whose product is a value on
/// the relay channel: the run one factor shorter times the factor. A run from the first bit drops its last factor,
/// so that the patterns of the low bits share their starts; another drops its first, so that the indicators of the
/// rows below a number share that number's high bits.
///
/// The runs and the families are read off the columns as the child has them. Those of a column that depends on the
/// child's parameters, an indicator of a row or of the rows below one, are then the child's and not its kind's.
///
/// # Panics
///
/// If a column is registered.
pub fn structures(circuit: &Circuit) -> Structures {
    // A term: its constant, its run, and the family and number of its product.
    type Term = (K, Option<Run>, Option<(usize, usize)>);
    let one = Value::Special(ONE);
    let unit = (1u64, 1u64);
    let mut families: Vec<(usize, K)> = Vec::new();
    let mut columns: Vec<(usize, Vec<Term>)> = Vec::new();
    let mut offset = 0;
    for table in &circuit.tables {
        let height = table.log_height;
        for (c, column) in table.columns.iter().enumerate() {
            let Column::Structure(structure) = column else { continue };
            assert!(structure.registered.is_none(), "a registered column has no formula");
            let mut terms = Vec::new();
            for term in &structure.terms {
                let factor = |k: usize| term.factors.get(k).map_or(unit, |&(a, b)| (a.0, b.0));
                // The family: the factors from the top down, while each is one and the square root of the one above.
                let mut start = height;
                let mut above = None;
                while start > 0 {
                    let (a, b) = factor(start - 1);
                    if a != 1 || above.is_some_and(|above| K(b) * K(b) != above) {
                        break;
                    }
                    above = Some(K(b));
                    start -= 1;
                }
                let product = match above {
                    Some(power) if power != K(1) => {
                        let family = (families.iter().position(|&f| f == (start, power))).unwrap_or_else(|| {
                            families.push((start, power));
                            families.len() - 1
                        });
                        Some((family, height - start - 1))
                    }
                    _ => None,
                };
                // Below it: the run from the first factor that is not one to the last.
                let mut past = start;
                while past > 0 && factor(past - 1) == unit {
                    past -= 1;
                }
                let first = (0..past).find(|&k| factor(k) != unit).unwrap_or(past);
                let run: Vec<(u64, u64)> = (first..past).map(factor).collect();
                // A factor that is zero either way makes the term zero.
                if term.coeff != K(0) && !run.contains(&(0, 0)) {
                    terms.push((term.coeff, (!run.is_empty()).then_some((first, run)), product));
                }
            }
            columns.push((offset + c, terms));
        }
        offset += table.width();
    }

    // The runs the terms have, and every shorter one they come from.
    let shorter = |(first, factors): &Run| -> Run {
        if *first == 0 {
            (0, factors[..factors.len() - 1].to_vec())
        } else {
            (first + 1, factors[1..].to_vec())
        }
    };
    let mut runs: BTreeMap<Run, Value> = BTreeMap::new();
    for (_, terms) in &columns {
        for (_, run, _) in terms {
            let mut run = run.clone();
            while let Some(own) = run.filter(|own| !own.1.is_empty() && !runs.contains_key(own)) {
                run = Some(shorter(&own));
                runs.insert(own, one);
            }
        }
    }
    let mut steps = Vec::new();
    let mut published = 0;
    let mut publish = |steps: &mut Vec<Step>, unit: Vec<Step>| {
        let start = steps.len();
        steps.extend(unit);
        steps[start].keep_leaf = false;
        steps.last_mut().expect("a unit's steps").ends = Ends::Publish(published);
        published += 1;
        Value::Published(published - 1)
    };
    // A factor at the point, `a (1 + r_k) + b r_k`: the coordinate, one more than it, or a value of its own.
    let mut complements: BTreeMap<usize, Value> = BTreeMap::new();
    let mut factors: BTreeMap<(usize, (u64, u64)), Value> = BTreeMap::new();
    let mut at_point = |steps: &mut Vec<Step>,
                        publish: &mut dyn FnMut(&mut Vec<Step>, Vec<Step>) -> Value,
                        k: usize,
                        f: (u64, u64)| {
        if f == (0, 1) {
            return Value::Coordinate(k);
        }
        if let Some(&value) = factors.get(&(k, f)) {
            return value;
        }
        let complement = match complements.get(&k) {
            Some(&value) => value,
            None => {
                let unit = vec![onto_leaf(one, one, K(1)), onto_leaf(Value::Coordinate(k), one, K(1))];
                let value = publish(steps, unit);
                complements.insert(k, value);
                value
            }
        };
        let value = if f == (1, 0) {
            complement
        } else {
            let mut unit = Vec::new();
            if f.0 != 0 {
                unit.push(onto_leaf(complement, one, K(f.0)));
            }
            if f.1 != 0 {
                unit.push(onto_leaf(Value::Coordinate(k), one, K(f.1)));
            }
            publish(steps, unit)
        };
        factors.insert((k, f), value);
        value
    };
    // The shortest first: a run is the one a factor shorter times the factor, where the factor is not one.
    let mut keys: Vec<Run> = runs.keys().cloned().collect();
    keys.sort_by_key(|(first, factors)| (factors.len(), *first));
    for run in keys {
        let (first, own) = &run;
        let (k, factor) = if *first == 0 {
            (own.len() - 1, own[own.len() - 1])
        } else {
            (*first, own[0])
        };
        let before = (own.len() > 1).then(|| runs[&shorter(&run)]);
        let value = match (before, factor == unit) {
            (Some(before), true) => before,
            (None, true) => one,
            (before, false) => {
                let factor = at_point(&mut steps, &mut publish, k, factor);
                match before {
                    Some(before) if before != one => publish(&mut steps, vec![onto_leaf(before, factor, K(1))]),
                    _ => factor,
                }
            }
        };
        runs.insert(run, value);
    }
    // A column: its terms, then the evaluation the proof gave, which the sum is.
    for (evaluation, terms) in columns {
        let start = steps.len();
        for (constant, run, product) in terms {
            let product = product.map_or(one, |(family, number)| Value::Product(family, number));
            let run = run.map_or(one, |run| runs[&run]);
            steps.push(onto_leaf(run, product, constant));
        }
        steps.push(Step {
            ends: Ends::Zero,
            ..onto_leaf(Value::Evaluation(evaluation), one, K(1))
        });
        steps[start].keep_leaf = false;
    }
    Structures {
        steps,
        families,
        published,
    }
}

/// A scan of a table's padding rows: the table, and a term's factors `(f_k(0), f_k(1))`, one a bit of its height.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scan {
    pub table: usize,
    pub factors: Vec<(K, K)>,
}

/// The program of what the padding rows of `circuit`'s blocks add, and the scans it reads.
pub struct Paddings {
    pub steps: Vec<Step>,
    pub scans: Vec<Scan>,
    /// How many values the program puts on the relay channel, those before it counted.
    pub published: usize,
}

/// The program of what the padding rows of `circuit`'s blocks add to what the tables owe the bus: a unit a flush
/// whose padding rows add something, after the units that put a monomial's sum on the relay channel where it is of
/// several scans. The values it puts there are numbered from `published` on.
///
/// As the native verifier's `padding_correction`: a flush under a committed gate adds nothing, nor does a table
/// with no padding row; another's leaf plus one is `beta + 1 + sum_j w_j coord_j`, times the gate if it has one,
/// with the columns that are no structure column at their padding values.
///
/// # Panics
///
/// If a structure column in a flush is registered.
pub fn paddings(circuit: &Circuit, published: usize) -> Paddings {
    let one = Value::Special(ONE);
    let mut steps = Vec::new();
    let mut scans: Vec<Scan> = Vec::new();
    let mut published = published;
    let mut index = 0;
    for (t, table) in circuit.tables.iter().enumerate() {
        let height = table.log_height;
        let structure = |c: usize| match &table.columns[c] {
            Column::Structure(s) => Some(s),
            _ => None,
        };
        // A monomial of structure columns: its sum over the padding rows, where it has one.
        let mut sums: BTreeMap<Vec<usize>, Option<Value>> = BTreeMap::new();
        for flush in &table.flushes {
            let own = index;
            index += 1;
            let committed_gate = flush.gate.is_some_and(|gate| structure(gate).is_none());
            if committed_gate || table.rows == 1 << height {
                continue;
            }
            // The polynomial: each monomial's constant under each of `beta + 1` and the weights.
            let gated = |mut monomial: Vec<usize>| {
                monomial.extend(flush.gate);
                monomial.sort_unstable();
                monomial
            };
            let mut poly: BTreeMap<(Vec<usize>, usize), K> = BTreeMap::from([((gated(Vec::new()), ONE_BETA), K(1))]);
            for (j, coord) in flush.coords.iter().enumerate() {
                for &(monomial, constant) in coord.terms() {
                    let mut constant = constant;
                    let mut columns = Vec::new();
                    for column in monomial.columns() {
                        if structure(column).is_some() {
                            columns.push(column);
                        } else {
                            constant = constant * table.padding[column];
                        }
                    }
                    let slot = poly.entry((gated(columns), weight(j))).or_insert(K(0));
                    *slot = *slot + constant;
                }
            }
            let mut unit = Vec::new();
            for ((monomial, under), constant) in poly {
                if constant == K(0) {
                    continue;
                }
                let sum = *sums.entry(monomial.clone()).or_insert_with(|| {
                    // The monomial's terms, each a scan; several are summed once, on the channel.
                    let product = (monomial.iter()).fold(Structure::constant(K(1)), |product, &c| {
                        let column = structure(c).expect("a structure column");
                        assert!(column.registered.is_none(), "a registered column in a flush");
                        product.times(column)
                    });
                    let mut terms = Vec::new();
                    for term in &product.terms {
                        let factors: Vec<(K, K)> = (0..height)
                            .map(|k| term.factors.get(k).copied().unwrap_or((K(1), K(1))))
                            .collect();
                        // A term that is zero on every padding row adds nothing: from the low bit up, whether
                        // some value of the bits so far is not zero, and some value above the rows less one.
                        let (_, above) = factors.iter().enumerate().fold((true, false), |(all, above), (k, f)| {
                            let (clear, set) = (f.0 != K(0), f.1 != K(0));
                            let above = if (table.rows - 1) >> k & 1 == 0 {
                                (set && all) || (clear && above)
                            } else {
                                set && above
                            };
                            (all && (clear || set), above)
                        });
                        if term.coeff == K(0) || !above {
                            continue;
                        }
                        let scan = Scan { table: t, factors };
                        let number = scans.iter().position(|other| *other == scan).unwrap_or_else(|| {
                            scans.push(scan);
                            scans.len() - 1
                        });
                        terms.push((term.coeff, Value::Scan(number)));
                    }
                    match terms[..] {
                        [] => None,
                        [(K(1), scan)] => Some(scan),
                        _ => {
                            let start = steps.len();
                            steps.extend(terms.iter().map(|&(constant, scan)| Step {
                                to_leaf: constant,
                                ..Step::new(First::Read(scan), one)
                            }));
                            steps[start].keep_leaf = false;
                            steps.last_mut().expect("a unit's steps").ends = Ends::Publish(published);
                            published += 1;
                            Some(Value::Published(published - 1))
                        }
                    }
                });
                if let Some(sum) = sum {
                    unit.push(Step {
                        to_leaf: constant,
                        ..Step::new(First::Read(Value::Special(under)), sum)
                    });
                }
            }
            if let Some(first) = unit.first_mut() {
                first.keep_leaf = false;
            }
            if let Some(last) = unit.last_mut() {
                last.ends = Ends::Padding(own);
                steps.extend(unit);
            }
        }
    }
    Paddings {
        steps,
        scans,
        published,
    }
}

/// A number of a child's shape past its parameters, which the prover gives and the rows' program binds: the
/// quotient of a count by a constant, the remainder, or what the remainder lacks to the constant less one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Derived {
    Quotient(Count, u64),
    Remainder(Count, u64),
    Slack(Count, u64),
}

impl Derived {
    /// Its value at `params`.
    ///
    /// # Panics
    ///
    /// If the count has no value there.
    pub fn eval(&self, params: &[u64]) -> u64 {
        let (Self::Quotient(count, c) | Self::Remainder(count, c) | Self::Slack(count, c)) = self;
        let value = count.eval(params).expect("a count of the kind's parameters");
        match self {
            Self::Quotient(..) => value / c,
            Self::Remainder(..) => value % c,
            Self::Slack(..) => c - 1 - value % c,
        }
    }
}

/// The program of a kind's tables' rows, and the numbers it reads.
pub struct Counts {
    pub steps: Vec<Step>,
    /// The child's numbers past its parameters.
    pub derived: Vec<Derived>,
    /// Where `g` to each table's rows is on the relay channel.
    pub rows: Vec<Value>,
    /// How many values the program puts on the relay channel, those before it counted.
    pub published: usize,
}

/// A count as the node holds it: `g` to a constant, times a value on the relay channel if the count reads a
/// parameter.
type Power = (u64, Option<Value>);

/// What the rows' program is built from: the units so far, the numbers past the parameters, and the products and
/// the quotients it has already.
struct CountsBuilder {
    params: usize,
    steps: Vec<Step>,
    derived: Vec<Derived>,
    published: usize,
    products: BTreeMap<(Value, Value), Value>,
    quotients: Vec<((Count, u64), usize)>,
}

impl CountsBuilder {
    /// A unit of `steps` whose leaf goes on the relay channel.
    fn publish(&mut self, steps: Vec<Step>) -> Value {
        let start = self.steps.len();
        self.steps.extend(steps);
        self.steps[start].keep_leaf = false;
        self.steps.last_mut().expect("a unit's steps").ends = Ends::Publish(self.published);
        self.published += 1;
        Value::Published(self.published - 1)
    }

    /// A unit of `steps` whose leaf must be zero.
    fn zero(&mut self, steps: Vec<Step>) {
        let start = self.steps.len();
        self.steps.extend(steps);
        self.steps[start].keep_leaf = false;
        self.steps.last_mut().expect("a unit's steps").ends = Ends::Zero;
    }

    fn product(&mut self, a: Value, b: Value) -> Value {
        let key = (a.min(b), a.max(b));
        if let Some(&value) = self.products.get(&key) {
            return value;
        }
        let value = self.publish(vec![onto_leaf(a, b, K(1))]);
        self.products.insert(key, value);
        value
    }

    /// `value` to the `exponent`, by squares: the squares are shared with every power of the value.
    fn power_of(&mut self, value: Value, exponent: u64) -> Value {
        match exponent {
            1 => value,
            e if e % 2 == 0 => {
                let half = self.power_of(value, e / 2);
                self.product(half, half)
            }
            e => {
                let before = self.power_of(value, e - 1);
                self.product(before, value)
            }
        }
    }

    /// The indices of the quotient and the remainder of `count` by `c` among the child's numbers, with the units
    /// that bind them: `g^count = (g^q)^c g^r`, and `g^r g^s = g^(c - 1)` for a third number `s`, so that `r < c`.
    fn divide(&mut self, count: &Count, c: u64) -> (usize, usize) {
        let key = (count.clone(), c);
        if let Some(&(_, at)) = self.quotients.iter().find(|(other, _)| *other == key) {
            return (at, at + 1);
        }
        // Every number is below `2^PARAM_BITS`, so the exponents on both sides are far below the order of `g`.
        assert!(c > 0 && c < 1 << 16, "a divisor of a few bits");
        let at = self.params + self.derived.len();
        self.derived.extend([
            Derived::Quotient(count.clone(), c),
            Derived::Remainder(count.clone(), c),
            Derived::Slack(count.clone(), c),
        ]);
        self.quotients.push((key, at));
        let [q, r, s] = [at, at + 1, at + 2].map(Value::Number);
        let one = Value::Special(ONE);
        let (constant, value) = self.power(count);
        let raised = self.power_of(q, c);
        self.zero(vec![
            onto_leaf(value.unwrap_or(one), one, gpow(constant)),
            onto_leaf(raised, r, K(1)),
        ]);
        self.zero(vec![onto_leaf(r, s, K(1)), onto_leaf(one, one, gpow(c - 1))]);
        (at, at + 1)
    }

    /// `g` to `count`.
    ///
    /// # Panics
    ///
    /// If the count takes a form no table's rows have, or could leave the exponents `g` tells apart.
    fn power(&mut self, count: &Count) -> Power {
        let most = vec![(1u64 << PARAM_BITS) - 1; self.params];
        assert!(
            count.eval(&most).is_some_and(|value| value < 1 << 62),
            "a count far below the order of g"
        );
        match count {
            Count::Const(c) => (*c, None),
            Count::Param(i) => (0, Some(Value::Number(*i))),
            Count::Sum(a, b) => {
                let ((ca, va), (cb, vb)) = (self.power(a), self.power(b));
                let value = match (va, vb) {
                    (Some(a), Some(b)) => Some(self.product(a, b)),
                    (value, None) | (None, value) => value,
                };
                (ca + cb, value)
            }
            Count::Times(a, c) => {
                let (constant, value) = self.power(a);
                if *c == 0 {
                    return (0, None);
                }
                (constant * c, value.map(|value| self.power_of(value, *c)))
            }
            Count::Div(a, c) => (0, Some(Value::Number(self.divide(a, *c).0))),
            Count::Rem(a, c) => (0, Some(Value::Number(self.divide(a, *c).1))),
            Count::Less(..) => panic!("a count cut at zero is no table's rows"),
        }
    }
}

/// A row that adds two values' product, under a constant, to the leaf.
fn onto_leaf(first: Value, second: Value, constant: K) -> Step {
    Step {
        to_leaf: constant,
        ..Step::new(First::Read(first), second)
    }
}

/// The program of `kind`'s tables' rows: `g` to each table's rows, from the powers of the child's numbers. The
/// values it puts on the relay channel are numbered from `published` on.
///
/// # Panics
///
/// If a table's rows take a form the program has no unit for.
pub fn counts(kind: &CircuitKind, published: usize) -> Counts {
    let mut builder = CountsBuilder {
        params: kind.params,
        steps: Vec::new(),
        derived: Vec::new(),
        published,
        products: BTreeMap::new(),
        quotients: Vec::new(),
    };
    let one = Value::Special(ONE);
    let rows = (kind.tables.iter())
        .map(|table| match builder.power(&table.rows) {
            (0, Some(value)) => value,
            (constant, value) => builder.publish(vec![onto_leaf(value.unwrap_or(one), one, gpow(constant))]),
        })
        .collect();
    Counts {
        steps: builder.steps,
        derived: builder.derived,
        rows,
        published: builder.published,
    }
}

/// What a program reads past the child's evaluations and the values beside them: the table sumcheck's point on the
/// relay channel and how many coordinates it has, the families' products there, the scans' sums there, the child's
/// numbers' powers there, and where the program's own values go there. And what the walk leaves: each flush's index
/// whose padding rows add something, with what they add.
pub struct Sources<'a> {
    pub challenges: &'a mut Relay,
    pub rounds: usize,
    pub products: &'a mut [Relay],
    pub scans: &'a mut Relay,
    pub numbers: &'a mut Relay,
    pub published: Relay,
    pub paddings: Vec<(usize, E)>,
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
/// value, and the value before and after the row; then whether the row puts it on the relay channel, where, and how
/// often it is read there; and whether it is zero.
#[derive(Clone, Debug)]
struct LeafCells {
    to_leaf: Expr,
    fold: Expr,
    keep: Expr,
    value: Ext,
    next: Ext,
    publishes: Expr,
    out_id: Expr,
    out_reads: Expr,
    zero: Expr,
    /// Whether the row hands the leaf to a flush's row as what its padding rows add: `out_id` is then the flush's
    /// index.
    pads: Expr,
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
            let [publishes, zero, pads] = ["publishes", "zero", "pads"].map(|name| t.boolean(name));
            let [out_id, out_reads] = ["out id", "out reads"].map(|name| t.committed(name));
            for limb in next.coords() {
                t.constrain(&(&zero * &limb));
            }
            // Only a row that puts its leaf on the channel, or hands it to a flush, says where.
            t.constrain(&(&(&(&act + &publishes) + &pads) * &out_id));
            t.constrain(&(&(&act + &publishes) * &out_reads));
            LeafCells {
                to_leaf,
                fold: fold_leaf,
                keep: keep_leaf,
                value,
                next,
                publishes,
                out_id,
                out_reads,
                zero,
                pads,
            }
        });
        let starts = (!leaves).then(|| t.boolean("starts"));
        let folds = leaf.as_ref().map_or(fold.clone(), |l| &fold + &l.fold);
        t.constrain(&(&(&fetch + &act) + &folds));
        for unread in [&first_reads, &first_id] {
            t.constrain(&(&folds * unread));
        }
        // The next row is in the same table or flush, or the next: a unit ends where the row hands a value out, puts
        // one on the relay channel, or holds a zero.
        let ends = leaf
            .as_ref()
            .map_or(hands.clone(), |l| &(&(&hands + &l.publishes) + &l.zero) + &l.pads);
        t.constrain(&(&(&cont * &ends) + &reset));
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
        if let Some(l) = &leaf {
            t.flush(
                Direction::Push,
                "program: a value on the channel".into(),
                Relay::at(bus, &l.out_id, Expr::one(), &l.next),
                Some(&l.publishes),
            );
            t.flush(
                Direction::Pull,
                "program: that value back".into(),
                Relay::at(bus, &l.out_id, l.out_reads.clone(), &l.next),
                Some(&l.publishes),
            );
            t.flush(
                Direction::Push,
                "program: a flush's padding rows".into(),
                Self::flush_padding(bus, &ret, l.out_id.clone(), &l.next),
                Some(&l.pads),
            );
        }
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

    /// The tuple that hands the caller `ret` what the padding rows of its flush `index` add.
    pub fn flush_padding(bus: &Bus, ret: &Expr, index: Expr, padding: &Ext) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.cn_pad), ret.clone(), index],
            padding.coords().to_vec(),
        ]
        .concat()
    }

    /// Walk a child's program for the caller `ret`: `evaluations` are the child's on the relay channel, `specials`
    /// the values beside them, `seeds` each table's seed, for the constraints' program, and `sources` what the
    /// structure columns' units read, for the flushes'.
    /// Returns what the rows hand out: each table's sum, or each flush's leaf.
    ///
    /// # Panics
    ///
    /// If the program is not the table's: a step of the leaf on the constraints' table, or the other way. If a
    /// structure column's unit does not end in zero.
    #[allow(clippy::too_many_lines)]
    pub fn walk(
        &self,
        trace: &mut Trace,
        ret: u64,
        steps: &[Step],
        evaluations: &mut Relay,
        specials: &mut Relay,
        seeds: &[E],
        mut sources: Option<&mut Sources>,
    ) -> Vec<E> {
        let mut handed = Vec::new();
        let mut units = 0u64;
        let mut publishers = Vec::new();
        let (mut sum, mut leaf) = (E::ZERO, E::ZERO);
        let mut read = |value: Value, sources: &mut Option<&mut Sources>| {
            let other = sources.as_mut();
            let missing = "a step of the structure columns' program";
            match value {
                Value::Evaluation(at) => evaluations.read(at),
                Value::Special(at) => specials.read(at),
                Value::Coordinate(k) => {
                    let sources = other.expect(missing);
                    sources.challenges.read(sources.rounds - 1 - k)
                }
                Value::Published(number) => other.expect(missing).published.read(number),
                Value::Product(family, number) => other.expect(missing).products[family].read(number),
                Value::Scan(number) => other.expect(missing).scans.read(number),
                Value::Number(index) => other.expect(missing).numbers.read(index),
            }
        };
        let own = if self.leaf.is_some() { Ends::Flush } else { Ends::Table };
        for (i, step) in steps.iter().enumerate() {
            let left = (steps.len() - i) as u64;
            let more = left > 1;
            let other = matches!(step.ends, Ends::Publish(_) | Ends::Zero | Ends::Padding(_));
            assert!(
                step.ends == Ends::Nothing || step.ends == own || (other && self.leaf.is_some()),
                "a step of the table's program"
            );
            let hands = step.ends == own;
            let ends = hands || other;
            let mut row = trace.row(self.table);
            row.set(&self.ret, ret);
            row.set(&self.cnt, gpow(left).0);
            row.set(&self.act, 1);
            row.set(&self.cont, u64::from(more));
            row.set(&self.last, u64::from(!more));
            row.set(&self.to_sum, step.to_sum.0);
            row.set(&self.keep_sum, u64::from(step.keep_sum));
            row.set(&self.hands, u64::from(hands));
            row.set(&self.index, gpow(units).0);
            row.set(&self.keep, u64::from(more && !ends));
            row.set(&self.reset, u64::from(more && ends));
            units += u64::from(ends);
            if let Some(starts) = &self.starts {
                row.set(starts, u64::from(step.starts));
                if step.starts {
                    sum = seeds[handed.len()];
                }
                assert_eq!(units as usize, handed.len() + usize::from(hands), "a unit a table");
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
                    let (id, reads, value) = read(value, &mut sources);
                    row.set(&self.fetch, 1);
                    row.set(&self.first_id, id);
                    row.set(&self.first_reads, reads);
                    value
                }
            };
            let (id, reads, second) = read(step.second, &mut sources);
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
            match (step.ends, &self.leaf, &mut sources) {
                (Ends::Publish(number), Some(l), Some(sources)) => {
                    row.set(&l.publishes, 1);
                    row.set(&l.out_id, sources.published.id(number));
                    sources.published.values[number] = leaf;
                    publishers.push((trace.len(self.table), number));
                }
                (Ends::Zero, Some(l), _) => {
                    row.set(&l.zero, 1);
                    assert_eq!(leaf, E::ZERO, "step {i}: a structure column at the point");
                }
                (Ends::Padding(flush), Some(l), Some(sources)) => {
                    row.set(&l.pads, 1);
                    row.set(&l.out_id, gpow(flush as u64).0);
                    sources.paddings.push((flush, leaf));
                }
                _ => {}
            }
            trace.push(self.table, row);
        }
        // A value's row takes it back under the count its readers left.
        if let (Some(l), Some(sources)) = (&self.leaf, &sources) {
            for (at, number) in publishers {
                trace
                    .row_mut(self.table, at)
                    .set(&l.out_reads, sources.published.left(number));
            }
        }
        handed
    }
}
