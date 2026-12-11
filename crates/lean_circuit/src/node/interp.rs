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
//! sum of terms, each a constant times a function of the row's low bits times a tail in the bits above, a power of
//! `g` or the indicator of a row. At the point a term is the constant times two values: the product of its low
//! factors there, which a unit builds from the product one factor shorter and puts on the relay channel for every
//! term that has it; and the tail's product up to the table's height, a scan of the table by the rows of another
//! table. A term the indicator of the table's active rows multiplies is a scan whole, less its part on the padding
//! rows. A column's unit sums its terms, adds the evaluation the proof gave, and must end in zero.
//!
//! And a fourth: what a block's padding rows add to what its table owes the bus. A flush's leaf, plus one, on a
//! padding row is a polynomial in the table's structure columns, the other columns at their padding values: its
//! sum over the padding rows is each monomial's sum there, a scan's at the bus's point, under `beta` and the bus's
//! weights. A flush's unit sums those and hands the sum to the flush's row.
//!
//! These units read the child's kind and no instance of it: the scans take the tables' heights and rows as the
//! shape has them, so one program serves a kind's every size.
//!
//! And a fifth: the child's tables' rows, from its numbers. A table's rows are a count of the kind's parameters,
//! and the node counts in powers of `g`: a sum of counts is a product of their powers, a count times a constant a
//! power of its power, each multiplication a unit that puts its product on the relay channel. A quotient by a
//! constant is a number the prover gives, with its remainder, which a unit that must end in zero binds.
//!
//! A row's step is the child's kind's: the row reads it among the node's kinds, by the kind and the step's place
//! in its program.

use std::collections::BTreeMap;

use verifier::circuit::{
    Atom, CircuitKind, ColumnKind, Count, Direction, Expr, Monomial, PARAM_BITS, Recipe, Scalar, TableBuilder,
    TableKind,
};

use super::gpow;
use verifier::layout::BUS_BITS;
use verifier::{E, K};

use super::ext::{Ext, define};
use super::kinds::{self, Entry, Kinds, Section};
use super::scans::Scan;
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
    /// A scan's sum, by the point it is at, the table sumcheck's or the bus's, by its number among that point's
    /// scans, and by which sum: over the table's padding rows, or over every row.
    Sum { at_table: bool, scan: usize, above: bool },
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

/// The program of `kind`'s flushes: each flush's leaf, a table at a time, less what the flush's row adds.
/// A flush with no gate hands out its fingerprint less `beta`, the coordinates under their weights; a gated one
/// `gate (1 + fingerprint)`, its leaf less one.
pub fn flushes(kind: &CircuitKind) -> Vec<Step> {
    let one = Value::Special(ONE);
    let mut steps = Vec::new();
    let mut offset = 0;
    for table in &kind.tables {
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

/// The program of `kind`'s constraints: a table at a time, from its last constraint to its first, by Horner's
/// rule from a seed the table is given. A table of constraints `C_0 .. C_(n-1)` hands out
/// `sum_i xi^i C_i + xi^n seed`.
pub fn constraints(kind: &CircuitKind) -> Vec<Step> {
    let one = Value::Special(ONE);
    let mut steps = Vec::new();
    let mut offset = 0;
    for table in &kind.tables {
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

/// A separable function of the row index, as a kind has it at every height: its factors `(f_k(0), f_k(1))` on its
/// low bits, and past them its tail, bit `k`'s factor `(1, tail^(2^(k - low)))` for `low` low bits. The tail is one
/// for none, a power of `g` for an identifier of the row, zero for the indicator of a row.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Form {
    factors: Vec<(u64, u64)>,
    tail: u64,
}

impl Form {
    const ONE: Self = Self {
        factors: Vec::new(),
        tail: 1,
    };

    /// The factor on bit `k`.
    fn factor(&self, k: usize) -> (K, K) {
        match self.factors.get(k) {
            Some(&(clear, set)) => (K(clear), K(set)),
            None => {
                let tail = (self.factors.len()..k).fold(K(self.tail), |power, _| power * power);
                (K(1), tail)
            }
        }
    }

    fn times(&self, other: &Self) -> Self {
        let low = self.factors.len().max(other.factors.len());
        let factors = (0..low)
            .map(|k| {
                let ((a, b), (c, d)) = (self.factor(k), other.factor(k));
                ((a * c).0, (b * d).0)
            })
            .collect();
        let tail = self.factor(low).1 * other.factor(low).1;
        Self { factors, tail: tail.0 }.normal()
    }

    /// The same function, its tail from as low a bit as it holds from.
    fn normal(mut self) -> Self {
        while let Some(&(clear, set)) = self.factors.last() {
            if clear != 1 || K(set) * K(set) != K(self.tail) {
                break;
            }
            self.tail = set;
            self.factors.pop();
        }
        self
    }

    /// Whether a bit's factor is zero either way.
    fn is_zero(&self) -> bool {
        self.factors.contains(&(0, 0))
    }
}

/// A term of a structure column, as its kind gives it: a constant; `g` to a count of the parameters, if it has
/// one; a function of the row index; and whether the indicator of the table's active rows multiplies it.
#[derive(Clone, Debug)]
struct Term {
    constant: K,
    count: Option<Count>,
    form: Form,
    active: bool,
}

impl Term {
    fn times(&self, other: &Self) -> Self {
        Self {
            constant: self.constant * other.constant,
            count: match (&self.count, &other.count) {
                (Some(a), Some(b)) => Some(a.clone() + b.clone()),
                (count, None) | (None, count) => count.clone(),
            },
            form: self.form.times(&other.form),
            active: self.active || other.active,
        }
    }
}

/// The terms of `recipe`, a structure column of a table of `rows` rows, less those that are zero on every row.
///
/// # Panics
///
/// If the recipe takes a form the node has no rows for: a registered column, a scalar picked by a count, the
/// indicator of a row or of the rows below a number that the parameters set, but for the table's own rows.
fn terms(recipe: &Recipe, rows: &Count) -> Vec<Term> {
    assert!(recipe.registered.is_none(), "a registered column has no formula");
    let mut out = Vec::new();
    for term in &recipe.terms {
        let mut own = Term {
            constant: K(1),
            count: None,
            form: Form::ONE,
            active: false,
        };
        for scalar in &term.scalars {
            match scalar {
                Scalar::Const(constant) => own.constant = own.constant * *constant,
                Scalar::Gpow(count) => {
                    own.count = Some(match own.count.take() {
                        Some(other) => other + count.clone(),
                        None => count.clone(),
                    });
                }
                Scalar::Select(..) => panic!("a scalar picked by a count is no form the node evaluates"),
            }
        }
        for atom in &term.atoms {
            let form = match atom {
                Atom::Bits(factors) => Form {
                    factors: factors.iter().map(|&(clear, set)| (clear.0, set.0)).collect(),
                    tail: 1,
                },
                Atom::Gpow { shift, stride } => Form {
                    factors: vec![(1, 1); *shift],
                    tail: gpow(*stride).0,
                },
                // The row's bits, then no bit set above them.
                Atom::At(Count::Const(row)) => Form {
                    factors: (0..u64::BITS - row.leading_zeros())
                        .map(|k| if row >> k & 1 == 1 { (0, 1) } else { (1, 0) })
                        .collect(),
                    tail: 0,
                },
                Atom::Below(count) if count == rows => {
                    own.active = true;
                    continue;
                }
                Atom::At(_) | Atom::Below(_) => {
                    panic!("an indicator the parameters place, but the active rows', is no form the node evaluates")
                }
            };
            own.form = own.form.times(&form.normal());
        }
        if own.constant != K(0) && !own.form.is_zero() {
            out.push(own);
        }
    }
    out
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

/// What a kind's flushes' program runs past the flushes' leaves, which reads the kind alone and no instance of it:
/// its structure columns at the table sumcheck's point, what its blocks' padding rows add, and its tables' rows.
#[derive(Clone, Debug)]
pub struct KindProgram {
    pub steps: Vec<Step>,
    /// The scans the steps read, at the bus's point and at the table sumcheck's, and which of each one's two sums:
    /// the one over every row, the one over the padding rows.
    pub scans: [Vec<(Scan, [bool; 2])>; 2],
    /// The child's numbers past its parameters.
    pub derived: Vec<Derived>,
    /// Where `g` to each table's rows is on the relay channel.
    pub rows: Vec<Value>,
    /// How many values the program puts on the relay channel.
    pub published: usize,
}

/// A count as the node holds it: `g` to a constant, times a value on the relay channel if the count reads a
/// parameter.
type Power = (u64, Option<Value>);

/// What the program is built from: the units so far, the scans they read, the numbers past the parameters, and
/// the products and the quotients it has already.
struct Builder {
    params: usize,
    steps: Vec<Step>,
    scans: [Vec<(Scan, [bool; 2])>; 2],
    derived: Vec<Derived>,
    published: usize,
    products: BTreeMap<(Value, Value), Value>,
    quotients: Vec<((Count, u64), usize)>,
}

impl Builder {
    /// A unit of `steps` whose leaf goes on the relay channel.
    fn publish(&mut self, steps: Vec<Step>) -> Value {
        let start = self.steps.len();
        self.steps.extend(steps);
        self.steps[start].keep_leaf = false;
        self.steps.last_mut().expect("a unit's steps").ends = Ends::Publish(self.published);
        self.published += 1;
        Value::Published(self.published - 1)
    }

    /// A unit of `steps` that ends as `ends` says.
    fn unit(&mut self, steps: Vec<Step>, ends: Ends) {
        let start = self.steps.len();
        self.steps.extend(steps);
        self.steps[start].keep_leaf = false;
        self.steps.last_mut().expect("a unit's steps").ends = ends;
    }

    /// The sum of `scan`, at the table sumcheck's point or the bus's: over the padding rows, or over every row.
    fn scan(&mut self, at_table: bool, scan: Scan, above: bool) -> Value {
        let scans = &mut self.scans[usize::from(at_table)];
        let number = scans.iter().position(|(other, _)| *other == scan).unwrap_or_else(|| {
            scans.push((scan, [false; 2]));
            scans.len() - 1
        });
        scans[number].1[usize::from(above)] = true;
        Value::Sum {
            at_table,
            scan: number,
            above,
        }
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
        self.unit(
            vec![
                onto_leaf(value.unwrap_or(one), one, gpow(constant)),
                onto_leaf(raised, r, K(1)),
            ],
            Ends::Zero,
        );
        self.unit(
            vec![onto_leaf(r, s, K(1)), onto_leaf(one, one, gpow(c - 1))],
            Ends::Zero,
        );
        (at, at + 1)
    }

    /// `g` to `count`.
    ///
    /// # Panics
    ///
    /// If the count takes a form the program has no unit for, or could leave the exponents `g` tells apart.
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
            Count::Less(..) => panic!("a count cut at zero has no unit"),
        }
    }

    /// The units of the kind's structure columns at the table sumcheck's point: first the runs of factors the terms
    /// share, the shortest first, then a unit a column.
    ///
    /// A term at the point `r` is its constant times the product of its factors there, `a_k + r_k (a_k + b_k)`
    /// each. Its tail's product up to the table's height is a scan's sum over every row. Below the tail its
    /// factors that are not one are a run, whose product is a value on the relay channel: the run one factor
    /// shorter times the factor. A run from the first bit drops its last factor, so that the patterns of the low
    /// bits share their starts; another drops its first. A term the active rows' indicator multiplies is a scan of
    /// its own: its sum over every row less the one over the padding rows.
    fn structures(&mut self, kind: &CircuitKind) {
        /// What a column's unit adds for a term, under the term's constant.
        enum Part {
            /// A run's product, where the term has factors that are not one, times its tail's, where it has one.
            Plain(Option<Run>, Option<Value>),
            /// The two sums of the term's scan.
            Active(Value, Value),
            /// `g` to a count.
            Count(Count),
        }
        let one = Value::Special(ONE);
        let unit = (1u64, 1u64);
        let mut columns: Vec<(usize, Vec<(K, Part)>)> = Vec::new();
        let mut offset = 0;
        for (t, table) in kind.tables.iter().enumerate() {
            for (c, column) in table.columns.iter().enumerate() {
                let ColumnKind::Structure(recipe) = column else {
                    continue;
                };
                // A registered column has no formula: its evaluation is a claim on its values, which no unit
                // checks.
                if recipe.registered.is_some() {
                    continue;
                }
                let mut parts = Vec::new();
                for term in terms(recipe, &table.rows) {
                    let Form { factors, tail } = term.form;
                    assert!(
                        factors.len() <= table.min_log_height,
                        "table {}: as high as its columns' low factors",
                        table.name
                    );
                    let part = match (term.active, term.count) {
                        (false, None) => {
                            let low = factors.len();
                            let scan = Scan {
                                table: t,
                                factors: vec![unit; low],
                                tail,
                            };
                            let tail = (tail != 1).then(|| self.scan(true, scan, false));
                            let first = factors.iter().position(|&factor| factor != unit);
                            let past = factors
                                .iter()
                                .rposition(|&factor| factor != unit)
                                .map_or(0, |last| last + 1);
                            Part::Plain(first.map(|first| (first, factors[first..past].to_vec())), tail)
                        }
                        (true, None) => {
                            let scan = Scan {
                                table: t,
                                factors,
                                tail,
                            };
                            Part::Active(self.scan(true, scan.clone(), false), self.scan(true, scan, true))
                        }
                        (false, Some(count)) => {
                            assert!(
                                factors.is_empty() && tail == 1,
                                "a scalar of the parameters is a column's on every row"
                            );
                            Part::Count(count)
                        }
                        (true, Some(_)) => panic!("a scalar of the parameters on the active rows alone"),
                    };
                    parts.push((term.constant, part));
                }
                columns.push((offset + c, parts));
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
        for (_, parts) in &columns {
            for (_, part) in parts {
                let Part::Plain(run, _) = part else { continue };
                let mut run = run.clone();
                while let Some(own) = run.filter(|own| !own.1.is_empty() && !runs.contains_key(own)) {
                    run = Some(shorter(&own));
                    runs.insert(own, one);
                }
            }
        }
        // A factor at the point, `a (1 + r_k) + b r_k`: the coordinate, one more than it, or a value of its own.
        let mut complements: BTreeMap<usize, Value> = BTreeMap::new();
        let mut factors: BTreeMap<(usize, (u64, u64)), Value> = BTreeMap::new();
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
                    let at_point = if factor == (0, 1) {
                        Value::Coordinate(k)
                    } else if let Some(&value) = factors.get(&(k, factor)) {
                        value
                    } else {
                        let complement = match complements.get(&k) {
                            Some(&value) => value,
                            None => {
                                let value = self.publish(vec![
                                    onto_leaf(one, one, K(1)),
                                    onto_leaf(Value::Coordinate(k), one, K(1)),
                                ]);
                                complements.insert(k, value);
                                value
                            }
                        };
                        let value = if factor == (1, 0) {
                            complement
                        } else {
                            let mut steps = Vec::new();
                            if factor.0 != 0 {
                                steps.push(onto_leaf(complement, one, K(factor.0)));
                            }
                            if factor.1 != 0 {
                                steps.push(onto_leaf(Value::Coordinate(k), one, K(factor.1)));
                            }
                            self.publish(steps)
                        };
                        factors.insert((k, factor), value);
                        value
                    };
                    match before {
                        Some(before) if before != one => self.publish(vec![onto_leaf(before, at_point, K(1))]),
                        _ => at_point,
                    }
                }
            };
            runs.insert(run, value);
        }
        // A column: its terms, then the evaluation the proof gave, which the sum is.
        for (evaluation, parts) in columns {
            let mut steps = Vec::new();
            for (constant, part) in parts {
                match part {
                    Part::Plain(run, tail) => {
                        let run = run.map_or(one, |run| runs[&run]);
                        steps.push(onto_leaf(run, tail.unwrap_or(one), constant));
                    }
                    Part::Active(all, above) => {
                        steps.push(onto_leaf(all, one, constant));
                        steps.push(onto_leaf(above, one, constant));
                    }
                    Part::Count(count) => {
                        let (exponent, value) = self.power(&count);
                        steps.push(onto_leaf(value.unwrap_or(one), one, constant * gpow(exponent)));
                    }
                }
            }
            steps.push(onto_leaf(Value::Evaluation(evaluation), one, K(1)));
            self.unit(steps, Ends::Zero);
        }
    }

    /// The units of what the padding rows of the kind's blocks add to what the tables owe the bus: a unit a flush
    /// whose padding rows can add something, after the units that put a monomial's sum on the relay channel where
    /// it is of several scans.
    ///
    /// As the native verifier's `padding_correction`: a flush under a committed gate adds nothing; another's leaf
    /// plus one is `beta + 1 + sum_j w_j coord_j`, times the gate if it has one, with the columns that are no
    /// structure column at their padding values. A monomial's sum over the padding rows is its terms' scans' at
    /// the bus's point, and a term the active rows' indicator multiplies has none.
    fn paddings(&mut self, kind: &CircuitKind) {
        let mut index = 0;
        for (t, table) in kind.tables.iter().enumerate() {
            let structure = |c: usize| match &table.columns[c] {
                ColumnKind::Structure(recipe) => Some(recipe),
                _ => None,
            };
            // A monomial of structure columns: its sum over the padding rows, where it has one.
            let mut sums: BTreeMap<Vec<usize>, Option<Value>> = BTreeMap::new();
            for flush in &table.flushes {
                let own = index;
                index += 1;
                if flush.gate.is_some_and(|gate| structure(gate).is_none()) {
                    continue;
                }
                // The polynomial: each monomial's constant under each of `beta + 1` and the weights.
                let gated = |mut monomial: Vec<usize>| {
                    monomial.extend(flush.gate);
                    monomial.sort_unstable();
                    monomial
                };
                let mut poly: BTreeMap<(Vec<usize>, usize), K> =
                    BTreeMap::from([((gated(Vec::new()), ONE_BETA), K(1))]);
                for (j, coord) in flush.coords.iter().enumerate() {
                    for &(monomial, constant) in coord.terms() {
                        let mut constant = constant;
                        let mut columns = Vec::new();
                        for column in monomial.columns() {
                            match structure(column) {
                                // A registered column is zero past its values, which the table's rows hold.
                                Some(recipe) if recipe.registered.is_some() => {
                                    let values = recipe.registered.as_ref().map_or(0, |r| r.values().len() as u64);
                                    assert!(
                                        recipe.terms.is_empty()
                                            && table.rows.constant().is_some_and(|rows| rows >= values),
                                        "a registered column, alone, within its table's rows"
                                    );
                                    constant = K(0);
                                }
                                Some(_) => columns.push(column),
                                None => constant = constant * table.padding[column],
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
                    let sum = match sums.get(&monomial) {
                        Some(&sum) => sum,
                        None => {
                            let sum = self.padding_sum(t, &monomial, &|c| {
                                terms(structure(c).expect("a structure column"), &table.rows)
                            });
                            sums.insert(monomial, sum);
                            sum
                        }
                    };
                    if let Some(sum) = sum {
                        unit.push(onto_leaf(Value::Special(under), sum, constant));
                    }
                }
                if !unit.is_empty() {
                    self.unit(unit, Ends::Padding(own));
                }
            }
        }
    }

    /// The sum over table `t`'s padding rows of a monomial of its structure columns, each column's terms as
    /// `terms_of` gives them: a scan's sum, or a value the terms' scans' sums are put together into; none where
    /// every term is zero there.
    fn padding_sum(&mut self, t: usize, monomial: &[usize], terms_of: &dyn Fn(usize) -> Vec<Term>) -> Option<Value> {
        let one = Value::Special(ONE);
        let whole = Term {
            constant: K(1),
            count: None,
            form: Form::ONE,
            active: false,
        };
        let product = monomial.iter().fold(vec![whole], |product, &c| {
            let column = terms_of(c);
            (product.iter())
                .flat_map(|a| column.iter().map(move |b| a.times(b)))
                .collect()
        });
        let mut parts = Vec::new();
        for term in product {
            // The active rows' indicator is zero on every padding row.
            if term.active || term.constant == K(0) || term.form.is_zero() {
                continue;
            }
            let scan = Scan {
                table: t,
                factors: term.form.factors,
                tail: term.form.tail,
            };
            let sum = self.scan(false, scan, true);
            let (constant, scalar) = match term.count {
                Some(count) => {
                    let (exponent, value) = self.power(&count);
                    (term.constant * gpow(exponent), value.unwrap_or(one))
                }
                None => (term.constant, one),
            };
            parts.push((constant, sum, scalar));
        }
        match parts[..] {
            [] => None,
            [(K(1), sum, scalar)] if scalar == one => Some(sum),
            _ => Some(
                self.publish(
                    (parts.iter())
                        .map(|&(constant, sum, scalar)| onto_leaf(sum, scalar, constant))
                        .collect(),
                ),
            ),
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

/// What `kind`'s flushes' program runs past the flushes' leaves: a function of the kind alone, the same for every
/// instance.
///
/// The tables' rows: `g` to each table's rows, from the powers of the child's numbers. A sum of counts is a
/// product of their powers, a count times a constant a power by squares, a quotient by a constant a number the
/// prover gives.
///
/// # Panics
///
/// If a structure column or a table's rows take a form the program has no unit for.
pub fn programs(kind: &CircuitKind) -> KindProgram {
    let mut builder = Builder {
        params: kind.params,
        steps: Vec::new(),
        scans: [Vec::new(), Vec::new()],
        derived: Vec::new(),
        published: 0,
        products: BTreeMap::new(),
        quotients: Vec::new(),
    };
    builder.structures(kind);
    builder.paddings(kind);
    let one = Value::Special(ONE);
    let rows = (kind.tables.iter())
        .map(|table| match builder.power(&table.rows) {
            (0, Some(value)) => value,
            (constant, value) => builder.publish(vec![onto_leaf(value.unwrap_or(one), one, gpow(constant))]),
        })
        .collect();
    KindProgram {
        steps: builder.steps,
        scans: builder.scans,
        derived: builder.derived,
        rows,
        published: builder.published,
    }
}

/// `g` to where a value is on the relay channel, past the child's base, and whether it is a coordinate of the table
/// sumcheck's point: that one is past the point's base, the identifier of the first bit's coordinate, which the
/// later bits' come before.
fn relative(value: Value) -> (K, bool) {
    let past = |exponent: u64| (gpow(exponent), false);
    match value {
        Value::Evaluation(at) => past(super::EVALS + at as u64),
        Value::Special(at) => past(super::EVALS - SPECIALS as u64 + at as u64),
        Value::Published(number) => past(super::PUBLISHED + number as u64),
        Value::Number(index) => past(super::NUMBERS + index as u64),
        Value::Sum { at_table, scan, above } => {
            let from = if at_table { super::TABLE_SCANS } else { super::SUFFIXES };
            past(from + 2 * scan as u64 + u64::from(above))
        }
        Value::Coordinate(bit) => (gpow(u64::MAX - bit as u64), true),
    }
}

/// What a step of a program is as an entry of the node's kinds. Where its two values are, past their bases, the
/// first's nowhere if it is a running value. The two constants. Where the row's leaf goes: past the child's base
/// for one put on the relay channel, the flush's index for one handed to a flush as what its padding rows add.
/// And its flags, a bit each: whether the first value is the sum; whether the sum goes on from its value; whether
/// the row hands its value out; whether the first value is the leaf; whether the leaf goes on from its value;
/// whether the leaf goes on the channel, must be zero, or goes to a flush; whether each value is a coordinate of
/// the table sumcheck's point; and whether the row is a table's first. A step of the constraints' program, whose rows
/// have no leaf, says nothing of one.
fn step_fields(step: &Step, leaves: bool) -> [K; kinds::FIELDS] {
    let ((first, first_coordinate), (second, second_coordinate)) = (
        match step.first {
            First::Read(value) => relative(value),
            First::Sum | First::Leaf => (K(0), false),
        },
        relative(step.second),
    );
    let out = match step.ends {
        Ends::Publish(number) => gpow(super::PUBLISHED + number as u64),
        Ends::Padding(flush) => gpow(flush as u64),
        _ => K(0),
    };
    let flags = [
        step.first == First::Sum,
        step.keep_sum,
        matches!(step.ends, Ends::Table | Ends::Flush),
        step.first == First::Leaf,
        leaves && step.keep_leaf,
        matches!(step.ends, Ends::Publish(_)),
        step.ends == Ends::Zero,
        matches!(step.ends, Ends::Padding(_)),
        first_coordinate,
        second_coordinate,
        step.starts,
    ];
    let flags = (flags.iter().enumerate()).fold(0, |word, (bit, &flag)| word | u64::from(flag) << bit);
    [first, second, step.to_sum, step.to_leaf, out, K(flags)]
}

/// What the node's rows hold of each table, each flush and each column of `kind`, the kind of number `number` among
/// a node's.
///
/// A table: its least height, in unary and packed, bit `j` saying the height is above `j`; whether it is the Keccak
/// table; whether it has flushes; `g` to how many of its columns take a block of the stack; and where `g` to its
/// rows is on the relay channel, past the child's base.
/// A flush: `g` to its table's index; whether it pulls; whether it is gated; whether it is its table's first, and
/// its last; and whether the program has a unit for what its padding rows add.
/// A column: whether it is in the stack.
pub fn shape_entries(kind: &CircuitKind, number: usize) -> Vec<Entry> {
    let program = programs(kind);
    let flag = |flag: bool| K(u64::from(flag));
    let mut entries = Vec::new();
    let mut entry = |section: Section, at: usize, fields: [K; kinds::FIELDS]| {
        entries.push(Entry {
            at: kinds::exponent(number, section, at as u64),
            fields,
        });
    };
    let padded: Vec<usize> = (program.steps.iter())
        .filter_map(|step| match step.ends {
            Ends::Padding(flush) => Some(flush),
            _ => None,
        })
        .collect();
    let (mut flush, mut column) = (0, 0);
    for (t, table) in kind.tables.iter().enumerate() {
        let keccak = t == kind.keccak.table;
        let committed = (table.columns.iter())
            .filter(|column| matches!(column, ColumnKind::Committed))
            .count();
        // The Keccak table's committed columns ride the spare slots of the Keccak states' block.
        let own = if keccak {
            committed.saturating_sub(verifier::layout::QKECCAK_SPARE)
        } else {
            committed
        };
        let (rows, coordinate) = relative(program.rows[t]);
        assert!(!coordinate, "a table's rows are a number's power or the program's");
        entry(
            Section::Tables,
            t,
            [
                K((1 << table.min_log_height) - 1),
                flag(keccak),
                flag(!table.flushes.is_empty()),
                gpow(own as u64),
                rows,
                K(0),
            ],
        );
        for (f, own) in table.flushes.iter().enumerate() {
            entry(
                Section::Flushes,
                flush,
                [
                    gpow(t as u64),
                    flag(own.direction == Direction::Pull),
                    flag(own.gate.is_some()),
                    flag(f == 0),
                    flag(f + 1 == table.flushes.len()),
                    flag(padded.contains(&flush)),
                ],
            );
            flush += 1;
        }
        for own in &table.columns {
            let placed = match own {
                ColumnKind::Committed => true,
                ColumnKind::KeccakIn(_) => keccak,
                _ => false,
            };
            entry(Section::Columns, column, [flag(placed), K(0), K(0), K(0), K(0), K(0)]);
            column += 1;
        }
    }
    entries
}

/// The scans of `kind`'s tables, the kind of number `number` among a node's, at the bus's point and at the table
/// sumcheck's. A scan is an entry, then one a low bit: its table's row of the shape, past the child's base; `g` to
/// how many low bits it has; its tail; where its first sum goes, past the base; and which of its sums go, a bit
/// each. A low bit's is its factor.
pub fn scan_entries(kind: &CircuitKind, number: usize) -> Vec<Entry> {
    let program = programs(kind);
    let mut entries = Vec::new();
    for (scans, section, from) in [
        (&program.scans[0], Section::BusScans, super::SUFFIXES),
        (&program.scans[1], Section::TableScans, super::TABLE_SCANS),
    ] {
        let mut at = 0;
        let mut entry = |fields: [K; kinds::FIELDS]| {
            entries.push(Entry {
                at: kinds::exponent(number, section, at),
                fields,
            });
            at += 1;
        };
        for (scan_number, (scan, gives)) in scans.iter().enumerate() {
            entry([
                gpow(super::SHAPES + scan.table as u64),
                gpow(scan.factors.len() as u64),
                K(scan.tail),
                gpow(from + 2 * scan_number as u64),
                K(u64::from(gives[0]) | u64::from(gives[1]) << 1),
                K(0),
            ]);
            for &(zero, one) in &scan.factors {
                entry([K(zero), K(one), K(0), K(0), K(0), K(0)]);
            }
        }
    }
    entries
}

/// Entries of a kind's header.
pub const HEADER: usize = 4;
/// The last field of a header's last entry, which no other entry of a node's kinds has there: a row that reads it
/// reads a header's entry, so the kind it names is a kind.
pub const HEADER_MARK: K = K(0x6865_6164_6572_2033);

/// The header of `kind`, the kind of number `number` among a node's: what a child's row reads of its kind.
///
/// The first entry is the kind's IV, four words, then whether the kind is the node's own, whose IV the node's kind
/// cannot hold: `iv` is none for it; then `g` to the scans the kind has at the bus's point. The second is, each as a
/// power of `g`: the kind's parameters, the numbers its shape takes, its tables, its flushes, its columns, and the
/// steps of its constraints' program. The third is the steps of its flushes' program, as a power of `g`; where its
/// Keccak table's first output lane's evaluation is, past the child's base; whether the table sumcheck's challenge
/// is drawn under a grind, and `g` to the grind's bits; `g` to the bits of the grind its opening's batching
/// challenge is drawn under; and `g` to the scans the kind has at the table sumcheck's point. The fourth is how many
/// constraints it has, as a word, and the header's mark.
///
/// # Panics
///
/// If the kind's Keccak table has no output lane.
pub fn header_entries(kind: &CircuitKind, number: usize, iv: Option<verifier::Digest>) -> Vec<Entry> {
    let power = |count: usize| gpow(count as u64);
    let program = programs(kind);
    let flushes_count: usize = kind.tables.iter().map(|table| table.flushes.len()).sum();
    let columns: usize = kind.tables.iter().map(TableKind::width).sum();
    let table = &kind.tables[kind.keccak.table];
    let first_output = (table.columns.iter())
        .position(|column| matches!(column, ColumnKind::KeccakOut(0)))
        .expect("a Keccak table's output lanes");
    let outputs: usize = (kind.tables[..kind.keccak.table].iter())
        .map(TableKind::width)
        .sum::<usize>()
        + first_output;
    let constraints_count: usize = kind.tables.iter().map(|table| table.constraints.len()).sum();
    let xi_bits = verifier::grinding_bits((constraints_count + verifier::N_BUS_TREES) as u128 - 1);
    // The claims of the kind's one opening: the ring switch's, one a column in its stack, the Keccak reduction's on
    // its committed outputs, and the out-of-domain one. A committed column is in the stack, and so are the Keccak
    // table's input lanes.
    let stacked = (kind.tables.iter().enumerate())
        .flat_map(|(t, table)| table.columns.iter().map(move |column| (t, column)))
        .filter(|&(t, column)| match column {
            ColumnKind::Committed => true,
            ColumnKind::KeccakIn(_) => t == kind.keccak.table,
            _ => false,
        })
        .count();
    let ring_bits = verifier::batch_grinding_bits(stacked + 3);
    let words = iv.map_or([0; 4], |iv| iv.words());
    let fields = [
        [
            K(words[0]),
            K(words[1]),
            K(words[2]),
            K(words[3]),
            K(u64::from(iv.is_none())),
            power(program.scans[0].len()),
        ],
        [
            power(kind.params),
            power(kind.params + program.derived.len()),
            power(kind.tables.len()),
            power(flushes_count),
            power(columns),
            power(constraints(kind).len()),
        ],
        [
            power(flushes(kind).len() + program.steps.len()),
            gpow(super::EVALS + outputs as u64),
            K(u64::from(xi_bits > 0)),
            gpow(u64::from(xi_bits)),
            gpow(u64::from(ring_bits)),
            power(program.scans[1].len()),
        ],
        [K(constraints_count as u64), K(0), K(0), K(0), K(0), HEADER_MARK],
    ];
    // What a child's row calls runs at least a row: a kind of no number, or of no scan at a point, has no walk.
    assert!(
        kind.params + program.derived.len() > 0 && program.scans.iter().all(|scans| !scans.is_empty()),
        "a kind with a number and a scan at each point"
    );
    (fields.into_iter().enumerate())
        .map(|(at, fields)| Entry {
            at: kinds::exponent(number, Section::Header, at as u64),
            fields,
        })
        .collect()
}

/// The entries of the two programs of `kind`, the kind of number `number` among a node's: the constraints', and
/// the flushes', its leaves' steps then those past them.
pub fn program_entries(kind: &CircuitKind, number: usize) -> Vec<Entry> {
    let section = |section: Section, steps: Vec<Step>| {
        (steps.into_iter().enumerate()).map(move |(at, step)| Entry {
            at: kinds::exponent(number, section, at as u64),
            fields: step_fields(&step, section == Section::Leaves),
        })
    };
    let leaves = [flushes(kind), programs(kind).steps].concat();
    section(Section::Constraints, constraints(kind))
        .chain(section(Section::Leaves, leaves))
        .collect()
}

/// What a program reads past the child's evaluations and the values beside them: the table sumcheck's point on the
/// relay channel and how many coordinates it has, the scans' sums there, two a scan, at the bus's point and at the
/// table sumcheck's, the child's numbers' powers there, and where the program's own values go there. And what the
/// walk leaves: each flush's index whose padding rows add something, with what they add.
pub struct Sources<'a> {
    pub challenges: &'a mut Relay,
    pub rounds: usize,
    pub scans: [&'a mut Relay; 2],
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
    entry: EntryCells,
}

/// The cells a row reads its step's entry by, in the node's kinds: the child's base, where the step's entry is and
/// how often it was read, and where the entry says the row's two values are, past their bases.
#[derive(Clone, Debug)]
struct EntryCells {
    base: Expr,
    at: Expr,
    reads: Expr,
    first: Expr,
    second: Expr,
    /// The flushes' table has more.
    leaf: Option<LeafEntry>,
}

/// What a row of the flushes' table reads its step's entry by, past the constraints' rows' cells: the base of the
/// table sumcheck's point; whether each of the row's values is a coordinate of it; each value's base, the child's or
/// the point's; and where the entry says the row's leaf goes, with the base that is past.
#[derive(Clone, Debug)]
struct LeafEntry {
    point: Expr,
    coordinates: [Expr; 2],
    from: [Expr; 2],
    out: Expr,
    out_base: Expr,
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
        // A row goes on or is its loop's last, and not both.
        t.constrain(&(&(&act + &cont) + &last));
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
        // The rows read their steps in the node's kinds: an entry's fields are the row's own cells, and the row's
        // values are where the entry says, past the child's base. A row of the flushes' table can read a coordinate
        // of the table sumcheck's point, which is past the point's base, and it says where its leaf goes.
        let entry = {
            let [base, at, reads, first_at, second_at] =
                ["base", "entry at", "entry reads", "first at", "second at"].map(|name| t.committed(name));
            let mut flags = vec![(0, fold.clone()), (1, keep_sum.clone()), (2, hands.clone())];
            flags.extend(starts.iter().map(|starts| (10, starts.clone())));
            let mut fields = vec![first_at.clone(), second_at.clone(), to_sum.clone()];
            let more = match &leaf {
                None => {
                    t.constrain(&(&(&base * &first_at) + &first_id));
                    t.constrain(&(&(&base * &second_at) + &second_id));
                    fields.extend([Expr::zero(), Expr::zero()]);
                    None
                }
                Some(l) => {
                    let [point, out, out_base] = ["point", "out at", "out base"].map(|name| t.committed(name));
                    let coordinates = ["first is a coordinate", "second is a coordinate"].map(|name| t.boolean(name));
                    let from = ["first from", "second from"].map(|name| t.committed(name));
                    for ((from, is), (place, id)) in
                        (from.iter().zip(&coordinates)).zip([(&first_at, &first_id), (&second_at, &second_id)])
                    {
                        t.constrain(&(&(from + &base) + &(is * &(&point + &base))));
                        t.constrain(&(&(from * place) + id));
                    }
                    // A leaf on the channel goes past the child's base; one handed to a flush goes by the flush's
                    // index.
                    t.constrain(&(&(&out_base + &(&base * &l.publishes)) + &l.pads));
                    t.constrain(&(&(&out_base * &out) + &l.out_id));
                    flags.extend([
                        (3, l.fold.clone()),
                        (4, l.keep.clone()),
                        (5, l.publishes.clone()),
                        (6, l.zero.clone()),
                        (7, l.pads.clone()),
                        (8, coordinates[0].clone()),
                        (9, coordinates[1].clone()),
                    ]);
                    fields.extend([l.to_leaf.clone(), out.clone()]);
                    Some(LeafEntry {
                        point,
                        coordinates,
                        from,
                        out,
                        out_base,
                    })
                }
            };
            fields.push((flags.iter()).fold(Expr::zero(), |word, (bit, flag)| &word + &(flag * K(1 << bit))));
            super::ext::nonzero(&mut t, &reads, &act);
            t.pull("program: step", Kinds::read(bus, &at, reads.clone(), &fields));
            t.push("program: step back", Kinds::read(bus, &at, &reads * gpow(1), &fields));
            EntryCells {
                base,
                at,
                reads,
                first: first_at,
                second: second_at,
                leaf: more,
            }
        };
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
        let state = |id: Expr, cnt: Expr, index: Expr, sum: &Ext, leaf: Option<&Ext>, step: u64| {
            [
                vec![c(wire), id, ret.clone(), cnt, act.clone(), index],
                sum.coords().to_vec(),
                leaf.map_or(Vec::new(), |l| l.coords().to_vec()),
                // The child's base and, in the flushes' table, the point's; and the entry of the row's step: the
                // next row's is the one after.
                vec![entry.base.clone()],
                entry.leaf.iter().map(|l| l.point.clone()).collect(),
                vec![&entry.at * gpow(step)],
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
                0,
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
        super::ext::nonzero_where(&mut t, &first_reads, &fetch, &act);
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
        super::ext::nonzero(&mut t, &second_reads, &act);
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
                    1,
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
            entry,
        }
    }

    /// The tuple that calls the constraints' table, or with `leaves` the flushes', at row `entry` for the caller
    /// `ret`, over `count` steps. The rows take `bases`: the child's base; for the flushes' table, the base of the
    /// table sumcheck's point, the identifier of its first bit's coordinate; and the identifier of the program's
    /// first step among the node's kinds.
    pub fn call(bus: &Bus, leaves: bool, entry: &Expr, ret: &Expr, count: Expr, bases: &[Expr]) -> Vec<Expr> {
        let (wire, values) = if leaves { (bus.cf_wire, 4) } else { (bus.cn_wire, 2) };
        assert_eq!(bases.len(), if leaves { 3 } else { 2 }, "the bases the rows take");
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
            bases.to_vec(),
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
    /// structure columns' units read, for the flushes'. The rows read their steps in `entries`, the node's kinds, as
    /// the kind of that number; the child's base is `g` to the first exponent, and the base of the table sumcheck's
    /// point `g` to the second.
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
        entries: (&Kinds, usize, u64, u64),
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
                Value::Sum { at_table, scan, above } => {
                    other.expect(missing).scans[usize::from(at_table)].read(2 * scan + usize::from(above))
                }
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
            let (kinds, number, base, point) = entries;
            let section = if self.leaf.is_some() {
                Section::Leaves
            } else {
                Section::Constraints
            };
            let (at, reads, fields) = kinds.take(trace, kinds::exponent(number, section, i as u64));
            assert_eq!(
                fields,
                step_fields(step, self.leaf.is_some()),
                "step {i}: its entry in the node's kinds"
            );
            let cells = &self.entry;
            row.set(&cells.base, gpow(base).0);
            row.set(&cells.at, at);
            row.set(&cells.reads, reads);
            row.set(&cells.first, fields[0].0);
            row.set(&cells.second, fields[1].0);
            if let Some(more) = &cells.leaf {
                row.set(&more.point, gpow(point).0);
                let flags = fields[5].0;
                for (which, bit) in [8, 9].into_iter().enumerate() {
                    let is = flags >> bit & 1;
                    row.set(&more.coordinates[which], is);
                    row.set(&more.from[which], gpow(if is == 1 { point } else { base }).0);
                }
                row.set(&more.out, fields[4].0);
                let out_base = match step.ends {
                    Ends::Publish(_) => gpow(base).0,
                    Ends::Padding(_) => 1,
                    _ => 0,
                };
                row.set(&more.out_base, out_base);
            }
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
