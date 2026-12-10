//! Values of the challenge field `E = K[y]/(y^2 + x y + 1)` in a table: two polynomials in the row's columns, the
//! limbs.

use verifier::circuit::{Expr, TableBuilder};
use verifier::{E, K};

/// `x`, the generator of `K` as a polynomial basis: `y^2 = x y + 1`.
const X: K = K(2);

/// A value of `E` in a row: its limbs, each a polynomial in the row's columns.
#[derive(Clone, Debug)]
pub struct Ext(pub Expr, pub Expr);

impl Ext {
    /// Two new committed columns, a value of `E`.
    pub fn committed(t: &mut TableBuilder, name: &str) -> Self {
        Self(t.committed(format!("{name}.0")), t.committed(format!("{name}.1")))
    }

    /// Zero.
    pub fn zero() -> Self {
        Self(Expr::zero(), Expr::zero())
    }

    /// A value of `K`, as a value of `E`.
    pub fn base(e: &Expr) -> Self {
        Self(e.clone(), Expr::zero())
    }

    /// The sum.
    pub fn plus(&self, other: &Ext) -> Ext {
        Ext(&self.0 + &other.0, &self.1 + &other.1)
    }

    /// The product: of degree two when both are linear.
    pub fn times(&self, other: &Ext) -> Ext {
        let high = &self.1 * &other.1;
        Ext(
            &(&self.0 * &other.0) + &high,
            &(&(&self.0 * &other.1) + &(&self.1 * &other.0)) + &(&high * X),
        )
    }

    /// The product with a value of `K`, a polynomial in the row's columns.
    pub fn times_base(&self, e: &Expr) -> Ext {
        Ext(&self.0 * e, &self.1 * e)
    }

    /// The limbs, as two coordinates of a tuple.
    pub fn coords(&self) -> [Expr; 2] {
        [self.0.clone(), self.1.clone()]
    }
}

/// `a == b`, limb by limb.
pub fn assert_eq(t: &mut TableBuilder, a: &Ext, b: &Ext) {
    t.constrain(&(&a.0 + &b.0));
    t.constrain(&(&a.1 + &b.1));
}

/// A new committed value constrained to `value`, a polynomial of degree two: the value as two columns, linear
/// wherever it is read next.
pub fn define(t: &mut TableBuilder, name: &str, value: &Ext) -> Ext {
    let out = Ext::committed(t, name);
    assert_eq(t, &out, value);
    out
}

/// What the name of the cell that holds a count's inverse starts with: the count's column follows.
pub const INVERSE: &str = "inverse of column ";

/// A count a row reads under is not zero on a row that reads, where `one` is one.
///
/// A reader takes a tuple under its count and puts it back under the next. Under a count of zero the two are one
/// tuple, which reads nothing: the row would hold a value no one put there. The row holds the count's inverse.
pub fn nonzero(t: &mut TableBuilder, count: &Expr, one: &Expr) {
    let column = verifier::circuit::single_column(count);
    let inverse = t.committed(format!("{INVERSE}{column}"));
    t.constrain(&(&(count * &inverse) + one));
}

/// As [`nonzero`], of a read behind a gate: the count is not zero on a row of `act` where the gate is one, and the
/// inverse is zero on a row that does not read. The gate may be a structure column, which goes on past the rows of
/// `act`.
pub fn nonzero_where(t: &mut TableBuilder, count: &Expr, gate: &Expr, act: &Expr) {
    let column = verifier::circuit::single_column(count);
    let inverse = t.committed(format!("{INVERSE}{column}"));
    t.constrain(&(&(count * &inverse) + &(gate * act)));
    t.constrain(&(&(act + gate) * &inverse));
}

/// A row's values, as its table's builder numbers the columns.
#[derive(Clone, Debug, Default)]
pub struct Row(pub Vec<u64>);

impl Row {
    /// A row of `width` columns, zero everywhere.
    pub fn new(width: usize) -> Self {
        Self(vec![0; width])
    }

    /// Set a single column.
    pub fn set(&mut self, column: &Expr, value: u64) {
        self.0[verifier::circuit::single_column(column)] = value;
    }

    /// The value of a single column.
    pub fn get(&self, column: &Expr) -> u64 {
        self.0[verifier::circuit::single_column(column)]
    }

    /// Set a value of `E`, two single columns.
    pub fn set_ext(&mut self, column: &Ext, value: E) {
        self.set(&column.0, value.c0);
        self.set(&column.1, value.c1);
    }
}
