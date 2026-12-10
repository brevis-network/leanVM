//! Kinds of circuits: a circuit whose tables' sizes are parameters of a proof, not of its key.
//!
//! A kind is what the instances of a circuit share: the tables, their columns, their constraints and their flushes.
//! Its parameters (the number of signatures of an aggregation, say) set each table's number of rows, and with it the
//! table's height and its structure columns.
//! A structure column of a kind is a recipe: a closed form in the row index and the parameters that reads no height,
//! so one recipe gives the column of every instance.
//!
//! An instance is a circuit like any other, built from the kind and the parameters alone.
//! A proof of an instance starts its transcript from the kind's IV and leads with its parameters, the first scalars
//! the transcript absorbs: one key, the kind's IV, verifies every instance.

use std::sync::Arc;

use super::structure::Registered;
use super::verify::{CircuitRead, read_circuit};
use super::{
    Circuit, Column, Flush, KeccakSpec, MalformedCircuit, Separable, Structure, Table, gpow, put, put_expr, put_str,
};
use crate::field::K;
use crate::hash::{Digest, keccak_hash};
use crate::multilinear::log2_ceil;
use crate::transcript::Transcript;
use crate::{VerifierError, require};

/// The protocol version a kind's IV leads with.
pub const KIND_TAG: &[u8] = b"leancircuit-kind-v1";

/// Bits of a parameter: a proof announces each as a scalar below `2^PARAM_BITS`.
pub const PARAM_BITS: u32 = 32;

/// A number the parameters of a kind determine: a table's rows, a threshold, an exponent.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Count {
    /// A constant.
    Const(u64),
    /// Parameter `i`.
    Param(usize),
    /// The sum of two counts.
    Sum(Box<Count>, Box<Count>),
    /// A count times a constant.
    Times(Box<Count>, u64),
    /// A count divided by a constant, rounded down.
    Div(Box<Count>, u64),
    /// A count modulo a constant.
    Rem(Box<Count>, u64),
    /// A count less a constant, zero below it.
    Less(Box<Count>, u64),
}

impl Count {
    /// Its value at `params`, `None` if it reads a parameter not given or leaves `u64`.
    pub fn eval(&self, params: &[u64]) -> Option<u64> {
        Some(match self {
            Self::Const(c) => *c,
            Self::Param(i) => *params.get(*i)?,
            Self::Sum(a, b) => a.eval(params)?.checked_add(b.eval(params)?)?,
            Self::Times(a, c) => a.eval(params)?.checked_mul(*c)?,
            Self::Div(a, c) => a.eval(params)?.checked_div(*c)?,
            Self::Rem(a, c) => a.eval(params)?.checked_rem(*c)?,
            Self::Less(a, c) => a.eval(params)?.saturating_sub(*c),
        })
    }

    /// Its value if it reads no parameter.
    pub fn constant(&self) -> Option<u64> {
        self.eval(&[])
    }

    /// A count that reads no parameter is its value.
    fn folded(self) -> Self {
        self.constant().map_or(self, Self::Const)
    }

    /// The count divided by `c`, rounded up.
    pub fn div_ceil(self, c: u64) -> Self {
        (self + (c - 1)) / c
    }

    /// The count less `c`, zero below it.
    pub fn less(self, c: u64) -> Self {
        Self::Less(Box::new(self), c).folded()
    }

    fn encode(&self, out: &mut Vec<u8>) {
        let (tag, inner, value): (u64, Option<&Count>, u64) = match self {
            Self::Const(c) => (0, None, *c),
            Self::Param(i) => (1, None, *i as u64),
            Self::Sum(a, b) => {
                put(out, 2);
                a.encode(out);
                b.encode(out);
                return;
            }
            Self::Times(a, c) => (3, Some(a), *c),
            Self::Div(a, c) => (4, Some(a), *c),
            Self::Rem(a, c) => (5, Some(a), *c),
            Self::Less(a, c) => (6, Some(a), *c),
        };
        put(out, tag);
        put(out, value);
        if let Some(inner) = inner {
            inner.encode(out);
        }
    }
}

impl From<u64> for Count {
    fn from(c: u64) -> Self {
        Self::Const(c)
    }
}

impl std::ops::Add for Count {
    type Output = Count;
    fn add(self, other: Count) -> Count {
        Count::Sum(Box::new(self), Box::new(other)).folded()
    }
}

impl std::ops::Add<u64> for Count {
    type Output = Count;
    fn add(self, c: u64) -> Count {
        if c == 0 { self } else { self + Count::Const(c) }
    }
}

impl std::ops::Mul<u64> for Count {
    type Output = Count;
    fn mul(self, c: u64) -> Count {
        if c == 1 {
            self
        } else {
            Count::Times(Box::new(self), c).folded()
        }
    }
}

impl std::ops::Div<u64> for Count {
    type Output = Count;
    /// The count divided by `c`, rounded down.
    fn div(self, c: u64) -> Count {
        Count::Div(Box::new(self), c).folded()
    }
}

impl std::ops::Rem<u64> for Count {
    type Output = Count;
    fn rem(self, c: u64) -> Count {
        Count::Rem(Box::new(self), c).folded()
    }
}

/// A scalar the parameters of a kind determine.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Scalar {
    /// A constant.
    Const(K),
    /// `g^count`.
    Gpow(Count),
    /// `values[count]`: one value per case of a small count.
    Select(Count, Vec<K>),
}

impl Scalar {
    fn eval(&self, params: &[u64]) -> Option<K> {
        Some(match self {
            Self::Const(c) => *c,
            Self::Gpow(count) => gpow(count.eval(params)?),
            Self::Select(count, values) => *values.get(usize::try_from(count.eval(params)?).ok()?)?,
        })
    }

    fn encode(&self, out: &mut Vec<u8>) {
        match self {
            Self::Const(c) => {
                put(out, 0);
                put(out, c.0);
            }
            Self::Gpow(count) => {
                put(out, 1);
                count.encode(out);
            }
            Self::Select(count, values) => {
                put(out, 2);
                count.encode(out);
                put(out, values.len() as u64);
                for v in values {
                    put(out, v.0);
                }
            }
        }
    }
}

/// A function of the row index that a recipe's term multiplies: each is separable over the row bits, or a short
/// sum of separable terms, at every height.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Atom {
    /// `prod_k f_k(z_k)` over the low bits, `(f_k(0), f_k(1))` each: the table is at least that tall.
    Bits(Vec<(K, K)>),
    /// `g^(stride * (z >> shift))`, over every bit of the height from `shift` up.
    Gpow {
        /// The low bits it skips.
        shift: usize,
        /// The exponent's step per unit of `z >> shift`.
        stride: u64,
    },
    /// The indicator of row `count`, zero when the table has no such row.
    At(Count),
    /// The indicator of the rows below `count`.
    Below(Count),
}

impl Atom {
    fn instantiate(&self, params: &[u64], log_height: usize) -> Option<Structure> {
        Some(match self {
            Self::Bits(factors) => {
                if factors.len() > log_height {
                    return None;
                }
                Structure::separable(vec![Separable {
                    coeff: K(1),
                    factors: factors.clone(),
                }])
            }
            Self::Gpow { shift, stride } => {
                let mut factors = Vec::with_capacity(log_height);
                for k in 0..log_height {
                    let step = match k.checked_sub(*shift) {
                        None => 0,
                        Some(up) => stride.checked_mul(1u64.checked_shl(up as u32)?)?,
                    };
                    factors.push((K(1), gpow(step)));
                }
                Structure::separable(vec![Separable { coeff: K(1), factors }])
            }
            Self::At(count) => {
                let row = count.eval(params)?;
                if row >> log_height != 0 {
                    Structure::default()
                } else {
                    Structure::pattern(row, log_height)
                }
            }
            Self::Below(count) => Structure::less_than(count.eval(params)?.min(1 << log_height), log_height),
        })
    }

    fn encode(&self, out: &mut Vec<u8>) {
        match self {
            Self::Bits(factors) => {
                put(out, 0);
                put(out, factors.len() as u64);
                for (a, b) in factors {
                    put(out, a.0);
                    put(out, b.0);
                }
            }
            Self::Gpow { shift, stride } => {
                put(out, 1);
                put(out, *shift as u64);
                put(out, *stride);
            }
            Self::At(count) => {
                put(out, 2);
                count.encode(out);
            }
            Self::Below(count) => {
                put(out, 3);
                count.encode(out);
            }
        }
    }
}

/// One term of a recipe: the product of its scalars and of its atoms.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RecipeTerm {
    /// The scalars it multiplies.
    pub scalars: Vec<Scalar>,
    /// The functions of the row index it multiplies.
    pub atoms: Vec<Atom>,
}

impl RecipeTerm {
    fn instantiate(&self, params: &[u64], log_height: usize) -> Option<Structure> {
        let mut coeff = K(1);
        for scalar in &self.scalars {
            coeff = coeff * scalar.eval(params)?;
        }
        let mut product: Option<Structure> = None;
        for atom in &self.atoms {
            let factor = atom.instantiate(params, log_height)?;
            product = Some(match product {
                None => factor,
                Some(p) => p.times(&factor),
            });
        }
        Some(product.unwrap_or_else(|| Structure::constant(K(1))).scaled(coeff))
    }
}

/// A structure column of a kind: a sum of terms, each a product of scalars and of functions of the row index, plus
/// a registered column if there is one.
/// At a table's height and the parameters of an instance it is that instance's structure column.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Recipe {
    /// The terms it sums.
    pub terms: Vec<RecipeTerm>,
    /// Values on the first rows, zero past them: of a table whose rows are a constant.
    pub registered: Option<Arc<Registered>>,
}

impl Recipe {
    fn term(scalars: Vec<Scalar>, atoms: Vec<Atom>) -> Self {
        Self {
            terms: vec![RecipeTerm { scalars, atoms }],
            registered: None,
        }
    }

    /// The constant column.
    pub fn constant(c: K) -> Self {
        Self::term(vec![Scalar::Const(c)], Vec::new())
    }

    /// The column that holds a scalar on every row.
    pub fn scalar(s: Scalar) -> Self {
        Self::term(vec![s], Vec::new())
    }

    /// `g^(base + stride * z)`: an identifier per row.
    pub fn gpow_rows(base: u64, stride: u64) -> Self {
        Self::gpow_high(base, 0, stride)
    }

    /// `g^(base + stride * (z >> shift))`: an identifier per group of `2^shift` rows.
    pub fn gpow_high(base: u64, shift: usize, stride: u64) -> Self {
        Self::term(vec![Scalar::Const(gpow(base))], vec![Atom::Gpow { shift, stride }])
    }

    /// The indicator of the rows whose low `bits` bits are `pattern`'s.
    pub fn pattern(pattern: u64, bits: usize) -> Self {
        Structure::pattern(pattern, bits).into()
    }

    /// The indicator of row `count`.
    pub fn at(count: Count) -> Self {
        Self::term(vec![Scalar::Const(K(1))], vec![Atom::At(count)])
    }

    /// The indicator of the rows below `count`.
    pub fn below(count: Count) -> Self {
        Self::term(vec![Scalar::Const(K(1))], vec![Atom::Below(count)])
    }

    /// The pointwise product of two recipes.
    ///
    /// # Panics
    ///
    /// On a registered column, as `Structure::times`.
    pub fn times(&self, other: &Recipe) -> Recipe {
        assert!(
            self.registered.is_none() && other.registered.is_none(),
            "no product of registered columns"
        );
        let mut terms = Vec::with_capacity(self.terms.len() * other.terms.len());
        for a in &self.terms {
            for b in &other.terms {
                let mut term = a.clone();
                for scalar in &b.scalars {
                    term.push_scalar(scalar.clone());
                }
                term.atoms.extend(b.atoms.iter().cloned());
                terms.push(term);
            }
        }
        Recipe {
            terms,
            registered: None,
        }
    }

    /// The recipe times a scalar.
    ///
    /// # Panics
    ///
    /// On a registered column.
    pub fn scaled(mut self, s: Scalar) -> Recipe {
        assert!(self.registered.is_none(), "a registered column is scaled in its values");
        for term in &mut self.terms {
            term.push_scalar(s.clone());
        }
        self
    }

    /// The structure column it is in a table of height `2^log_height`, at `params`.
    /// `None` if a count leaves its range or a term reads a bit past the height.
    pub fn instantiate(&self, params: &[u64], log_height: usize) -> Option<Structure> {
        let mut out = Structure {
            terms: Vec::new(),
            registered: self.registered.clone(),
        };
        for term in &self.terms {
            out.terms.extend(term.instantiate(params, log_height)?.terms);
        }
        Some(out)
    }

    fn encode(&self, out: &mut Vec<u8>) {
        // A registered column is bound by its length and digest.
        match &self.registered {
            None => put(out, 0),
            Some(r) => {
                put(out, 1 + r.values().len() as u64);
                out.extend(r.digest());
            }
        }
        put(out, self.terms.len() as u64);
        for term in &self.terms {
            put(out, term.scalars.len() as u64);
            for scalar in &term.scalars {
                scalar.encode(out);
            }
            put(out, term.atoms.len() as u64);
            for atom in &term.atoms {
                atom.encode(out);
            }
        }
    }
}

impl RecipeTerm {
    /// Multiply by a scalar, constants folded into one.
    fn push_scalar(&mut self, s: Scalar) {
        if let (Scalar::Const(c), Some(Scalar::Const(first))) = (&s, self.scalars.first_mut()) {
            *first = *first * *c;
        } else {
            self.scalars.push(s);
        }
    }
}

impl From<Structure> for Recipe {
    /// A structure column as a recipe: one that reads the low bits its terms name, whatever the height.
    fn from(s: Structure) -> Self {
        let terms = (s.terms.into_iter())
            .map(|t| RecipeTerm {
                scalars: vec![Scalar::Const(t.coeff)],
                atoms: if t.factors.is_empty() {
                    Vec::new()
                } else {
                    vec![Atom::Bits(t.factors)]
                },
            })
            .collect();
        Self {
            terms,
            registered: s.registered,
        }
    }
}

impl std::ops::Add for Recipe {
    type Output = Recipe;
    /// # Panics
    ///
    /// If both are registered.
    fn add(mut self, other: Recipe) -> Recipe {
        self.terms.extend(other.terms);
        assert!(
            self.registered.is_none() || other.registered.is_none(),
            "one registered part"
        );
        self.registered = self.registered.or(other.registered);
        self
    }
}

/// What a column of a kind's table is: a table's column, its structure a recipe.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ColumnKind {
    /// A column the prover commits.
    Committed,
    /// A public function of the row index and the parameters.
    Structure(Recipe),
    /// Input lane `l` of the Keccak component's permutation.
    KeccakIn(usize),
    /// Output lane `l` of the Keccak component's permutation.
    KeccakOut(usize),
}

/// One table of a kind: a table whose rows are a count, and whose height is the least power of two that holds them,
/// from `2^min_log_height` up.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TableKind {
    /// Its name, for diagnostics.
    pub name: String,
    /// The rows that flush.
    pub rows: Count,
    /// The log of its least height: its recipes read that many low bits at most.
    pub min_log_height: usize,
    /// Its columns, in local order.
    pub columns: Vec<ColumnKind>,
    /// Each column's name, for diagnostics.
    pub names: Vec<String>,
    /// The values a padding row holds in its committed columns, zero elsewhere.
    pub padding: Vec<K>,
    /// Polynomials that vanish on every row.
    pub constraints: Vec<super::Expr>,
    /// The tuples each active row flushes.
    pub flushes: Vec<Flush>,
}

impl TableKind {
    /// Its number of columns.
    pub fn width(&self) -> usize {
        self.columns.len()
    }

    /// The table of the instance at `params`.
    ///
    /// # Errors
    ///
    /// If a count leaves its range, the table its greatest height, or a recipe reads a bit past the height.
    pub fn instantiate(&self, params: &[u64]) -> Result<Table, MalformedCircuit> {
        let fail = |what: &str| MalformedCircuit(format!("table {}: {what}", self.name));
        let rows = self
            .rows
            .eval(params)
            .ok_or_else(|| fail("its rows leave their range"))?;
        let log_height = log2_ceil(rows).max(self.min_log_height);
        if log_height > crate::MAX_TABLE_LOG {
            return Err(fail("taller than a table gets"));
        }
        // A registered column's values are a table's whole rows: a verifier weighs them over the table's height,
        // which a proof's parameters must not choose.
        let registered = (self.columns.iter())
            .any(|column| matches!(column, ColumnKind::Structure(recipe) if recipe.registered.is_some()));
        if registered && !matches!(self.rows, Count::Const(_)) {
            return Err(fail("a registered column in a table whose rows are no constant"));
        }
        let mut columns = Vec::with_capacity(self.columns.len());
        for (c, column) in self.columns.iter().enumerate() {
            columns.push(match column {
                ColumnKind::Committed => Column::Committed,
                ColumnKind::Structure(recipe) => Column::Structure(
                    recipe
                        .instantiate(params, log_height)
                        .ok_or_else(|| fail(&format!("structure column {c} ({}) has no value there", self.names[c])))?,
                ),
                ColumnKind::KeccakIn(l) => Column::KeccakIn(*l),
                ColumnKind::KeccakOut(l) => Column::KeccakOut(*l),
            });
        }
        Ok(Table {
            name: self.name.clone(),
            rows,
            log_height,
            columns,
            names: self.names.clone(),
            padding: self.padding.clone(),
            constraints: self.constraints.clone(),
            flushes: self.flushes.clone(),
        })
    }

    /// The table of a kind with no parameter.
    ///
    /// # Panics
    ///
    /// If the table reads a parameter, or is not one an instance has.
    pub fn fixed(&self) -> Table {
        self.instantiate(&[]).expect("a table of constant counts")
    }

    fn encode(&self, out: &mut Vec<u8>) {
        put_str(out, &self.name);
        self.rows.encode(out);
        put(out, self.min_log_height as u64);
        put(out, self.columns.len() as u64);
        for (column, padding) in self.columns.iter().zip(&self.padding) {
            match column {
                ColumnKind::Committed => put(out, 0),
                ColumnKind::Structure(recipe) => {
                    put(out, 1);
                    recipe.encode(out);
                }
                ColumnKind::KeccakIn(l) => put(out, 2 + 2 * *l as u64),
                ColumnKind::KeccakOut(l) => put(out, 3 + 2 * *l as u64),
            }
            put(out, padding.0);
        }
        put(out, self.constraints.len() as u64);
        for c in &self.constraints {
            put_expr(out, c);
        }
        put(out, self.flushes.len() as u64);
        for f in &self.flushes {
            put(out, u64::from(f.direction == super::Direction::Push));
            put(out, f.gate.map_or(u64::MAX, |g| g as u64));
            put(out, f.coords.len() as u64);
            for c in &f.coords {
                put_expr(out, c);
            }
        }
    }
}

/// A kind of circuit: what its instances share, and how many parameters tell them apart.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CircuitKind {
    /// Its name, which its IV binds with everything else.
    pub name: String,
    /// The number of parameters of an instance.
    pub params: usize,
    /// The tables.
    pub tables: Vec<TableKind>,
    /// The Keccak component.
    pub keccak: KeccakSpec,
    /// The channel of the public tuple.
    pub public_channel: K,
}

impl CircuitKind {
    /// The kind's IV: the hash of the protocol version and of every part of the kind.
    /// It reads no parameter, no height and no row count, so it is one key for every instance.
    pub fn iv(&self) -> Digest {
        let mut out = KIND_TAG.to_vec();
        put_str(&mut out, &self.name);
        put(&mut out, self.params as u64);
        put(&mut out, self.keccak.table as u64);
        put(&mut out, self.public_channel.0);
        put(&mut out, self.tables.len() as u64);
        for t in &self.tables {
            t.encode(&mut out);
        }
        keccak_hash(&out)
    }

    /// The circuit of the instance at `params`.
    ///
    /// # Errors
    ///
    /// If the parameters are not the kind's, or a table has no instance there.
    pub fn instantiate(&self, params: &[u64]) -> Result<Circuit, MalformedCircuit> {
        if params.len() != self.params {
            return Err(MalformedCircuit(format!(
                "{}: {} parameters given, {} expected",
                self.name,
                params.len(),
                self.params
            )));
        }
        let tables = (self.tables.iter())
            .map(|t| t.instantiate(params))
            .collect::<Result<Vec<_>, _>>()?;
        let name = if params.is_empty() {
            self.name.clone()
        } else {
            format!("{} {params:?}", self.name)
        };
        Ok(Circuit {
            name,
            tables,
            keccak: self.keccak,
            public_channel: self.public_channel,
        })
    }
}

/// Verify that `proof` shows an instance of `kind` satisfied on the 32-byte `public_input`, with the kind's IV
/// computed beforehand: its verification key.
/// The proof names its instance: its transcript starts from the kind's IV and leads with the parameters.
/// Returns them.
///
/// # Errors
///
/// The first check the proof fails, or a shape error if the kind has no instance at the parameters.
/// An IV that is not the kind's fails every honest proof.
pub fn verify_kind(
    kind: &CircuitKind,
    kind_iv: Digest,
    public_input: &[u8; 32],
    proof: &[u8],
) -> Result<Vec<u64>, VerifierError> {
    read_kind(kind, kind_iv, public_input, proof).map(|(params, ..)| params)
}

/// Verify as `verify_kind` does, and return the parameters, the instance at them, and what the walk read and
/// derived: the parameters are the first scalars it read.
///
/// # Errors
///
/// As `verify_kind`.
pub fn read_kind(
    kind: &CircuitKind,
    kind_iv: Digest,
    public_input: &[u8; 32],
    proof: &[u8],
) -> Result<(Vec<u64>, Circuit, CircuitRead), VerifierError> {
    let mut transcript = Transcript::new(proof, kind_iv, Digest(*public_input), true);
    let mut params = Vec::with_capacity(kind.params);
    for _ in 0..kind.params {
        let param = transcript.next_scalar()?;
        require(param.c1 == 0, VerifierError::AnnouncedHighLimb)?;
        require(param.c0 >> PARAM_BITS == 0, VerifierError::CircuitShape)?;
        params.push(param.c0);
    }
    let circuit = kind.instantiate(&params).map_err(|_| VerifierError::CircuitShape)?;
    let read = read_circuit(&circuit, transcript, public_input)?;
    Ok((params, circuit, read))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n() -> Count {
        Count::Param(0)
    }

    /// Counts are what their names say, and a count of constants is a constant.
    #[test]
    fn counts_evaluate() {
        let blocks = (n() * 64) / 136 + 1;
        for (params, want) in [(1u64, 1u64), (2, 1), (3, 2), (17, 9), (1300, 612)] {
            assert_eq!(blocks.eval(&[params]), Some(want));
        }
        assert_eq!(((n() * 8) % 17).eval(&[1300]), Some(8 * 1300 % 17));
        assert_eq!(n().less(5).eval(&[3]), Some(0));
        assert_eq!(n().less(5).div_ceil(17).eval(&[23]), Some(2));
        assert_eq!(n().eval(&[]), None, "a parameter not given");
        assert_eq!((n() * u64::MAX).eval(&[2]), None, "past u64");
        assert_eq!((Count::from(3) * 4 + 5) / 2, Count::Const(8));
    }

    /// A kind's IV binds the parts of the kind a proof is checked against: a change to any of these is another
    /// key.
    #[test]
    fn the_kind_iv_binds_its_parts() {
        use super::super::{Channels, Direction, Expr, KeccakChannels, Structure, TableBuilder, keccak_component_kind};
        let mut channels = Channels::default();
        let public_channel = channels.fresh();
        let channel = channels.fresh();
        let keccak = KeccakChannels::new(&mut channels);
        let mut t = TableBuilder::new("t", n() * 3 + 1);
        let gate = t.boolean("g");
        let x = t.committed("x");
        let id = t.structure("id", Recipe::gpow_rows(5, 3) + Recipe::below(n()));
        t.constrain(&(&x * &gate));
        t.flush(
            Direction::Push,
            "push".into(),
            vec![Expr::constant(channel), x.clone(), id],
            Some(&gate),
        );
        let mut u = TableBuilder::new("u", n());
        let y = u.committed("y");
        let constants = u.structure("constants", Recipe::constant(K(1)));
        u.pull("pull", vec![Expr::constant(channel), y, constants]);
        let base = CircuitKind {
            name: "kind".into(),
            params: 1,
            tables: vec![t.build(), u.build(), keccak_component_kind(&keccak, n())],
            keccak: KeccakSpec {
                table: 2,
                channels: keccak,
            },
            public_channel,
        };
        let iv = base.iv();
        fn recipe(kind: &mut CircuitKind) -> &mut Recipe {
            let table = &mut kind.tables[0];
            let column = (table
                .columns
                .iter()
                .position(|column| matches!(column, ColumnKind::Structure(_))))
            .expect("a structure column");
            let ColumnKind::Structure(recipe) = &mut table.columns[column] else {
                unreachable!("a structure column")
            };
            recipe
        }
        let edits: [&dyn Fn(&mut CircuitKind); 13] = [
            &|kind| kind.name.push('x'),
            &|kind| kind.params = 2,
            &|kind| kind.public_channel = K(kind.public_channel.0 ^ 1),
            &|kind| kind.keccak.table = 1,
            &|kind| kind.tables[0].rows = n() * 3 + 2,
            &|kind| kind.tables[0].min_log_height += 1,
            &|kind| kind.tables[0].padding[1] = K(9),
            &|kind| kind.tables[0].constraints[0] = Expr::col(1),
            &|kind| kind.tables[0].flushes[0].gate = None,
            &|kind| kind.tables[0].flushes[0].coords.truncate(2),
            &|kind| recipe(kind).terms[0].scalars.push(Scalar::Const(K(3))),
            &|kind| recipe(kind).terms[0].atoms.clear(),
            &|kind| recipe(kind).registered = Structure::registered(vec![7]).registered,
        ];
        for (i, edit) in edits.iter().enumerate() {
            let mut kind = base.clone();
            edit(&mut kind);
            assert_ne!(kind.iv(), iv, "edit {i}");
        }
    }

    /// Each recipe is, at every height, the column the height-specific constructor gives.
    #[test]
    fn recipes_are_the_columns_of_every_height() {
        for log_height in 0..8usize {
            let at = |r: &Recipe, params: &[u64]| r.instantiate(params, log_height).expect("in range");
            assert_eq!(
                at(&Recipe::gpow_rows(5, 3), &[]),
                Structure::gpow_index(5, 3, log_height)
            );
            let steps: Vec<u64> = (0..log_height).map(|i| if i < 2 { 0 } else { 7 << (i - 2) }).collect();
            assert_eq!(at(&Recipe::gpow_high(4, 2, 7), &[]), Structure::gpow_affine(4, &steps));
            for rows in 0..=1u64 << log_height {
                let padding = Recipe::constant(K(1)) + Recipe::below(n());
                assert_eq!(at(&padding, &[rows]), super::super::padding_indicator(rows, log_height));
            }
            for row in 0..10u64 {
                let values = at(&Recipe::at(n()), &[row]).values(log_height);
                for (z, &v) in values.iter().enumerate() {
                    assert_eq!(v, u64::from(z as u64 == row), "height {log_height} row {row}");
                }
            }
        }
    }

    /// A product of recipes is the product of their columns, and a scalar selects by a count.
    #[test]
    fn recipes_multiply() {
        let log_height = 5;
        let class = Recipe::pattern(2, 3);
        let gate = class.times(&Recipe::below(n() * 8));
        let pad = Scalar::Select(n() % 3, vec![K(7), K(0), K(9)]);
        let scaled = gate.clone().scaled(pad);
        for params in 0..6u64 {
            let gate = gate.instantiate(&[params], log_height).expect("in range");
            let scaled = scaled.instantiate(&[params], log_height).expect("in range");
            let factor = [7, 0, 9][params as usize % 3];
            for z in 0..1u64 << log_height {
                let want = u64::from(z % 8 == 2 && z < 8 * params);
                assert_eq!(gate.at(z), K(want), "params {params} row {z}");
                assert_eq!(scaled.at(z), K(want * factor), "params {params} row {z}");
            }
        }
        assert!(
            class.instantiate(&[], 2).is_none(),
            "a pattern of three bits in a table of four rows"
        );
    }

    /// A structure column is the recipe of itself.
    #[test]
    fn a_structure_column_is_its_own_recipe() {
        for s in [
            Structure::constant(K(5)),
            Structure::pattern(3, 4),
            Structure::by_low_bits(&[K(1), K(0), K(6), K(2)]),
            Structure::less_than(11, 4),
            Structure::gpow_index(9, 2, 4),
            Structure::registered(vec![1, 2, 3]),
        ] {
            assert_eq!(Recipe::from(s.clone()).instantiate(&[], 4), Some(s));
        }
    }
}
