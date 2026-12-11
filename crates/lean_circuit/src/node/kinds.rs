//! The kinds of child a node takes, as data of the node's own kind: a table of entries the node's rows read.
//!
//! What the node holds of a kind of child, its programs and what it says of its tables, its flushes and its columns,
//! is a table of registered columns: an entry a row, an identifier and a few fields. The identifier is `g` to the
//! kind's number among the node's, a section of the kind's data, and the entry's place in the section.
//!
//! An entry is read as often as rows ask, as a value on the relay channel is. Its row puts it on the channel under
//! no count and takes it back under the count its readers left; a reader takes it under a count and puts it back
//! under the next. A reader's fields are its own cells, so what it holds is what the entry says, and the entry it
//! reads is the one its state names: the child's kind, the section, the place its rows have come to.
//!
//! The table's rows are a constant, an entry each, whatever children the node has: the data of every kind is in
//! every node's proof.
//!
//! WHIR's configuration is in the table too, an entry a level of every rate and stack the verifier admits: it is no
//! kind's, and its identifiers are below every kind's.

use std::collections::BTreeMap;

use verifier::circuit::{Expr, Structure, TableBuilder, TableKind};

use primitives::field::{F64, F128};

use super::gpow;
use verifier::{E, K};

use super::{Bus, Trace};

/// Fields of an entry.
pub const FIELDS: usize = 6;
/// The log of the columns the table's constants are, as one polynomial: an entry's identifier, its fields, and a
/// column of zeros.
pub const COLUMNS_LOG: usize = 3;

const _: () = assert!(1 + FIELDS < 1 << COLUMNS_LOG);
/// The log of the exponents a kind's entries keep to themselves, and of those a section of them does.
const KIND_LOG: u32 = 44;
const SECTION_LOG: u32 = 24;

/// A section of a kind's data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Section {
    /// What a child's row reads of its kind: its IV, and how many of each thing it has.
    Header = 0,
    /// The steps of the constraints' program.
    Constraints = 1,
    /// The steps of the flushes' program.
    Leaves = 2,
    /// The kind's tables, its flushes and its columns: what the node's rows hold of each.
    Tables = 3,
    Flushes = 4,
    Columns = 5,
    /// The scans of the kind's tables at the bus's point, and at the table sumcheck's: a scan's entry, then one a
    /// low bit of it.
    BusScans = 6,
    TableScans = 7,
}

/// The exponent of the identifier of entry `at` of `section` of the kind of number `kind`.
///
/// # Panics
///
/// If the entry's place is past a section's exponents.
pub const fn exponent(kind: usize, section: Section, at: u64) -> u64 {
    assert!(at < 1 << SECTION_LOG, "an entry within its section");
    ((kind as u64 + 1) << KIND_LOG) + ((section as u64) << SECTION_LOG) + at
}

/// Whether `at` is the exponent of the identifier of entry `place` of `section` of some kind.
pub const fn is(at: u64, section: Section, place: u64) -> bool {
    at >> KIND_LOG > 0 && at % (1 << KIND_LOG) == ((section as u64) << SECTION_LOG) + place
}

/// The exponent of the identifier before a kind's first: the kind's base, which its sections' are multiples of.
pub const fn base(kind: usize) -> u64 {
    (kind as u64 + 1) << KIND_LOG
}

/// The power of `g` that takes a kind's base to the identifier of a section's first entry.
pub fn section(section: Section) -> K {
    gpow((section as u64) << SECTION_LOG)
}

/// The exponent of the identifier of the entry of WHIR's level `level`, at rate `2^-log_inv_rate` over a stack of
/// `2^stack_log` words: below every kind's base. The next level's is `LEVEL_STEP` on.
pub const fn level(log_inv_rate: usize, level: usize, stack_log: usize) -> u64 {
    (1 << (KIND_LOG - 1)) + ((log_inv_rate as u64) << 16) + level as u64 * LEVEL_STEP + stack_log as u64
}

/// The exponents between a level's entry and the next level's.
pub const LEVEL_STEP: u64 = 1 << 8;

/// An entry: the exponent of its identifier, and its fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub at: u64,
    pub fields: [K; FIELDS],
}

/// The kinds' table.
#[derive(Clone, Debug)]
pub struct Kinds {
    /// Its index among the circuit's tables.
    pub table: usize,
    reads: Expr,
    /// The entries, a row each, and each one's row by its identifier's exponent.
    pub entries: Vec<Entry>,
    rows: BTreeMap<u64, usize>,
    /// The entries' identifiers.
    ids: Vec<K>,
}

impl Kinds {
    /// The table of `entries`.
    ///
    /// # Panics
    ///
    /// If two entries share an identifier.
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, entries: Vec<Entry>) -> Self {
        let mut t = TableBuilder::new("node kinds", entries.len() as u64);
        let reads = t.committed("reads");
        // No task of the prover's pool: a verifier builds the table too, and has no pool.
        let ids: Vec<K> = entries.iter().map(|entry| gpow(entry.at)).collect();
        let id = t.structure("id", Structure::registered(ids.iter().map(|id| id.0).collect()));
        let fields: [Expr; FIELDS] = std::array::from_fn(|f| {
            t.structure(
                format!("field {f}"),
                Structure::registered(entries.iter().map(|entry| entry.fields[f].0).collect()),
            )
        });
        t.push("kinds: an entry", Self::read(bus, &id, Expr::one(), &fields));
        t.pull("kinds: the entry back", Self::read(bus, &id, reads.clone(), &fields));
        let rows: BTreeMap<u64, usize> = (entries.iter().enumerate())
            .map(|(row, entry)| (entry.at, row))
            .collect();
        assert_eq!(rows.len(), entries.len(), "an identifier an entry");
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            reads,
            entries,
            rows,
            ids,
        }
    }

    /// The variables of the table's constants as one polynomial: a column's, then a row's.
    pub fn variables(&self) -> usize {
        COLUMNS_LOG + self.entries.len().next_power_of_two().trailing_zeros() as usize
    }

    /// The table's constants as one multilinear polynomial, at `point`: its first coordinates pick the column, the
    /// identifier's then each field's, and the others the row, each from its low bit.
    ///
    /// # Panics
    ///
    /// If the point is not of the polynomial's variables.
    pub fn value(&self, point: &[E]) -> E {
        assert_eq!(point.len(), self.variables(), "a coordinate a variable");
        let kernel = |point: &[E]| {
            let mut kernel = vec![F128::ZERO; 1 << point.len()];
            kernel[0] = F128::ONE;
            for (k, &coordinate) in point.iter().enumerate() {
                let coordinate = F128::from(coordinate);
                let (low, high) = kernel[..2 << k].split_at_mut(1 << k);
                for (low, high) in low.iter_mut().zip(high) {
                    *high = *low * coordinate;
                    *low += *high;
                }
            }
            kernel
        };
        let (column, row) = point.split_at(COLUMNS_LOG);
        let (columns, rows) = (kernel(column), kernel(row));
        // Each column's constants against the rows' weights, then the columns against theirs, on the prover's field,
        // whose products are the machine's. Most constants are zero or one, which cost no product. On the caller's
        // thread: a verifier evaluates the table, and has no pool.
        let mut sums = [F128::ZERO; 1 + FIELDS];
        for ((entry, &id), &weight) in self.entries.iter().zip(&self.ids).zip(&rows) {
            for (sum, constant) in sums.iter_mut().zip(std::iter::once(id).chain(entry.fields)) {
                match constant.0 {
                    0 => {}
                    1 => *sum += weight,
                    constant => *sum += weight.mul_base(F64(constant)),
                }
            }
        }
        E::from((sums.iter().zip(&columns)).fold(F128::ZERO, |value, (&sum, &column)| value + sum * column))
    }

    /// The table's constants on the cube of its variables: the value at a column and a row is at the index whose
    /// low bits are the column's and whose others are the row's.
    pub fn cube(&self) -> Vec<K> {
        let mut cube = vec![K(0); 1 << self.variables()];
        for ((entry, &id), cells) in (self.entries.iter().zip(&self.ids)).zip(cube.chunks_mut(1 << COLUMNS_LOG)) {
            cells[0] = id;
            cells[1..=FIELDS].copy_from_slice(&entry.fields);
        }
        cube
    }

    /// The tuple of the entry of identifier `id` under `count`, its first fields `fields` and the others zero.
    pub fn read(bus: &Bus, id: &Expr, count: Expr, fields: &[Expr]) -> Vec<Expr> {
        assert!(fields.len() <= FIELDS, "an entry's fields");
        let mut tuple = vec![Expr::constant(bus.kinds), id.clone(), count];
        tuple.extend(fields.iter().cloned());
        tuple.resize(3 + FIELDS, Expr::zero());
        tuple
    }

    /// Read the entry whose identifier's exponent is `at`: its identifier, the count the reader takes it under, and
    /// its fields.
    ///
    /// # Panics
    ///
    /// If the table has no such entry.
    pub fn take(&self, trace: &mut Trace, at: u64) -> (u64, u64, [K; FIELDS]) {
        let row = *self.rows.get(&at).expect("an entry of the node's kinds");
        trace.kinds.resize(self.entries.len(), 0);
        let count = trace.kinds[row];
        trace.kinds[row] += 1;
        (gpow(at).0, gpow(count).0, self.entries[row].fields)
    }

    /// The table's rows, once every reader has read: an entry's row takes it back under the count its readers left.
    pub fn fill(&self, trace: &mut Trace) {
        trace.kinds.resize(self.entries.len(), 0);
        for row in 0..self.entries.len() {
            let mut cells = trace.row(self.table);
            cells.set(&self.reads, gpow(trace.kinds[row]).0);
            trace.push(self.table, cells);
        }
    }
}
