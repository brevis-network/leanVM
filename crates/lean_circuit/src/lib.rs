//! leanCircuit's prover: a circuit, or an instance of a kind of circuit, proved over leanVM's proof system, with no
//! virtual machine.
//!
//! A circuit is the verifier crate's description: tables of committed and structure columns, degree-two constraints,
//! and tuples flushed to one bus.
//! This crate takes a circuit and its witness and produces the proof that verifier checks.
//! It reuses the stable prover's commitment, bus, table sumcheck and Keccak reduction unchanged.
//!
//! The programs are circuits of their own, each with the witness it takes: leanXMSS, leanSPHINCS and leanDA.

mod check;
pub mod node;
pub mod programs;
mod prove;
// Not built: it is written against another proof format and another leanXMSS than this tree's.
#[cfg(any())]
pub mod recursion;
mod witness;

pub use check::{CheckError, check};
pub use prove::{ProveError, ProvingKey, Stats, prove, prove_kind, prove_with_key};
pub use witness::{CircuitWitness, KECCAK_FULL, KECCAK_REQ, KECCAK_WIDE, KeccakCall, TableWitness};

/// `stage!("name", || ...)`: one named prover stage, in its own `tracing` span.
macro_rules! stage {
    ($name:literal, $f:expr) => {
        tracing::info_span!($name).in_scope($f)
    };
}
pub(crate) use stage;
