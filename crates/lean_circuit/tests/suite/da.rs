//! The leanDA circuit on matrices of random blobs: one kind takes a matrix of any number of blobs, and a proof
//! verifies under the kind's key alone.

use lean_circuit::programs::da::DaCircuit;
use lean_circuit::{check, prove_kind};
use lean_da::{BLOB_SYMBOLS, DA_MAX_ROWS};
use rand::{Rng, SeedableRng, rngs::StdRng};
use verifier::circuit::verify_kind;

fn blobs(n: usize, seed: u64) -> Vec<lean_da::Blob> {
    let mut rng = StdRng::seed_from_u64(seed);
    let symbols: Vec<u128> = (0..n * BLOB_SYMBOLS).map(|_| rng.random()).collect();
    symbols.as_chunks().0.to_vec()
}

/// One key for every matrix: the kind reads neither the number of blobs nor the challenge their commitment gives.
#[test]
fn one_key_proves_a_matrix_of_any_size() {
    let kind = DaCircuit::kind();
    let iv = kind.iv();
    let mut publics = Vec::new();
    for (n, seed) in [(1, 3), (2, 4), (DA_MAX_ROWS - 1, 5), (DA_MAX_ROWS, 6)] {
        let blobs = blobs(n, seed);
        let da = DaCircuit::new(n);
        assert_eq!(da.kind.iv(), iv, "the key of {n} blobs is the kind's");
        let (witness, public) = da.witness(&blobs);
        if let Err(errors) = check(&da.circuit, &witness, &public) {
            panic!(
                "{n} blobs:{}",
                errors.iter().take(8).map(|e| format!("\n  {e}")).collect::<String>()
            );
        }
        let (proof, _) = prove_kind(iv, &da.params(), &da.circuit, &witness, &public, 1).expect("proves");
        let named = verify_kind(&kind, iv, &public, &proof).expect("verifies");
        assert_eq!(named, da.params(), "the matrix the proof names");
        // Another matrix's statement is not this proof's.
        if let Some(other) = publics.last() {
            assert!(verify_kind(&kind, iv, other, &proof).is_err());
        }
        publics.push(public);
    }
}

/// The parameters a proof leads with are a matrix's: its blobs, and the padding that makes 33 with them.
#[test]
fn a_proof_names_its_matrix() {
    let kind = DaCircuit::kind();
    let iv = kind.iv();
    let blobs = blobs(2, 7);
    let da = DaCircuit::new(2);
    let (witness, public) = da.witness(&blobs);
    let (proof, _) = prove_kind(iv, &da.params(), &da.circuit, &witness, &public, 1).expect("proves");
    verify_kind(&kind, iv, &public, &proof).expect("verifies");
    // The witness of two blobs in the circuit of three is no witness.
    let three = DaCircuit::new(3);
    assert!(check(&three.circuit, &witness, &public).is_err());
}
