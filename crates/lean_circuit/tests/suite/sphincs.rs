//! The leanSPHINCS circuit on real signatures: the witness satisfies it, its proof verifies, a changed witness fails.

use lean_circuit::programs::sphincs::SphincsCircuit;
use lean_circuit::{check, prove, prove_kind};
use lean_vm_core::StableProver;
use verifier::circuit::{verify_circuit, verify_kind};

fn signers(n: usize) -> Vec<aggregation::signers_cache::LeanSphincsSigner> {
    aggregation::signers_cache::get_lean_sphincs_signers::<StableProver>(n)[..n].to_vec()
}

#[test]
fn signatures_prove_and_verify() {
    for n in [1, 3] {
        let sphincs = SphincsCircuit::new(n);
        let (witness, public) = sphincs.witness(&signers(n));
        if let Err(errors) = check(&sphincs.circuit, &witness, &public) {
            panic!(
                "{n} signatures: {}",
                errors.iter().take(8).map(|e| format!("\n  {e}")).collect::<String>()
            );
        }
        let (proof, stats) = prove(&sphincs.circuit, &witness, &public, 1).expect("proves");
        verify_circuit(&sphincs.circuit, &public, &proof).expect("verifies");
        assert!(stats.permutations as usize >= 515 * n);
    }
}

#[test]
fn a_changed_witness_fails() {
    let sphincs = SphincsCircuit::new(2);
    let (witness, public) = sphincs.witness(&signers(2));
    for t in 0..sphincs.circuit.tables.len() - 1 {
        let mut bad = witness.clone();
        let Some(column) = bad.tables[t].columns.iter().position(|c| !c.is_empty()) else {
            continue;
        };
        bad.tables[t].columns[column][0] ^= 1 << 9;
        assert!(
            check(&sphincs.circuit, &bad, &public).is_err(),
            "table {}",
            sphincs.circuit.tables[t].name
        );
    }
}

/// The kind reads no signature count, and its instance at every count is a circuit its witness satisfies: the counts
/// from 1 to 18 cover every place the claim list's padding falls.
#[test]
fn every_size_is_an_instance_of_one_kind() {
    let kind = SphincsCircuit::kind();
    let all = signers(18);
    for n in 1..=18 {
        let sphincs = SphincsCircuit::new(n);
        assert_eq!(sphincs.kind, kind, "{n} signatures");
        sphincs
            .circuit
            .validate()
            .unwrap_or_else(|e| panic!("{n} signatures: {e}"));
        let (witness, public) = sphincs.witness(&all[..n]);
        if let Err(errors) = check(&sphincs.circuit, &witness, &public) {
            panic!(
                "{n} signatures: {}",
                errors.iter().take(8).map(|e| format!("\n  {e}")).collect::<String>()
            );
        }
    }
}

/// One key, the kind's IV, verifies aggregations of different sizes, and a proof verifies for its own size alone.
#[test]
fn one_key_verifies_every_size() {
    let kind = SphincsCircuit::kind();
    let iv = kind.iv();
    let all = signers(9);
    for n in [1, 4, 9] {
        let sphincs = SphincsCircuit::new(n);
        let (witness, public) = sphincs.witness(&all[..n]);
        let (proof, _) = prove_kind(iv, &[n as u64], &sphincs.circuit, &witness, &public, 1).expect("proves");
        assert_eq!(verify_kind(&kind, iv, &public, &proof).expect("verifies"), [n as u64]);
        let mut renamed = proof.clone();
        renamed[..8].copy_from_slice(&(n as u64 + 1).to_le_bytes());
        assert!(verify_kind(&kind, iv, &public, &renamed).is_err(), "{n} renamed");
    }
}
