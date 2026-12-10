//! The leanXMSS circuit on real signatures: the witness satisfies it, its proof verifies, a changed witness fails.

use lean_circuit::programs::xmss::XmssCircuit;
use lean_circuit::{check, prove, prove_kind};
use lean_vm_core::StableProver;
use verifier::circuit::{verify_circuit, verify_kind};

fn signers(n: usize) -> Vec<aggregation::signers_cache::LeanXmssSigner> {
    aggregation::signers_cache::get_signers::<StableProver>(n)[..n].to_vec()
}

#[test]
fn signatures_prove_and_verify() {
    for n in [1, 3] {
        let xmss = XmssCircuit::new(n);
        let (witness, public) = xmss.witness(&signers(n));
        if let Err(errors) = check(&xmss.circuit, &witness, &public) {
            panic!(
                "{n} signatures: {}",
                errors.iter().take(8).map(|e| format!("\n  {e}")).collect::<String>()
            );
        }
        let (proof, stats) = prove(&xmss.circuit, &witness, &public, 2).expect("proves");
        verify_circuit(&xmss.circuit, &public, &proof).expect("verifies");
        assert_eq!(
            stats.permutations as usize,
            lean_circuit::programs::xmss::CALLS_PER_SIGNATURE * n + xmss.circuit.tables[4].rows as usize + 1
        );
    }
}

#[test]
fn a_changed_witness_fails() {
    let xmss = XmssCircuit::new(2);
    let (witness, public) = xmss.witness(&signers(2));
    // Every committed column of the four signature tables is read by some check: flip each table's first value.
    for t in 0..4 {
        let mut bad = witness.clone();
        let column = bad.tables[t]
            .columns
            .iter()
            .position(|c| !c.is_empty())
            .expect("a committed column");
        bad.tables[t].columns[column][0] ^= 1 << 7;
        assert!(check(&xmss.circuit, &bad, &public).is_err(), "table {t}");
    }
    let mut other = public;
    other[0] ^= 1;
    assert!(check(&xmss.circuit, &witness, &other).is_err(), "another statement");
}

/// What the claim list's rows check: a changed value in any committed column fails, on the list's first row, on one
/// in its middle and on its last. Eighteen claims are nine blocks, a claim past a whole period of eight.
#[test]
fn a_changed_claim_list_fails() {
    let xmss = XmssCircuit::new(18);
    let (witness, public) = xmss.witness(&signers(18));
    check(&xmss.circuit, &witness, &public).expect("the honest witness");
    let t = (xmss.circuit.tables.iter())
        .position(|table| table.name == "claim list")
        .expect("the claim list's table");
    let table = &xmss.circuit.tables[t];
    assert_eq!(table.rows, 9, "a row a block");
    for row in [0, 4, 8] {
        for (c, column) in witness.tables[t].columns.iter().enumerate() {
            if column.is_empty() {
                continue;
            }
            let mut bad = witness.clone();
            bad.tables[t].columns[c][row] ^= 1 << 5;
            assert!(
                check(&xmss.circuit, &bad, &public).is_err(),
                "row {row} column {c} ({}) is free",
                table.names[c]
            );
        }
    }
}

/// The kind reads no signature count, and its instance at every count is a circuit its witness satisfies: the counts
/// from 1 to 18 cover every place the claim list's padding falls, tables below their least height, and tables that
/// fill their height.
#[test]
fn every_size_is_an_instance_of_one_kind() {
    let kind = XmssCircuit::kind();
    let all = signers(18);
    for n in 1..=18 {
        let xmss = XmssCircuit::new(n);
        assert_eq!(xmss.kind, kind, "{n} signatures");
        xmss.circuit
            .validate()
            .unwrap_or_else(|e| panic!("{n} signatures: {e}"));
        let (witness, public) = xmss.witness(&all[..n]);
        if let Err(errors) = check(&xmss.circuit, &witness, &public) {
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
    let kind = XmssCircuit::kind();
    let iv = kind.iv();
    let all = signers(40);
    let mut proofs = Vec::new();
    for n in [1, 2, 16, 17, 40] {
        let xmss = XmssCircuit::new(n);
        let (witness, public) = xmss.witness(&all[..n]);
        let (proof, _) = prove_kind(iv, &[n as u64], &xmss.circuit, &witness, &public, 2).expect("proves");
        assert_eq!(
            verify_kind(&kind, iv, &public, &proof).expect("verifies"),
            [n as u64],
            "the size the proof names"
        );
        proofs.push((n as u64, public, proof));
    }
    // A proof that names another size is the proof of no instance: its transcript absorbed the size it was made
    // for.
    let (n, public, proof) = &proofs[2];
    for other in [n - 1, n + 1, 0, u64::MAX] {
        let mut renamed = proof.clone();
        renamed[..8].copy_from_slice(&other.to_le_bytes());
        assert!(verify_kind(&kind, iv, public, &renamed).is_err(), "{n} renamed {other}");
    }
    // A parameter is a scalar whose high half is zero.
    let mut high = proof.clone();
    high[8] = 1;
    assert!(
        verify_kind(&kind, iv, public, &high).is_err(),
        "a parameter's high half"
    );
    // Another statement, another key, a proof cut inside its parameter.
    assert!(
        verify_kind(&kind, iv, &proofs[1].1, proof).is_err(),
        "another statement"
    );
    let mut other_iv = iv;
    other_iv.0[0] ^= 1;
    assert!(verify_kind(&kind, other_iv, public, proof).is_err(), "another key");
    assert!(verify_kind(&kind, iv, public, &proof[..7]).is_err(), "a cut parameter");
}
