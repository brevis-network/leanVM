//! The leanDA circuit on matrices of random blobs: one kind takes a matrix of any number of blobs, and a proof
//! verifies under the kind's key alone.

use lean_circuit::programs::da::DaCircuit;
use lean_circuit::{CheckError, CircuitWitness, check, prove_kind};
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
    // The sizes between are checked and not proved.
    for (n, seed) in [(1, 3), (2, 4), (3, 7), (17, 8), (DA_MAX_ROWS - 1, 5), (DA_MAX_ROWS, 6)] {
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
        if n == 3 || n == 17 {
            continue;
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

/// The parameters a proof leads with are a matrix's: a witness of two blobs is none of the circuit of three, nor
/// of two blobs with a padding that does not make 33 with them.
#[test]
fn a_proof_names_its_matrix() {
    let kind = DaCircuit::kind();
    let iv = kind.iv();
    let blobs = blobs(2, 7);
    let da = DaCircuit::new(2);
    let (witness, public) = da.witness(&blobs);
    let (proof, _) = prove_kind(iv, &da.params(), &da.circuit, &witness, &public, 1).expect("proves");
    verify_kind(&kind, iv, &public, &proof).expect("verifies");
    let three = DaCircuit::new(3);
    assert!(check(&three.circuit, &witness, &public).is_err());
    // A padding of 30 rows: the tree over the roots has a root no table hands it.
    let short = kind.instantiate(&[2, 30]).expect("a circuit of 30 padding rows");
    let padding = position(&short.tables, "da padding");
    let mut fewer = witness.clone();
    for column in &mut fewer.tables[padding].columns {
        column.truncate(30);
    }
    unbalanced(&short, &fewer, &public, "spare padding");
}

fn position(tables: &[verifier::circuit::Table], name: &str) -> usize {
    (tables.iter())
        .position(|table| table.name == name)
        .unwrap_or_else(|| panic!("no table {name}"))
}

/// The checker finds every constraint satisfied and tuples left on the bus, one of them first flushed under a
/// label that has `label` in it.
fn unbalanced(circuit: &verifier::circuit::Circuit, witness: &CircuitWitness, public: &[u8; 32], label: &str) {
    let errors = check(circuit, witness, public).expect_err("the checker rejects the witness");
    let labels: Vec<&str> = (errors.iter())
        .map(|error| match error {
            CheckError::Unbalanced { label, .. } => &label[..],
            other => panic!("a constraint holds what the bus is to: {other}"),
        })
        .collect();
    assert!(
        labels.iter().any(|first| first.contains(label)),
        "a tuple of {label}: {labels:?}"
    );
}

/// What no constraint holds and the bus does: a blob reads the weights of the table, a blob's sum is the sum of
/// its rows, and the challenge the head hashes is the one the weights are built from.
#[test]
fn the_bus_binds_what_no_constraint_does() {
    let blobs = blobs(2, 9);
    let da = DaCircuit::new(2);
    let (witness, public) = da.witness(&blobs);
    let c = &da.circuit;
    let cell = |table: &str, column: &str| {
        let t = position(&c.tables, table);
        let column = (c.tables[t].names.iter())
            .position(|name| name == column)
            .unwrap_or_else(|| panic!("no column {column}"));
        (t, column)
    };
    // Another weight on a row of the second blob.
    let (t, weight) = cell("da cells", "weight 3_0");
    let mut bad = witness.clone();
    bad.tables[t].columns[weight][1024 + 5] ^= 1;
    unbalanced(c, &bad, &public, "weight");
    // Another running sum on a row.
    let (t, acc) = cell("da cells", "acc_0");
    let mut bad = witness.clone();
    bad.tables[t].columns[acc][700] ^= 1;
    unbalanced(c, &bad, &public, "sum");
    // Another challenge in the head: the weights' rows hold the one sent down, and the digest hashes this one.
    let (t, challenge) = cell("da head", "challenge_0");
    let mut bad = witness.clone();
    bad.tables[t].columns[challenge][0] ^= 1;
    unbalanced(c, &bad, &public, "challenge");
}
