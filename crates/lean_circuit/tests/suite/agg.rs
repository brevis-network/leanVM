//! leanVM's public interface on the circuits: the body of `crates/lean_vm/tests/api.rs`'s end-to-end test, on
//! `lean_circuit::agg`'s `aggregate` and proofs.

use claims::{AggregateClaims, OutputClaims};
use lean_circuit::agg::{AggregateError, AggregateProof, PROTOCOL_VERSION, aggregate, setup};

const MSG_0: [u8; 32] = [0; 32];
const MSG_1: [u8; 32] = [1; 32];
const MSG_2: [u8; 32] = [2; 32];

#[test]
fn the_public_api_end_to_end() {
    setup(0);

    // 1. Eight leanXMSS signatures over three messages, three of the first, four of the second, one of the third,
    //    by four keys pruned to leaf indices 7 to 9: `lean_xmss::key_gen` gives the specification's key, which hashes
    //    all `2^32` one-time keys. A key signs each message at its own leaf index, which the statement does not record.
    let _: fn(&lean_xmss::SecretKey) -> _ = lean_xmss::key_gen;
    let keys: Vec<_> = (0..4u8)
        .map(|k| lean_xmss::LeanXmssExpandedSecretKey::pruned(&[k; lean_xmss::SECRET_KEY_LEN], 7..=9).unwrap())
        .collect();
    assert_eq!(keys[0].leaf_indices(), 7..=9);
    let mut lean_xmss_input = Vec::new();
    for (leaf_index, (message, count)) in (7..).zip([(MSG_0, 3), (MSG_1, 4), (MSG_2, 1)]) {
        for secret_key in &keys[..count] {
            let signature = lean_xmss::sign(secret_key, &message, leaf_index);
            lean_xmss_input.push((secret_key.public_key(), message, signature));
        }
    }

    // 2. Three leanSPHINCS signatures, each on its own message
    let mut lean_sphincs_input = Vec::new();
    for signer in 0..3u8 {
        let secret_key = [signer; lean_sphincs::SECRET_KEY_LEN];
        let pub_key = lean_sphincs::key_gen(&secret_key);
        let message = [signer; lean_sphincs::MESSAGE_LEN];
        let signature = lean_sphincs::sign(&secret_key, &message);
        lean_sphincs_input.push((pub_key, message, signature));
    }

    // 3. Two leaves, then a root over both. Both leaves hold claims on the second message; the root's claims are the union.
    let blobs: Vec<lean_da::Blob> = vec![std::array::from_fn(|i| i as u128)];
    let matrix = lean_da::BlobMatrix::build(&blobs).unwrap();
    let commitment = matrix.commitment();
    let left = aggregate(
        &[],
        lean_xmss_input[..4].to_vec(),
        lean_sphincs_input[..1].to_vec(),
        Some(&matrix),
        OutputClaims::All,
        2,
    )
    .unwrap();
    assert!(left.1.verify(&left.0));
    assert_eq!(left.0.da_commitment, Some(commitment));
    let other_blobs: Vec<lean_da::Blob> = blobs.iter().map(|blob| blob.map(|x| x ^ 42)).collect();
    let other_matrix = lean_da::BlobMatrix::build(&other_blobs).unwrap();
    let other_commitment = other_matrix.commitment();
    let right = aggregate(
        &[],
        lean_xmss_input[4..7].to_vec(),
        lean_sphincs_input[1..].to_vec(),
        Some(&other_matrix),
        OutputClaims::All,
        2,
    )
    .unwrap();
    assert_eq!(right.0.da_commitment, Some(other_commitment));
    // A proof carries one blob matrix: the root passes on one child's, by default the first's.
    let (claims, proof) = aggregate(
        &[left, right],
        lean_xmss_input[7..].to_vec(),
        vec![],
        None,
        OutputClaims::All,
        2,
    )
    .unwrap();
    assert_eq!(claims.num_signature_claims(), 11);
    assert_eq!(claims.da_commitment, Some(commitment));

    // 4. Onto the wire, which carries only the proof: the receiver rebuilds the claims it expects, and
    //    verifying says exactly these pubkeys signed exactly these messages.
    const { assert!(PROTOCOL_VERSION >= 1) };
    let received = AggregateProof::from_bytes(&proof.to_bytes()).unwrap();
    assert!(received.verify(&claims));
    let on = |message| claims.lean_xmss.iter().filter(|(_, m)| *m == message).count();
    assert_eq!((on(MSG_0), on(MSG_1), on(MSG_2)), (3, 4, 1));
    // Claims the proof does not prove fail, here one signature claim short.
    let mut fewer = claims.clone();
    fewer.lean_xmss.pop();
    assert!(!received.verify(&fewer));

    // 5. Removing some signatures from the aggregate: `OutputClaims::Only` is what we keep. Here every claim on MSG_1 goes,
    //    and one leanSPHINCS claim.
    let retained = AggregateClaims {
        lean_xmss: claims.lean_xmss.iter().filter(|(_, m)| *m != MSG_1).cloned().collect(),
        lean_sphincs: claims.lean_sphincs[1..].to_vec(),
        da_commitment: Some(commitment),
    };
    let narrowed = aggregate(
        &[(claims, received)],
        vec![],
        vec![],
        None,
        OutputClaims::Only(&retained),
        2,
    )
    .unwrap();
    assert!(narrowed.1.verify(&narrowed.0));
    assert_eq!(narrowed.0, retained);
    assert_eq!(narrowed.0.num_signature_claims(), 11 - 4 - 1);

    // And the blob claim.
    let without_blobs = AggregateClaims {
        da_commitment: None,
        ..retained
    };
    let dropped = aggregate(&[narrowed], vec![], vec![], None, OutputClaims::Only(&without_blobs), 2).unwrap();
    assert!(dropped.1.verify(&dropped.0));
    assert_eq!(dropped.0, without_blobs);
}

/// What `aggregate` refuses before it proves: the requests main's refuses.
#[test]
fn requests_that_are_refused() {
    setup(0);
    let secret_key = lean_xmss::LeanXmssExpandedSecretKey::pruned(&[9; lean_xmss::SECRET_KEY_LEN], 7..=9).unwrap();
    let signed = |message: [u8; 32]| {
        (
            secret_key.public_key(),
            message,
            lean_xmss::sign(&secret_key, &message, 7),
        )
    };
    let all = OutputClaims::All;
    let refused = |result: Result<_, AggregateError>| match result {
        Ok((_, _)) => panic!("a proof of a request to refuse"),
        Err(error) => error,
    };
    let _: fn(_) -> AggregateError = refused;
    assert_eq!(
        refused(aggregate(&[], vec![], vec![], None, all, 2)),
        AggregateError::InvalidInput("nothing to publish")
    );
    assert_eq!(
        refused(aggregate(&[], vec![signed(MSG_0)], vec![], None, all, 5)),
        AggregateError::InvalidInput("log_inv_rate out of range")
    );
    // A signature on another message.
    let (pk, _, signature) = signed(MSG_0);
    assert_eq!(
        refused(aggregate(&[], vec![(pk, MSG_1, signature)], vec![], None, all, 2)),
        AggregateError::InvalidSignature
    );
    // A claim no input covers, and a DA root no child has.
    let (claims, proof) = aggregate(&[], vec![signed(MSG_0)], vec![], None, all, 2).unwrap();
    let uncovered = AggregateClaims {
        lean_xmss: vec![(pk, MSG_2)],
        ..AggregateClaims::default()
    };
    assert_eq!(
        refused(aggregate(
            &[(claims.clone(), proof.clone())],
            vec![],
            vec![],
            None,
            OutputClaims::Only(&uncovered),
            2
        )),
        AggregateError::InvalidInput("a requested claim is not covered by the inputs")
    );
    let rootless = AggregateClaims {
        da_commitment: Some([7; 32]),
        ..claims.clone()
    };
    assert_eq!(
        refused(aggregate(
            &[(claims.clone(), proof.clone())],
            vec![],
            vec![],
            None,
            OutputClaims::Only(&rootless),
            2
        )),
        AggregateError::InvalidInput("the requested DA root is not a child's")
    );
    // A child given with claims its proof does not prove.
    let other = AggregateClaims {
        lean_xmss: vec![(pk, MSG_1)],
        ..AggregateClaims::default()
    };
    assert!(!proof.verify(&other));
    assert_eq!(
        refused(aggregate(&[(other, proof)], vec![], vec![], None, all, 2)),
        AggregateError::InvalidChild
    );
}
