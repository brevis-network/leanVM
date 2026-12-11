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
    assert_eq!(
        refused(aggregate(&[], vec![signed(MSG_0)], vec![], None, all, 0)),
        AggregateError::InvalidInput("log_inv_rate out of range")
    );
    let seventeen = vec![(claims.clone(), proof.clone()); 17];
    assert_eq!(
        refused(aggregate(&seventeen, vec![], vec![], None, all, 2)),
        AggregateError::InvalidInput("more than MAX_RECURSIONS children")
    );
    // Lists out of order: a child's, and the ones asked for.
    let (two, of_two) = aggregate(&[], vec![signed(MSG_0), signed(MSG_1)], vec![], None, all, 2).unwrap();
    let mut swapped = two.clone();
    swapped.lean_xmss.swap(0, 1);
    assert_eq!(
        refused(aggregate(
            &[(swapped.clone(), of_two.clone())],
            vec![],
            vec![],
            None,
            all,
            2
        )),
        AggregateError::InvalidChild
    );
    assert_eq!(
        refused(aggregate(
            &[(two.clone(), of_two.clone())],
            vec![],
            vec![],
            None,
            OutputClaims::Only(&swapped),
            2
        )),
        AggregateError::InvalidInput("the requested claim lists are not strictly sorted")
    );
    // A node with blobs publishes their root, and no other and not none.
    let blobs: Vec<lean_da::Blob> = vec![std::array::from_fn(|i| i as u128)];
    let matrix = lean_da::BlobMatrix::build(&blobs).unwrap();
    for da_commitment in [None, Some([7; 32])] {
        let other_root = AggregateClaims {
            da_commitment,
            ..claims.clone()
        };
        assert_eq!(
            refused(aggregate(
                &[(claims.clone(), proof.clone())],
                vec![],
                vec![],
                Some(&matrix),
                OutputClaims::Only(&other_root),
                2
            )),
            AggregateError::InvalidInput("a node with blobs publishes their root")
        );
    }
    // A leanSPHINCS signature on another message.
    let secret = [3; lean_sphincs::SECRET_KEY_LEN];
    let sphincs_key = lean_sphincs::key_gen(&secret);
    let sphincs_signature = lean_sphincs::sign(&secret, &MSG_0);
    assert_eq!(
        refused(aggregate(
            &[],
            vec![],
            vec![(sphincs_key, MSG_1, sphincs_signature)],
            None,
            all,
            2
        )),
        AggregateError::InvalidSignature
    );
    // Bytes that are no proof's: none, a circuit there is none of, a node's shorter than the claim it leads with.
    assert!(AggregateProof::from_bytes(&[]).is_none());
    assert!(AggregateProof::from_bytes(&[9, 1, 2]).is_none(), "no such circuit");
    // The node's proof over the leaf's, cut short, a byte longer, and with another claim on the node's table of
    // kinds: no proof of the claims, and no child.
    let (_, wrapped) = aggregate(&[(claims.clone(), proof.clone())], vec![], vec![], None, all, 2).unwrap();
    assert!(wrapped.verify(&claims));
    let bytes = wrapped.to_bytes();
    assert_eq!(
        (proof.to_bytes()[0], bytes[0]),
        (0, 3),
        "the leanXMSS circuit's proof, then the node's"
    );
    assert!(
        AggregateProof::from_bytes(&bytes[..8]).is_none(),
        "shorter than the claim it leads with"
    );
    let cut = AggregateProof::from_bytes(&bytes[..bytes.len() - 1]).expect("a proof's bytes, one short");
    assert!(!cut.verify(&claims));
    assert_eq!(
        refused(aggregate(&[(claims.clone(), cut)], vec![], vec![], None, all, 2)),
        AggregateError::InvalidChild
    );
    let mut longer = bytes.clone();
    longer.push(0);
    let longer = AggregateProof::from_bytes(&longer).expect("a proof's bytes, and one more");
    assert!(!longer.verify(&claims), "a byte past the proof");
    assert_eq!(
        refused(aggregate(&[(claims.clone(), longer)], vec![], vec![], None, all, 2)),
        AggregateError::InvalidChild
    );
    let mut another = bytes.clone();
    another[claim_end(&bytes) - 16] ^= 1;
    let another = AggregateProof::from_bytes(&another).expect("the bytes of a proof");
    assert!(!another.verify(&claims));
    assert_eq!(
        refused(aggregate(
            &[(claims.clone(), another.clone())],
            vec![],
            vec![],
            None,
            all,
            2
        )),
        AggregateError::InvalidChild
    );
    // The same, where the call has raw signatures to prove first: the child is refused before them.
    assert_eq!(
        refused(aggregate(
            &[(claims.clone(), another)],
            vec![signed(MSG_1)],
            vec![],
            None,
            all,
            2
        )),
        AggregateError::InvalidChild
    );
    // The leaf's proof cut short and a byte longer: no proof of the claims, and no child, with raw signatures to
    // prove first or without.
    let leaf_bytes = proof.to_bytes();
    let cut = AggregateProof::from_bytes(&leaf_bytes[..leaf_bytes.len() - 1]).expect("a proof's bytes, one short");
    assert!(!cut.verify(&claims));
    assert_eq!(
        refused(aggregate(
            &[(claims.clone(), cut.clone())],
            vec![],
            vec![],
            None,
            all,
            2
        )),
        AggregateError::InvalidChild
    );
    assert_eq!(
        refused(aggregate(
            &[(claims.clone(), cut)],
            vec![signed(MSG_1)],
            vec![],
            None,
            all,
            2
        )),
        AggregateError::InvalidChild
    );
    let mut longer = leaf_bytes.clone();
    longer.push(0);
    let longer = AggregateProof::from_bytes(&longer).expect("a proof's bytes, and one more");
    assert!(!longer.verify(&claims), "a byte past the proof");
    // Either proof on the other scheme's claims, and on claims it does not prove: no proof of them, and no child.
    let as_sphincs = AggregateClaims {
        lean_sphincs: vec![(lean_sphincs::LeanSphincsPublicKey::from_bytes(&pk.to_bytes()), MSG_0)],
        ..AggregateClaims::default()
    };
    let other = AggregateClaims {
        lean_xmss: vec![(pk, MSG_1)],
        ..AggregateClaims::default()
    };
    for given in [&proof, &wrapped] {
        for unproved in [&as_sphincs, &other] {
            assert!(!given.verify(unproved));
            assert_eq!(
                refused(aggregate(
                    &[(unproved.clone(), given.clone())],
                    vec![],
                    vec![],
                    None,
                    all,
                    2
                )),
                AggregateError::InvalidChild
            );
        }
    }
    // The byte a proof's bytes lead with says which circuit's key verifies it. A proof under another circuit's
    // byte is no proof, on its own claims or on claims that circuit states, and no child.
    let a_matrix = AggregateClaims {
        da_commitment: Some([7; 32]),
        ..AggregateClaims::default()
    };
    let under = |bytes: &[u8], circuit: u8| {
        let mut bytes = bytes.to_vec();
        bytes[0] = circuit;
        AggregateProof::from_bytes(&bytes).expect("a circuit's byte, then bytes enough")
    };
    for (bytes, circuit, stated) in [
        (&leaf_bytes, 1, &as_sphincs),
        (&leaf_bytes, 2, &a_matrix),
        (&leaf_bytes, 3, &claims),
        (&bytes, 0, &claims),
        (&bytes, 1, &as_sphincs),
        (&bytes, 2, &a_matrix),
    ] {
        let moved = under(bytes, circuit);
        for on in [&claims, stated] {
            assert!(!moved.verify(on), "a proof under circuit {circuit}'s byte");
            assert_eq!(
                refused(aggregate(&[(on.clone(), moved.clone())], vec![], vec![], None, all, 2)),
                AggregateError::InvalidChild,
                "a child under circuit {circuit}'s byte"
            );
        }
    }
}

/// Where the claim a node's proof leads its bytes with ends: the shortest of the bytes that still decode.
fn claim_end(bytes: &[u8]) -> usize {
    (1..bytes.len())
        .step_by(16)
        .find(|&cut| AggregateProof::from_bytes(&bytes[..cut]).is_some())
        .expect("a proof's bytes decode")
}

/// One raw input alone is its protocol circuit's proof, which verifies on its claims as it is; anything else is the
/// node's, which takes those proofs as children.
#[test]
fn one_input_alone_is_its_circuits_proof() {
    setup(0);
    let secret_key = lean_xmss::LeanXmssExpandedSecretKey::pruned(&[6; lean_xmss::SECRET_KEY_LEN], 7..=9).unwrap();
    let signed = |message: [u8; 32]| {
        (
            secret_key.public_key(),
            message,
            lean_xmss::sign(&secret_key, &message, 9),
        )
    };
    let raw = || vec![signed(MSG_0), signed(MSG_1)];
    let circuit = |proof: &AggregateProof| proof.to_bytes()[0];
    // leanXMSS signatures alone.
    let (claims, proof) = aggregate(&[], raw(), vec![], None, OutputClaims::All, 2).unwrap();
    assert_eq!(circuit(&proof), 0, "the leanXMSS circuit's proof");
    assert_eq!(claims.lean_xmss.len(), 2);
    let received = AggregateProof::from_bytes(&proof.to_bytes()).unwrap();
    assert!(received.verify(&claims));
    let fewer = AggregateClaims {
        lean_xmss: claims.lean_xmss[..1].to_vec(),
        ..AggregateClaims::default()
    };
    assert!(!received.verify(&fewer), "the circuit's proof states every claim");
    // Every claim asked for by name is the circuit's proof too; fewer claims are the node's.
    let (named, whole) = aggregate(&[], raw(), vec![], None, OutputClaims::Only(&claims), 2).unwrap();
    assert_eq!((circuit(&whole), &named), (0, &claims));
    assert!(whole.verify(&claims));
    // At the two highest rates, alone and as a node's children.
    let at_rates: Vec<_> = [3, 4]
        .map(|rate| aggregate(&[], raw(), vec![], None, OutputClaims::All, rate).unwrap())
        .into();
    assert!(
        at_rates
            .iter()
            .all(|(stated, proof)| circuit(proof) == 0 && proof.verify(stated))
    );
    let (over_rates, of_rates) = aggregate(&at_rates, vec![], vec![], None, OutputClaims::All, 2).unwrap();
    assert_eq!(over_rates, claims);
    assert!(of_rates.verify(&over_rates));
    let (narrow, narrowed) = aggregate(&[], raw(), vec![], None, OutputClaims::Only(&fewer), 2).unwrap();
    assert_eq!((circuit(&narrowed), &narrow), (3, &fewer));
    assert!(narrowed.verify(&fewer) && !narrowed.verify(&claims));
    // leanSPHINCS signatures alone, and blobs alone.
    let secret = [4; lean_sphincs::SECRET_KEY_LEN];
    let sphincs_input = (
        lean_sphincs::key_gen(&secret),
        MSG_2,
        lean_sphincs::sign(&secret, &MSG_2),
    );
    let (sphincs_claims, sphincs_proof) =
        aggregate(&[], vec![], vec![sphincs_input], None, OutputClaims::All, 2).unwrap();
    assert_eq!(circuit(&sphincs_proof), 1, "the leanSPHINCS circuit's proof");
    assert!(sphincs_proof.verify(&sphincs_claims));
    let blobs: Vec<lean_da::Blob> = vec![std::array::from_fn(|i| 5 * i as u128)];
    let matrix = lean_da::BlobMatrix::build(&blobs).unwrap();
    let (blob_claims, blob_proof) = aggregate(&[], vec![], vec![], Some(&matrix), OutputClaims::All, 2).unwrap();
    assert_eq!(circuit(&blob_proof), 2, "the leanDA circuit's proof");
    assert!(blob_proof.verify(&blob_claims));
    // Two kinds of raw input in one call are the node's proof.
    let (both, mixed) = aggregate(&[], raw(), vec![], Some(&matrix), OutputClaims::All, 2).unwrap();
    assert_eq!(circuit(&mixed), 3);
    assert_eq!(
        (&both.lean_xmss, both.da_commitment),
        (&claims.lean_xmss, blob_claims.da_commitment)
    );
    assert!(mixed.verify(&both));
    // The leanDA circuit's proof as a child: its matrix is named, dropped, or gives way to the call's own blobs.
    let da_children = [
        (blob_claims.clone(), blob_proof.clone()),
        (claims.clone(), proof.clone()),
    ];
    let (kept, _) = aggregate(&da_children, vec![], vec![], None, OutputClaims::Only(&both), 2).unwrap();
    assert_eq!(kept, both);
    let (dropped, without) = aggregate(&da_children, vec![], vec![], None, OutputClaims::Only(&claims), 2).unwrap();
    assert_eq!(dropped, claims);
    assert!(without.verify(&claims) && !without.verify(&both));
    let other_blobs: Vec<lean_da::Blob> = vec![std::array::from_fn(|i| 11 * i as u128)];
    let other_matrix = lean_da::BlobMatrix::build(&other_blobs).unwrap();
    let (own, of_own) = aggregate(
        &da_children[..1],
        vec![],
        vec![],
        Some(&other_matrix),
        OutputClaims::All,
        2,
    )
    .unwrap();
    assert_eq!(own.da_commitment, Some(other_matrix.commitment()));
    assert!(of_own.verify(&own) && !of_own.verify(&blob_claims));
    // The node over the three circuits' proofs: it states what they state.
    let children = [
        (claims.clone(), proof),
        (sphincs_claims.clone(), sphincs_proof),
        (blob_claims.clone(), blob_proof),
    ];
    let (merged, of_all) = aggregate(&children, vec![], vec![], None, OutputClaims::All, 1).unwrap();
    assert_eq!(circuit(&of_all), 3, "the node's proof");
    assert_eq!(
        (&merged.lean_xmss, &merged.lean_sphincs, merged.da_commitment),
        (
            &claims.lean_xmss,
            &sphincs_claims.lean_sphincs,
            blob_claims.da_commitment
        )
    );
    assert!(of_all.verify(&merged));
    // And the node over that node's proof.
    let (again, above) = aggregate(&[(merged.clone(), of_all)], vec![], vec![], None, OutputClaims::All, 2).unwrap();
    assert_eq!(again, merged);
    assert!(above.verify(&again));
}

/// Each kind of input alone, raw signatures that repeat or that a child covers, and what a proof verifies on.
#[test]
fn inputs_alone_and_again() {
    setup(0);
    let secret_key = lean_xmss::LeanXmssExpandedSecretKey::pruned(&[5; lean_xmss::SECRET_KEY_LEN], 7..=9).unwrap();
    let signed = |message: [u8; 32]| {
        (
            secret_key.public_key(),
            message,
            lean_xmss::sign(&secret_key, &message, 8),
        )
    };
    // Blobs alone: the aggregate states no claim and the matrix.
    let blobs: Vec<lean_da::Blob> = vec![std::array::from_fn(|i| 3 * i as u128), [9; lean_da::BLOB_SYMBOLS]];
    let matrix = lean_da::BlobMatrix::build(&blobs).unwrap();
    let (of_blobs, blobs_proof) = aggregate(&[], vec![], vec![], Some(&matrix), OutputClaims::All, 1).unwrap();
    assert_eq!(of_blobs.num_signature_claims(), 0);
    assert_eq!(of_blobs.da_commitment, Some(matrix.commitment()));
    assert!(blobs_proof.verify(&of_blobs));
    let mut flipped = of_blobs.clone();
    flipped.da_commitment = flipped.da_commitment.map(|mut root| {
        root[0] ^= 1;
        root
    });
    assert!(!blobs_proof.verify(&flipped), "another matrix");
    assert!(!blobs_proof.verify(&AggregateClaims::default()), "no matrix");
    // A signature given twice is one claim.
    let (once, proof) = aggregate(
        &[],
        vec![signed(MSG_0), signed(MSG_0)],
        vec![],
        None,
        OutputClaims::All,
        2,
    )
    .unwrap();
    assert_eq!(once.lean_xmss.len(), 1);
    assert!(proof.verify(&once));
    // The same claim under the other scheme is not what the proof proves.
    let as_sphincs = AggregateClaims {
        lean_xmss: vec![],
        lean_sphincs: vec![(
            lean_sphincs::LeanSphincsPublicKey::from_bytes(&once.lean_xmss[0].0.to_bytes()),
            once.lean_xmss[0].1,
        )],
        da_commitment: None,
    };
    assert!(!proof.verify(&as_sphincs), "the claim of the other scheme");
    // A raw signature a child covers adds no claim, and the blobs' child brings its matrix.
    let (both, merged) = aggregate(
        &[(once.clone(), proof), (of_blobs.clone(), blobs_proof)],
        vec![signed(MSG_0), signed(MSG_1)],
        vec![],
        None,
        OutputClaims::All,
        2,
    )
    .unwrap();
    assert_eq!(both.lean_xmss.len(), 2);
    assert_eq!(both.da_commitment, of_blobs.da_commitment);
    assert!(merged.verify(&both));
}
