//! leanVM's aggregation interface over the circuits: raw signatures and blobs are proved by the protocol circuits,
//! and what they prove is merged by the one node that verifies their proofs and its own.
//!
//! An aggregation with raw leanXMSS signatures proves a leanXMSS leaf of them, one with raw leanSPHINCS signatures a
//! leanSPHINCS leaf, one with blobs a leanDA leaf. One such input alone, with every claim of it to state, is that
//! leaf's proof. Anything else is a proof of the node, which verifies the leaves the call proved and the children it
//! was given, a leaf's proof or the node's, and states the claims asked for. So an aggregate is a proof of one of
//! four circuits, each with a key that reads no size and no input; the node's key holds the other three.

use std::sync::{Mutex, OnceLock, PoisonError};

use claims::{AggregateClaims, OutputClaims};
use lean_da::BlobMatrix;
use lean_sphincs::{LeanSphincsPublicKey, LeanSphincsSignature};
use lean_xmss::{LeanXmssPublicKey, LeanXmssSignature};
use verifier::circuit::CircuitKind;
use verifier::{Digest, E};
pub use verifier::{MAX_LOG_INV_RATE, MIN_LOG_INV_RATE};

use crate::node::{ChildProof, Node};
use crate::programs::common::{CLAIM_LANES, claim_lanes, empty_list_digest, list_digest, native_statement};
use crate::programs::da::DaCircuit;
use crate::programs::sphincs::SphincsCircuit;
use crate::programs::xmss::XmssCircuit;
use crate::prove_kind;

/// The maximum number of child proofs one [`aggregate`] call can take.
pub const MAX_RECURSIONS: usize = 16;

/// Bumped when old proofs or signatures stop verifying. The circuits' versions count in a range of their own, past
/// every version the virtual machine's aggregation has or will have: a proof of one is none of the other's.
pub const PROTOCOL_VERSION: u32 = (1 << 31) | 2;

/// The rate a protocol circuit's proof is made at where a node of the same call verifies it, the one such a call is
/// fastest at: that proof never leaves the call.
const LEAF_LOG_INV_RATE: usize = 1;

/// Why [`aggregate`] made no proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AggregateError {
    /// The request is inconsistent: too many children, a rate out of range, nothing to publish, or
    /// [`OutputClaims::Only`] asking for lists that are not strictly sorted, or for a claim or DA root the inputs
    /// do not cover. The message says which.
    InvalidInput(&'static str),
    /// A raw signature is invalid: every one is verified before any proving.
    InvalidSignature,
    /// A child is invalid: its lists are not strictly sorted, its proof does not verify on its claims, the claim it
    /// states on the node's table of kinds does not hold, or its proof is a node's of no child.
    InvalidChild,
    /// No proof was made: the inputs are too large for a leaf's or the node's proof.
    ProvingFailed,
}

impl std::fmt::Display for AggregateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(what) => write!(f, "invalid input: {what}"),
            Self::InvalidSignature => f.write_str("a raw signature is invalid"),
            Self::InvalidChild => f.write_str("a child is invalid"),
            Self::ProvingFailed => f.write_str("proving failed"),
        }
    }
}

impl std::error::Error for AggregateError {}

/// The node and the kinds of the protocol circuits it verifies, built once.
struct Backend {
    node: Node,
    kinds: [CircuitKind; 3],
    ivs: [Digest; 3],
}

fn backend() -> &'static Backend {
    static BACKEND: OnceLock<Backend> = OnceLock::new();
    BACKEND.get_or_init(|| {
        let kinds = [XmssCircuit::kind(), SphincsCircuit::kind(), DaCircuit::kind()];
        let ivs = [kinds[0].iv(), kinds[1].iv(), kinds[2].iv()];
        let node = Node::new(&[&kinds[0], &kinds[1], &kinds[2]]);
        Backend { node, kinds, ivs }
    })
}

/// Call this before generating or verifying proofs: it starts the prover's thread pool, with `threads` threads (0:
/// one per physical core), and builds the node's key.
///
/// # Panics
///
/// If the pool already runs with another thread count.
pub fn setup(threads: usize) {
    parallel::set_num_threads(threads);
    parallel::init();
    backend();
}

/// The circuit an aggregate's proof is of: a protocol circuit, by its number among the node's leaves, or the node,
/// with the claim the proof states on the node's table of kinds.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Of {
    Leaf(usize),
    Node { point: Vec<E>, value: E },
}

/// The byte a node's proof leads its bytes with; a leaf's leads with its number.
const NODE: u8 = 3;

/// An aggregate's proof: a protocol circuit's, of one raw input alone, or the node's, with the claim it states on
/// its table of kinds, which [`Self::verify`] checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AggregateProof {
    of: Of,
    proof: Vec<u8>,
}

impl AggregateProof {
    /// The bytes of the proof: the circuit it is of, a node's deferred claim's point and value, then the proof.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(1 + self.proof.len());
        match &self.of {
            Of::Leaf(kind) => out.push(*kind as u8),
            Of::Node { point, value } => {
                out.push(NODE);
                for scalar in point.iter().chain([value]) {
                    out.extend(scalar.c0.to_le_bytes());
                    out.extend(scalar.c1.to_le_bytes());
                }
            }
        }
        out.extend(&self.proof);
        out
    }

    /// Split the bytes into the circuit, a node's deferred claim and the proof: `None` if they name no circuit or
    /// are shorter than the claim. This does not verify: call [`Self::verify`].
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let (&circuit, rest) = bytes.split_first()?;
        if circuit < NODE {
            return Some(Self {
                of: Of::Leaf(usize::from(circuit)),
                proof: rest.to_vec(),
            });
        }
        if circuit != NODE {
            return None;
        }
        let scalars = backend().node.deferred_variables() + 1;
        let (claim, proof) = rest.split_at_checked(16 * scalars)?;
        let mut point: Vec<E> = (claim.as_chunks::<16>().0.iter())
            .map(|bytes| {
                let word = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().expect("eight bytes"));
                E::new(word(0), word(8))
            })
            .collect();
        let value = point.pop()?;
        Some(Self {
            of: Of::Node { point, value },
            proof: proof.to_vec(),
        })
    }

    /// Whether this proves `claims`: the lists are strictly sorted and the proof is valid on them and on the DA
    /// commitment. A protocol circuit's proof proves claims of its scheme alone, or a matrix alone; a node's proves
    /// any, and the claim it states on its table of kinds holds.
    pub fn verify(&self, claims: &AggregateClaims) -> bool {
        if !is_sorted(claims) {
            return false;
        }
        let [xmss, sphincs] = lanes_of(claims);
        let Backend { node, kinds, ivs } = backend();
        match &self.of {
            Of::Node { point, value } => node
                .verify(
                    [&xmss, &sphincs],
                    claims.da_commitment,
                    (&point[..], *value),
                    &self.proof,
                )
                .is_ok(),
            Of::Leaf(kind) => leaf_statement(*kind, [&xmss, &sphincs], claims.da_commitment).is_some_and(|public| {
                verifier::circuit::verify_kind(&kinds[*kind], ivs[*kind], &public, &self.proof).is_ok()
            }),
        }
    }
}

/// The public input of protocol circuit `kind`'s proof of these claims: a signature circuit's states claims of its
/// scheme, one at least, and nothing else; the leanDA circuit's a matrix and no claim. `None` for other claims.
fn leaf_statement(kind: usize, [xmss, sphincs]: [&[[u64; CLAIM_LANES]]; 2], da: Option<[u8; 32]>) -> Option<[u8; 32]> {
    let empty = empty_list_digest();
    match (kind, xmss.is_empty(), sphincs.is_empty(), da) {
        (0, false, true, None) => Some(native_statement([list_digest(xmss), empty], [0; 4])),
        (1, true, false, None) => Some(native_statement([empty, list_digest(sphincs)], [0; 4])),
        (2, true, true, Some(_)) => Some(native_statement(
            [empty, empty],
            Digest(verifier::da::digest(da)).words(),
        )),
        _ => None,
    }
}

/// The claims of two lists of lanes and a DA commitment.
fn claims_of([xmss, sphincs]: &[Vec<[u64; CLAIM_LANES]>; 2], da_commitment: Option<[u8; 32]>) -> AggregateClaims {
    AggregateClaims {
        lean_xmss: (xmss.iter())
            .map(|claim| {
                let (pk, message) = claim_of(claim);
                (LeanXmssPublicKey::from_bytes(&pk), message)
            })
            .collect(),
        lean_sphincs: (sphincs.iter())
            .map(|claim| {
                let (pk, message) = claim_of(claim);
                (LeanSphincsPublicKey::from_bytes(&pk), message)
            })
            .collect(),
        da_commitment,
    }
}

/// Whether each list is strictly sorted, so that no claim counts twice.
fn is_sorted(claims: &AggregateClaims) -> bool {
    claims.lean_xmss.windows(2).all(|w| w[0] < w[1]) && claims.lean_sphincs.windows(2).all(|w| w[0] < w[1])
}

/// The claims as the circuits hash them, a list a scheme: a claim's lanes are its public key's bytes then its
/// message's, so a list sorted on `(pubkey, message)` is sorted on its lanes' bytes.
fn lanes_of(claims: &AggregateClaims) -> [Vec<[u64; CLAIM_LANES]>; 2] {
    [
        (claims.lean_xmss.iter())
            .map(|(pk, message)| claim_lanes(&pk.to_bytes(), message))
            .collect(),
        (claims.lean_sphincs.iter())
            .map(|(pk, message)| claim_lanes(&pk.to_bytes(), message))
            .collect(),
    ]
}

/// A claim's public key and message, from its lanes.
fn claim_of(lanes: &[u64; CLAIM_LANES]) -> ([u8; 32], [u8; 32]) {
    let bytes: Vec<u8> = lanes.iter().flat_map(|lane| lane.to_le_bytes()).collect();
    let (pk, message) = bytes.split_at(32);
    (
        pk.try_into().expect("a public key's bytes"),
        message.try_into().expect("a message's bytes"),
    )
}

/// Sort raw signatures on their claims and drop repeats: one claim needs one signature.
fn sorted<K: Ord + Copy, S>(raw: &mut Vec<(K, [u8; 32], S)>) {
    raw.sort_by_key(|(pk, message, _)| (*pk, *message));
    raw.dedup_by_key(|(pk, message, _)| (*pk, *message));
}

/// A leaf's proof, and what the node needs of it.
struct Leaf {
    kind: usize,
    public: [u8; 32],
    proof: Vec<u8>,
    claims: [Vec<[u64; CLAIM_LANES]>; 2],
    da: Option<[u8; 32]>,
}

/// Aggregate leanXMSS and leanSPHINCS signatures, blobs and the claims of child proofs.
///
/// - `children`: at most [`MAX_RECURSIONS`], each with its claims.
/// - `raw_lean_xmss`, `raw_lean_sphincs`: `(public_key, message, signature)`, in any order.
/// - `blobs`: the encoded blobs, if any.
/// - `output`: which covered claims the proof attests.
/// - `log_inv_rate`: the code rate's log, in [`MIN_LOG_INV_RATE`]..=[`MAX_LOG_INV_RATE`]; higher gives a smaller proof
///   but slower proving.
///
/// Calls run one at a time: a second waits for the first.
///
/// # Errors
///
/// [`AggregateError`] says why there is no proof.
pub fn aggregate(
    children: &[(AggregateClaims, AggregateProof)],
    mut raw_lean_xmss: Vec<(LeanXmssPublicKey, lean_xmss::Message, LeanXmssSignature)>,
    mut raw_lean_sphincs: Vec<(LeanSphincsPublicKey, lean_sphincs::Message, LeanSphincsSignature)>,
    blobs: Option<&BlobMatrix>,
    output: OutputClaims,
    log_inv_rate: usize,
) -> Result<(AggregateClaims, AggregateProof), AggregateError> {
    // Two proofs at once would share the pool and hold both proofs' memory.
    static PROVING: Mutex<()> = Mutex::new(());
    let _proving = PROVING.lock().unwrap_or_else(PoisonError::into_inner);
    let Backend { node, kinds, ivs } = backend();
    let declare = match output {
        OutputClaims::All => None,
        OutputClaims::Only(claims) => Some(claims),
    };
    if !(MIN_LOG_INV_RATE..=MAX_LOG_INV_RATE).contains(&log_inv_rate) {
        return Err(AggregateError::InvalidInput("log_inv_rate out of range"));
    }
    if children.len() > MAX_RECURSIONS {
        return Err(AggregateError::InvalidInput("more than MAX_RECURSIONS children"));
    }
    // The node's children: a leaf of each raw input there is, then the children given. The DA root the node
    // states is its own blobs', a child's, or none.
    let leaves_before_da = usize::from(!raw_lean_xmss.is_empty()) + usize::from(!raw_lean_sphincs.is_empty());
    let first_child = leaves_before_da + usize::from(blobs.is_some());
    let da = match (blobs, declare.map(|claims| claims.da_commitment)) {
        (Some(matrix), declared) => {
            let root = Some(matrix.commitment());
            if declared.is_some_and(|declared| declared != root) {
                return Err(AggregateError::InvalidInput("a node with blobs publishes their root"));
            }
            Some(leaves_before_da)
        }
        (None, None) => (children.iter())
            .position(|(claims, _)| claims.da_commitment.is_some())
            .map(|child| first_child + child),
        (None, Some(None)) => None,
        (None, Some(root)) => Some(
            first_child
                + (children.iter())
                    .position(|(claims, _)| claims.da_commitment == root)
                    .ok_or(AggregateError::InvalidInput("the requested DA root is not a child's"))?,
        ),
    };
    if !children.iter().all(|(claims, _)| is_sorted(claims)) {
        return Err(AggregateError::InvalidChild);
    }
    if declare.is_some_and(|claims| !is_sorted(claims)) {
        return Err(AggregateError::InvalidInput(
            "the requested claim lists are not strictly sorted",
        ));
    }
    sorted(&mut raw_lean_xmss);
    sorted(&mut raw_lean_sphincs);

    // What the inputs cover, a list a scheme, sorted with each claim once.
    let raw: [Vec<[u64; CLAIM_LANES]>; 2] = [
        XmssCircuit::claims(&raw_lean_xmss),
        SphincsCircuit::claims(&raw_lean_sphincs),
    ];
    let of_children: Vec<[Vec<[u64; CLAIM_LANES]>; 2]> = children.iter().map(|(claims, _)| lanes_of(claims)).collect();
    let covered: [Vec<[u64; CLAIM_LANES]>; 2] = std::array::from_fn(|scheme| {
        let mut all: Vec<[u64; CLAIM_LANES]> = (of_children.iter().map(|lists| &lists[scheme]))
            .chain([&raw[scheme]])
            .flatten()
            .copied()
            .collect();
        all.sort_unstable_by_key(|claim| claim.map(u64::to_le_bytes));
        all.dedup();
        all
    });
    let asked = declare.map(lanes_of);
    if let Some(asked) = &asked {
        let all_covered = (asked.iter().zip(&covered)).all(|(asked, covered)| {
            (asked.iter()).all(|claim| {
                covered
                    .binary_search_by_key(&claim.map(u64::to_le_bytes), |c| c.map(u64::to_le_bytes))
                    .is_ok()
            })
        });
        if !all_covered {
            return Err(AggregateError::InvalidInput(
                "a requested claim is not covered by the inputs",
            ));
        }
    }
    let stated = asked.as_ref().unwrap_or(&covered);
    if stated.iter().all(Vec::is_empty) && da.is_none() {
        return Err(AggregateError::InvalidInput("nothing to publish"));
    }

    // The children, each with the public input its claims give: a protocol circuit's proof, of claims that circuit
    // states, or the node's. Where leaves are to be proved first, a child the node would refuse is refused here,
    // before that work.
    let node_iv = node.kind.iv();
    let mut given: Vec<ChildProof> = Vec::with_capacity(children.len());
    for ((claims, proof), [xmss, sphincs]) in children.iter().zip(&of_children) {
        let (kind, iv, public_input, deferred) = match &proof.of {
            Of::Node { point, value } => {
                let deferred = (&point[..], *value);
                let public = node.public_input([xmss, sphincs], claims.da_commitment, deferred);
                (&node.kind, node_iv, public, Some(deferred))
            }
            Of::Leaf(kind) => {
                let public =
                    leaf_statement(*kind, [xmss, sphincs], claims.da_commitment).ok_or(AggregateError::InvalidChild)?;
                (&kinds[*kind], ivs[*kind], public, None)
            }
        };
        given.push(ChildProof {
            kind,
            iv,
            public_input,
            proof: &proof.proof,
            claims: [xmss, sphincs],
            deferred,
            da: claims.da_commitment,
        });
    }
    if first_child > 0 {
        let taken = parallel::map_collect(given.len(), |child| node.takes(&given[child]));
        if !taken.into_iter().all(|taken| taken) {
            return Err(AggregateError::InvalidChild);
        }
    }
    // A leaf's circuit holds so many signatures and no more.
    let fits = kinds[0].instantiate(&[raw_lean_xmss.len().max(1) as u64]).is_ok()
        && kinds[1].instantiate(&[raw_lean_sphincs.len().max(1) as u64]).is_ok();
    if !fits {
        return Err(AggregateError::ProvingFailed);
    }

    // The raw signatures, before the circuits, whose witnesses take every one to be valid.
    let valid = parallel::map_collect(raw_lean_xmss.len(), |i| {
        let (pk, message, signature) = &raw_lean_xmss[i];
        lean_xmss::verify(pk, message, signature)
    });
    let also_valid = parallel::map_collect(raw_lean_sphincs.len(), |i| {
        let (pk, message, signature) = &raw_lean_sphincs[i];
        lean_sphincs::verify(pk, message, signature)
    });
    if !valid.into_iter().chain(also_valid).all(|valid| valid) {
        return Err(AggregateError::InvalidSignature);
    }

    // One raw input alone, with every claim of it to state, is its leaf's proof, at the rate asked for. Otherwise
    // the leaves' proofs stay in the call, at the rate of their own.
    let alone = children.is_empty() && first_child == 1 && asked.as_ref().is_none_or(|asked| *asked == covered);
    let leaf_log_inv_rate = if alone { log_inv_rate } else { LEAF_LOG_INV_RATE };

    // The leaves: a protocol circuit's proof for each raw input.
    let failed = |_| AggregateError::ProvingFailed;
    let mut leaves: Vec<Leaf> = Vec::new();
    if !raw_lean_xmss.is_empty() {
        let circuit = XmssCircuit::new(raw_lean_xmss.len());
        let (witness, public) = circuit.witness(&raw_lean_xmss);
        let params = [raw_lean_xmss.len() as u64];
        let (proof, _) =
            prove_kind(ivs[0], &params, &circuit.circuit, &witness, &public, leaf_log_inv_rate).map_err(failed)?;
        leaves.push(Leaf {
            kind: 0,
            public,
            proof,
            claims: [raw[0].clone(), Vec::new()],
            da: None,
        });
    }
    if !raw_lean_sphincs.is_empty() {
        let circuit = SphincsCircuit::new(raw_lean_sphincs.len());
        let (witness, public) = circuit.witness(&raw_lean_sphincs);
        let params = [raw_lean_sphincs.len() as u64];
        let (proof, _) =
            prove_kind(ivs[1], &params, &circuit.circuit, &witness, &public, leaf_log_inv_rate).map_err(failed)?;
        leaves.push(Leaf {
            kind: 1,
            public,
            proof,
            claims: [Vec::new(), raw[1].clone()],
            da: None,
        });
    }
    if let Some(matrix) = blobs {
        let circuit = DaCircuit::new(matrix.n_blobs());
        let (witness, public) = circuit.witness_of(matrix);
        let (proof, _) = prove_kind(
            ivs[2],
            &circuit.params(),
            &circuit.circuit,
            &witness,
            &public,
            leaf_log_inv_rate,
        )
        .map_err(failed)?;
        leaves.push(Leaf {
            kind: 2,
            public,
            proof,
            claims: [Vec::new(), Vec::new()],
            da: Some(matrix.commitment()),
        });
    }

    if alone {
        let leaf = leaves.pop().expect("the one leaf");
        let proof = AggregateProof {
            of: Of::Leaf(leaf.kind),
            proof: leaf.proof,
        };
        return Ok((claims_of(&covered, leaf.da), proof));
    }

    // The node over the leaves and the children.
    let all: Vec<ChildProof> = (leaves.iter())
        .map(|leaf| ChildProof {
            kind: &kinds[leaf.kind],
            iv: ivs[leaf.kind],
            public_input: leaf.public,
            proof: &leaf.proof,
            claims: [&leaf.claims[0], &leaf.claims[1]],
            deferred: None,
            da: leaf.da,
        })
        .chain(given)
        .collect();
    // A leaf this call proved is no child a caller gave: one the node refuses is the prover's failure.
    let instance = (node.try_instance_stating(&all, Some([&stated[0], &stated[1]]), da)).map_err(|refused| {
        if refused < leaves.len() {
            AggregateError::ProvingFailed
        } else {
            AggregateError::InvalidChild
        }
    })?;
    let (proof, _) = prove_kind(
        node_iv,
        &instance.params,
        &instance.circuit,
        &instance.witness,
        &instance.public,
        log_inv_rate,
    )
    .map_err(failed)?;
    let claims = claims_of(&instance.claims, instance.da);
    let (point, value) = instance.deferred;
    let proof = AggregateProof {
        of: Of::Node { point, value },
        proof,
    };
    Ok((claims, proof))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A node's proof of no child verifies on no claim, and is no child: an aggregation refuses it before it proves
    /// the raw signatures beside it.
    #[test]
    fn a_proof_of_no_child_is_refused() {
        let Backend { node, .. } = backend();
        let Ok(empty) = node.instance_over(&[], None, None) else {
            panic!("no child to refuse");
        };
        let (proof, _) = prove_kind(
            node.kind.iv(),
            &empty.params,
            &empty.circuit,
            &empty.witness,
            &empty.public,
            1,
        )
        .expect("the node proves");
        let (point, value) = empty.deferred;
        let nothing = AggregateProof {
            of: Of::Node { point, value },
            proof,
        };
        let no_claims = AggregateClaims::default();
        assert!(nothing.verify(&no_claims), "it states nothing");
        let raw = aggregation::signers_cache::get_signers::<lean_vm_core::StableProver>(1)[..1].to_vec();
        let refused = aggregate(&[(no_claims, nothing)], raw, vec![], None, OutputClaims::All, 2);
        assert_eq!(refused.err(), Some(AggregateError::InvalidChild));
    }
}
