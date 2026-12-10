//! The leanCircuit benchmark: the same claims and signatures as `aggregate`, proved as a fixed circuit with no
//! virtual machine, on the stable prover's primitives.

use aggregation::signers_cache;
use bench_harness::{Plan, Timing};
use isa::{pretty_f64, pretty_integer};
use lean_circuit::programs::common::{claim_lanes, empty_list_digest, list_digest, native_statement};
use lean_circuit::programs::da::DaCircuit;
use lean_circuit::programs::sphincs::SphincsCircuit;
use lean_circuit::programs::xmss::XmssCircuit;
use lean_circuit::{ProvingKey, Stats, prove_with_key};
use stable_lean_vm_core::StableProver;
use verifier::circuit::{CircuitKind, verify_circuit, verify_kind};

fn report(label: &str, stats: &Stats, proof_bytes: usize, prove_time: &Timing) {
    println!("{label}");
    let tables: Vec<String> = stats
        .tables
        .iter()
        .map(|(name, rows, log, cols)| format!("{name} {}x{cols} (2^{log})", pretty_integer(*rows as usize)))
        .collect();
    println!("  tables (rows x committed)   : {}", tables.join("  "));
    println!(
        "  committed cells             : {} = {}",
        pretty_integer(stats.committed_words as usize),
        crate::report::pow(stats.committed_words as usize)
    );
    println!(
        "  bus leaves, Keccak calls    : {}, {}",
        crate::report::pow(stats.bus_leaves as usize),
        pretty_integer(stats.permutations as usize)
    );
    crate::report::print_proof_size(proof_bytes);
    println!(
        "  proving time                : {} s{}      peak memory {} GiB",
        pretty_f64(prove_time.mean()),
        prove_time.spread(),
        crate::report::peak_gib()
    );
}

/// One program's circuit, rebuilt by the verifier from the claims: a witness from the inputs, and the statement.
trait Program {
    fn circuit(&self) -> &verifier::circuit::Circuit;
    fn witness(&self) -> (lean_circuit::CircuitWitness, [u8; 32]);
    /// What the verifier does from the claims alone: rebuild the circuit and the statement.
    fn verifier_side(&self) -> (verifier::circuit::Circuit, [u8; 32]);
    /// The kind the circuit is an instance of and the instance's parameters, for a program whose key reads no size:
    /// its proof then verifies against the kind's IV alone.
    fn kind(&self) -> Option<(&CircuitKind, Vec<u64>)> {
        None
    }
}

struct Xmss {
    circuit: XmssCircuit,
    signers: Vec<signers_cache::LeanXmssSigner>,
}

impl Program for Xmss {
    fn circuit(&self) -> &verifier::circuit::Circuit {
        &self.circuit.circuit
    }
    fn witness(&self) -> (lean_circuit::CircuitWitness, [u8; 32]) {
        self.circuit.witness(&self.signers)
    }
    fn verifier_side(&self) -> (verifier::circuit::Circuit, [u8; 32]) {
        let claims: Vec<_> = self
            .signers
            .iter()
            .map(|(pk, m, _)| claim_lanes(&pk.to_bytes(), m))
            .collect();
        let statement = native_statement([list_digest(&claims), empty_list_digest()], [0; 4]);
        (XmssCircuit::new(claims.len()).circuit, statement)
    }
    fn kind(&self) -> Option<(&CircuitKind, Vec<u64>)> {
        Some((&self.circuit.kind, vec![self.circuit.signatures as u64]))
    }
}

struct Sphincs {
    circuit: SphincsCircuit,
    signers: Vec<signers_cache::LeanSphincsSigner>,
}

impl Program for Sphincs {
    fn circuit(&self) -> &verifier::circuit::Circuit {
        &self.circuit.circuit
    }
    fn witness(&self) -> (lean_circuit::CircuitWitness, [u8; 32]) {
        self.circuit.witness(&self.signers)
    }
    fn verifier_side(&self) -> (verifier::circuit::Circuit, [u8; 32]) {
        let claims: Vec<_> = self
            .signers
            .iter()
            .map(|(pk, m, _)| claim_lanes(&pk.to_bytes(), m))
            .collect();
        let statement = native_statement([empty_list_digest(), list_digest(&claims)], [0; 4]);
        (SphincsCircuit::new(claims.len()).circuit, statement)
    }
    fn kind(&self) -> Option<(&CircuitKind, Vec<u64>)> {
        Some((&self.circuit.kind, vec![self.circuit.signatures as u64]))
    }
}

struct Da {
    circuit: DaCircuit,
    blobs: Vec<lean_da::Blob>,
    commitment: [u8; 32],
}

impl Program for Da {
    fn circuit(&self) -> &verifier::circuit::Circuit {
        &self.circuit.circuit
    }
    fn witness(&self) -> (lean_circuit::CircuitWitness, [u8; 32]) {
        self.circuit.witness(&self.blobs)
    }
    fn verifier_side(&self) -> (verifier::circuit::Circuit, [u8; 32]) {
        // From the commitment alone: its challenge, the circuit it fixes, and the DA digest `H(commitment | z)`.
        let z = verifier::da::membership_challenge(&self.commitment);
        let mut preimage = self.commitment.to_vec();
        preimage.extend([z.c0, z.c1, 0, 0].iter().flat_map(|l| l.to_le_bytes()));
        let da: [u64; 4] = lean_circuit::programs::common::lanes(&keccak256::hash(&preimage));
        let statement = native_statement([empty_list_digest(), empty_list_digest()], da);
        (DaCircuit::new(z).circuit, statement)
    }
}

/// A polynomial's monomials as JSON, each the list of its columns: none for a constant, one or two.
fn monomials(e: &verifier::circuit::Expr) -> String {
    use verifier::circuit::Monomial;
    let terms: Vec<String> = e
        .terms()
        .iter()
        .map(|&(m, _)| match m {
            Monomial::One => "[]".to_string(),
            Monomial::Linear(a) => format!("[{a}]"),
            Monomial::Quadratic(a, b) => format!("[{a},{b}]"),
        })
        .collect();
    format!("[{}]", terms.join(","))
}

/// A circuit's structure as JSON, for `bench/cost_model`: per table its rows, height, columns (`c` committed, `s`
/// structure, `i` and `o` the Keccak component's input and output lanes), the separable terms its structure columns
/// sum, and the monomials of its constraints and of its flushes' coordinates.
fn description(circuit: &verifier::circuit::Circuit) -> String {
    use verifier::circuit::{Column, Direction};
    let quote = |s: &str| format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""));
    let tables: Vec<String> = circuit
        .tables
        .iter()
        .map(|t| {
            let columns: String = t
                .columns
                .iter()
                .map(|c| match c {
                    Column::Committed => 'c',
                    Column::Structure(_) => 's',
                    Column::KeccakIn(_) => 'i',
                    Column::KeccakOut(_) => 'o',
                })
                .collect();
            let structure_terms: usize = t
                .columns
                .iter()
                .map(|c| match c {
                    Column::Structure(s) => s.terms.len(),
                    _ => 0,
                })
                .sum();
            let constraints: Vec<String> = t.constraints.iter().map(monomials).collect();
            let flushes: Vec<String> = t
                .flushes
                .iter()
                .map(|f| {
                    let coords: Vec<String> = f.coords.iter().map(monomials).collect();
                    format!(
                        "{{\"push\":{},\"gate\":{},\"coords\":[{}]}}",
                        f.direction == Direction::Push,
                        f.gate.map_or("null".to_string(), |g| g.to_string()),
                        coords.join(",")
                    )
                })
                .collect();
            format!(
                "{{\"name\":{},\"rows\":{},\"log_height\":{},\"columns\":\"{columns}\",\"structure_terms\":{structure_terms},\"constraints\":[{}],\"flushes\":[{}]}}",
                quote(&t.name),
                t.rows,
                t.log_height,
                constraints.join(","),
                flushes.join(",")
            )
        })
        .collect();
    format!(
        "{{\"name\":{},\"keccak_table\":{},\"tables\":[\n{}\n]}}",
        quote(&circuit.name),
        circuit.keccak.table,
        tables.join(",\n")
    )
}

/// Print one program's circuit as JSON ([`description`]) without proving it.
pub fn describe_circuit(n_xmss: usize, n_sphincs: usize, n_blobs: usize) {
    let programs = [n_xmss, n_sphincs, n_blobs].iter().filter(|&&n| n > 0).count();
    assert_eq!(programs, 1, "one program at a time: leanXMSS, leanSPHINCS or leanDA");
    let circuit = if n_xmss > 0 {
        XmssCircuit::new(n_xmss).circuit
    } else if n_sphincs > 0 {
        SphincsCircuit::new(n_sphincs).circuit
    } else {
        assert_eq!(n_blobs, lean_da::DA_MAX_ROWS, "the leanDA circuit proves a full matrix");
        let blobs = crate::benchmark::blobs(n_blobs, 0);
        let commitment = lean_da::BlobMatrix::build(&blobs).expect("a full matrix").commitment();
        DaCircuit::new(verifier::da::membership_challenge(&commitment)).circuit
    };
    println!("{}", description(&circuit));
}

/// Prove one program as a circuit, then verify the proof from the claims.
pub fn run_circuit(n_xmss: usize, n_sphincs: usize, n_blobs: usize, log_inv_rate: usize, plan: Plan) {
    let programs = [n_xmss, n_sphincs, n_blobs].iter().filter(|&&n| n > 0).count();
    assert_eq!(programs, 1, "one program at a time: leanXMSS, leanSPHINCS or leanDA");
    let (program, label, per_unit): (Box<dyn Program>, String, Option<(usize, &str)>) = if n_xmss > 0 {
        let signers = signers_cache::get_signers::<StableProver>(n_xmss)[..n_xmss].to_vec();
        let label = format!("{} leanXMSS signatures", pretty_integer(n_xmss));
        (
            Box::new(Xmss {
                circuit: XmssCircuit::new(n_xmss),
                signers,
            }),
            label,
            Some((n_xmss, "signatures")),
        )
    } else if n_sphincs > 0 {
        let signers = signers_cache::get_lean_sphincs_signers::<StableProver>(n_sphincs)[..n_sphincs].to_vec();
        let label = format!("{} leanSPHINCS signatures", pretty_integer(n_sphincs));
        (
            Box::new(Sphincs {
                circuit: SphincsCircuit::new(n_sphincs),
                signers,
            }),
            label,
            Some((n_sphincs, "signatures")),
        )
    } else {
        assert_eq!(n_blobs, lean_da::DA_MAX_ROWS, "the leanDA circuit proves a full matrix");
        let blobs = crate::benchmark::blobs(n_blobs, 0);
        let commitment = lean_da::BlobMatrix::build(&blobs).expect("a full matrix").commitment();
        let circuit = DaCircuit::new(verifier::da::membership_challenge(&commitment));
        let label = format!("{} blobs", pretty_integer(n_blobs));
        (
            Box::new(Da {
                circuit,
                blobs,
                commitment,
            }),
            label,
            None,
        )
    };
    let trace_span = tracing::info_span!("circuit", log_inv_rate).entered();
    // The key is the circuit's, not the proof's: built once, as the VM's program is compiled once.
    // A kind's IV is the key of every size: the proof then leads with its parameters, and the verifier builds the
    // instance from them.
    let kind = program.kind().map(|(kind, params)| (kind, kind.iv(), params));
    let started = std::time::Instant::now();
    let key = match &kind {
        Some((_, iv, params)) => ProvingKey::of_kind(program.circuit(), *iv, params),
        None => ProvingKey::new(program.circuit()),
    }
    .expect("a well-formed circuit");
    let key_time = started.elapsed();
    let ((proof, stats, public), prove_time) = plan.warm_then_measure(|last| {
        let _quiet = (!last).then(bench_harness::suppress_tracing);
        let (witness, public) = program.witness();
        let (proof, stats) = prove_with_key(&key, &witness, &public, log_inv_rate).expect("the circuit proves");
        (proof, stats, public)
    });
    let (_, verify_time) = Plan::new(plan.repeat, 0).measure_quiet(|_| {
        let (circuit, statement) = program.verifier_side();
        assert_eq!(statement, public, "the statement is the claims'");
        match &kind {
            Some((kind, iv, params)) => {
                let named = verify_kind(kind, *iv, &statement, &proof).expect("the proof verifies");
                assert_eq!(&named, params, "the size the proof names");
            }
            None => verify_circuit(&circuit, &statement, &proof).expect("the proof verifies"),
        }
    });
    drop(trace_span);
    report(&format!("\ncircuit, {label}"), &stats, proof.len(), &prove_time);
    if let Some((n, unit)) = per_unit {
        println!(
            "  per signature               : {} {unit}/s",
            pretty_f64(n as f64 / prove_time.mean())
        );
    }
    println!(
        "  verifying                   : {} ms",
        pretty_f64(verify_time.mean() * 1000.0)
    );
    println!(
        "  key, once per circuit       : {} s",
        pretty_f64(key_time.as_secs_f64())
    );
    if let Some((_, iv, _)) = &kind {
        let hex: String = iv.0[..8].iter().map(|b| format!("{b:02x}")).collect();
        println!("  verifying key               : {hex}..., the same for every size");
    }
}

/// The children of the node's benchmark.
#[derive(Clone, Copy, Debug)]
pub struct Children {
    /// How many.
    pub n: usize,
    /// leanXMSS signatures in a leaf: in the first, if the leaves differ.
    pub xmss_per_leaf: usize,
    /// The leaves' rate.
    pub leaf_log_inv_rate: usize,
    /// Whether a child is the node's own proof over a leaf, in place of the leaf's.
    pub over_node: bool,
    /// Whether each child has a leaf of its own size, a signature fewer than the child before.
    pub distinct: bool,
    /// Whether the node forgets its children's shapes before each pass.
    pub cold: bool,
}

/// What a node needs of a proof it takes as a child.
struct Proved {
    public: [u8; 32],
    proof: Vec<u8>,
    claims: [Vec<[u64; 8]>; 2],
    deferred: Option<(Vec<verifier::E>, verifier::E)>,
}

/// The recursion node over `n` children: a pass is the node's witness, from the children's proofs, then the node's
/// proof.
/// The children are copies of one leanXMSS leaf's proof, or with `distinct` of leaves a signature apart, and with
/// `over_node` the node's own proofs over those leaves.
pub fn run_node(children: &Children, log_inv_rate: usize, plan: Plan) {
    use lean_circuit::node::{ChildProof, Node};
    let &Children {
        n,
        xmss_per_leaf,
        leaf_log_inv_rate,
        over_node,
        distinct,
        cold,
    } = children;
    assert!(n > 0, "a node of a child at least");
    let sizes: Vec<usize> = (0..if distinct { n } else { 1 }).map(|i| xmss_per_leaf - i).collect();
    let leaf_kind = XmssCircuit::kind();
    let leaf_iv = leaf_kind.iv();
    let leaves: Vec<Proved> = (sizes.iter())
        .map(|&size| {
            let signers = signers_cache::get_signers::<StableProver>(size)[..size].to_vec();
            let leaf = XmssCircuit::new(size);
            let (witness, public) = leaf.witness(&signers);
            let (proof, _) = lean_circuit::prove_kind(
                leaf_iv,
                &[size as u64],
                &leaf.circuit,
                &witness,
                &public,
                leaf_log_inv_rate,
            )
            .expect("the leaf proves");
            Proved {
                public,
                proof,
                claims: [XmssCircuit::claims(&signers), Vec::new()],
                deferred: None,
            }
        })
        .collect();
    fn child_of<'a>(
        kind: &'a verifier::circuit::CircuitKind,
        iv: verifier::Digest,
        proved: &'a Proved,
    ) -> ChildProof<'a> {
        ChildProof {
            kind,
            iv,
            public_input: proved.public,
            proof: &proved.proof,
            claims: [&proved.claims[0], &proved.claims[1]],
            deferred: (proved.deferred.as_ref()).map(|(point, value)| (&point[..], *value)),
        }
    }
    // One node, whatever its children's rates: over leaves, or over its own proofs over them.
    let started = std::time::Instant::now();
    let node = Node::new(&[&leaf_kind]);
    let node_iv = node.kind.iv();
    let key_time = started.elapsed();
    let nodes: Vec<Proved> = if over_node {
        (leaves.iter())
            .map(|leaf| {
                let below = node.instance(&[child_of(&leaf_kind, leaf_iv, leaf)]);
                let (proof, _) = lean_circuit::prove_kind(
                    node_iv,
                    &below.params,
                    &below.circuit,
                    &below.witness,
                    &below.public,
                    log_inv_rate,
                )
                .expect("the node proves");
                Proved {
                    public: below.public,
                    proof,
                    claims: below.claims,
                    deferred: Some(below.deferred),
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    // A copy of one proof a child, or each child its own: a node's cost is in its children's sizes, not in what
    // they say.
    let children: Vec<ChildProof> = (0..n)
        .map(|i| {
            let which = if distinct { i } else { 0 };
            if over_node {
                child_of(&node.kind, node_iv, &nodes[which])
            } else {
                child_of(&leaf_kind, leaf_iv, &leaves[which])
            }
        })
        .collect();
    let trace_span = tracing::info_span!("node", log_inv_rate).entered();
    let ((proof, stats, instance, witness_time), time) = plan.warm_then_measure(|last| {
        let _quiet = (!last).then(bench_harness::suppress_tracing);
        if cold {
            node.forget();
        }
        let started = std::time::Instant::now();
        let instance = node.instance(&children);
        let witness_time = started.elapsed();
        let (proof, stats) = lean_circuit::prove_kind(
            node_iv,
            &instance.params,
            &instance.circuit,
            &instance.witness,
            &instance.public,
            log_inv_rate,
        )
        .expect("the node proves");
        (proof, stats, instance, witness_time)
    });
    // The node's verifier: the claims' order, the public input from the claims, the kind's IV and the claim on the
    // table of kinds, that claim against the table, and the proof.
    let (_, verify_time) = Plan::new(plan.repeat, 0).measure_quiet(|_| {
        let claims = [&instance.claims[0][..], &instance.claims[1][..]];
        let deferred = (&instance.deferred.0[..], instance.deferred.1);
        let params = (node.verify(claims, deferred, &proof)).expect("the node's proof verifies on its claims");
        assert_eq!(params, instance.params, "the shape the proof names");
    });
    // A node's proof goes with the claim it states on its table of kinds: a point and a value.
    let deferred_bytes = 16 * (instance.deferred.0.len() + 1);
    drop(trace_span);
    report(
        &format!(
            "\nnode over {n} {}{} of {} leanXMSS signatures{}, leaf rate = 1/{}, node rate = 1/{}",
            if distinct { "" } else { "x " },
            if over_node {
                "of its own proofs over a leaf"
            } else {
                "leaves"
            },
            pretty_integer(xmss_per_leaf),
            if distinct { " and a signature fewer each" } else { "" },
            1 << leaf_log_inv_rate,
            1 << log_inv_rate
        ),
        &stats,
        proof.len() + deferred_bytes,
        &time,
    );
    println!("                                (peak memory is the process's, which proved the leaves too)");
    println!(
        "  of which the witness        : {} s in the last pass (the children verified natively, their rows, the batch){}",
        pretty_f64(witness_time.as_secs_f64()),
        if cold {
            ", the node knowing no child's shape"
        } else {
            ", the node knowing its children's shapes"
        }
    );
    println!(
        "  verifying                   : {} ms (the proof, the claims' digests, the table of kinds' value)",
        pretty_f64(verify_time.mean() * 1000.0)
    );
    println!(
        "  the node's kind, once       : {} s",
        pretty_f64(key_time.as_secs_f64())
    );
    println!("  checked                     : every step of a child's proof, from its transcript's first scalar to");
    println!("                                WHIR's last check, each against the next; what a step takes of the");
    println!("                                child's kind, read among the node's kinds; the child's tables' rows,");
    println!("                                from its parameters; WHIR's configuration, by its rate and stack.");
    println!("                                The node states its children's claims, its kind's IV, and one");
    println!("                                claim on its table of kinds, which batches its children's claims");
    println!("  not checked                 : the zero words a leaf of WHIR's first Merkle tree leads with");
}

#[cfg(any())] // not ported to main's leanXMSS and proof format yet
/// Set to prove the leaves of `run_recursion` in a process of their own.
const PROVE_LEAVES: &str = "LEANCIRCUIT_PROVE_LEAVES";

#[cfg(any())] // not ported to main's leanXMSS and proof format yet
/// The recursion circuit over `n` leanXMSS circuit leaves of `per_leaf` signatures each, proved at `leaf_rate`: the
/// node's witness and proof timed together, as the VM's `recursion` times its replay and execution with its proof.
/// The node's Fiat-Shamir IV is its key, computed once from its shape.
pub fn run_recursion(n: usize, per_leaf: usize, leaf_rate: usize, rate: usize, enable_tracing: bool, plan: Plan) {
    use lean_circuit::recursion::{Child, node};
    assert!((1..=16).contains(&n), "a node takes one to sixteen children");
    let signers = signers_cache::get_signers::<StableProver>(n * per_leaf);
    // The leaves are proved by this command rerun in a process of its own and read back from files, as the VM's
    // `recursion` does: the peak memory is then the node's.
    let path = |k: usize| {
        let iv = XmssCircuit::new(per_leaf).circuit.fiat_shamir_iv();
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        std::hash::Hash::hash(&(iv.0, signers_cache::VERSION, per_leaf, leaf_rate, k), &mut hasher);
        let name = format!(
            "../target/circuit-leaves-cache/leaf_{:016x}.bin",
            std::hash::Hasher::finish(&hasher)
        );
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(name)
    };
    let claims_of = |k: usize| -> Vec<[u64; 8]> {
        let signers = &signers[k * per_leaf..][..per_leaf];
        signers
            .iter()
            .map(|(pk, m, _)| claim_lanes(&pk.to_bytes(), m))
            .collect()
    };
    // Leaf `k` from the cache, if it is there and verifies: a leaf an earlier protocol proved is proved again.
    let cached = |k: usize| -> Option<verifier::Proof> {
        let proof = verifier::Proof::from_bytes(&std::fs::read(path(k)).ok()?)?;
        let statement = native_statement([list_digest(&claims_of(k)), empty_list_digest()], [0; 4]);
        verify_circuit(&XmssCircuit::new(per_leaf).circuit, &statement, &proof)
            .is_ok()
            .then_some(proof)
    };
    if std::env::var_os(PROVE_LEAVES).is_some() {
        for k in (0..n).filter(|&k| cached(k).is_none()) {
            println!("  proving leaf {}/{n}", k + 1);
            let xmss = XmssCircuit::new(per_leaf);
            let (witness, public) = xmss.witness(&signers[k * per_leaf..][..per_leaf]);
            let (proof, _) = prove(&xmss.circuit, &witness, &public, leaf_rate).expect("the leaf proves");
            // Written beside its place, then moved there: a reader never finds half a leaf.
            let path = path(k);
            let partial = path.with_extension(format!("{}.partial", std::process::id()));
            std::fs::create_dir_all(path.parent().expect("the cache's directory"))
                .and_then(|()| std::fs::write(&partial, proof.to_bytes()))
                .and_then(|()| std::fs::rename(&partial, &path))
                .expect("the leaf is cached");
        }
        return;
    }
    let load = || (0..n).map(cached).collect::<Option<Vec<_>>>();
    let proofs = load().unwrap_or_else(|| {
        let status = std::process::Command::new(std::env::current_exe().expect("this binary's path"))
            .args(std::env::args_os().skip(1))
            .env(PROVE_LEAVES, "1")
            .status()
            .expect("the leaves' process starts");
        assert!(status.success(), "the leaves' process failed");
        load().expect("every leaf is cached")
    });
    let leaves: Vec<_> = proofs
        .into_iter()
        .enumerate()
        .map(|(k, proof)| (XmssCircuit::new(per_leaf).circuit, claims_of(k), proof))
        .collect();
    if enable_tracing {
        bench_harness::init_tracing();
    }
    let children = |with_proofs: bool| -> Vec<Child<'_>> {
        leaves
            .iter()
            .map(|(circuit, claims, proof)| Child {
                circuit,
                log_inv_rate: leaf_rate,
                claims,
                proof: with_proofs.then_some(proof),
            })
            .collect()
    };
    // The key: the node's circuit from the children's shapes, and its IV.
    let started = std::time::Instant::now();
    let key = node(&children(false)).circuit;
    let iv = key.fiat_shamir_iv();
    let key_time = started.elapsed();
    let trace_span = tracing::info_span!("circuit recursion", rate).entered();
    let ((proof, stats, public, profile), prove_time) = plan.warm_then_measure(|last| {
        let _quiet = (!last).then(bench_harness::suppress_tracing);
        let started = std::time::Instant::now();
        let node = node(&children(true));
        let built = started.elapsed();
        assert!(node.failures.is_empty(), "valid children: {:?}", node.failures);
        let (proof, stats) =
            lean_circuit::prove_with_iv(&node.circuit, iv, &node.witness, &node.public, rate).expect("the node proves");
        if last {
            println!(
                "  witness (the node's circuit and values): {} s, proof {} s",
                pretty_f64(built.as_secs_f64()),
                pretty_f64((started.elapsed() - built).as_secs_f64())
            );
        }
        (proof, stats, node.public, node.profile)
    });
    let (_, verify_time) = Plan::new(plan.repeat, 0).measure_quiet(|_| {
        verifier::circuit::verify_circuit_with_iv(&key, iv, &public, &proof).expect("the node verifies");
    });
    drop(trace_span);
    let mut phases = std::collections::BTreeMap::<String, u64>::new();
    for (scope, _, rows) in &profile {
        *phases.entry(scope.clone()).or_default() += rows;
    }
    println!(
        "  key (circuit and IV from the shapes): {} s",
        pretty_f64(key_time.as_secs_f64())
    );
    println!("  rows per verifier phase      : {phases:?}");
    report(
        &format!(
            "\ncircuit recursion {n}\u{2192}1, over leaves of {} leanXMSS signatures, leaf rate = 1/{}, recursion rate = 1/{}",
            pretty_integer(per_leaf),
            1 << leaf_rate,
            1 << rate
        ),
        &stats,
        proof.len(),
        &prove_time,
    );
    println!(
        "  verifying                   : {} ms",
        pretty_f64(verify_time.mean() * 1000.0)
    );
}
