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
        // From the commitment alone: the DA digest `H(commitment | z)`, its challenge derived from it.
        let da: [u64; 4] = lean_circuit::programs::common::lanes(&verifier::da::digest(Some(self.commitment)));
        let statement = native_statement([empty_list_digest(), empty_list_digest()], da);
        (DaCircuit::new(self.blobs.len()).circuit, statement)
    }
    fn kind(&self) -> Option<(&CircuitKind, Vec<u64>)> {
        Some((&self.circuit.kind, self.circuit.params().to_vec()))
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
        DaCircuit::new(n_blobs).circuit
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
        let blobs = crate::benchmark::blobs(n_blobs, 0);
        let commitment = lean_da::BlobMatrix::build(&blobs).expect("a matrix").commitment();
        let circuit = DaCircuit::new(n_blobs);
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
            da: None,
        }
    }
    // One node, whatever its children's rates: over leaves, or over its own proofs over them.
    let started = std::time::Instant::now();
    // The one key: the node of the three protocol circuits and itself.
    let node = Node::new(&[&XmssCircuit::kind(), &SphincsCircuit::kind(), &DaCircuit::kind()]);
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
        let params =
            (node.verify(claims, instance.da, deferred, &proof)).expect("the node's proof verifies on its claims");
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

/// What `run_api` aggregates: children, each the aggregate of some raw inputs, and raw inputs of its own.
pub struct ApiInputs {
    /// The children, and the leanXMSS signatures and blobs of each.
    pub n: usize,
    pub xmss_per_child: usize,
    pub blobs_per_child: usize,
    /// The rate the children are aggregated at.
    pub child_log_inv_rate: usize,
    /// Whether each child is an aggregate over the aggregate of its raw inputs: the node's proof, where the
    /// aggregate of raw inputs alone is a protocol circuit's.
    pub over_aggregates: bool,
    /// The raw inputs of the call that is timed.
    pub xmss: usize,
    pub sphincs: usize,
    pub blobs: usize,
}

/// leanVM's aggregation interface on the circuits (`lean_circuit::agg`): one `aggregate` call, timed whole, on
/// the inputs the VM's `aggregate` and `recursion` take. A child is the aggregate of its raw inputs, a protocol
/// circuit's proof where they are of one kind, or with `over_aggregates` the node's proof over that.
pub fn run_api(inputs: &ApiInputs, log_inv_rate: usize, plan: Plan) {
    use aggregation::OutputClaims;
    use lean_circuit::agg::{aggregate, setup};
    setup(0);
    let per = inputs.xmss_per_child;
    let signers = |from: usize, to: usize| {
        if to == from {
            return Vec::new();
        }
        signers_cache::get_signers::<StableProver>(to)[from..to].to_vec()
    };
    let matrix = |blobs: usize, seed: u64| {
        (blobs > 0).then(|| lean_da::BlobMatrix::build(&crate::benchmark::blobs(blobs, seed)).expect("a matrix"))
    };
    let children: Vec<_> = (0..inputs.n)
        .map(|k| {
            let blobs = matrix(inputs.blobs_per_child, k as u64);
            let child = aggregate(
                &[],
                signers(k * per, (k + 1) * per),
                vec![],
                blobs.as_ref(),
                OutputClaims::All,
                inputs.child_log_inv_rate,
            )
            .expect("a child aggregates");
            if inputs.over_aggregates {
                aggregate(
                    &[child],
                    vec![],
                    vec![],
                    None,
                    OutputClaims::All,
                    inputs.child_log_inv_rate,
                )
                .expect("an aggregate over a child")
            } else {
                child
            }
        })
        .collect();
    let raw_xmss = signers(inputs.n * per, inputs.n * per + inputs.xmss);
    let raw_sphincs = if inputs.sphincs == 0 {
        Vec::new()
    } else {
        signers_cache::get_lean_sphincs_signers::<StableProver>(inputs.sphincs)[..inputs.sphincs].to_vec()
    };
    let blobs = matrix(inputs.blobs, inputs.n as u64);
    let trace_span = tracing::info_span!("aggregate", log_inv_rate).entered();
    let ((claims, proof), prove_time) = plan.warm_then_measure(|last| {
        let _quiet = (!last).then(bench_harness::suppress_tracing);
        aggregate(
            &children,
            raw_xmss.clone(),
            raw_sphincs.clone(),
            blobs.as_ref(),
            OutputClaims::All,
            log_inv_rate,
        )
        .expect("the inputs aggregate")
    });
    let (_, verify_time) = Plan::new(plan.repeat, 0).measure_quiet(|_| {
        assert!(proof.verify(&claims), "the aggregate verifies on its claims");
    });
    drop(trace_span);
    let mut what = Vec::new();
    if inputs.n > 0 {
        what.push(format!(
            "{} {} of {} leanXMSS signatures and {} blobs",
            inputs.n,
            if inputs.over_aggregates {
                "aggregates over aggregates"
            } else {
                "aggregates"
            },
            per,
            inputs.blobs_per_child
        ));
    }
    for (count, unit) in [
        (inputs.xmss, "leanXMSS signatures"),
        (inputs.sphincs, "leanSPHINCS signatures"),
        (inputs.blobs, "blobs"),
    ] {
        if count > 0 {
            what.push(format!("{} {unit}", pretty_integer(count)));
        }
    }
    println!("\ncircuit aggregate, {}", what.join(", "));
    println!(
        "  claims                      : {} signatures, {} blob matrix",
        claims.num_signature_claims(),
        usize::from(claims.da_commitment.is_some())
    );
    crate::report::print_proof_size(proof.to_bytes().len());
    println!(
        "  proving time                : {} s{}      peak memory {} GiB (the whole process's)",
        pretty_f64(prove_time.mean()),
        prove_time.spread(),
        crate::report::peak_gib()
    );
    let passes: Vec<String> = (prove_time.samples().iter())
        .map(|&pass| format!("{} s", pretty_f64(pass)))
        .collect();
    println!("  passes                      : {}", passes.join("  "));
    println!(
        "  verifying                   : {} ms",
        pretty_f64(verify_time.mean() * 1000.0)
    );
}
