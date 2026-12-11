//! The recursion node on real proofs: leaves of every size and of two kinds, proofs of the node's own kind, the
//! claims a node states, and what a changed cell does.

use lean_circuit::node::{ChildProof, Node};
use lean_circuit::programs::xmss::XmssCircuit;
use lean_circuit::{check, prove_kind};
use lean_vm_core::StableProver;
use verifier::circuit::{Circuit, CircuitKind, CircuitLayout, bus_depth, gpow, verify_kind};

/// A leanXMSS leaf of `n` signatures at rate 1/4: its proof under the kind's key, and what a node needs of it.
struct Leaf {
    kind: CircuitKind,
    circuit: Circuit,
    iv: verifier::Digest,
    public: [u8; 32],
    proof: Vec<u8>,
    claims: Vec<[u64; 8]>,
    stack_log: usize,
    bus_depth: usize,
}

fn leaf(n: usize) -> Leaf {
    leaf_of(0..n)
}

/// The leaf over the signers of a range.
fn leaf_of(signers: std::ops::Range<usize>) -> Leaf {
    leaf_at(signers, 2)
}

/// The leaf over the signers of a range, its proof at rate `2^-log_inv_rate`.
fn leaf_at(signers: std::ops::Range<usize>, log_inv_rate: usize) -> Leaf {
    let n = signers.len();
    let signers = aggregation::signers_cache::get_signers::<StableProver>(signers.end)[signers].to_vec();
    let xmss = XmssCircuit::new(n);
    let (witness, public) = xmss.witness(&signers);
    let kind_iv = xmss.kind.iv();
    let params = [n as u64];
    let (proof, _) =
        prove_kind(kind_iv, &params, &xmss.circuit, &witness, &public, log_inv_rate).expect("the leaf proves");
    verify_kind(&xmss.kind, kind_iv, &public, &proof).expect("the leaf verifies");
    Leaf {
        kind: xmss.kind.clone(),
        circuit: xmss.circuit.clone(),
        iv: kind_iv,
        public,
        proof,
        claims: XmssCircuit::claims(&signers),
        stack_log: CircuitLayout::new(&xmss.circuit).expect("a leaf's layout").stack_log,
        bus_depth: bus_depth(&xmss.circuit),
    }
}

impl Leaf {
    fn child(&self) -> ChildProof<'_> {
        ChildProof {
            kind: &self.kind,
            iv: self.iv,
            public_input: self.public,
            proof: &self.proof,
            claims: [&self.claims, &[]],
            deferred: None,
            da: None,
        }
    }
}

fn report(errors: &[lean_circuit::CheckError]) -> String {
    errors.iter().take(8).map(|e| format!("\n  {e}")).collect()
}

/// One node, one key: leaves of different sizes, so of different depths and stacks, each a witness the node's
/// circuit takes, and the node's proof verifies under the node's key.
/// The sizes give stacks of 2^16, 2^17, 2^18, 2^19 and 2^21.
#[test]
fn one_node_walks_leaves_of_every_size() {
    let node = Node::new(&[&XmssCircuit::kind()]);
    let iv = node.kind.iv();
    let mut shapes = Vec::new();
    for n in [1, 8, 16, 32, 100] {
        let leaf = leaf(n);
        let instance = node.instance(&[leaf.child()]);
        if let Err(errors) = check(&instance.circuit, &instance.witness, &instance.public) {
            panic!("{n} signatures: {}", report(&errors));
        }
        let (proof, _) = prove_kind(
            iv,
            &instance.params,
            &instance.circuit,
            &instance.witness,
            &instance.public,
            1,
        )
        .expect("the node proves");
        assert_eq!(
            verify_kind(&node.kind, iv, &instance.public, &proof).expect("the node verifies"),
            instance.params
        );
        shapes.push((leaf.stack_log, leaf.bus_depth, instance.params));
    }
    // The sizes are not one shape: the loops' counts are data.
    assert!(
        shapes.iter().any(|s| s.1 != shapes[0].1),
        "bus depths differ: {shapes:?}"
    );
    let stacks: Vec<usize> = shapes.iter().map(|s| s.0).collect();
    assert_eq!(stacks, [16, 17, 18, 19, 21], "the stacks the sizes were chosen for");
}

/// One node over several children: leaves of different sizes, a row of the child table each, every loop called a
/// child at a time. The node states its children's claims, whatever their order.
#[test]
fn one_node_walks_several_children() {
    let node = Node::new(&[&XmssCircuit::kind()]);
    let iv = node.kind.iv();
    let leaves = [leaf(8), leaf(1), leaf(16)];
    let children: Vec<ChildProof> = leaves.iter().map(Leaf::child).collect();
    let instance = node.instance(&children);
    if let Err(errors) = check(&instance.circuit, &instance.witness, &instance.public) {
        panic!("three children: {}", report(&errors));
    }
    let (proof, _) = prove_kind(
        iv,
        &instance.params,
        &instance.circuit,
        &instance.witness,
        &instance.public,
        1,
    )
    .expect("the node proves");
    assert_eq!(
        verify_kind(&node.kind, iv, &instance.public, &proof).expect("the node verifies"),
        instance.params
    );
    assert_eq!(instance.params[0], 3, "a row a child");
    let swapped = node.instance(&[children[1], children[0], children[2]]);
    assert_eq!(
        swapped.public, instance.public,
        "the statement is of the children's claims, in no order of the children"
    );
}

/// What a node states: its children's claims of each scheme, in order, each once, whatever claims the children
/// share. Its proof verifies on them, and on no other list.
#[test]
fn a_node_states_its_childrens_claims() {
    let node = Node::new(&[&XmssCircuit::kind()]);
    // Two leaves that share two of their signatures.
    let leaves = [leaf_of(0..3), leaf_of(1..5)];
    let children: Vec<ChildProof> = leaves.iter().map(Leaf::child).collect();
    let instance = node.instance(&children);
    if let Err(errors) = check(&instance.circuit, &instance.witness, &instance.public) {
        panic!("shared claims: {}", report(&errors));
    }
    let stated = &instance.claims[0];
    assert_eq!(stated.len(), 5, "five signers, two of them twice");
    let (proof, _) = prove_kind(
        node.kind.iv(),
        &instance.params,
        &instance.circuit,
        &instance.witness,
        &instance.public,
        1,
    )
    .expect("the node proves");
    let deferred = (&instance.deferred.0[..], instance.deferred.1);
    node.verify([stated, &[]], None, deferred, &proof)
        .expect("the node verifies on its claims");
    let another = (deferred.0, deferred.1 + verifier::E::ONE);
    assert!(
        node.verify([stated, &[]], None, another, &proof).is_err(),
        "another value of the table of kinds"
    );
    // A claim the table bears out, at another point than the proof states: the proof refuses it, not the table.
    let mut elsewhere = instance.deferred.0.clone();
    elsewhere[0] += verifier::E::ONE;
    let borne_out = (&elsewhere[..], node.table_at(&elsewhere));
    let refused = node
        .verify([stated, &[]], None, borne_out, &proof)
        .expect_err("a claim the proof does not state");
    assert!(
        !matches!(refused, verifier::VerifierError::CircuitShape),
        "the proof refuses a claim it does not state: {refused:?}"
    );
    let mut other = stated.clone();
    other[2][0] ^= 1;
    assert!(
        node.verify([&other, &[]], None, deferred, &proof).is_err(),
        "another claim"
    );
    assert!(
        node.verify([&stated[..4], &[]], None, deferred, &proof).is_err(),
        "a claim less"
    );
    let mut swapped = stated.clone();
    swapped.swap(0, 1);
    assert!(
        node.verify([&swapped, &[]], None, deferred, &proof).is_err(),
        "claims out of order"
    );
    let mut twice = stated.clone();
    twice.insert(1, stated[0]);
    assert!(
        node.verify([&twice, &[]], None, deferred, &proof).is_err(),
        "a claim twice"
    );
}

/// A tree under one key: the root is over a leaf and over a proof of its own kind, which is over two leaves, the
/// leaves at one rate and the node's proof at another. The root states every leaf's claims, each once.
#[test]
fn one_key_walks_a_tree() {
    let node = Node::new(&[&XmssCircuit::kind()]);
    let leaves = [leaf_of(0..2), leaf_of(1..4), leaf_of(3..5)];
    let below = node.instance(&[leaves[0].child(), leaves[1].child()]);
    if let Err(errors) = check(&below.circuit, &below.witness, &below.public) {
        panic!("the node below: {}", report(&errors));
    }
    let (below_proof, _) = prove_kind(
        node.kind.iv(),
        &below.params,
        &below.circuit,
        &below.witness,
        &below.public,
        1,
    )
    .expect("the node below proves");
    let inner = ChildProof {
        kind: &node.kind,
        iv: node.kind.iv(),
        public_input: below.public,
        proof: &below_proof,
        claims: [&below.claims[0], &below.claims[1]],
        deferred: Some((&below.deferred.0, below.deferred.1)),
        da: None,
    };
    let root = node.instance(&[inner, leaves[2].child()]);
    if let Err(errors) = check(&root.circuit, &root.witness, &root.public) {
        panic!("the root: {}", report(&errors));
    }
    assert_eq!(root.claims[0].len(), 5, "five signers, two of them under two leaves");
    // What binds the child of the node's kind, the root's first: the IV the root states, the IV its transcript
    // starts from, the claim its statement leads with, and what the batch of the claims on the table of kinds reads
    // and sums. And, in the statement's row, the batch's sumcheck and the claim the root states.
    let prefixes = [
        (
            "node child",
            &[
                "node's iv",
                "iv",
                "carried value",
                "carried 0",
                "kinds column 0",
                "kinds column 6",
                "kinds point 0",
                "node point 0",
                "batch digest before",
                "mu power",
                "batch target",
                "batch weight",
                "batch table eq 1",
                "batch carried eq 1",
                "batch columns",
            ][..],
        ),
        (
            "node statement",
            &[
                "value",
                "batch digest",
                "batch state",
                "batch low 0",
                "batch high 3",
                "batch claim 5",
            ][..],
        ),
    ];
    for (name, prefixes) in prefixes {
        let table = (root.circuit.tables.iter())
            .position(|table| table.name == name)
            .expect("the table");
        for prefix in prefixes {
            let column = (root.circuit.tables[table].names.iter())
                .position(|name| name.starts_with(prefix))
                .expect("a column of the name");
            let mut bad = root.witness.clone();
            bad.tables[table].columns[column][0] ^= 1 << 7;
            assert!(
                check(&root.circuit, &bad, &root.public).is_err(),
                "{name}: {prefix} is free"
            );
        }
    }
    let (proof, _) = prove_kind(
        node.kind.iv(),
        &root.params,
        &root.circuit,
        &root.witness,
        &root.public,
        1,
    )
    .expect("the root proves");
    node.verify(
        [&root.claims[0], &[]],
        None,
        (&root.deferred.0, root.deferred.1),
        &proof,
    )
    .expect("the root verifies on the tree's claims");
    // A level more: a node over the root's proof, whose claim on the table of kinds is itself a batch.
    let child = ChildProof {
        kind: &node.kind,
        iv: node.kind.iv(),
        public_input: root.public,
        proof: &proof,
        claims: [&root.claims[0], &root.claims[1]],
        deferred: Some((&root.deferred.0, root.deferred.1)),
        da: None,
    };
    let above = node.instance(&[child, child]);
    if let Err(errors) = check(&above.circuit, &above.witness, &above.public) {
        panic!("the node above the root: {}", report(&errors));
    }
    let (proof, _) = prove_kind(
        node.kind.iv(),
        &above.params,
        &above.circuit,
        &above.witness,
        &above.public,
        1,
    )
    .expect("the node above the root proves");
    let deferred = (&above.deferred.0[..], above.deferred.1);
    node.verify([&above.claims[0], &[]], None, deferred, &proof)
        .expect("the node above the root verifies on the tree's claims");
    let mut elsewhere = above.deferred.0.clone();
    elsewhere[2] += verifier::E::ONE;
    assert!(
        node.verify([&above.claims[0], &[]], None, (&elsewhere, deferred.1), &proof)
            .is_err(),
        "the claim at another point"
    );
}

/// One node takes children at every rate the verifier admits, its own proofs among them.
#[test]
fn one_node_walks_children_at_every_rate() {
    let node = Node::new(&[&XmssCircuit::kind()]);
    let leaves: Vec<Leaf> = (1..=4).map(|log_inv_rate| leaf_at(0..2, log_inv_rate)).collect();
    let children: Vec<ChildProof> = leaves.iter().map(Leaf::child).collect();
    let below = node.instance(&children);
    if let Err(errors) = check(&below.circuit, &below.witness, &below.public) {
        panic!("leaves at four rates: {}", report(&errors));
    }
    // The node's own proof, at each rate.
    for log_inv_rate in 1..=4 {
        let (proof, _) = prove_kind(
            node.kind.iv(),
            &below.params,
            &below.circuit,
            &below.witness,
            &below.public,
            log_inv_rate,
        )
        .expect("the node proves");
        let deferred = (&below.deferred.0[..], below.deferred.1);
        node.verify([&below.claims[0], &[]], None, deferred, &proof)
            .expect("the node verifies on its claims");
        let child = ChildProof {
            kind: &node.kind,
            iv: node.kind.iv(),
            public_input: below.public,
            proof: &proof,
            claims: [&below.claims[0], &below.claims[1]],
            deferred: Some(deferred),
            da: None,
        };
        let above = node.instance(&[child]);
        if let Err(errors) = check(&above.circuit, &above.witness, &above.public) {
            panic!("a node's proof at rate 1/{}: {}", 1 << log_inv_rate, report(&errors));
        }
    }
}

/// A node's proof over a leaf, and what a node above needs of it.
fn node_over_a_leaf(node: &Node) -> (lean_circuit::node::NodeInstance, Vec<u8>) {
    let leaf = leaf(2);
    let below = node.instance(&[leaf.child()]);
    let (proof, _) = prove_kind(
        node.kind.iv(),
        &below.params,
        &below.circuit,
        &below.witness,
        &below.public,
        1,
    )
    .expect("the node proves");
    (below, proof)
}

/// A child of the node's kind comes with the claim it states on its table of kinds: without, it is refused.
#[test]
fn a_child_of_the_nodes_kind_brings_its_claim() {
    let node = Node::new(&[&XmssCircuit::kind()]);
    let (below, proof) = node_over_a_leaf(&node);
    let child = ChildProof {
        kind: &node.kind,
        iv: node.kind.iv(),
        public_input: below.public,
        proof: &proof,
        claims: [&below.claims[0], &below.claims[1]],
        deferred: None,
        da: None,
    };
    assert!(!node.takes(&child));
    assert_eq!(node.try_instance_stating(&[child], None, None).err(), Some(0));
}

/// The claim a child of the node's kind comes with is the one its public input leads with, and holds of the
/// table: a child with another is refused, and so is a child that states of the table what it has not.
#[test]
fn a_child_of_the_nodes_kind_brings_the_claim_it_states() {
    let node = Node::new(&[&XmssCircuit::kind()]);
    let (below, proof) = node_over_a_leaf(&node);
    let child = ChildProof {
        kind: &node.kind,
        iv: node.kind.iv(),
        public_input: below.public,
        proof: &proof,
        claims: [&below.claims[0], &below.claims[1]],
        deferred: Some((&below.deferred.0, below.deferred.1 + verifier::E::ONE)),
        da: None,
    };
    assert!(!node.takes(&child));
    assert_eq!(node.try_instance_stating(&[child], None, None).err(), Some(0));
    // A child given with a claim the table does not bear out, and with the public input that claim gives: it is
    // refused for the claim, before its proof is looked at. No node above could batch such a claim.
    let honest = ChildProof {
        deferred: Some((&below.deferred.0, below.deferred.1)),
        ..child
    };
    assert!(node.takes(&honest));
    let wrong = below.deferred.1 + verifier::E::ONE;
    let stated = node.public_input([&below.claims[0], &below.claims[1]], None, (&below.deferred.0, wrong));
    let lying = ChildProof {
        public_input: stated,
        deferred: Some((&below.deferred.0, wrong)),
        ..child
    };
    assert!(!node.takes(&lying), "a claim the table does not bear out");
    assert_eq!(node.try_instance_stating(&[honest, lying], None, None).err(), Some(1));
}

/// The claims a child comes with are the ones its public input is of: with others it is refused.
#[test]
fn a_child_brings_the_claims_it_states() {
    let node = Node::new(&[&XmssCircuit::kind()]);
    let leaf = leaf(2);
    let mut claims = leaf.claims.clone();
    claims[1][3] ^= 1;
    let child = ChildProof {
        claims: [&claims, &[]],
        ..leaf.child()
    };
    assert!(node.takes(&leaf.child()) && !node.takes(&child));
    assert_eq!(
        node.try_instance_stating(&[leaf.child(), child], None, None).err(),
        Some(1)
    );
}

/// A kind with a registered column is none a node takes: no program checks such a column's values.
#[test]
#[should_panic(expected = "a kind with a registered column")]
fn a_kind_with_a_registered_column_is_refused() {
    use verifier::circuit::{ColumnKind, Recipe, Structure};
    let mut kind = XmssCircuit::kind();
    let mut constants = Recipe::constant(verifier::K(0));
    constants.registered = Structure::registered(vec![1]).registered;
    let table = &mut kind.tables[0];
    table.columns.push(ColumnKind::Structure(constants));
    table.names.push("constants".into());
    table.padding.push(verifier::K(0));
    Node::new(&[&kind]);
}

/// The walk of the stacked columns' weights ends on a run's end: a last row that left its run open would return a
/// weight without the run's later claims.
#[test]
fn the_column_weights_walk_ends_its_last_run() {
    let node = Node::new(&[&XmssCircuit::kind()]);
    let leaf = leaf(3);
    let instance = node.instance(&[leaf.child()]);
    let tables = &instance.circuit.tables;
    let table = (tables.iter().position(|table| table.name == "node column weights")).expect("the table");
    let column = |name: &str| (tables[table].names.iter().position(|column| column == name)).expect("the column");
    let last = tables[table].rows as usize - 1;
    let mut bad = instance.witness.clone();
    let cells = &mut bad.tables[table].columns;
    assert_eq!(cells[column("ends")][last], 1, "the honest walk's last row ends a run");
    cells[column("ends")][last] = 0;
    // What a row that ends no run leaves of the total: the total before it.
    for limb in 0..2 {
        cells[column(&format!("total'.{limb}"))][last] = cells[column(&format!("total.{limb}"))][last];
    }
    let errors = check(&instance.circuit, &bad, &instance.public).expect_err("a walk that ends inside a run");
    assert!(
        (errors.iter()).any(|error| error.to_string().contains("node column weights: constraint")),
        "the walk's own table refuses: {}",
        report(&errors)
    );
}

/// A read under a count of zero takes and puts back one tuple: the bus cannot tell it from no read, and the row
/// would hold what it likes. The count's inverse is what refuses it.
#[test]
fn a_read_under_no_count_fails() {
    let node = Node::new(&[&XmssCircuit::kind()]);
    let leaf = leaf(3);
    let instance = node.instance(&[leaf.child()]);
    let tables = &instance.circuit.tables;
    let table = |name: &str| (tables.iter().position(|table| table.name == name)).expect("the table");
    let column =
        |table: usize, name: &str| (tables[table].names.iter().position(|column| column == name)).expect("the column");
    let (child, kinds) = (table("node child"), table("node kinds"));
    // The child's row reads the second entry of its kind's header, the leaf's kind being the node's second: the
    // entry's row is the one of that identifier.
    let verifier::circuit::ColumnKind::Structure(ids) = &node.kind.tables[kinds].columns[column(kinds, "id")] else {
        panic!("the identifiers' column");
    };
    let ids = ids.registered.as_ref().expect("registered identifiers").values();
    let entry = (ids.iter().position(|&id| id == gpow((2 << 44) + 1).0)).expect("the header's entry");
    let reads = column(child, "header reads_1");
    let inverse = column(child, &format!("inverse of column {reads}"));
    let taken_back = column(kinds, "reads");
    assert_eq!(
        (
            instance.witness.tables[child].columns[reads][0],
            instance.witness.tables[kinds].columns[taken_back][entry]
        ),
        (1, gpow(1).0),
        "one reader of the entry, under the first count"
    );
    // No count, and the entry's row takes its tuple back as it put it: every tuple still has its match.
    let mut bad = instance.witness.clone();
    bad.tables[child].columns[reads][0] = 0;
    bad.tables[child].columns[inverse][0] = 0;
    bad.tables[kinds].columns[taken_back][entry] = 1;
    let errors = check(&instance.circuit, &bad, &instance.public).expect_err("a read under no count");
    let errors = report(&errors);
    assert!(
        errors.contains("node child: constraint") && !errors.contains("pushed"),
        "the count's inverse refuses, and nothing else: {errors}"
    );
}

/// What the tables check: a changed value in a row of each fails the circuit.
#[test]
fn a_changed_row_fails() {
    let node = Node::new(&[&XmssCircuit::kind()]);
    let leaf = leaf(3);
    let instance = node.instance(&[leaf.child()]);
    check(&instance.circuit, &instance.witness, &instance.public).expect("the honest witness");
    for (t, table) in instance.circuit.tables.iter().enumerate() {
        if t == instance.circuit.keccak.table {
            continue;
        }
        let columns = &instance.witness.tables[t].columns;
        let rows = columns.iter().map(Vec::len).max().unwrap_or(0);
        // Every committed column, at a row in the middle of the table. A program's step whose product is zero at
        // this child's point reads no constant, so a constant is changed on the rows after until one reads it.
        for (c, column) in columns.iter().enumerate() {
            if column.is_empty() {
                continue;
            }
            let constant = table.name.ends_with("program") && ["to sum", "to leaf"].contains(&&*table.names[c]);
            let tries = if constant { 16.min(rows - rows / 2) } else { 1 };
            let caught = (0..tries).any(|after| {
                let mut bad = instance.witness.clone();
                bad.tables[t].columns[c][rows / 2 + after] ^= 1 << 5;
                check(&instance.circuit, &bad, &instance.public).is_err()
            });
            assert!(caught, "table {} column {} ({}) is free", table.name, c, table.names[c]);
        }
    }
}

/// The cost of a node over a leaf of the benchmark's size: rows, committed cells and calls, printed.
/// `cargo test --release -p lean_circuit node_cost -- --ignored --nocapture`
#[test]
#[ignore = "a measurement, not a check"]
fn node_cost() {
    let node = Node::new(&[&XmssCircuit::kind()]);
    let iv = node.kind.iv();
    for n in [100, 1300] {
        let leaf = leaf(n);
        let instance = node.instance(&[leaf.child()]);
        check(&instance.circuit, &instance.witness, &instance.public).expect("the honest witness");
        println!(
            "leaf of {n} signatures: stack 2^{}, bus depth {}",
            leaf.stack_log, leaf.bus_depth
        );
        let mut total = 0;
        for (t, table) in instance.circuit.tables.iter().enumerate() {
            let committed = instance.witness.tables[t]
                .columns
                .iter()
                .filter(|c| !c.is_empty())
                .count();
            let flushes = table.flushes.len();
            println!(
                "  {:<18} rows {:>6}  committed {:>4}  cells {:>8}  flushes {:>3}  constraints {:>4}",
                table.name,
                table.rows,
                committed,
                table.rows as usize * committed,
                flushes,
                table.constraints.len()
            );
            total += table.rows as usize * committed;
        }
        println!(
            "  committed cells {total}, Keccak calls {}",
            instance.witness.keccak.len()
        );
        // What a parent that verifies this proof evaluates: every column's value, and every constraint's and flush
        // coordinate's terms on them.
        if n == 1300 {
            use std::collections::BTreeSet;
            use verifier::circuit::Monomial;
            let (mut columns, mut constraints, mut terms, mut products, mut pairs, mut flush_terms) =
                (0, 0, 0, 0, 0, 0);
            for table in &instance.circuit.tables {
                let mut distinct = BTreeSet::new();
                let mut own = (0, 0);
                for constraint in &table.constraints {
                    for (monomial, _) in constraint.terms() {
                        own.0 += 1;
                        if let Monomial::Quadratic(a, b) = *monomial {
                            own.1 += 1;
                            distinct.insert((a.min(b), a.max(b)));
                        }
                    }
                }
                let in_flushes: usize = (table.flushes.iter())
                    .flat_map(|flush| &flush.coords)
                    .map(|coord| coord.terms().len())
                    .sum();
                println!(
                    "  {:<28} columns {:>4}  constraints {:>4}  terms {:>6}  products {:>6}  distinct {:>6}  flush terms {:>5}",
                    table.name,
                    table.columns.len(),
                    table.constraints.len(),
                    own.0,
                    own.1,
                    distinct.len(),
                    in_flushes
                );
                columns += table.columns.len();
                constraints += table.constraints.len();
                terms += own.0;
                products += own.1;
                pairs += distinct.len();
                flush_terms += in_flushes;
            }
            println!(
                "  the kind: {columns} columns, {constraints} constraints of {terms} terms, {products} of them products of {pairs} distinct pairs; {flush_terms} terms in flushes"
            );
        }
        let started = std::time::Instant::now();
        let (proof, stats) = prove_kind(
            iv,
            &instance.params,
            &instance.circuit,
            &instance.witness,
            &instance.public,
            1,
        )
        .expect("the node proves");
        println!(
            "  proof {} bytes in {:.3} s, stack 2^{}, bus leaves {}",
            proof.len(),
            started.elapsed().as_secs_f64(),
            stats.stack_log,
            stats.bus_leaves
        );
    }
}

/// The cost of a node over a proof of its own kind: the child is the node's proof over a
/// leaf of the benchmark's size, under the same key.
/// `cargo test --release -p lean_circuit node_over_node_cost -- --ignored --nocapture`
#[test]
#[ignore = "a measurement, not a check"]
fn node_over_node_cost() {
    let node = Node::new(&[&XmssCircuit::kind()]);
    let leaf = leaf(1300);
    let first = node.instance(&[leaf.child()]);
    let (proof, _) = prove_kind(
        node.kind.iv(),
        &first.params,
        &first.circuit,
        &first.witness,
        &first.public,
        1,
    )
    .expect("the node proves");
    let layout = CircuitLayout::new(&first.circuit).expect("a node's layout");
    println!(
        "child: a node's proof over a leaf of 1300 signatures, {} bytes, stack 2^{}, bus depth {}",
        proof.len(),
        layout.stack_log,
        bus_depth(&first.circuit)
    );
    // What each of the child's tables asks of the node above: a row of a program a term of a constraint, and a
    // row a term of a flush's coordinates.
    for table in &first.circuit.tables {
        let terms = |exprs: &mut dyn Iterator<Item = &verifier::circuit::Expr>| -> usize {
            exprs.map(|expr| expr.terms().len()).sum()
        };
        println!(
            "  child's {:<28} columns {:>4}  constraints {:>4} of {:>5} terms  flushes {:>3} of {:>5} terms",
            table.name,
            table.width(),
            table.constraints.len(),
            terms(&mut table.constraints.iter()),
            table.flushes.len(),
            terms(&mut table.flushes.iter().flat_map(|flush| flush.coords.iter()))
        );
    }
    for (name, circuit) in [("child", &first.circuit), ("a leaf", &leaf.circuit)] {
        println!(
            "{name}: {} tables, {} columns, {} constraints of {} terms",
            circuit.tables.len(),
            circuit.tables.iter().map(|table| table.width()).sum::<usize>(),
            circuit
                .tables
                .iter()
                .map(|table| table.constraints.len())
                .sum::<usize>(),
            (circuit.tables.iter().flat_map(|table| &table.constraints))
                .map(|constraint| constraint.terms().len())
                .sum::<usize>()
        );
    }
    let child = ChildProof {
        kind: &node.kind,
        iv: node.kind.iv(),
        public_input: first.public,
        proof: &proof,
        claims: [&first.claims[0], &first.claims[1]],
        deferred: Some((&first.deferred.0, first.deferred.1)),
        da: None,
    };
    let instance = node.instance(&[child]);
    check(&instance.circuit, &instance.witness, &instance.public).expect("the honest witness");
    let mut total = 0;
    for (t, table) in instance.circuit.tables.iter().enumerate() {
        let committed = instance.witness.tables[t]
            .columns
            .iter()
            .filter(|c| !c.is_empty())
            .count();
        println!(
            "  {:<28} rows {:>6}  committed {:>4}  cells {:>8}",
            table.name,
            table.rows,
            committed,
            table.rows as usize * committed
        );
        total += table.rows as usize * committed;
    }
    println!(
        "  committed cells {total}, Keccak calls {}",
        instance.witness.keccak.len()
    );
    let started = std::time::Instant::now();
    let (proof, stats) = prove_kind(
        node.kind.iv(),
        &instance.params,
        &instance.circuit,
        &instance.witness,
        &instance.public,
        1,
    )
    .expect("the node proves");
    println!(
        "  proof {} bytes in {:.3} s, stack 2^{}, bus leaves {}",
        proof.len(),
        started.elapsed().as_secs_f64(),
        stats.stack_log,
        stats.bus_leaves
    );
}

/// What a parent pays for a child's structure columns and padding rows: the columns, their separable terms and the
/// factors that are not one, and the flushes by their gate, printed for a leaf and for a node.
/// `cargo test --release -p lean_circuit structure_cost -- --ignored --nocapture`
#[test]
#[ignore = "a measurement, not a check"]
fn structure_cost() {
    use verifier::K;
    use verifier::circuit::Column;
    fn report(name: &str, circuit: &Circuit) {
        println!("{name}:");
        let mut sum = [0usize; 6];
        for table in &circuit.tables {
            let (mut columns, mut terms, mut factors) = (0, 0, 0);
            for column in &table.columns {
                if let Column::Structure(s) = column {
                    columns += 1;
                    terms += s.terms.len();
                    factors += (s.terms.iter())
                        .map(|t| {
                            (t.factors.iter().take(table.log_height))
                                .filter(|&&f| f != (K(1), K(1)))
                                .count()
                        })
                        .sum::<usize>();
                }
            }
            let is_structure = |c: usize| matches!(table.columns[c], Column::Structure(_));
            let (mut open, mut by_structure, mut by_committed) = (0, 0, 0);
            for flush in &table.flushes {
                match flush.gate {
                    None => open += 1,
                    Some(gate) if is_structure(gate) => by_structure += 1,
                    Some(_) => by_committed += 1,
                }
            }
            println!(
                "  {:<28} height {:>2}  structure columns {:>3}  terms {:>4}  factors {:>5}  flushes: no gate {:>3}, structure gate {:>2}, committed gate {:>3}",
                table.name, table.log_height, columns, terms, factors, open, by_structure, by_committed
            );
            for (slot, value) in sum
                .iter_mut()
                .zip([columns, terms, factors, open, by_structure, by_committed])
            {
                *slot += value;
            }
        }
        println!(
            "  in all: structure columns {}, terms {}, factors {}; flushes with no gate {}, a structure gate {}, a committed gate {}",
            sum[0], sum[1], sum[2], sum[3], sum[4], sum[5]
        );
    }
    let node = Node::new(&[&XmssCircuit::kind()]);
    let leaf = leaf(1300);
    report("leaf of 1300 signatures", &leaf.circuit);
    let instance = node.instance(&[leaf.child()]);
    report("node over that leaf", &instance.circuit);
}

/// One node over leaves of two kinds, a leanXMSS aggregation and a leanSPHINCS one: each child's row names its kind
/// among the node's, and reads that kind's data.
#[test]
fn one_node_walks_leaves_of_two_kinds() {
    use lean_circuit::programs::sphincs::SphincsCircuit;
    let sphincs = SphincsCircuit::new(1);
    let signers = aggregation::signers_cache::get_lean_sphincs_signers::<StableProver>(1)[..1].to_vec();
    let (witness, public) = sphincs.witness(&signers);
    let sphincs_claims = SphincsCircuit::claims(&signers);
    let sphincs_iv = sphincs.kind.iv();
    let (sphincs_proof, _) =
        prove_kind(sphincs_iv, &[1], &sphincs.circuit, &witness, &public, 2).expect("the leaf proves");
    let xmss = leaf(3);
    let node = Node::new(&[&xmss.kind, &sphincs.kind]);
    let children = [
        xmss.child(),
        ChildProof {
            kind: &sphincs.kind,
            iv: sphincs_iv,
            public_input: public,
            proof: &sphincs_proof,
            claims: [&[], &sphincs_claims],
            deferred: None,
            da: None,
        },
    ];
    let instance = node.instance(&children);
    if let Err(errors) = check(&instance.circuit, &instance.witness, &instance.public) {
        panic!("two kinds: {}", report(&errors));
    }
    let iv = node.kind.iv();
    let (proof, _) = prove_kind(
        iv,
        &instance.params,
        &instance.circuit,
        &instance.witness,
        &instance.public,
        1,
    )
    .expect("the node proves");
    assert_eq!(
        verify_kind(&node.kind, iv, &instance.public, &proof).expect("the node verifies"),
        instance.params
    );
}

/// One node's key holds the three protocol circuits' kinds beside its own.
#[test]
fn a_node_takes_the_three_leaf_kinds() {
    use lean_circuit::programs::da::DaCircuit;
    use lean_circuit::programs::sphincs::SphincsCircuit;
    let node = Node::new(&[&XmssCircuit::kind(), &SphincsCircuit::kind(), &DaCircuit::kind()]);
    let again = Node::new(&[&XmssCircuit::kind(), &SphincsCircuit::kind(), &DaCircuit::kind()]);
    assert_eq!(node.kind.iv(), again.kind.iv(), "the key is the kinds'");
}

/// A leanDA leaf of `n` random blobs at rate 1/4: its proof under the kind's key, and what a node needs of it.
struct DaLeaf {
    kind: CircuitKind,
    iv: verifier::Digest,
    public: [u8; 32],
    proof: Vec<u8>,
    commitment: [u8; 32],
}

fn da_leaf(n: usize, seed: u64) -> DaLeaf {
    use lean_circuit::programs::da::DaCircuit;
    use rand::{Rng, SeedableRng, rngs::StdRng};
    let mut rng = StdRng::seed_from_u64(seed);
    let symbols: Vec<u128> = (0..n * lean_da::BLOB_SYMBOLS).map(|_| rng.random()).collect();
    let blobs: Vec<lean_da::Blob> = symbols.as_chunks().0.to_vec();
    let da = DaCircuit::new(n);
    let (witness, public) = da.witness(&blobs);
    let iv = da.kind.iv();
    let (proof, _) = prove_kind(iv, &da.params(), &da.circuit, &witness, &public, 2).expect("the leaf proves");
    DaLeaf {
        kind: da.kind.clone(),
        iv,
        public,
        proof,
        commitment: lean_da::BlobMatrix::build(&blobs).expect("a matrix").commitment(),
    }
}

impl DaLeaf {
    fn child(&self) -> ChildProof<'_> {
        ChildProof {
            kind: &self.kind,
            iv: self.iv,
            public_input: self.public,
            proof: &self.proof,
            claims: [&[], &[]],
            deferred: None,
            da: Some(self.commitment),
        }
    }
}

/// The node of the three protocol circuits and itself.
fn node_of_all() -> Node {
    use lean_circuit::programs::da::DaCircuit;
    use lean_circuit::programs::sphincs::SphincsCircuit;
    Node::new(&[&XmssCircuit::kind(), &SphincsCircuit::kind(), &DaCircuit::kind()])
}

/// One node over a leaf of each protocol circuit: it states the signatures' claims and the matrix's commitment,
/// and its proof verifies on those and on no other commitment.
#[test]
fn one_node_walks_the_three_protocol_circuits() {
    use lean_circuit::programs::sphincs::SphincsCircuit;
    let sphincs = SphincsCircuit::new(1);
    let signers = aggregation::signers_cache::get_lean_sphincs_signers::<StableProver>(1)[..1].to_vec();
    let (witness, public) = sphincs.witness(&signers);
    let sphincs_claims = SphincsCircuit::claims(&signers);
    let sphincs_iv = sphincs.kind.iv();
    let (sphincs_proof, _) =
        prove_kind(sphincs_iv, &[1], &sphincs.circuit, &witness, &public, 2).expect("the leaf proves");
    let xmss = leaf(3);
    let node = node_of_all();
    let iv = node.kind.iv();
    for blobs in [1, lean_da::DA_MAX_ROWS] {
        let da = da_leaf(blobs, 11);
        let children = [
            xmss.child(),
            da.child(),
            ChildProof {
                kind: &sphincs.kind,
                iv: sphincs_iv,
                public_input: public,
                proof: &sphincs_proof,
                claims: [&[], &sphincs_claims],
                deferred: None,
                da: None,
            },
        ];
        let instance = node.instance(&children);
        if let Err(errors) = check(&instance.circuit, &instance.witness, &instance.public) {
            panic!("three kinds, {blobs} blobs: {}", report(&errors));
        }
        assert_eq!(instance.da, Some(da.commitment), "the matrix the node states");
        let (proof, _) = prove_kind(
            iv,
            &instance.params,
            &instance.circuit,
            &instance.witness,
            &instance.public,
            1,
        )
        .expect("the node proves");
        let claims = [&instance.claims[0][..], &instance.claims[1][..]];
        let deferred = (&instance.deferred.0[..], instance.deferred.1);
        node.verify(claims, instance.da, deferred, &proof)
            .expect("the node verifies on its claims and its matrix");
        assert!(node.verify(claims, None, deferred, &proof).is_err(), "no matrix");
        let mut other = da.commitment;
        other[0] ^= 1;
        assert!(
            node.verify(claims, Some(other), deferred, &proof).is_err(),
            "another matrix"
        );
    }
}

/// A node states the blobs of one child: the first's that has some, another's, or none. A node above states what
/// the node below does, and the root's verifier takes that commitment alone.
#[test]
fn a_node_states_one_childs_blobs() {
    let node = node_of_all();
    let iv = node.kind.iv();
    let leaves = [da_leaf(1, 21), da_leaf(2, 22)];
    let xmss = leaf(2);
    let children = [xmss.child(), leaves[0].child(), leaves[1].child()];
    let instances = [
        (node.instance(&children), Some(leaves[0].commitment)),
        (
            node.instance_stating(&children, None, Some(2)),
            Some(leaves[1].commitment),
        ),
        (node.instance_stating(&children, None, None), None),
    ];
    for (instance, stated) in &instances {
        assert_eq!(&instance.da, stated);
        if let Err(errors) = check(&instance.circuit, &instance.witness, &instance.public) {
            panic!("stating {stated:?}: {}", report(&errors));
        }
    }
    // Two rows hand their digests over where the statement takes one: nothing takes the second.
    let (first, _) = &instances[0];
    let child = (first.circuit.tables.iter())
        .position(|table| table.name == "node child")
        .expect("the child table");
    let pick = (first.circuit.tables[child].names.iter())
        .position(|name| name == "da pick")
        .expect("the pick");
    let mut bad = first.witness.clone();
    bad.tables[child].columns[pick][2] = 1;
    assert!(check(&first.circuit, &bad, &first.public).is_err(), "two picks");
    // The statement's digest is the picked row's.
    let statement = (first.circuit.tables.iter())
        .position(|table| table.name == "node statement")
        .expect("the statement");
    let column = |name: &str| {
        (first.circuit.tables[statement].names.iter())
            .position(|column| column == name)
            .expect("the statement's column")
    };
    let (lane, has) = (column("da digest_0"), column("has da"));
    let mut bad = first.witness.clone();
    bad.tables[statement].columns[lane][0] ^= 1;
    assert!(check(&first.circuit, &bad, &first.public).is_err(), "another digest");
    // A statement that takes no digest states none: its lanes are zero.
    let mut bad = first.witness.clone();
    bad.tables[statement].columns[has][0] = 0;
    bad.tables[child].columns[pick][1] = 0;
    assert!(
        check(&first.circuit, &bad, &first.public).is_err(),
        "a digest not taken"
    );
    // A statement takes a digest only from a row that hands one over.
    let (none, _) = &instances[2];
    let mut bad = none.witness.clone();
    bad.tables[statement].columns[has][0] = 1;
    assert!(
        check(&none.circuit, &bad, &none.public).is_err(),
        "a digest no row hands over"
    );
    // The node that states no blobs: its proof verifies on none, and on no commitment.
    let (proof, _) =
        prove_kind(iv, &none.params, &none.circuit, &none.witness, &none.public, 1).expect("the node proves");
    let claims = [&none.claims[0][..], &none.claims[1][..]];
    let deferred = (&none.deferred.0[..], none.deferred.1);
    node.verify(claims, None, deferred, &proof)
        .expect("the node verifies on no matrix");
    assert!(
        node.verify(claims, Some(leaves[0].commitment), deferred, &proof)
            .is_err(),
        "a matrix the node does not state"
    );

    // The node above: a child of the node's kind brings the matrix it states.
    let (below, stated) = &instances[1];
    let (proof, _) =
        prove_kind(iv, &below.params, &below.circuit, &below.witness, &below.public, 1).expect("the node proves");
    let child = ChildProof {
        kind: &node.kind,
        iv,
        public_input: below.public,
        proof: &proof,
        claims: [&below.claims[0], &below.claims[1]],
        deferred: Some((&below.deferred.0, below.deferred.1)),
        da: below.da,
    };
    let above = node.instance(&[child]);
    if let Err(errors) = check(&above.circuit, &above.witness, &above.public) {
        panic!("a node over a node with a matrix: {}", report(&errors));
    }
    assert_eq!(&above.da, stated);
    let (top, _) =
        prove_kind(iv, &above.params, &above.circuit, &above.witness, &above.public, 1).expect("the node above proves");
    let claims = [&above.claims[0][..], &above.claims[1][..]];
    let deferred = (&above.deferred.0[..], above.deferred.1);
    node.verify(claims, above.da, deferred, &top)
        .expect("the root verifies on the matrix");
    assert!(
        node.verify(claims, Some(leaves[0].commitment), deferred, &top).is_err(),
        "the other child's matrix"
    );
}

/// A node states the claims it is asked to, of those its children state: fewer than all of them, the others taken
/// beside. Its proof verifies on those and not on all.
#[test]
fn a_node_states_fewer_claims_than_its_children() {
    let node = Node::new(&[&XmssCircuit::kind()]);
    let iv = node.kind.iv();
    let leaves = [leaf_of(0..4), leaf_of(2..7)];
    let children = [leaves[0].child(), leaves[1].child()];
    let all = node.instance(&children);
    assert_eq!(all.claims[0].len(), 7, "the union, each claim once");
    // A claim both children state, kept: one of the two is stated, the other taken beside.
    let shared = (leaves[0].claims.iter())
        .find(|claim| leaves[1].claims.contains(claim))
        .expect("the leaves share signers");
    let kept: Vec<[u64; 8]> = (all.claims[0].iter().enumerate())
        .filter(|(i, claim)| i % 2 == 0 || *claim == shared)
        .map(|(_, claim)| *claim)
        .collect();
    assert!(kept.contains(shared) && kept.len() < 7);
    for asked in [&kept[..], &[]] {
        let narrowed = node.instance_stating(&children, Some([asked, &[]]), None);
        if let Err(errors) = check(&narrowed.circuit, &narrowed.witness, &narrowed.public) {
            panic!("{} claims of 7: {}", asked.len(), report(&errors));
        }
        assert_eq!(narrowed.claims[0], asked);
        let (proof, _) = prove_kind(
            iv,
            &narrowed.params,
            &narrowed.circuit,
            &narrowed.witness,
            &narrowed.public,
            1,
        )
        .expect("the node proves");
        let deferred = (&narrowed.deferred.0[..], narrowed.deferred.1);
        node.verify([asked, &[]], None, deferred, &proof)
            .expect("the node verifies on the claims it states");
        assert!(
            node.verify([&all.claims[0], &[]], None, deferred, &proof).is_err(),
            "the claims it does not state"
        );
    }
}

/// A node is not asked for a claim none of its children states.
#[test]
#[should_panic(expected = "a list of claims the children state")]
fn a_node_states_no_claim_its_children_do_not() {
    let node = Node::new(&[&XmssCircuit::kind()]);
    let leaves = [leaf_of(0..2), leaf_of(5..6)];
    let foreign = leaves[1].claims[0];
    let mut asked = leaves[0].claims.clone();
    asked.push(foreign);
    asked.sort_unstable_by_key(|claim| claim.map(u64::to_le_bytes));
    node.instance_stating(&[leaves[0].child()], Some([&asked, &[]]), None);
}

/// A node is not asked for the blobs of a child that has none.
#[test]
#[should_panic(expected = "a child that states a DA commitment")]
fn a_node_states_no_blobs_its_child_has_not() {
    let node = Node::new(&[&XmssCircuit::kind()]);
    let leaf = leaf(2);
    node.instance_stating(&[leaf.child()], None, Some(0));
}

/// The lists a node is asked to state are in order, each claim once: a claim twice is refused even where two
/// children state it.
#[test]
#[should_panic(expected = "a list in order, each claim once")]
fn a_node_states_no_claim_twice() {
    let node = Node::new(&[&XmssCircuit::kind()]);
    let leaf = leaf(2);
    let twice = [leaf.claims[0], leaf.claims[0]];
    node.instance_stating(&[leaf.child(), leaf.child()], Some([&twice, &[]]), None);
}

/// Fewer claims and one child's blobs at once, of both schemes, and again a level up: a node over the three
/// protocol circuits states some of the leanXMSS claims, none of the leanSPHINCS ones and the matrix; a node over
/// that node states fewer still and no matrix.
#[test]
fn a_node_states_fewer_claims_and_blobs_up_a_tree() {
    use lean_circuit::programs::sphincs::SphincsCircuit;
    let sphincs = SphincsCircuit::new(1);
    let signers = aggregation::signers_cache::get_lean_sphincs_signers::<StableProver>(1)[..1].to_vec();
    let (witness, public) = sphincs.witness(&signers);
    let sphincs_claims = SphincsCircuit::claims(&signers);
    let sphincs_iv = sphincs.kind.iv();
    let (sphincs_proof, _) =
        prove_kind(sphincs_iv, &[1], &sphincs.circuit, &witness, &public, 2).expect("the leaf proves");
    let (xmss, da) = (leaf(4), da_leaf(1, 31));
    let node = node_of_all();
    let iv = node.kind.iv();
    let children = [
        xmss.child(),
        ChildProof {
            kind: &sphincs.kind,
            iv: sphincs_iv,
            public_input: public,
            proof: &sphincs_proof,
            claims: [&[], &sphincs_claims],
            deferred: None,
            da: None,
        },
        da.child(),
    ];
    let mut ordered = xmss.claims.clone();
    ordered.sort_unstable_by_key(|claim| claim.map(u64::to_le_bytes));
    let below = node.instance_stating(&children, Some([&ordered[1..], &[]]), Some(2));
    if let Err(errors) = check(&below.circuit, &below.witness, &below.public) {
        panic!("fewer claims and a matrix: {}", report(&errors));
    }
    assert_eq!((below.claims[0].len(), below.claims[1].len()), (3, 0));
    assert_eq!(below.da, Some(da.commitment));
    let (proof, _) =
        prove_kind(iv, &below.params, &below.circuit, &below.witness, &below.public, 1).expect("the node proves");
    let child = ChildProof {
        kind: &node.kind,
        iv,
        public_input: below.public,
        proof: &proof,
        claims: [&below.claims[0], &below.claims[1]],
        deferred: Some((&below.deferred.0, below.deferred.1)),
        da: below.da,
    };
    let above = node.instance_stating(&[child], Some([&ordered[2..], &[]]), None);
    if let Err(errors) = check(&above.circuit, &above.witness, &above.public) {
        panic!("fewer claims and no matrix, a level up: {}", report(&errors));
    }
    let (top, _) =
        prove_kind(iv, &above.params, &above.circuit, &above.witness, &above.public, 1).expect("the node above proves");
    let deferred = (&above.deferred.0[..], above.deferred.1);
    node.verify([&ordered[2..], &[]], None, deferred, &top)
        .expect("the root verifies on what it states");
    assert!(
        node.verify([&ordered[1..], &[]], None, deferred, &top).is_err(),
        "a claim the root dropped"
    );
    assert!(
        node.verify([&ordered[2..], &[]], Some(da.commitment), deferred, &top)
            .is_err(),
        "the matrix the root dropped"
    );
}

/// Where a node's verifier spends its time, printed: the table of kinds' value at a point, the kind's instance at
/// the proof's parameters, and the proof's verification whole.
/// `cargo test --release -p lean_circuit node_verify_cost -- --ignored --nocapture`
#[test]
#[ignore = "a measurement, not a check"]
fn node_verify_cost() {
    let node = node_of_all();
    let iv = node.kind.iv();
    let leaf = leaf(1300);
    let instance = node.instance(&[leaf.child()]);
    let (proof, _) = prove_kind(
        iv,
        &instance.params,
        &instance.circuit,
        &instance.witness,
        &instance.public,
        1,
    )
    .expect("the node proves");
    let claims = [&instance.claims[0][..], &instance.claims[1][..]];
    let deferred = (&instance.deferred.0[..], instance.deferred.1);
    let timed = |what: &str, run: &dyn Fn()| {
        let passes = 20;
        let started = std::time::Instant::now();
        for _ in 0..passes {
            run();
        }
        println!(
            "{what}: {:.2} ms",
            started.elapsed().as_secs_f64() * 1000.0 / f64::from(passes)
        );
    };
    timed("the node's verifier, whole", &|| {
        node.verify(claims, None, deferred, &proof).expect("verifies");
    });
    timed("the table of kinds at the deferred point", &|| {
        std::hint::black_box(node.table_at(deferred.0));
    });
    timed("the kind's instance at the parameters", &|| {
        std::hint::black_box(node.kind.instantiate(&instance.params).expect("an instance"));
    });
    timed("the proof under the kind's key", &|| {
        verify_kind(&node.kind, iv, &instance.public, &proof).expect("verifies");
    });
    timed("the public input from the claims", &|| {
        std::hint::black_box(node.public_input(claims, None, deferred));
    });
    println!(
        "the proof: {} bytes; the table of kinds: {} variables",
        proof.len(),
        deferred.0.len()
    );
}
