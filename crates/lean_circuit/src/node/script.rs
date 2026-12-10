//! The script of a child's proof past its bus's GKR: what each phase reads, by the child's shape.
//!
//! The witness walks a proof by it. What it holds of the child's kind the node's rows read among the node's kinds,
//! and what it holds of the child's shape they derive from the proof's parameters; a WHIR level's query count, word
//! count and domain are free values of the level's row.

use keccak256::STATE_LANES;
use verifier::circuit::{Circuit, CircuitLayout, Column};
use verifier::keccak::LANE_BITS;

/// What a WHIR level reads, in the segments the node's level row walks.
#[derive(Clone, Debug, Default)]
pub struct LevelScript {
    /// The folds: each four scalars, then a challenge under the fold grind, then a challenge.
    pub rounds: usize,
    /// The variables the folds leave.
    pub mu: usize,
    /// On the last level, the coefficients of the final polynomial.
    pub poly: usize,
    /// Whether the next level's root follows: on every level but the last.
    pub root: bool,
    /// The challenges the queries are cut from, the first under the query grind.
    pub samples: usize,
    /// The log of the level's domain: the bits of a query, and the height of its Merkle tree.
    pub depth: usize,
    /// The queries.
    pub count: usize,
    /// The words of a leaf.
    pub leaf_words: usize,
}

/// The events of a circuit's proof after its bus's GKR, in order.
#[derive(Clone, Debug, Default)]
pub struct Script {
    /// The bits of the grind the table sumcheck's challenge is drawn under: none for no grind.
    pub xi_bits: u32,
    /// The rounds of the table sumcheck.
    pub table_rounds: usize,
    /// The tables' evaluations, a column each, and where the Keccak table's output lanes' start among them.
    pub evaluations: usize,
    pub outputs_at: usize,
    /// The bits of the grind the Keccak reduction's first challenge is under.
    pub first_bits: u32,
    /// The Keccak reduction's layers.
    pub keccak_layers: usize,
    /// The bits of the grind the ring switch's challenges and the batching challenge are under.
    pub ring_bits: u32,
    /// WHIR, level by level.
    pub levels: Vec<LevelScript>,
}

impl Script {
    /// The events after the GKR of a proof of `circuit` at rate `2^-log_inv_rate`, as the native verifier walks them
    /// (`verify_circuit_with_iv`, `verify_keccak`, `ring_switch`, `verify_whir`).
    ///
    /// # Panics
    ///
    /// If the circuit has no layout or the commitment no configuration: no proof of it verifies.
    pub fn after_gkr(circuit: &Circuit, layout: &CircuitLayout, log_inv_rate: usize) -> Self {
        // The table sumcheck, its challenge and its rounds of degree three, has its rows. Every column's evaluation
        // follows it.
        let constraints: usize = circuit.tables.iter().map(|t| t.constraints.len()).sum();
        let powers = constraints + verifier::N_BUS_TREES;
        let xi_bits = verifier::grinding_bits(powers as u128 - 1);
        let table_rounds = circuit.tables.iter().map(|t| t.log_height).max().unwrap_or(0);
        // The output lanes' evaluations, which the Keccak reduction's first claim reads, are apart from the others.
        let table = &circuit.tables[circuit.keccak.table];
        let first_output = (table.columns.iter())
            .position(|column| matches!(column, Column::KeccakOut(0)))
            .expect("a Keccak table's output lanes");
        for lane in 0..STATE_LANES {
            assert!(
                matches!(table.columns[first_output + lane], Column::KeccakOut(l) if l == lane),
                "the output lanes' columns in a row, by lane"
            );
        }
        let widths: Vec<usize> = circuit.tables.iter().map(|t| t.width()).collect();
        let before = widths[..circuit.keccak.table].iter().sum::<usize>() + first_output;
        let after = widths.iter().sum::<usize>() - before - STATE_LANES;
        assert!(
            before > 0 && after > 0,
            "evaluations on both sides of the output lanes'"
        );
        let (evaluations, outputs_at) = (before + STATE_LANES + after, before);

        // The Keccak reduction has its rows: the first claim's challenges and the scalar it adds are the child row's
        // to read, then a layer per round of a segment, then the two openings.
        let shape = layout.keccak.1;
        let segments = shape.segments();
        let first_bits = verifier::grinding_bits((1 + LANE_BITS) as u128);
        assert!(
            segments == 2 && shape.slot_bits() == 6,
            "two segments, a committed state between them"
        );
        assert_eq!(verifier::grinding_bits(2), 0, "a layer's last challenge takes no grind");
        // The ring switch's challenges under the batching grind, then the batching challenge: the child row's to read.
        let ring_bits = verifier::batch_grinding_bits(verifier::circuit::stacked_claims(layout));
        assert!(ring_bits > 0, "a batching grind");

        // WHIR, level by level.
        let config = verifier::derive_config(layout.stack_log, log_inv_rate).expect("a commitment's configuration");
        let last = config.folds.len() - 1;
        let mut folded = 0;
        let mut levels = Vec::with_capacity(last + 1);
        for (level, (&fold, &rate)) in config.folds.iter().zip(&config.log_inv_rates).enumerate() {
            let mut l = LevelScript {
                rounds: fold,
                ..LevelScript::default()
            };
            folded += fold;
            let mu = layout.stack_log - folded;
            l.mu = mu;
            l.depth = mu + rate;
            l.count = config.queries[level];
            l.samples = l.count.div_ceil(128 / l.depth);
            // Level 0 commits the witness in `K`, a word a lane; a deeper level a folded one in `E`, two words.
            l.leaf_words = if level == 0 { 1 << fold } else { 2 << fold };
            if level == last {
                l.poly = (1 << mu) + fold;
            } else {
                // The level's row reads the folded polynomial's high part, the out-of-domain value and `lambda`
                // itself, and the out-of-domain point has its rows.
                l.root = true;
            }
            levels.push(l);
        }
        Self {
            xi_bits,
            table_rounds,
            evaluations,
            outputs_at,
            first_bits,
            keccak_layers: shape.depth,
            ring_bits,
            levels,
        }
    }
}
