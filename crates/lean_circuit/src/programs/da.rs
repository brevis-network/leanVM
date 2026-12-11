//! LeanDA as a circuit: a blob matrix's commitment, its membership checks under the challenge the commitment
//! determines, and the statement that binds both.
//!
//! The blobs are encoded rows of `2^14` symbols of `E`, in cells of 128 symbols.
//! The commitment hashes the root of a Merkle tree over the cells' digests, a tree per blob under a tree over the blob
//! roots, with the blob count; a row belongs to the code iff `sum_i L(i) c_i = 0`, where
//! `L(i) = prod_(j < 13) (1 + z^(2^j) Vhat_j(x_i))`, `Vhat_j` the normalized subspace polynomials of the encoding's
//! domain and `z` the membership challenge.
//!
//! The circuits are one kind: its parameters are the number of blobs `n`, 1 to `DA_MAX_ROWS`, and the padding table's
//! rows `m`. The head ties the count the commitment hashes to `g^n`, by bits that keep it within 1 to `DA_MAX_ROWS`;
//! the roots the tree over them takes are the blobs' `n` and the padding's `m`, 33 in all, so `m` is `33 - n`.
//! The challenge is a value the prover gives. The statement carries `H(commitment | z)`, and the verifier derives `z`
//! from the commitment to rebuild it, so a proof under another challenge is a proof of another statement.
//!
//! Its tables:
//! - `cells`, eight rows a cell (the sponge gadget): the cell's 2 KiB hashed two Keccak blocks a row, and each row's
//!   symbols, 17 or the last row's 9, weighed by the weights it reads, their sum carried row to row along the blob,
//!   from 0 back to 0.
//! - `weights`, one row a position: `L(i)` as a running product of its 13 factors, each `1 + z^(2^j) Vhat_j(x_i)` with
//!   `Vhat_j(x_i)` a structure column, linear in the bits of `i`, and the powers of `z` cells every row holds; the row
//!   hands `L(i)` to each blob's read, a read under a count.
//! - `blob trees`, 128 rows a blob: the blob's inner nodes as a heap, node `k`'s children `2k` and `2k + 1`, and in
//!   the row no node takes the blob's root, handed to the tree above, and the ends of the blob's sum.
//! - `padding`, one row a blob the matrix lacks, and one more: the padding blob's root.
//! - `top`, one row per inner node of the tree over the 32 blob roots.
//! - `head`, one row: the root, the blob count's bits, the commitment `H(root | n)`, the challenge, which it sends
//!   down the weights' rows and takes back, the DA digest `H(commitment | z)`, and the padding's one root more than
//!   the matrix lacks.

use lean_da::{BLOB_SYMBOLS, Blob, BlobMatrix, CELL_SYMBOLS, CELLS_PER_ROW, CODEWORD_SYMBOLS, DA_MAX_ROWS};
use pcs::ntt::AdditiveNttF64;
use verifier::circuit::{
    CallOutput, Channels, Circuit, CircuitKind, Count, Direction, Expr, Recipe, Scalar, Structure, TableBuilder, gpow,
    keccak_call, keccak_component_kind, keccak_inputs, keccak_outputs,
};
use verifier::{E, K};

use super::common::{
    Part, Requests, SharedChannels, Statement, empty_list_digest, fill_lanes, lanes, one_block_expr, one_block_lanes,
    row_ids,
};
use super::fill::{Fragment, assemble};
use super::gadgets::{Sponge, SpongeShape};
use crate::witness::CircuitWitness;

/// `log2` of the codeword's symbols: the bits of a position.
const POSITION_BITS: usize = 14;
/// The factors of `L`: one per bit of a blob position.
const FACTORS: usize = 13;
/// Rows of a cell's sponge.
const CELL_ROWS: usize = 8;
/// Symbols a cell row weighs: its 34 lanes.
const ROW_SYMBOLS: usize = 17;
/// The row-index bits of the cells table below a blob's: a blob's 128 cells of eight rows.
const BLOB_ROW_BITS: usize = 10;
/// The row-index bits of the blob trees' table below a blob's: its 127 inner nodes, and a row for its root.
const TREE_BITS: usize = 7;
/// The parameters of the kind: the blobs, and the rows of the padding table.
const PARAMS: usize = 2;
/// The bits of a blob count less one.
const COUNT_BITS: usize = 5;

const _: () = assert!(CODEWORD_SYMBOLS == 1 << POSITION_BITS && BLOB_SYMBOLS == 1 << FACTORS);
const _: () = assert!(CELL_SYMBOLS == 128 && CELLS_PER_ROW == 128 && DA_MAX_ROWS == 1 << COUNT_BITS);
const _: () = assert!(CELL_ROWS * CELLS_PER_ROW == 1 << BLOB_ROW_BITS && CELLS_PER_ROW == 1 << TREE_BITS);

/// An exponent of `g` from a signed integer, modulo the order of `g`.
fn exponent(e: i128) -> u64 {
    e.rem_euclid(i128::from(u64::MAX)) as u64
}

/// `Vhat_j(beta_k)`, the factor's value on each basis point: zero below `j`, one at `j`, the NTT's twiddles above.
fn vhat_basis(ntt: &AdditiveNttF64, j: usize) -> Vec<(usize, u64)> {
    let mut terms = vec![(j, 1)];
    for k in j + 1..POSITION_BITS {
        terms.push((k, ntt.twiddle(FACTORS - j, 1 << (k - j - 1)).0));
    }
    terms
}

/// The lanes of `a * b` in `E = K[y] / (y^2 + x y + 1)`, as polynomials: `(a0 b0 + a1 b1, a0 b1 + a1 b0 + x a1 b1)`.
fn mul_lanes(a: &[Expr; 2], b: &[Expr; 2]) -> [Expr; 2] {
    let high = &a[1] * &b[1];
    [
        &a[0] * &b[0] + high.clone(),
        &a[0] * &b[1] + &a[1] * &b[0] + high * K(2),
    ]
}

/// The padding blob's root, as the lanes a tree's node hashes.
fn padding_root() -> [u64; 4] {
    lanes(&lean_da::root_of_padding_blob())
}

/// The columns of the cells table beyond the sponge's.
#[derive(Clone, Debug)]
struct CellColumns {
    weights: Vec<[Expr; 2]>,
    acc: [Expr; 2],
}

/// The columns of the weights table: the powers of the challenge, and for each factor past the first the running
/// product times the power, then the running product.
#[derive(Clone, Debug)]
struct WeightColumns {
    powers: Vec<[Expr; 2]>,
    scaled: Vec<[Expr; 2]>,
    products: Vec<[Expr; 2]>,
}

/// The columns of the head.
#[derive(Clone, Debug)]
struct HeadColumns {
    root: [Expr; 16],
    commitment: [Expr; 16],
    challenge: [Expr; 2],
    /// The bits of the blob count less one, the running products that tie them to `g^n`, and the carries of the
    /// count's own bits.
    bits: [Expr; COUNT_BITS],
    products: [Expr; COUNT_BITS - 1],
    carries: [Expr; COUNT_BITS - 1],
}

/// The leanDA circuit of a matrix of some blobs, and what its witness needs to fill it.
#[derive(Clone, Debug)]
pub struct DaCircuit {
    /// The circuit: the instance of the kind at this many blobs.
    pub circuit: Circuit,
    /// The kind, which reads neither the blobs' number nor the challenge.
    pub kind: CircuitKind,
    /// The blobs of the matrix.
    pub blobs: usize,
    cells: Sponge,
    cell_columns: CellColumns,
    weights_table: usize,
    weights: WeightColumns,
    trees_table: usize,
    tree_children: [[Expr; 16]; 2],
    tree_requests: u64,
    padding_table: usize,
    padding: [Expr; 4],
    top_table: usize,
    top_children: [[Expr; 16]; 2],
    top_requests: u64,
    head_table: usize,
    head: HeadColumns,
    head_requests: u64,
    statement: Statement,
}

impl DaCircuit {
    /// The kind of every leanDA circuit.
    pub fn kind() -> CircuitKind {
        Self::build(DA_MAX_ROWS).kind
    }

    /// The circuit of a matrix of `blobs` blobs.
    ///
    /// # Panics
    ///
    /// If `blobs` is not 1 to `DA_MAX_ROWS`.
    pub fn new(blobs: usize) -> Self {
        assert!(
            (1..=DA_MAX_ROWS).contains(&blobs),
            "a matrix of 1 to {DA_MAX_ROWS} blobs"
        );
        Self::build(blobs)
    }

    /// The parameters of this instance: its blobs, and the padding table's rows.
    pub fn params(&self) -> [u64; PARAMS] {
        [self.blobs as u64, (DA_MAX_ROWS + 1 - self.blobs) as u64]
    }

    /// The kind, in which nothing reads the number of blobs, then its instance.
    fn build(blobs: usize) -> Self {
        let mut channels = Channels::default();
        let shared = SharedChannels::new(&mut channels);
        let [weight_ch, acc_ch, challenge_ch, root_ch] = std::array::from_fn(|_| channels.fresh());
        let mut requests = Requests::default();
        let tree_requests = requests.take();
        let top_requests = requests.take();
        let head_requests = requests.take();
        let mut tables = Vec::new();
        let k = &shared.keccak;
        let ntt = AdditiveNttF64::standard(POSITION_BITS);
        let n = Count::Param(0);
        let c = |v: K| Expr::constant(v);
        // `g` to the number of blobs: what a weight's reads leave its count at, and where the padding roots start.
        let g_to_n = || Recipe::scalar(Scalar::Gpow(Count::Param(0)));

        // The cells: the sponge, its rows weighing their symbols. A row of cell `h` of blob `b` is row
        // `8 (128 b + h) + r`; its slot `s` holds symbol `17 r + s` of the cell, position `128 h + 17 r + s`.
        let cell_columns = std::cell::RefCell::new(None);
        let extend = |t: &mut TableBuilder, message: &[Expr]| {
            let weights: Vec<[Expr; 2]> = (0..ROW_SYMBOLS)
                .map(|s| t.committed_array(&format!("weight {s}")))
                .collect();
            let acc: [Expr; 2] = t.committed_array("acc");
            // A blob reads each weight once, under the count its number is: the row's bits past a blob's.
            let count = t.structure("read count", Recipe::gpow_high(0, BLOB_ROW_BITS, 1));
            let mut sum = [acc[0].clone(), acc[1].clone()];
            for (s, weight) in weights.iter().enumerate() {
                let valid: Vec<K> = (0..CELL_ROWS)
                    .map(|r| K(u64::from(ROW_SYMBOLS * r + s < CELL_SYMBOLS)))
                    .collect();
                let steps: Vec<u64> = (0..BLOB_ROW_BITS)
                    .map(|i| if i < 3 { 17 << i } else { 128 << (i - 3) })
                    .collect();
                let id = t.structure(format!("weight id {s}"), Structure::gpow_affine(s as u64, &steps));
                let read = |count: Expr| vec![c(weight_ch), id.clone(), count, weight[0].clone(), weight[1].clone()];
                let (taken, put) = (read(count.clone()), read(&count * gpow(1)));
                if valid.iter().all(|&v| v == K(1)) {
                    t.flush(Direction::Pull, format!("da cells: weight {s}"), taken, None);
                    t.flush(Direction::Push, format!("da cells: weight {s} back"), put, None);
                } else {
                    // Past the cell's symbols the lanes hold the padding, and the weight is zero.
                    let gate = t.structure(format!("weight gate {s}"), Structure::by_low_bits(&valid));
                    for lane in weight {
                        t.constrain(&(&(gate.clone() + K(1)) * lane));
                    }
                    t.flush(Direction::Pull, format!("da cells: weight {s}"), taken, Some(&gate));
                    t.flush(Direction::Push, format!("da cells: weight {s} back"), put, Some(&gate));
                }
                let symbol = [message[2 * s].clone(), message[2 * s + 1].clone()];
                let [p0, p1] = mul_lanes(weight, &symbol);
                sum = [sum[0].clone() + p0, sum[1].clone() + p1];
            }
            // The sum runs along a blob's 1024 rows; its identifiers skip one between blobs.
            let blob = Recipe::gpow_high(0, BLOB_ROW_BITS, 1);
            let id = t.structure("sum id", Recipe::gpow_rows(0, 1).times(&blob));
            let next = t.structure("next sum id", Recipe::gpow_rows(1, 1).times(&blob));
            t.pull("da cells: sum in", vec![c(acc_ch), id, acc[0].clone(), acc[1].clone()]);
            let [s0, s1] = sum;
            t.push("da cells: sum out", vec![c(acc_ch), next, s0, s1]);
            *cell_columns.borrow_mut() = Some(CellColumns { weights, acc });
        };
        let cells = Sponge::build(
            &mut tables,
            &shared,
            &mut channels,
            &mut requests,
            &SpongeShape {
                name: "da cells",
                groups: n.clone() * CELLS_PER_ROW as u64,
                header: &[],
                items: 0,
                item_channel: K(0),
                item_stride: 0,
                item_offset: &|_| 0,
                free: 2 * CELL_SYMBOLS,
                wide_digest: true,
                // A blob's cells: the weights' identifiers read a row's place in its blob.
                min_log_groups: CELLS_PER_ROW.trailing_zeros() as usize,
                extend: Some(&extend),
            },
        );
        let cell_columns = cell_columns.into_inner().expect("the sponge extends its table");

        // The weights: L(i) as the running product of its factors, each one more than a power of the challenge times
        // a structure column of i's bits. The challenge comes down the rows from the head.
        let weights_table = tables.len();
        let mut t = TableBuilder::with_height("da weights", CODEWORD_SYMBOLS as u64, POSITION_BITS);
        let vhat: Vec<Expr> = (0..FACTORS)
            .map(|j| {
                // Vhat_j(x_i) = sum_k i_k Vhat_j(beta_k).
                let column = vhat_basis(&ntt, j)
                    .into_iter()
                    .fold(Structure::default(), |sum, (bit, v)| {
                        sum + bit_indicator(bit).scaled(K(v))
                    });
                t.structure(format!("vhat {j}"), column)
            })
            .collect();
        let powers: Vec<[Expr; 2]> = (0..FACTORS).map(|j| t.committed_array(&format!("power {j}"))).collect();
        for j in 1..FACTORS {
            let [s0, s1] = mul_lanes(&powers[j - 1], &powers[j - 1]);
            t.assert_eq(&powers[j][0], &s0);
            t.assert_eq(&powers[j][1], &s1);
        }
        let scaled: Vec<[Expr; 2]> = (1..FACTORS)
            .map(|j| t.committed_array(&format!("scaled {j}")))
            .collect();
        let products: Vec<[Expr; 2]> = (0..FACTORS)
            .map(|j| t.committed_array(&format!("product {j}")))
            .collect();
        // 1 + z_0 Vhat_0, then each product the one before times 1 + z_j Vhat_j.
        t.assert_eq(&products[0][0], &((&powers[0][0] * &vhat[0]) + K(1)));
        t.assert_eq(&products[0][1], &(&powers[0][1] * &vhat[0]));
        for j in 1..FACTORS {
            let [s0, s1] = mul_lanes(&products[j - 1], &powers[j]);
            t.assert_eq(&scaled[j - 1][0], &s0);
            t.assert_eq(&scaled[j - 1][1], &s1);
            for lane in 0..2 {
                let next = &products[j - 1][lane] + &(&scaled[j - 1][lane] * &vhat[j]);
                t.assert_eq(&products[j][lane], &next);
            }
        }
        let weight = &products[FACTORS - 1];
        let challenge = |id: Expr| vec![c(challenge_ch), id, powers[0][0].clone(), powers[0][1].clone()];
        let id = t.structure("id", row_ids(0, 1));
        let next = t.structure("next id", row_ids(1, 1));
        t.pull("da weights: challenge", challenge(id.clone()));
        t.push("da weights: challenge on", challenge(next));
        let reads = t.structure("reads", g_to_n());
        let handed = |count: Expr| vec![c(weight_ch), id.clone(), count, weight[0].clone(), weight[1].clone()];
        t.push("da weights: weight", handed(c(K(1))));
        t.pull("da weights: weight back", handed(reads));
        tables.push(t.build());
        let weights = WeightColumns {
            powers,
            scaled,
            products,
        };

        // A blob's tree: node k (row 128 b + k) hashes its children 2k and 2k + 1, nodes below 64 or cells. Row
        // 128 b takes the blob's root and hands it on, and gives the blob's sum its ends.
        let trees_table = tables.len();
        let mut t = TableBuilder::with_height("da blob trees", n.clone() * CELLS_PER_ROW as u64, TREE_BITS);
        let tree_children: [[Expr; 16]; 2] = [t.committed_array("left"), t.committed_array("right")];
        let first = || Recipe::pattern(0, TREE_BITS);
        let node = t.structure("node", Recipe::constant(K(1)) + first());
        let top = t.structure("blob root", first());
        let (cell_base, cell_stride) = cells.digest_requests();
        let half = 1 << (TREE_BITS - 1);
        // `g^(step k)` over a row's place `k` in its blob, times what the place's top bit picks: one product.
        let place = |step: u64, top: (K, K)| -> Recipe {
            let mut factors: Vec<(K, K)> = (0..TREE_BITS - 1).map(|i| (K(1), gpow(step << i))).collect();
            factors.push(top);
            Structure::separable(vec![verifier::circuit::Separable { coeff: K(1), factors }]).into()
        };
        for (side, child) in tree_children.iter().enumerate() {
            let side = side as u64;
            // Node 2k + side of the blob is the call `128 b + 2k + side` of the trees, where k is below 64; cell
            // 2k + side - 128 of the blob is cell `128 b + 2k + side - 128` of the cells, where it is not.
            let inner =
                Recipe::gpow_high(tree_requests + side, TREE_BITS, 1 << TREE_BITS).times(&place(2, (K(1), K(0))));
            let cell_exponent =
                exponent(i128::from(cell_base) + i128::from(cell_stride) * (i128::from(side) - (1 << TREE_BITS)));
            let cell = Recipe::gpow_high(cell_exponent, TREE_BITS, cell_stride << TREE_BITS)
                .times(&place(2 * cell_stride, (K(0), gpow(2 * cell_stride * half))));
            let mut req = inner + cell;
            let gate = if side == 0 {
                // The row of no node takes the root of the blob, node 1's: there the first product is the call
                // `128 b`, and `g` times it is one more than it and `1 + g` times it.
                req = req
                    + Recipe::gpow_high(tree_requests, TREE_BITS, 1 << TREE_BITS)
                        .times(&first())
                        .scaled(Scalar::Const(gpow(1) + K(1)));
                None
            } else {
                Some(&node)
            };
            let req = t.structure(format!("child req {side}"), req);
            let output = CallOutput::Wide(Box::new(child.clone()));
            keccak_outputs(&mut t, k, &format!("da blob trees: child {side}"), &req, &output, gate);
        }
        let req = t.structure("req", row_ids(tree_requests, 1));
        let message: Vec<Expr> = tree_children.iter().flat_map(|c| c[..4].iter().cloned()).collect();
        keccak_inputs(
            &mut t,
            k,
            "da blob trees: node",
            &req,
            &one_block_expr(&message),
            Some(&node),
        );
        // The row of no node has no right child.
        for lane in &tree_children[1] {
            t.constrain(&(&top * lane));
        }
        let blob = t.structure("blob", Recipe::gpow_high(0, TREE_BITS, 1));
        let handed: Vec<Expr> = [c(root_ch), blob]
            .into_iter()
            .chain(tree_children[0][..4].iter().cloned())
            .collect();
        t.flush(Direction::Push, "da blob trees: root".into(), handed, Some(&top));
        // The blob's sum: its 1024 rows' identifiers start at 1025 b.
        let blob_rows = 1 << BLOB_ROW_BITS;
        let start = t.structure("sum start", Recipe::gpow_high(0, TREE_BITS, blob_rows + 1));
        let end = t.structure("sum end", Recipe::gpow_high(blob_rows, TREE_BITS, blob_rows + 1));
        let zero = || [Expr::zero(), Expr::zero()];
        let sum = |id: Expr| [c(acc_ch), id].into_iter().chain(zero()).collect::<Vec<Expr>>();
        t.flush(
            Direction::Push,
            "da blob trees: sum start".into(),
            sum(start),
            Some(&top),
        );
        t.flush(Direction::Pull, "da blob trees: sum end".into(), sum(end), Some(&top));
        tables.push(t.build());

        // The padding: the root of a blob the matrix lacks, numbered past the matrix's own.
        let padding_table = tables.len();
        let mut t = TableBuilder::new("da padding", Count::Param(1));
        let padding: [Expr; 4] = t.committed_array("root");
        for (lane, value) in padding.iter().zip(padding_root()) {
            t.constrain(&(lane.clone() + K(value)));
            t.pad(lane, K(value));
        }
        // Root `n + z` on row `z`. A column of the parameters is the same on every row, so the identifier is the
        // product of two columns: `g^n` and `g^z`.
        let first = t.structure("first", g_to_n());
        let row = t.structure("row", Recipe::gpow_rows(0, 1));
        let handed: Vec<Expr> = [c(root_ch), &first * &row]
            .into_iter()
            .chain(padding.iter().cloned())
            .collect();
        t.push("da padding: root", handed);
        tables.push(t.build());

        // The tree over the blob roots: inner node k (row k - 1) hashes its children 2k and 2k + 1, nodes below 16
        // or blob roots.
        let top_table = tables.len();
        let mut t = TableBuilder::with_height("da top", DA_MAX_ROWS as u64 - 1, COUNT_BITS);
        let bits = t.log_height();
        let top_children: [[Expr; 16]; 2] = [t.committed_array("left"), t.committed_array("right")];
        let inner = Structure::less_than(DA_MAX_ROWS as u64 / 2 - 1, bits);
        let leaf = Structure::constant(K(1)) + inner.clone();
        let inner_gate = t.structure("inner", inner);
        let leaf_gate = t.structure("leaf", leaf);
        for (side, child) in top_children.iter().enumerate() {
            // Node child 2k + side is row 2z + 1 + side, and blob root 2k + side - 32 is root 2z + 2 + side - 32.
            let req = Structure::gpow_affine(top_requests + 1 + side as u64, &steps(2, bits));
            let req = t.structure(format!("child req {side}"), req);
            let output = CallOutput::Wide(Box::new(child.clone()));
            keccak_outputs(
                &mut t,
                k,
                &format!("da top: child {side}"),
                &req,
                &output,
                Some(&inner_gate),
            );
            let blob = Structure::gpow_affine(exponent(2 + side as i128 - DA_MAX_ROWS as i128), &steps(2, bits));
            let blob = t.structure(format!("blob {side}"), blob);
            let taken: Vec<Expr> = [c(root_ch), blob]
                .into_iter()
                .chain(child[..4].iter().cloned())
                .collect();
            t.flush(Direction::Pull, format!("da top: root {side}"), taken, Some(&leaf_gate));
            // A blob root is four lanes: the others a node's output would fill are zero.
            for lane in &child[4..] {
                t.constrain(&(&leaf_gate * lane));
            }
        }
        let req = t.structure("req", row_ids(top_requests, 1));
        let message: Vec<Expr> = top_children.iter().flat_map(|c| c[..4].iter().cloned()).collect();
        keccak_inputs(&mut t, k, "da top: node", &req, &one_block_expr(&message), None);
        tables.push(t.build());

        // The head: the root, the count, the commitment, the challenge and the DA digest.
        let head_table = tables.len();
        let mut t = TableBuilder::new("da head", 1);
        let root: [Expr; 16] = t.committed_array("root");
        let commitment: [Expr; 16] = t.committed_array("commitment");
        let challenge: [Expr; 2] = t.committed_array("challenge");
        let root_req = Expr::constant(gpow(top_requests));
        keccak_outputs(
            &mut t,
            k,
            "da head: root",
            &root_req,
            &CallOutput::Wide(Box::new(root.clone())),
            None,
        );
        // The count: the bits of one less, which `g^n` fixes, then its own bits, one more.
        let bits: [Expr; COUNT_BITS] = std::array::from_fn(|i| t.boolean(format!("count bit {i}")));
        let factor = |i: usize| (&bits[i] * (gpow(1 << i) + K(1))) + K(1);
        let products: [Expr; COUNT_BITS - 1] = t.committed_array("count product");
        let mut previous = factor(0);
        for (i, product) in products.iter().enumerate() {
            t.assert_eq(product, &(&previous * &factor(i + 1)));
            previous = product.clone();
        }
        let named = t.structure("g to n", g_to_n());
        t.assert_eq(&named, &(&previous * gpow(1)));
        let carries: [Expr; COUNT_BITS - 1] = t.committed_array("count carry");
        let mut carry = bits[0].clone();
        let mut count = bits[0].clone() + K(1);
        for i in 1..COUNT_BITS {
            count = &count + &(&(&bits[i] + &carry) * K(1 << i));
            t.assert_eq(&carries[i - 1], &(&bits[i] * &carry));
            carry = carries[i - 1].clone();
        }
        let count = &count + &(&carry * K(1 << COUNT_BITS));
        let counted = [
            root[..4].to_vec(),
            vec![count, Expr::zero(), Expr::zero(), Expr::zero()],
        ];
        let req = Expr::constant(gpow(head_requests));
        let output = CallOutput::Wide(Box::new(commitment.clone()));
        keccak_call(
            &mut t,
            k,
            "da head: commitment",
            &req,
            &one_block_expr(&counted.concat()),
            &output,
            None,
        );
        let digest_input = [
            commitment[..4].to_vec(),
            vec![challenge[0].clone(), challenge[1].clone(), Expr::zero(), Expr::zero()],
        ];
        let req = Expr::constant(gpow(head_requests + 1));
        keccak_inputs(
            &mut t,
            k,
            "da head: digest",
            &req,
            &one_block_expr(&digest_input.concat()),
            None,
        );
        // The challenge goes down the weights' rows and comes back.
        let sent = |id: u64| vec![c(challenge_ch), c(gpow(id)), challenge[0].clone(), challenge[1].clone()];
        t.push("da head: challenge", sent(0));
        t.pull("da head: challenge back", sent(CODEWORD_SYMBOLS as u64));
        // The padding has one root more than the matrix lacks, so that it is never empty.
        let spare: Vec<Expr> = [c(root_ch), c(gpow(DA_MAX_ROWS as u64))]
            .into_iter()
            .chain(padding_root().map(|lane| c(K(lane))))
            .collect();
        t.pull("da head: spare padding", spare);
        tables.push(t.build());
        let head = HeadColumns {
            root,
            commitment,
            challenge,
            bits,
            products,
            carries,
        };

        let parts = [
            Part::Constant(empty_list_digest()),
            Part::Constant(empty_list_digest()),
            Part::List((head_requests + 1).into()),
        ];
        let statement = Statement::build(&mut tables, &shared, &mut requests, parts);
        // A blob's cells and inner nodes, then the top's nodes, the head's two calls and the statement's.
        let per_blob = (CELLS_PER_ROW * 2 * CELL_ROWS + CELLS_PER_ROW - 1) as u64;
        let calls = n * per_blob + (DA_MAX_ROWS as u64 - 1 + 2 + 1);
        let keccak = tables.len();
        tables.push(keccak_component_kind(k, calls));
        let kind = CircuitKind {
            name: "leanDA".into(),
            params: PARAMS,
            tables,
            keccak: verifier::circuit::KeccakSpec {
                table: keccak,
                channels: shared.keccak,
            },
            public_channel: shared.public,
        };
        let params = [blobs as u64, (DA_MAX_ROWS + 1 - blobs) as u64];
        Self {
            circuit: kind.instantiate(&params).expect("a matrix a circuit's tables hold"),
            kind,
            blobs,
            cells,
            cell_columns,
            weights_table,
            weights,
            trees_table,
            tree_children,
            tree_requests,
            padding_table,
            padding,
            top_table,
            top_children,
            top_requests,
            head_table,
            head,
            head_requests,
            statement,
        }
    }

    /// The witness of a matrix of the circuit's blobs, and the public input.
    ///
    /// # Panics
    ///
    /// If the blobs are not as many as the circuit's, 1 to `DA_MAX_ROWS`.
    pub fn witness(&self, blobs: &[Blob]) -> (CircuitWitness, [u8; 32]) {
        self.witness_of(&BlobMatrix::build(blobs).expect("a matrix of 1 to 32 blobs"))
    }

    /// The witness of a matrix, and the public input.
    ///
    /// # Panics
    ///
    /// If the matrix has not the circuit's blobs, or a row of it is not a codeword under its challenge.
    pub fn witness_of(&self, matrix: &BlobMatrix) -> (CircuitWitness, [u8; 32]) {
        assert_eq!(matrix.n_blobs(), self.blobs, "the circuit's blobs");
        let n = self.blobs;
        let commitment = matrix.commitment();
        let z = verifier::da::membership_challenge(&commitment);
        let ntt = AdditiveNttF64::standard(POSITION_BITS);
        let mut powers = [z; FACTORS];
        for j in 1..FACTORS {
            powers[j] = powers[j - 1].square();
        }
        let bases: Vec<Vec<(usize, u64)>> = (0..FACTORS).map(|j| vhat_basis(&ntt, j)).collect();
        // L(i): each running product, and before each factor past the first the product times the factor's power.
        let weights: Vec<([E; FACTORS], [E; FACTORS])> = parallel::map_collect(CODEWORD_SYMBOLS, |i| {
            let mut products = [E::new(0, 0); FACTORS];
            let mut scaled = [E::new(0, 0); FACTORS];
            let mut acc = E::new(1, 0);
            for j in 0..FACTORS {
                let v = bases[j]
                    .iter()
                    .filter(|&&(bit, _)| i >> bit & 1 == 1)
                    .fold(0u64, |a, &(_, t)| a ^ t);
                scaled[j] = acc * powers[j];
                acc += scaled[j] * K(v);
                products[j] = acc;
            }
            (products, scaled)
        });

        let mut w = CircuitWitness::zeros(&self.circuit);
        let slots = [self.cells.table];
        let widths = slots.map(|t| self.circuit.tables[t].width());
        let codewords: Vec<&[u128]> = (0..n).map(|b| &matrix.row(b).expect("a row")[..]).collect();
        let product = |b: usize, i: usize| {
            let symbol = codewords[b][i];
            weights[i].0[FACTORS - 1] * E::new(symbol as u64, (symbol >> 64) as u64)
        };
        // Each blob's running sum before each cell.
        let prefixes: Vec<Vec<E>> = parallel::map_collect(n, |b| {
            let mut sums = vec![E::new(0, 0); CELLS_PER_ROW + 1];
            for h in 0..CELLS_PER_ROW {
                let cell = (CELL_SYMBOLS * h..CELL_SYMBOLS * (h + 1)).fold(E::new(0, 0), |acc, i| acc + product(b, i));
                sums[h + 1] = sums[h] + cell;
            }
            sums
        });
        for (b, sums) in prefixes.iter().enumerate() {
            assert_eq!(
                sums[CELLS_PER_ROW],
                E::new(0, 0),
                "blob {b} is a codeword under the challenge"
            );
        }
        let fragments = crate::stage!("Cells", || {
            parallel::map_collect(n * CELLS_PER_ROW, |leaf| {
                let (b, h) = (leaf / CELLS_PER_ROW, leaf % CELLS_PER_ROW);
                let mut f = Fragment::new(&widths);
                let cell = &codewords[b][CELL_SYMBOLS * h..CELL_SYMBOLS * (h + 1)];
                let stream: Vec<u64> = cell.iter().flat_map(|&s| [s as u64, (s >> 64) as u64]).collect();
                let (digest, first) = self.cells.fill(&mut f, 0, leaf as u64, &stream);
                let mut acc = prefixes[b][h];
                for r in 0..CELL_ROWS {
                    let row = first + r;
                    f.set_all(0, row, &self.cell_columns.acc, &[acc.c0, acc.c1]);
                    for s in 0..ROW_SYMBOLS {
                        let t = ROW_SYMBOLS * r + s;
                        if t < CELL_SYMBOLS {
                            let weight = weights[CELL_SYMBOLS * h + t].0[FACTORS - 1];
                            f.set_all(0, row, &self.cell_columns.weights[s], &[weight.c0, weight.c1]);
                            acc += product(b, CELL_SYMBOLS * h + t);
                        }
                    }
                }
                (f, digest)
            })
        });
        let (fragments, digests): (Vec<Fragment>, Vec<[u64; 25]>) = fragments.into_iter().unzip();
        crate::stage!("Fill", || assemble(&mut w, &self.circuit, &slots, &fragments));
        // The weights' rows.
        let table = &mut w.tables[self.weights_table];
        for (i, (products, scaled)) in weights.iter().enumerate() {
            for (j, column) in self.weights.powers.iter().enumerate() {
                fill_lanes(table, i, column, &[powers[j].c0, powers[j].c1]);
            }
            for (column, value) in self.weights.products.iter().zip(products) {
                fill_lanes(table, i, column, &[value.c0, value.c1]);
            }
            for (column, value) in self.weights.scaled.iter().zip(&scaled[1..]) {
                fill_lanes(table, i, column, &[value.c0, value.c1]);
            }
        }

        // Each blob's tree, from its cells up: node k's digest at nodes[k], the cells' at nodes[128 + c].
        let mut roots = vec![[0u64; 25]; DA_MAX_ROWS];
        let mut calls = Vec::with_capacity(n * CELLS_PER_ROW);
        let table = &mut w.tables[self.trees_table];
        for b in 0..n {
            let mut nodes = vec![[0u64; 25]; 2 * CELLS_PER_ROW];
            nodes[CELLS_PER_ROW..].copy_from_slice(&digests[CELLS_PER_ROW * b..CELLS_PER_ROW * (b + 1)]);
            for node in (1..CELLS_PER_ROW).rev() {
                let row = CELLS_PER_ROW * b + node;
                let (left, right) = (nodes[2 * node], nodes[2 * node + 1]);
                fill_lanes(table, row, &self.tree_children[0], &left[..16]);
                fill_lanes(table, row, &self.tree_children[1], &right[..16]);
                nodes[node] = hash_node(&mut calls, self.tree_requests + row as u64, &left, &right);
            }
            fill_lanes(table, CELLS_PER_ROW * b, &self.tree_children[0], &nodes[1][..16]);
            roots[b] = nodes[1];
        }
        // The roots of the blobs the matrix lacks, and one more.
        let padding = padding_root();
        let table = &mut w.tables[self.padding_table];
        for row in 0..=DA_MAX_ROWS - n {
            fill_lanes(table, row, &self.padding, &padding);
        }
        for root in &mut roots[n..] {
            root[..4].copy_from_slice(&padding);
        }
        // The tree over the roots: node k's digest at nodes[k], the roots at nodes[32 + b].
        let mut nodes = vec![[0u64; 25]; 2 * DA_MAX_ROWS];
        nodes[DA_MAX_ROWS..].copy_from_slice(&roots);
        let table = &mut w.tables[self.top_table];
        for node in (1..DA_MAX_ROWS).rev() {
            let (left, right) = (nodes[2 * node], nodes[2 * node + 1]);
            // A blob root is its four lanes: a row keeps the other lanes of a node's output alone.
            let kept = if node < DA_MAX_ROWS / 2 { 16 } else { 4 };
            fill_lanes(table, node - 1, &self.top_children[0], &left[..kept]);
            fill_lanes(table, node - 1, &self.top_children[1], &right[..kept]);
            nodes[node] = hash_node(&mut calls, self.top_requests + node as u64 - 1, &left, &right);
        }
        w.keccak.extend(calls);
        let root = nodes[1];

        // The head: the count's bits, the commitment and the digest.
        let head = &mut w.tables[self.head_table];
        fill_lanes(head, 0, &self.head.root, &root[..16]);
        fill_lanes(head, 0, &self.head.challenge, &[z.c0, z.c1]);
        let less = n as u64 - 1;
        let bit = |i: usize| less >> i & 1;
        let factor = |i: usize| if bit(i) == 1 { gpow(1 << i) } else { K(1) };
        let (mut product, mut carry) = (factor(0), bit(0));
        for i in 1..COUNT_BITS {
            product = product * factor(i);
            carry &= bit(i);
            fill_lanes(head, 0, &[self.head.bits[i].clone()], &[bit(i)]);
            fill_lanes(head, 0, &[self.head.products[i - 1].clone()], &[product.0]);
            fill_lanes(head, 0, &[self.head.carries[i - 1].clone()], &[carry]);
        }
        fill_lanes(head, 0, &[self.head.bits[0].clone()], &[bit(0)]);
        let input = one_block_lanes(&[root[0], root[1], root[2], root[3], n as u64, 0, 0, 0]);
        let out = w.keccak(gpow(self.head_requests).0, input, true, false);
        assert_eq!(lanes::<4>(&commitment), out[..4], "the commitment is leanDA's");
        fill_lanes(&mut w.tables[self.head_table], 0, &self.head.commitment, &out[..16]);
        let digest_input = one_block_lanes(&[out[0], out[1], out[2], out[3], z.c0, z.c1, 0, 0]);
        let digest = w.keccak(gpow(self.head_requests + 1).0, digest_input, true, false);
        let native = lanes::<4>(&verifier::da::digest(Some(commitment)));
        assert_eq!(native, digest[..4], "the DA digest is the statement's");
        let public = self
            .statement
            .fill(&mut w, [empty_list_digest(), empty_list_digest(), native], &[]);
        w.finish_keccak(&self.circuit);
        (w, public)
    }
}

/// A tree's node: the hash of its children's digests, as the call `request` of the trees.
fn hash_node(calls: &mut Vec<crate::KeccakCall>, request: u64, left: &[u64; 25], right: &[u64; 25]) -> [u64; 25] {
    let input = one_block_lanes(&[&left[..4], &right[..4]].concat());
    let mut output = input;
    keccak256::keccak_f(&mut output);
    calls.push(crate::KeccakCall {
        req: gpow(request).0,
        input,
        wide: true,
        full: false,
        output,
    });
    output
}

/// The indicator of the rows whose bit `bit` is set.
fn bit_indicator(bit: usize) -> Structure {
    let mut factors = vec![(K(1), K(1)); bit + 1];
    factors[bit] = (K(0), K(1));
    Structure::separable(vec![verifier::circuit::Separable { coeff: K(1), factors }])
}

/// The steps of `g^(stride z)` over `bits` bits.
fn steps(stride: u64, bits: usize) -> Vec<u64> {
    (0..bits).map(|i| stride << i).collect()
}
