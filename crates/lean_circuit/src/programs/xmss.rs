//! leanXMSS aggregation as a circuit: `n` signatures verified against `n` claims, the claims' list hashed into the
//! statement.
//!
//! The circuit is one kind, its parameter the number of signatures: every table's rows are a count of it, and no
//! column, constraint or flush depends on it, so one key verifies an aggregation of any size.
//!
//! A signature is a WOTS+C one-time signature authenticated by a Merkle path of height 32.
//! Its tables, per signature:
//! - `sig`, one row: the claim, the leaf index `e` and the message digest.
//!   It starts and ends every walk below.
//! - the chains, a group of 64 rows (the chains gadget), one per chain.
//! - the one-time key's sponge, four rows (the sponge gadget), which pulls each chain's end.
//! - `path`, 32 rows, one per level: the node's index bit and its sibling, wired level to level.
//!
//! Every value the hashes read (the public parameter, the leaf index) rides the wires from the signature's row, so no
//! row can hash under another key.
//! The leaf index's bits are pinned by the path's start (`e`) and end (0), which also bound `e` below `2^32`.

use lean_xmss::internals::{
    TARGET_SUM, TWEAK_CHAIN, TWEAK_LEAF, TWEAK_MSG, TWEAK_NODE, V, codeword, message_digest, pk_public_param,
    sig_chain_values, sig_path, sig_randomizer, th, tweak,
};
use lean_xmss::{LOG_LIFETIME, LeanXmssPublicKey, LeanXmssSignature, Message};
use verifier::K;
use verifier::circuit::{
    CallOutput, Channels, Circuit, CircuitKind, Count, Direction, Expr, Recipe, Structure, TableBuilder, gpow,
    keccak_call, keccak_component_kind, keccak_outputs,
};

use super::common::{
    CLAIM_LANES, ClaimList, Part, Requests, SharedChannels, Statement, claim_lanes, empty_list_digest, lanes,
    one_block_expr, one_block_lanes, row_ids,
};
use super::fill::{Fragment, assemble};
use super::gadgets::{ChainScheme, Chains, GROUP, HeaderLane, Lane, Sponge, SpongeShape};
use crate::witness::CircuitWitness;

/// Levels of the path.
const LEVELS: usize = LOG_LIFETIME;
/// The row-index bits that give a path row's level.
const LEVEL_BITS: usize = 5;
/// Keccak blocks of the one-time key's leaf: the public parameter, the address and the chains' ends.
const LEAF_BLOCKS: usize = 8;
/// The calls one signature makes: the message digest, the chains' steps, the leaf's blocks and the path's nodes.
pub const CALLS_PER_SIGNATURE: usize = 1 + (3 * V - TARGET_SUM) + LEAF_BLOCKS + LEVELS;

const _: () = assert!(V == GROUP && LEVELS == 1 << LEVEL_BITS && CALLS_PER_SIGNATURE == 100);

/// An address lane: `lo | hi << 32 | (t + 32 step) << 56`.
fn address(t: u8, step: u64, hi: u64, lo: u64) -> u64 {
    lo | hi << 32 | (u64::from(t) | step << 5) << 56
}

/// leanXMSS's chains: chain `i` holds digit `i` of the digest, little endian, so row `k` of a group is chain
/// `63 - k`.
/// A step hashes the public parameter, the chain address with the position it leaves, the value, then the chain's
/// index as a 16-byte integer.
struct XmssChains;

impl ChainScheme for XmssChains {
    const KEY_LANES: usize = 3;
    const TARGET_SUM: u64 = TARGET_SUM as u64;

    fn chain_of_row(k: usize) -> Option<usize> {
        Some(GROUP - 1 - k)
    }

    fn tag(chain: usize) -> u64 {
        chain as u64
    }

    fn message<L: Lane>(key: &[L], tag: &L, step: usize, value: &[L; 2]) -> Vec<L> {
        let step_address = key[2].plus(&L::constant((step as u64) << 61));
        vec![
            key[0].clone(),
            key[1].clone(),
            step_address,
            L::constant(0),
            value[0].clone(),
            value[1].clone(),
            tag.clone(),
            L::constant(0),
        ]
    }
}

/// The columns of the signature table.
#[derive(Clone, Debug)]
struct SigColumns {
    claim: [Expr; CLAIM_LANES],
    e: Expr,
    randomizer: [Expr; 2],
    digest: [Expr; 2],
}

/// The columns of the path table.
#[derive(Clone, Debug)]
struct PathColumns {
    bit: Expr,
    next_index: Expr,
    current: [Expr; 2],
    sibling: [Expr; 2],
    parent: [Expr; 2],
    pp: [Expr; 2],
}

/// The leanXMSS circuit for `n` signatures, and what its witness needs to fill it.
#[derive(Clone, Debug)]
pub struct XmssCircuit {
    /// The circuit: the instance of the kind at `n`.
    pub circuit: Circuit,
    /// The kind, which reads no `n`.
    pub kind: CircuitKind,
    /// The number of signatures it verifies.
    pub signatures: usize,
    sig_table: usize,
    path_table: usize,
    sig: SigColumns,
    path: PathColumns,
    msg_requests: u64,
    path_requests: u64,
    chains: Chains,
    sponge: Sponge,
    claims: ClaimList,
    statement: Statement,
}

impl XmssCircuit {
    /// The kind of every leanXMSS aggregation, its parameter the number of signatures.
    pub fn kind() -> CircuitKind {
        Self::build(1).kind
    }

    /// The circuit of `n` signatures.
    ///
    /// # Panics
    ///
    /// If `n` is zero, or more than a circuit's tables hold.
    pub fn new(n: usize) -> Self {
        assert!(n > 0, "at least one signature");
        Self::build(n)
    }

    /// The kind, in which nothing reads `n`, then its instance at `n`.
    fn build(n: usize) -> Self {
        let mut channels = Channels::default();
        let shared = SharedChannels::new(&mut channels);
        let [claim_ch, path_start, path_wire] = std::array::from_fn(|_| channels.fresh());
        let mut requests = Requests::default();
        let groups = Count::Param(0);
        let msg_requests = requests.take();
        let path_requests = requests.take();
        let mut tables = Vec::new();
        let k = &shared.keccak;
        let c = |v: u64| Expr::constant(K(v));

        let chains = Chains::build::<XmssChains>(
            "xmss chains",
            &mut tables,
            &shared,
            &mut channels,
            &mut requests,
            &groups,
        );
        let sponge = Sponge::build(
            &mut tables,
            &shared,
            &mut channels,
            &mut requests,
            &SpongeShape {
                name: "xmss leaf",
                groups: groups.clone(),
                header: &[
                    HeaderLane::Pulled,
                    HeaderLane::Pulled,
                    HeaderLane::Pulled,
                    HeaderLane::Constant(0),
                ],
                items: V,
                item_channel: chains.tip,
                item_stride: GROUP as u64,
                item_offset: &|i| Chains::tip_exponent::<XmssChains>(0, i),
                free: 0,
                wide_digest: false,
                min_log_groups: 0,
                extend: None,
            },
        );

        // The signature: one row each.
        let sig_table = tables.len();
        let mut t = TableBuilder::new("xmss sig", groups.clone());
        let claim: [Expr; CLAIM_LANES] = t.committed_array("claim");
        let e = t.committed("e");
        let randomizer: [Expr; 2] = t.committed_array("r");
        let digest: [Expr; 2] = t.committed_array("d");
        let (root, pp) = (
            [claim[0].clone(), claim[1].clone()],
            [claim[2].clone(), claim[3].clone()],
        );
        // The signature's index: its claim's, its sponge's and its path's.
        let id = t.structure("id", row_ids(0, 1));
        t.pull(
            "xmss sig: claim",
            [vec![Expr::constant(claim_ch), id.clone()], claim.to_vec()].concat(),
        );
        let req = t.structure("msg req", row_ids(msg_requests, 1));
        let mut message = vec![
            pp[0].clone(),
            pp[1].clone(),
            e.clone() + K(address(TWEAK_MSG, 0, 0, 0)),
            c(0),
        ];
        message.extend(claim[4..8].iter().cloned());
        message.extend(randomizer.iter().cloned());
        let output = CallOutput::Digest16(digest.clone());
        keccak_call(&mut t, k, "xmss msg", &req, &one_block_expr(&message), &output, None);

        // The chains, the leaf's sponge, and the path.
        let key = [
            pp[0].clone(),
            pp[1].clone(),
            e.clone() + K(address(TWEAK_CHAIN, 0, 0, 0)),
        ];
        let (start, end) = Chains::wire_exponents(0);
        let wire = GROUP as u64 + 1;
        let start = t.structure("chain start", row_ids(start, wire));
        let end = t.structure("chain end", row_ids(end, wire));
        t.push("xmss sig: chain start", chains.start(start, &key));
        t.pull("xmss sig: chain end", chains.end(end, &digest, &key));
        let leaf_address = e.clone() + K(address(TWEAK_LEAF, 0, 0, 0));
        let header = vec![
            Expr::constant(sponge.header_channel),
            id.clone(),
            pp[0].clone(),
            pp[1].clone(),
            leaf_address,
        ];
        t.push("xmss sig: leaf header", header);
        let start = vec![Expr::constant(path_start), id, e.clone(), pp[0].clone(), pp[1].clone()];
        t.push("xmss sig: path start", start);
        let path_end = t.structure("path end", row_ids(LEVELS as u64, LEVELS as u64));
        // The root's index is `e >> 32`, zero.
        let end = vec![
            Expr::constant(path_wire),
            path_end,
            c(0),
            root[0].clone(),
            root[1].clone(),
            pp[0].clone(),
            pp[1].clone(),
        ];
        t.pull("xmss sig: path end", end);
        let sig = SigColumns {
            claim,
            e,
            randomizer,
            digest,
        };
        tables.push(t.build());

        // The path: 32 rows a signature, one per level.
        let path_table = tables.len();
        // A row's level is its index's low bits.
        let mut t = TableBuilder::with_height("xmss path", groups.clone() * LEVELS as u64, LEVEL_BITS);
        let bit = t.boolean("bit");
        let next_index = t.committed("next index");
        let current: [Expr; 2] = t.committed_array("current");
        let sibling: [Expr; 2] = t.committed_array("sibling");
        let parent: [Expr; 2] = t.committed_array("parent");
        let path_pp: [Expr; 2] = t.committed_array("pp");
        // The parent's address: its index, then its level in `hi`, by the row's level.
        let classes: Vec<K> = (1..=LEVELS as u64)
            .map(|level| K(address(TWEAK_NODE, 0, level, 0)))
            .collect();
        let tweak_lane = t.structure("node tweak", Structure::by_low_bits(&classes));
        let leaf_level = t.structure("leaf level", Structure::pattern(0, LEVEL_BITS));
        let upper_level = t.structure(
            "upper level",
            Structure::constant(K(1)) + Structure::pattern(0, LEVEL_BITS),
        );
        let index = &next_index * K(2) + bit.clone();
        let flip = |a: &Expr, b: &Expr| &bit * &(a + b);
        let left: [Expr; 2] = std::array::from_fn(|l| &current[l] + &flip(&current[l], &sibling[l]));
        let right: [Expr; 2] = std::array::from_fn(|l| &sibling[l] + &flip(&current[l], &sibling[l]));
        let req = t.structure("req", row_ids(path_requests, 1));
        let lanes = [
            path_pp[0].clone(),
            path_pp[1].clone(),
            next_index.clone() + tweak_lane,
            c(0),
            left[0].clone(),
            left[1].clone(),
            right[0].clone(),
            right[1].clone(),
        ];
        let output = CallOutput::Digest16(parent.clone());
        keccak_call(
            &mut t,
            k,
            "xmss path: node",
            &req,
            &one_block_expr(&lanes),
            &output,
            None,
        );
        let start_id = t.structure("sig id", Recipe::gpow_high(0, LEVEL_BITS, 1));
        let start = vec![
            Expr::constant(path_start),
            start_id,
            index.clone(),
            path_pp[0].clone(),
            path_pp[1].clone(),
        ];
        t.flush(Direction::Pull, "xmss path: start".into(), start, Some(&leaf_level));
        let (leaf_base, leaf_stride) = sponge.digest_requests();
        let leaf_req = t.structure("leaf req", Recipe::gpow_high(leaf_base, LEVEL_BITS, leaf_stride));
        let leaf_digest = CallOutput::Digest16(current.clone());
        keccak_outputs(&mut t, k, "xmss path: leaf", &leaf_req, &leaf_digest, Some(&leaf_level));
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", row_ids(1, 1));
        let carried = [path_pp[0].clone(), path_pp[1].clone()];
        let wire_in = [
            vec![Expr::constant(path_wire), id, index],
            current.to_vec(),
            carried.to_vec(),
        ]
        .concat();
        t.flush(
            Direction::Pull,
            "xmss path: wire in".into(),
            wire_in,
            Some(&upper_level),
        );
        let wire_out = [
            vec![Expr::constant(path_wire), next_id, next_index.clone()],
            parent.to_vec(),
            carried.to_vec(),
        ];
        t.push("xmss path: wire out", wire_out.concat());
        let path = PathColumns {
            bit,
            next_index,
            current,
            sibling,
            parent,
            pp: path_pp,
        };
        tables.push(t.build());

        // The claim list, the statement, and the Keccak component.
        let claims = ClaimList::build(&mut tables, &shared, &mut channels, claim_ch, &mut requests, &groups);
        let parts = [
            Part::Claims(Box::new(claims.clone())),
            Part::Constant(empty_list_digest()),
            Part::Constant([0; 4]),
        ];
        let statement = Statement::build(&mut tables, &shared, &mut requests, parts);
        let calls = groups * CALLS_PER_SIGNATURE as u64 + claims.blocks.clone() + 1;
        let keccak = tables.len();
        tables.push(keccak_component_kind(k, calls));
        let kind = CircuitKind {
            name: "leanXMSS aggregation".into(),
            params: 1,
            tables,
            keccak: verifier::circuit::KeccakSpec {
                table: keccak,
                channels: shared.keccak,
            },
            public_channel: shared.public,
        };
        Self {
            circuit: kind
                .instantiate(&[n as u64])
                .expect("an aggregation a circuit's tables hold"),
            kind,
            signatures: n,
            sig_table,
            path_table,
            sig,
            path,
            msg_requests,
            path_requests,
            chains,
            sponge,
            claims,
            statement,
        }
    }

    /// The claims of `signed`, as the circuit's list hashes them: a public key then a message each, in the
    /// signatures' order.
    pub fn claims(signed: &[(LeanXmssPublicKey, Message, LeanXmssSignature)]) -> Vec<[u64; CLAIM_LANES]> {
        signed.iter().map(|(pk, m, _)| claim_lanes(&pk.to_bytes(), m)).collect()
    }

    /// The witness of the claims `(pk, message)` and their signatures, and the public input.
    ///
    /// # Panics
    ///
    /// If a signature does not verify, or the counts are not the circuit's.
    pub fn witness(&self, signed: &[(LeanXmssPublicKey, Message, LeanXmssSignature)]) -> (CircuitWitness, [u8; 32]) {
        assert_eq!(signed.len(), self.signatures, "one signature per row");
        let slots = [self.sig_table, self.chains.table, self.sponge.table, self.path_table];
        let widths = slots.map(|t| self.circuit.tables[t].width());
        let fragments = crate::stage!("Signatures", || {
            parallel::map_collect(signed.len(), |j| {
                let mut fragment = Fragment::new(&widths);
                self.signature(&mut fragment, j, &signed[j]);
                fragment
            })
        });
        let mut w = CircuitWitness::zeros(&self.circuit);
        crate::stage!("Fill", || assemble(&mut w, &self.circuit, &slots, &fragments));
        let claims = Self::claims(signed);
        let list = self.claims.fill(&mut w, &claims);
        let params = [self.signatures as u64];
        let public = self
            .statement
            .fill(&mut w, [list, empty_list_digest(), [0; 4]], &params);
        w.finish_keccak(&self.circuit);
        (w, public)
    }

    /// Signature `j`'s rows of the four tables and its calls.
    fn signature(
        &self,
        f: &mut Fragment,
        j: usize,
        (pk, message, signature): &(LeanXmssPublicKey, Message, LeanXmssSignature),
    ) {
        let (sig, chains, sponge, path) = (0, 1, 2, 3);
        let w = j as u64;
        let pp_bytes = pk_public_param(pk);
        let pp: [u64; 2] = lanes(pp_bytes);
        let claim = claim_lanes(&pk.to_bytes(), message);
        let leaf_index = signature.leaf_index();
        let e = u64::from(leaf_index);
        let randomizer: [u64; 2] = lanes(sig_randomizer(signature));
        let row = f.row(sig);
        f.set_all(sig, row, &self.sig.claim, &claim);
        f.set(sig, row, &self.sig.e, e);
        f.set_all(sig, row, &self.sig.randomizer, &randomizer);

        // The message digest, and its digits.
        let mut message_lanes = vec![pp[0], pp[1], e | address(TWEAK_MSG, 0, 0, 0), 0];
        message_lanes.extend(lanes::<4>(message));
        message_lanes.extend(randomizer);
        let out = f.call(
            gpow(self.msg_requests + w).0,
            one_block_lanes(&message_lanes),
            false,
            false,
        );
        let digest = [out[0], out[1]];
        let native = message_digest(pp_bytes, leaf_index, sig_randomizer(signature), message);
        assert_eq!(lanes::<2>(&native), digest, "the message digest is leanXMSS's");
        f.set_all(sig, row, &self.sig.digest, &digest);
        let digits = codeword(&native).expect("a valid signature's digest is a codeword");

        // The chains, the leaf's sponge over their ends, and the path.
        let key = [pp[0], pp[1], e | address(TWEAK_CHAIN, 0, 0, 0)];
        let starts: Vec<[u64; 2]> = sig_chain_values(signature).iter().map(|v| lanes(v)).collect();
        let tips = self.chains.fill::<XmssChains>(f, chains, w, &key, &digits, &starts);
        let mut stream = vec![pp[0], pp[1], e | address(TWEAK_LEAF, 0, 0, 0), 0];
        stream.extend(tips.iter().flatten());
        let ([l0, l1, ..], _) = self.sponge.fill(f, sponge, w, &stream);

        let mut current = [l0, l1];
        for (level, sibling) in sig_path(signature).iter().enumerate() {
            let z = LEVELS as u64 * w + level as u64;
            let bit = (e >> level) & 1;
            let next_index = e >> (level + 1);
            let sibling: [u64; 2] = lanes(sibling);
            let (left, right) = if bit == 0 {
                (current, sibling)
            } else {
                (sibling, current)
            };
            let node_address = address(TWEAK_NODE, 0, level as u64 + 1, next_index);
            let lanes8 = [pp[0], pp[1], node_address, 0, left[0], left[1], right[0], right[1]];
            let out = f.call(gpow(self.path_requests + z).0, one_block_lanes(&lanes8), false, false);
            let parent = [out[0], out[1]];
            let children: Vec<u8> = [left, right].iter().flatten().flat_map(|l| l.to_le_bytes()).collect();
            let node_tweak = tweak(TWEAK_NODE, level as u32 + 1, next_index as u32);
            assert_eq!(
                lanes::<2>(&th(pp_bytes, &node_tweak, &children)),
                parent,
                "a node is leanXMSS's"
            );
            let r = f.row(path);
            f.set(path, r, &self.path.bit, bit);
            f.set(path, r, &self.path.next_index, next_index);
            f.set_all(path, r, &self.path.current, &current);
            f.set_all(path, r, &self.path.sibling, &sibling);
            f.set_all(path, r, &self.path.parent, &parent);
            f.set_all(path, r, &self.path.pp, &pp);
            current = parent;
        }
        assert_eq!([claim[0], claim[1]], current, "the root is the public key's");
    }
}
