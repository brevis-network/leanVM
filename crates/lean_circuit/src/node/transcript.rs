//! A child's transcript in the node: one row per permutation of its duplex sponge, and the grinds' proofs of work.
//!
//! The native sponge holds up to four scalars, permutes when a fifth comes or a challenge is drawn, and gives every
//! challenge a permutation of its own.
//! A row is one permutation: the scalars it absorbs, the capacity it carries, the challenge it may give.
//! The rows keep two counters, the scalars absorbed and the challenges drawn so far.
//! Whoever reads the transcript names what it reads by those counters: a scalar by its index, a challenge by its
//! index and by the number of scalars absorbed before it.
//! So the readers fix how scalars and challenges interleave, and the rows' own rules leave one way to split the
//! scalars into permutations, the native sponge's.

use keccak256::STATE_LANES;
use verifier::circuit::{Count, Direction, Expr, TableBuilder, TableKind, keccak_inputs, keccak_output_part};

use super::gpow;
use verifier::{E, K};

use super::ext::Ext;
use super::{Bus, Trace, next_ids, row_ids};
use crate::programs::common::{Requests, SharedChannels};

/// The tag of an absorbed scalar, lane 3 of its slot.
const TAG_OBSERVE: u64 = 1;
/// The tag of a grind's nonce.
const TAG_NONCE: u64 = 4;
/// Slots of a permutation: `verifier::RATE_SCALARS`.
const SLOTS: usize = 4;
/// Lanes of the capacity, 16 to 24.
const CAPACITY: usize = 9;
/// The most bits a grind asks for.
pub const MAX_GRIND_BITS: usize = 32;

const _: () = assert!(verifier::RATE_SCALARS == SLOTS && 4 * SLOTS + CAPACITY == STATE_LANES);

/// The transcript table.
#[derive(Clone, Debug)]
pub struct Tr {
    /// Its index among the circuit's tables.
    pub table: usize,
    /// The exponent of row 0's request identifier.
    pub requests: u64,
    slots: [Ext; SLOTS],
    read: [Expr; SLOTS],
    nonce: [Expr; SLOTS],
    cap: [Expr; CAPACITY],
    out: Ext,
    sid: Expr,
    cid: Expr,
    sid_next: Expr,
    cid_next: Expr,
    prev_req: Expr,
    ret: Expr,
    gbits: Expr,
    prev_chal: Expr,
    chal: Expr,
    grind: Expr,
    cont: Expr,
    last: Expr,
    act: Expr,
}

impl Tr {
    /// The table, of `rows` permutations.
    pub fn build(
        tables: &mut Vec<TableKind>,
        shared: &SharedChannels,
        bus: &Bus,
        requests: &mut Requests,
        rows: Count,
    ) -> Self {
        let base = requests.take();
        let mut t = TableBuilder::new("node transcript", rows);
        let slots: [Ext; SLOTS] = std::array::from_fn(|i| Ext::committed(&mut t, &format!("slot {i}")));
        let read: [Expr; SLOTS] = std::array::from_fn(|i| t.boolean(format!("read {i}")));
        let nonce: [Expr; SLOTS] = std::array::from_fn(|i| t.boolean(format!("nonce {i}")));
        let cap: [Expr; CAPACITY] = t.committed_array("cap");
        let out = Ext::committed(&mut t, "out");
        let [sid, cid, sid_next, cid_next, prev_req, ret, gbits, prev_chal, act] = [
            "sid",
            "cid",
            "sid'",
            "cid'",
            "previous req",
            "ret",
            "grind bits",
            "previous chal",
            "act",
        ]
        .map(|name| t.committed(name));
        let [chal, grind, cont, last] = ["chal", "grind", "cont", "last"].map(|name| t.boolean(name));
        // A row goes on or is its loop's last, and not both.
        t.constrain(&(&(&act + &cont) + &last));
        let used: [Expr; SLOTS] = std::array::from_fn(|i| &read[i] + &nonce[i]);
        let idle = |e: &Expr| &act + e;

        // A slot is read, a nonce or unused; the used slots are the first ones, and an unused slot holds zero.
        for i in 0..SLOTS {
            t.constrain(&(&read[i] * &nonce[i]));
            t.constrain(&(&idle(&used[i]) * &slots[i].0));
            t.constrain(&(&idle(&used[i]) * &slots[i].1));
            if i + 1 < SLOTS {
                t.constrain(&(&used[i + 1] * &idle(&used[i])));
                // A nonce is the last scalar its permutation absorbs.
                t.constrain(&(&nonce[i] * &used[i + 1]));
            }
        }
        // A grind has one nonce and draws a challenge; no other row has a nonce, and its grind is of no bit.
        let nonces = nonce.iter().fold(Expr::zero(), |acc, n| &acc + n);
        t.constrain(&(&nonces + &grind));
        t.constrain(&(&grind * &idle(&chal)));
        t.constrain(&(&idle(&grind) * &(&gbits + &act)));
        // A permutation that draws no challenge is one a fifth scalar forced: it is full, and the next absorbs one.
        t.constrain(&(&idle(&chal) * &idle(&used[SLOTS - 1])));
        t.constrain(&(&idle(&prev_chal) * &idle(&used[0])));
        // The counters: `g^k` for `k` used slots is linear in them, as they are the first `k`.
        let step = (0..SLOTS).fold(act.clone(), |acc, i| {
            &acc + &(&used[i] * (gpow(i as u64) + gpow(i as u64 + 1)))
        });
        t.constrain(&(&(&sid * &step) + &sid_next));
        t.constrain(&(&(&cid * &(&act + &(&chal * (K(1) + gpow(1))))) + &cid_next));

        // The permutation: the slots over the rate, a scalar its two limbs, a zero lane and its tag, then the capacity.
        let req = t.structure("req", row_ids(base, 1));
        let input: [Expr; STATE_LANES] = std::array::from_fn(|l| {
            if l >= 4 * SLOTS {
                return cap[l - 4 * SLOTS].clone();
            }
            match l % 4 {
                0 => slots[l / 4].0.clone(),
                1 => slots[l / 4].1.clone(),
                2 => Expr::zero(),
                _ => &(&read[l / 4] * K(TAG_OBSERVE)) + &(&nonce[l / 4] * K(TAG_NONCE)),
            }
        });
        let k = &shared.keccak;
        keccak_inputs(&mut t, k, "node transcript", &req, &input, None);
        keccak_output_part(&mut t, k, "node transcript: challenge", &req, 0, &out.coords(), None);
        keccak_output_part(&mut t, k, "node transcript: capacity", &prev_req, 2, &cap, None);

        // The row's state, from the row before it or from the child that starts a transcript here.
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let c = |channel: K| Expr::constant(channel);
        t.pull(
            "node transcript: state",
            vec![
                c(bus.tr_wire),
                id,
                sid.clone(),
                cid.clone(),
                prev_chal.clone(),
                prev_req.clone(),
                ret.clone(),
                act.clone(),
            ],
        );
        t.flush(
            Direction::Push,
            "node transcript: next state".into(),
            vec![
                c(bus.tr_wire),
                next_id,
                sid_next.clone(),
                cid_next.clone(),
                chal.clone(),
                req.clone(),
                ret.clone(),
                act.clone(),
            ],
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "node transcript: end".into(),
            vec![c(bus.tr_end), ret.clone(), sid_next.clone(), cid_next.clone()],
            Some(&last),
        );
        // What the readers take: each read scalar by its index, the challenge by its index and the scalars before it.
        for i in 0..SLOTS {
            t.flush(
                Direction::Push,
                format!("node transcript: scalar {i}"),
                vec![
                    c(bus.scalar),
                    &sid * gpow(i as u64),
                    slots[i].0.clone(),
                    slots[i].1.clone(),
                ],
                Some(&read[i]),
            );
        }
        t.flush(
            Direction::Push,
            "node transcript: challenge".into(),
            vec![
                c(bus.challenge),
                cid.clone(),
                sid_next.clone(),
                out.0.clone(),
                out.1.clone(),
                gbits.clone(),
            ],
            Some(&chal),
        );
        t.flush(
            Direction::Push,
            "node transcript: grind".into(),
            vec![c(bus.grind), req, gbits.clone(), act.clone()],
            Some(&grind),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            requests: base,
            slots,
            read,
            nonce,
            cap,
            out,
            sid,
            cid,
            sid_next,
            cid_next,
            prev_req,
            ret,
            gbits,
            prev_chal,
            chal,
            grind,
            cont,
            last,
            act,
        }
    }
}

/// The grinds' table: a row per grind, the bits of the third lane its permutation leaves, the low ones zero.
#[derive(Clone, Debug)]
pub struct Grind {
    /// Its index among the circuit's tables.
    pub table: usize,
    req: Expr,
    gbits: Expr,
    act: Expr,
    lanes: [Expr; 14],
    bits: [Expr; 64],
    mask: [Expr; MAX_GRIND_BITS],
}

impl Grind {
    /// The table, of `rows` grinds.
    pub fn build(tables: &mut Vec<TableKind>, shared: &SharedChannels, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node grind", rows);
        let [req, gbits, act] = ["req", "grind bits", "act"].map(|name| t.committed(name));
        let lanes: [Expr; 14] = t.committed_array("lane");
        let bits: [Expr; 64] = std::array::from_fn(|j| t.boolean(format!("bit {j}")));
        let mask: [Expr; MAX_GRIND_BITS] = std::array::from_fn(|j| t.boolean(format!("mask {j}")));
        // Lane 2 is its bits.
        let recomposed = (0..64).fold(Expr::zero(), |acc, j| &acc + &(&bits[j] * K(1 << j)));
        t.constrain(&(&recomposed + &lanes[0]));
        // The mask is `[j < bits]`: a run of ones from bit 0, as many as the grind asks, each forcing its bit to zero.
        let mut count = act.clone();
        for j in 0..MAX_GRIND_BITS {
            if j + 1 < MAX_GRIND_BITS {
                t.constrain(&(&mask[j + 1] * &(&act + &mask[j])));
            }
            t.constrain(&(&mask[j] * &bits[j]));
            count = &count + &(&mask[j] * (gpow(j as u64) + gpow(j as u64 + 1)));
        }
        t.constrain(&(&count + &gbits));
        t.pull(
            "node grind: ticket",
            vec![Expr::constant(bus.grind), req.clone(), gbits.clone(), act.clone()],
        );
        keccak_output_part(&mut t, &shared.keccak, "node grind: lanes", &req, 1, &lanes, None);
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            req,
            gbits,
            act,
            lanes,
            bits,
            mask,
        }
    }

    fn fill(&self, trace: &mut Trace, req: u64, grind_bits: u32, output: &[u64; STATE_LANES]) {
        assert!(
            grind_bits as usize <= MAX_GRIND_BITS,
            "a grind of at most {MAX_GRIND_BITS} bits"
        );
        let mut row = trace.row(self.table);
        row.set(&self.req, req);
        row.set(&self.gbits, gpow(u64::from(grind_bits)).0);
        row.set(&self.act, 1);
        for (lane, &value) in self.lanes.iter().zip(&output[2..16]) {
            row.set(lane, value);
        }
        for (j, bit) in self.bits.iter().enumerate() {
            row.set(bit, output[2] >> j & 1);
        }
        for (j, mask) in self.mask.iter().enumerate() {
            row.set(mask, u64::from((j as u32) < grind_bits));
        }
        trace.push(self.table, row);
    }
}

/// A child's sponge as the witness walks it: the native sponge's state, and where its rows stand.
#[derive(Clone, Debug)]
pub struct Sponge {
    state: [u64; STATE_LANES],
    pending: Vec<(E, bool)>,
    /// The exponent the child's identifiers start from.
    pub base: u64,
    /// Scalars absorbed so far, nonces among them.
    pub scalars: u64,
    /// Challenges drawn so far.
    pub challenges: u64,
    prev_req: u64,
    prev_chal: bool,
    ret: u64,
    /// The transcript row the child's first permutation takes.
    pub first_row: usize,
    last: Option<(usize, usize)>,
}

impl Sponge {
    /// The sponge after the permutation of the IV and the public input, whose call was `init_req` and left `state`.
    /// Its rows return to `ret` when the transcript ends.
    pub fn new(tr: &Tr, trace: &Trace, base: u64, state: [u64; STATE_LANES], init_req: u64, ret: u64) -> Self {
        Self {
            state,
            pending: Vec::new(),
            base,
            scalars: 0,
            challenges: 0,
            prev_req: init_req,
            prev_chal: true,
            ret,
            first_row: trace.len(tr.table),
            last: None,
        }
    }

    /// The identifier of scalar `index`.
    pub fn scalar_id(&self, index: u64) -> u64 {
        gpow(self.base + index).0
    }

    /// The identifier of the next scalar, and of the count of scalars so far.
    pub fn sid(&self) -> u64 {
        self.scalar_id(self.scalars)
    }

    /// The identifier of the next challenge.
    pub fn cid(&self) -> u64 {
        gpow(self.base + self.challenges).0
    }
}

impl Tr {
    /// Absorb a scalar, a nonce or one a reader takes: the permutation of four waiting scalars first, if four wait.
    pub fn absorb(&self, grind: &Grind, trace: &mut Trace, sponge: &mut Sponge, value: E, nonce: bool) {
        if sponge.pending.len() == SLOTS {
            self.permute(grind, trace, sponge, false, 0);
        }
        sponge.pending.push((value, nonce));
        sponge.scalars += 1;
    }

    /// A challenge: the permutation of what waits.
    pub fn challenge(&self, grind: &Grind, trace: &mut Trace, sponge: &mut Sponge) -> E {
        self.permute(grind, trace, sponge, true, 0)
    }

    /// A grind of `bits` bits on `nonce`, and the challenge its permutation gives.
    ///
    /// # Panics
    ///
    /// If the nonce is no proof of work of that many bits: the child's proof is invalid.
    pub fn grind(&self, grind: &Grind, trace: &mut Trace, sponge: &mut Sponge, nonce: E, bits: u32) -> E {
        assert!(bits > 0, "a grind of no bit is no grind");
        self.absorb(grind, trace, sponge, nonce, true);
        self.permute(grind, trace, sponge, true, bits)
    }

    fn permute(&self, grind: &Grind, trace: &mut Trace, sponge: &mut Sponge, chal: bool, grind_bits: u32) -> E {
        let z = trace.len(self.table);
        let req = gpow(self.requests + z as u64).0;
        let mut row = trace.row(self.table);
        let waiting = sponge.pending.len() as u64;
        row.set(&self.sid, sponge.scalar_id(sponge.scalars - waiting));
        row.set(&self.cid, sponge.cid());
        row.set(&self.prev_req, sponge.prev_req);
        row.set(&self.prev_chal, u64::from(sponge.prev_chal));
        row.set(&self.ret, sponge.ret);
        row.set(&self.act, 1);
        row.set(&self.cont, 1);
        row.set(&self.chal, u64::from(chal));
        row.set(&self.grind, u64::from(grind_bits > 0));
        row.set(&self.gbits, gpow(u64::from(grind_bits)).0);
        let mut input = sponge.state;
        input[..4 * SLOTS].fill(0);
        for (i, &(value, nonce)) in sponge.pending.iter().enumerate() {
            row.set_ext(&self.slots[i], value);
            row.set(if nonce { &self.nonce[i] } else { &self.read[i] }, 1);
            let tag = if nonce { TAG_NONCE } else { TAG_OBSERVE };
            input[4 * i..4 * i + 4].copy_from_slice(&[value.c0, value.c1, 0, tag]);
        }
        for (lane, &value) in self.cap.iter().zip(&sponge.state[4 * SLOTS..]) {
            row.set(lane, value);
        }
        let output = trace.call(req, input, grind_bits > 0, true);
        let challenge = E::new(output[0], output[1]);
        row.set_ext(&self.out, challenge);
        sponge.challenges += u64::from(chal);
        row.set(&self.sid_next, sponge.sid());
        row.set(&self.cid_next, sponge.cid());
        if grind_bits > 0 {
            assert_eq!(
                output[2] & ((1u64 << grind_bits) - 1),
                0,
                "the child's grind is a proof of work"
            );
            grind.fill(trace, req, grind_bits, &output);
        }
        sponge.last = Some((trace.push(self.table, row), trace.calls() - 1));
        sponge.state = output;
        sponge.pending.clear();
        sponge.prev_req = req;
        sponge.prev_chal = chal;
        challenge
    }

    /// End the child's transcript: its last permutation returns, and no row carries its capacity on.
    ///
    /// # Panics
    ///
    /// If scalars still wait, which the last permutation would not have absorbed.
    pub fn finish(&self, trace: &mut Trace, sponge: &Sponge) {
        assert!(sponge.pending.is_empty(), "every scalar absorbed");
        let (row, call) = sponge.last.expect("a transcript of at least one permutation");
        let row = trace.row_mut(self.table, row);
        row.set(&self.cont, 0);
        row.set(&self.last, 1);
        trace.call_mut(call).full = false;
    }
}
