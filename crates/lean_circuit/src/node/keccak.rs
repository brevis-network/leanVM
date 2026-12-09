//! The Keccak reduction's layers in the node: a row a layer.
//!
//! A layer takes a claim on the states some rounds below the committed outputs to one a round further down.
//! It reads the product polynomial and checks its projection against the claim, draws the point `s` a pack becomes
//! one field element at, runs a sumcheck over the pack and the segment and one over the bit position, reads the three
//! values the state before chi takes there, checks them against what the sumchecks left, and folds them by a last
//! challenge into the next claim.
//!
//! A claim also carries a weight for each of a state's 1600 bit positions.
//! The row does not hold them: it holds the two numbers a layer needs of them, their sum over the positions iota
//! flips and their multilinear extension at the bit position's point.
//! **Both are free values for now**, until the rows that derive them from the layer before exist; the witness takes
//! them from the native verifier.

use verifier::circuit::{Count, Direction, Expr, TableBuilder, TableKind, gpow};
use verifier::keccak::{EMBED_BITS, LOCAL_BITS, LayerTrace, PACK, PRODUCT_BITS, RMFE_EMBED, RMFE_PROJECT};
use verifier::{E, K};

use super::ext::{Ext, assert_eq, define};
use super::gkr::Rounds;
use super::rounds::Plain;
use super::transcript::{Grind, Sponge, Tr};
use super::{Bus, Sink, Trace, g_inv, next_ids, row_ids};

/// Instance weights one tuple beside a layer's state carries.
const MU_SIDE: usize = 6;
/// Scalars a layer reads after its sumchecks: the state before chi at three shifts.
const SHIFTS: usize = 3;
/// The exponent the identifiers of the bit positions' points start from, a range a layer row.
const LOCAL_IDS: u64 = 1 << 49;
/// The identifiers a layer row keeps for its bit position's point.
const LOCAL_RANGE: u64 = 16;
/// The exponent that sets a layer row's returns from the rounds' tables apart from other callers'.
const RET: u64 = 1 << 45;
/// The exponent that sets a layer row's return from the point sink apart from other callers'.
const SINK_RET: u64 = 1 << 44;

const _: () = assert!(LOCAL_BITS as u64 <= LOCAL_RANGE && PACK.div_ceil(MU_SIDE) == 3);

/// The layers' table.
#[derive(Clone, Debug)]
pub struct KeccakLayers {
    /// Its index among the circuit's tables.
    pub table: usize,
    value: Ext,
    sid: Expr,
    cid: Expr,
    rd: Expr,
    wr: Expr,
    cnt: Expr,
    len: Expr,
    ret: Expr,
    act: Expr,
    cont: Expr,
    last: Expr,
    mu: [Ext; PACK],
    product: Vec<Ext>,
    iota: Ext,
    s: Ext,
    /// `s^2` to `s^(PRODUCT_BITS - 1)`.
    powers: Vec<Ext>,
    at_s: Ext,
    entries: [Expr; 3],
    after_pack: Ext,
    pack_counters: [Expr; 4],
    after_local: Ext,
    local_counters: [Expr; 2],
    shifts: [Ext; SHIFTS],
    at_local: Ext,
    factor: Ext,
    beta: Ext,
    horner: Ext,
    value_next: Ext,
}

/// What the layers leave: the last claim's value and its point, with its first identifier's exponent.
#[derive(Clone, Debug)]
pub struct KeccakEnd {
    /// The last claim's value.
    pub value: E,
    /// The last claim's point.
    pub point: Vec<E>,
    /// The exponent of the identifier of the point's first coordinate.
    pub point_exponent: u64,
}

/// The tuples that carry a claim's instance weights beside a layer's state, to the row `id`.
pub fn mu_tuples(bus: &Bus, id: &Expr, mu: &[Ext]) -> Vec<Vec<Expr>> {
    mu.chunks(MU_SIDE)
        .enumerate()
        .map(|(k, weights)| {
            [
                vec![Expr::constant(bus.kl_mu[k]), id.clone()],
                weights.iter().flat_map(Ext::coords).collect(),
            ]
            .concat()
        })
        .collect()
}

/// The instance weights a layer leaves, from the powers of its `s`: `mu_i` sums the powers the embedding of
/// instance `i` has a bit at.
fn instance_weights<T: Clone>(powers: &[T], zero: T, plus: impl Fn(&T, &T) -> T) -> Vec<T> {
    RMFE_EMBED
        .iter()
        .map(|&embedding| {
            (0..EMBED_BITS)
                .filter(|b| embedding >> b & 1 == 1)
                .fold(zero.clone(), |sum, b| plus(&sum, &powers[b]))
        })
        .collect()
}

impl KeccakLayers {
    /// The table, of `rows` layers.
    #[allow(clippy::too_many_lines)]
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let grind_bits = verifier::grinding_bits(PRODUCT_BITS as u128 - 1);
        assert!(grind_bits > 0, "the point `s` is drawn under a grind");
        let mut t = TableBuilder::new("node keccak layers", rows);
        let value = Ext::committed(&mut t, "value");
        let [sid, cid, rd, wr, cnt, len, ret, act] =
            ["sid", "cid", "rd", "wr", "cnt", "len", "ret", "act"].map(|name| t.committed(name));
        let [cont, last] = ["cont", "last"].map(|name| t.boolean(name));
        let mu: [Ext; PACK] = std::array::from_fn(|i| Ext::committed(&mut t, &format!("mu {i}")));
        let product: Vec<Ext> = (0..PRODUCT_BITS)
            .map(|c| Ext::committed(&mut t, &format!("product {c}")))
            .collect();
        let [iota, s, after_pack, after_local, at_local, beta] =
            ["iota", "s", "after pack", "after local", "at local", "beta"].map(|name| Ext::committed(&mut t, name));
        let entries: [Expr; 3] = t.committed_array("entry");
        let pack_counters: [Expr; 4] = t.committed_array("pack counter");
        let local_counters: [Expr; 2] = t.committed_array("local counter");
        let shifts: [Ext; SHIFTS] = std::array::from_fn(|k| Ext::committed(&mut t, &format!("t{k}")));

        // 1] The product polynomial's projection, each coefficient under the sum of the instance weights its bit
        // projects from, plus the iota term under all of them, is the claim.
        let projected = product.iter().enumerate().fold(Ext::zero(), |sum, (c, coefficient)| {
            let functional = (0..PACK)
                .filter(|&i| RMFE_PROJECT[i] >> c & 1 == 1)
                .fold(Ext::zero(), |f, i| f.plus(&mu[i]));
            sum.plus(&coefficient.times(&functional))
        });
        let weights = mu.iter().fold(Ext::zero(), |sum, weight| sum.plus(weight));
        assert_eq(&mut t, &projected.plus(&iota.times(&weights)), &value);

        // 2] The polynomial at `s`, by the powers of `s`, which also give the next instance weights.
        let mut all = vec![Ext::base(&act), s.clone()];
        let mut powers = Vec::with_capacity(PRODUCT_BITS - 2);
        for b in 2..PRODUCT_BITS {
            let power = define(&mut t, &format!("s^{b}"), &all[b - 1].times(&s));
            powers.push(power.clone());
            all.push(power);
        }
        let at_point = product[1..]
            .iter()
            .zip(&all[1..])
            .fold(product[0].clone(), |sum, (coefficient, power)| {
                sum.plus(&coefficient.times(power))
            });
        let at_s = define(&mut t, "at s", &at_point);
        let mu_next = instance_weights(&all, Ext::zero(), Ext::plus);
        let kappa = mu_next.iter().fold(Ext::zero(), |sum, weight| sum.plus(weight));

        // 5] The three values against what the sumchecks left, under the bit weights' value at the point.
        let [t0, t1, t2] = &shifts;
        let factor = define(&mut t, "factor", &kappa.times(t0).plus(&kappa.plus(t1).times(t2)));
        assert_eq(&mut t, &at_local.times(&factor), &after_local);
        // 6] The next claim, quadratic in `beta`.
        let horner = define(&mut t, "beta horner", &t1.plus(&beta.times(t2)));
        let value_next = define(&mut t, "value'", &t0.plus(&beta.times(&horner)));
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let local_point = t.structure("local point", row_ids(LOCAL_IDS, LOCAL_RANGE));
        let caller = &id * gpow(RET);
        t.pull(
            "keccak layer: state",
            [
                vec![c(bus.kl_wire), id.clone()],
                value.coords().to_vec(),
                vec![
                    sid.clone(),
                    cid.clone(),
                    rd.clone(),
                    wr.clone(),
                    cnt.clone(),
                    len.clone(),
                    ret.clone(),
                    act.clone(),
                ],
            ]
            .concat(),
        );
        for tuple in mu_tuples(bus, &id, &mu) {
            t.pull("keccak layer: instance weights", tuple);
        }
        for (k, coefficient) in product.iter().enumerate() {
            t.pull(
                format!("keccak layer: product {k}"),
                [
                    vec![c(bus.scalar), &sid * gpow(k as u64)],
                    coefficient.coords().to_vec(),
                ]
                .concat(),
            );
        }
        // The grind's nonce follows the product; `s` is the challenge its permutation gives.
        let sid_s = &sid * gpow(PRODUCT_BITS as u64 + 1);
        t.pull(
            "keccak layer: s",
            [
                vec![c(bus.challenge), cid.clone(), sid_s.clone()],
                s.coords().to_vec(),
                vec![c(gpow(u64::from(grind_bits)))],
            ]
            .concat(),
        );
        // 3] The sumcheck over the pack and the segment: a round a coordinate of the claim's point, of degree two.
        t.push(
            "keccak layer: pack sumcheck",
            Rounds::call(
                bus,
                &entries[0],
                &at_s,
                sid_s,
                &cid * gpow(1),
                rd.clone(),
                wr.clone(),
                len.clone(),
                Expr::one(),
                &caller,
            ),
        );
        t.pull(
            "keccak layer: pack sumcheck return",
            Rounds::returned(bus, &caller, &after_pack, &pack_counters),
        );
        // 4] The sumcheck over the bit position, of degree three. Its point goes to the point channel; a sink takes
        // it off until the rows that read it exist.
        t.push(
            "keccak layer: local sumcheck",
            Plain::call(
                bus,
                &entries[1],
                &after_pack,
                pack_counters[0].clone(),
                pack_counters[1].clone(),
                local_point.clone(),
                c(gpow(LOCAL_BITS as u64)),
                Expr::one(),
                &caller,
            ),
        );
        t.pull(
            "keccak layer: local sumcheck return",
            Plain::returned(bus, &caller, &after_local, &local_counters[0], &local_counters[1]),
        );
        let sink = &id * gpow(SINK_RET);
        t.push(
            "keccak layer: local point",
            vec![
                c(bus.zs_wire),
                entries[2].clone(),
                local_point,
                c(gpow(LOCAL_BITS as u64)),
                sink.clone(),
                Expr::one(),
            ],
        );
        t.pull("keccak layer: local point return", vec![c(bus.zs_ret), sink]);
        for (k, shift) in shifts.iter().enumerate() {
            t.pull(
                format!("keccak layer: t{k}"),
                [
                    vec![c(bus.scalar), &local_counters[0] * gpow(k as u64)],
                    shift.coords().to_vec(),
                ]
                .concat(),
            );
        }
        let sid_next = &local_counters[0] * gpow(SHIFTS as u64);
        t.pull(
            "keccak layer: beta",
            [
                vec![c(bus.challenge), local_counters[1].clone(), sid_next.clone()],
                beta.coords().to_vec(),
                vec![Expr::one()],
            ]
            .concat(),
        );
        // The next layer reads this one's point where this one wrote it, and writes its own past it.
        let after = [sid_next, &local_counters[1] * gpow(1), pack_counters[2].clone()];
        t.flush(
            Direction::Push,
            "keccak layer: next state".into(),
            [
                vec![c(bus.kl_wire), next_id.clone()],
                value_next.coords().to_vec(),
                after.to_vec(),
                vec![
                    pack_counters[3].clone(),
                    &cnt * g_inv(),
                    len.clone(),
                    ret.clone(),
                    act.clone(),
                ],
            ]
            .concat(),
            Some(&cont),
        );
        for tuple in mu_tuples(bus, &next_id, &mu_next) {
            t.flush(
                Direction::Push,
                "keccak layer: next instance weights".into(),
                tuple,
                Some(&cont),
            );
        }
        t.flush(
            Direction::Push,
            "keccak layer: return".into(),
            [
                vec![c(bus.kl_ret), ret.clone()],
                value_next.coords().to_vec(),
                after.to_vec(),
            ]
            .concat(),
            Some(&last),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            value,
            sid,
            cid,
            rd,
            wr,
            cnt,
            len,
            ret,
            act,
            cont,
            last,
            mu,
            product,
            iota,
            s,
            powers,
            at_s,
            entries,
            after_pack,
            pack_counters,
            after_local,
            local_counters,
            shifts,
            at_local,
            factor,
            beta,
            horner,
            value_next,
        }
    }

    /// Walk the layers for the caller `ret`, from the first claim's `value`, `point` and instance weights `mu`: the
    /// point is on the point channel from exponent `rd` on. `derived` holds what the native verifier derived of each
    /// layer.
    ///
    /// # Panics
    ///
    /// If a layer's checks do not hold on the values: the walk is not the native verifier's.
    #[allow(clippy::too_many_arguments)]
    pub fn walk(
        &self,
        rounds: &Rounds,
        plain: &Plain,
        sink: &Sink,
        tr: &Tr,
        grind: &Grind,
        trace: &mut Trace,
        sponge: &mut Sponge,
        next: &mut dyn FnMut() -> E,
        mut value: E,
        mut point: Vec<E>,
        mut mu: Vec<E>,
        mut rd: u64,
        derived: &[LayerTrace],
        ret: u64,
    ) -> KeccakEnd {
        let len = point.len() as u64;
        let mut wr = rd + len;
        let grind_bits = verifier::grinding_bits(PRODUCT_BITS as u128 - 1);
        for (layer, native) in derived.iter().enumerate() {
            let left = derived.len() - layer;
            let z = trace.len(self.table) as u64;
            let caller = gpow(RET + z).0;
            let mut row = trace.row(self.table);
            row.set_ext(&self.value, value);
            row.set(&self.sid, sponge.sid());
            row.set(&self.cid, sponge.cid());
            row.set(&self.rd, gpow(rd).0);
            row.set(&self.wr, gpow(wr).0);
            row.set(&self.cnt, gpow(left as u64).0);
            row.set(&self.len, gpow(len).0);
            row.set(&self.ret, ret);
            row.set(&self.act, 1);
            row.set(&self.cont, u64::from(left > 1));
            row.set(&self.last, u64::from(left == 1));
            for (column, &weight) in self.mu.iter().zip(&mu) {
                row.set_ext(column, weight);
            }
            let mut read = |trace: &mut Trace, sponge: &mut Sponge| {
                let scalar = next();
                tr.absorb(grind, trace, sponge, scalar, false);
                scalar
            };

            // The product polynomial, its projection, and the polynomial at `s`.
            let product: Vec<E> = (0..PRODUCT_BITS).map(|_| read(trace, sponge)).collect();
            let projected = product.iter().enumerate().fold(E::ZERO, |sum, (c, &coefficient)| {
                let functional = (0..PACK)
                    .filter(|&i| RMFE_PROJECT[i] >> c & 1 == 1)
                    .fold(E::ZERO, |f, i| f + mu[i]);
                sum + coefficient * functional
            });
            let weights = mu.iter().fold(E::ZERO, |sum, &weight| sum + weight);
            assert_eq!(
                projected + native.iota * weights,
                value,
                "layer {layer}: the product's projection"
            );
            for (column, &coefficient) in self.product.iter().zip(&product) {
                row.set_ext(column, coefficient);
            }
            row.set_ext(&self.iota, native.iota);
            let nonce = next();
            let s = tr.grind(grind, trace, sponge, nonce, grind_bits);
            row.set_ext(&self.s, s);
            let mut all = vec![E::ONE, s];
            for b in 2..PRODUCT_BITS {
                all.push(all[b - 1] * s);
                row.set_ext(&self.powers[b - 2], all[b]);
            }
            let mut claim = product.iter().zip(&all).fold(E::ZERO, |sum, (&c, &p)| sum + c * p);
            row.set_ext(&self.at_s, claim);
            mu = instance_weights(&all, E::ZERO, |a, b| *a + *b);
            let kappa = mu.iter().fold(E::ZERO, |sum, &weight| sum + weight);

            // The two sumchecks.
            row.set(&self.entries[0], gpow(trace.len(rounds.table) as u64).0);
            point = rounds.walk(tr, grind, trace, sponge, next, &mut claim, &point, true, rd, wr, caller);
            assert_eq!(claim, native.after_pack, "layer {layer}: the pack sumcheck");
            row.set_ext(&self.after_pack, claim);
            (rd, wr) = (rd + len, wr + len);
            for (column, counter) in self
                .pack_counters
                .iter()
                .zip([sponge.sid(), sponge.cid(), gpow(rd).0, gpow(wr).0])
            {
                row.set(column, counter);
            }
            let local_point = LOCAL_IDS + LOCAL_RANGE * z;
            row.set(&self.entries[1], gpow(trace.len(plain.table) as u64).0);
            let local = plain.walk(
                tr,
                grind,
                trace,
                sponge,
                next,
                &mut claim,
                LOCAL_BITS,
                true,
                local_point,
                caller,
            );
            assert_eq!(claim, native.after_local, "layer {layer}: the bit position's sumcheck");
            row.set_ext(&self.after_local, claim);
            row.set(&self.local_counters[0], sponge.sid());
            row.set(&self.local_counters[1], sponge.cid());
            row.set(&self.entries[2], gpow(trace.len(sink.at.table) as u64).0);
            sink.walk(trace, local_point, &local, gpow(SINK_RET + z).0);

            // The three values, the check, and the next claim.
            let mut read = |trace: &mut Trace, sponge: &mut Sponge| {
                let scalar = next();
                tr.absorb(grind, trace, sponge, scalar, false);
                scalar
            };
            let shifts: [E; SHIFTS] = std::array::from_fn(|_| read(trace, sponge));
            let factor = kappa * shifts[0] + (kappa + shifts[1]) * shifts[2];
            assert_eq!(
                native.at_local * factor,
                claim,
                "layer {layer}: the values at the bit position"
            );
            let beta = tr.challenge(grind, trace, sponge);
            let horner = shifts[1] + beta * shifts[2];
            value = shifts[0] + beta * horner;
            for (column, &shift) in self.shifts.iter().zip(&shifts) {
                row.set_ext(column, shift);
            }
            row.set_ext(&self.at_local, native.at_local);
            row.set_ext(&self.factor, factor);
            row.set_ext(&self.beta, beta);
            row.set_ext(&self.horner, horner);
            row.set_ext(&self.value_next, value);
            trace.push(self.table, row);
        }
        KeccakEnd {
            value,
            point,
            point_exponent: rd,
        }
    }
}
