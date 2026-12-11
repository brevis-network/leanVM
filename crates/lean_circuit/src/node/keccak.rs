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
//! The weights' rows (`weights`) derive both, a row a layer: the layer hands them its last challenge, the segment's
//! coordinate of its claim's point and where its bit position's point is on the point channel, and takes the two
//! numbers back in the same tuple.
//!
//! They need not be derived from 1600 weights (`BitWeights`).
//! A layer's weights are the transpose of Keccak's linear layer on a vector of rank one, a weight a lane times the
//! `eq` kernel of the bit position's point.
//! The linear layer permutes the lanes, rotates each lane's bits by a fixed shift and adds two columns' parities, one
//! shifted by a bit; so the weights' inner product with another vector of rank one is, a lane at a time, a
//! coefficient times the inner product of two `eq` kernels a fixed shift apart, which a carry over the six bits
//! gives.
//! The witness computes the two numbers that way and checks them against the native verifier's.

use verifier::circuit::{Count, Direction, Expr, TableBuilder, TableKind};

use super::gpow;
use verifier::keccak::along;
use verifier::keccak::{EMBED_BITS, LOCAL_BITS, LayerTrace, PACK, PRODUCT_BITS, RMFE_EMBED, RMFE_PROJECT};
use verifier::{E, K, KECCAK_PI, KECCAK_RC, KECCAK_RHO};

use super::ext::{Ext, assert_eq, define};
use super::gkr::Rounds;
use super::rounds::Plain;
use super::transcript::{Grind, Sponge, Tr};
use super::{Bus, Trace, g_inv, next_ids, row_ids};

/// Instance weights one tuple beside a layer's state carries.
const MU_SIDE: usize = 6;
/// Scalars a layer reads after its sumchecks: the state before chi at three shifts.
const SHIFTS: usize = 3;
/// The exponent the identifiers of the bit positions' points start from, a range a layer row: past every child's
/// identifiers, which are below `2^62`.
const LOCAL_IDS: u64 = (1 << 62) + (1 << 57);
/// The identifiers a layer row keeps for its bit position's point.
const LOCAL_RANGE: u64 = 16;
/// The exponent that sets a layer row's returns from the rounds' tables apart from other callers'.
const RET: u64 = 1 << 45;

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
    entries: [Expr; 2],
    after_pack: Ext,
    sigma: Ext,
    pack_counters: [Expr; 4],
    after_local: Ext,
    local_counters: [Expr; 2],
    shifts: [Ext; SHIFTS],
    projections: Vec<Ext>,
    instances: Ext,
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
    /// What each layer hands the weights' rows.
    pub layers: Vec<LayerPoint>,
    /// The last claim's instance weights and bit weights, which the inputs' opening reads.
    pub mu: Vec<E>,
    pub weights: BitWeights,
}

/// What a layer hands the weights' rows.
#[derive(Clone, Debug)]
pub struct LayerPoint {
    /// The identifier of the first coordinate of the bit position's point.
    pub point_id: u64,
    /// The bit position's point: six coordinates for the bit, five for the lane.
    pub local: Vec<E>,
    /// The layer's last challenge.
    pub beta: E,
    /// The segment's coordinate of the layer's claim's point.
    pub sigma: E,
}

/// Bits of a lane: the coordinates of a bit position's point that say which bit.
const LANE_LOG: usize = 6;
/// Lanes of a state.
const LANES: usize = 25;
/// Segments a state's rounds are committed in, and the rounds of one.
const SEGMENTS: usize = 2;
const DEPTH: usize = verifier::layout::KECCAK_DEPTH;

const _: () = assert!(SEGMENTS * DEPTH == KECCAK_RC.len() && LOCAL_BITS == LANE_LOG + 5);

/// `eq(point, z)` for every `z`, bit `k` of `z` against coordinate `k`: the native `eq_kernel`.
fn eq_kernel(point: &[E]) -> Vec<E> {
    let mut out = vec![E::ONE];
    for &r in point {
        let high: Vec<E> = out.iter().map(|&v| v * r).collect();
        for (v, h) in out.iter_mut().zip(&high) {
            *v += *h;
        }
        out.extend(high);
    }
    out
}

/// `sum_z eq(new, z) eq(old, (z + shift) mod 64)`: the inner product of two `eq` kernels a shift apart.
///
/// Adding the shift is an addition with a carry, bit by bit: the sum splits by the carry into bit `b`, and bit
/// `b` of `z` with that carry fixes bit `b` of `z + shift` and the carry out.
fn shifted_product(new: &[E], old: &[E], shift: u32) -> E {
    let mut by_carry = [E::ONE, E::ZERO];
    for (b, (&r_new, &r_old)) in new.iter().zip(old).enumerate() {
        let bit = (shift >> b & 1) as usize;
        let mut next = [E::ZERO; 2];
        for (carry, &so_far) in by_carry.iter().enumerate() {
            for z in 0..2 {
                let total = z + bit + carry;
                let pick = |r: E, one: bool| if one { r } else { E::ONE + r };
                next[total >> 1] += so_far * pick(r_new, z == 1) * pick(r_old, total & 1 == 1);
            }
        }
        by_carry = next;
    }
    // The carry out of the last bit is the reduction modulo 64.
    by_carry[0] + by_carry[1]
}

/// A claim's weights of a state's bit positions, without the 1600 of them.
#[derive(Clone, Debug)]
pub enum BitWeights {
    /// The first claim's: bit `z` of lane `l` weighs `lanes[l] x^z`.
    First {
        /// A weight a lane.
        lanes: Vec<E>,
    },
    /// A later claim's: the transpose of Keccak's linear layer on `lanes[l] eq(point, z)`.
    Later {
        /// A weight a lane, before the linear layer.
        lanes: Vec<E>,
        /// The point whose `eq` kernel weighs the bits of a lane, before the linear layer.
        point: Vec<E>,
    },
}

impl BitWeights {
    /// The first claim's, from the challenges that weigh the output's lanes.
    pub fn first(lane_challenges: &[E]) -> Self {
        Self::First {
            lanes: eq_kernel(lane_challenges)[..LANES].to_vec(),
        }
    }

    /// The weights' sum over the positions iota flips at layer `step`, under the segments' weights, which are
    /// `1 + sigma` and `sigma` for `sigma` the last coordinate of the claim's point.
    pub fn iota(&self, sigma: E, step: usize) -> E {
        let segments = [E::ONE + sigma, sigma];
        let mut total = E::ZERO;
        for (segment, &weight) in segments.iter().enumerate() {
            let constant = KECCAK_RC[DEPTH * (segment + 1) - step - 1];
            total += weight
                * match self {
                    // Lane 0 at the constant's bits: the constant itself, as an element of `K`.
                    Self::First { lanes } => lanes[0] * K(constant),
                    Self::Later { lanes, point } => {
                        let kernel = eq_kernel(point);
                        (0..64u32)
                            .filter(|z| constant >> z & 1 == 1)
                            .map(|z| {
                                // Lane 0 after the linear layer: itself, column 1's parity, and column 4's a bit on.
                                (0..LANES).fold(E::ZERO, |sum, lane| {
                                    let shift = match lane % 5 {
                                        _ if lane == 0 => 0,
                                        1 => 0,
                                        4 => 1,
                                        _ => return sum,
                                    };
                                    let at = (z + shift + KECCAK_RHO[lane]) % 64;
                                    sum + lanes[KECCAK_PI[lane]] * kernel[at as usize]
                                })
                            })
                            .fold(E::ZERO, |sum, term| sum + term)
                    }
                };
        }
        total
    }

    /// The weights' multilinear extension at the bit position's point `local`: six coordinates for the bit, then
    /// five for the lane.
    pub fn at(&self, local: &[E]) -> E {
        let (bit_point, lane_point) = local.split_at(LANE_LOG);
        let lane_kernel = eq_kernel(lane_point);
        match self {
            Self::First { lanes } => {
                let by_lane = (lanes.iter().zip(&lane_kernel)).fold(E::ZERO, |sum, (&w, &e)| sum + w * e);
                // `sum_z eq(point, z) x^z`, a factor a bit.
                let by_bit = (bit_point.iter().enumerate())
                    .fold(E::ONE, |product, (b, &r)| product * (E::ONE + r + r * K(1 << (1 << b))));
                by_lane * by_bit
            }
            Self::Later { lanes, point } => {
                let column = |x: usize| (0..5).fold(E::ZERO, |sum, y| sum + lane_kernel[x % 5 + 5 * y]);
                (0..LANES).fold(E::ZERO, |sum, lane| {
                    let x = lane % 5;
                    let shift = KECCAK_RHO[lane];
                    let own = (lane_kernel[lane] + column(x + 4)) * shifted_product(bit_point, point, shift);
                    let next = column(x + 1) * shifted_product(bit_point, point, shift + 1);
                    sum + lanes[KECCAK_PI[lane]] * (own + next)
                })
            }
        }
    }

    /// The weights' inner product with the vector of rank one `lane_weights[l] bits[z]`: what an opening reads of
    /// them, a weight a lane from the slots' kernel and a value a bit.
    ///
    /// It is the form `at` takes, the lanes' kernel and the bits' kernel in the place of the two arguments; `bits`
    /// is no kernel, so its products with the old kernel a shift apart are sums over the 64 bits.
    pub fn against(&self, lane_weights: &[E], bits: &[E]) -> E {
        match self {
            Self::First { lanes } => {
                let by_lane = (lanes.iter().zip(lane_weights)).fold(E::ZERO, |sum, (&w, &s)| sum + w * s);
                let by_bit = (bits.iter().enumerate()).fold(E::ZERO, |sum, (z, &bit)| sum + bit * K(1 << z));
                by_lane * by_bit
            }
            Self::Later { lanes, point } => {
                let kernel = eq_kernel(point);
                let shifted =
                    |shift: u32| (0..64).fold(E::ZERO, |sum, z| sum + bits[z] * kernel[(z + shift as usize) % 64]);
                let column = |x: usize| (0..5).fold(E::ZERO, |sum, y| sum + lane_weights[x % 5 + 5 * y]);
                (0..LANES).fold(E::ZERO, |sum, lane| {
                    let x = lane % 5;
                    let own = (lane_weights[lane] + column(x + 4)) * shifted(KECCAK_RHO[lane]);
                    let next = column(x + 1) * shifted(KECCAK_RHO[lane] + 1);
                    sum + lanes[KECCAK_PI[lane]] * (own + next)
                })
            }
        }
    }

    /// The next claim's weights, from the layer's bit position's point and its last challenge.
    pub fn next(local: &[E], beta: E) -> Self {
        let (bit_point, lane_point) = local.split_at(LANE_LOG);
        let kernel = eq_kernel(lane_point);
        let lanes = (0..LANES)
            .map(|lane| {
                let shifted = |k: usize| kernel[along(64 * lane, k) / 64];
                kernel[lane] + beta * (shifted(4) + beta * shifted(3))
            })
            .collect();
        Self::Later {
            lanes,
            point: bit_point.to_vec(),
        }
    }
}

/// The tuples that carry a claim's instance weights, on `channels`, to the row `id`.
pub fn mu_tuples(channels: &[K; 3], id: &Expr, mu: &[Ext]) -> Vec<Vec<Expr>> {
    mu.chunks(MU_SIDE)
        .enumerate()
        .map(|(k, weights)| {
            [
                vec![Expr::constant(channels[k]), id.clone()],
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
        // A row goes on or is its loop's last, and not both.
        t.constrain(&(&(&act + &cont) + &last));
        let mu: [Ext; PACK] = std::array::from_fn(|i| Ext::committed(&mut t, &format!("mu {i}")));
        let product: Vec<Ext> = (0..PRODUCT_BITS)
            .map(|c| Ext::committed(&mut t, &format!("product {c}")))
            .collect();
        let [iota, s, after_pack, after_local, at_local, beta] =
            ["iota", "s", "after pack", "after local", "at local", "beta"].map(|name| Ext::committed(&mut t, name));
        let entries: [Expr; 2] = t.committed_array("entry");
        let sigma = Ext::committed(&mut t, "sigma");
        let pack_counters: [Expr; 4] = t.committed_array("pack counter");
        let local_counters: [Expr; 2] = t.committed_array("local counter");
        let shifts: [Ext; SHIFTS] = std::array::from_fn(|k| Ext::committed(&mut t, &format!("t{k}")));

        // 1] The product polynomial's projection, each coefficient under the sum of the instance weights its bit
        // projects from, plus the iota term under all of them, is the claim.
        // An instance's projection of the polynomial, and the weights' sum, are cells: the check is then a product an
        // instance and one more.
        let projections: Vec<Ext> = (0..PACK)
            .map(|i| {
                let sum = (0..PRODUCT_BITS)
                    .filter(|c| RMFE_PROJECT[i] >> c & 1 == 1)
                    .fold(Ext::zero(), |sum, c| sum.plus(&product[c]));
                define(&mut t, &format!("projection {i}"), &sum)
            })
            .collect();
        let projected = (mu.iter().zip(&projections)).fold(Ext::zero(), |sum, (weight, projection)| {
            sum.plus(&weight.times(projection))
        });
        let instances = define(
            &mut t,
            "instances",
            &mu.iter().fold(Ext::zero(), |sum, weight| sum.plus(weight)),
        );
        assert_eq(&mut t, &projected.plus(&iota.times(&instances)), &value);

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
        for tuple in mu_tuples(&bus.kl_mu, &id, &mu) {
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
            Rounds::returned(bus, &caller, &after_pack, &pack_counters, &sigma),
        );
        // 4] The sumcheck over the bit position, of degree three. Its point goes to the point channel, where the
        // weights' row of the layer reads it.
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
        // The weights' row of the layer: what it needs of the layer, and the two numbers it derives, in one tuple
        // named by the caller and the layers left.
        t.push(
            "keccak layer: weights",
            [
                vec![c(bus.kw_pair), ret.clone(), cnt.clone(), local_point],
                beta.coords().to_vec(),
                sigma.coords().to_vec(),
                iota.coords().to_vec(),
                at_local.coords().to_vec(),
            ]
            .concat(),
        );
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
        for tuple in mu_tuples(&bus.kl_mu, &next_id, &mu_next) {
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
        // The last layer's instance weights are the last claim's, which the inputs' opening reads.
        for tuple in mu_tuples(&bus.kl_mu_end, &ret, &mu_next) {
            t.flush(
                Direction::Push,
                "keccak layer: last instance weights".into(),
                tuple,
                Some(&last),
            );
        }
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
            sigma,
            pack_counters,
            after_local,
            local_counters,
            shifts,
            projections,
            instances,
            at_local,
            factor,
            beta,
            horner,
            value_next,
        }
    }

    /// Walk the layers for the caller `ret`, from the first claim's `value`, `point`, instance weights `mu` and bit
    /// weights `weights`: the point is on the point channel from exponent `rd` on. `derived` holds what the native
    /// verifier derived of each layer.
    ///
    /// # Panics
    ///
    /// If a layer's checks do not hold on the values: the walk is not the native verifier's.
    #[allow(clippy::too_many_arguments)]
    pub fn walk(
        &self,
        rounds: &Rounds,
        plain: &Plain,
        tr: &Tr,
        grind: &Grind,
        trace: &mut Trace,
        sponge: &mut Sponge,
        next: &mut dyn FnMut() -> E,
        mut value: E,
        mut point: Vec<E>,
        mut mu: Vec<E>,
        mut weights: BitWeights,
        mut rd: u64,
        derived: &[LayerTrace],
        ret: u64,
    ) -> KeccakEnd {
        let len = point.len() as u64;
        let mut wr = rd + len;
        let grind_bits = verifier::grinding_bits(PRODUCT_BITS as u128 - 1);
        let mut layers = Vec::with_capacity(derived.len());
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
            let projections: Vec<E> = (0..PACK)
                .map(|i| {
                    (0..PRODUCT_BITS)
                        .filter(|c| RMFE_PROJECT[i] >> c & 1 == 1)
                        .fold(E::ZERO, |sum, c| sum + product[c])
                })
                .collect();
            let projected = (mu.iter().zip(&projections)).fold(E::ZERO, |sum, (&weight, &p)| sum + weight * p);
            let instances = mu.iter().fold(E::ZERO, |sum, &weight| sum + weight);
            for (column, &projection) in self.projections.iter().zip(&projections) {
                row.set_ext(column, projection);
            }
            row.set_ext(&self.instances, instances);
            assert_eq!(
                projected + native.iota * instances,
                value,
                "layer {layer}: the product's projection"
            );
            let sigma = *point.last().expect("a point of a pack and a segment");
            row.set_ext(&self.sigma, sigma);
            assert_eq!(
                weights.iota(sigma, layer),
                native.iota,
                "layer {layer}: the weights at iota's bits"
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
            assert_eq!(
                weights.at(&local),
                native.at_local,
                "layer {layer}: the weights at the bit position"
            );
            let beta = tr.challenge(grind, trace, sponge);
            weights = BitWeights::next(&local, beta);
            layers.push(LayerPoint {
                point_id: gpow(local_point).0,
                local,
                beta,
                sigma,
            });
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
            layers,
            mu,
            weights,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn generator() -> impl FnMut() -> E {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            E::new(state, state.rotate_left(29))
        }
    }

    /// The carry over the bits gives the inner product of two kernels a shift apart, at every shift.
    #[test]
    fn a_shifted_product_is_its_sum() {
        let mut next = generator();
        let new: Vec<E> = (0..LANE_LOG).map(|_| next()).collect();
        let old: Vec<E> = (0..LANE_LOG).map(|_| next()).collect();
        let (kernel_new, kernel_old) = (eq_kernel(&new), eq_kernel(&old));
        for shift in 0..130u32 {
            let direct = (0..64).fold(E::ZERO, |sum, z| {
                sum + kernel_new[z] * kernel_old[(z + shift as usize) % 64]
            });
            assert_eq!(shifted_product(&new, &old, shift % 64), direct, "shift {shift}");
        }
    }
}
