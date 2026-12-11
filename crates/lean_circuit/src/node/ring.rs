//! The ring switch's target in the node: a row a slice.
//!
//! The Keccak reduction's inputs' opening leaves 64 slices `s_i` of a committed word.
//! The ring switch draws a map `Phi(v) = sum_p f_p Psi(v)^(2^(8p))`, with `Psi(v) = sum_b g_b v^(2^b)`, of eight `f`
//! and eight `g`, and takes `T = sum_i x^i Phi(s_i)` as the one claim that stands for the 64.
//!
//! A row reads its slice, squares it seven times for `Psi`, squares `Psi` 56 times for the eight powers `Phi` takes,
//! and adds `Phi` to the target by Horner in `x`: the rows go from the last slice to the first.
//! The sixteen challenges ride beside the state.
//! The row hands its slice to the openings' row, which checks the slices against the reduction's last claim.
//!
//! The same 64 rows hold the map's coefficients as a sum of Frobenius powers, `Phi(v) = sum_k c_k v^(2^k)` with
//! `c_(8p+b) = f_p g_b^(2^(8p))`: row `8p + b` squares eight times what row `8(p-1) + b` holds.
//! The claim's weight at the point WHIR ends on is `sum_k c_k A_k`, the `A_k` the products the weight's rows hand
//! over (`ring_weight`), a row a `k`.

use verifier::circuit::{Count, Direction, Expr, Structure, TableBuilder, TableKind};

use super::gpow;
use verifier::layout::K_BITS;
use verifier::{E, K};

use super::ext::{Ext, define};
use super::{Bus, Trace, g_inv, next_ids, row_ids};

/// The challenges in a row of the map: eight `f`, then eight `g`.
pub const MAP: usize = 8;
/// Challenges a tuple beside the state carries.
const SIDE: usize = 7;
/// The log of a child's rows: one a slice.
const GROUP_LOG: usize = K_BITS.trailing_zeros() as usize;

const _: () = assert!(K_BITS == 1 << GROUP_LOG && 2 * MAP <= 3 * SIDE);

/// The ring switch's table.
#[derive(Clone, Debug)]
pub struct Ring {
    /// Its index among the circuit's tables.
    pub table: usize,
    ret: Expr,
    sid: Expr,
    act: Expr,
    target: Ext,
    challenges: Vec<Ext>,
    slice: Ext,
    squares: Vec<Ext>,
    psi: Ext,
    powers: Vec<Ext>,
    phi: Ext,
    /// `g_b^(2^(8(p-1)))` from the row eight before, its eight squares, and the row's own `g_b^(2^(8p))`.
    lifted_in: Ext,
    lifts: Vec<Ext>,
    lifted: Ext,
    /// The row's `f_p`, its coefficient, the product it weighs, and the weight before and after.
    scale: Ext,
    coefficient: Ext,
    product: Ext,
    weight: Ext,
    weight_next: Ext,
}

impl Ring {
    /// The table, of `rows` rows: 64 a child.
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::with_height("node ring switch", rows, GROUP_LOG);
        let [ret, sid, act] = ["ret", "sid", "act"].map(|name| t.committed(name));
        let [target, slice] = ["target", "slice"].map(|name| Ext::committed(&mut t, name));
        let challenges: Vec<Ext> = (0..2 * MAP)
            .map(|j| Ext::committed(&mut t, &format!("{} {}", if j < MAP { "f" } else { "g" }, j % MAP)))
            .collect();
        let (f, g) = challenges.split_at(MAP);
        // `Psi` of the slice, over its first eight Frobenius powers.
        let mut squares = Vec::with_capacity(MAP - 1);
        let mut power = slice.clone();
        let mut sum = g[0].times(&slice);
        for b in 1..MAP {
            power = define(&mut t, &format!("slice^2^{b}"), &power.times(&power));
            sum = sum.plus(&g[b].times(&power));
            squares.push(power.clone());
        }
        let psi = define(&mut t, "psi", &sum);
        // `Phi`, over `Psi`'s every eighth Frobenius power.
        let mut powers = Vec::with_capacity(MAP * (MAP - 1));
        let mut power = psi.clone();
        let mut sum = f[0].times(&psi);
        for p in 1..MAP {
            for step in 0..MAP {
                power = define(
                    &mut t,
                    &format!("psi^2^{}", MAP * (p - 1) + step + 1),
                    &power.times(&power),
                );
                powers.push(power.clone());
            }
            sum = sum.plus(&f[p].times(&power));
        }
        let phi = define(&mut t, "phi", &sum);
        // The target by Horner in `x`, the field's generator.
        let target_next = target.times_base(&Expr::constant(K(2))).plus(&phi);

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        // A row's place in its child's 64 says which slice it is: the last first.
        let by_place = |f: &dyn Fn(usize) -> u64| -> Structure {
            let values: Vec<K> = (0..K_BITS).map(|place| K(f(place))).collect();
            Structure::by_low_bits(&values)
        };
        let index = t.structure("slice index", by_place(&|place| (K_BITS - 1 - place) as u64));
        let not_end = t.structure("not end", by_place(&|place| u64::from(place + 1 < K_BITS)));
        let end = t.structure("end", by_place(&|place| u64::from(place + 1 == K_BITS)));

        // The coefficient of the row's own power, `k = 8p + b` its place: `f_p g_b^(2^(8p))`.
        // The first eight rows hold `g_b`; a later row squares eight times what the row eight before holds.
        let k = t.structure("power index", by_place(&|place| place as u64));
        let first_rows = t.structure("first eight", by_place(&|place| u64::from(place < MAP)));
        let later_rows = t.structure("past the first eight", by_place(&|place| u64::from(place >= MAP)));
        let hands_on = t.structure(
            "before the last eight",
            by_place(&|place| u64::from(place + MAP < K_BITS)),
        );
        let [lifted_in, lifted, weight, product] =
            ["lifted in", "lifted", "weight", "product"].map(|name| Ext::committed(&mut t, name));
        for limb in lifted_in.coords() {
            t.constrain(&(&first_rows * &limb));
        }
        let mut lifts = Vec::with_capacity(MAP);
        let mut power = lifted_in.clone();
        for step in 0..MAP {
            power = define(&mut t, &format!("lift {step}"), &power.times(&power));
            lifts.push(power.clone());
        }
        let mut own = power.times_base(&later_rows);
        let mut picked = Ext::zero();
        for j in 0..MAP {
            let is_b = t.structure(format!("g {j}"), by_place(&|place| u64::from(place == j)));
            let is_p = t.structure(format!("f {j}"), by_place(&|place| u64::from(place / MAP == j)));
            own = own.plus(&g[j].times_base(&is_b));
            picked = picked.plus(&f[j].times_base(&is_p));
        }
        for limb in lifted.plus(&own).coords() {
            t.constrain(&limb);
        }
        let scale = define(&mut t, "scale", &picked);
        let coefficient = define(&mut t, "coefficient", &scale.times(&lifted));
        let weight_next = define(&mut t, "weight'", &weight.plus(&coefficient.times(&product)));

        let state = |id: Expr, sid: Expr, target: &Ext, weight: &Ext| {
            [
                vec![c(bus.ring_wire), id, ret.clone(), sid, act.clone()],
                target.coords().to_vec(),
                weight.coords().to_vec(),
            ]
            .concat()
        };
        t.pull("ring switch: state", state(id.clone(), sid.clone(), &target, &weight));
        // The row eight on takes the row's lifted challenge, by its identifier.
        let eight_on = t.structure("id eight on", row_ids(MAP as u64, 1));
        t.flush(
            Direction::Pull,
            "ring switch: lifted".into(),
            [vec![c(bus.ring_g), id.clone()], lifted_in.coords().to_vec()].concat(),
            Some(&later_rows),
        );
        t.flush(
            Direction::Push,
            "ring switch: lifted on".into(),
            [vec![c(bus.ring_g), eight_on], lifted.coords().to_vec()].concat(),
            Some(&hands_on),
        );
        t.pull(
            "ring switch: weight's product",
            super::ring_weight::RingWeight::product(bus, &ret, k, &product),
        );
        for tuple in Self::side(bus, &id, &challenges) {
            t.pull("ring switch: map", tuple);
        }
        t.pull(
            "ring switch: slice",
            [vec![c(bus.scalar), sid.clone()], slice.coords().to_vec()].concat(),
        );
        t.push("ring switch: slice out", Self::slice(bus, &ret, index, &slice));
        t.flush(
            Direction::Push,
            "ring switch: next state".into(),
            state(next_id.clone(), &sid * g_inv(), &target_next, &weight_next),
            Some(&not_end),
        );
        for tuple in Self::side(bus, &next_id, &challenges) {
            t.flush(Direction::Push, "ring switch: next map".into(), tuple, Some(&not_end));
        }
        t.flush(
            Direction::Push,
            "ring switch: return".into(),
            Self::returned(bus, &ret, &target_next, &weight_next),
            Some(&end),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            ret,
            sid,
            act,
            target,
            challenges,
            slice,
            squares,
            psi,
            powers,
            phi,
            lifted_in,
            lifts,
            lifted,
            scale,
            coefficient,
            product,
            weight,
            weight_next,
        }
    }

    /// The tuples that carry the map's challenges, `f` then `g`, beside the state of the row `id`.
    pub fn side(bus: &Bus, id: &Expr, challenges: &[Ext]) -> Vec<Vec<Expr>> {
        challenges
            .chunks(SIDE)
            .enumerate()
            .map(|(k, chunk)| {
                [
                    vec![Expr::constant(bus.ring_side[k]), id.clone()],
                    chunk.iter().flat_map(Ext::coords).collect(),
                ]
                .concat()
            })
            .collect()
    }

    /// The tuple that calls a child's rows at `entry` for the caller `ret`: `sid` is the last slice's index among
    /// the transcript's scalars.
    pub fn call(bus: &Bus, entry: &Expr, ret: &Expr, sid: Expr) -> Vec<Expr> {
        vec![
            Expr::constant(bus.ring_wire),
            entry.clone(),
            ret.clone(),
            sid,
            Expr::one(),
            Expr::zero(),
            Expr::zero(),
            Expr::zero(),
            Expr::zero(),
        ]
    }

    /// The tuple the rows return to the caller `ret`: the target, and the claim's weight at the point WHIR ends on.
    pub fn returned(bus: &Bus, ret: &Expr, target: &Ext, weight: &Ext) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.ring_ret), ret.clone()],
            target.coords().to_vec(),
            weight.coords().to_vec(),
        ]
        .concat()
    }

    /// The tuple that hands slice `index` of the caller `ret` to the row that checks the slices.
    pub fn slice(bus: &Bus, ret: &Expr, index: Expr, slice: &Ext) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.ring_slice), ret.clone(), index],
            slice.coords().to_vec(),
        ]
        .concat()
    }

    /// Walk a child's rows for the caller `ret`: `slices` are the 64 slices, the first read at the scalar `sid`, `f`
    /// and `g` the map's challenges, and `products` what the weight's rows hand over, a power each.
    /// Returns the target and the weight.
    #[allow(clippy::too_many_arguments)]
    pub fn walk(
        &self,
        trace: &mut Trace,
        ret: u64,
        slices: &[E],
        sid: u64,
        f: &[E],
        g: &[E],
        products: &[E],
    ) -> (E, E) {
        assert_eq!(slices.len(), K_BITS, "a slice a bit of a word");
        assert_eq!(
            trace.len(self.table) % K_BITS,
            0,
            "a child's rows start at a multiple of 64"
        );
        let mut target = E::ZERO;
        let mut weight = E::ZERO;
        let mut lifted = vec![E::ZERO; K_BITS];
        for (place, (i, &slice)) in slices.iter().enumerate().rev().enumerate() {
            let mut row = trace.row(self.table);
            // The coefficient of the power the row's place is.
            let (p, b) = (place / MAP, place % MAP);
            if p == 0 {
                lifted[place] = g[b];
            } else {
                let mut power = lifted[place - MAP];
                row.set_ext(&self.lifted_in, power);
                for column in &self.lifts {
                    power = power.square();
                    row.set_ext(column, power);
                }
                lifted[place] = power;
            }
            let coefficient = f[p] * lifted[place];
            row.set_ext(&self.lifted, lifted[place]);
            row.set_ext(&self.scale, f[p]);
            row.set_ext(&self.coefficient, coefficient);
            row.set_ext(&self.product, products[place]);
            row.set_ext(&self.weight, weight);
            weight += coefficient * products[place];
            row.set_ext(&self.weight_next, weight);
            row.set(&self.ret, ret);
            row.set(&self.sid, (K(sid) * gpow(i as u64)).0);
            row.set(&self.act, 1);
            row.set_ext(&self.target, target);
            for (column, &challenge) in self.challenges.iter().zip(f.iter().chain(g)) {
                row.set_ext(column, challenge);
            }
            row.set_ext(&self.slice, slice);
            let mut power = slice;
            let mut psi = g[0] * slice;
            for (b, column) in self.squares.iter().enumerate() {
                power = power.square();
                psi += g[b + 1] * power;
                row.set_ext(column, power);
            }
            row.set_ext(&self.psi, psi);
            let mut power = psi;
            let mut phi = f[0] * psi;
            for (j, column) in self.powers.iter().enumerate() {
                power = power.square();
                row.set_ext(column, power);
                if (j + 1) % MAP == 0 {
                    phi += f[(j + 1) / MAP] * power;
                }
            }
            row.set_ext(&self.phi, phi);
            target = target * K(2) + phi;
            trace.push(self.table, row);
        }
        (target, weight)
    }
}
