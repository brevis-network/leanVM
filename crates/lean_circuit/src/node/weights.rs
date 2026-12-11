//! A Keccak claim's bit weights in the node: a row a layer, the two numbers the layer needs of them.
//!
//! The rows never hold a claim's 1600 weights (`keccak::BitWeights` says why they need not).
//! A row holds the weight of each lane, the `eq` kernel of the lanes' coordinates, and, for each shift a lane's
//! rotation asks for, the inner product of the two bit kernels that shift apart, by a carry over the bits.
//! The shifts share their low bits' states, as the prefixes of a tree.
//!
//! A child takes sixteen rows, so a row's index says which layer it is, and the round constants' bits, which iota
//! reads, are structure columns.
//! Row 0 expands the challenges that weigh the output's lanes: the first claim's lane weights, by the columns every
//! row turns its lanes' coordinates into weights with.
//! Rows 1 to 12 are the layers, the first by the first claim's own formulas.
//! The others are idle.

use verifier::circuit::{Count, Direction, Expr, Structure, TableBuilder, TableKind};

use super::gpow;
use verifier::keccak::along;
use verifier::{E, K, KECCAK_PI, KECCAK_RC, KECCAK_RHO};

use super::ext::{Ext, Row, define};
use super::keccak::LayerPoint;
use super::{Bus, Trace, next_ids, row_ids};

/// The log of the rows a child takes.
const GROUP_LOG: usize = 4;
/// The rows a child takes.
const GROUP: usize = 1 << GROUP_LOG;
/// Layers of the reduction: the rounds of a segment.
const LAYERS: usize = verifier::layout::KECCAK_DEPTH;
/// Lanes of a state, the coordinates that say which, and the coordinates that say which bit of a lane.
const LANES: usize = 25;
const LANE_BITS: usize = 5;
const BIT_BITS: usize = 6;
/// The positions a round constant may have a bit at.
const RC_BITS: [u32; 7] = [0, 1, 3, 7, 15, 31, 63];
/// Lane weights one tuple beside a row's state carries.
pub(super) const LANES_SIDE: usize = 7;

const _: () = {
    assert!(LAYERS < GROUP && 2 * LAYERS == KECCAK_RC.len());
    let mut mask = 0u64;
    let mut j = 0;
    while j < RC_BITS.len() {
        mask |= 1 << RC_BITS[j];
        j += 1;
    }
    let mut round = 0;
    while round < KECCAK_RC.len() {
        assert!(KECCAK_RC[round] & !mask == 0);
        round += 1;
    }
};

/// The shifts the bit kernels' inner products are needed at: each lane's rotation, and one more.
fn shifts() -> Vec<u32> {
    let mut all: Vec<u32> = KECCAK_RHO.iter().flat_map(|&rho| [rho % 64, (rho + 1) % 64]).collect();
    all.sort_unstable();
    all.dedup();
    all
}

/// The shifts' prefixes of `bits` low bits.
fn prefixes(bits: usize) -> Vec<u32> {
    let mut all: Vec<u32> = shifts().iter().map(|shift| shift % (1 << bits)).collect();
    all.sort_unstable();
    all.dedup();
    all
}

/// The lanes whose weights lane 0 takes through the linear layer, each with the bit it is shifted by past its
/// rotation: lane 0 itself, column 1's lanes, and column 4's a bit on.
fn iota_sources() -> Vec<(usize, u32)> {
    (0..LANES)
        .filter_map(|lane| match lane % 5 {
            _ if lane == 0 => Some((lane, 0)),
            1 => Some((lane, 0)),
            4 => Some((lane, 1)),
            _ => None,
        })
        .collect()
}

/// The round constant iota adds at layer `layer` of segment `segment`.
fn constant(segment: usize, layer: usize) -> u64 {
    KECCAK_RC[LAYERS * (segment + 1) - layer - 1]
}

/// The weights' table.
#[derive(Clone, Debug)]
pub struct KeccakWeights {
    /// Its index among the circuit's tables.
    pub table: usize,
    ret: Expr,
    act: Expr,
    point_id: Expr,
    beta: Ext,
    sigma: Ext,
    lane_point: Vec<Ext>,
    bit_point: Vec<Ext>,
    prev_point: Vec<Ext>,
    prev_lanes: Vec<Ext>,
    /// The lanes' kernel's cells: a level's entries times its coordinate.
    kernel: Vec<Ext>,
    beta_squared: Ext,
    lanes: Vec<Ext>,
    /// The products of the two bit points' coordinates.
    pairs: Vec<Ext>,
    /// The carry states of the shifts' prefixes of two bits and more, a level after another.
    tree: Vec<[Ext; 2]>,
    lane_entries: Vec<Ext>,
    columns: Vec<Ext>,
    by_lane: Vec<Ext>,
    at_later: Ext,
    /// The cells of the kernel of the bit point before.
    prev_kernel: Vec<Ext>,
    constants: Vec<Ext>,
    by_bit: Vec<Ext>,
    iota_later: Ext,
    iota_first: Ext,
    dot: Ext,
    powers: Vec<Ext>,
    at_first: Ext,
    iota: Ext,
    at: Ext,
}

/// A value of `K` times a value of `E` in a row.
fn scaled(value: &Ext, k: K) -> Ext {
    value.times_base(&Expr::constant(k))
}

/// The `eq` kernel of `point`, each entry linear in the cells it adds: a level's entries times its coordinate.
/// The first entry starts from `act`, the row's one.
pub(super) fn kernel(t: &mut TableBuilder, name: &str, act: &Expr, point: &[Ext]) -> (Vec<Ext>, Vec<Ext>) {
    let mut entries = vec![Ext::base(act)];
    let mut cells = Vec::new();
    for (level, r) in point.iter().enumerate() {
        let high: Vec<Ext> = entries
            .iter()
            .enumerate()
            .map(|(z, entry)| define(t, &format!("{name} {level}.{z}"), &entry.times(r)))
            .collect();
        entries = (entries.iter().zip(&high).map(|(entry, h)| entry.plus(h)))
            .chain(high.iter().cloned())
            .collect();
        cells.extend(high);
    }
    (entries, cells)
}

/// The values of `kernel`'s entries and cells.
pub(super) fn kernel_values(act: E, point: &[E]) -> (Vec<E>, Vec<E>) {
    let mut entries = vec![act];
    let mut cells = Vec::new();
    for &r in point {
        let high: Vec<E> = entries.iter().map(|&entry| entry * r).collect();
        entries = (entries.iter().zip(&high).map(|(&entry, &h)| entry + h))
            .chain(high.iter().copied())
            .collect();
        cells.extend(high);
    }
    (entries, cells)
}

impl KeccakWeights {
    /// The table, of `rows` rows: sixteen a child.
    #[allow(clippy::too_many_lines)]
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::with_height("node keccak weights", rows, GROUP_LOG);
        let [ret, act, point_id] = ["ret", "act", "point id"].map(|name| t.committed(name));
        let [beta, sigma] = ["beta", "sigma"].map(|name| Ext::committed(&mut t, name));
        let cells = |t: &mut TableBuilder, name: &str, count: usize| -> Vec<Ext> {
            (0..count).map(|i| Ext::committed(t, &format!("{name} {i}"))).collect()
        };
        let lane_point = cells(&mut t, "lane point", LANE_BITS);
        let bit_point = cells(&mut t, "bit point", BIT_BITS);
        let prev_point = cells(&mut t, "previous point", BIT_BITS);
        let prev_lanes = cells(&mut t, "previous lane", LANES);
        let one = Ext::base(&act);

        // What a row is, by its place in its child's sixteen: structure, as are the round constants' bits.
        let by_place = |f: &dyn Fn(usize) -> u64| -> Structure {
            let values: Vec<K> = (0..GROUP).map(|place| K(f(place))).collect();
            Structure::by_low_bits(&values)
        };
        let flag = |f: &dyn Fn(usize) -> bool| by_place(&|place| u64::from(f(place)));
        let pre = t.structure("pre", flag(&|place| place == 0));
        let first = t.structure("first", flag(&|place| place == 1));
        let later = t.structure("later", flag(&|place| (2..=LAYERS).contains(&place)));
        let on = t.structure("on", flag(&|place| (1..=LAYERS).contains(&place)));
        let live = t.structure("live", flag(&|place| place <= LAYERS));
        let forward = t.structure("forward", flag(&|place| place < LAYERS));
        let end = t.structure("end", flag(&|place| place == LAYERS));
        // The layers left at a layer's row, as the layers' table counts them.
        let left = t.structure(
            "layers left",
            by_place(&|place| gpow((LAYERS + 1).saturating_sub(place) as u64).0),
        );
        let rc: Vec<[Expr; 2]> = (0..RC_BITS.len())
            .map(|j| {
                std::array::from_fn(|segment| {
                    t.structure(
                        format!("rc {segment}.{j}"),
                        flag(&|place| {
                            (2..=LAYERS).contains(&place) && constant(segment, place - 1) >> RC_BITS[j] & 1 == 1
                        }),
                    )
                })
            })
            .collect();

        // Row 0 takes the lanes' challenges where the others take the bit point before, and draws no `beta`.
        for limb in beta.coords() {
            t.constrain(&(&pre * &limb));
        }
        for (own, entered) in lane_point.iter().zip(&prev_point) {
            for (a, b) in own.coords().iter().zip(entered.coords()) {
                t.constrain(&(&pre * &(a + &b)));
            }
        }
        for limb in bit_point.iter().flat_map(Ext::coords) {
            t.constrain(&(&pre * &limb));
        }

        // The lanes' kernel, and the weights the row leaves the next: `el + beta (el along 4 + beta el along 3)`.
        let (el, kernel_cells) = kernel(&mut t, "lane kernel", &act, &lane_point);
        // A lane's entry of the kernel is a sum of the kernel's cells: a cell of its own keeps what multiplies it to
        // a term. So do the entries' sums along a column of the state, which theta reads.
        let el: Vec<Ext> = (0..LANES)
            .map(|lane| define(&mut t, &format!("lane entry {lane}"), &el[lane]))
            .collect();
        let columns: Vec<Ext> = (0..5)
            .map(|x| {
                let sum = (0..5).fold(Ext::zero(), |sum, y| sum.plus(&el[x + 5 * y]));
                define(&mut t, &format!("column {x}"), &sum)
            })
            .collect();
        let beta_squared = define(&mut t, "beta^2", &beta.times(&beta));
        let lanes: Vec<Ext> = (0..LANES)
            .map(|lane| {
                let shifted = |k: usize| &el[along(64 * lane, k) / 64];
                let weight = el[lane]
                    .plus(&beta.times(shifted(4)))
                    .plus(&beta_squared.times(shifted(3)));
                define(&mut t, &format!("lane {lane}"), &weight)
            })
            .collect();

        // The bit kernels' inner products a shift apart, by the carry: `table(b)[z][y]` weighs bit `b` of the new
        // point at `z` and of the old at `y`.
        let pairs: Vec<Ext> = (0..BIT_BITS)
            .map(|b| define(&mut t, &format!("pair {b}"), &bit_point[b].times(&prev_point[b])))
            .collect();
        let table = |b: usize| -> [[Ext; 2]; 2] {
            let (new, old, both) = (&bit_point[b], &prev_point[b], &pairs[b]);
            [
                [one.plus(new).plus(old).plus(both), old.plus(both)],
                [new.plus(both), both.clone()],
            ]
        };
        // A prefix of one bit: linear, from no carry.
        let mut level: Vec<[Ext; 2]> = prefixes(1)
            .iter()
            .map(|&bit| {
                let entry = table(0);
                if bit == 0 {
                    [entry[0][0].plus(&entry[1][1]), Ext::zero()]
                } else {
                    [entry[0][1].clone(), entry[1][0].clone()]
                }
            })
            .collect();
        let mut tree = Vec::new();
        for bits in 2..=BIT_BITS {
            let parents = prefixes(bits - 1);
            let entry = table(bits - 1);
            level = prefixes(bits)
                .iter()
                .map(|&prefix| {
                    let parent = &level[parents
                        .binary_search(&(prefix % (1 << (bits - 1))))
                        .expect("a prefix's prefix")];
                    let bit = (prefix >> (bits - 1)) as usize;
                    let mut next = [Ext::zero(), Ext::zero()];
                    for (carry, state) in parent.iter().enumerate() {
                        for z in 0..2 {
                            let total = z + bit + carry;
                            next[total >> 1] = next[total >> 1].plus(&state.times(&entry[z][total & 1]));
                        }
                    }
                    let states: [Ext; 2] = std::array::from_fn(|carry| {
                        define(&mut t, &format!("carry {bits}.{prefix}.{carry}"), &next[carry])
                    });
                    tree.push(states.clone());
                    states
                })
                .collect();
        }
        let all = shifts();
        let product = |shift: u32| -> Ext {
            let states = &level[all.binary_search(&(shift % 64)).expect("a shift a lane asks for")];
            states[0].plus(&states[1])
        };

        // A later layer's weights at its point: a lane at a time, its coefficient times the products at its rotation
        // and one more, under the lane's weight before the linear layer.
        let by_lane: Vec<Ext> = (0..LANES)
            .map(|lane| {
                let x = lane % 5;
                let own = el[lane].plus(&columns[(x + 4) % 5]).times(&product(KECCAK_RHO[lane]));
                let next = columns[(x + 1) % 5].times(&product(KECCAK_RHO[lane] + 1));
                define(&mut t, &format!("by lane {lane}"), &own.plus(&next))
            })
            .collect();
        let sum = (0..LANES).fold(Ext::zero(), |sum, lane| {
            sum.plus(&prev_lanes[KECCAK_PI[lane]].times(&by_lane[lane]))
        });
        let at_later = define(&mut t, "at later", &sum);

        // A later layer's weights at iota's bits: the kernel of the point before at each bit a constant may have,
        // shifted a lane at a time, under the segments' weights of the constants that have it.
        let (previous, prev_kernel) = kernel(&mut t, "previous kernel", &act, &prev_point);
        let constants: Vec<Ext> = (0..RC_BITS.len())
            .map(|j| {
                let weight = one
                    .plus(&sigma)
                    .times_base(&rc[j][0])
                    .plus(&sigma.times_base(&rc[j][1]));
                define(&mut t, &format!("constants {j}"), &weight)
            })
            .collect();
        let by_bit: Vec<Ext> = RC_BITS
            .iter()
            .enumerate()
            .map(|(j, &bit)| {
                let sum = iota_sources().iter().fold(Ext::zero(), |sum, &(lane, more)| {
                    let at = (bit + more + KECCAK_RHO[lane]) % 64;
                    sum.plus(&prev_lanes[KECCAK_PI[lane]].times(&previous[at as usize]))
                });
                define(&mut t, &format!("by bit {j}"), &sum)
            })
            .collect();
        let sum = (constants.iter().zip(&by_bit)).fold(Ext::zero(), |sum, (c, b)| sum.plus(&c.times(b)));
        let iota_later = define(&mut t, "iota later", &sum);

        // The first layer's, whose weights are a lane's weight times `x^z`: lane 0 times the constants themselves,
        // and the lanes' inner product times `sum_z eq(point, z) x^z`, a factor a bit.
        let segments = scaled(&one.plus(&sigma), K(constant(0, 0))).plus(&scaled(&sigma, K(constant(1, 0))));
        let iota_first = define(&mut t, "iota first", &prev_lanes[0].times(&segments));
        let sum = (0..LANES).fold(Ext::zero(), |sum, lane| sum.plus(&el[lane].times(&prev_lanes[lane])));
        let dot = define(&mut t, "lanes dot", &sum);
        let factor = |b: usize| one.plus(&bit_point[b]).plus(&scaled(&bit_point[b], K(1 << (1 << b))));
        let mut powers = Vec::with_capacity(BIT_BITS - 1);
        let mut running = factor(0);
        for b in 1..BIT_BITS {
            running = define(&mut t, &format!("x power {b}"), &running.times(&factor(b)));
            powers.push(running.clone());
        }
        let at_first = define(&mut t, "at first", &dot.times(&running));

        // The two numbers the layer takes.
        let iota = define(
            &mut t,
            "iota",
            &iota_first.times_base(&first).plus(&iota_later.times_base(&later)),
        );
        let at = define(
            &mut t,
            "at",
            &at_first.times_base(&first).plus(&at_later.times_base(&later)),
        );

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let flat = |values: &[Ext]| -> Vec<Expr> { values.iter().flat_map(Ext::coords).collect() };
        // The row's state: from the child at row 0, the lanes' challenges where a layer has the bit point before.
        t.flush(
            Direction::Pull,
            "keccak weights: state".into(),
            [
                vec![c(bus.kw_wire), id.clone(), ret.clone(), act.clone()],
                flat(&prev_point),
            ]
            .concat(),
            Some(&live),
        );
        for (k, weights) in prev_lanes.chunks(LANES_SIDE).enumerate() {
            t.flush(
                Direction::Pull,
                format!("keccak weights: lanes {k}"),
                [vec![c(bus.kw_lanes[k]), id.clone()], flat(weights)].concat(),
                Some(&on),
            );
        }
        // The layer's tuple: its last challenge, its segment's coordinate, where its point is, and the two numbers.
        t.flush(
            Direction::Pull,
            "keccak weights: layer".into(),
            [
                vec![c(bus.kw_pair), ret.clone(), left, point_id.clone()],
                beta.coords().to_vec(),
                sigma.coords().to_vec(),
                iota.coords().to_vec(),
                at.coords().to_vec(),
            ]
            .concat(),
            Some(&on),
        );
        for (i, coordinate) in bit_point.iter().chain(&lane_point).enumerate() {
            t.flush(
                Direction::Pull,
                format!("keccak weights: point {i}"),
                [
                    vec![c(bus.point), &point_id * gpow(i as u64)],
                    coordinate.coords().to_vec(),
                ]
                .concat(),
                Some(&on),
            );
        }
        t.flush(
            Direction::Push,
            "keccak weights: next state".into(),
            [
                vec![c(bus.kw_wire), next_id.clone(), ret.clone(), act.clone()],
                flat(&bit_point),
            ]
            .concat(),
            Some(&forward),
        );
        for (k, weights) in lanes.chunks(LANES_SIDE).enumerate() {
            t.flush(
                Direction::Push,
                format!("keccak weights: next lanes {k}"),
                [vec![c(bus.kw_lanes[k]), next_id.clone()], flat(weights)].concat(),
                Some(&forward),
            );
        }
        // The openings read the first claim's lane weights and segment, which the first layer's row holds, and the
        // last claim's lane weights and bit point, which the last layer's row leaves.
        for (k, weights) in prev_lanes.chunks(LANES_SIDE).enumerate() {
            t.flush(
                Direction::Push,
                format!("keccak weights: first lanes {k}"),
                [vec![c(bus.ko_first[k]), ret.clone()], flat(weights)].concat(),
                Some(&first),
            );
        }
        t.flush(
            Direction::Push,
            "keccak weights: first segment".into(),
            [vec![c(bus.ko_sigma), ret.clone()], sigma.coords().to_vec()].concat(),
            Some(&first),
        );
        for (k, weights) in lanes.chunks(LANES_SIDE).enumerate() {
            t.flush(
                Direction::Push,
                format!("keccak weights: last lanes {k}"),
                [vec![c(bus.ko_lanes[k]), ret.clone()], flat(weights)].concat(),
                Some(&end),
            );
        }
        t.flush(
            Direction::Push,
            "keccak weights: last point".into(),
            [vec![c(bus.ko_point), ret.clone()], flat(&bit_point)].concat(),
            Some(&end),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            ret,
            act,
            point_id,
            beta,
            sigma,
            lane_point,
            bit_point,
            prev_point,
            prev_lanes,
            kernel: kernel_cells,
            beta_squared,
            lanes,
            pairs,
            tree,
            lane_entries: el,
            columns,
            by_lane,
            at_later,
            prev_kernel,
            constants,
            by_bit,
            iota_later,
            iota_first,
            dot,
            powers,
            at_first,
            iota,
            at,
        }
    }

    /// The tuple that starts a child's rows at row `entry`, from the challenges that weigh the output's lanes.
    pub fn call(bus: &Bus, entry: &Expr, ret: &Expr, lane_challenges: &[Ext]) -> Vec<Expr> {
        let mut tuple = vec![Expr::constant(bus.kw_wire), entry.clone(), ret.clone(), Expr::one()];
        tuple.extend(lane_challenges.iter().flat_map(Ext::coords));
        tuple.resize(4 + 2 * BIT_BITS, Expr::zero());
        tuple
    }

    /// Fill a child's sixteen rows for the caller `ret`: the lanes' challenges, then what each layer hands.
    /// Returns each layer's two numbers, the weights at iota's bits and at the bit position's point.
    pub fn walk(&self, trace: &mut Trace, ret: u64, lane_challenges: &[E], layers: &[LayerPoint]) -> Vec<(E, E)> {
        assert_eq!(
            trace.len(self.table) % GROUP,
            0,
            "a child starts at a multiple of its rows"
        );
        assert_eq!(layers.len(), LAYERS, "a row a layer");
        let mut prev_point = vec![E::ZERO; BIT_BITS];
        prev_point[..LANE_BITS].copy_from_slice(lane_challenges);
        let mut prev_lanes = vec![E::ZERO; LANES];
        let mut derived = Vec::with_capacity(LAYERS);
        for place in 0..GROUP {
            let mut row = trace.row(self.table);
            if place <= LAYERS {
                let layer = place.checked_sub(1).map(|layer| &layers[layer]);
                let (lane_point, bit_point) = match layer {
                    None => (lane_challenges.to_vec(), vec![E::ZERO; BIT_BITS]),
                    Some(layer) => (layer.local[BIT_BITS..].to_vec(), layer.local[..BIT_BITS].to_vec()),
                };
                let (beta, sigma) = layer.map_or((E::ZERO, E::ZERO), |layer| (layer.beta, layer.sigma));
                row.set(&self.ret, ret);
                row.set(&self.act, 1);
                row.set(&self.point_id, layer.map_or(0, |layer| layer.point_id));
                let (lanes, iota, at) = self.fill(
                    &mut row,
                    place,
                    &lane_point,
                    &bit_point,
                    &prev_point,
                    &prev_lanes,
                    beta,
                    sigma,
                );
                if layer.is_some() {
                    derived.push((iota, at));
                }
                prev_point = bit_point;
                prev_lanes = lanes;
            }
            trace.push(self.table, row);
        }
        derived
    }

    /// Fill the cells a row derives, at `place` of its child's rows. Returns the lane weights it leaves, and its two
    /// numbers.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn fill(
        &self,
        row: &mut Row,
        place: usize,
        lane_point: &[E],
        bit_point: &[E],
        prev_point: &[E],
        prev_lanes: &[E],
        beta: E,
        sigma: E,
    ) -> (Vec<E>, E, E) {
        let set = |row: &mut Row, columns: &[Ext], values: &[E]| {
            assert_eq!(columns.len(), values.len(), "a value a column");
            for (column, &value) in columns.iter().zip(values) {
                row.set_ext(column, value);
            }
        };
        row.set_ext(&self.beta, beta);
        row.set_ext(&self.sigma, sigma);
        set(row, &self.lane_point, lane_point);
        set(row, &self.bit_point, bit_point);
        set(row, &self.prev_point, prev_point);
        set(row, &self.prev_lanes, prev_lanes);

        let (el, kernel_cells) = kernel_values(E::ONE, lane_point);
        set(row, &self.kernel, &kernel_cells);
        let beta_squared = beta * beta;
        row.set_ext(&self.beta_squared, beta_squared);
        let lanes: Vec<E> = (0..LANES)
            .map(|lane| {
                let shifted = |k: usize| el[along(64 * lane, k) / 64];
                el[lane] + beta * shifted(4) + beta_squared * shifted(3)
            })
            .collect();
        set(row, &self.lanes, &lanes);
        let columns: Vec<E> = (0..5)
            .map(|x| (0..5).fold(E::ZERO, |sum, y| sum + el[x + 5 * y]))
            .collect();
        set(row, &self.lane_entries, &el[..LANES]);
        set(row, &self.columns, &columns);

        let pairs: Vec<E> = (0..BIT_BITS).map(|b| bit_point[b] * prev_point[b]).collect();
        set(row, &self.pairs, &pairs);
        let table = |b: usize| -> [[E; 2]; 2] {
            let (new, old, both) = (bit_point[b], prev_point[b], pairs[b]);
            [[E::ONE + new + old + both, old + both], [new + both, both]]
        };
        let mut level: Vec<[E; 2]> = prefixes(1)
            .iter()
            .map(|&bit| {
                let entry = table(0);
                if bit == 0 {
                    [entry[0][0] + entry[1][1], E::ZERO]
                } else {
                    [entry[0][1], entry[1][0]]
                }
            })
            .collect();
        let mut tree = Vec::with_capacity(self.tree.len());
        for bits in 2..=BIT_BITS {
            let parents = prefixes(bits - 1);
            let entry = table(bits - 1);
            level = prefixes(bits)
                .iter()
                .map(|&prefix| {
                    let parent = &level[parents
                        .binary_search(&(prefix % (1 << (bits - 1))))
                        .expect("a prefix's prefix")];
                    let bit = (prefix >> (bits - 1)) as usize;
                    let mut next = [E::ZERO; 2];
                    for (carry, &state) in parent.iter().enumerate() {
                        for z in 0..2 {
                            let total = z + bit + carry;
                            next[total >> 1] += state * entry[z][total & 1];
                        }
                    }
                    tree.push(next);
                    next
                })
                .collect();
        }
        for (columns, states) in self.tree.iter().zip(&tree) {
            row.set_ext(&columns[0], states[0]);
            row.set_ext(&columns[1], states[1]);
        }
        let all = shifts();
        let product = |shift: u32| -> E {
            let states = &level[all.binary_search(&(shift % 64)).expect("a shift a lane asks for")];
            states[0] + states[1]
        };

        let by_lane: Vec<E> = (0..LANES)
            .map(|lane| {
                let x = lane % 5;
                (el[lane] + columns[(x + 4) % 5]) * product(KECCAK_RHO[lane])
                    + columns[(x + 1) % 5] * product(KECCAK_RHO[lane] + 1)
            })
            .collect();
        set(row, &self.by_lane, &by_lane);
        let at_later = (0..LANES).fold(E::ZERO, |sum, lane| sum + prev_lanes[KECCAK_PI[lane]] * by_lane[lane]);
        row.set_ext(&self.at_later, at_later);

        let (previous, prev_kernel) = kernel_values(E::ONE, prev_point);
        set(row, &self.prev_kernel, &prev_kernel);
        let later = (2..=LAYERS).contains(&place);
        let constants: Vec<E> = RC_BITS
            .iter()
            .map(|&bit| {
                let has = |segment: usize| later && constant(segment, place - 1) >> bit & 1 == 1;
                let mut weight = E::ZERO;
                if has(0) {
                    weight += E::ONE + sigma;
                }
                if has(1) {
                    weight += sigma;
                }
                weight
            })
            .collect();
        set(row, &self.constants, &constants);
        let by_bit: Vec<E> = RC_BITS
            .iter()
            .map(|&bit| {
                iota_sources().iter().fold(E::ZERO, |sum, &(lane, more)| {
                    let at = (bit + more + KECCAK_RHO[lane]) % 64;
                    sum + prev_lanes[KECCAK_PI[lane]] * previous[at as usize]
                })
            })
            .collect();
        set(row, &self.by_bit, &by_bit);
        let iota_later = (constants.iter().zip(&by_bit)).fold(E::ZERO, |sum, (&c, &b)| sum + c * b);
        row.set_ext(&self.iota_later, iota_later);

        let segments = (E::ONE + sigma) * K(constant(0, 0)) + sigma * K(constant(1, 0));
        let iota_first = prev_lanes[0] * segments;
        row.set_ext(&self.iota_first, iota_first);
        let dot = (0..LANES).fold(E::ZERO, |sum, lane| sum + el[lane] * prev_lanes[lane]);
        row.set_ext(&self.dot, dot);
        let factor = |b: usize| E::ONE + bit_point[b] + bit_point[b] * K(1 << (1 << b));
        let mut running = factor(0);
        for b in 1..BIT_BITS {
            running *= factor(b);
            row.set_ext(&self.powers[b - 1], running);
        }
        let at_first = dot * running;
        row.set_ext(&self.at_first, at_first);

        let (iota, at) = match place {
            1 => (iota_first, at_first),
            _ if later => (iota_later, at_later),
            _ => (E::ZERO, E::ZERO),
        };
        row.set_ext(&self.iota, iota);
        row.set_ext(&self.at, at);
        (lanes, iota, at)
    }
}
