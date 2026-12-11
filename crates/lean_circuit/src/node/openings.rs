//! The Keccak reduction's two openings in the node, and its first claim's value: a row a child.
//!
//! An opening takes a claim down to the committed states.
//! It runs a sumcheck over the slots, a slot a lane of a segment's state, and each lane then has a weight: its slots'
//! entries of the slots' kernel, under the segments' weights.
//!
//! The outputs' opening, of the first claim, starts from the scalar the claim added, reads a word, and checks the
//! word under the claim's weights at bit 0, which are the lanes'.
//! The inputs' opening, of the last claim, runs a sumcheck over the instances of a pack first, reads the 64 slices of
//! the committed word, and checks them under the claim's weights, with none of the 1600 expanded: the form the
//! layers' weights take (`weights`), the lanes' weights and the slices in the place of the two kernels.
//! The slices are no kernel, but the bit kernel's generating polynomial is a product of six binomials: the slices'
//! products with it, every shift apart at once, are a convolution of six steps.
//!
//! The row holds the first claim's lane weights and segment, for the outputs' opening.
//! So it also derives the claim's value: the scalar the claim adds, and under its segment the evaluations of the
//! Keccak table's output lanes, which the row reads, each under its lane's weight.

use verifier::circuit::{Count, Expr, TableBuilder, TableKind};

use super::gpow;
use verifier::layout::K_BITS;
use verifier::{E, K, KECCAK_PI, KECCAK_RHO};

use super::ext::{Ext, Row, assert_eq, define};
use super::keccak::{BitWeights, KeccakEnd, mu_tuples};
use super::rounds::Plain;
use super::transcript::{Grind, Sponge, Tr};
use super::weights::{LANES_SIDE, kernel, kernel_values};
use super::{Bus, Trace, row_ids};

/// Lanes of a state.
const LANES: usize = 25;
/// Slots' coordinates: a slot is a lane of one of the two segments' states.
const SLOT_BITS: usize = 6;
/// Coordinates of an instance of a pack.
const PACK_BITS: usize = 4;
/// Coordinates of a bit of a lane.
const BIT_BITS: usize = 6;
/// The exponent the identifiers of a row's three sumchecks' points start from, a range a row: past every child's
/// identifiers, which are below `2^62`.
const IDS: u64 = (1 << 62) + (1 << 58);
/// The identifiers a row keeps: the three points start 0, 8 and 16 in.
const RANGE: u64 = 64;
const STARTS: [u64; 3] = [0, 8, 16];
/// The exponents that set a row's three returns from the rounds' table apart, and from other callers'.
const RETS: [u64; 3] = [1 << 42, (1 << 42) + (1 << 41), 1 << 41];

const _: () = assert!(2 * LANES <= 1 << SLOT_BITS && 1 << PACK_BITS == verifier::keccak::PACK && K_BITS == 64);

/// What a child's openings leave: the first claim's value, the inputs' slices and the index of the first among the
/// transcript's scalars, and the two runs of the inputs' point the sumchecks drew, the pack's and the slots'.
#[derive(Clone, Debug)]
pub struct Opened {
    pub first_value: E,
    /// The committed outputs' word, and `eq` of the slots' coordinates its opening drew and the point WHIR ends on.
    pub word: E,
    pub word_same: E,
    pub slices: Vec<E>,
    pub slices_id: u64,
    pub low: Vec<E>,
    pub slot: Vec<E>,
}

/// The openings' table.
#[derive(Clone, Debug)]
pub struct KeccakOpenings {
    /// Its index among the circuit's tables.
    pub table: usize,
    ret: Expr,
    sid: Expr,
    cid: Expr,
    last_id: Expr,
    out_id: Expr,
    slot_index: Expr,
    act: Expr,
    committed: Ext,
    value: Ext,
    entries: [Expr; 3],
    after: [Ext; 3],
    counters: [[Expr; 2]; 3],
    slot_first: Vec<Ext>,
    word: Ext,
    /// The word's claim in the child's one opening weighs the point WHIR ends on by `eq` of the word's point and
    /// it. On the slots' variables: where that point's coordinates are on the relay channel, how often each was
    /// read, the coordinates, and `eq` up to each.
    end_at: Expr,
    end_reads: Vec<Expr>,
    end_coords: Vec<Ext>,
    word_same: Vec<Ext>,
    kernel_first: Vec<Ext>,
    lanes_first: Vec<Ext>,
    sigma_first: Ext,
    dot_first: Ext,
    weight_first: Ext,
    low: Vec<Ext>,
    slot: Vec<Ext>,
    slices: Vec<Ext>,
    kernel_low: Vec<Ext>,
    mu: Vec<Ext>,
    instances: Ext,
    kernel_slot: Vec<Ext>,
    sigma: Ext,
    by_slot: Vec<Ext>,
    lanes: Vec<Ext>,
    point: Vec<Ext>,
    columns: Vec<Ext>,
    convolution: Vec<Ext>,
    by_lane: Vec<Ext>,
    dot: Ext,
    outputs: Vec<Ext>,
    output_reads: Vec<Expr>,
    dot_outputs: Ext,
    first_value: Ext,
}

impl KeccakOpenings {
    /// The table, of `rows` rows: one a child.
    #[allow(clippy::too_many_lines)]
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node keccak openings", rows);
        let [ret, sid, cid, last_id, out_id, slot_index, act] =
            ["ret", "sid", "cid", "last id", "out id", "slot index", "act"].map(|name| t.committed(name));
        let cells = |t: &mut TableBuilder, name: &str, count: usize| -> Vec<Ext> {
            (0..count).map(|i| Ext::committed(t, &format!("{name} {i}"))).collect()
        };
        let [committed, value, word, sigma_first, sigma] =
            ["committed", "value", "word", "first sigma", "sigma"].map(|name| Ext::committed(&mut t, name));
        let entries: [Expr; 3] = t.committed_array("entry");
        let after: [Ext; 3] = std::array::from_fn(|k| Ext::committed(&mut t, &format!("after {k}")));
        let counters: [[Expr; 2]; 3] =
            std::array::from_fn(|k| [t.committed(format!("sid {k}")), t.committed(format!("cid {k}"))]);
        let slot_first = cells(&mut t, "first slot", SLOT_BITS);
        let end_at = t.committed("end at");
        let end_reads: Vec<Expr> = (0..SLOT_BITS).map(|j| t.committed(format!("end reads {j}"))).collect();
        let end_coords = cells(&mut t, "end", SLOT_BITS);
        let mut word_same: Vec<Ext> = Vec::with_capacity(SLOT_BITS);
        for j in 0..SLOT_BITS {
            let factor = Ext::base(&act).plus(&slot_first[j]).plus(&end_coords[j]);
            let so_far = word_same.last().map_or(factor.clone(), |before| before.times(&factor));
            word_same.push(define(&mut t, &format!("word same {j}"), &so_far));
        }
        let lanes_first = cells(&mut t, "first lane", LANES);
        let low = cells(&mut t, "low", PACK_BITS);
        let slot = cells(&mut t, "slot", SLOT_BITS);
        let slices = cells(&mut t, "slice", K_BITS);
        let mu = cells(&mut t, "mu", 1 << PACK_BITS);
        let lanes = cells(&mut t, "lane", LANES);
        let point = cells(&mut t, "point", BIT_BITS);
        let one = Ext::base(&act);

        // The outputs: the first segment's slots under the first claim's lane weights, times the word.
        let (slots, kernel_first) = kernel(&mut t, "first slots", &act, &slot_first);
        let sum = (0..LANES).fold(Ext::zero(), |sum, lane| {
            sum.plus(&slots[LANES + lane].times(&lanes_first[lane]))
        });
        let dot_first = define(&mut t, "first dot", &sum);
        let weight_first = define(&mut t, "first weight", &one.plus(&sigma_first).times(&dot_first));
        assert_eq(&mut t, &weight_first.times(&word), &after[0]);

        // The inputs: the instance weights at the pack's point, and the slices under the last claim's bit weights.
        let (pack, kernel_low) = kernel(&mut t, "low kernel", &act, &low);
        let sum = (mu.iter().zip(&pack)).fold(Ext::zero(), |sum, (weight, eq)| sum.plus(&weight.times(eq)));
        let instances = define(&mut t, "instances", &sum);
        let (slots, kernel_slot) = kernel(&mut t, "slots", &act, &slot);
        let by_slot: Vec<Ext> = (0..LANES)
            .map(|lane| {
                let weight = one
                    .plus(&sigma)
                    .times(&slots[lane])
                    .plus(&sigma.times(&slots[LANES + lane]));
                define(&mut t, &format!("by slot {lane}"), &weight)
            })
            .collect();
        // The lanes' weights summed along a column of the state, a cell each: theta reads two columns' sums.
        let columns: Vec<Ext> = (0..5)
            .map(|x| {
                let sum = (0..5).fold(Ext::zero(), |sum, y| sum.plus(&by_slot[x + 5 * y]));
                define(&mut t, &format!("column {x}"), &sum)
            })
            .collect();
        // The slices' products with the bit kernel a shift apart, every shift at once.
        // The kernel's generating polynomial is a product of a binomial a coordinate,
        // `prod_b ((1 + r_b) + r_b X^(2^b))`, so the 64 products are the coefficients of the slices' polynomial,
        // read backwards, times the six binomials modulo `X^64 - 1`: a multiplication a coefficient a binomial.
        let mut shifted: Vec<Ext> = (0..K_BITS).map(|j| slices[(K_BITS - j) % K_BITS].clone()).collect();
        let mut convolution = Vec::with_capacity(BIT_BITS * K_BITS);
        for (b, coordinate) in point.iter().enumerate() {
            shifted = (0..K_BITS)
                .map(|j| {
                    let from = &shifted[(j + K_BITS - (1 << b)) % K_BITS];
                    let value = shifted[j].plus(&coordinate.times(&shifted[j].plus(from)));
                    define(&mut t, &format!("shifted {b}.{j}"), &value)
                })
                .collect();
            convolution.extend(shifted.iter().cloned());
        }
        let product = |shift: u32| &shifted[shift as usize % K_BITS];
        let by_lane: Vec<Ext> = (0..LANES)
            .map(|lane| {
                let x = lane % 5;
                let own = by_slot[lane]
                    .plus(&columns[(x + 4) % 5])
                    .times(product(KECCAK_RHO[lane]));
                let next = columns[(x + 1) % 5].times(product(KECCAK_RHO[lane] + 1));
                define(&mut t, &format!("by lane {lane}"), &own.plus(&next))
            })
            .collect();
        let sum = (0..LANES).fold(Ext::zero(), |sum, lane| {
            sum.plus(&lanes[KECCAK_PI[lane]].times(&by_lane[lane]))
        });
        let dot = define(&mut t, "dot", &sum);
        assert_eq(&mut t, &instances.times(&dot), &after[2]);

        // The first claim's value: the scalar it added, and under its segment the output lanes' evaluations, each
        // under its lane's weight.
        let outputs = cells(&mut t, "output", LANES);
        let sum = (0..LANES).fold(Ext::zero(), |sum, lane| {
            sum.plus(&lanes_first[lane].times(&outputs[lane]))
        });
        let dot_outputs = define(&mut t, "outputs dot", &sum);
        let first_value = define(&mut t, "first value", &committed.plus(&sigma_first.times(&dot_outputs)));

        let c = |channel: K| Expr::constant(channel);
        let flat = |values: &[Ext]| -> Vec<Expr> { values.iter().flat_map(Ext::coords).collect() };
        let id = t.structure("id", row_ids(0, 1));
        let points = t.structure("points", row_ids(IDS, RANGE));
        t.pull(
            "keccak openings: state",
            [
                vec![c(bus.ko_wire), id.clone(), ret.clone(), sid.clone(), cid.clone()],
                committed.coords().to_vec(),
                value.coords().to_vec(),
                vec![
                    last_id.clone(),
                    out_id.clone(),
                    slot_index.clone(),
                    act.clone(),
                    end_at.clone(),
                ],
            ]
            .concat(),
        );
        for (j, (reads, coordinate)) in end_reads.iter().zip(&end_coords).enumerate() {
            let at = &end_at * gpow(j as u64);
            super::ext::nonzero(&mut t, reads, &act);
            t.pull(
                format!("keccak openings: end {j}"),
                super::Relay::at(bus, &at, reads.clone(), coordinate),
            );
            t.push(
                format!("keccak openings: end {j} back"),
                super::Relay::at(bus, &at, reads * gpow(1), coordinate),
            );
        }
        // The inputs' opening leaves the point the ring switch weighs its claim at: the pack's coordinates, the
        // last claim's own, the slots'. The row hands on the first and the last run, which it holds.
        for (i, coordinate) in low.iter().enumerate() {
            t.push(
                format!("keccak openings: ring point {i}"),
                super::copy::Copy::coordinate(bus, &ret, c(gpow(i as u64)), coordinate),
            );
        }
        for (i, coordinate) in slot.iter().enumerate() {
            t.push(
                format!("keccak openings: ring point, slot {i}"),
                super::copy::Copy::coordinate(bus, &ret, &slot_index * gpow(i as u64), coordinate),
            );
        }
        // The output lanes' evaluations, read where the child's evaluations are, as often as rows ask for them.
        let output_reads: Vec<Expr> = (0..LANES)
            .map(|lane| t.committed(format!("output reads {lane}")))
            .collect();
        for (lane, (output, reads)) in outputs.iter().zip(&output_reads).enumerate() {
            let at = &out_id * gpow(lane as u64);
            super::ext::nonzero(&mut t, reads, &act);
            t.pull(
                format!("keccak openings: output {lane}"),
                super::Relay::at(bus, &at, reads.clone(), output),
            );
            t.push(
                format!("keccak openings: output {lane} back"),
                super::Relay::at(bus, &at, reads * gpow(1), output),
            );
        }
        // The three sumchecks, of degree two: the outputs' slots from the scalar the first claim added, then the
        // pack's instances from the last claim, then the inputs' slots.
        let rounds = [SLOT_BITS, PACK_BITS, SLOT_BITS];
        let claims = [&committed, &value, &after[1]];
        let starts: [[Expr; 2]; 3] = [
            [sid.clone(), cid.clone()],
            // The word follows the outputs' sumcheck.
            [&counters[0][0] * gpow(1), counters[0][1].clone()],
            [counters[1][0].clone(), counters[1][1].clone()],
        ];
        let coordinates = [&slot_first, &low, &slot];
        for k in 0..3 {
            let name = &id * gpow(RETS[k]);
            let at = &points * gpow(STARTS[k]);
            t.push(
                format!("keccak openings: sumcheck {k}"),
                Plain::call(
                    bus,
                    &entries[k],
                    claims[k],
                    starts[k][0].clone(),
                    starts[k][1].clone(),
                    at.clone(),
                    c(gpow(rounds[k] as u64)),
                    Expr::zero(),
                    &name,
                ),
            );
            t.pull(
                format!("keccak openings: sumcheck {k} return"),
                Plain::returned(bus, &name, &after[k], &counters[k][0], &counters[k][1]),
            );
            for (i, coordinate) in coordinates[k].iter().enumerate() {
                t.pull(
                    format!("keccak openings: point {k}.{i}"),
                    [vec![c(bus.point), &at * gpow(i as u64)], coordinate.coords().to_vec()].concat(),
                );
            }
        }
        t.pull(
            "keccak openings: word",
            [vec![c(bus.scalar), counters[0][0].clone()], word.coords().to_vec()].concat(),
        );
        for (z, slice) in slices.iter().enumerate() {
            t.pull(
                format!("keccak openings: slice {z}"),
                super::ring::Ring::slice(bus, &ret, c(K(z as u64)), slice),
            );
        }
        // What the row reads of the claims: the first's lane weights and segment and the last's lane weights and bit
        // point from the weights' rows, the last's instance weights from the last layer, and the last coordinate of
        // its point, its segment's, off the point channel.
        for (k, weights) in lanes_first.chunks(LANES_SIDE).enumerate() {
            t.pull(
                format!("keccak openings: first lanes {k}"),
                [vec![c(bus.ko_first[k]), ret.clone()], flat(weights)].concat(),
            );
        }
        t.pull(
            "keccak openings: first segment",
            [vec![c(bus.ko_sigma), ret.clone()], sigma_first.coords().to_vec()].concat(),
        );
        for (k, weights) in lanes.chunks(LANES_SIDE).enumerate() {
            t.pull(
                format!("keccak openings: last lanes {k}"),
                [vec![c(bus.ko_lanes[k]), ret.clone()], flat(weights)].concat(),
            );
        }
        t.pull(
            "keccak openings: last point",
            [vec![c(bus.ko_point), ret.clone()], flat(&point)].concat(),
        );
        for tuple in mu_tuples(&bus.kl_mu_end, &ret, &mu) {
            t.pull("keccak openings: instance weights", tuple);
        }
        t.pull(
            "keccak openings: last segment",
            [vec![c(bus.point), last_id.clone()], sigma.coords().to_vec()].concat(),
        );
        t.push(
            "keccak openings: return",
            vec![
                c(bus.ko_ret),
                ret.clone(),
                &counters[2][0] * gpow(K_BITS as u64),
                counters[2][1].clone(),
                first_value.0.clone(),
                first_value.1.clone(),
                word.0.clone(),
                word.1.clone(),
                word_same[SLOT_BITS - 1].0.clone(),
                word_same[SLOT_BITS - 1].1.clone(),
            ],
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            ret,
            sid,
            cid,
            last_id,
            out_id,
            slot_index,
            act,
            committed,
            value,
            entries,
            after,
            counters,
            slot_first,
            word,
            end_at,
            end_reads,
            end_coords,
            word_same,
            kernel_first,
            lanes_first,
            sigma_first,
            dot_first,
            weight_first,
            low,
            slot,
            slices,
            kernel_low,
            mu,
            instances,
            kernel_slot,
            sigma,
            by_slot,
            lanes,
            point,
            columns,
            convolution,
            by_lane,
            dot,
            outputs,
            output_reads,
            dot_outputs,
            first_value,
        }
    }

    /// The tuple that calls a child's row at `entry`: the counters, the scalar the first claim added, the last
    /// claim's value, the identifier of the last coordinate of its point, the identifier of the first of the output
    /// lanes' evaluations, where the slots' coordinates start in the ring switch's point, and where the slots'
    /// variables of the point WHIR ends on are on the relay channel.
    #[allow(clippy::too_many_arguments)]
    pub fn call(
        bus: &Bus,
        entry: &Expr,
        ret: &Expr,
        sid: Expr,
        cid: Expr,
        committed: &Ext,
        value: &Ext,
        last_id: Expr,
        out_id: Expr,
        slot_index: Expr,
        end_at: Expr,
    ) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.ko_wire), entry.clone(), ret.clone(), sid, cid],
            committed.coords().to_vec(),
            value.coords().to_vec(),
            vec![last_id, out_id, slot_index, Expr::one(), end_at],
        ]
        .concat()
    }

    /// The tuple the row returns to the caller `ret`: the counters past the openings, the first claim's value, the
    /// committed outputs' word, which is a claim of the child's one opening, and `eq` of the word's point and the
    /// point WHIR ends on, on the slots' variables.
    pub fn returned(
        bus: &Bus,
        ret: &Expr,
        sid: &Expr,
        cid: &Expr,
        first_value: &Ext,
        word: &Ext,
        word_same: &Ext,
    ) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.ko_ret), ret.clone(), sid.clone(), cid.clone()],
            first_value.coords().to_vec(),
            word.coords().to_vec(),
            word_same.coords().to_vec(),
        ]
        .concat()
    }

    /// Walk a child's two openings for the caller `ret`, over the scalars `next` gives: `committed` is the scalar
    /// the first claim added, `first` its bit weights and `sigma_first` its segment's coordinate, `end` what the
    /// layers left, `last_id` the identifier of the last coordinate of the last claim's point, `evaluations` the
    /// child's evaluations on the relay channel, the output lanes' from index `outputs_at` on, and `whir` the point
    /// WHIR ends on there, the slots' variables from `slots_at` on.
    /// Returns what the openings leave.
    ///
    /// # Panics
    ///
    /// If an opening's check does not hold on the values.
    #[allow(clippy::too_many_arguments)]
    pub fn walk(
        &self,
        plain: &Plain,
        tr: &Tr,
        grind: &Grind,
        trace: &mut Trace,
        sponge: &mut Sponge,
        next: &mut dyn FnMut() -> E,
        ret: u64,
        committed: E,
        first: &BitWeights,
        sigma_first: E,
        end: &KeccakEnd,
        last_id: u64,
        evaluations: &mut super::Relay,
        outputs_at: usize,
        whir: &mut super::Relay,
        slots_at: usize,
    ) -> Opened {
        let z = trace.len(self.table) as u64;
        let mut row = trace.row(self.table);
        let set = |row: &mut Row, columns: &[Ext], values: &[E]| {
            assert_eq!(columns.len(), values.len(), "a value a column");
            for (column, &value) in columns.iter().zip(values) {
                row.set_ext(column, value);
            }
        };
        row.set(&self.ret, ret);
        row.set(&self.sid, sponge.sid());
        row.set(&self.cid, sponge.cid());
        row.set(&self.last_id, last_id);
        row.set(&self.out_id, evaluations.id(outputs_at));
        let mut outputs = Vec::with_capacity(LANES);
        for (lane, column) in self.output_reads.iter().enumerate() {
            let (_, reads, value) = evaluations.read(outputs_at + lane);
            row.set(column, reads);
            outputs.push(value);
        }
        // The slots' coordinates come after the pack's and the last claim's own, all but its segment's.
        row.set(&self.slot_index, gpow((PACK_BITS + end.point.len() - 1) as u64).0);
        row.set(&self.act, 1);
        row.set_ext(&self.committed, committed);
        row.set_ext(&self.value, end.value);

        // The outputs: the sumcheck over the slots, the word, and the word under the first claim's weights at bit 0.
        let (after, slot) = self.sumcheck(
            plain, tr, grind, trace, sponge, next, &mut row, 0, z, committed, SLOT_BITS,
        );
        let word = next();
        tr.absorb(grind, trace, sponge, word, false);
        let BitWeights::First { lanes: lanes_first } = first else {
            panic!("the outputs' opening is of the first claim");
        };
        let (slots, kernel_first) = kernel_values(E::ONE, &slot);
        let dot_first = (0..LANES).fold(E::ZERO, |sum, lane| sum + slots[LANES + lane] * lanes_first[lane]);
        let weight_first = (E::ONE + sigma_first) * dot_first;
        assert_eq!(weight_first * word, after, "the outputs' opening");
        set(&mut row, &self.slot_first, &slot);
        // The word's claim in the child's one opening: `eq` of its slots and the point WHIR ends on.
        row.set(&self.end_at, whir.id(slots_at));
        let mut word_same = E::ONE;
        for (j, &coordinate) in slot.iter().enumerate() {
            let (_, reads, x) = whir.read(slots_at + j);
            word_same *= E::ONE + coordinate + x;
            row.set(&self.end_reads[j], reads);
            row.set_ext(&self.end_coords[j], x);
            row.set_ext(&self.word_same[j], word_same);
        }
        set(&mut row, &self.kernel_first, &kernel_first);
        set(&mut row, &self.lanes_first, lanes_first);
        row.set_ext(&self.word, word);
        row.set_ext(&self.sigma_first, sigma_first);
        row.set_ext(&self.dot_first, dot_first);
        row.set_ext(&self.weight_first, weight_first);

        // The inputs: the sumchecks over the pack's instances and over the slots, the slices, and the slices under the
        // last claim's weights.
        let (after, low) = self.sumcheck(
            plain, tr, grind, trace, sponge, next, &mut row, 1, z, end.value, PACK_BITS,
        );
        let (after, slot) = self.sumcheck(plain, tr, grind, trace, sponge, next, &mut row, 2, z, after, SLOT_BITS);
        let slices_id = sponge.sid();
        let slices: Vec<E> = (0..K_BITS)
            .map(|_| {
                let slice = next();
                tr.absorb(grind, trace, sponge, slice, false);
                slice
            })
            .collect();
        let BitWeights::Later { lanes, point } = &end.weights else {
            panic!("the inputs' opening is of a claim past a layer");
        };
        let (pack, kernel_low) = kernel_values(E::ONE, &low);
        let instances = (end.mu.iter().zip(&pack)).fold(E::ZERO, |sum, (&weight, &eq)| sum + weight * eq);
        let (slots, kernel_slot) = kernel_values(E::ONE, &slot);
        let sigma = *end.point.last().expect("a point of a pack and a segment");
        let by_slot: Vec<E> = (0..LANES)
            .map(|lane| (E::ONE + sigma) * slots[lane] + sigma * slots[LANES + lane])
            .collect();
        let columns: Vec<E> = (0..5)
            .map(|x| (0..5).fold(E::ZERO, |sum, y| sum + by_slot[x + 5 * y]))
            .collect();
        let mut shifted: Vec<E> = (0..K_BITS).map(|j| slices[(K_BITS - j) % K_BITS]).collect();
        let mut convolution = Vec::with_capacity(BIT_BITS * K_BITS);
        for (b, &coordinate) in point.iter().enumerate() {
            shifted = (0..K_BITS)
                .map(|j| shifted[j] + coordinate * (shifted[j] + shifted[(j + K_BITS - (1 << b)) % K_BITS]))
                .collect();
            convolution.extend(shifted.iter().copied());
        }
        let product = |shift: u32| shifted[shift as usize % K_BITS];
        let by_lane: Vec<E> = (0..LANES)
            .map(|lane| {
                let x = lane % 5;
                (by_slot[lane] + columns[(x + 4) % 5]) * product(KECCAK_RHO[lane])
                    + columns[(x + 1) % 5] * product(KECCAK_RHO[lane] + 1)
            })
            .collect();
        let dot = (0..LANES).fold(E::ZERO, |sum, lane| sum + lanes[KECCAK_PI[lane]] * by_lane[lane]);
        assert_eq!(
            dot,
            end.weights.against(&by_slot, &slices),
            "the last claim's weights against the slices"
        );
        assert_eq!(instances * dot, after, "the inputs' opening");
        set(&mut row, &self.low, &low);
        set(&mut row, &self.slot, &slot);
        set(&mut row, &self.slices, &slices);
        set(&mut row, &self.kernel_low, &kernel_low);
        set(&mut row, &self.mu, &end.mu);
        row.set_ext(&self.instances, instances);
        set(&mut row, &self.kernel_slot, &kernel_slot);
        row.set_ext(&self.sigma, sigma);
        set(&mut row, &self.by_slot, &by_slot);
        set(&mut row, &self.lanes, lanes);
        set(&mut row, &self.point, point);
        set(&mut row, &self.columns, &columns);
        set(&mut row, &self.convolution, &convolution);
        set(&mut row, &self.by_lane, &by_lane);
        row.set_ext(&self.dot, dot);

        // The first claim's value.
        let dot_outputs =
            (lanes_first.iter().zip(&outputs)).fold(E::ZERO, |sum, (&weight, &output)| sum + weight * output);
        let first_value = committed + sigma_first * dot_outputs;
        set(&mut row, &self.outputs, &outputs);
        row.set_ext(&self.dot_outputs, dot_outputs);
        row.set_ext(&self.first_value, first_value);
        trace.push(self.table, row);
        Opened {
            first_value,
            word,
            word_same,
            slices,
            slices_id,
            low,
            slot,
        }
    }

    /// Sumcheck `k` of the row at index `z`: its rounds, and what the row holds of it.
    #[allow(clippy::too_many_arguments)]
    fn sumcheck(
        &self,
        plain: &Plain,
        tr: &Tr,
        grind: &Grind,
        trace: &mut Trace,
        sponge: &mut Sponge,
        next: &mut dyn FnMut() -> E,
        row: &mut Row,
        k: usize,
        z: u64,
        mut claim: E,
        rounds: usize,
    ) -> (E, Vec<E>) {
        row.set(&self.entries[k], gpow(trace.len(plain.table) as u64).0);
        let at = IDS + RANGE * z + STARTS[k];
        let point = plain.walk(
            tr,
            grind,
            trace,
            sponge,
            next,
            &mut claim,
            rounds,
            false,
            at,
            gpow(RETS[k] + z).0,
        );
        row.set_ext(&self.after[k], claim);
        row.set(&self.counters[k][0], sponge.sid());
        row.set(&self.counters[k][1], sponge.cid());
        (claim, point)
    }
}
