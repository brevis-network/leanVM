//! The bus's GKR in the node: a row per layer step, and a row per round of a layer's sumcheck.
//!
//! The native walk goes down from the trees' depth, one layer when the layer is odd, two when it is even, so only its
//! first step may be of one layer.
//! A step draws a combiner, runs a sumcheck of as many rounds as its point is long, reads each tree's children,
//! checks the claim against their products, draws the step's challenges and folds the children into the next values.
//! Its point is the challenges it drew, then its sumcheck's.
//!
//! The coordinates of every step's point are numbered in a row, on the point channel.
//! A round reads one coordinate of the step before, its `eq` factor, and writes one of its own, so each coordinate
//! but the last step's is read once: no copy is needed.

use verifier::circuit::{Count, Direction, Expr, TableBuilder, TableKind, gpow};
use verifier::{E, K};

use super::ext::{Ext, assert_eq, define};
use super::transcript::{Grind, Sponge, Tr};
use super::{Bus, Trace, g_inv, next_ids, row_ids};

/// Trees of the bus: push, pull and count.
const TREES: usize = 3;
/// Coefficients a round's message sends: a polynomial of degree four, less the constant the claim gives.
const TAIL: usize = 4;

const _: () = assert!(verifier::N_BUS_TREES == TREES);

/// `g^(low)` or `g^(high)` as `two` is 0 or 1, `act` the constant one.
fn pick(act: &Expr, two: &Expr, low: u64, high: u64) -> Expr {
    &(act * gpow(low)) + &(two * (gpow(low) + gpow(high)))
}

/// The rounds' table: one round of a sumcheck with an `eq` factor, of messages of degree four.
#[derive(Clone, Debug)]
pub struct Rounds {
    /// Its index among the circuit's tables.
    pub table: usize,
    claim: Ext,
    eq: Ext,
    tail: [Ext; TAIL],
    r: Ext,
    constant: Ext,
    horner: [Ext; TAIL - 1],
    claim_next: Ext,
    sid: Expr,
    cid: Expr,
    rd: Expr,
    wr: Expr,
    cnt: Expr,
    ret: Expr,
    act: Expr,
    cont: Expr,
    last: Expr,
}

impl Rounds {
    /// The table, of `rows` rounds.
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node gkr rounds", rows);
        let claim = Ext::committed(&mut t, "claim");
        let eq = Ext::committed(&mut t, "eq");
        let tail: [Ext; TAIL] = std::array::from_fn(|i| Ext::committed(&mut t, &format!("c{}", i + 1)));
        let r = Ext::committed(&mut t, "r");
        let [sid, cid, rd, wr, cnt, ret, act] =
            ["sid", "cid", "rd", "wr", "cnt", "ret", "act"].map(|name| t.committed(name));
        let [cont, last] = ["cont", "last"].map(|name| t.boolean(name));

        // The message is `[claim + eq * sum(tail), tail...]`, and the next claim its value at the challenge.
        let sum = tail.iter().fold(Ext::zero(), |acc, c| acc.plus(c));
        let constant = define(&mut t, "c0", &claim.plus(&eq.times(&sum)));
        let mut acc = tail[TAIL - 1].clone();
        let horner: [Ext; TAIL - 1] = std::array::from_fn(|i| {
            acc = define(&mut t, &format!("h{i}"), &acc.times(&r).plus(&tail[TAIL - 2 - i]));
            acc.clone()
        });
        let claim_next = define(&mut t, "claim'", &acc.times(&r).plus(&constant));
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        t.pull(
            "gkr round: state",
            [
                vec![c(bus.gr_wire), id],
                claim.coords().to_vec(),
                vec![
                    sid.clone(),
                    cid.clone(),
                    rd.clone(),
                    wr.clone(),
                    cnt.clone(),
                    ret.clone(),
                    act.clone(),
                ],
            ]
            .concat(),
        );
        t.pull(
            "gkr round: eq",
            [vec![c(bus.point), rd.clone()], eq.coords().to_vec()].concat(),
        );
        for (i, coefficient) in tail.iter().enumerate() {
            t.pull(
                format!("gkr round: c{}", i + 1),
                [
                    vec![c(bus.scalar), &sid * gpow(i as u64)],
                    coefficient.coords().to_vec(),
                ]
                .concat(),
            );
        }
        let sid_next = &sid * gpow(TAIL as u64);
        t.pull(
            "gkr round: challenge",
            [
                vec![c(bus.challenge), cid.clone(), sid_next.clone()],
                r.coords().to_vec(),
                vec![act.clone()],
            ]
            .concat(),
        );
        t.push(
            "gkr round: x",
            [vec![c(bus.point), wr.clone()], r.coords().to_vec()].concat(),
        );
        let after = vec![sid_next, &cid * gpow(1), &rd * gpow(1), &wr * gpow(1)];
        t.flush(
            Direction::Push,
            "gkr round: next state".into(),
            [
                vec![c(bus.gr_wire), next_id],
                claim_next.coords().to_vec(),
                after.clone(),
                vec![&cnt * g_inv(), ret.clone(), act.clone()],
            ]
            .concat(),
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "gkr round: return".into(),
            [vec![c(bus.gr_ret), ret.clone()], claim_next.coords().to_vec(), after].concat(),
            Some(&last),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            claim,
            eq,
            tail,
            r,
            constant,
            horner,
            claim_next,
            sid,
            cid,
            rd,
            wr,
            cnt,
            ret,
            act,
            cont,
            last,
        }
    }
}

/// The layers' table: one layer step.
#[derive(Clone, Debug)]
pub struct Layers {
    /// Its index among the circuit's tables.
    pub table: usize,
    layer: Expr,
    len: Expr,
    sid: Expr,
    cid: Expr,
    values: [Ext; TREES],
    rd: Expr,
    wr: Expr,
    first: Expr,
    ret: Expr,
    act: Expr,
    one: Expr,
    two: Expr,
    has: Expr,
    cont: Expr,
    last: Expr,
    combiner: Ext,
    horner: Ext,
    claim: Ext,
    entry: Expr,
    wr_rounds: Expr,
    claim_ret: Ext,
    sid_children: Expr,
    cid_y: Expr,
    rd_next: Expr,
    wr_next: Expr,
    children: [[Ext; 4]; TREES],
    low: [Ext; TREES],
    high: [Ext; TREES],
    both: [Ext; TREES],
    product: [Ext; TREES],
    products_horner: Ext,
    y: [Ext; 2],
    fold_low: [Ext; TREES],
    fold_high: [Ext; TREES],
    fold_step: [Ext; TREES],
    next: [Ext; TREES],
    sid_next: Expr,
    cid_next: Expr,
    layer_next: Expr,
    len_next: Expr,
}

/// What the GKR leaves its caller.
#[derive(Clone, Debug)]
pub struct GkrEnd {
    /// The trees' values at the last point.
    pub values: [E; TREES],
    /// The last point, `zeta`.
    pub point: Vec<E>,
    /// The exponent of the identifier of the last point's first coordinate.
    pub point_exponent: u64,
    /// The identifier of the first layer row.
    pub entry: u64,
}

impl Layers {
    /// The table, of `rows` layer steps.
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node gkr layers", rows);
        let [layer, len, sid, cid, rd, wr, first, ret] =
            ["layer", "len", "sid", "cid", "rd", "wr", "first", "ret"].map(|name| t.committed(name));
        let values: [Ext; TREES] = std::array::from_fn(|i| Ext::committed(&mut t, &format!("v{i}")));
        let act = t.boolean("act");
        let one = t.committed("one");
        let [two, has, cont, last] = ["two", "has", "cont", "last"].map(|name| t.boolean(name));
        let idle = |e: &Expr| &act + e;
        // A step is of one layer or two; only the first may be of one, and the first has no point yet, so no round.
        t.constrain(&(&(&two + &one) + &act));
        t.constrain(&(&(&has + &first) + &act));
        t.constrain(&(&one * &idle(&first)));
        t.constrain(&(&first * &idle(&len)));

        // The combiner, and the claim the step's sumcheck starts from: the values' combination.
        let combiner = Ext::committed(&mut t, "combiner");
        let horner = define(&mut t, "claim horner", &values[2].times(&combiner).plus(&values[1]));
        let claim = define(&mut t, "claim", &horner.times(&combiner).plus(&values[0]));

        // The sumcheck, over the rounds' table: what it returns, or what it was given when the point is empty.
        let entry = t.committed("rounds entry");
        let wr_rounds = t.committed("wr rounds");
        t.constrain(&(&(&wr * &pick(&act, &two, 1, 2)) + &wr_rounds));
        let claim_ret = Ext::committed(&mut t, "claim returned");
        let [sid_children, cid_y, rd_next, wr_next] =
            ["sid children", "cid y", "rd'", "wr'"].map(|name| t.committed(name));
        let skip = idle(&has);
        let cid_rounds = &cid * gpow(1);
        t.constrain(&(&skip * &(&claim_ret.0 + &claim.0)));
        t.constrain(&(&skip * &(&claim_ret.1 + &claim.1)));
        t.constrain(&(&skip * &(&sid_children + &sid)));
        t.constrain(&(&skip * &(&cid_y + &cid_rounds)));
        t.constrain(&(&skip * &(&rd_next + &rd)));
        t.constrain(&(&skip * &(&wr_next + &wr_rounds)));

        // The children: two or four a tree. Their product is the tree's value a layer up.
        let children: [[Ext; 4]; TREES] =
            std::array::from_fn(|i| std::array::from_fn(|j| Ext::committed(&mut t, &format!("child {i}.{j}"))));
        for tree in &children {
            for child in &tree[2..] {
                t.constrain(&(&one * &child.0));
                t.constrain(&(&one * &child.1));
            }
        }
        let low: [Ext; TREES] =
            std::array::from_fn(|i| define(&mut t, &format!("p01 {i}"), &children[i][0].times(&children[i][1])));
        let high: [Ext; TREES] =
            std::array::from_fn(|i| define(&mut t, &format!("p23 {i}"), &children[i][2].times(&children[i][3])));
        let both: [Ext; TREES] =
            std::array::from_fn(|i| define(&mut t, &format!("p0123 {i}"), &low[i].times(&high[i])));
        let product: [Ext; TREES] = std::array::from_fn(|i| {
            define(
                &mut t,
                &format!("product {i}"),
                &low[i].plus(&both[i].plus(&low[i]).times_base(&two)),
            )
        });
        let products_horner = define(
            &mut t,
            "products horner",
            &product[2].times(&combiner).plus(&product[1]),
        );
        assert_eq(&mut t, &products_horner.times(&combiner).plus(&product[0]), &claim_ret);

        // The step's challenges, and the children folded by them: the next values.
        let y: [Ext; 2] = std::array::from_fn(|i| Ext::committed(&mut t, &format!("y{i}")));
        t.constrain(&(&one * &y[1].0));
        t.constrain(&(&one * &y[1].1));
        let fold = |t: &mut TableBuilder, name: String, a: &Ext, b: &Ext, r: &Ext| {
            define(t, &name, &a.plus(&a.plus(b).times(r)))
        };
        let fold_low: [Ext; TREES] =
            std::array::from_fn(|i| fold(&mut t, format!("fold 01 {i}"), &children[i][0], &children[i][1], &y[0]));
        let fold_high: [Ext; TREES] =
            std::array::from_fn(|i| fold(&mut t, format!("fold 23 {i}"), &children[i][2], &children[i][3], &y[0]));
        let fold_step: [Ext; TREES] = std::array::from_fn(|i| {
            define(
                &mut t,
                &format!("fold step {i}"),
                &fold_low[i].plus(&fold_high[i]).times(&y[1]),
            )
        });
        let next: [Ext; TREES] = std::array::from_fn(|i| {
            define(
                &mut t,
                &format!("next {i}"),
                &fold_low[i].plus(&fold_step[i].times_base(&two)),
            )
        });

        // The counters past the step.
        let [sid_next, cid_next, layer_next, len_next] =
            ["sid'", "cid'", "layer'", "len'"].map(|name| t.committed(name));
        t.constrain(&(&(&sid_children * &pick(&act, &two, 2 * TREES as u64, 4 * TREES as u64)) + &sid_next));
        t.constrain(&(&(&cid_y * &pick(&act, &two, 1, 2)) + &cid_next));
        t.constrain(&(&(&len * &pick(&act, &two, 1, 2)) + &len_next));
        t.constrain(&(&(&layer * &(&(&act * g_inv()) + &(&two * (g_inv() + g_inv() * g_inv())))) + &layer_next));
        t.constrain(&(&last * &(&layer_next + &act)));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        t.pull(
            "gkr layer: state",
            [
                vec![
                    c(bus.gl_wire),
                    id.clone(),
                    layer.clone(),
                    len.clone(),
                    sid.clone(),
                    cid.clone(),
                ],
                values.iter().flat_map(Ext::coords).collect(),
                vec![rd.clone(), wr.clone(), first.clone(), ret.clone()],
            ]
            .concat(),
        );
        // The pull puts the row's `act` where the transcript holds a plain challenge's grind bits, `g^0`.
        t.pull(
            "gkr layer: combiner",
            [
                vec![c(bus.challenge), cid.clone(), sid.clone()],
                combiner.coords().to_vec(),
                vec![act.clone()],
            ]
            .concat(),
        );
        t.flush(
            Direction::Push,
            "gkr layer: rounds".into(),
            [
                vec![c(bus.gr_wire), entry.clone()],
                claim.coords().to_vec(),
                vec![
                    sid.clone(),
                    cid_rounds,
                    rd.clone(),
                    wr_rounds.clone(),
                    len.clone(),
                    id.clone(),
                    act.clone(),
                ],
            ]
            .concat(),
            Some(&has),
        );
        t.flush(
            Direction::Pull,
            "gkr layer: rounds return".into(),
            [
                vec![c(bus.gr_ret), id],
                claim_ret.coords().to_vec(),
                vec![sid_children.clone(), cid_y.clone(), rd_next.clone(), wr_next.clone()],
            ]
            .concat(),
            Some(&has),
        );
        for (i, tree) in children.iter().enumerate() {
            for (j, child) in tree.iter().enumerate() {
                let (narrow, wide) = ((2 * i + j) as u64, (4 * i + j) as u64);
                if j < 2 {
                    let at = &sid_children * &pick(&act, &two, narrow, wide);
                    t.pull(
                        format!("gkr layer: child {i}.{j}"),
                        [vec![c(bus.scalar), at], child.coords().to_vec()].concat(),
                    );
                } else {
                    t.flush(
                        Direction::Pull,
                        format!("gkr layer: child {i}.{j}"),
                        [vec![c(bus.scalar), &sid_children * gpow(wide)], child.coords().to_vec()].concat(),
                        Some(&two),
                    );
                }
            }
        }
        t.pull(
            "gkr layer: y0",
            [
                vec![c(bus.challenge), cid_y.clone(), sid_next.clone()],
                y[0].coords().to_vec(),
                vec![act.clone()],
            ]
            .concat(),
        );
        t.flush(
            Direction::Pull,
            "gkr layer: y1".into(),
            [
                vec![c(bus.challenge), &cid_y * gpow(1), sid_next.clone()],
                y[1].coords().to_vec(),
                vec![act.clone()],
            ]
            .concat(),
            Some(&two),
        );
        t.push(
            "gkr layer: point 0",
            [vec![c(bus.point), wr.clone()], y[0].coords().to_vec()].concat(),
        );
        t.flush(
            Direction::Push,
            "gkr layer: point 1".into(),
            [vec![c(bus.point), &wr * gpow(1)], y[1].coords().to_vec()].concat(),
            Some(&two),
        );
        let after: Vec<Expr> = [
            vec![sid_next.clone(), cid_next.clone()],
            next.iter().flat_map(Ext::coords).collect(),
        ]
        .concat();
        t.flush(
            Direction::Push,
            "gkr layer: next state".into(),
            [
                vec![c(bus.gl_wire), next_id, layer_next.clone(), len_next.clone()],
                after.clone(),
                vec![rd_next.clone(), wr_next.clone(), Expr::zero(), ret.clone()],
            ]
            .concat(),
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "gkr layer: return".into(),
            [vec![c(bus.gl_ret), ret.clone()], after, vec![wr.clone()]].concat(),
            Some(&last),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            layer,
            len,
            sid,
            cid,
            values,
            rd,
            wr,
            first,
            ret,
            act,
            one,
            two,
            has,
            cont,
            last,
            combiner,
            horner,
            claim,
            entry,
            wr_rounds,
            claim_ret,
            sid_children,
            cid_y,
            rd_next,
            wr_next,
            children,
            low,
            high,
            both,
            product,
            products_horner,
            y,
            fold_low,
            fold_high,
            fold_step,
            next,
            sid_next,
            cid_next,
            layer_next,
            len_next,
        }
    }

    /// Walk the GKR of `depth` layers from the trees' roots `values`, over the scalars `next` gives, and fill its
    /// rows: the caller's row is `ret`, and the points' identifiers start at exponent `point_base`.
    ///
    /// # Panics
    ///
    /// If a layer's claim is not its children's: the child's proof is invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn walk(
        &self,
        rounds: &Rounds,
        tr: &Tr,
        grind: &Grind,
        trace: &mut Trace,
        sponge: &mut Sponge,
        next: &mut dyn FnMut() -> E,
        depth: usize,
        mut values: [E; TREES],
        point_base: u64,
        ret: u64,
    ) -> GkrEnd {
        assert!(depth > 0, "a bus of at least one layer");
        let entry = gpow(trace.len(self.table) as u64).0;
        let mut layer = depth;
        let mut point: Vec<E> = Vec::new();
        // The exponents of the identifiers of the point read and of the point written.
        let (mut rd, mut wr) = (point_base, point_base);
        loop {
            let step = if layer % 2 == 1 { 1 } else { 2 };
            let two = step == 2;
            let z = trace.len(self.table);
            let id = gpow(z as u64).0;
            let mut row = trace.row(self.table);
            let len = point.len() as u64;
            row.set(&self.layer, gpow(layer as u64).0);
            row.set(&self.len, gpow(len).0);
            row.set(&self.sid, sponge.sid());
            row.set(&self.cid, sponge.cid());
            for (column, &value) in self.values.iter().zip(&values) {
                row.set_ext(column, value);
            }
            row.set(&self.rd, gpow(rd).0);
            row.set(&self.wr, gpow(wr).0);
            row.set(&self.first, u64::from(point.is_empty()));
            row.set(&self.ret, ret);
            row.set(&self.act, 1);
            row.set(&self.one, u64::from(!two));
            row.set(&self.two, u64::from(two));
            row.set(&self.has, u64::from(!point.is_empty()));

            let combiner = tr.challenge(grind, trace, sponge);
            let horner = values[2] * combiner + values[1];
            let mut claim = horner * combiner + values[0];
            row.set_ext(&self.combiner, combiner);
            row.set_ext(&self.horner, horner);
            row.set_ext(&self.claim, claim);
            let wr_rounds = wr + step as u64;
            row.set(&self.wr_rounds, gpow(wr_rounds).0);
            row.set(&self.entry, gpow(trace.len(rounds.table) as u64).0);

            // The sumcheck: a round per coordinate of the point before.
            let mut x = Vec::with_capacity(point.len());
            for (j, &eq) in point.iter().enumerate() {
                let mut round = trace.row(rounds.table);
                round.set_ext(&rounds.claim, claim);
                round.set_ext(&rounds.eq, eq);
                round.set(&rounds.sid, sponge.sid());
                round.set(&rounds.cid, sponge.cid());
                round.set(&rounds.rd, gpow(rd + j as u64).0);
                round.set(&rounds.wr, gpow(wr_rounds + j as u64).0);
                round.set(&rounds.cnt, gpow(len - j as u64).0);
                round.set(&rounds.ret, id);
                round.set(&rounds.act, 1);
                let end = j + 1 == point.len();
                round.set(&rounds.cont, u64::from(!end));
                round.set(&rounds.last, u64::from(end));
                let tail: [E; TAIL] = std::array::from_fn(|_| {
                    let value = next();
                    tr.absorb(grind, trace, sponge, value, false);
                    value
                });
                let sum = tail.iter().fold(E::ZERO, |acc, &c| acc + c);
                let constant = claim + eq * sum;
                let r = tr.challenge(grind, trace, sponge);
                let mut acc = tail[TAIL - 1];
                for (i, column) in rounds.horner.iter().enumerate() {
                    acc = acc * r + tail[TAIL - 2 - i];
                    round.set_ext(column, acc);
                }
                claim = acc * r + constant;
                for (column, &value) in rounds.tail.iter().zip(&tail) {
                    round.set_ext(column, value);
                }
                round.set_ext(&rounds.r, r);
                round.set_ext(&rounds.constant, constant);
                round.set_ext(&rounds.claim_next, claim);
                trace.push(rounds.table, round);
                x.push(r);
            }
            row.set_ext(&self.claim_ret, claim);
            row.set(&self.sid_children, sponge.sid());
            row.set(&self.cid_y, sponge.cid());
            row.set(&self.rd_next, gpow(rd + len).0);
            row.set(&self.wr_next, gpow(wr_rounds + len).0);

            // The children, their products, and the claim they must meet.
            let mut children = [[E::ZERO; 4]; TREES];
            for tree in &mut children {
                for child in &mut tree[..1 << step] {
                    *child = next();
                    tr.absorb(grind, trace, sponge, *child, false);
                }
            }
            let mut products = [E::ZERO; TREES];
            for i in 0..TREES {
                let (low, high) = (children[i][0] * children[i][1], children[i][2] * children[i][3]);
                products[i] = if two { low * high } else { low };
                row.set_ext(&self.low[i], low);
                row.set_ext(&self.high[i], high);
                row.set_ext(&self.both[i], low * high);
                row.set_ext(&self.product[i], products[i]);
                for (column, &value) in self.children[i].iter().zip(&children[i]) {
                    row.set_ext(column, value);
                }
            }
            let products_horner = products[2] * combiner + products[1];
            row.set_ext(&self.products_horner, products_horner);
            assert_eq!(
                products_horner * combiner + products[0],
                claim,
                "layer {layer} of the child's GKR"
            );
            row.set(&self.sid_next, sponge.sid());

            // The step's challenges, the children folded by them.
            let mut y = [E::ZERO; 2];
            for challenge in &mut y[..step] {
                *challenge = tr.challenge(grind, trace, sponge);
            }
            for i in 0..TREES {
                let fold = |a: E, b: E| a + (a + b) * y[0];
                let (low, high) = (
                    fold(children[i][0], children[i][1]),
                    fold(children[i][2], children[i][3]),
                );
                let fold_step = (low + high) * y[1];
                values[i] = if two { low + fold_step } else { low };
                row.set_ext(&self.fold_low[i], low);
                row.set_ext(&self.fold_high[i], high);
                row.set_ext(&self.fold_step[i], fold_step);
                row.set_ext(&self.next[i], values[i]);
            }
            row.set_ext(&self.y[0], y[0]);
            row.set_ext(&self.y[1], y[1]);
            row.set(&self.cid_next, sponge.cid());
            layer -= step;
            row.set(&self.layer_next, gpow(layer as u64).0);
            row.set(&self.len_next, gpow(len + step as u64).0);
            let end = layer == 0;
            row.set(&self.cont, u64::from(!end));
            row.set(&self.last, u64::from(end));
            trace.push(self.table, row);

            point = [&y[..step], &x[..]].concat();
            if end {
                return GkrEnd {
                    values,
                    point,
                    point_exponent: wr,
                    entry,
                };
            }
            (rd, wr) = (rd + len, wr_rounds + len);
        }
    }
}
