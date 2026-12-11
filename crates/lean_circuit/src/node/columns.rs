//! The stacked columns' weights at the point WHIR ends on: a row a step along a run of columns.
//!
//! A child's one opening batches its claims by the powers of a challenge `s`. A stacked column's claim weighs the
//! point WHIR ends on, `x`, by `eq` of the table sumcheck's point and `x` on its table's variables, times its
//! block's selector. A table's columns are blocks one after another and claims one after another, so a table's part
//! of the batched weight is `eq`, which the columns share, times `sum_c s^(i + c) selector(a + c)`: a run.
//!
//! Over the `2^k` blocks under one node of the stack's tree that sum closes:
//! `sum_(j < 2^k) s^j selector(a + j) = selector(node) prod_(b < k) (1 + x_b (1 + s^(2^b)))`,
//! `x_b` the `k` variables below the node. So a run is a few nodes, not a block a column.
//!
//! The rows walk a run from its first block. A row takes the node it stands on, moves a level up, or moves a level
//! down. It carries the node, as a power of `g`; the block the node starts at, with the step between nodes at that
//! level; `s^(2^k)` and the product above for the level; the power of `s` the next claim takes; and the run's sum.
//! - To take the node adds that power times the node's selector times the product, and steps to the next node.
//! - A level up, the node is the square root, the step and `s^(2^k)` the squares, and the product takes the level's
//!   factor. A level down is the same relation read the other way. A node that is no first child has no square
//!   root among the tree's nodes, so a row cannot take a node the run does not start a whole one at.
//! - The run ends on the block past its last. Its sum, times the `eq` its columns share, goes to the child's total.
//!
//! Any walk that ends there sums the same run: which nodes a row takes is the prover's choice, and no soundness
//! hangs on it. The runs come in the order of the claims, a table after another and the Keccak table the last, so the
//! powers of `s` run on.
//!
//! The runs a child has beside its tables' are the Keccak component's, which every kind has: the child's row gives
//! them.

use verifier::circuit::{Count, Direction, Expr, TableBuilder, TableKind};

use super::gpow;
use verifier::{E, K};

use super::ext::{Ext, define};
use super::selectors::Selectors;
use super::{Bus, Relay, Trace, g_inv, next_ids, row_ids};

/// The stack's tree among the trees a child's selectors walk.
pub const STACK_SIDE: K = K(2);

/// A run of columns: their table's height, the node of the first, and the node past the last.
#[derive(Clone, Copy, Debug)]
pub struct Run {
    pub height: usize,
    pub first: u64,
    pub past: u64,
}

/// A row's step along a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// Nothing: a run of no column has one such row.
    Rest,
    Take,
    Up,
    Down,
}

/// The steps of a walk of `run`: up while the node is a first child and the run holds its parent whole, taking a
/// node that is no first child on the way; then down, taking each node the rest of the run holds whole.
/// Returns the steps, and the nodes they take.
pub fn plan(run: &Run) -> (Vec<Step>, Vec<u64>) {
    let (mut node, mut left, mut level) = (run.first, run.past - run.first, 0u32);
    let (mut steps, mut taken) = (Vec::new(), Vec::new());
    let mut take = |steps: &mut Vec<Step>, node: &mut u64, left: &mut u64, level: u32| {
        steps.push(Step::Take);
        taken.push(*node);
        *node += 1;
        *left -= 1 << level;
    };
    loop {
        if node & 1 == 1 && left >= 1 << level {
            take(&mut steps, &mut node, &mut left, level);
        } else if node & 1 == 0 && left >= 2 << level {
            steps.push(Step::Up);
            node >>= 1;
            level += 1;
        } else {
            break;
        }
    }
    while left > 0 {
        if left >= 1 << level {
            take(&mut steps, &mut node, &mut left, level);
        } else {
            steps.push(Step::Down);
            node <<= 1;
            level -= 1;
        }
    }
    if steps.is_empty() {
        steps.push(Step::Rest);
    }
    (steps, taken)
}

/// The weights' table.
#[derive(Clone, Debug)]
pub struct Columns {
    /// Its index among the circuit's tables.
    pub table: usize,
    ret: Expr,
    cnt: Expr,
    act: Expr,
    cont: Expr,
    last: Expr,
    /// Whether the row is its run's first or its last, and whether the next row is in the same run.
    starts: Expr,
    ends: Expr,
    keep: Expr,
    reset: Expr,
    /// What the row does: take its node, move a level up or down; `moves` is either move.
    take: Expr,
    up: Expr,
    down: Expr,
    moves: Expr,
    /// The run: its number among the child's, `g` to its table's height, and the node past its last block.
    index: Expr,
    top: Expr,
    past: Expr,
    /// The node the row stands on and the one it leaves, as powers of `g`; on a move, the lower of the two and the
    /// upper, whose square the lower is.
    node: Expr,
    node_next: Expr,
    node_low: Expr,
    node_high: Expr,
    /// The block the node starts at, before the row and after, and that a node further.
    block: Expr,
    block_next: Expr,
    block_stepped: Expr,
    /// `g` to the blocks a node holds, before and after, and on a move the lower level's and the upper's.
    step: Expr,
    step_next: Expr,
    step_low: Expr,
    step_high: Expr,
    /// The relay's identifier of the variable below the node's level, before and after; on a move, the lower
    /// level's, where the row reads the coordinate, and how often that was read; and the run's first.
    var: Expr,
    var_next: Expr,
    var_low: Expr,
    var_reads: Expr,
    var_first: Expr,
    /// Where the point WHIR ends on starts on the relay channel, and where `eq` by height does; where the run's own
    /// `eq` is there, and how often it was read.
    end_id: Expr,
    same_id: Expr,
    same_at: Expr,
    same_reads: Expr,
    /// What the node's selector comes with from the rows that walk the tree.
    level: Expr,
    /// The batching challenge, and the `eq` the run's columns share.
    scale: Ext,
    same: Ext,
    /// `s^(2^k)` for the node's level, before and after; on a move the lower level's, and its square.
    power: Ext,
    power_next: Ext,
    power_low: Ext,
    power_squared: Ext,
    /// The level's product, before and after; on a move the lower level's, the coordinate the row reads, the
    /// level's factor less one, and the lower product times that.
    product: Ext,
    product_next: Ext,
    product_low: Ext,
    coordinate: Ext,
    factor: Ext,
    product_step: Ext,
    selector: Ext,
    /// The power of `s` the next claim takes, before and after, and that times `s^(2^k)`.
    weight: Ext,
    weight_next: Ext,
    weight_stepped: Ext,
    /// The power times the selector, that times the product, and the run's sum before and after.
    first_term: Ext,
    term: Ext,
    sum: Ext,
    sum_next: Ext,
    /// The run's sum under its `eq`, and the child's total before and after.
    weighted: Ext,
    total: Ext,
    total_next: Ext,
}

impl Columns {
    /// The table, of `rows` rows: one a step along a run.
    #[allow(clippy::too_many_lines)]
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node column weights", rows);
        let [ret, cnt, act, index, top, past, level] =
            ["ret", "cnt", "act", "index", "top", "past", "level"].map(|name| t.committed(name));
        let [node, node_next, node_low, node_high] =
            ["node", "node'", "lower node", "upper node"].map(|name| t.committed(name));
        let [block, block_next, block_stepped] =
            ["block", "block'", "block a node further"].map(|name| t.committed(name));
        let [step, step_next, step_low, step_high] =
            ["step", "step'", "lower step", "upper step"].map(|name| t.committed(name));
        let [var, var_next, var_low, var_reads, var_first] =
            ["var", "var'", "lower var", "var reads", "first var"].map(|name| t.committed(name));
        let [end_id, same_id, same_at, same_reads] =
            ["end id", "same id", "same at", "same reads"].map(|name| t.committed(name));
        let [cont, last, starts, ends, keep, reset, take, up, down, moves] = [
            "cont", "last", "starts", "ends", "keep", "reset", "take", "up", "down", "moves",
        ]
        .map(|name| t.boolean(name));
        // A row goes on or is its loop's last, and not both.
        t.constrain(&(&(&act + &cont) + &last));
        let [scale, same, power, power_next, product, product_next] =
            ["scale", "same", "power", "power'", "product", "product'"].map(|name| Ext::committed(&mut t, name));
        let [coordinate, selector, weight, weight_next, sum, total] =
            ["coordinate", "selector", "weight", "weight'", "sum", "total"].map(|name| Ext::committed(&mut t, name));
        // A move is between a lower level and the one above it: up, the row stands on the lower; down, it leaves on
        // it. The upper node's square is the lower node, the first of its two children.
        let one_of = |up_side: &Expr, down_side: &Expr| &(&up * up_side) + &(&down * down_side);
        let one_of_ext = |up_side: &Ext, down_side: &Ext| up_side.times_base(&up).plus(&down_side.times_base(&down));
        t.constrain(&(&(&moves + &up) + &down));
        t.constrain(&(&up * &down));
        t.constrain(&(&take * &moves));
        let rests = &act + &moves;
        let idle = &rests + &take;
        t.constrain(&(&node_low + &one_of(&node, &node_next)));
        t.constrain(&(&node_high + &one_of(&node_next, &node)));
        t.constrain(&(&node_low + &(&node_high * &node_high)));
        t.constrain(&(&step_low + &one_of(&step, &step_next)));
        t.constrain(&(&step_high + &one_of(&step_next, &step)));
        t.constrain(&(&step_high + &(&step_low * &step_low)));
        // The variable below the upper level is the one after the lower level's.
        t.constrain(&(&var_low + &one_of(&var, &var_next)));
        t.constrain(&(&up * &(&var_next + &(&var_low * gpow(1)))));
        t.constrain(&(&down * &(&var + &(&var_low * gpow(1)))));
        // `s^(2^k)` a level up is the square; the product a level up takes the factor `1 + x (1 + s^(2^k))` of the
        // lower level.
        let power_low = define(&mut t, "lower power", &one_of_ext(&power, &power_next));
        let power_squared = define(&mut t, "lower power squared", &power_low.times(&power_low));
        let product_low = define(&mut t, "lower product", &one_of_ext(&product, &product_next));
        let factor = define(&mut t, "factor", &coordinate.times(&power_low.plus(&Ext::base(&moves))));
        let product_step = define(&mut t, "product step", &product_low.times(&factor));
        for i in 0..2 {
            let limb = |e: &Ext| e.coords()[i].clone();
            t.constrain(&(&up * &(&limb(&power_next) + &limb(&power_squared))));
            t.constrain(&(&down * &(&limb(&power) + &limb(&power_squared))));
            t.constrain(&(&moves * &(&(&limb(&product) + &limb(&product_next)) + &limb(&product_step))));
            // A row that is no move leaves the level's values as they are, and reads no coordinate.
            t.constrain(&(&rests * &(&limb(&power_next) + &limb(&power))));
            t.constrain(&(&rests * &(&limb(&product_next) + &limb(&product))));
            t.constrain(&(&rests * &limb(&coordinate)));
        }
        t.constrain(&(&rests * &(&step_next + &step)));
        t.constrain(&(&rests * &(&var_next + &var)));
        t.constrain(&(&rests * &var_reads));
        // To take the node: the power of `s` times its selector times the level's product joins the run's sum; the
        // next claim's power is `s^(2^k)` further, and the row leaves on the next node, a node's blocks further.
        let first_term = define(&mut t, "first term", &weight.times(&selector));
        let term = define(&mut t, "term", &first_term.times(&product));
        let sum_next = define(&mut t, "sum'", &sum.plus(&term.times_base(&take)));
        let weight_stepped = define(&mut t, "weight stepped", &weight.times(&power));
        t.constrain(&(&block_stepped + &(&block * &step)));
        t.constrain(&(&take * &(&node_next + &(&node * gpow(1)))));
        t.constrain(&(&take * &(&block_next + &block_stepped)));
        t.constrain(&(&idle * &(&node_next + &node)));
        let untaken = &act + &take;
        t.constrain(&(&untaken * &(&block_next + &block)));
        t.constrain(&(&untaken * &level));
        for i in 0..2 {
            let limb = |e: &Ext| e.coords()[i].clone();
            t.constrain(&(&take * &(&limb(&weight_next) + &limb(&weight_stepped))));
            t.constrain(&(&untaken * &(&limb(&weight_next) + &limb(&weight))));
            t.constrain(&(&untaken * &limb(&selector)));
        }
        // A run starts on its first block, a node a block, with `s` and no factor, at the variable past its table's
        // height, and ends on the block past its last. Its sum goes to the total under its `eq`.
        t.constrain(&(&var_first + &(&end_id * &top)));
        t.constrain(&(&same_at + &(&same_id * &top)));
        for (own, first) in [
            (&block, &node),
            (&step, &Expr::constant(gpow(1))),
            (&var, &var_first),
            (&power.0, &scale.0),
            (&power.1, &scale.1),
            (&product.0, &Expr::one()),
            (&product.1, &Expr::zero()),
            (&sum.0, &Expr::zero()),
            (&sum.1, &Expr::zero()),
        ] {
            t.constrain(&(&starts * &(own + first)));
        }
        t.constrain(&(&(&act + &starts) * &same_reads));
        t.constrain(&(&ends * &(&block_next + &past)));
        let weighted = define(&mut t, "weighted", &same.times(&sum_next));
        let total_next = define(&mut t, "total'", &total.plus(&weighted.times_base(&ends)));
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));
        // The walk's last row ends its run: a walk that stopped inside a run would leave the run's later claims out
        // of the weight, and every claim past them a power short.
        t.constrain(&(&last * &(&act + &ends)));
        t.constrain(&(&(&cont * &ends) + &reset));
        t.constrain(&(&(&keep + &cont) + &reset));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        // The state, in two tuples. A run's first row takes its run's values from the run, not from the row before.
        let carried = |e: &Expr| e * &(&act + &starts);
        let places = |id: Expr, cnt: Expr, index: Expr, run: [Expr; 6]| {
            [
                vec![c(bus.cw_wire), id, ret.clone(), cnt, act.clone(), index],
                run.to_vec(),
                scale.coords().to_vec(),
                vec![end_id.clone(), same_id.clone()],
            ]
            .concat()
        };
        let values = |id: Expr, run: [Expr; 8], weight: &Ext, total: &Ext| {
            [
                vec![c(bus.cw_more), id],
                run.to_vec(),
                weight.coords().to_vec(),
                total.coords().to_vec(),
            ]
            .concat()
        };
        let zero = Expr::zero;
        t.pull(
            "column weights: state",
            places(
                id.clone(),
                cnt.clone(),
                index.clone(),
                [&top, &node, &block, &past, &step, &var].map(carried),
            ),
        );
        t.pull(
            "column weights: values",
            values(
                id,
                [
                    &same.0, &same.1, &power.0, &power.1, &product.0, &product.1, &sum.0, &sum.1,
                ]
                .map(carried),
                &weight,
                &total,
            ),
        );
        t.flush(
            Direction::Push,
            "column weights: next state".into(),
            places(
                next_id.clone(),
                &cnt * g_inv(),
                index.clone(),
                [
                    top.clone(),
                    node_next.clone(),
                    block_next.clone(),
                    past.clone(),
                    step_next.clone(),
                    var_next.clone(),
                ],
            ),
            Some(&keep),
        );
        t.flush(
            Direction::Push,
            "column weights: next values".into(),
            values(
                next_id.clone(),
                [
                    same.0.clone(),
                    same.1.clone(),
                    power_next.0.clone(),
                    power_next.1.clone(),
                    product_next.0.clone(),
                    product_next.1.clone(),
                    sum_next.0.clone(),
                    sum_next.1.clone(),
                ],
                &weight_next,
                &total_next,
            ),
            Some(&keep),
        );
        t.flush(
            Direction::Push,
            "column weights: next run's state".into(),
            places(
                next_id.clone(),
                &cnt * g_inv(),
                &index * gpow(1),
                std::array::from_fn(|_| zero()),
            ),
            Some(&reset),
        );
        t.flush(
            Direction::Push,
            "column weights: next run's values".into(),
            values(next_id, std::array::from_fn(|_| zero()), &weight_next, &total_next),
            Some(&reset),
        );
        // The run, and the `eq` its columns share, by its table's height.
        t.flush(
            Direction::Pull,
            "column weights: run".into(),
            Self::run(bus, &ret, index.clone(), top.clone(), &node, &past),
            Some(&starts),
        );
        super::ext::nonzero_where(&mut t, &same_reads, &starts, &act);
        t.flush(
            Direction::Pull,
            "column weights: run's eq".into(),
            Relay::at(bus, &same_at, same_reads.clone(), &same),
            Some(&starts),
        );
        t.flush(
            Direction::Push,
            "column weights: run's eq back".into(),
            Relay::at(bus, &same_at, &same_reads * gpow(1), &same),
            Some(&starts),
        );
        // A move reads the lower level's variable of the point; to take a node takes its selector.
        super::ext::nonzero_where(&mut t, &var_reads, &moves, &act);
        t.flush(
            Direction::Pull,
            "column weights: coordinate".into(),
            Relay::at(bus, &var_low, var_reads.clone(), &coordinate),
            Some(&moves),
        );
        t.flush(
            Direction::Push,
            "column weights: coordinate back".into(),
            Relay::at(bus, &var_low, &var_reads * gpow(1), &coordinate),
            Some(&moves),
        );
        t.flush(
            Direction::Pull,
            "column weights: node's selector".into(),
            Selectors::node(bus, &ret, &c(STACK_SIDE), &node, &level, &selector, &Expr::one()),
            Some(&take),
        );
        t.flush(
            Direction::Push,
            "column weights: return".into(),
            Self::returned(bus, &ret, &weight_next, &total_next),
            Some(&last),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            ret,
            cnt,
            act,
            cont,
            last,
            starts,
            ends,
            keep,
            reset,
            take,
            up,
            down,
            moves,
            index,
            top,
            past,
            node,
            node_next,
            node_low,
            node_high,
            block,
            block_next,
            block_stepped,
            step,
            step_next,
            step_low,
            step_high,
            var,
            var_next,
            var_low,
            var_reads,
            var_first,
            end_id,
            same_id,
            same_at,
            same_reads,
            level,
            scale,
            same,
            power,
            power_next,
            power_low,
            power_squared,
            product,
            product_next,
            product_low,
            coordinate,
            factor,
            product_step,
            selector,
            weight,
            weight_next,
            weight_stepped,
            first_term,
            term,
            sum,
            sum_next,
            weighted,
            total,
            total_next,
        }
    }

    /// The two tuples that call the table at row `entry` for the caller `ret`, over `count` rows: the claims are
    /// batched by the powers of `scale`, the first column's is the first power, the point WHIR ends on is on the
    /// relay channel from `end_id` on, and `eq` by height from `same_id` on.
    pub fn call(
        bus: &Bus,
        entry: &Expr,
        ret: &Expr,
        count: Expr,
        scale: &Ext,
        end_id: Expr,
        same_id: Expr,
    ) -> [Vec<Expr>; 2] {
        let places = [
            vec![
                Expr::constant(bus.cw_wire),
                entry.clone(),
                ret.clone(),
                count,
                Expr::one(),
                Expr::one(),
            ],
            vec![Expr::zero(); 6],
            scale.coords().to_vec(),
            vec![end_id, same_id],
        ]
        .concat();
        let values = [
            vec![Expr::constant(bus.cw_more), entry.clone()],
            vec![Expr::zero(); 8],
            scale.coords().to_vec(),
            vec![Expr::zero(); 2],
        ]
        .concat();
        [places, values]
    }

    /// The tuple that gives the rows of the caller `ret` their run `index`: `g` to its table's height, the node of
    /// its first block and the node past its last.
    pub fn run(bus: &Bus, ret: &Expr, index: Expr, top: Expr, first: &Expr, past: &Expr) -> Vec<Expr> {
        vec![
            Expr::constant(bus.cw_run),
            ret.clone(),
            index,
            top,
            first.clone(),
            past.clone(),
        ]
    }

    /// The tuple the table returns to the caller `ret`: the power of `s` the claim past the columns takes, and the
    /// columns' batched weight.
    pub fn returned(bus: &Bus, ret: &Expr, weight: &Ext, total: &Ext) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.cw_ret), ret.clone()],
            weight.coords().to_vec(),
            total.coords().to_vec(),
        ]
        .concat()
    }

    /// Walk a child's runs for the caller `ret`, each by its steps: `scale` is the batching challenge, `end` the
    /// point WHIR ends on and `sames` the `eq`s by height, both on the relay channel, and `selectors` the selectors
    /// of the stack's nodes the steps take, with the relay's identifier each comes with.
    /// Returns the power of `s` past the columns, and the columns' batched weight.
    ///
    /// # Panics
    ///
    /// If a walk does not end on the block past its run.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn walk(
        &self,
        trace: &mut Trace,
        ret: u64,
        runs: &[(Run, Vec<Step>)],
        scale: E,
        end: &mut Relay,
        sames: &mut Relay,
        selectors: &dyn Fn(u64) -> (u64, E),
    ) -> (E, E) {
        let rows: usize = runs.iter().map(|(_, steps)| steps.len()).sum();
        let mut left = rows as u64;
        let (mut weight, mut total) = (scale, E::ZERO);
        let (end_id, same_id) = (end.id(0), sames.id(0));
        for (number, (run, steps)) in runs.iter().enumerate() {
            let (same_at, same_reads, same) = sames.read(run.height);
            let (mut node, mut block, mut level) = (run.first, run.first, 0usize);
            let (mut power, mut product, mut sum) = (scale, E::ONE, E::ZERO);
            // The powers and the products of the levels the walk has been on.
            let mut below: Vec<(E, E)> = Vec::new();
            for (i, &step) in steps.iter().enumerate() {
                let (more, starts, ends) = (left > 1, i == 0, i + 1 == steps.len());
                let mut row = trace.row(self.table);
                row.set(&self.ret, ret);
                row.set(&self.cnt, gpow(left).0);
                row.set(&self.act, 1);
                row.set(&self.cont, u64::from(more));
                row.set(&self.last, u64::from(!more));
                row.set(&self.starts, u64::from(starts));
                row.set(&self.ends, u64::from(ends));
                row.set(&self.keep, u64::from(more && !ends));
                row.set(&self.reset, u64::from(more && ends));
                row.set(&self.index, gpow(number as u64).0);
                row.set(&self.top, gpow(run.height as u64).0);
                row.set(&self.past, gpow(run.past).0);
                row.set(&self.end_id, end_id);
                row.set(&self.same_id, same_id);
                row.set(&self.var_first, end.id(run.height));
                row.set(&self.same_at, same_at);
                if starts {
                    row.set(&self.same_reads, same_reads);
                }
                row.set_ext(&self.scale, scale);
                row.set_ext(&self.same, same);
                row.set(&self.node, gpow(node).0);
                row.set(&self.block, gpow(block).0);
                row.set(&self.block_stepped, gpow(block + (1 << level)).0);
                row.set(&self.step, gpow(1 << level).0);
                row.set(&self.var, end.id(run.height + level));
                row.set_ext(&self.power, power);
                row.set_ext(&self.product, product);
                row.set_ext(&self.weight, weight);
                row.set_ext(&self.weight_stepped, weight * power);
                row.set_ext(&self.sum, sum);
                row.set_ext(&self.total, total);
                match step {
                    Step::Rest => {}
                    Step::Take => {
                        let (level_id, selector) = selectors(node);
                        let first_term = weight * selector;
                        row.set(&self.take, 1);
                        row.set(&self.level, level_id);
                        row.set_ext(&self.selector, selector);
                        row.set_ext(&self.first_term, first_term);
                        row.set_ext(&self.term, first_term * product);
                        sum += first_term * product;
                        weight *= power;
                        node += 1;
                        block += 1 << level;
                    }
                    Step::Up | Step::Down => {
                        // The lower level's values: the row's own on the way up, those it leaves on the way down.
                        let up = step == Step::Up;
                        let (low_node, low_level) = if up { (node, level) } else { (2 * node, level - 1) };
                        let (low_power, low_product) = if up {
                            (power, product)
                        } else {
                            below.pop().expect("a level the walk came up from")
                        };
                        let (var_low, var_reads, coordinate) = end.read(run.height + low_level);
                        let factor = coordinate * (low_power + E::ONE);
                        row.set(if up { &self.up } else { &self.down }, 1);
                        row.set(&self.moves, 1);
                        row.set(&self.node_low, gpow(low_node).0);
                        row.set(&self.node_high, gpow(low_node >> 1).0);
                        row.set(&self.step_low, gpow(1 << low_level).0);
                        row.set(&self.step_high, gpow(2 << low_level).0);
                        row.set(&self.var_low, var_low);
                        row.set(&self.var_reads, var_reads);
                        row.set_ext(&self.coordinate, coordinate);
                        row.set_ext(&self.power_low, low_power);
                        row.set_ext(&self.power_squared, low_power.square());
                        row.set_ext(&self.product_low, low_product);
                        row.set_ext(&self.factor, factor);
                        row.set_ext(&self.product_step, low_product * factor);
                        if up {
                            assert_eq!(node & 1, 0, "a node that is a first child");
                            below.push((power, product));
                            power = power.square();
                            product += product * factor;
                            node >>= 1;
                            level += 1;
                        } else {
                            assert_eq!(low_power.square(), power, "the level below");
                            assert_eq!(low_product + low_product * factor, product, "the level below's product");
                            (power, product) = (low_power, low_product);
                            node <<= 1;
                            level -= 1;
                        }
                    }
                }
                row.set(&self.node_next, gpow(node).0);
                row.set(&self.block_next, gpow(block).0);
                row.set(&self.step_next, gpow(1 << level).0);
                row.set(&self.var_next, end.id(run.height + level));
                row.set_ext(&self.power_next, power);
                row.set_ext(&self.product_next, product);
                row.set_ext(&self.weight_next, weight);
                row.set_ext(&self.sum_next, sum);
                row.set_ext(&self.weighted, same * sum);
                if ends {
                    assert_eq!(block, run.past, "run {number}: the walk ends past its last block");
                    total += same * sum;
                }
                row.set_ext(&self.total_next, total);
                left -= 1;
                trace.push(self.table, row);
            }
        }
        (weight, total)
    }
}
