//! The order of a child's blocks in the node: a row a step down the heights, or a table.
//!
//! The bus's two trees lay their blocks end to end, the largest first and ties by index. A table's flushes of a side
//! are as many blocks of the table's height, and the public tuple is a block of one leaf, the first of its size on
//! the push side. A block's place is its node in the tree's heap: the root is node 1, and node `i` has the children
//! `2i` and `2i + 1`. A block of `2^h` leaves at offset `o` of a tree `D` deep is the node `(2^D + o) >> h`.
//!
//! The rows walk the heights from the tree's depth down to zero, and at a height the tables that high, by index.
//! They carry each side's next free node as a power of `g`: a step down squares it, the node's first child, and a
//! block takes it one further. A table's row gives the table's row of the shape the two, and takes back the two past
//! the table's blocks.
//!
//! The child's stack lays its blocks the same way: a table's committed columns are as many blocks of the table's
//! height, and the Keccak states' block is the first of its size. So a child takes two walks, told apart by a mode:
//! the bus's, and the stack's on the first of the two sides. Each has one block that is no table's, which takes its
//! node on the step down to the block's height.
//!
//! A table's index is the one before it at its height, plus one and a number of six bits: so the order is the native
//! verifier's, and a child has at most 64 tables.

use verifier::K;
use verifier::circuit::{Count, Direction, Expr, TableBuilder, TableKind};

use super::gpow;

use super::{Bus, Trace, g_inv, next_ids, row_ids};

/// Bits of the gap between a table's index and the one before it at its height.
const GAP_BITS: usize = 6;

/// A table's blocks on the two sides, push then pull: the node its first takes, and the one past its last.
pub type Nodes = [[u64; 2]; 2];

/// The order's table.
#[derive(Clone, Debug)]
pub struct Order {
    /// Its index among the circuit's tables.
    pub table: usize,
    ret: Expr,
    cnt: Expr,
    act: Expr,
    cont: Expr,
    last: Expr,
    /// The walk's mode, zero the bus's and one the stack's, and `g` to one more than the height of the block that is
    /// no table's.
    mode: Expr,
    target: Expr,
    /// Whether the row steps a height down or is a table's, each alone and where another row follows, and whether
    /// the step is the one to the height of the block that is no table's, which takes its node there.
    down: Expr,
    tab: Expr,
    down_cont: Expr,
    tab_cont: Expr,
    public: Expr,
    /// `g` to the height the rows are at, to the index of the table before at this height, and to the row's.
    height: Expr,
    previous: Expr,
    index: Expr,
    gap: Vec<Expr>,
    pairs: Vec<Expr>,
    quad: Expr,
    jump: Expr,
    /// Each side's next free node, as a power of `g`: before the row, squared, and after the row.
    free: [Expr; 2],
    squares: [Expr; 2],
    next: [Expr; 2],
}

impl Order {
    /// The table, of `rows` rows: the bus's depth and the child's tables.
    #[allow(clippy::too_many_lines)]
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node blocks' order", rows);
        let [ret, cnt, act, height, previous, index, quad, jump, mode, target] = [
            "ret", "cnt", "act", "height", "previous", "index", "quad", "jump", "mode", "target",
        ]
        .map(|name| t.committed(name));
        let [cont, last, down, tab, down_cont, tab_cont, public] =
            ["cont", "last", "down", "tab", "down cont", "tab cont", "public"].map(|name| t.boolean(name));
        let gap: Vec<Expr> = (0..GAP_BITS).map(|j| t.boolean(format!("gap {j}"))).collect();
        let pairs: Vec<Expr> = (0..GAP_BITS / 2).map(|j| t.committed(format!("pair {j}"))).collect();
        let free = ["free push node", "free pull node"].map(|name| t.committed(name));
        let squares = ["push node squared", "pull node squared"].map(|name| t.committed(name));
        let next = ["free push node'", "free pull node'"].map(|name| t.committed(name));
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));
        t.constrain(&(&(&act + &cont) + &last));
        t.constrain(&(&(&act + &down) + &tab));
        t.constrain(&(&down_cont + &(&down * &cont)));
        t.constrain(&(&(&tab_cont + &cont) + &down_cont));
        // The block that is no table's takes its node on the step down to its height.
        t.constrain(&(&public * &(&act + &down)));
        t.constrain(&(&public * &(&height + &target)));
        // `g` to the gap, by its bits; the row's index is the one before, one and the gap further.
        let bit = |j: usize| &gap[j] * (gpow(1 << j) + K(1));
        for (j, pair) in pairs.iter().enumerate() {
            let product = &(&act + &bit(2 * j)) * &(&Expr::one() + &bit(2 * j + 1));
            t.constrain(&(pair + &product));
        }
        t.constrain(&(&quad + &(&pairs[0] * &pairs[1])));
        t.constrain(&(&jump + &(&quad * &pairs[2])));
        t.constrain(&(&index + &(&(&previous * &jump) * gpow(1))));
        // A step down squares the two nodes; the one to the other block's height takes the first side's one further,
        // past that block's.
        for side in 0..2 {
            t.constrain(&(&squares[side] + &(&free[side] * &free[side])));
        }
        t.constrain(&(&(&down + &public) * &(&next[0] + &squares[0])));
        t.constrain(&(&public * &(&next[0] + &(&squares[0] * gpow(1)))));
        t.constrain(&(&down * &(&next[1] + &squares[1])));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let state = |id: Expr, cnt: Expr, height: Expr, previous: Expr, free: &[Expr; 2]| {
            vec![
                c(bus.od_wire),
                id,
                ret.clone(),
                cnt,
                act.clone(),
                mode.clone(),
                target.clone(),
                height,
                previous,
                free[0].clone(),
                free[1].clone(),
            ]
        };
        t.pull(
            "order: state",
            state(id, cnt.clone(), height.clone(), previous.clone(), &free),
        );
        t.flush(
            Direction::Push,
            "order: state past a table".into(),
            state(next_id.clone(), &cnt * g_inv(), height.clone(), index.clone(), &next),
            Some(&tab_cont),
        );
        // A height's first table may be any: the one before it is the index less than zero.
        t.flush(
            Direction::Push,
            "order: state a height down".into(),
            state(next_id, &cnt * g_inv(), &height * g_inv(), c(g_inv()), &next),
            Some(&down_cont),
        );
        t.flush(
            Direction::Push,
            "order: table's nodes".into(),
            Self::nodes(bus, &ret, &mode, index.clone(), height.clone(), &free, &next),
            Some(&tab),
        );
        t.flush(
            Direction::Push,
            "order: public tuple's node".into(),
            Self::public(bus, &ret, &mode, &squares[0]),
            Some(&public),
        );
        t.flush(
            Direction::Push,
            "order: return".into(),
            Self::returned(bus, &ret, &mode),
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
            down,
            tab,
            mode,
            target,
            down_cont,
            tab_cont,
            public,
            height,
            previous,
            index,
            gap,
            pairs,
            quad,
            jump,
            free,
            squares,
            next,
        }
    }

    /// The tuple that calls the table at row `entry` for the caller `ret`, in the mode `mode`, over `count` rows,
    /// from the tree's depth `depth`, as a power of `g`: both sides' first free node is the root. `target` is `g` to
    /// one more than the height of the block that is no table's.
    pub fn call(bus: &Bus, entry: &Expr, ret: &Expr, mode: Expr, count: Expr, depth: Expr, target: Expr) -> Vec<Expr> {
        vec![
            Expr::constant(bus.od_wire),
            entry.clone(),
            ret.clone(),
            count,
            Expr::one(),
            mode,
            target,
            depth,
            Expr::constant(g_inv()),
            Expr::constant(gpow(1)),
            Expr::constant(gpow(1)),
        ]
    }

    /// The tuple that gives the caller `ret`'s table `index`, of the height `height`, its blocks' nodes in the walk
    /// of the mode `mode`: each side's first, and the one past its last.
    pub fn nodes(
        bus: &Bus,
        ret: &Expr,
        mode: &Expr,
        index: Expr,
        height: Expr,
        first: &[Expr; 2],
        past: &[Expr; 2],
    ) -> Vec<Expr> {
        vec![
            Expr::constant(bus.od_table),
            ret.clone(),
            mode.clone(),
            index,
            height,
            first[0].clone(),
            first[1].clone(),
            past[0].clone(),
            past[1].clone(),
        ]
    }

    /// The tuple that hands the caller `ret` the node of the block that is no table's, in the walk of the mode
    /// `mode`: the public tuple's on the bus, the Keccak states' in the stack.
    pub fn public(bus: &Bus, ret: &Expr, mode: &Expr, node: &Expr) -> Vec<Expr> {
        vec![Expr::constant(bus.od_public), ret.clone(), mode.clone(), node.clone()]
    }

    /// The tuple the walk of the mode `mode` returns to the caller `ret`.
    pub fn returned(bus: &Bus, ret: &Expr, mode: &Expr) -> Vec<Expr> {
        vec![Expr::constant(bus.od_ret), ret.clone(), mode.clone()]
    }

    /// Walk a child's blocks for the caller `ret`, in the mode `mode`: the tree is `depth` deep, `tables` holds each
    /// table's height and how many blocks it has a side, and the block that is no table's is `other` high.
    /// Returns each table's nodes, and that block's.
    ///
    /// # Panics
    ///
    /// If a table is higher than the tree is deep, the tables' indices are too far apart, or the other block is as
    /// high as the tree.
    pub fn walk(
        &self,
        trace: &mut Trace,
        ret: u64,
        mode: u64,
        depth: usize,
        tables: &[(usize, [u64; 2])],
        other: usize,
    ) -> (Vec<Nodes>, u64) {
        // The steps: at each height from the depth down, the tables that high by index, then the step down.
        enum Step {
            Down,
            Table(usize),
        }
        let mut steps = Vec::new();
        for height in (0..=depth).rev() {
            steps.extend((0..tables.len()).filter(|&t| tables[t].0 == height).map(Step::Table));
            if height > 0 {
                steps.push(Step::Down);
            }
        }
        assert_eq!(
            steps.len(),
            depth + tables.len(),
            "a table is higher than the tree is deep"
        );
        assert!(other < depth, "a block that is no table's, as high as the tree");
        let mut nodes = vec![[[0; 2]; 2]; tables.len()];
        let mut public = 0;
        let (mut height, mut previous, mut free) = (depth, None::<usize>, [1u64; 2]);
        for (i, step) in steps.iter().enumerate() {
            let left = (steps.len() - i) as u64;
            let more = left > 1;
            let mut row = trace.row(self.table);
            row.set(&self.ret, ret);
            row.set(&self.cnt, gpow(left).0);
            row.set(&self.act, 1);
            row.set(&self.mode, mode);
            row.set(&self.target, gpow(other as u64 + 1).0);
            row.set(&self.cont, u64::from(more));
            row.set(&self.last, u64::from(!more));
            row.set(&self.height, gpow(height as u64).0);
            let before = previous.map_or(g_inv(), |index| gpow(index as u64));
            row.set(&self.previous, before.0);
            for side in 0..2 {
                row.set(&self.free[side], gpow(free[side]).0);
                row.set(&self.squares[side], gpow(2 * free[side]).0);
            }
            // The gap: none on a step down, where the index the row holds is one past the one before.
            let gap = match *step {
                Step::Down => 0,
                Step::Table(index) => {
                    let gap = previous.map_or(index, |before| index - before - 1);
                    assert!(gap < 1 << GAP_BITS, "tables' indices at a height are too far apart");
                    gap
                }
            };
            let bit = |j: usize| if gap >> j & 1 == 1 { gpow(1 << j) } else { K(1) };
            for (j, column) in self.gap.iter().enumerate() {
                row.set(column, (gap >> j & 1) as u64);
            }
            let pairs: Vec<K> = (0..GAP_BITS / 2).map(|j| bit(2 * j) * bit(2 * j + 1)).collect();
            for (column, pair) in self.pairs.iter().zip(&pairs) {
                row.set(column, pair.0);
            }
            row.set(&self.quad, (pairs[0] * pairs[1]).0);
            row.set(&self.jump, gpow(gap as u64).0);
            row.set(&self.index, (before * gpow(gap as u64 + 1)).0);
            match *step {
                Step::Down => {
                    let to_other = height == other + 1;
                    row.set(&self.down, 1);
                    row.set(&self.down_cont, u64::from(more));
                    row.set(&self.public, u64::from(to_other));
                    free = free.map(|node| 2 * node);
                    if to_other {
                        public = free[0];
                        free[0] += 1;
                    }
                    height -= 1;
                    previous = None;
                }
                Step::Table(index) => {
                    row.set(&self.tab, 1);
                    row.set(&self.tab_cont, u64::from(more));
                    nodes[index][0] = free;
                    for side in 0..2 {
                        free[side] += tables[index].1[side];
                    }
                    nodes[index][1] = free;
                    previous = Some(index);
                }
            }
            for (column, &node) in self.next.iter().zip(&free) {
                row.set(column, gpow(node).0);
            }
            trace.push(self.table, row);
        }
        (nodes, public)
    }
}
