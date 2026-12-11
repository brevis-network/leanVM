//! The selectors of a child's blocks in the node: a row a node of a bus's tree above a block.
//!
//! A block's selector in the bus's last check is `eq` of its place and the bus's point past the block's variables.
//! By the tree's heap that is a product down from the root: the root's is one, and a node's children take the
//! node's times `1 + zeta_v` and times `zeta_v`, `v` the variable the node splits on, the bus's last at the root.
//!
//! A row takes a node's selector, reads the node's variable of the bus's point on the relay channel, and hands the
//! children theirs, where a block lies under them. The flushes' rows take their blocks', and the child's row the
//! public tuple's. A node is handed out once, so a block's selector is the one its place gives.
//!
//! The child's stack is a third tree, over the point WHIR ends on: the rows that weigh the stacked columns take
//! its nodes. A row can also show its own node's selector, to the child's row, which needs the Keccak states'
//! block's while the columns in that block's slots take nodes under it.
//!
//! A row hands a child on at least, so a node the rows hand out has a block under it. A tree's root tells the
//! child's row whether a block lies under its second child: a tree whose blocks fit its first half is deeper than
//! its blocks need.

use std::collections::{BTreeMap, BTreeSet};

use verifier::E;
use verifier::circuit::{Count, Direction, Expr, TableBuilder, TableKind};

use super::gpow;

use super::ext::{Ext, define};
use super::{Bus, Relay, Trace, g_inv};

/// The selectors' table.
#[derive(Clone, Debug)]
pub struct Selectors {
    /// Its index among the circuit's tables.
    pub table: usize,
    ret: Expr,
    act: Expr,
    side: Expr,
    /// The node, as a power of `g`, and its square, its first child.
    node: Expr,
    square: Expr,
    /// The relay's identifier of the variable the node splits on, and how often it was read before.
    level: Expr,
    reads: Expr,
    zeta: Ext,
    selector: Ext,
    /// The second child's selector; the first's is the node's less it.
    second: Ext,
    /// Whether a block lies under each child, whether the row shows its own selector, and whether its node is the
    /// tree's root.
    first_on: Expr,
    second_on: Expr,
    shows: Expr,
    root: Expr,
}

impl Selectors {
    /// The table, of `rows` rows: one a node above a block.
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node selectors", rows);
        let [ret, side, node, square, level, reads] =
            ["ret", "side", "node", "square", "level", "reads"].map(|name| t.committed(name));
        let [act, first_on, second_on, shows, root] =
            ["act", "first on", "second on", "shows", "root"].map(|name| t.boolean(name));
        // A block lies under one child at least; the root is node 1.
        t.constrain(&(&(&act + &first_on) * &(&act + &second_on)));
        t.constrain(&(&root * &(node.clone() + gpow(1))));
        let [zeta, selector] = ["zeta", "selector"].map(|name| Ext::committed(&mut t, name));
        let second = define(&mut t, "second", &selector.times(&zeta));
        t.constrain(&(&square + &(&node * &node)));

        t.pull(
            "selector: node",
            Self::node(bus, &ret, &side, &node, &level, &selector, &act),
        );
        super::ext::nonzero(&mut t, &reads, &act);
        t.pull("selector: variable", Relay::at(bus, &level, reads.clone(), &zeta));
        t.push(
            "selector: variable back",
            Relay::at(bus, &level, &reads * gpow(1), &zeta),
        );
        let below = &level * g_inv();
        t.flush(
            Direction::Push,
            "selector: first child".into(),
            Self::node(bus, &ret, &side, &square, &below, &selector.plus(&second), &act),
            Some(&first_on),
        );
        t.flush(
            Direction::Push,
            "selector: second child".into(),
            Self::node(bus, &ret, &side, &(&square * gpow(1)), &below, &second, &act),
            Some(&second_on),
        );
        t.flush(
            Direction::Push,
            "selector: root's second child".into(),
            Self::top(bus, &ret, &side, &second_on),
            Some(&root),
        );
        t.flush(
            Direction::Push,
            "selector: shown".into(),
            Self::shown(bus, &ret, &side, &node, &selector),
            Some(&shows),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            ret,
            act,
            side,
            node,
            square,
            level,
            reads,
            zeta,
            selector,
            second,
            first_on,
            second_on,
            shows,
            root,
        }
    }

    /// The tuple that tells the caller `ret` whether a block lies under the second child of the root of the side
    /// `side`.
    pub fn top(bus: &Bus, ret: &Expr, side: &Expr, second_on: &Expr) -> Vec<Expr> {
        vec![Expr::constant(bus.sl_top), ret.clone(), side.clone(), second_on.clone()]
    }

    /// The tuple that shows the caller `ret` the selector of the node `node` of the side `side`, a node above blocks.
    pub fn shown(bus: &Bus, ret: &Expr, side: &Expr, node: &Expr, selector: &Ext) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.sl_show), ret.clone(), side.clone(), node.clone()],
            selector.coords().to_vec(),
        ]
        .concat()
    }

    /// The tuple of the caller `ret`'s node `node` of the side `side`: `level` is the relay's identifier of the
    /// variable below the node, `selector` the node's selector, and `act` the one a row that walks the tree takes.
    pub fn node(
        bus: &Bus,
        ret: &Expr,
        side: &Expr,
        node: &Expr,
        level: &Expr,
        selector: &Ext,
        act: &Expr,
    ) -> Vec<Expr> {
        [
            vec![
                Expr::constant(bus.sl_node),
                ret.clone(),
                side.clone(),
                node.clone(),
                level.clone(),
            ],
            selector.coords().to_vec(),
            vec![act.clone()],
        ]
        .concat()
    }

    /// Walk the nodes above the blocks of one of a child's trees for the caller `ret`: the tree is the side `side`
    /// and `depth` deep, `point` is its point on the relay channel, `blocks` its blocks' nodes, and `shown` the nodes
    /// above blocks whose rows show their selectors.
    /// Returns, by node, each block's and each shown node's selector, with the relay's identifier of the variable
    /// below the node, which the selector comes with; and whether a block lies under the root's second child.
    ///
    /// # Panics
    ///
    /// If a block lies under another, or a shown node is above no block.
    pub fn walk(
        &self,
        trace: &mut Trace,
        ret: u64,
        point: &mut Relay,
        depth: usize,
        side: u64,
        blocks: &[u64],
        shown: &[u64],
    ) -> (BTreeMap<u64, (u64, E)>, bool) {
        let mut top = false;
        let blocks: BTreeSet<u64> = blocks.iter().copied().collect();
        // The nodes above a block, the root first.
        let mut above = BTreeSet::new();
        for &block in &blocks {
            let mut node = block >> 1;
            while node > 0 && above.insert(node) {
                node >>= 1;
            }
        }
        assert!(above.is_disjoint(&blocks), "a block under another");
        assert!(
            shown.iter().all(|node| above.contains(node)),
            "a shown node above no block"
        );
        let below = |point: &Relay, node: u64| point.below(depth - node.ilog2() as usize);
        let mut selectors = BTreeMap::from([(1u64, E::ONE)]);
        let mut out = BTreeMap::new();
        for &node in &above {
            let selector = selectors[&node];
            let variable = depth - 1 - node.ilog2() as usize;
            let (level, reads, coordinate) = point.read(variable);
            let second = selector * coordinate;
            let on = |child: u64| u64::from(above.contains(&child) || blocks.contains(&child));
            let mut row = trace.row(self.table);
            row.set(&self.ret, ret);
            row.set(&self.act, 1);
            row.set(&self.side, side);
            row.set(&self.node, gpow(node).0);
            if node == 1 {
                row.set(&self.root, 1);
                top = on(3) == 1;
            }
            row.set(&self.square, gpow(2 * node).0);
            row.set(&self.level, level);
            row.set(&self.reads, reads);
            row.set_ext(&self.zeta, coordinate);
            row.set_ext(&self.selector, selector);
            row.set_ext(&self.second, second);
            row.set(&self.first_on, on(2 * node));
            row.set(&self.second_on, on(2 * node + 1));
            if shown.contains(&node) {
                row.set(&self.shows, 1);
                out.insert(node, (below(point, node), selector));
            }
            trace.push(self.table, row);
            selectors.insert(2 * node, selector + second);
            selectors.insert(2 * node + 1, second);
        }
        for &block in &blocks {
            out.insert(block, (below(point, block), selectors[&block]));
        }
        (out, top)
    }
}
