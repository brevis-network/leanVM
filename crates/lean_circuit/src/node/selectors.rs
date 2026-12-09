//! The selectors of a child's blocks in the node: a row a node of a bus's tree above a block.
//!
//! A block's selector in the bus's last check is `eq` of its place and the bus's point past the block's variables.
//! By the tree's heap that is a product down from the root: the root's is one, and a node's children take the
//! node's times `1 + zeta_v` and times `zeta_v`, `v` the variable the node splits on, the bus's last at the root.
//!
//! A row takes a node's selector, reads the node's variable of the bus's point on the relay channel, and hands the
//! children theirs, where a block lies under them. The flushes' rows take their blocks', and the child's row the
//! public tuple's. A node is handed out once, so a block's selector is the one its place gives.

use std::collections::{BTreeMap, BTreeSet};

use verifier::E;
use verifier::circuit::{Count, Direction, Expr, TableBuilder, TableKind, gpow};

use super::ext::{Ext, define};
use super::{Bus, Relay, Trace, g_inv};

/// The selectors' table.
#[derive(Clone, Debug)]
pub struct Selectors {
    /// Its index among the circuit's tables.
    pub table: usize,
    ret: Expr,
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
    /// Whether a block lies under each child.
    first_on: Expr,
    second_on: Expr,
}

impl Selectors {
    /// The table, of `rows` rows: one a node above a block.
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node selectors", rows);
        let [ret, side, node, square, level, reads] =
            ["ret", "side", "node", "square", "level", "reads"].map(|name| t.committed(name));
        let [first_on, second_on] = ["first on", "second on"].map(|name| t.boolean(name));
        let [zeta, selector] = ["zeta", "selector"].map(|name| Ext::committed(&mut t, name));
        let second = define(&mut t, "second", &selector.times(&zeta));
        t.constrain(&(&square + &(&node * &node)));

        t.pull("selector: node", Self::node(bus, &ret, &side, &node, &level, &selector));
        t.pull("selector: variable", Relay::at(bus, &level, reads.clone(), &zeta));
        t.push(
            "selector: variable back",
            Relay::at(bus, &level, &reads * gpow(1), &zeta),
        );
        let below = &level * g_inv();
        t.flush(
            Direction::Push,
            "selector: first child".into(),
            Self::node(bus, &ret, &side, &square, &below, &selector.plus(&second)),
            Some(&first_on),
        );
        t.flush(
            Direction::Push,
            "selector: second child".into(),
            Self::node(bus, &ret, &side, &(&square * gpow(1)), &below, &second),
            Some(&second_on),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            ret,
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
        }
    }

    /// The tuple of the caller `ret`'s node `node` of the side `side`: `level` is the relay's identifier of the
    /// variable below the node, and `selector` the node's selector.
    pub fn node(bus: &Bus, ret: &Expr, side: &Expr, node: &Expr, level: &Expr, selector: &Ext) -> Vec<Expr> {
        [
            vec![
                Expr::constant(bus.sl_node),
                ret.clone(),
                side.clone(),
                node.clone(),
                level.clone(),
            ],
            selector.coords().to_vec(),
        ]
        .concat()
    }

    /// Walk the nodes above a child's blocks for the caller `ret`: the bus is `depth` deep, `zeta` is its point on
    /// the relay channel, and `blocks` each side's blocks' nodes. Returns each side's blocks' selectors, by node.
    ///
    /// # Panics
    ///
    /// If a block lies under another.
    pub fn walk(
        &self,
        trace: &mut Trace,
        ret: u64,
        zeta: &mut Relay,
        depth: usize,
        blocks: [&[u64]; 2],
    ) -> [BTreeMap<u64, E>; 2] {
        let mut out = [BTreeMap::new(), BTreeMap::new()];
        for (side, blocks) in blocks.into_iter().enumerate() {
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
            let mut selectors = BTreeMap::from([(1u64, E::ONE)]);
            for &node in &above {
                let selector = selectors[&node];
                let variable = depth - 1 - node.ilog2() as usize;
                let (level, reads, coordinate) = zeta.read(variable);
                let second = selector * coordinate;
                let on = |child: u64| u64::from(above.contains(&child) || blocks.contains(&child));
                let mut row = trace.row(self.table);
                row.set(&self.ret, ret);
                row.set(&self.side, side as u64);
                row.set(&self.node, gpow(node).0);
                row.set(&self.square, gpow(2 * node).0);
                row.set(&self.level, level);
                row.set(&self.reads, reads);
                row.set_ext(&self.zeta, coordinate);
                row.set_ext(&self.selector, selector);
                row.set_ext(&self.second, second);
                row.set(&self.first_on, on(2 * node));
                row.set(&self.second_on, on(2 * node + 1));
                trace.push(self.table, row);
                selectors.insert(2 * node, selector + second);
                selectors.insert(2 * node + 1, second);
            }
            out[side] = blocks.iter().map(|block| (*block, selectors[block])).collect();
        }
        out
    }
}
