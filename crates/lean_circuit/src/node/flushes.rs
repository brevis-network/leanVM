//! A child's flushes in the node: a row a flush.
//!
//! A flush is a block of one of the bus's two trees. The table sumcheck's last check takes each table's flushes'
//! leaves at the point, each under its block's selector, summed a side of the bus.
//! A row takes its flush's leaf, which the rows of the child's program hand out, multiplies it by the selector, and
//! adds it to its side's sum; the last of a table's rows hands the two sums to the table's row of the shape.
//!
//! The program hands a leaf out less its last term, which the row adds: `beta`, the fingerprint's, for a flush with
//! no gate, and the one of `1 + gate (1 + fingerprint)` for a gated one.
//!
//! A table's flushes of a side take the side's nodes one after another, from the node the table's row of the shape
//! gives the table's first row; the last row hands back the two nodes past the table's. A row takes its node's
//! selector from the rows that walk the tree.
//!
//! The table sumcheck starts from what the tables owe the bus's trees: a side, each block's selector, once and once
//! more under what the block's padding rows add. The rows sum those too, and the last hands the two sums back.
//!
//! What a block's padding rows add comes from the rows of the child's program, for the flushes whose padding rows
//! add something.
//!
//! Which table a flush is of, its side, whether it is gated, whether it is its table's first or its last, and
//! whether its padding rows add something are the flush's entry among the node's kinds, which the row reads.

use verifier::circuit::{Count, Direction, Expr, TableBuilder, TableKind};

use super::gpow;
use verifier::{E, K};

use super::ext::{Ext, define};
use super::interp::Program;
use super::kinds::{self, Kinds, Section};
use super::order::Nodes;
use super::selectors::Selectors;
use super::{Bus, Trace, g_inv, next_ids, row_ids};

/// A child's flush, as the flushes' rows take it: its table, whether it pulls, whether it is gated, its leaf at the
/// point, its block's node in its side's tree, the relay's identifier of the variable below the block, the block's
/// selector, and what the block's padding rows add to what its table owes.
#[derive(Clone, Copy, Debug)]
pub struct FlushAt {
    pub table: usize,
    pub pull: bool,
    pub gated: bool,
    pub leaf: E,
    pub node: u64,
    pub level: u64,
    pub selector: E,
    /// What the block's padding rows add, where a unit of the program hands it.
    pub padding: Option<E>,
}

/// The flushes' table.
#[derive(Clone, Debug)]
pub struct Flushes {
    /// Its index among the circuit's tables.
    pub table: usize,
    ret: Expr,
    cnt: Expr,
    act: Expr,
    cont: Expr,
    last: Expr,
    index: Expr,
    /// The kind's: the flush's table, whether it pulls, whether it is gated, and whether it is its table's first or
    /// its last.
    of: Expr,
    pull: Expr,
    gated: Expr,
    starts: Expr,
    ends: Expr,
    /// Whether the next row is in the same table.
    keep: Expr,
    reset: Expr,
    beta: Ext,
    leaf: Ext,
    /// Each side's next free node, as a power of `g`, before the row and after; the row's own; and the relay's
    /// identifier that comes with the node's selector.
    free: [Expr; 2],
    free_next: [Expr; 2],
    node: Expr,
    level: Expr,
    selector: Ext,
    weighted: Ext,
    /// The table's sums so far, the push side's and the pull side's, before the row and after.
    sums: [Ext; 2],
    sums_next: [Ext; 2],
    /// What the block's padding rows add, the selector under one more than it, and what the blocks so far owe the
    /// two trees, before the row and after.
    pads: Expr,
    padding: Ext,
    padded: Ext,
    owed: [Ext; 2],
    owed_next: [Ext; 2],
    /// The flush's entry among the node's kinds: the identifier the child's kind's flushes' entries start from,
    /// and how often this one was read before.
    entries: Expr,
    entry_reads: Expr,
}

impl Flushes {
    /// The table, of `rows` flushes.
    #[allow(clippy::too_many_lines)]
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node flushes", rows);
        let [ret, cnt, act, index, of, node, level] =
            ["ret", "cnt", "act", "index", "of", "node", "level"].map(|name| t.committed(name));
        let [cont, last, pull, gated, starts, ends, keep, reset] =
            ["cont", "last", "pull", "gated", "starts", "ends", "keep", "reset"].map(|name| t.boolean(name));
        // A row goes on or is its loop's last, and not both.
        t.constrain(&(&(&act + &cont) + &last));
        let [beta, leaf, selector, pushed, pulled] =
            ["beta", "leaf", "selector", "pushed", "pulled"].map(|name| Ext::committed(&mut t, name));
        let free = ["free push node", "free pull node"].map(|name| t.committed(name));
        let free_next = ["free push node'", "free pull node'"].map(|name| t.committed(name));
        // The row's node is its side's free one, which goes one further.
        t.constrain(&(&(&node + &free[0]) + &(&pull * &(&free[0] + &free[1]))));
        let further = gpow(1) + K(1);
        t.constrain(&(&(&free_next[0] + &(&free[0] * gpow(1))) + &(&pull * &(&free[0] * further))));
        t.constrain(&(&(&free_next[1] + &free[1]) + &(&pull * &(&free[1] * further))));
        let weighted = define(&mut t, "weighted", &selector.times(&leaf));
        let sums = [pushed, pulled];
        let sums_next = [
            define(&mut t, "pushed'", &sums[0].plus(&weighted.times_base(&(&act + &pull)))),
            define(&mut t, "pulled'", &sums[1].plus(&weighted.times_base(&pull))),
        ];
        let [padding, owed_push, owed_pull] =
            ["padding", "owed push", "owed pull"].map(|name| Ext::committed(&mut t, name));
        // The padding rows of a flush the program has no unit for add nothing.
        let pads = t.boolean("pads");
        for limb in padding.coords() {
            t.constrain(&(&(&act + &pads) * &limb));
        }
        let padded = define(&mut t, "padded", &selector.times(&padding.plus(&Ext::base(&act))));
        let owed = [owed_push, owed_pull];
        let owed_next = [
            define(&mut t, "owed push'", &owed[0].plus(&padded.times_base(&(&act + &pull)))),
            define(&mut t, "owed pull'", &owed[1].plus(&padded.times_base(&pull))),
        ];
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));
        t.constrain(&(&(&cont * &ends) + &reset));
        t.constrain(&(&(&keep + &cont) + &reset));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let [entries, entry_reads] = ["entries", "entry reads"].map(|name| t.committed(name));
        let state = |id: Expr, cnt: Expr, index: Expr, sums: [&Ext; 2], of: Expr, free: [Expr; 2]| {
            [
                vec![c(bus.fl_wire), id, ret.clone(), cnt, act.clone(), index],
                sums[0].coords().to_vec(),
                sums[1].coords().to_vec(),
                beta.coords().to_vec(),
                vec![of],
                free.to_vec(),
                vec![entries.clone()],
            ]
            .concat()
        };
        // The flush's entry among the node's kinds, by the flush's index: the row's cells are its fields.
        let entry = &entries * &index;
        let fields = [
            of.clone(),
            pull.clone(),
            gated.clone(),
            starts.clone(),
            ends.clone(),
            pads.clone(),
        ];
        super::ext::nonzero(&mut t, &entry_reads, &act);
        t.pull("flush: entry", Kinds::read(bus, &entry, entry_reads.clone(), &fields));
        t.push(
            "flush: entry back",
            Kinds::read(bus, &entry, &entry_reads * gpow(1), &fields),
        );
        // A table's first row takes its table and its nodes from the table's row of the shape, not from the row
        // before.
        let carried = |e: &Expr| e * &(&act + &starts);
        t.pull(
            "flush: state",
            state(
                id.clone(),
                cnt.clone(),
                index.clone(),
                [&sums[0], &sums[1]],
                carried(&of),
                [carried(&free[0]), carried(&free[1])],
            ),
        );
        // What the blocks owe the trees runs through every row, beside the state.
        let owes = |id: Expr, owed: &[Ext; 2]| {
            [
                vec![c(bus.fl_owed), id],
                owed[0].coords().to_vec(),
                owed[1].coords().to_vec(),
            ]
            .concat()
        };
        t.pull("flush: owed", owes(id.clone(), &owed));
        t.flush(
            Direction::Push,
            "flush: next owed".into(),
            owes(next_id.clone(), &owed_next),
            Some(&cont),
        );
        t.flush(
            Direction::Pull,
            "flush: table's first nodes".into(),
            Self::first(bus, &ret, of.clone(), &free),
            Some(&starts),
        );
        // A gated flush's leaf is one more than what the program hands out, and another's `beta` more.
        let plain = &act + &gated;
        let handed = Ext(&(&leaf.0 + &gated) + &(&plain * &beta.0), &leaf.1 + &(&plain * &beta.1));
        t.pull("flush: leaf", Program::flush_leaf(bus, &ret, index.clone(), &handed));
        t.flush(
            Direction::Pull,
            "flush: padding rows".into(),
            Program::flush_padding(bus, &ret, index.clone(), &padding),
            Some(&pads),
        );
        t.pull(
            "flush: selector",
            Selectors::node(bus, &ret, &pull, &node, &level, &selector, &act),
        );
        let nothing = Ext::zero();
        let zero = Expr::zero;
        for (gate, label, sums, of, free) in [
            (
                &keep,
                "flush: next state",
                [&sums_next[0], &sums_next[1]],
                of.clone(),
                free_next.clone(),
            ),
            (
                &reset,
                "flush: next table's state",
                [&nothing, &nothing],
                zero(),
                [zero(), zero()],
            ),
        ] {
            t.flush(
                Direction::Push,
                label.into(),
                state(next_id.clone(), &cnt * g_inv(), &index * gpow(1), sums, of, free),
                Some(gate),
            );
        }
        t.flush(
            Direction::Push,
            "flush: table's forms".into(),
            Self::forms(bus, &ret, of.clone(), &sums_next[0], &sums_next[1], &free_next),
            Some(&ends),
        );
        t.flush(
            Direction::Push,
            "flush: return".into(),
            Self::returned(bus, &ret, &owed_next),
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
            index,
            of,
            pull,
            gated,
            starts,
            ends,
            keep,
            reset,
            beta,
            leaf,
            free,
            free_next,
            node,
            level,
            selector,
            weighted,
            sums,
            sums_next,
            pads,
            padding,
            padded,
            owed,
            owed_next,
            entries,
            entry_reads,
        }
    }

    /// The tuple that starts what the blocks owe at the row `entry`: nothing.
    pub fn owes_nothing(bus: &Bus, entry: &Expr) -> Vec<Expr> {
        [vec![Expr::constant(bus.fl_owed), entry.clone()], vec![Expr::zero(); 4]].concat()
    }

    /// The tuple that hands the caller `ret` what its blocks owe the two trees.
    pub fn returned(bus: &Bus, ret: &Expr, owed: &[Ext; 2]) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.fl_ret), ret.clone()],
            owed[0].coords().to_vec(),
            owed[1].coords().to_vec(),
        ]
        .concat()
    }

    /// The tuple that calls the table at row `entry` for the caller `ret`, over `count` flushes, with the bus's
    /// `beta`. The flushes' entries among the node's kinds start at the identifier `entries`.
    pub fn call(bus: &Bus, entry: &Expr, ret: &Expr, count: Expr, beta: &Ext, entries: Expr) -> Vec<Expr> {
        [
            vec![
                Expr::constant(bus.fl_wire),
                entry.clone(),
                ret.clone(),
                count,
                Expr::one(),
                Expr::one(),
            ],
            vec![Expr::zero(); 4],
            beta.coords().to_vec(),
            vec![Expr::zero(); 3],
            vec![entries],
        ]
        .concat()
    }

    /// The tuple that gives the flushes of the caller `ret`'s table `of` the two sides' first nodes.
    pub fn first(bus: &Bus, ret: &Expr, of: Expr, nodes: &[Expr; 2]) -> Vec<Expr> {
        vec![
            Expr::constant(bus.fl_first),
            ret.clone(),
            of,
            nodes[0].clone(),
            nodes[1].clone(),
        ]
    }

    /// The tuple that hands the row of the caller `ret`'s table `of` its flushes' two sums, and the two sides'
    /// nodes past its flushes.
    pub fn forms(bus: &Bus, ret: &Expr, of: Expr, pushed: &Ext, pulled: &Ext, past: &[Expr; 2]) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.fl_forms), ret.clone(), of],
            pushed.coords().to_vec(),
            pulled.coords().to_vec(),
            past.to_vec(),
        ]
        .concat()
    }

    /// Walk a child's flushes for the caller `ret`, a table's after another's, with the bus's `beta`: `nodes` holds
    /// each table's nodes. Returns, a table that has flushes, its index and its two sums; and what the blocks owe
    /// the two trees.
    ///
    /// # Panics
    ///
    /// If a flush's node is not the one its table's nodes give it.
    pub fn walk(
        &self,
        trace: &mut Trace,
        ret: u64,
        flushes: &[FlushAt],
        beta: E,
        nodes: &[Nodes],
        entries: (&Kinds, usize),
    ) -> (Vec<(usize, [E; 2])>, [E; 2]) {
        let mut owed = [E::ZERO; 2];
        let mut forms = Vec::new();
        let mut sums = [E::ZERO; 2];
        let mut free = [0; 2];
        for (i, flush) in flushes.iter().enumerate() {
            let left = (flushes.len() - i) as u64;
            let starts = i == 0 || flushes[i - 1].table != flush.table;
            let ends = flushes.get(i + 1).is_none_or(|next| next.table != flush.table);
            if starts {
                free = nodes[flush.table][0];
            }
            let side = usize::from(flush.pull);
            assert_eq!(flush.node, free[side], "flush {i}: its block's node");
            let mut row = trace.row(self.table);
            row.set(&self.ret, ret);
            row.set(&self.cnt, gpow(left).0);
            row.set(&self.act, 1);
            row.set(&self.cont, u64::from(left > 1));
            row.set(&self.last, u64::from(left == 1));
            row.set(&self.index, gpow(i as u64).0);
            row.set(&self.of, gpow(flush.table as u64).0);
            row.set(&self.pull, u64::from(flush.pull));
            row.set(&self.gated, u64::from(flush.gated));
            row.set(&self.starts, u64::from(starts));
            row.set(&self.ends, u64::from(ends));
            row.set(&self.keep, u64::from(left > 1 && !ends));
            row.set(&self.reset, u64::from(left > 1 && ends));
            row.set_ext(&self.beta, beta);
            row.set_ext(&self.leaf, flush.leaf);
            for (column, &node) in self.free.iter().zip(&free) {
                row.set(column, gpow(node).0);
            }
            row.set(&self.node, gpow(flush.node).0);
            row.set(&self.level, flush.level);
            free[side] += 1;
            for (column, &node) in self.free_next.iter().zip(&free) {
                row.set(column, gpow(node).0);
            }
            row.set_ext(&self.selector, flush.selector);
            let weighted = flush.selector * flush.leaf;
            row.set_ext(&self.weighted, weighted);
            for (column, &sum) in self.sums.iter().zip(&sums) {
                row.set_ext(column, sum);
            }
            sums[side] += weighted;
            for (column, &sum) in self.sums_next.iter().zip(&sums) {
                row.set_ext(column, sum);
            }
            let padding = flush.padding.unwrap_or(E::ZERO);
            let padded = flush.selector * (E::ONE + padding);
            row.set(&self.pads, u64::from(flush.padding.is_some()));
            // The flush's entry among the node's kinds: what the row holds of the flush's kind.
            let (kinds, number) = entries;
            let (_, entry_reads, fields) = kinds.take(trace, kinds::exponent(number, Section::Flushes, i as u64));
            row.set(&self.entries, gpow(kinds::exponent(number, Section::Flushes, 0)).0);
            row.set(&self.entry_reads, entry_reads);
            let flag = |flag: bool| K(u64::from(flag));
            assert_eq!(
                fields,
                [
                    gpow(flush.table as u64),
                    flag(flush.pull),
                    flag(flush.gated),
                    flag(starts),
                    flag(ends),
                    flag(flush.padding.is_some()),
                ],
                "flush {i}: its entry in the node's kinds"
            );
            row.set_ext(&self.padding, padding);
            row.set_ext(&self.padded, padded);
            for (column, &sum) in self.owed.iter().zip(&owed) {
                row.set_ext(column, sum);
            }
            owed[side] += padded;
            for (column, &sum) in self.owed_next.iter().zip(&owed) {
                row.set_ext(column, sum);
            }
            if ends {
                assert_eq!(
                    free, nodes[flush.table][1],
                    "table {}: the nodes past its flushes",
                    flush.table
                );
                forms.push((flush.table, sums));
                sums = [E::ZERO; 2];
            }
            trace.push(self.table, row);
        }
        (forms, owed)
    }
}
