//! A child's shape in the node: a row a table of the child.
//!
//! A proof's shape is its tables' heights, which its kind and its parameters set: a table of `rows` rows is
//! `max(least, ceil(log2 rows))` high, `least` the kind's least height for it.
//! A row holds a table's rows as bits and derives its height from them. The rows walk the child's tables, keep the
//! greatest height, which is how many rounds the table sumcheck runs, and hand out the Keccak table's, which is how
//! long the Keccak reduction's points are.
//!
//! Heights are small numbers a row compares, so it holds them in unary: bit `j` says the height is above `j`.
//! A state carries one as a single word, the bits packed.
//!
//! A table's rows are a count of the proof's parameters, which the rows' program holds as a power of `g` on the relay
//! channel: the row reads it, and it is `g` to its bits' number and one more.
//!
//! What a row holds of its table's kind, its least height, whether it is the Keccak table, whether it has flushes,
//! how many of its columns are in the stack and where its rows are on the channel, is the table's entry among the
//! node's kinds, which the row reads.

use verifier::circuit::{Count, Direction, Expr, TableBuilder, TableKind};

use super::gpow;
use verifier::{K, MAX_TABLE_LOG};

use verifier::E;

use super::columns::Columns;
use super::ext::{Ext, assert_eq, define};
use super::flushes::Flushes;
use super::interp::Program;
use super::kinds::{self, Kinds, Section};
use super::order::{Nodes, Order};
use super::{Bus, Relay, SHAPES, Trace, g_inv, next_ids, row_ids};

/// Bits of a table's rows, less one, and of a height in unary: heights are at most that, as the native verifier's.
const BITS: usize = MAX_TABLE_LOG;

/// A child's table, as the shape's rows take it: its rows, its height, the least the kind gives it, and whether it
/// is the Keccak table.
#[derive(Clone, Copy, Debug)]
pub struct TableShape {
    pub rows: u64,
    pub log_height: usize,
    pub least: usize,
    pub keccak: bool,
}

/// The shape's table.
#[derive(Clone, Debug)]
pub struct Shape {
    /// Its index among the circuit's tables.
    pub table: usize,
    ret: Expr,
    cnt: Expr,
    act: Expr,
    cont: Expr,
    last: Expr,
    keccak: Expr,
    /// The bits of the table's rows less one.
    low: Vec<Expr>,
    /// In unary: how many bits the rows less one take, the kind's least height, the table's height, the greatest
    /// height before the row, and the greatest with it.
    reach: Vec<Expr>,
    least: Vec<Expr>,
    height: Vec<Expr>,
    before: Vec<Expr>,
    greatest: Vec<Expr>,
    /// The least height and the greatest before, packed.
    least_word: Expr,
    before_word: Expr,
    /// The table's index among the child's, and whether it is the first, or past it.
    index: Expr,
    first: Expr,
    later: Expr,
    /// The table sumcheck's last check, a table at a time from the last: what the tables after it leave; the seed
    /// the table's constraints start from, which is that over the table's weight; what the constraints' rows hand
    /// back, `sum_i xi^i C_i + xi^n seed`; and that under the weight, which the table before takes.
    after: Ext,
    seed: Ext,
    constraints: Ext,
    chain: Ext,
    /// The flushes' part of the last check: whether the table has flushes; their two sums, the push side's and the
    /// pull side's; `xi`, which the row reads; the two under the two powers; that under the table's weight; and the
    /// tables' total before the row.
    flushed: Expr,
    forms: [Ext; 2],
    xi_id: Expr,
    xi_reads: Expr,
    xi: Ext,
    form: Ext,
    weighted: Ext,
    total: Ext,
    /// The table's blocks in the bus's two trees, push then pull: the node its first takes, and the one past its
    /// last, as powers of `g`.
    nodes: [Expr; 2],
    nodes_past: [Expr; 2],
    /// The table's columns in the child's stack: `g` to how many they are, the node the first takes and the one past
    /// the last, and the other side's node, which the stack's walk does not use.
    columns: Expr,
    stack_nodes: [Expr; 2],
    stack_other: Expr,
    /// The table's rows less one and `g` to its height go on the relay channel, for the rows that sum over its
    /// padding rows: where the tables' start there, and how often this one's is read.
    shapes_id: Expr,
    shape_reads: Expr,
    /// The table's entry among the node's kinds: the identifier the child's kind's tables' entries start from,
    /// and how often this one was read before.
    entries: Expr,
    entry_reads: Expr,
    /// `g` to the table's rows, which the row reads on the relay channel: where, past the child's base, and how
    /// often it was read before; and `g` to the bits of the rows less one, up to bit `j + 1`.
    rows_at: Expr,
    rows_reads: Expr,
    rows_power: Expr,
    low_powers: Vec<Expr>,
    /// The table's weight in the table sumcheck's last check, which it reads on the relay channel by its height:
    /// where the weights start there, and how often this one was read before.
    weights_id: Expr,
    weight_reads: Expr,
    weight: Ext,
}

/// A number in unary, packed: bit `j` at `x^j`.
fn packed(unary: &[Expr]) -> Expr {
    (unary.iter().enumerate()).fold(Expr::zero(), |sum, (j, bit)| &sum + &(bit * K(1 << j)))
}

/// `g` to a number in unary: each bit set takes it one power up.
fn power(act: &Expr, unary: &[Expr]) -> Expr {
    (unary.iter().enumerate()).fold(act.clone(), |sum, (j, bit)| {
        &sum + &(bit * (gpow(j as u64 + 1) + gpow(j as u64)))
    })
}

impl Shape {
    /// The table, of `rows` rows: one a table of a child.
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node shape", rows);
        let [ret, cnt, act, least_word, before_word, index, weights_id, weight_reads] = [
            "ret",
            "cnt",
            "act",
            "least word",
            "greatest before word",
            "index",
            "weights id",
            "weight reads",
        ]
        .map(|name| t.committed(name));
        let [constraints, weight, after, seed] =
            ["constraints", "weight", "after", "seed"].map(|name| Ext::committed(&mut t, name));
        let [first, later, flushed] = ["first", "later", "flushed"].map(|name| t.boolean(name));
        let [xi_id, xi_reads] = ["xi id", "xi reads"].map(|name| t.committed(name));
        let [pushed, pulled, xi, total] =
            ["pushed", "pulled", "xi", "forms before"].map(|name| Ext::committed(&mut t, name));
        let [shapes_id, shape_reads] = ["shapes id", "shape reads"].map(|name| t.committed(name));
        let [columns, stack_other] = ["columns", "stack's other node"].map(|name| t.committed(name));
        let stack_nodes = ["first column's node", "column node past"].map(|name| t.committed(name));
        t.constrain(&(&stack_nodes[1] + &(&stack_nodes[0] * &columns)));
        let nodes = ["first push node", "first pull node"].map(|name| t.committed(name));
        let nodes_past = ["push node past", "pull node past"].map(|name| t.committed(name));
        // A table of no flush has no sums and takes no node.
        for limb in pushed.coords().into_iter().chain(pulled.coords()) {
            t.constrain(&(&(&act + &flushed) * &limb));
        }
        for (first, past) in nodes.iter().zip(&nodes_past) {
            t.constrain(&(&(&act + &flushed) * &(first + past)));
        }
        // The push side's forms are under `xi^N` and the pull side's under `xi^(N+1)`, `N` the constraints in all:
        // the last table's seed carries `xi^N`, so here the pull side's take one `xi` more.
        let form = define(&mut t, "form", &pushed.plus(&xi.times(&pulled)));
        let weighted = define(&mut t, "weighted form", &weight.times(&form));
        let total_next = total.plus(&weighted);
        t.constrain(&(&(&first + &act) + &later));
        assert_eq(&mut t, &seed.times(&weight), &after);
        let chain = define(&mut t, "chain", &weight.times(&constraints));
        let [cont, last, keccak] = ["cont", "last", "keccak"].map(|name| t.boolean(name));
        // A row goes on or is its loop's last, and not both.
        t.constrain(&(&(&act + &cont) + &last));
        let bits = |t: &mut TableBuilder, name: &str| -> Vec<Expr> {
            (0..BITS).map(|j| t.boolean(format!("{name} {j}"))).collect()
        };
        let low = bits(&mut t, "rows bit");
        // `g` to the table's rows is `g` to the rows less one, by their bits, times `g`.
        let [rows_at, rows_reads, rows_power] = ["rows at", "rows reads", "rows power"].map(|name| t.committed(name));
        let [entries, entry_reads] = ["entries", "entry reads"].map(|name| t.committed(name));
        let factor = |j: usize| &act + &(&low[j] * (gpow(1 << j) + K(1)));
        let mut low_powers = Vec::with_capacity(BITS - 1);
        let mut low_power = factor(0);
        for j in 1..BITS {
            let next = t.committed(format!("rows less one power {j}"));
            t.constrain(&(&(&low_power * &factor(j)) + &next));
            low_powers.push(next.clone());
            low_power = next;
        }
        t.constrain(&(&(&low_power * gpow(1)) + &rows_power));
        let reach = bits(&mut t, "reach");
        let least = bits(&mut t, "least");
        let before = bits(&mut t, "greatest before");
        let idle = |e: &Expr| &act + e;
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));
        // `reach` is unary, and says how many bits the rows less one take: no bit at or past it, and the one before
        // it set.
        for j in 0..BITS {
            if j + 1 < BITS {
                t.constrain(&(&reach[j + 1] * &idle(&reach[j])));
            }
            t.constrain(&(&low[j] * &idle(&reach[j])));
            let ends = if j + 1 < BITS {
                &reach[j] + &reach[j + 1]
            } else {
                reach[j].clone()
            };
            t.constrain(&(&ends * &idle(&low[j])));
        }
        // The words the state and the kind give are their bits.
        t.constrain(&(&packed(&least) + &least_word));
        t.constrain(&(&packed(&before) + &before_word));
        // The height is the greater of the two, and the greatest so far the greater of it and the one before: in
        // unary, the bits' or.
        let or = |t: &mut TableBuilder, name: &str, a: &[Expr], b: &[Expr]| -> Vec<Expr> {
            (0..BITS)
                .map(|j| {
                    let out = t.committed(format!("{name} {j}"));
                    t.constrain(&(&(&(&a[j] + &b[j]) + &(&a[j] * &b[j])) + &out));
                    out
                })
                .collect()
        };
        let height = or(&mut t, "height", &reach, &least);
        let greatest = or(&mut t, "greatest", &before, &height);

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let previous_id = t.structure("previous id", row_ids(u64::MAX - 1, 1));
        let state = |id: Expr, cnt: Expr, word: Expr, index: Expr, later: Expr, total: &Ext| {
            [
                vec![
                    c(bus.sh_wire),
                    id,
                    ret.clone(),
                    cnt,
                    act.clone(),
                    word,
                    index,
                    weights_id.clone(),
                    later,
                    xi_id.clone(),
                    shapes_id.clone(),
                    entries.clone(),
                ],
                total.coords().to_vec(),
            ]
            .concat()
        };
        // The table's entry among the node's kinds, by the table's index: the row's cells are its fields.
        let entry = &entries * &index;
        let fields = [
            least_word.clone(),
            keccak.clone(),
            flushed.clone(),
            columns.clone(),
            rows_at.clone(),
        ];
        super::ext::nonzero(&mut t, &entry_reads, &act);
        t.pull(
            "shape: table's entry",
            Kinds::read(bus, &entry, entry_reads.clone(), &fields),
        );
        t.push(
            "shape: table's entry back",
            Kinds::read(bus, &entry, &entry_reads * gpow(1), &fields),
        );
        t.pull(
            "shape: state",
            state(
                id.clone(),
                cnt.clone(),
                before_word.clone(),
                index.clone(),
                later.clone(),
                &total,
            ),
        );
        t.flush(
            Direction::Push,
            "shape: next state".into(),
            state(
                next_id,
                &cnt * g_inv(),
                packed(&greatest),
                &index * gpow(1),
                Expr::one(),
                &total_next,
            ),
            Some(&cont),
        );
        // The table's flushes' sums, from the flushes' rows, and `xi` on the relay channel.
        t.flush(
            Direction::Pull,
            "shape: table's forms".into(),
            Flushes::forms(bus, &ret, index.clone(), &pushed, &pulled, &nodes_past),
            Some(&flushed),
        );
        // The table's columns in the stack are a run of the rows that weigh the stacked claims.
        t.push(
            "shape: table's columns' run",
            Columns::run(
                bus,
                &ret,
                index.clone(),
                power(&act, &height),
                &stack_nodes[0],
                &stack_nodes[1],
            ),
        );
        // The table's rows less one and its height, on the relay channel by the table's index.
        let own = &shapes_id * &index;
        let shape = Ext(packed(&low), power(&act, &height));
        t.push("shape: rows and height", Relay::at(bus, &own, Expr::one(), &shape));
        t.pull(
            "shape: rows and height back",
            Relay::at(bus, &own, shape_reads.clone(), &shape),
        );
        // The child's base is where its tables' rows of the shape start on the channel, less that offset.
        let rows = Ext(rows_power.clone(), Expr::zero());
        let rows_id = &(&shapes_id * gpow(u64::MAX - SHAPES)) * &rows_at;
        super::ext::nonzero(&mut t, &rows_reads, &act);
        t.pull(
            "shape: table's rows",
            Relay::at(bus, &rows_id, rows_reads.clone(), &rows),
        );
        t.push(
            "shape: table's rows back",
            Relay::at(bus, &rows_id, &rows_reads * gpow(1), &rows),
        );
        // The table's blocks' nodes, by the tables' order: its flushes' rows take them one after another.
        t.pull(
            "shape: table's nodes",
            Order::nodes(
                bus,
                &ret,
                &Expr::zero(),
                index.clone(),
                power(&act, &height),
                &nodes,
                &nodes_past,
            ),
        );
        // And its columns' nodes in the child's stack, by the same order.
        t.pull(
            "shape: table's columns' nodes",
            Order::nodes(
                bus,
                &ret,
                &Expr::one(),
                index.clone(),
                power(&act, &height),
                &[stack_nodes[0].clone(), stack_other.clone()],
                &[stack_nodes[1].clone(), stack_other.clone()],
            ),
        );
        t.flush(
            Direction::Push,
            "shape: flushes' first nodes".into(),
            Flushes::first(bus, &ret, index.clone(), &nodes),
            Some(&flushed),
        );
        super::ext::nonzero(&mut t, &xi_reads, &act);
        t.pull("shape: xi", Relay::at(bus, &xi_id, xi_reads.clone(), &xi));
        t.push("shape: xi back", Relay::at(bus, &xi_id, &xi_reads * gpow(1), &xi));
        // The tables' total is what the last table's constraints start from.
        for (own, whole) in after.coords().iter().zip(total_next.coords()) {
            t.constrain(&(&last * &(own + &whole)));
        }
        // The last check comes back up the rows: a table takes what the tables after it leave, the last table the
        // flushes' total, and the first hands the whole to the caller.
        t.flush(
            Direction::Pull,
            "shape: from the table after".into(),
            [vec![c(bus.sh_back), id], after.coords().to_vec()].concat(),
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "shape: to the table before".into(),
            [vec![c(bus.sh_back), previous_id], chain.coords().to_vec()].concat(),
            Some(&later),
        );
        t.flush(
            Direction::Push,
            "shape: the last check".into(),
            Self::terminal(bus, &ret, &chain),
            Some(&first),
        );
        t.push(
            "shape: table's seed",
            Program::table_seed(bus, &ret, index.clone(), &seed),
        );
        // The table's weight is the one of its height.
        let weight_id = &weights_id * &power(&act, &height);
        super::ext::nonzero(&mut t, &weight_reads, &act);
        t.pull(
            "shape: table's weight",
            Relay::at(bus, &weight_id, weight_reads.clone(), &weight),
        );
        t.push(
            "shape: table's weight back",
            Relay::at(bus, &weight_id, &weight_reads * gpow(1), &weight),
        );
        t.pull(
            "shape: table's constraints",
            Program::table_sum(bus, &ret, index.clone(), &constraints),
        );
        t.flush(
            Direction::Push,
            "shape: keccak table's height".into(),
            Self::keccak_height(bus, &ret, &power(&act, &height)),
            Some(&keccak),
        );
        t.flush(
            Direction::Push,
            "shape: return".into(),
            Self::returned(bus, &ret, &power(&act, &greatest)),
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
            keccak,
            low,
            reach,
            least,
            height,
            before,
            greatest,
            least_word,
            before_word,
            index,
            first,
            later,
            after,
            seed,
            constraints,
            chain,
            flushed,
            forms: [pushed, pulled],
            xi_id,
            xi_reads,
            xi,
            form,
            weighted,
            total,
            nodes,
            nodes_past,
            columns,
            stack_nodes,
            stack_other,
            shapes_id,
            shape_reads,
            entries,
            entry_reads,
            rows_at,
            rows_reads,
            rows_power,
            low_powers,
            weights_id,
            weight_reads,
            weight,
        }
    }

    /// The tuple that calls the table at row `entry` for the caller `ret`, over `count` tables: the tables' weights
    /// are on the relay channel from the identifier `weights_id` on, by height, and `xi` at `xi_id`; the tables'
    /// rows and heights go there from `shapes_id` on. The tables' entries among the node's kinds start at the
    /// identifier `entries`.
    #[allow(clippy::too_many_arguments)]
    pub fn call(
        bus: &Bus,
        entry: &Expr,
        ret: &Expr,
        count: Expr,
        weights_id: Expr,
        xi_id: Expr,
        shapes_id: Expr,
        entries: Expr,
    ) -> Vec<Expr> {
        vec![
            Expr::constant(bus.sh_wire),
            entry.clone(),
            ret.clone(),
            count,
            Expr::one(),
            Expr::zero(),
            Expr::one(),
            weights_id,
            Expr::zero(),
            xi_id,
            shapes_id,
            entries,
            Expr::zero(),
            Expr::zero(),
        ]
    }

    /// The tuple that hands the caller `ret` the last check's value.
    pub fn terminal(bus: &Bus, ret: &Expr, value: &Ext) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.sh_terminal), ret.clone()],
            value.coords().to_vec(),
        ]
        .concat()
    }

    /// The tuple the rows return to the caller `ret`: `g` to the greatest height.
    pub fn returned(bus: &Bus, ret: &Expr, greatest: &Expr) -> Vec<Expr> {
        vec![Expr::constant(bus.sh_ret), ret.clone(), greatest.clone()]
    }

    /// The tuple that hands the caller `ret` `g` to the Keccak table's height.
    pub fn keccak_height(bus: &Bus, ret: &Expr, height: &Expr) -> Vec<Expr> {
        vec![Expr::constant(bus.sh_keccak), ret.clone(), height.clone()]
    }

    /// Walk a child's tables for the caller `ret`: `chain` holds, a table, what the tables after it leave the last
    /// check, its seed, and what its constraints' rows hand back; `forms` a table's flushes' two sums, where it has
    /// flushes; `nodes` its blocks' nodes on the bus and `stack` its columns' in the stack; `on_channel` the
    /// tables' rows less one and heights on the relay channel, read already; `rows` a table's read there of `g` to
    /// its rows; `weights` the tables' weights by height there; `xi` the relay's read of it.
    /// Returns the greatest height, each table's weight, and the last check's value.
    ///
    /// # Panics
    ///
    /// If a table's height is not the one its rows and its least height give.
    pub fn walk(
        &self,
        trace: &mut Trace,
        ret: u64,
        tables: &[TableShape],
        chain: &[(E, E, E)],
        forms: &[Option<[E; 2]>],
        nodes: &[Nodes],
        stack: &[Nodes],
        on_channel: &Relay,
        rows: &[(u64, u64, E)],
        weights: &mut Relay,
        xi: &mut dyn FnMut() -> (u64, u64, E),
        entries: (&Kinds, usize),
    ) -> (usize, Vec<E>, E) {
        let mut total = E::ZERO;
        let mut own = Vec::with_capacity(tables.len());
        let mut terminal = E::ZERO;
        assert_eq!(tables.len(), chain.len(), "a link a table");
        let unary = |n: usize| -> Vec<u64> { (0..BITS).map(|j| u64::from(n > j)).collect() };
        let word = |n: usize| -> u64 { (1u64 << n) - 1 };
        let set = |row: &mut super::ext::Row, columns: &[Expr], values: &[u64]| {
            for (column, &value) in columns.iter().zip(values) {
                row.set(column, value);
            }
        };
        let mut greatest = 0;
        for (i, table) in tables.iter().enumerate() {
            let left = (tables.len() - i) as u64;
            let less = table.rows.saturating_sub(1);
            let reach = (u64::BITS - less.leading_zeros()) as usize;
            let height = reach.max(table.least);
            assert_eq!(height, table.log_height, "table {i}: the height its rows give");
            let mut row = trace.row(self.table);
            row.set(&self.ret, ret);
            row.set(&self.cnt, gpow(left).0);
            row.set(&self.act, 1);
            row.set(&self.cont, u64::from(left > 1));
            row.set(&self.last, u64::from(left == 1));
            row.set(&self.keccak, u64::from(table.keccak));
            let bits: Vec<u64> = (0..BITS).map(|j| less >> j & 1).collect();
            set(&mut row, &self.low, &bits);
            let (_, rows_reads, rows_power) = rows[i];
            assert_eq!(rows_power, E::from(gpow(table.rows)), "table {i}: g to its rows");
            // The table's entry among the node's kinds: what the row holds of the table's kind.
            let (kinds, number) = entries;
            let (_, entry_reads, fields) = kinds.take(trace, kinds::exponent(number, Section::Tables, i as u64));
            row.set(&self.entries, gpow(kinds::exponent(number, Section::Tables, 0)).0);
            row.set(&self.entry_reads, entry_reads);
            assert_eq!(
                fields[..4],
                [
                    K(word(table.least)),
                    K(u64::from(table.keccak)),
                    K(u64::from(forms[i].is_some())),
                    gpow(stack[i][1][0] - stack[i][0][0]),
                ],
                "table {i}: its entry in the node's kinds"
            );
            row.set(&self.rows_at, fields[4].0);
            row.set(&self.rows_reads, rows_reads);
            row.set(&self.rows_power, rows_power.c0);
            for (j, column) in self.low_powers.iter().enumerate() {
                row.set(column, gpow(less & ((2 << (j + 1)) - 1)).0);
            }
            set(&mut row, &self.reach, &unary(reach));
            set(&mut row, &self.least, &unary(table.least));
            set(&mut row, &self.height, &unary(height));
            set(&mut row, &self.before, &unary(greatest));
            row.set(&self.least_word, word(table.least));
            row.set(&self.before_word, word(greatest));
            row.set(&self.index, gpow(i as u64).0);
            let (after, seed, constraints) = chain[i];
            row.set(&self.first, u64::from(i == 0));
            row.set(&self.later, u64::from(i > 0));
            row.set_ext(&self.after, after);
            row.set_ext(&self.seed, seed);
            row.set_ext(&self.constraints, constraints);
            let (_, reads, weight) = weights.read(height);
            assert_eq!(seed * weight, after, "table {i}: its seed, under its weight");
            row.set_ext(&self.chain, weight * constraints);
            if i == 0 {
                terminal = weight * constraints;
            }
            let (xi_id, xi_reads, xi) = xi();
            let [pushed, pulled] = forms[i].unwrap_or([E::ZERO; 2]);
            let form = pushed + xi * pulled;
            row.set(&self.shapes_id, on_channel.id(0));
            row.set(&self.shape_reads, on_channel.left(i));
            assert_eq!(
                (on_channel.values[i].c0, on_channel.values[i].c1),
                (table.rows - 1, gpow(table.log_height as u64).0),
                "table {i}: its rows and height on the channel"
            );
            row.set(&self.flushed, u64::from(forms[i].is_some()));
            for side in 0..2 {
                row.set(&self.nodes[side], gpow(nodes[i][0][side]).0);
                row.set(&self.nodes_past[side], gpow(nodes[i][1][side]).0);
                row.set(&self.stack_nodes[side], gpow(stack[i][side][0]).0);
            }
            assert_eq!(stack[i][0][1], stack[i][1][1], "the stack's walk moves one side");
            row.set(&self.columns, gpow(stack[i][1][0] - stack[i][0][0]).0);
            row.set(&self.stack_other, gpow(stack[i][0][1]).0);
            row.set_ext(&self.forms[0], pushed);
            row.set_ext(&self.forms[1], pulled);
            row.set(&self.xi_id, xi_id);
            row.set(&self.xi_reads, xi_reads);
            row.set_ext(&self.xi, xi);
            row.set_ext(&self.form, form);
            row.set_ext(&self.weighted, weight * form);
            row.set_ext(&self.total, total);
            total += weight * form;
            if i + 1 == tables.len() {
                assert_eq!(total, after, "the flushes' total, which the last table starts from");
            }
            row.set(&self.weights_id, weights.id(0));
            row.set(&self.weight_reads, reads);
            row.set_ext(&self.weight, weight);
            own.push(weight);
            greatest = greatest.max(height);
            set(&mut row, &self.greatest, &unary(greatest));
            trace.push(self.table, row);
        }
        (greatest, own, terminal)
    }
}
