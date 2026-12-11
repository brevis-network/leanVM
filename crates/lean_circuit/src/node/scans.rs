//! Scans of a child's tables in the node: a row a bit of a table's height.
//!
//! A term of a structure column is a product over the bits of the row index, `prod_k f_k(z_k)`. The node needs two
//! sums of it over a table's rows `z`, weighted by `eq` of a point and `z`. Over every row, it is the term's
//! multilinear extension at the point. Over the rows from the table's `n`-th on, it is what the term holds on the
//! padding rows: what those rows add to a flush's form when the point is the bus's, and what the term loses to the
//! indicator of the active rows when the point is the table sumcheck's.
//!
//! A scan walks the table's bits from the lowest and carries both sums. A bit takes the weights
//! `w_0 = (1 + r_k) f_k(0)` and `w_1 = r_k f_k(1)`. The sum over every value of the bits so far is multiplied by
//! `w_0 + w_1`. For the sum over the values above `n - 1`'s: where `n - 1` has the bit clear, a row above it has the
//! bit set, with any lower bits, or has it clear and is above in the lower bits; where it is set, the row has it set
//! and is above in the lower bits.
//!
//! A term's factors are given for its low bits. Past them comes its tail, `(1, p)`, `(1, p^2)`, `(1, p^4)` and so
//! on up to the table's height, each row's the square of the row's before: `p` is one for no tail, a power of `g` for
//! an identifier of the row, zero for the indicator of a row. So a scan reads no height but the table's own.
//!
//! A scan starts on a row that takes no bit. It reads the table's `n - 1` and its height on the relay channel, from
//! the table's row of the shape: the scan's bits are `n - 1`'s, and it runs the height's rows after that one. A table
//! of one row has no bit, and its scans are that row alone.
//!
//! The rows are called a point at a time, the bus's or the table sumcheck's, whose coordinates are on the relay
//! channel. A scan's last row puts the sums it is asked for there.
//!
//! Which table a scan is of, its low factors, its tail and where its sums go are the child's kind's: entries among
//! the node's kinds, one a scan's first row reads and one each row of a low bit does. A call is of as many scans as
//! the kind has at the point.

use verifier::circuit::{Count, Direction, Expr, TableBuilder, TableKind};

use super::gpow;
use verifier::{E, K};

use super::ext::{Ext, define};
use super::kinds::{self, Kinds, Section};
use super::{Bus, Relay, SHAPES, Trace, g_inv, next_ids, row_ids};

/// A scan: the table, a term's factors `(f_k(0), f_k(1))` on its low bits, the tail's `p`, and which of its two sums
/// it gives, the one over every row and the one over the padding rows.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Scan {
    pub table: usize,
    pub factors: Vec<(u64, u64)>,
    pub tail: u64,
}

/// The scans' table.
#[derive(Clone, Debug)]
pub struct Scans {
    /// Its index among the circuit's tables.
    pub table: usize,
    ret: Expr,
    cnt: Expr,
    act: Expr,
    cont: Expr,
    last: Expr,
    /// Whether the row is its scan's first, which takes no bit, or takes one; whether it is the scan's last; and
    /// whether the next row is in the same scan.
    head: Expr,
    walks: Expr,
    ends: Expr,
    keep: Expr,
    reset: Expr,
    /// The point on the relay channel: where the coordinate of a table's first bit is, the step from a bit's
    /// coordinate to the next bit's, where the row's is, where the next row's, how often the row's was read, and
    /// its value.
    point: Expr,
    step: Expr,
    at: Expr,
    at_next: Expr,
    reads: Expr,
    zeta: Ext,
    /// The table's row of the shape on the channel, which a scan's first row reads: where, how often it was read,
    /// and its values, the table's rows less one and `g` to its height.
    shape_at: Expr,
    shape_reads: Expr,
    word: Expr,
    top: Expr,
    /// The row's bit of the rows less one, `g` to the bit's place, what is left of the rows less one before the row
    /// and after, and `g` to the bits left.
    bit: Expr,
    weight: Expr,
    rest: Expr,
    rest_next: Expr,
    left: Expr,
    /// The term's factor at the bit; whether the bit is one of the low ones, whose factors are given; `g` to how
    /// many of those are left, before the row and after; the tail's factor at the next bit past them, before the
    /// row and after; and the square of the row's factor.
    zero: Expr,
    one: Expr,
    given: Expr,
    low: Expr,
    low_next: Expr,
    tail: Expr,
    tail_next: Expr,
    square: Expr,
    /// The sum over every value of the bits before, and over the values above; each times the coordinate; the sum
    /// above where the bit is clear and where it is set; and the two sums with the bit.
    all: Ext,
    above: Ext,
    all_times: Ext,
    above_times: Ext,
    clear: Ext,
    set: Ext,
    all_next: Ext,
    above_next: Ext,
    /// Which of the scan's sums go on the channel, and how often each is read there.
    gives: [Expr; 2],
    out_reads: [Expr; 2],
    /// What a scan's first row reads of the scan among the node's kinds and its rows carry to its last: where the
    /// first sum goes, past the child's base, the second one past it, and which sums go, a bit each. And the
    /// child's base, and where the first goes.
    out_at: Expr,
    gives_word: Expr,
    base: Expr,
    out: Expr,
    /// Where the table's row of the shape is, past the child's base. The entry the row reads if it is a scan's
    /// first or takes a low bit, the entry the next row that reads takes, and how often the row's was read.
    shape_from: Expr,
    entry: Expr,
    entry_next: Expr,
    entry_reads: Expr,
}

impl Scans {
    /// The table, of `rows` rows: one a scan's start or a bit of it.
    #[allow(clippy::too_many_lines)]
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node scans", rows);
        let [ret, cnt, act, point, step, at, at_next, reads] =
            ["ret", "cnt", "act", "point", "step", "at", "at'", "reads"].map(|name| t.committed(name));
        let [shape_at, shape_reads, word, top] =
            ["shape at", "shape reads", "rows less one", "top"].map(|name| t.committed(name));
        let [weight, rest, rest_next, left, zero, one] =
            ["weight", "rest", "rest'", "left", "factor at 0", "factor at 1"].map(|name| t.committed(name));
        let [low, low_next, tail, tail_next, square, out] =
            ["low", "low'", "tail", "tail'", "square", "out"].map(|name| t.committed(name));
        let [out_at, gives_word, base, shape_from, entry, entry_next, entry_reads] = [
            "out at",
            "gives",
            "base",
            "shape from",
            "entry",
            "entry'",
            "entry reads",
        ]
        .map(|name| t.committed(name));
        let out_reads = ["all reads", "above reads"].map(|name| t.committed(name));
        let [cont, last, head, walks, ends, keep, reset, bit, given] =
            ["cont", "last", "head", "walks", "ends", "keep", "reset", "bit", "given"].map(|name| t.boolean(name));
        // A row goes on or is its loop's last, and not both.
        t.constrain(&(&(&act + &cont) + &last));
        let gives = ["gives all", "gives above"].map(|name| t.boolean(name));
        let [zeta, all, above] = ["zeta", "all", "above"].map(|name| Ext::committed(&mut t, name));
        let all_times = define(&mut t, "all times", &zeta.times(&all));
        let above_times = define(&mut t, "above times", &zeta.times(&above));
        // With `w_0 = (1 + zeta) f(0)` and `w_1 = zeta f(1)`: `w_1 all + w_0 above` where the bit is clear, and
        // `w_1 above` where it is set; and `(w_0 + w_1) all` for every value.
        let clear = define(
            &mut t,
            "clear",
            &all_times
                .times_base(&one)
                .plus(&above.plus(&above_times).times_base(&zero)),
        );
        let set = define(&mut t, "set", &above_times.times_base(&one));
        let above_next = define(&mut t, "above'", &clear.plus(&clear.plus(&set).times_base(&bit)));
        let all_next = define(
            &mut t,
            "all'",
            &all.plus(&all_times).times_base(&zero).plus(&all_times.times_base(&one)),
        );
        t.constrain(&(&rest_next + &(&rest + &(&bit * &weight))));
        t.constrain(&(&at_next + &(&at * &step)));
        // The rows count the scans left: the call ends on the last scan's last row.
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));
        t.constrain(&(&last * &(&act + &ends)));
        t.constrain(&(&(&cont * &ends) + &reset));
        t.constrain(&(&(&keep + &cont) + &reset));
        t.constrain(&(&(&walks + &head) + &act));

        // A scan's first row takes no bit: it holds no coordinate, so both sums go through it as they are. It sets
        // what the row of the first bit starts from: the table's rows less one, the first bit's place and the
        // point's first coordinate, as many bits left as the table is high, the sum over no bit one and nothing
        // above.
        let idle = |e: &Expr| &act + e;
        for (own, first) in [
            (&rest, &word),
            (&(&weight * gpow(1)), &Expr::one()),
            (&left, &(&top * gpow(1))),
            (&at_next, &point),
            (&all.0, &Expr::one()),
            (&all.1, &Expr::zero()),
            (&above.0, &Expr::zero()),
            (&above.1, &Expr::zero()),
            (&zero, &Expr::one()),
            (&one, &Expr::zero()),
            (&zeta.0, &Expr::zero()),
            (&zeta.1, &Expr::zero()),
            (&bit, &Expr::zero()),
            (&reads, &Expr::zero()),
            (&given, &Expr::zero()),
        ] {
            t.constrain(&(&head * &(own + first)));
        }
        // It ends past the height's last bit, with every bit of the rows less one taken.
        t.constrain(&(&ends * &(left.clone() + gpow(1))));
        t.constrain(&(&ends * &rest_next));
        // The term's factors: given on the low bits, which come first; past them `(1, tail)`, the tail squared from
        // a row to the next. The scan ends with every given factor taken.
        let kept = &given + &head;
        t.constrain(&(&idle(&kept) * &(&zero + &act)));
        t.constrain(&(&idle(&kept) * &(&one + &tail)));
        t.constrain(&(&(&one * &one) + &square));
        t.constrain(&(&(&(&kept * &tail) + &(&idle(&kept) * &square)) + &tail_next));
        t.constrain(&(&idle(&kept) * &(&low + &act)));
        t.constrain(&(&(&low * &(&act + &(&given * (g_inv() + K(1))))) + &low_next));
        t.constrain(&(&ends * &(&low_next + &act)));
        // Only a scan's first row reads the shape, which is where the entry says, past the child's base.
        for unused in [&shape_reads, &word, &top, &shape_from] {
            t.constrain(&(&idle(&head) * unused));
        }
        t.constrain(&(&(&base * &shape_from) + &shape_at));
        // Only its last row puts sums on the channel: those the scan's entry said, where it said, past the base.
        t.constrain(&(&(&base * &out_at) + &out));
        for (gives, reads) in gives.iter().zip(&out_reads) {
            t.constrain(&(&idle(&ends) * gives));
            t.constrain(&(&idle(gives) * reads));
        }
        t.constrain(&(&ends * &(&(&gives[0] + &(&gives[1] * K(2))) + &gives_word)));
        // A row that is a scan's first or takes a low bit reads an entry, and the next entry is the one after.
        t.constrain(&(&(&entry * &(&act + &(&kept * (gpow(1) + K(1))))) + &entry_next));
        t.constrain(&(&idle(&kept) * &entry_reads));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        // A scan's first row takes nothing of a scan from the row before.
        let carried = |e: &Expr| e * &(&act + &head);
        let state = |id: Expr, cnt: Expr, scan: [Expr; 6], entry: Expr| {
            [
                vec![
                    c(bus.sf_wire),
                    id,
                    ret.clone(),
                    cnt,
                    act.clone(),
                    point.clone(),
                    step.clone(),
                ],
                scan.to_vec(),
                vec![entry],
            ]
            .concat()
        };
        let sums = |id: Expr, sums: [Expr; 6]| [vec![c(bus.sf_sums), id, base.clone()], sums.to_vec()].concat();
        t.pull(
            "scans: state",
            state(
                id.clone(),
                cnt.clone(),
                [&rest, &weight, &left, &at, &low, &tail].map(carried),
                entry.clone(),
            ),
        );
        t.pull(
            "scans: sums",
            sums(
                id,
                [&all.0, &all.1, &above.0, &above.1, &out_at, &gives_word].map(carried),
            ),
        );
        // The scan's entry among the node's kinds, which its first row reads: its table, its low factors' number,
        // its tail, and where which of its sums go. And a low bit's: its factor.
        super::ext::nonzero_where(&mut t, &entry_reads, &(&head + &given), &act);
        for (gate, label, fields) in [
            (
                &head,
                "scan",
                vec![
                    shape_from.clone(),
                    low.clone(),
                    tail.clone(),
                    out_at.clone(),
                    gives_word.clone(),
                ],
            ),
            (&given, "low factor", vec![zero.clone(), one.clone()]),
        ] {
            t.flush(
                Direction::Pull,
                format!("scans: a {label}'s entry"),
                Kinds::read(bus, &entry, entry_reads.clone(), &fields),
                Some(gate),
            );
            t.flush(
                Direction::Push,
                format!("scans: a {label}'s entry back"),
                Kinds::read(bus, &entry, &entry_reads * gpow(1), &fields),
                Some(gate),
            );
        }
        t.flush(
            Direction::Push,
            "scans: next state".into(),
            state(
                next_id.clone(),
                cnt.clone(),
                [
                    rest_next.clone(),
                    &weight * gpow(1),
                    &left * g_inv(),
                    at_next.clone(),
                    low_next.clone(),
                    tail_next.clone(),
                ],
                entry_next.clone(),
            ),
            Some(&keep),
        );
        t.flush(
            Direction::Push,
            "scans: next sums".into(),
            sums(
                next_id.clone(),
                [
                    all_next.0.clone(),
                    all_next.1.clone(),
                    above_next.0.clone(),
                    above_next.1.clone(),
                    out_at.clone(),
                    gives_word.clone(),
                ],
            ),
            Some(&keep),
        );
        t.flush(
            Direction::Push,
            "scans: next scan's state".into(),
            state(
                next_id.clone(),
                &cnt * g_inv(),
                std::array::from_fn(|_| Expr::zero()),
                entry_next.clone(),
            ),
            Some(&reset),
        );
        t.flush(
            Direction::Push,
            "scans: next scan's sums".into(),
            sums(next_id, std::array::from_fn(|_| Expr::zero())),
            Some(&reset),
        );
        super::ext::nonzero_where(&mut t, &reads, &walks, &act);
        t.flush(
            Direction::Pull,
            "scans: coordinate".into(),
            Relay::at(bus, &at, reads.clone(), &zeta),
            Some(&walks),
        );
        t.flush(
            Direction::Push,
            "scans: coordinate back".into(),
            Relay::at(bus, &at, &reads * gpow(1), &zeta),
            Some(&walks),
        );
        let shape = Ext(word.clone(), top.clone());
        super::ext::nonzero_where(&mut t, &shape_reads, &head, &act);
        t.flush(
            Direction::Pull,
            "scans: table's shape".into(),
            Relay::at(bus, &shape_at, shape_reads.clone(), &shape),
            Some(&head),
        );
        t.flush(
            Direction::Push,
            "scans: table's shape back".into(),
            Relay::at(bus, &shape_at, &shape_reads * gpow(1), &shape),
            Some(&head),
        );
        for (which, (sum, label)) in [
            (&all_next, "sum over every row"),
            (&above_next, "sum over the padding rows"),
        ]
        .into_iter()
        .enumerate()
        {
            let at = &out * gpow(which as u64);
            t.flush(
                Direction::Push,
                format!("scans: {label} on the channel"),
                Relay::at(bus, &at, Expr::one(), sum),
                Some(&gives[which]),
            );
            t.flush(
                Direction::Pull,
                format!("scans: {label} back"),
                Relay::at(bus, &at, out_reads[which].clone(), sum),
                Some(&gives[which]),
            );
        }
        t.flush(
            Direction::Push,
            "scans: return".into(),
            Self::returned(bus, &ret, &step),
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
            head,
            walks,
            ends,
            keep,
            reset,
            point,
            step,
            at,
            at_next,
            reads,
            zeta,
            shape_at,
            shape_reads,
            word,
            top,
            bit,
            weight,
            rest,
            rest_next,
            left,
            zero,
            one,
            given,
            low,
            low_next,
            tail,
            tail_next,
            square,
            all,
            above,
            all_times,
            above_times,
            clear,
            set,
            all_next,
            above_next,
            gives,
            out_reads,
            out_at,
            gives_word,
            base,
            out,
            shape_from,
            entry,
            entry_next,
            entry_reads,
        }
    }

    /// The tuples that call the table at row `entry` for the caller `ret`, over `count` scans: the coordinate of a
    /// table's first bit is on the relay channel at the identifier `point`, the next bit's `step` from it. The
    /// child's base is `base`, and the scans' entries among the node's kinds start at the identifier `entries`.
    #[allow(clippy::too_many_arguments)]
    pub fn call(
        bus: &Bus,
        entry: &Expr,
        ret: &Expr,
        count: Expr,
        point: Expr,
        step: K,
        base: Expr,
        entries: Expr,
    ) -> [Vec<Expr>; 2] {
        let state = [
            vec![
                Expr::constant(bus.sf_wire),
                entry.clone(),
                ret.clone(),
                count,
                Expr::one(),
                point,
                Expr::constant(step),
            ],
            vec![Expr::zero(); 6],
            vec![entries],
        ]
        .concat();
        let sums = [
            vec![Expr::constant(bus.sf_sums), entry.clone(), base],
            vec![Expr::zero(); 6],
        ]
        .concat();
        [state, sums]
    }

    /// The tuple the rows return to the caller `ret`, of the call whose bits are `step` apart.
    pub fn returned(bus: &Bus, ret: &Expr, step: &Expr) -> Vec<Expr> {
        vec![Expr::constant(bus.sf_ret), ret.clone(), step.clone()]
    }

    /// Walk the scans at a point for the caller `ret`: the coordinate of bit `k` is `point`'s of index `at_bit(k)`
    /// on the relay channel, `step` from the one before; `shapes` are the tables' rows of the shape there, each a
    /// table's rows less one and `g` to its height; and `gives` says which of each scan's two sums go on the
    /// channel, the scan of number `i`'s at exponents `from + 2 i` and one more. The rows read the scans in
    /// `entries`: the node's kinds, the number of the child's kind there, the section of the point's scans, and the
    /// exponent of the child's base.
    /// Returns the sums on the channel, two a scan, and each scan's last row.
    ///
    /// # Panics
    ///
    /// If there is no scan: the table has no row then. If a table is lower than a scan's given factors.
    #[allow(clippy::too_many_arguments)]
    pub fn walk(
        &self,
        trace: &mut Trace,
        ret: u64,
        point: &mut Relay,
        at_bit: &dyn Fn(usize) -> usize,
        step: K,
        shapes: &mut Relay,
        scans: &[(Scan, [bool; 2])],
        from: u64,
        entries: (&Kinds, usize, Section, u64),
    ) -> (Relay, Vec<usize>) {
        assert!(!scans.is_empty(), "a scan to walk");
        let (kinds, kind, section, base) = entries;
        let mut entry = 0;
        let heights: Vec<usize> = (scans.iter())
            .map(|(scan, _)| gpow_log(shapes.values[scan.table].c1))
            .collect();
        let first = point.id(at_bit(0));
        let mut left = scans.len() as u64;
        let mut sums = Vec::with_capacity(2 * scans.len());
        let mut lasts = Vec::with_capacity(scans.len());
        for (number, ((scan, gives), &height)) in scans.iter().zip(&heights).enumerate() {
            let given = scan.factors.len();
            assert!(
                given <= height,
                "table {}: as high as a scan's given factors",
                scan.table
            );
            let (shape_at, shape_reads, shape) = shapes.read(scan.table);
            let (word, top) = (shape.c0, shape.c1);
            let (mut rest, mut all, mut above) = (word, E::ONE, E::ZERO);
            let mut tail = K(scan.tail);
            // The first row, which takes no bit, then a row a bit.
            for k in 0..=height {
                let (head, bit_at) = (k == 0, k.wrapping_sub(1));
                let ends = k == height;
                let more = left > 1 || !ends;
                let mut row = trace.row(self.table);
                row.set(&self.ret, ret);
                row.set(&self.cnt, gpow(left).0);
                row.set(&self.act, 1);
                row.set(&self.cont, u64::from(more));
                row.set(&self.last, u64::from(!more));
                row.set(&self.head, u64::from(head));
                row.set(&self.walks, u64::from(!head));
                row.set(&self.ends, u64::from(ends));
                row.set(&self.keep, u64::from(more && !ends));
                row.set(&self.reset, u64::from(more && ends));
                row.set(&self.point, first);
                row.set(&self.step, step.0);
                // `g` to the row's bit's place: the first row, which takes no bit, holds the one before the first.
                let place = |k: usize| if k == 0 { g_inv() } else { gpow(k as u64 - 1) };
                // The scan's entry among the node's kinds, on its first row; a low bit's, on that bit's row.
                row.set(&self.base, gpow(base).0);
                let out_at = gpow(from - base + 2 * number as u64);
                let gives_word = u64::from(gives[0]) | u64::from(gives[1]) << 1;
                row.set(&self.out_at, out_at.0);
                row.set(&self.out, gpow(from + 2 * number as u64).0);
                row.set(&self.gives_word, gives_word);
                let reads_entry = head || bit_at < given;
                row.set(&self.entry, gpow(kinds::exponent(kind, section, entry)).0);
                if reads_entry {
                    let (_, reads, fields) = kinds.take(trace, kinds::exponent(kind, section, entry));
                    row.set(&self.entry_reads, reads);
                    let expected = if head {
                        [
                            gpow(SHAPES + scan.table as u64),
                            gpow(given as u64),
                            K(scan.tail),
                            out_at,
                            K(gives_word),
                        ]
                        .to_vec()
                    } else {
                        let (zero, one) = scan.factors[bit_at];
                        vec![K(zero), K(one)]
                    };
                    assert_eq!(
                        fields[..expected.len()],
                        expected[..],
                        "scan {number}: its entry in the node's kinds"
                    );
                    entry += 1;
                }
                row.set(&self.entry_next, gpow(kinds::exponent(kind, section, entry)).0);
                let coordinate = if head {
                    row.set(&self.shape_from, gpow(SHAPES + scan.table as u64).0);
                    row.set(&self.shape_at, shape_at);
                    row.set(&self.shape_reads, shape_reads);
                    row.set(&self.word, word);
                    row.set(&self.top, top);
                    let before = K(first) * if step == gpow(1) { g_inv() } else { gpow(1) };
                    row.set(&self.at, before.0);
                    row.set(&self.at_next, first);
                    E::ZERO
                } else {
                    let (at, reads, coordinate) = point.read(at_bit(bit_at));
                    row.set(&self.at, at);
                    row.set(&self.at_next, (K(at) * step).0);
                    row.set(&self.reads, reads);
                    coordinate
                };
                row.set_ext(&self.zeta, coordinate);
                let is_given = !head && bit_at < given;
                let (zero, one) = if head {
                    (K(1), K(0))
                } else if is_given {
                    let (zero, one) = scan.factors[bit_at];
                    (K(zero), K(one))
                } else {
                    (K(1), tail)
                };
                let bit = if head { 0 } else { word >> bit_at & 1 };
                row.set(&self.bit, bit);
                row.set(&self.weight, place(k).0);
                row.set(&self.rest, rest);
                if !head {
                    rest ^= bit << bit_at;
                }
                row.set(&self.rest_next, rest);
                row.set(&self.left, gpow((height + 1 - k) as u64).0);
                row.set(&self.zero, zero.0);
                row.set(&self.one, one.0);
                row.set(&self.given, u64::from(is_given));
                let low = if head { given } else { given - bit_at.min(given) };
                row.set(&self.low, gpow(low as u64).0);
                row.set(&self.low_next, gpow((low - usize::from(is_given)) as u64).0);
                row.set(&self.tail, tail.0);
                row.set(&self.square, (one * one).0);
                if !head && !is_given {
                    tail = one * one;
                }
                row.set(&self.tail_next, tail.0);
                let (all_times, above_times) = (coordinate * all, coordinate * above);
                let clear = all_times * one + (above + above_times) * zero;
                let set = above_times * one;
                row.set_ext(&self.all, all);
                row.set_ext(&self.above, above);
                row.set_ext(&self.all_times, all_times);
                row.set_ext(&self.above_times, above_times);
                row.set_ext(&self.clear, clear);
                row.set_ext(&self.set, set);
                all = (all + all_times) * zero + all_times * one;
                above = if bit == 1 { set } else { clear };
                row.set_ext(&self.all_next, all);
                row.set_ext(&self.above_next, above);
                if ends {
                    for (column, &gives) in self.gives.iter().zip(gives) {
                        row.set(column, u64::from(gives));
                    }
                    lasts.push(trace.len(self.table));
                }
                trace.push(self.table, row);
            }
            left -= 1;
            assert_eq!(rest, 0, "the rows less one fit the table's height");
            sums.extend([all, above]);
        }
        (Relay::new(from, sums), lasts)
    }

    /// Close the sums' reads: each scan's last row takes the sums it gave back under the counts their readers left.
    pub fn close(&self, trace: &mut Trace, sums: &Relay, lasts: &[usize]) {
        for (number, &at) in lasts.iter().enumerate() {
            let row = trace.row_mut(self.table, at);
            for (which, (gives, reads)) in self.gives.iter().zip(&self.out_reads).enumerate() {
                if row.get(gives) == 1 {
                    row.set(reads, sums.left(2 * number + which));
                }
            }
        }
    }
}

/// The exponent of a small power of `g`.
///
/// # Panics
///
/// If `power` is no power of `g` a table's height takes.
fn gpow_log(power: u64) -> usize {
    (0..=verifier::MAX_TABLE_LOG)
        .find(|&e| gpow(e as u64).0 == power)
        .expect("g to a table's height")
}
