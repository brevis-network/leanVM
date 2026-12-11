//! A run of a point's coordinates, moved from the point channel to the channel of the ring switch's point: a row a
//! coordinate.
//!
//! The ring switch weighs its claim at the point the Keccak reduction's inputs' opening leaves, which three
//! sumchecks drew. The opening's row holds the first and the last of the three and puts them on the ring switch's
//! channel itself; the middle one, the last claim's own point less its segment's coordinate, sits on the point
//! channel, where this table takes it from.

use verifier::circuit::{Count, Direction, Expr, TableBuilder, TableKind};

use super::gpow;
use verifier::{E, K};

use super::ext::Ext;
use super::{Bus, Trace, g_inv, next_ids, row_ids};

/// The copies' table.
#[derive(Clone, Debug)]
pub struct Copy {
    /// Its index among the circuit's tables.
    pub table: usize,
    src: Expr,
    index: Expr,
    cnt: Expr,
    ret: Expr,
    act: Expr,
    cont: Expr,
    last: Expr,
    value: Ext,
}

impl Copy {
    /// The table, of `rows` coordinates.
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node point copies", rows);
        let [src, index, cnt, ret, act] = ["src", "index", "cnt", "ret", "act"].map(|name| t.committed(name));
        let [cont, last] = ["cont", "last"].map(|name| t.boolean(name));
        // A row goes on or is its loop's last, and not both.
        t.constrain(&(&(&act + &cont) + &last));
        let value = Ext::committed(&mut t, "value");
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        let state = |id: Expr, src: Expr, index: Expr, cnt: Expr| {
            vec![c(bus.cp_wire), id, src, index, cnt, ret.clone(), act.clone()]
        };
        t.pull("point copy: state", state(id, src.clone(), index.clone(), cnt.clone()));
        t.pull(
            "point copy: coordinate",
            [vec![c(bus.point), src.clone()], value.coords().to_vec()].concat(),
        );
        t.push(
            "point copy: coordinate out",
            Self::coordinate(bus, &ret, index.clone(), &value),
        );
        t.flush(
            Direction::Push,
            "point copy: next state".into(),
            state(next_id, &src * gpow(1), &index * gpow(1), &cnt * g_inv()),
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "point copy: return".into(),
            vec![c(bus.cp_ret), ret.clone()],
            Some(&last),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            src,
            index,
            cnt,
            ret,
            act,
            cont,
            last,
            value,
        }
    }

    /// The tuple that calls the table at row `entry` for the caller `ret`: `count` coordinates from the identifier
    /// `src` on become the coordinates from `index` on of the ring switch's point of `ret`.
    pub fn call(bus: &Bus, entry: &Expr, src: Expr, index: Expr, count: Expr, ret: &Expr) -> Vec<Expr> {
        vec![
            Expr::constant(bus.cp_wire),
            entry.clone(),
            src,
            index,
            count,
            ret.clone(),
            Expr::one(),
        ]
    }

    /// The channel's tuple: coordinate `index` of the ring switch's point of the child `ret`.
    pub fn coordinate(bus: &Bus, ret: &Expr, index: Expr, value: &Ext) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.rp), ret.clone(), index],
            value.coords().to_vec(),
        ]
        .concat()
    }

    /// Walk a run for the caller `ret`: `values`, on the point channel from the exponent `src` on, become the
    /// coordinates from `index` on.
    pub fn walk(&self, trace: &mut Trace, ret: u64, values: &[E], src: u64, index: usize) {
        for (i, &value) in values.iter().enumerate() {
            let left = (values.len() - i) as u64;
            let mut row = trace.row(self.table);
            row.set(&self.src, gpow(src + i as u64).0);
            row.set(&self.index, gpow((index + i) as u64).0);
            row.set(&self.cnt, gpow(left).0);
            row.set(&self.ret, ret);
            row.set(&self.act, 1);
            row.set(&self.cont, u64::from(left > 1));
            row.set(&self.last, u64::from(left == 1));
            row.set_ext(&self.value, value);
            trace.push(self.table, row);
        }
    }
}
