//! A sumcheck's rounds with no `eq` factor, a row a round: a message of degree two or three, whose constant and
//! high coefficients the round reads and whose linear one the claim gives.
//!
//! The native round reads `c0`, then `c2` (and `c3`), takes `c1 = claim + c2 + c3` so that the message's values at
//! 0 and 1 sum to the claim, draws a challenge, and leaves the message's value there as the next claim.
//! WHIR's last sumcheck is of such rounds, of degree two; the table sumcheck and parts of the Keccak reduction are
//! of degree three.

use verifier::circuit::{Count, Direction, Expr, TableBuilder, TableKind};

use super::gpow;
use verifier::{E, K};

use super::ext::{Ext, define};
use super::transcript::{Grind, Sponge, Tr};
use super::{Bus, Trace, g_inv, next_ids, row_ids};

/// The rounds' table.
#[derive(Clone, Debug)]
pub struct Plain {
    /// Its index among the circuit's tables.
    pub table: usize,
    claim: Ext,
    sid: Expr,
    cid: Expr,
    wr: Expr,
    cnt: Expr,
    ret: Expr,
    act: Expr,
    sid_next: Expr,
    cubic: Expr,
    cont: Expr,
    last: Expr,
    constant: Ext,
    square: Ext,
    cube: Ext,
    r: Ext,
    horner: [Ext; 2],
    claim_next: Ext,
}

impl Plain {
    /// The table, of `rows` rounds.
    pub fn build(tables: &mut Vec<TableKind>, bus: &Bus, rows: Count) -> Self {
        let mut t = TableBuilder::new("node plain rounds", rows);
        let claim = Ext::committed(&mut t, "claim");
        let [sid, cid, wr, cnt, ret, act, sid_next] =
            ["sid", "cid", "wr", "cnt", "ret", "act", "sid'"].map(|name| t.committed(name));
        let [cubic, cont, last] = ["cubic", "cont", "last"].map(|name| t.boolean(name));
        // A row goes on or is its loop's last, and not both.
        t.constrain(&(&(&act + &cont) + &last));
        let [constant, square, cube, r] = ["c0", "c2", "c3", "r"].map(|name| Ext::committed(&mut t, name));
        // A message of degree two has no cube, and reads one scalar fewer.
        for limb in cube.coords() {
            t.constrain(&(&(&act + &cubic) * &limb));
        }
        t.constrain(&(&(&sid * &(&(&act * gpow(2)) + &(&cubic * (gpow(2) + gpow(3))))) + &sid_next));
        // The message at the challenge, by Horner: its linear coefficient is the claim less the higher ones.
        let linear = claim.plus(&square).plus(&cube);
        let h2 = define(&mut t, "h2", &square.plus(&r.times(&cube)));
        let h1 = define(&mut t, "h1", &linear.plus(&r.times(&h2)));
        let claim_next = define(&mut t, "claim'", &constant.plus(&r.times(&h1)));
        let horner = [h2, h1];
        t.constrain(&(&last * &(cnt.clone() + gpow(1))));

        let c = |channel: K| Expr::constant(channel);
        let id = t.structure("id", row_ids(0, 1));
        let next_id = t.structure("next id", next_ids());
        t.pull(
            "plain round: state",
            [
                vec![c(bus.pr_wire), id],
                claim.coords().to_vec(),
                vec![
                    sid.clone(),
                    cid.clone(),
                    wr.clone(),
                    cnt.clone(),
                    cubic.clone(),
                    ret.clone(),
                    act.clone(),
                ],
            ]
            .concat(),
        );
        for (i, coefficient) in [&constant, &square].into_iter().enumerate() {
            t.pull(
                format!("plain round: scalar {i}"),
                [
                    vec![c(bus.scalar), &sid * gpow(i as u64)],
                    coefficient.coords().to_vec(),
                ]
                .concat(),
            );
        }
        t.flush(
            Direction::Pull,
            "plain round: scalar 2".into(),
            [vec![c(bus.scalar), &sid * gpow(2)], cube.coords().to_vec()].concat(),
            Some(&cubic),
        );
        t.pull(
            "plain round: challenge",
            [
                vec![c(bus.challenge), cid.clone(), sid_next.clone()],
                r.coords().to_vec(),
                vec![Expr::one()],
            ]
            .concat(),
        );
        // The challenge is a coordinate of the sumcheck's point.
        t.push(
            "plain round: point",
            [vec![c(bus.point), wr.clone()], r.coords().to_vec()].concat(),
        );
        let after = vec![sid_next.clone(), &cid * gpow(1)];
        t.flush(
            Direction::Push,
            "plain round: next state".into(),
            [
                vec![c(bus.pr_wire), next_id],
                claim_next.coords().to_vec(),
                after.clone(),
                vec![&wr * gpow(1), &cnt * g_inv(), cubic.clone(), ret.clone(), act.clone()],
            ]
            .concat(),
            Some(&cont),
        );
        t.flush(
            Direction::Push,
            "plain round: return".into(),
            Self::returned(bus, &ret, &claim_next, &after[0], &after[1]),
            Some(&last),
        );
        let table = tables.len();
        tables.push(t.build());
        Self {
            table,
            claim,
            sid,
            cid,
            wr,
            cnt,
            ret,
            act,
            sid_next,
            cubic,
            cont,
            last,
            constant,
            square,
            cube,
            r,
            horner,
            claim_next,
        }
    }

    /// The tuple that calls the table at row `entry` for `rounds` rounds from `claim`, the counters at `sid` and
    /// `cid`: the challenges go to the point channel from the identifier `wr` on. `cubic` is 1 for messages of degree
    /// three.
    #[allow(clippy::too_many_arguments)]
    pub fn call(
        bus: &Bus,
        entry: &Expr,
        claim: &Ext,
        sid: Expr,
        cid: Expr,
        wr: Expr,
        rounds: Expr,
        cubic: Expr,
        ret: &Expr,
    ) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.pr_wire), entry.clone()],
            claim.coords().to_vec(),
            vec![sid, cid, wr, rounds, cubic, ret.clone(), Expr::one()],
        ]
        .concat()
    }

    /// The tuple the table returns to the caller `ret`: the claim and the counters past the rounds.
    pub fn returned(bus: &Bus, ret: &Expr, claim: &Ext, sid: &Expr, cid: &Expr) -> Vec<Expr> {
        [
            vec![Expr::constant(bus.pr_ret), ret.clone()],
            claim.coords().to_vec(),
            vec![sid.clone(), cid.clone()],
        ]
        .concat()
    }

    /// Walk `rounds` rounds from `claim` for the caller `ret`, over the scalars `next` gives: the claim past them,
    /// and the challenges, which go to the point channel from exponent `point` on.
    #[allow(clippy::too_many_arguments)]
    pub fn walk(
        &self,
        tr: &Tr,
        grind: &Grind,
        trace: &mut Trace,
        sponge: &mut Sponge,
        next: &mut dyn FnMut() -> E,
        claim: &mut E,
        rounds: usize,
        cubic: bool,
        point: u64,
        ret: u64,
    ) -> Vec<E> {
        let mut challenges = Vec::with_capacity(rounds);
        for round in 0..rounds {
            let left = rounds - round;
            let mut row = trace.row(self.table);
            row.set_ext(&self.claim, *claim);
            row.set(&self.sid, sponge.sid());
            row.set(&self.cid, sponge.cid());
            row.set(&self.wr, gpow(point + round as u64).0);
            row.set(&self.cnt, gpow(left as u64).0);
            row.set(&self.ret, ret);
            row.set(&self.act, 1);
            row.set(&self.cubic, u64::from(cubic));
            row.set(&self.cont, u64::from(left > 1));
            row.set(&self.last, u64::from(left == 1));
            let mut read = || {
                let value = next();
                tr.absorb(grind, trace, sponge, value, false);
                value
            };
            let constant = read();
            let square = read();
            let cube = if cubic { read() } else { E::ZERO };
            row.set(&self.sid_next, sponge.sid());
            let r = tr.challenge(grind, trace, sponge);
            let h2 = square + r * cube;
            let h1 = *claim + square + cube + r * h2;
            *claim = constant + r * h1;
            row.set_ext(&self.constant, constant);
            row.set_ext(&self.square, square);
            row.set_ext(&self.cube, cube);
            row.set_ext(&self.r, r);
            row.set_ext(&self.horner[0], h2);
            row.set_ext(&self.horner[1], h1);
            row.set_ext(&self.claim_next, *claim);
            trace.push(self.table, row);
            challenges.push(r);
        }
        challenges
    }
}
