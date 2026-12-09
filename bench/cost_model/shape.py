#!/usr/bin/env python3
"""Shape layer: from the size of one execution to the shape of its proof.

The protocol fixes every value here, and none depends on a calibration.

The input is four things about one execution: the rows of each table, the memory cells used, the bytecode
instructions and `log_inv_rate`. The output is the stack size, the height of each table, the depth of the bus's three
grand-product trees, the WHIR levels with their queries, and the headroom before each cliff. A cliff is a power of
two: a value that passes it adds one to a logarithm of the shape.

The formulas follow leanVM's `crates/verifier/src/layout.rs` (`column_kappas`, `stack`, `table_bus_blocks`),
`multilinear.rs` (`stack_offsets`), `bus.rs` (`bus_layout`) and `whir.rs` (`derive_config`).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "model.json")


def load_model(path=None):
    with open(path or DEFAULT_MODEL, encoding="utf-8") as f:
        return json.load(f)


def log2_ceil(n):
    """The least k with 2^k ≥ n, and 0 when n is 0 or 1. Equal to the verifier's `log2_ceil`."""
    return 0 if n <= 1 else (n - 1).bit_length()


def whir_config(P, stack_log, log_inv_rate):
    """The WHIR levels: the variables each level folds, its `log_inv_rate` and its queries."""
    folds = [P["initial_fold"]]
    rates = [log_inv_rate]
    remaining = stack_log - P["initial_fold"]
    while remaining > P["residual_max_log"]:
        reduction = P["domain_reduction_initial"] if len(folds) == 1 else P["domain_reduction_subsequent"]
        rates.append(rates[-1] + folds[-1] - reduction)
        fold = min(P["subsequent_fold"], remaining)
        remaining -= fold
        folds.append(fold)
    queries = P["whir_queries"][str(log_inv_rate)][stack_log - P["min_stacked_log"]]
    assert len(queries) == len(folds), "the query table and the levels differ in length: update the model file"
    return {"folds": folds, "log_inv_rates": rates, "queries": queries, "residual_log": remaining}


def shapes(model, run):
    """The shape of the proof of `run`.

    `run` is {"rows": {table: rows}, "memory_used": cells, "code_len": instructions, "log_inv_rate": 1 to 4}. An
    optional `run["log_memory"]` or `run["log_bytecode"]` gives that logarithm directly, in place of the value derived
    from `memory_used` or `code_len`.
    """
    P = model["params"]
    tables = model["tables"]
    rows = {t["name"]: int(run["rows"].get(t["name"], 0)) for t in tables}
    tau = {t["name"]: max(log2_ceil(rows[t["name"]]), t["log_floor"]) for t in tables}
    log_memory = run.get("log_memory", max(log2_ceil(int(run["memory_used"])), 1))
    log_bytecode = run.get("log_bytecode", log2_ceil(int(run["code_len"])))

    # q_keccak: each KECCAK row takes 2^slot_bits slots. The slots are the 25 lanes times the committed states,
    # rounded up to a power of two.
    segments = P["keccak_rounds"] // P["keccak_depth"]
    slot_bits = log2_ceil(P["state_lanes"] * segments)
    log_qkeccak = tau["KECCAK"] + slot_bits

    # The stack's blocks, as (name, log size), in the order of the global column numbers.
    blocks = [("mem_0", log_memory), ("mem_1", log_memory), ("mem_final", log_memory),
              ("bc_final", log_bytecode), ("q_keccak", log_qkeccak)]
    for t in tables:
        blocks += [(f"{t['name']}[{i}]", tau[t["name"]]) for i in range(t["stacked"])]
    placed = sum(1 << k for _, k in blocks)
    stack_log = max(P["min_stacked_log"], log2_ceil(placed))
    lane_words = 1 << (stack_log - P["initial_fold"])
    lanes = -(-placed // lane_words)

    # The bus's three sides. Push and pull have the same blocks: three framework blocks (the state boundary, the
    # memory, the bytecode), then one block per flush of each table.
    framework = [0, log_memory, log_bytecode]
    side = framework + [tau[t["name"]] for t in tables for _ in range(t["flushes"])]
    count_side = [tau[t["name"]] for t in tables for _ in range(t["count_cols"])]
    push_leaves = sum(1 << k for k in side)
    count_leaves = sum(1 << k for k in count_side)
    mu = log2_ceil(push_leaves)

    # The bus tuples of the executed rows (padding rows excluded), and the cells the table sumcheck reads.
    flush_rows = sum(rows[t["name"]] * t["flushes"] for t in tables)
    tau_max = max(tau.values())
    table_cells = sum(t["width"] << tau[t["name"]] for t in tables)

    return {
        "rows": rows,
        "memory_used": int(run["memory_used"]) if "memory_used" in run else None,
        "code_len": int(run["code_len"]) if "code_len" in run else None,
        "cycles": sum(rows.values()),
        "tau": tau,
        "tau_max": tau_max,
        "log_memory": log_memory,
        "log_bytecode": log_bytecode,
        "log_qkeccak": log_qkeccak,
        "keccak_segments": segments,
        "blocks": blocks,
        "placed": placed,
        "stack_log": stack_log,
        "lanes": lanes,
        "lane_words": lane_words,
        "log_inv_rate": int(run["log_inv_rate"]),
        "push_leaves": push_leaves,
        "count_leaves": count_leaves,
        "mu": mu,
        "flush_rows": flush_rows,
        "table_cells": table_cells,
        "whir": whir_config(P, stack_log, int(run["log_inv_rate"])),
    }


def cliffs(model, s):
    """The headroom before each cliff.

    Each item is (name, value, cap, note). When the value passes the cap, the matching logarithm grows by one.
    """
    out = []
    for t in model["tables"]:
        name = t["name"]
        cap = 1 << s["tau"][name]
        out.append((f"{name} rows", s["rows"][name], cap,
                    f"above 2^{s['tau'][name]} rows, this table's {t['stacked']} stacked columns and "
                    f"{t['flushes']} flushes all double"))
    if s["memory_used"] is not None:
        out.append(("memory cells", s["memory_used"], 1 << s["log_memory"],
                    f"above 2^{s['log_memory']} cells, the memory's 3 columns and the bus's memory block double"))
    if s["code_len"] is not None:
        out.append(("bytecode instructions", s["code_len"], 1 << s["log_bytecode"],
                    f"above 2^{s['log_bytecode']} instructions, the bytecode's finalize counts and the bus's "
                    f"bytecode block double"))
    out.append(("stacked words", s["placed"], 1 << s["stack_log"],
                f"above 2^{s['stack_log']}, the commitment and the WHIR opening double in size"))
    out.append(("push leaves", s["push_leaves"], 1 << s["mu"],
                f"above 2^{s['mu']}, each of the bus's three grand-product trees gains one binary layer and the grind "
                f"one bit"))
    return out


def fmt_log(n):
    import math
    return f"2^{math.log2(n):.3f}" if n > 0 else "0"


def report(model, s):
    lines = ["1. Shape (derived from the protocol, exact)"]
    lines.append(f"  cycles (VM steps)      = {s['cycles']:,}")
    for t in model["tables"]:
        n = t["name"]
        lines.append(f"  {n:7s} rows {s['rows'][n]:>12,}  height 2^{s['tau'][n]}")
    lines.append(f"  memory 2^{s['log_memory']}, bytecode 2^{s['log_bytecode']}, q_keccak 2^{s['log_qkeccak']}")
    lines.append(f"  placed (stacked words) = {s['placed']:,} = {fmt_log(s['placed'])}")
    lines.append(f"  stack_log              = {s['stack_log']}, the commitment encodes {s['lanes']} lanes "
                 f"(2^{s['stack_log'] - 6} words each, 64 lanes in all)")
    lines.append(f"  bus: push leaves {s['push_leaves']:,}, depth mu = {s['mu']}, count leaves {s['count_leaves']:,}")
    w = s["whir"]
    lines.append(f"  WHIR: rate 2^-{s['log_inv_rate']}, folds per level {w['folds']}, log_inv_rate per level "
                 f"{w['log_inv_rates']}, queries per level {w['queries']}")
    lines.append("")
    lines.append("3. Headroom before each cliff (percent of the current value)")
    for name, value, cap, why in cliffs(model, s):
        room = cap - value
        pct = 100 * room / value if value else float("inf")
        lines.append(f"  {name:21s} {value:>12,} / {cap:>12,}  room {room:>11,} ({pct:5.1f}%)  {why}")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="leanVM shape layer: from the size of an execution to the shape of its "
                                             "proof")
    ap.add_argument("--run", required=True, help="a run.json with rows, memory_used, code_len and log_inv_rate")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()
    model = load_model(args.model)
    with open(args.run, encoding="utf-8") as f:
        run = json.load(f)
    print(report(model, shapes(model, run)))
