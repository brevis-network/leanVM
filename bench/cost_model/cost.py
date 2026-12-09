#!/usr/bin/env python3
"""Formula layer: from the shape to the operation count of each step, and to its time given a calibration file.

The report has three sections: 1. the shape, 2. the operation count of each step, 3. the headroom before each cliff.
An operation count is a size that the stable prover processes in that step, and `verify.py` checks the quantities
behind the counts against the probes. A time is an operation count divided by a calibration constant.

Usage:
    cost.py --run run.json                        # run.json holds rows, memory_used, code_len, log_inv_rate
    cost.py --run run.json --calib calib/m3pro-stable.json
    cost.py --rows XOR=161293,MUL=106715,SET=188899,DEREF=111712,JUMP=36301,KECCAK=140664 \\
            --memory-used 1227073 --code-len 354468 --log-inv-rate 2

What-if: with --set or --scale-rows, the report compares the baseline with the changed run.
    cost.py --run run.json --calib calib/m3pro-stable.json --scale-rows 0.9
    cost.py --run run.json --calib calib/m3pro-stable.json --set params.keccak_depth=24 --set table.KECCAK.stacked=35
"""
import argparse
import copy
import json

import shape


def keccak_shape(P, s):
    """The shape of the Keccak reduction: its blocks, its written blocks and its held blocks."""
    tau = s["tau"]["KECCAK"]
    blocks = 1 << (tau - 9)
    written = -(-s["rows"]["KECCAK"] // P["keccak_block"])
    held = written + (1 if written < blocks else 0)
    return blocks, written, held


def whir_levels(P, s):
    """The shape of each WHIR level. `n` is the number of variables when the level starts."""
    w = s["whir"]
    out, n = [], s["stack_log"]
    for i, fold in enumerate(w["folds"]):
        last = i == len(w["folds"]) - 1
        log_domain = n - fold + w["log_inv_rates"][i]
        # A row of level 0 is `lanes` words of K. A row of a later level is 2^fold values of E, stored as twice as
        # many words of K.
        row_words = s["lanes"] if i == 0 else 2 << fold
        row_bytes = 8 * row_words
        zero_blocks = (8 * 64 - row_bytes) // P["keccak_rate_bytes"] if i == 0 else 0
        image = (8 * 64 if i == 0 else row_bytes) - P["keccak_rate_bytes"] * zero_blocks
        out.append({"level": i, "n": n, "fold": fold, "last": last, "log_inv_rate": w["log_inv_rates"][i],
                    "log_domain": log_domain, "domain": 1 << log_domain, "row_words": row_words,
                    "leaf_perms": image // P["keccak_rate_bytes"] + 1, "image_bytes": image,
                    "queries": w["queries"][i], "after": n - fold})
        n -= fold
    return out, n  # n is the residual: the variables left after the last level


def gkr_layers(mu):
    """The layers of the bus GKR, from the root to the leaves, as [(level, binary layers merged, sumcheck rounds)].

    Level 0 takes the leaves as its input.
    """
    layers = [(mu // 2, 1, 0)] if mu % 2 else []
    return layers + [(level, 2, mu - 2 - 2 * level) for level in range(mu // 2 - 1, -1, -1)]


def scalars(model, s):
    """The scalars in the proof, summed part by part in protocol order.

    A grind nonce and a Merkle root count as scalars.
    """
    P = model["params"]
    tables = model["tables"]
    tau_k = s["tau"]["KECCAK"]
    parts = {}
    parts["announced sizes"] = 2 + len(tables)               # log_memory, the six row counts, log_inv_rate
    parts["commitment root and OOD"] = 2 + 1 + 1             # the root (2 scalars), the grind nonce, the OOD value
    # Per layer: 2^step coefficients per sumcheck round, then 2^step child values per tree at the end of the layer.
    gkr = sum((1 << step) * rounds + P["n_trees"] * (1 << step) for _, step, rounds in gkr_layers(s["mu"]))
    roots = P["n_trees"] - 1                                 # push and pull share one root
    parts["bus"] = (1 if s["mu"] > 3 else 0) + roots + gkr + (4 + 1 + 2 * P["bus_bits"] + 1)
    parts["table sumcheck"] = ((P["table_sumcheck_coeffs"] - 1) * s["tau_max"]
                               + sum(t["width"] for t in tables))
    # Keccak GKR. Per layer: the product polynomial's coefficients, the nonce of the 3-bit grind, the sumcheck over
    # packs and segments, the sumcheck over positions, 3 values.
    segments = s["keccak_segments"]
    slot_bits = s["log_qkeccak"] - tau_k
    point_len = tau_k - P["keccak_pack_bits"] + shape.log2_ceil(segments)
    layer = P["keccak_product_coeffs"] + 1 + 2 * point_len + 3 * P["keccak_position_rounds"] + 3
    # c_st and its opening exist only when a middle state is committed (more than one segment).
    outputs = (1 + 2 * slot_bits + 1) if segments > 1 else 0
    inputs = 2 * (P["keccak_pack_bits"] + slot_bits) + P["k_bits"]
    parts["Keccak GKR"] = outputs + P["keccak_depth"] * layer + inputs
    parts["ring switching"] = 1                              # the nonce of the 13-bit grind
    levels, residual = whir_levels(P, s)
    whir = 0
    for lv in levels:
        whir += lv["fold"] * (4 + 1)                         # per fold round: 4 values and 1 nonce
        if lv["last"]:
            whir += (1 << residual) + lv["fold"] + 1 + 2 * residual
        else:
            # the root, the high coefficients, the OOD nonce and value, the query nonce
            whir += 2 + lv["fold"] + 1 + 1 + 1
    parts["WHIR"] = whir
    return parts


def opening_bytes(P, s):
    """The expected bytes of the Merkle openings. The query positions are random, so only the expected value exists.

    A level's opening is the whole row at each distinct query position, then every sibling of a node on the paths
    that is not on the paths itself (32 bytes each). The expected number of nodes on the paths at depth l is
    A(l) = 2^l·(1 − (1 − 2^−l)^q), and the siblings to send at that depth number 2·A(l−1) − A(l).
    """
    levels, _ = whir_levels(P, s)
    total = 0.0
    for lv in levels:
        q, d = lv["queries"], lv["log_domain"]

        def touched(l):
            return (2 ** l) * (1 - (1 - 2.0 ** -l) ** q)
        siblings = sum(2 * touched(l - 1) - touched(l) for l in range(1, d + 1))
        total += touched(d) * P["word_bytes"] * lv["row_words"] + P["digest_bytes"] * siblings
    return total


def proof_bytes(model, s):
    """The expected size of the proof in bytes: 16 bytes per scalar, plus the Merkle openings."""
    P = model["params"]
    return P["scalar_bytes"] * sum(scalars(model, s).values()) + opening_bytes(P, s)


def counts(model, s):
    """The operation count of each step. Each row is a dict(id, stage, sub, formula, value, unit, key).

    `id` names the row: the calibration uses it to say which span measures which rows. `key` is the calibration
    constant the row uses, and None means the row gets no time.
    """
    P = model["params"]
    tables = model["tables"]
    rows, tau = s["rows"], s["tau"]
    M, lanes = s["stack_log"], s["lanes"]
    lane_words = 1 << (M - P["initial_fold"])
    blocks, written, held = keccak_shape(P, s)
    tau_k = tau["KECCAK"]
    levels, residual = whir_levels(P, s)
    L0 = levels[0]
    C = []

    def add(row_id, stage, sub, formula, value, unit, key=None):
        C.append({"id": row_id, "stage": stage, "sub": sub, "formula": formula, "value": int(value), "unit": unit,
                  "key": key})

    # ---- execution and witness ----
    add("exec", "execute", "VM steps", "cycles", s["cycles"], "steps", "exec_steps")
    middle = s["keccak_segments"] - 1                        # the committed middle states
    add("fill", "witness", "Fill columns", "placed − 25·middle_states·2^tau_K",
        s["placed"] - 25 * middle * (1 << tau_k), "K words", "fill_words")
    add("qkeccak", "witness", "q_keccak", "rounds_per_segment·middle_states·held_blocks",
        P["keccak_depth"] * middle * held, "block·rounds", "qkeccak_block_rounds")

    # ---- commitment ----
    add("commit.encode", "commit", "encode", "lanes·2^(stack_log−7+rate)·(stack_log−6)",
        lanes * (L0["domain"] // 2) * (M - P["initial_fold"]), "butterfly", "commit_bf")
    add("commit.leaf", "commit", "leaf hashes", "p·2^(stack_log−6+rate)", L0["leaf_perms"] * L0["domain"],
        "Keccak-f", "keccak_perms")
    add("commit.merkle", "commit", "Merkle inner nodes", "2^(stack_log−6+rate) − 1", L0["domain"] - 1, "Keccak-f",
        "keccak_perms")
    add("commit.ood", "commit", "OOD evaluation", "lanes·2^(stack_log−6)", lanes * lane_words, "K words",
        "ood_words")

    # ---- bus ----
    ones_pp = sum(t["flushes"] * ((1 << tau[t["name"]]) - rows[t["name"]]) for t in tables)
    ones_ct = sum(t["count_cols"] * ((1 << tau[t["name"]]) - rows[t["name"]]) for t in tables)
    count_tree = P["n_trees"] >= 3                           # the third tree is the count tree
    live = 2 * (s["push_leaves"] - ones_pp) + (s["count_leaves"] - ones_ct if count_tree else 0)
    add("bus.leaves", "bus", "leaves", "non-identity leaves of the three trees", live, "leaves", "bus_leaves")
    add("bus.gkr", "bus", "GKR", "non-identity leaves of the three trees", live, "leaves", "gkr_leaves")
    # On ARM the experimental prover does not skip identity leaves, so its two steps count every leaf. Each pair of
    # rows has its own constants, and a calibration file holds one pair.
    everything = 2 * s["push_leaves"] + (s["count_leaves"] if count_tree else 0)
    add("bus.leaves.all", "bus", "leaves (no skip)", "2·push_leaves + count_leaves", everything, "leaves",
        "bus_leaves_all")
    add("bus.gkr.all", "bus", "GKR (no skip)", "2·push_leaves + count_leaves", everything, "leaves", "gkr_leaves_all")
    bc_cols = P["bytecode_public_columns"] + 1
    add("bus.decompose", "bus", "decompose and bytecode", f"3·2^log_memory + {bc_cols}·2^log_bytecode",
        3 * (1 << s["log_memory"]) + bc_cols * (1 << s["log_bytecode"]), "K words", "decompose_words")

    # ---- table sumcheck ----
    join = sum((1 << (tau[t["name"]] - 1)) * (4 * t["lin_terms"] + 5 * t["group_terms"] + 4 * t["groups"])
               for t in tables)
    add("air.join", "table sumcheck", "join rounds", "Σ_j 2^(tau_j−1)·(4·lin_j + 5·gt_j + 4·G_j)", join, "E×K",
        "air_join")
    add("air.evals", "table sumcheck", "column evaluations", "Σ_j width_j·2^tau_j",
        sum(t["width"] << tau[t["name"]] for t in tables), "K words", "air_eval_words")

    # ---- Keccak GKR ----
    tasks = s["keccak_segments"] * held
    table_len = s["keccak_segments"] * blocks * 2 * P["keccak_bits"]
    depth = P["keccak_depth"]
    add("keccak.witness", "Keccak", "witness rebuild", "24·held_blocks", P["keccak_rounds"] * held, "block·rounds",
        "keccak_witness")
    add("keccak.outputs", "Keccak", "output evaluation", "2^log_qkeccak", 1 << s["log_qkeccak"], "K words",
        "keccak_outputs")
    add("keccak.product", "Keccak", "Product, all layers", "layers·segments·held_blocks", depth * tasks, "tasks",
        "keccak_product")
    add("keccak.skip", "Keccak", "Skip, all layers", "layers·segments·held_blocks", depth * tasks, "tasks",
        "keccak_skip")
    add("keccak.tables", "Keccak", "Tables, all layers", "layers·segments·held_blocks", depth * tasks, "tasks",
        "keccak_tables")
    add("keccak.tail", "Keccak", "Tail, all layers", "layers·segments·2·2^(tau_K−9)·1600", depth * table_len,
        "E elements", "keccak_tail")
    add("keccak.positions", "Keccak", "Positions, all layers", "layers·4·2^11",
        depth * 4 << P["keccak_position_rounds"], "E elements", "keccak_positions")
    add("keccak.openings", "Keccak", "two openings", "2^log_qkeccak", 1 << s["log_qkeccak"], "K words",
        "keccak_openings")

    # ---- WHIR opening ----
    pairs = [-(-lanes // (1 << (r + 1))) for r in range(L0["fold"])]
    add("open.project", "open", "level 0 projections", "(3·P_0 + 2·ΣP_r)·2^(stack_log−6)",
        (3 * pairs[0] + 2 * sum(pairs[1:])) * lane_words, "K words", "project_words")
    add("open.lanes", "open", "level 0 lane folds", "2·ΣP_r·2^(stack_log−6)", 2 * sum(pairs) * lane_words,
        "multiplications", "lanes_mults")
    add("open.encode", "open", "later levels, encode", "Σ_{i≥1} 2^(fold_i+d_i)·(n_i−fold_i)",
        sum((lv["row_words"] * (lv["domain"] // 2)) * (lv["n"] - lv["fold"]) for lv in levels[1:]), "butterfly",
        "open_commit_bf")
    add("open.leaf", "open", "later levels, leaf hashes", "Σ_{i≥1} 2·2^d_i",
        sum(lv["leaf_perms"] * lv["domain"] for lv in levels[1:]), "Keccak-f", "keccak_perms")
    add("open.merkle", "open", "later levels, Merkle", "Σ_{i≥1} (2^d_i − 1)",
        sum(lv["domain"] - 1 for lv in levels[1:]), "Keccak-f", "keccak_perms")
    add("open.induce", "open", "Induce", "Σ_{i<last} queries_i·2^n_{i+1}",
        sum(lv["queries"] << lv["after"] for lv in levels[:-1]), "K words", "induce_words")
    add("open.dense", "open", "later levels, folds", "Σ_{i≥1} Σ_j 7·2^(n_i−j−1)",
        sum(7 * (1 << (lv["n"] - j - 1)) for lv in levels[1:] for j in range(lv["fold"])), "E×E", "dense_fold")

    # ---- grind: expected values. The 7-bit and 3-bit grinds have no row: each expects at most 2^7 permutations. ----
    g = P["grind_bits"]
    add("grind.bus", "grind", "bus fingerprint", "2^(mu−3)", 1 << max(0, s["mu"] - 3), "Keccak-f (expected)",
        "grind_perms")
    add("grind.whir", "grind", "OOD, batch, queries", "levels·(2^15 + 2^17) + 2^13",
        len(levels) * ((1 << g["ood"]) + (1 << g["query"])) + (1 << g["batch"]), "Keccak-f (expected)", "grind_perms")
    return C


def proof_shape(model, s):
    parts = scalars(model, s)
    return parts, sum(parts.values())


def report(model, s, calib=None):
    lines = [shape.report(model, s).split("3. Headroom")[0].rstrip(), ""]
    parts, total = proof_shape(model, s)
    lines.append(f"  scalars in the proof = {total:,} (" + ", ".join(f"{k} {v}" for k, v in parts.items()) + ")")
    size = proof_bytes(model, s)
    lines.append(f"  expected proof size = {size:,.0f} bytes = {size / 1024:.1f} KiB (scalars {16 * total:,}, Merkle "
                 f"openings {size - 16 * total:,.0f}). The query positions are random, so the size of one proof "
                 f"differs from this by about 1%.")
    lines += ["", "2. Operation count of each step (time = operation count / calibration constant)"]
    rows = counts(model, s)
    constants = (calib or {}).get("constants", {})
    seconds = {c["id"]: c["value"] / constants[c["key"]] for c in rows if c["key"] in constants}
    total_s = sum(seconds.values())
    lines.append(f"  {'stage':14s} {'step':25s} {'count':>16s}  {'unit':19s} {'time':>9s} {'share':>6s}  formula")
    for c in rows:
        if calib and c["id"] not in seconds:
            continue  # this calibration does not use the row (for example the other prover's driver)
        t = f"{seconds[c['id']] * 1e3:7.1f}ms" if c["id"] in seconds else ""
        share = f"{seconds[c['id']] / total_s:6.1%}" if c["id"] in seconds else ""
        lines.append(f"  {c['stage']:14s} {c['sub']:25s} {c['value']:>16,}  {c['unit']:19s} {t:>9s} {share:>6s}  "
                     f"{c['formula']}")
    if calib:
        stages = {}
        for c in rows:
            if c["id"] in seconds:
                stages[c["stage"]] = stages.get(c["stage"], 0.0) + seconds[c["id"]]
        lines.append("")
        lines.append("  subtotal per stage: "
                     + ", ".join(f"{k} {v * 1e3:.0f} ms ({v / total_s:.0%})" for k, v in stages.items()))
        coverage = calib.get("coverage", {}).get("ratio")
        p = calib.get("provenance", {})
        lines.append(f"  predicted total {total_s * 1e3:.0f} ms. Calibration: {p.get('prover')} prover, "
                     f"{p.get('device')}, reference workload {p.get('reference')}."
                     + (f" At calibration the rows summed to {coverage:.1%} of the measured Prove. The rest is small "
                        f"work that the model leaves out." if coverage else ""))
    else:
        lines.append("  The bus leaves and the bus GKR have two rows each. The two rows count the same step in two "
                     "ways, so do not add them: the stable prover skips identity leaves, and on ARM the experimental "
                     "prover does not. With a calibration file, the report lists only the pair that its prover uses.")
    lines += ["", "3. Headroom before each cliff (percent of the current value)"]
    for name, value, cap, why in shape.cliffs(model, s):
        room = cap - value
        pct = 100 * room / value if value else float("inf")
        lines.append(f"  {name:21s} {value:>12,} / {cap:>12,}  room {room:>11,} ({pct:5.1f}%)  {why}")
    return "\n".join(lines)


def run_input(run):
    """The input of a run.

    It comes from the `stats` probe event of a run.json. Without that event, it is the fields of the same names at the
    top of `run`.
    """
    stats = next((c for c in run.get("counts", []) if c["site"] == "stats"), None) or run
    names = ["XOR", "MUL", "SET", "DEREF", "JUMP", "KECCAK"]
    return {"rows": {n: stats[n] for n in names} if "XOR" in stats else stats["rows"],
            "memory_used": stats["memory_used"], "code_len": stats["code_len"],
            "log_inv_rate": stats["log_inv_rate"]}


def apply_overrides(model, inp, sets, scale_rows=None):
    """What-if: returns changed copies of (model, inp). `sets` is a list of "key=value" strings:

        rows.<table>=N, memory_used=N, code_len=N, log_inv_rate=N    the size of one execution
        params.<name>=N                                              a protocol constant (`params` in the model file)
        table.<table>.<field>=N                                      a table's shape (`tables` in the model file)
    """
    model, inp = copy.deepcopy(model), copy.deepcopy(inp)
    if scale_rows is not None:
        inp["rows"] = {k: round(v * scale_rows) for k, v in inp["rows"].items()}
    tables = {t["name"]: t for t in model["tables"]}
    for item in sets:
        key, _, value = item.partition("=")
        parts, value = key.split("."), int(value)
        if parts[0] == "rows" and len(parts) == 2 and parts[1] in inp["rows"]:
            inp["rows"][parts[1]] = value
        elif len(parts) == 1 and key in ("memory_used", "code_len", "log_inv_rate"):
            inp[key] = value
        elif parts[0] == "params" and len(parts) == 2 and parts[1] in model["params"]:
            model["params"][parts[1]] = value
        elif parts[0] == "table" and len(parts) == 3 and parts[1] in tables and parts[2] in tables[parts[1]]:
            tables[parts[1]][parts[2]] = value
        else:
            raise SystemExit(f"unknown --set key: {key}")
    return model, inp


def compare(base, variant, calib=None):
    """The what-if report. `base` and `variant` are each a (model, shape) pair."""
    (model_a, a), (model_b, b) = base, variant
    lines = ["What-if (baseline → changed)", "", "1. Shape quantities that changed"]
    cliff_keys = {"stack_log": "the stack doubles or halves", "mu": "the bus's three trees gain or lose one layer",
                  "tau_max": "the table sumcheck gains or loses one round",
                  "log_memory": "the memory's 3 columns double or halve",
                  "log_bytecode": "the bytecode's finalize counts double or halve",
                  "log_qkeccak": "follows the height of the KECCAK table"}
    for name in model_a["tables"]:
        n = name["name"]
        if a["rows"][n] != b["rows"][n] or a["tau"][n] != b["tau"][n]:
            cliff = "  ← crosses a cliff" if a["tau"][n] != b["tau"][n] else ""
            lines.append(f"  {n} rows {a['rows'][n]:,} → {b['rows'][n]:,}, height 2^{a['tau'][n]} → "
                         f"2^{b['tau'][n]}{cliff}")
    for key in ("cycles", "log_memory", "log_bytecode", "log_qkeccak", "placed", "stack_log", "lanes",
                "push_leaves", "count_leaves", "mu", "tau_max"):
        if a[key] != b[key]:
            cliff = f"  ← crosses a cliff: {cliff_keys[key]}" if key in cliff_keys else ""
            delta = f" ({b[key] / a[key] - 1:+.1%})" if a[key] > 64 else ""
            lines.append(f"  {key} {a[key]:,} → {b[key]:,}{delta}{cliff}")
    for key, label in (("folds", "WHIR folds per level"), ("log_inv_rates", "WHIR log_inv_rate per level"),
                       ("queries", "WHIR queries per level"), ("residual_log", "WHIR residual variables")):
        if a["whir"][key] != b["whir"][key]:
            cliff = ("  ← crosses a cliff: the number of WHIR levels changed"
                     if key == "folds" and len(a["whir"][key]) != len(b["whir"][key]) else "")
            lines.append(f"  {label} {a['whir'][key]} → {b['whir'][key]}{cliff}")
    if len(lines) == 3:
        lines.append("  no change")
    sa, sb = sum(scalars(model_a, a).values()), sum(scalars(model_b, b).values())
    pa, pb = proof_bytes(model_a, a), proof_bytes(model_b, b)
    lines.append(f"  scalars in the proof {sa:,} → {sb:,}, expected proof size {pa / 1024:.1f} → {pb / 1024:.1f} KiB "
                 f"({pb / pa - 1:+.1%})")

    lines += ["", "2. Operation count of each step"]
    constants = (calib or {}).get("constants", {})
    rows_a = {c["id"]: c for c in counts(model_a, a)}
    head = f"  {'stage':14s} {'step':25s} {'baseline':>16s} {'changed':>16s} {'change':>8s}"
    lines.append(head + (f" {'baseline':>9s} {'changed':>9s} {'delta':>9s}" if calib else ""))
    total_a = total_b = 0.0
    for c in counts(model_b, b):
        if calib and c["key"] not in constants:
            continue
        old = rows_a[c["id"]]["value"]
        change = f"{c['value'] / old - 1:+8.1%}" if old else "     new"
        line = f"  {c['stage']:14s} {c['sub']:25s} {old:>16,} {c['value']:>16,} {change}"
        if calib:
            ta, tb = old / constants[c["key"]], c["value"] / constants[c["key"]]
            total_a, total_b = total_a + ta, total_b + tb
            line += f" {ta * 1e3:7.1f}ms {tb * 1e3:7.1f}ms {(tb - ta) * 1e3:+7.1f}ms"
        if c["value"] != old or calib:
            lines.append(line)
    if calib:
        lines.append(f"  predicted total {total_a * 1e3:.0f} ms → {total_b * 1e3:.0f} ms "
                     f"({total_b / total_a - 1:+.1%})")
    lines += ["", "3. Headroom before each cliff after the change (percent of the current value)"]
    for name, value, cap, why in shape.cliffs(model_b, b):
        room = cap - value
        pct = 100 * room / value if value else float("inf")
        lines.append(f"  {name:21s} {value:>12,} / {cap:>12,}  room {room:>11,} ({pct:5.1f}%)  {why}")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="leanVM cost calculator: the shape, the operation count of each step, "
                                             "the headroom before each cliff")
    ap.add_argument("--run", help="a run.json written by extract.py, or an input written by hand")
    ap.add_argument("--rows", help="XOR=..,MUL=..,SET=..,DEREF=..,JUMP=..,KECCAK=..")
    ap.add_argument("--memory-used", type=int)
    ap.add_argument("--code-len", type=int)
    ap.add_argument("--log-inv-rate", type=int)
    ap.add_argument("--model", default=shape.DEFAULT_MODEL)
    ap.add_argument("--calib", help="a calibration file, for example calib/m3pro-stable.json. Without one the report "
                                    "has no times")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="what-if: set one input or one model value to the given value (absolute, an integer). Can "
                         "be repeated. The keys are rows.<table>, memory_used, code_len and log_inv_rate for the "
                         "execution, params.<name> for a protocol constant, and table.<table>.<field> for the shape "
                         "of a table")
    ap.add_argument("--scale-rows", type=float, help="what-if: multiply the rows of all six tables by this factor")
    args = ap.parse_args()
    model = shape.load_model(args.model)
    if args.run:
        with open(args.run, encoding="utf-8") as f:
            inp = run_input(json.load(f))
        if args.log_inv_rate is not None:
            inp["log_inv_rate"] = args.log_inv_rate
    else:
        inp = {"rows": dict((k, int(v)) for k, v in (kv.split("=") for kv in args.rows.split(","))),
               "memory_used": args.memory_used, "code_len": args.code_len, "log_inv_rate": args.log_inv_rate}
    calib = None
    if args.calib:
        with open(args.calib, encoding="utf-8") as f:
            calib = json.load(f)
    if args.set or args.scale_rows is not None:
        model_b, inp_b = apply_overrides(model, inp, args.set, args.scale_rows)
        print(compare((model, shape.shapes(model, inp)), (model_b, shape.shapes(model_b, inp_b)), calib))
    else:
        print(report(model, shape.shapes(model, inp), calib))
