#!/usr/bin/env python3
"""The circuit layer: the shape, the operation counts and the checks of a leanCircuit proof.

A leanCircuit proof runs leanVM's protocol over a circuit's tables, so the steps past the layout are the VM's and
their formulas are `cost.py`'s. What differs is the layout, which this file derives from the circuit's structure:

    leanvm-bench --prover stable circuit --xmss 1400 --describe > circuit.json

The differences from the VM, each checked against the counting probe (`--log`):

- The stack holds `q_keccak` and each table's committed columns. The Keccak table's own committed columns ride the
  spare slots of `q_keccak`.
- The bus has no boundary block but the public tuple, one leaf that leads the push tree. The push and pull trees have
  blocks of their own, and the deeper sets the depth. The count tree has no block.
- A table's summand groups by its constraints and its flushes. A gated flush's leaf is `1 + gate * (1 + fingerprint)`:
  the gate is a linear term, and each column of the fingerprint pairs with it.
- The stacked opening has one claim per placed column, where the VM has 13 in all, and its batching grind grows with
  them.
- The proof leads with the rate alone, and the bus sends no boundary value.
- The witness builds every structure column term by term, a step the VM does not have.

Usage:
    circuit.py --circuit circuit.json --log-inv-rate 2
    circuit.py --circuit circuit.json --log-inv-rate 2 --calib calib/m3pro-4t-stable.json
    circuit.py --circuit circuit.json --log traced.log --all      # check the formulas against the probe
    circuit.py --circuit circuit.json --log traced.log --calib calib/m3pro-4t-stable.json \\
               --calibrate-witness m3pro-4t > calib/m3pro-4t-circuit.json
"""
import argparse
import json
import math
import sys

import cost
import extract
import shape


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def form_structure(table):
    """A table's summand as the table sumcheck groups it: (linear terms, groups, group terms).

    A monomial is the list of its columns: none for a constant, one or two.
    """
    lin, pairs = set(), set()

    def add(monomials, gate=None):
        for m in monomials:
            if gate is not None:
                assert len(m) <= 1, "a gated flush's coordinates are linear"
                if m:
                    pairs.add((min(gate, m[0]), max(gate, m[0])))
            elif len(m) == 1:
                lin.add(m[0])
            elif len(m) == 2:
                pairs.add((min(m), max(m)))

    for e in table["constraints"]:
        add(e)
    for f in table["flushes"]:
        if f["gate"] is not None:
            lin.add(f["gate"])
        for e in f["coords"]:
            add(e, f["gate"])
    return len(lin), len({a for a, _ in pairs}), len(pairs)


def shapes(model, d, log_inv_rate):
    """The shape of the proof of circuit `d` at rate `2^-log_inv_rate`. Lists are indexed by table."""
    P = model["params"]
    tables = d["tables"]
    k = d["keccak_table"]
    segments = P["keccak_rounds"] // P["keccak_depth"]
    slots = P["state_lanes"] * segments
    slot_bits = shape.log2_ceil(slots)
    tau = [t["log_height"] for t in tables]
    rows = [t["rows"] for t in tables]
    committed = [t["columns"].count("c") for t in tables]
    # The Keccak table's committed columns ride the slots of q_keccak that hold no state lane.
    riding = min(committed[k], (1 << slot_bits) - slots)
    stacked = [c - (riding if j == k else 0) for j, c in enumerate(committed)]
    log_qkeccak = tau[k] + slot_bits
    placed = (1 << log_qkeccak) + sum(n << tau[j] for j, n in enumerate(stacked))
    stack_log = max(P["min_stacked_log"], shape.log2_ceil(placed))
    lane_words = 1 << (stack_log - P["initial_fold"])
    lanes = max(1, -(-placed // lane_words))
    pushes = [sum(f["push"] for f in t["flushes"]) for t in tables]
    pulls = [sum(not f["push"] for f in t["flushes"]) for t in tables]
    leaves = {"push": 1 + sum(n << tau[j] for j, n in enumerate(pushes)),
              "pull": sum(n << tau[j] for j, n in enumerate(pulls)), "count": 1}
    # Identity leaves are the padding rows': a gate does not make one known.
    ones = {"push": sum(n * ((1 << tau[j]) - rows[j]) for j, n in enumerate(pushes)),
            "pull": sum(n * ((1 << tau[j]) - rows[j]) for j, n in enumerate(pulls)), "count": 0}
    # A placed column is a committed one, or an input lane of the Keccak table.
    placed_columns = [c + (t["columns"].count("i") if j == k else 0)
                      for j, (c, t) in enumerate(zip(committed, tables))]
    return {
        "names": [t["name"] for t in tables],
        "tau": tau, "rows": rows, "tau_max": max(tau), "keccak_table": k,
        "keccak_segments": segments, "slot_bits": slot_bits, "log_qkeccak": log_qkeccak,
        "placed": placed, "stack_log": stack_log, "lanes": lanes, "lane_words": lane_words,
        "log_inv_rate": log_inv_rate,
        "leaves": leaves, "ones": ones,
        "blocks": {"push": 1 + sum(pushes), "pull": sum(pulls), "count": 0},
        "mu": max(shape.log2_ceil(leaves["push"]), shape.log2_ceil(leaves["pull"])),
        "pushes": pushes, "pulls": pulls,
        "widths": [len(t["columns"]) for t in tables],
        "committed": committed, "stacked": stacked, "placed_columns": placed_columns,
        "structure_words": sum(t["columns"].count("s") << tau[j] for j, t in enumerate(tables)),
        "keccak_out_words": sum(t["columns"].count("o") << tau[j] for j, t in enumerate(tables)),
        "structure_terms": sum(t.get("structure_terms", 0) << tau[j] for j, t in enumerate(tables)),
        "forms": [form_structure(t) for t in tables],
        "constraints": [len(t["constraints"]) for t in tables],
        "point_claims": sum(placed_columns) + (1 if segments > 1 else 0) + 1,
        "whir": shape.whir_config(P, stack_log, log_inv_rate),
    }


def grinding_bits(n):
    """Bits a verifier message of error `n/|E|` grinds: none up to 8, else `ceil(log2 n) - 3`."""
    return 0 if n <= 8 else shape.log2_ceil(n) - 3


def batch_grinding_bits(P, claims):
    """Bits the stacked opening's batching grinds: one more per doubling of the claims past 512."""
    return P["grind_bits"]["batch"] + max(0, shape.log2_ceil(claims) - 9)


def keccak_shape(P, s):
    """The Keccak reduction's blocks, written blocks and held blocks."""
    k = s["keccak_table"]
    blocks = 1 << (s["tau"][k] - 9)
    written = -(-s["rows"][k] // P["keccak_block"])
    return blocks, written, written + (1 if written < blocks else 0)


def scalars(model, s):
    """Scalars of the proof (a grind's nonce and a Merkle root's halves count), in transcript order."""
    P = model["params"]
    tau_k = s["tau"][s["keccak_table"]]
    parts = {"rate": 1, "commitment root and OOD": 2 + 1 + 1}
    gkr = sum((1 << step) * rounds + P["n_trees"] * (1 << step) for _, step, rounds in cost.gkr_layers(s["mu"]))
    parts["bus"] = (1 if s["mu"] > 3 else 0) + (P["n_trees"] - 1) + gkr
    n_powers = sum(s["constraints"]) + P["n_trees"]
    parts["table sumcheck"] = ((1 if grinding_bits(n_powers - 1) else 0)
                               + (P["table_sumcheck_coeffs"] - 1) * s["tau_max"] + sum(s["widths"]))
    segments, slot_bits = s["keccak_segments"], s["slot_bits"]
    point_len = tau_k - P["keccak_pack_bits"] + shape.log2_ceil(segments)
    layer = P["keccak_product_coeffs"] + 1 + 2 * point_len + 3 * P["keccak_position_rounds"] + 3
    outputs = (1 + 2 * slot_bits + 1) if segments > 1 else 0
    inputs = 2 * (P["keccak_pack_bits"] + slot_bits) + P["k_bits"]
    parts["Keccak GKR"] = outputs + P["keccak_depth"] * layer + inputs
    parts["ring switching"] = 1
    levels, residual = cost.whir_levels(P, s)
    whir = 0
    for lv in levels:
        whir += lv["fold"] * (4 + 1)
        whir += ((1 << residual) + lv["fold"] + 1 + 2 * residual) if lv["last"] else (2 + lv["fold"] + 1 + 1 + 1)
    parts["WHIR"] = whir
    return parts


def proof_bytes(model, s):
    """The expected proof size: 16 bytes a scalar, and the Merkle openings."""
    P = model["params"]
    return P["scalar_bytes"] * sum(scalars(model, s).values()) + cost.opening_bytes(P, s)


def counts(model, s):
    """The operation count of each step, as `cost.counts` gives a VM proof's: dict(id, stage, sub, formula, value,
    unit, key). The rows from the commitment on have `cost.counts`' ids, formulas and constants."""
    P = model["params"]
    tau = s["tau"]
    M, lanes, lane_words = s["stack_log"], s["lanes"], s["lane_words"]
    blocks, _, held = keccak_shape(P, s)
    levels, _ = cost.whir_levels(P, s)
    L0 = levels[0]
    segments, depth = s["keccak_segments"], P["keccak_depth"]
    C = []

    def add(row_id, stage, sub, formula, value, unit, key=None):
        C.append({"id": row_id, "stage": stage, "sub": sub, "formula": formula, "value": int(value), "unit": unit,
                  "key": key})

    # ---- witness ----
    add("witness.structure", "witness", "structure columns", "Σ_j structure_terms_j·2^tau_j", s["structure_terms"],
        "term values", "witness_terms")
    add("qkeccak", "witness", "q_keccak", "rounds_per_segment·middle_states·held_blocks",
        depth * (segments - 1) * held, "block·rounds", "qkeccak_block_rounds")

    # ---- commit ----
    add("commit.encode", "commit", "encode", "lanes·2^(stack_log−7+rate)·(stack_log−6)",
        lanes * (L0["domain"] // 2) * (M - P["initial_fold"]), "butterfly", "commit_bf")
    add("commit.leaf", "commit", "leaf hashes", "p·2^(stack_log−6+rate)", L0["leaf_perms"] * L0["domain"], "Keccak-f",
        "keccak_perms")
    add("commit.merkle", "commit", "Merkle inner nodes", "2^(stack_log−6+rate) − 1", L0["domain"] - 1, "Keccak-f",
        "keccak_perms")
    add("commit.ood", "commit", "OOD evaluation", "lanes·2^(stack_log−6)", lanes * lane_words, "K words", "ood_words")

    # ---- bus ----
    live = sum(s["leaves"][side] - s["ones"][side] for side in ("push", "pull", "count"))
    add("bus.leaves", "bus", "leaves", "non-identity leaves of the three trees", live, "leaves", "bus_leaves")
    add("bus.gkr", "bus", "GKR", "non-identity leaves of the three trees", live, "leaves", "gkr_leaves")

    # ---- table sumcheck ----
    join = sum((1 << (tau[j] - 1)) * (4 * lin + 5 * terms + 4 * groups)
               for j, (lin, groups, terms) in enumerate(s["forms"]) if tau[j] > 0)
    add("air.join", "table sumcheck", "join rounds", "Σ_j 2^(tau_j−1)·(4·lin_j + 5·gt_j + 4·G_j)", join, "E×K",
        "air_join")
    add("air.evals", "table sumcheck", "column evaluations", "Σ_j width_j·2^tau_j",
        sum(w << tau[j] for j, w in enumerate(s["widths"])), "K words", "air_eval_words")

    # ---- Keccak GKR ----
    tasks = segments * held
    table_len = segments * blocks * 2 * P["keccak_bits"]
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

    # ---- grinds: expected values ----
    g = P["grind_bits"]
    batch = batch_grinding_bits(P, 1 + s["point_claims"])
    add("grind.bus", "grind", "bus fingerprint", "2^(mu−3)", 1 << max(0, s["mu"] - 3), "Keccak-f (expected)",
        "grind_perms")
    add("grind.whir", "grind", "OOD, batch, queries", "levels·(2^15 + 2^17) + 2^batch_bits",
        len(levels) * ((1 << g["ood"]) + (1 << g["query"])) + (1 << batch), "Keccak-f (expected)", "grind_perms")
    return C


# The spans of `Prove circuit` that time each stage's rows.
STAGE_SPANS = {"witness": "Witness", "commit": "Commit", "bus": "Prove bus", "table sumcheck": "Prove constraints",
               "Keccak": "Keccak reduction", "open": "PCS open"}


def measured_stages(run):
    """Each stage's seconds in a traced run, and the whole of `Prove circuit`. A grind is timed where it happens."""
    prove = next(sp for sp in run["spans"] if sp["name"] == "Prove circuit")
    out = {stage: sum(sp["seconds"] for sp in run["spans"] if sp["path"] == f"{prove['path']}/{name}")
           for stage, name in STAGE_SPANS.items()}
    return out, prove["seconds"]


def report(model, d, s, calib=None, run=None):
    k = s["keccak_table"]
    lines = [f"1. Shape of the proof of `{d['name']}` at rate 2^-{s['log_inv_rate']}"]
    for j, name in enumerate(s["names"]):
        lin, groups, terms = s["forms"][j]
        lines.append(f"  {name:20s} rows {s['rows'][j]:>10,}  height 2^{s['tau'][j]:<2d}  "
                     f"columns {s['widths'][j]:>4d} (committed {s['committed'][j]:>3d})  "
                     f"push {s['pushes'][j]:>3d}  pull {s['pulls'][j]:>3d}  "
                     f"summand: {lin} linear, {groups} groups, {terms} products")
    lines.append(f"  stacked words placed = {s['placed']:,} = 2^{math.log2(s['placed']):.3f}, stack_log = "
                 f"{s['stack_log']}, {s['lanes']} lanes committed")
    lines.append(f"  bus: push leaves {s['leaves']['push']:,}, pull leaves {s['leaves']['pull']:,}, depth mu = "
                 f"{s['mu']}")
    lines.append(f"  Keccak calls {s['rows'][k]:,}, q_keccak 2^{s['log_qkeccak']}; stacked opening: "
                 f"{1 + s['point_claims']} claims")
    w = s["whir"]
    lines.append(f"  WHIR: folds {w['folds']}, rate exponents {w['log_inv_rates']}, queries {w['queries']}")
    parts = scalars(model, s)
    total = sum(parts.values())
    size = proof_bytes(model, s)
    lines.append(f"  scalars in the proof = {total:,} (" + ", ".join(f"{name} {n}" for name, n in parts.items()) + ")")
    lines.append(f"  expected proof size = {size:,.0f} bytes = {size / 1024:.1f} KiB")
    lines += ["", "2. Operation count of each step (time = operation count / calibration constant)"]
    rows = counts(model, s)
    constants = (calib or {}).get("constants", {})
    seconds = {c["id"]: c["value"] / constants[c["key"]] for c in rows if c["key"] in constants}
    total_s = sum(seconds.values())
    lines.append(f"  {'stage':14s} {'step':25s} {'count':>16s}  {'unit':19s} {'time':>9s} {'share':>6s}  formula")
    for c in rows:
        t = f"{seconds[c['id']] * 1e3:7.1f}ms" if c["id"] in seconds else ""
        share = f"{seconds[c['id']] / total_s:6.1%}" if c["id"] in seconds else ""
        lines.append(f"  {c['stage']:14s} {c['sub']:25s} {c['value']:>16,}  {c['unit']:19s} {t:>9s} {share:>6s}  "
                     f"{c['formula']}")
    if calib:
        stages = {}
        for c in rows:
            if c["id"] in seconds:
                # A grind is timed inside the stage that makes it.
                stage = {"grind.bus": "bus", "grind.whir": "open"}.get(c["id"], c["stage"])
                stages[stage] = stages.get(stage, 0.0) + seconds[c["id"]]
        missing = sorted({c["key"] for c in rows if c["key"] not in constants})
        measured, prove = measured_stages(run) if run else ({}, None)
        lines.append("")
        for stage, t in stages.items():
            tail = ""
            if stage in measured:
                tail = f"   measured {measured[stage] * 1e3:7.1f} ms, measured / predicted {measured[stage] / t:4.2f}"
            lines.append(f"  {stage:14s} predicted {t * 1e3:7.1f} ms{tail}")
        tail = f"   measured {prove * 1e3:7.1f} ms, measured / predicted {prove / total_s:4.2f}" if prove else ""
        lines.append(f"  {'Prove circuit':14s} predicted {total_s * 1e3:7.1f} ms{tail}")
        if missing:
            lines.append(f"  No constant for {', '.join(missing)}: those rows have no time.")
    return "\n".join(lines)


def checks(model, d, run):
    """Each (group, name, formula value, probe value, kind), as `verify.checks` gives a VM run's."""
    P = model["params"]
    out = []

    def events(site):
        return [c for c in run["counts"] if c["site"] == site]

    def one(site):
        found = events(site)
        return found[0] if len(found) == 1 else {}

    def eq(group, name, formula, probe, kind="exact"):
        out.append((group, name, formula, probe, kind))

    def fields(group, label, event, expected):
        for key, value in expected.items():
            eq(group, f"{label}.{key}", value, event.get(key))

    head = one("circuit")
    s = shapes(model, d, head.get("log_inv_rate", 1))
    tables = d["tables"]
    tau, rows, k = s["tau"], s["rows"], s["keccak_table"]
    M, lanes, lane_words = s["stack_log"], s["lanes"], s["lane_words"]
    tau_k = tau[k]

    # ---- layout ----
    fields("layout", "circuit", head, {
        "tables": len(tables), "keccak_table": k, "stack_log": M, "lanes": lanes, "committed_len": lanes * lane_words,
        "placed_words": s["placed"], "columns": sum(s["widths"]), "placed_columns": sum(s["placed_columns"]),
        "qkeccak_vars": s["log_qkeccak"], "structure_words": s["structure_words"],
        "keccak_out_words": s["keccak_out_words"]})
    table_events = {e.get("table"): e for e in events("circuit_table")}
    for j in range(len(tables)):
        fields("tables", f"table[{j}]", table_events.get(j, {}), {
            "tau": tau[j], "rows": rows[j], "columns": s["widths"][j], "committed": s["committed"][j],
            "placed_columns": s["placed_columns"][j], "push": s["pushes"][j], "pull": s["pulls"][j],
            "constraints": s["constraints"][j]})

    # ---- commitments: level 0, and the opening's later levels ----
    levels, residual = cost.whir_levels(P, s)
    commits, hashers, merkles = events("commit"), events("leaf_hasher"), events("merkle")
    for site, found in (("commit", commits), ("leaf_hasher", hashers), ("merkle", merkles)):
        eq("commit", f"{site} events = WHIR levels", len(levels), len(found))
    for lv in levels:
        i = lv["level"]
        expected = {"kind": "base" if i == 0 else "ext", "lanes": lv["row_words"], "log_domain": lv["log_domain"],
                    "domain": lv["domain"], "codeword_k_words": lv["row_words"] * lv["domain"],
                    "log_inv_rate": lv["log_inv_rate"]}
        if i == 0:
            expected.update({"lane_msg_len": lane_words, "msg_k_words": lanes * lane_words})
        else:
            expected.update({"lane_msg_len": 1 << (lv["n"] - lv["fold"]), "msg_e_elements": 1 << lv["n"]})
        fields("commit", f"commit[{i}]", commits[i] if i < len(commits) else {}, expected)
        fields("commit", f"leaf_hasher[{i}]", hashers[i] if i < len(hashers) else {},
               {"row_words": lv["row_words"], "image_bytes": lv["image_bytes"]})
        fields("commit", f"merkle[{i}]", merkles[i] if i < len(merkles) else {},
               {"leaves": lv["domain"], "inner_nodes": lv["domain"] - 1, "levels": lv["log_domain"] + 1})

    # ---- bus ----
    mu = s["mu"]
    sides = {e.get("side"): e for e in events("bus_side")}
    trees = {e.get("side"): e for e in events("gkr_tree")}
    for side in ("push", "pull", "count"):
        n = s["leaves"][side]
        fields("bus", f"bus_side[{side}]", sides.get(side, {}), {
            "blocks": s["blocks"][side], "leaves": n, "depth": shape.log2_ceil(n), "gkr_depth": mu,
            "ones_leaves": s["ones"][side]})
        fields("bus", f"gkr_tree[{side}]", trees.get(side, {}),
               {"mu": mu, "level_lens": [-(-n // 4 ** j) for j in range(mu // 2 + 1)]})
    layers = cost.gkr_layers(mu)
    layer_events = events("gkr_layer")
    eq("bus", "GKR layers", len(layers), len(layer_events))
    for (level, step, rounds), event in zip(layers, layer_events):
        fields("bus", f"gkr_layer[{level}]", event, {
            "level": level, "step": step, "rounds": rounds,
            "lens": [2 if step == 1 else -(-s["leaves"][side] // 4 ** level) for side in ("push", "pull", "count")]})
    eq("bus", "grind bits = mu − 3", max(0, mu - 3),
       next((sp["fields"].get("bits") for sp in run["spans"] if sp["name"] == "Bus grind"), None))
    fields("bus", "bus_decompose", one("bus_decompose"), {"column_evals": 0, "point_lens": []})

    # ---- table sumcheck ----
    n_constraints = sum(s["constraints"])
    fields("table sumcheck", "air_powers", one("air_powers"), {
        "powers": n_constraints + P["n_trees"], "constraint_powers": n_constraints, "bus_powers": P["n_trees"]})
    fields("table sumcheck", "air", one("air"), {
        "rounds": s["tau_max"], "tables": len(tables), "taus": tau, "eq_len": 1 << max(0, s["tau_max"] - 1)})
    joins = {e.get("table"): e for e in events("air_join")}
    evals = {e.get("table"): e for e in events("air_evals")}
    for j in range(len(tables)):
        lin, groups, terms = s["forms"][j]
        width = 1 + 2 * groups
        if tau[j] > 0:
            fields("table sumcheck", f"air_join[{j}]", joins.get(j, {}), {
                "round": s["tau_max"] - tau[j], "var": tau[j] - 1, "tau": tau[j], "columns": s["widths"][j],
                "lin_terms": lin, "groups": groups, "group_terms": terms, "state_width": width,
                "state_vectors": width * max(1, (1 << (tau[j] - 1)) // 8)})
        else:
            # A table of one row has no variable to bind, so it never joins.
            eq("table sumcheck", f"air_join[{j}] is absent", None, joins.get(j))
        fields("table sumcheck", f"air_evals[{j}]", evals.get(j, {}), {
            "eq_vars": tau[j], "columns": s["widths"][j], "column_len": 1 << tau[j], "evals": s["widths"][j]})

    # ---- Keccak GKR ----
    blocks, written, held = keccak_shape(P, s)
    segments, slot_bits = s["keccak_segments"], s["slot_bits"]
    point_len = tau_k - P["keccak_pack_bits"] + shape.log2_ceil(segments)
    table_len = segments * blocks * 2 * P["keccak_bits"]
    fields("Keccak", "keccak_reduction", one("keccak_reduction"), {
        "steps": rows[k], "q_keccak_len": 1 << s["log_qkeccak"]})
    fields("Keccak", "keccak", one("keccak"), {
        "log_steps": tau_k, "segments": segments, "layers": P["keccak_depth"], "slot_log": slot_bits,
        "blocks": blocks, "written_blocks": written, "held_blocks": held, "committed_len": 1 << s["log_qkeccak"]})
    for site in ("keccak_layer", "keccak_tables", "keccak_tail", "keccak_positions"):
        eq("Keccak", f"{site} events = layers", P["keccak_depth"], len(events(site)))
    for step, event in enumerate(events("keccak_layer")):
        fields("Keccak", f"keccak_layer[{step}]", event, {
            "step": step, "segments": segments, "block_tasks": segments * held,
            "product_coeffs": P["keccak_product_coeffs"], "point_len": point_len,
            "skip_rounds": P["keccak_skip_rounds"]})
    for step, event in enumerate(events("keccak_tables")):
        fields("Keccak", f"keccak_tables[{step}]", event, {
            "table_len": table_len, "row_pairs": segments * blocks, "blocks": blocks, "written_blocks": written,
            "segments": segments})
    for step, event in enumerate(events("keccak_tail")):
        fields("Keccak", f"keccak_tail[{step}]", event, {
            "rounds": point_len - P["keccak_skip_rounds"], "table_len": table_len})
    for step, event in enumerate(events("keccak_positions")):
        fields("Keccak", f"keccak_positions[{step}]", event, {
            "rounds": P["keccak_position_rounds"], "table_len": 1 << P["keccak_position_rounds"], "tables": 4})
    pack = 1 << P["keccak_pack_bits"]
    fields("Keccak", "keccak_open_outputs", one("keccak_open_outputs"), {
        "rounds": slot_bits, "table_len": 1 << slot_bits})
    fields("Keccak", "keccak_open_inputs", one("keccak_open_inputs"), {
        "folded_len": pack * P["k_bits"] << slot_bits, "instance_rounds": P["keccak_pack_bits"],
        "instance_len": pack, "slot_rounds": slot_bits, "slot_len": P["k_bits"] << slot_bits,
        "slices": P["k_bits"]})

    # ---- opening: ring switching and WHIR ----
    point_claims = s["point_claims"]
    fields("open", "stack_open", one("stack_open"), {
        "claims": 1 + point_claims, "ring_claims": 1, "point_claims": point_claims, "log_n": M,
        "log_inv_rate": s["log_inv_rate"], "stack_len": lanes * lane_words, "qkeccak_vars": s["log_qkeccak"]})
    terms = point_claims + P["ring_terms"]
    fields("open", "basis", one("basis"), {
        "claims": point_claims, "rings": 1, "terms": terms, "lanes": 1 << P["initial_fold"],
        "a_len": terms << P["initial_fold"], "lane_blocks": 1 << (M - 2 * P["initial_fold"])})
    w = s["whir"]
    fields("open", "whir", one("whir"), {
        "levels": len(levels), "folds": w["folds"], "queries": w["queries"], "log_inv_rates": w["log_inv_rates"]})
    level_events = events("whir_level")
    eq("open", "whir_level events = WHIR levels", len(levels), len(level_events))
    for lv, event in zip(levels, level_events):
        expected = {"level": lv["level"], "folds": lv["fold"], "log_inv_rate": lv["log_inv_rate"],
                    "mu": lv["after"], "domain": lv["domain"], "row_words": lv["row_words"], "queries": lv["queries"]}
        expected["final_coeffs" if lv["last"] else "high_coeffs"] = (
            (1 << residual) + lv["fold"] if lv["last"] else lv["fold"])
        fields("open", f"whir_level[{lv['level']}]", event, expected)
    fields("open", "whir_tail", one("whir_tail"), {"level": len(levels) - 1, "rounds": residual})

    # ---- grinds: where they are, how many and of how many bits are fixed; the work of each is random ----
    g = P["grind_bits"]
    n_folds = sum(lv["fold"] for lv in levels)
    expected_grinds = {("commit_ood", g["ood"]): 1, ("stack_batch", batch_grinding_bits(P, 1 + point_claims)): 1,
                       ("whir_fold", g["fold"]): n_folds, ("whir_ood", g["ood"]): len(levels) - 1,
                       ("whir_query", g["query"]): len(levels), ("keccak_s", 3): P["keccak_depth"]}
    seen = {}
    for sp in run["spans"]:
        if sp["name"] == "Grind":
            key = (sp["fields"].get("site"), sp["fields"].get("bits"))
            seen[key] = seen.get(key, 0) + 1
    for key in sorted(set(expected_grinds) | set(seen), key=str):
        eq("grind", f"{key[0]} ({key[1]} bits): count", expected_grinds.get(key, 0), seen.get(key, 0))

    # ---- proof ----
    proof = one("proof")
    n_scalars = sum(scalars(model, s).values())
    eq("proof", "scalars", n_scalars, proof.get("scalars"))
    eq("proof", "bytes = 16·scalars + Merkle bytes",
       P["scalar_bytes"] * n_scalars + (proof.get("merkle_bytes") or 0), proof.get("bytes"))
    eq("proof", "Merkle opening bytes", round(cost.opening_bytes(P, s)), proof.get("merkle_bytes"), "expected")
    return out


def witness_calibration(model, d, run, calib, device):
    """The constant of the witness's structure columns from one traced run: term values per second of the `Witness`
    span, less `q_keccak`'s share at the VM's constant."""
    s = shapes(model, d, next(c["log_inv_rate"] for c in run["counts"] if c["site"] == "circuit"))
    rows = {c["id"]: c["value"] for c in counts(model, s)}
    measured, _ = measured_stages(run)
    seconds = measured["witness"] - rows["qkeccak"] / calib["constants"]["qkeccak_block_rounds"]
    return {
        "about": "The constants of a leanCircuit proof's own steps. The steps it shares with the VM take the VM's "
                 "constants of the same device.",
        "provenance": {"prover": "stable", "device": device, "reference": d["name"],
                       "log_inv_rate": s["log_inv_rate"], "reference_runs": 1},
        "constants": {"witness_terms": rows["witness.structure"] / seconds},
    }


def verify(model, d, run, show_all):
    """Print the comparison of the formulas with the probes of a traced run. Returns the entries that differ."""
    import verify as vm_verify
    results = checks(model, d, run)
    groups, failed = {}, 0
    for group, name, formula, probe, kind in results:
        ok = vm_verify.passed(formula, probe, kind) or (formula is None and probe is None)
        total = groups.setdefault(group, [0, 0])
        total[0] += ok
        total[1] += 1
        failed += not ok
        if show_all or not ok:
            print(f"  {'PASS' if ok else 'FAIL':8s} [{group}] {name} ({kind})  formula {formula}  probe {probe}")
    for group, (ok, total) in groups.items():
        print(f"{group:14s} {ok:4d} / {total:<4d} {'PASS' if ok == total else 'FAIL'}")
    print(f"total {len(results) - failed} / {len(results)}  " + ("all pass" if not failed else f"{failed} differ"))
    return failed


def main():
    ap = argparse.ArgumentParser(description="leanCircuit: the shape, the operation counts and the checks of a proof")
    ap.add_argument("--circuit", required=True,
                    help="the circuit's structure, from `leanvm-bench circuit --describe`")
    ap.add_argument("--log-inv-rate", type=int, help="the rate's exponent; a traced run gives its own")
    ap.add_argument("--model", default=shape.DEFAULT_MODEL)
    ap.add_argument("--calib", action="append", default=[],
                    help="a calibration file; repeat it to add the constants of a second one")
    ap.add_argument("--log", help="a traced run of the measurement copy: check the formulas against its probes")
    ap.add_argument("--all", action="store_true", help="with --log, list every entry and not only those that differ")
    ap.add_argument("--calibrate-witness", metavar="DEVICE",
                    help="with --log and --calib, print the circuit's own calibration file for this device")
    args = ap.parse_args()
    model = shape.load_model(args.model)
    d = load(args.circuit)
    run = None
    if args.log:
        with open(args.log, encoding="utf-8") as f:
            run = extract.parse(f.read())
    calib = None
    for path in args.calib:
        with open(path, encoding="utf-8") as f:
            more = json.load(f)
        calib = calib or {"constants": {}}
        calib["constants"].update(more["constants"])
    if args.calibrate_witness:
        if not (run and calib):
            raise SystemExit("--calibrate-witness needs --log and --calib")
        print(json.dumps(witness_calibration(model, d, run, calib, args.calibrate_witness), indent=1))
        return 0
    rate = args.log_inv_rate
    if rate is None and run:
        rate = next((c["log_inv_rate"] for c in run["counts"] if c["site"] == "circuit"), None)
    if rate is None:
        raise SystemExit("--log-inv-rate is needed without a traced run")
    print(report(model, d, shapes(model, d, rate), calib, run))
    if run:
        print()
        print("3. The formulas against the probes")
        return 1 if verify(model, d, run, args.all) else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
