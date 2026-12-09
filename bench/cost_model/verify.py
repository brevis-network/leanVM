#!/usr/bin/env python3
"""Check layer: the sizes the formulas give against the sizes the probes in the prover report, integer for integer.

The input is only the four values of the `stats` probe in a run.json: the rows of each table, the memory cells, the
bytecode length and `log_inv_rate`. `shape.py` and `cost.py` derive everything else from them, and `verify.py`
compares each derived value with another probe of the same run. If one entry fails, the exit status is nonzero.

Two kinds of entry:
  exact     a value that the protocol fixes: the two integers must be equal.
  expected  a value that depends on randomness (the bytes of the Merkle openings): it must be within the tolerance.

Usage:
    verify.py --run run.json          # list the group totals and the entries that fail
    verify.py --run run.json --all    # list every entry
"""
import argparse
import json
import sys

import cost
import shape

EXPECT_TOLERANCE = 0.02  # the relative tolerance of an `expected` entry


def ceil_div(a, b):
    return -(-a // b)


def checks(model, run):
    """The entries, as (group, name, formula value, probe value, kind). The probe value of a missing probe is None."""
    P, tables = model["params"], model["tables"]
    s = shape.shapes(model, cost.run_input(run))
    names = [t["name"] for t in tables]
    tau, rows = s["tau"], s["rows"]
    tau_k, M, lanes = tau["KECCAK"], s["stack_log"], s["lanes"]
    lane_words = 1 << (M - P["initial_fold"])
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

    # ---- input and layout ----
    stats, layout = one("stats"), one("layout")
    eq("layout", "cycles = Σ rows", s["cycles"], stats.get("cycles"))
    eq("layout", "placed = stats.total_committed", s["placed"], stats.get("total_committed"))
    fields("layout", "layout", layout, {
        "log_memory": s["log_memory"], "log_bytecode": s["log_bytecode"], "taus": [tau[n] for n in names],
        "shared_logs": [s["log_memory"]] * 3 + [s["log_bytecode"], s["log_qkeccak"]],
        "stack_log": M, "lanes": lanes, "committed_len": lanes * lane_words, "placed_words": s["placed"],
        "columns": sum(t["width"] for t in tables) + 5, "placed_columns": sum(t["stacked"] for t in tables) + 5})

    # ---- static tables: the shape of the six tables in the model file ----
    table_events = {e.get("name"): e for e in events("table")}
    eq("static tables", "number of tables", len(tables), len(table_events))
    for t in tables:
        fields("static tables", t["name"], table_events.get(t["name"], {}), {
            "tau": tau[t["name"]], "rows": rows[t["name"]], "columns": t["width"], "placed_columns": t["stacked"],
            "count_columns": t["count_cols"], "push": t["flushes"], "pull": t["flushes"],
            "constraints": t["constraints"]})

    # ---- commitments: level 0, then the later levels, which the opening commits ----
    levels, residual = cost.whir_levels(P, s)
    commits, hashers, merkles = events("commit"), events("leaf_hasher"), events("merkle")
    for site, found in (("commit", commits), ("leaf_hasher", hashers), ("merkle", merkles)):
        eq("commit", f"{site} events = WHIR levels", len(levels), len(found))
    for lv in levels:
        i = lv["level"]
        commit = commits[i] if i < len(commits) else {}
        expected = {"kind": "base" if i == 0 else "ext", "lanes": lv["row_words"], "log_domain": lv["log_domain"],
                    "domain": lv["domain"], "codeword_k_words": lv["row_words"] * lv["domain"],
                    "log_inv_rate": lv["log_inv_rate"]}
        if i == 0:
            expected.update({"lane_msg_len": lane_words, "msg_k_words": lanes * lane_words})
        else:
            expected.update({"lane_msg_len": 1 << (lv["n"] - lv["fold"]), "msg_e_elements": 1 << lv["n"]})
        fields("commit", f"commit[{i}]", commit, expected)
        fields("commit", f"leaf_hasher[{i}]", hashers[i] if i < len(hashers) else {},
               {"row_words": lv["row_words"], "image_bytes": lv["image_bytes"]})
        fields("commit", f"merkle[{i}]", merkles[i] if i < len(merkles) else {},
               {"leaves": lv["domain"], "inner_nodes": lv["domain"] - 1, "levels": lv["log_domain"] + 1})

    # ---- bus ----
    mu = s["mu"]
    ones = {"push": sum(t["flushes"] * ((1 << tau[t["name"]]) - rows[t["name"]]) for t in tables),
            "count": sum(t["count_cols"] * ((1 << tau[t["name"]]) - rows[t["name"]]) for t in tables)}
    ones["pull"] = ones["push"]
    leaves = {"push": s["push_leaves"], "pull": s["push_leaves"], "count": s["count_leaves"]}
    n_blocks = {"push": 3 + sum(t["flushes"] for t in tables), "count": sum(t["count_cols"] for t in tables)}
    n_blocks["pull"] = n_blocks["push"]
    sides = {e.get("side"): e for e in events("bus_side")}
    trees = {e.get("side"): e for e in events("gkr_tree")}
    for side in ("push", "pull", "count"):
        # `depth` is this side's own depth. The GKR runs the three trees together, at the push side's depth mu.
        fields("bus", f"bus_side[{side}]", sides.get(side, {}), {
            "blocks": n_blocks[side], "leaves": leaves[side], "depth": shape.log2_ceil(leaves[side]),
            "gkr_depth": mu, "ones_leaves": ones[side]})
        # Each level up divides the length by 4. When mu is odd, 2 nodes are left at the top, and one binary layer
        # merges them into the root.
        lens = [ceil_div(leaves[side], 4 ** k) for k in range(mu // 2 + 1)]
        fields("bus", f"gkr_tree[{side}]", trees.get(side, {}), {"mu": mu, "level_lens": lens})
    layers = cost.gkr_layers(mu)
    layer_events = events("gkr_layer")
    eq("bus", "GKR layers", len(layers), len(layer_events))
    for (level, step, rounds), event in zip(layers, layer_events):
        fields("bus", f"gkr_layer[{level}]", event, {
            "level": level, "step": step, "rounds": rounds,
            "lens": [2 if step == 1 else ceil_div(leaves[side], 4 ** level)
                     for side in ("push", "pull", "count")]})
    eq("bus", "grind bits = mu − 3", max(0, mu - 3),
       next((sp["fields"].get("bits") for sp in run["spans"] if sp["name"] == "Bus grind"), None))
    fields("bus", "bus_decompose", one("bus_decompose"), {
        "column_evals": 4, "point_lens": [s["log_memory"]] * 3 + [s["log_bytecode"]]})
    fields("bus", "bytecode_share", one("bytecode_share"), {
        "public_columns": P["bytecode_public_columns"], "column_len": 1 << s["log_bytecode"],
        "eq_vars": s["log_bytecode"], "table_len": 1 << P["bus_bits"], "rounds": P["bus_bits"]})

    # ---- table sumcheck ----
    n_constraints = sum(t["constraints"] for t in tables)
    fields("table sumcheck", "air_powers", one("air_powers"), {
        "powers": n_constraints + P["n_trees"], "constraint_powers": n_constraints, "bus_powers": P["n_trees"]})
    fields("table sumcheck", "air", one("air"), {
        "rounds": s["tau_max"], "tables": len(tables), "taus": [tau[n] for n in names],
        "eq_len": 1 << (s["tau_max"] - 1)})
    joins = {e.get("table"): e for e in events("air_join")}
    evals = {e.get("table"): e for e in events("air_evals")}
    for j, t in enumerate(tables):
        k = tau[t["name"]]
        width = 1 + 2 * t["groups"]
        fields("table sumcheck", f"air_join[{t['name']}]", joins.get(j, {}), {
            "round": s["tau_max"] - k, "var": k - 1, "tau": k, "columns": t["width"], "lin_terms": t["lin_terms"],
            "groups": t["groups"], "group_terms": t["group_terms"], "state_width": width,
            "state_vectors": width * (1 << (k - 1)) // 8})
        fields("table sumcheck", f"air_evals[{t['name']}]", evals.get(j, {}), {
            "eq_vars": k, "columns": t["width"], "column_len": 1 << k, "evals": t["width"]})

    # ---- Keccak GKR ----
    blocks, written, held = cost.keccak_shape(P, s)
    segments = s["keccak_segments"]
    slot_bits = s["log_qkeccak"] - tau_k
    point_len = tau_k - P["keccak_pack_bits"] + shape.log2_ceil(segments)
    table_len = segments * blocks * 2 * P["keccak_bits"]
    fields("Keccak", "keccak_reduction", one("keccak_reduction"), {
        "steps": rows["KECCAK"], "q_keccak_len": 1 << s["log_qkeccak"]})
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
    point_claims = 4 + sum(t["width"] - t.get("virtual", 0) for t in tables) + 2 + 1 + 1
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
                    "mu": lv["after"], "domain": lv["domain"], "row_words": lv["row_words"],
                    "queries": lv["queries"]}
        expected["final_coeffs" if lv["last"] else "high_coeffs"] = (
            (1 << residual) + lv["fold"] if lv["last"] else lv["fold"])
        fields("open", f"whir_level[{lv['level']}]", event, expected)
    fields("open", "whir_tail", one("whir_tail"), {"level": len(levels) - 1, "rounds": residual})

    # ---- grind: the sites, the number of grinds and their bits are fixed. The work to find a nonce is random. ----
    g = P["grind_bits"]
    n_folds = sum(lv["fold"] for lv in levels)
    expected_grinds = {("commit_ood", g["ood"]): 1, ("stack_batch", g["batch"]): 1,
                       ("whir_fold", g["fold"]): n_folds, ("whir_ood", g["ood"]): len(levels) - 1,
                       ("whir_query", g["query"]): len(levels), ("keccak_s", 3): P["keccak_depth"]}
    seen = {}
    for sp in run["spans"]:
        if sp["name"] == "Grind":
            key = (sp["fields"].get("site"), sp["fields"].get("bits"))
            seen[key] = seen.get(key, 0) + 1
    for key in sorted(set(expected_grinds) | set(seen), key=str):
        eq("grind", f"number of {key[0]} grinds ({key[1]} bits)", expected_grinds.get(key, 0), seen.get(key, 0))

    # ---- proof ----
    proof = one("proof")
    n_scalars = sum(cost.scalars(model, s).values())
    eq("proof", "scalars", n_scalars, proof.get("scalars"))
    eq("proof", "bytes = 16·scalars + Merkle bytes",
       P["scalar_bytes"] * n_scalars + (proof.get("merkle_bytes") or 0), proof.get("bytes"))
    eq("proof", "Merkle opening bytes", round(cost.opening_bytes(P, s)), proof.get("merkle_bytes"), "expected")
    return out


def passed(formula, probe, kind):
    if probe is None:
        return False
    if kind == "expected":
        return abs(formula - probe) <= EXPECT_TOLERANCE * max(abs(formula), 1)
    return formula == probe


def main():
    ap = argparse.ArgumentParser(description="formulas against probes, integer for integer")
    ap.add_argument("--run", required=True, help="a run.json written by extract.py from a stable run with the probes")
    ap.add_argument("--model", default=shape.DEFAULT_MODEL)
    ap.add_argument("--all", action="store_true", help="list every entry, not only those that fail")
    args = ap.parse_args()
    model = shape.load_model(args.model)
    with open(args.run, encoding="utf-8") as f:
        run = json.load(f)
    results = checks(model, run)
    groups, failed = {}, 0
    for group, name, formula, probe, kind in results:
        ok = passed(formula, probe, kind)
        total = groups.setdefault(group, [0, 0])
        total[0] += ok
        total[1] += 1
        failed += not ok
        if args.all or not ok:
            mark = "PASS" if ok else ("NO PROBE" if probe is None else "FAIL")
            print(f"  {mark:8s} [{group}] {name} ({kind})  formula {formula}  probe {probe}")
    for group, (ok, total) in groups.items():
        print(f"{group:14s} {ok:4d} / {total:<4d} {'PASS' if ok == total else 'FAIL'}")
    print(f"total {len(results) - failed} / {len(results)}  " + ("all pass" if not failed else f"{failed} fail"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
