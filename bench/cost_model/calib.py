#!/usr/bin/env python3
"""Calibration layer: from timed runs to the calibration constants, written as one JSON file with its provenance.

A constant is the median, over several runs of the reference workload, of operation count / seconds. Its unit is
operations per second. The operation count comes from the formulas of `cost.py`, whose input is each run's `stats`
probe, and the seconds come from the span tree of the same run. `GROUPS` says, for each prover, which span measures
which rows: the span trees of the two provers differ.

Two exceptions:
  pooled  The grinds. One input always gives the same nonce, so repeated runs give one sample. The constant pools
          every configuration: the sum of their expected permutations / the sum of their grind seconds.
  tied    The commitments of the experimental prover. Its spans do not separate the encoding from the hashing, so
          they cannot give two constants. These constants keep the ratios they have in the stable calibration file,
          and only their common factor is calibrated. Calibrate stable first, then experimental.

The file also gives:
  spread       (max − min) / median of a constant over the runs of the reference workload.
  coverage     the sum of the rows' predicted times / the measured time of Prove.
  portability  on every other workload, measured / predicted for each constant and for the whole Prove.

Usage:
    calib.py --prover stable --device m3pro                    # writes calib/m3pro-stable.json, prints the report
    calib.py --prover experimental --device m3pro --reference xmss1400-r2
"""
import argparse
import datetime
import glob
import json
import os
import platform
import statistics
import subprocess

import cost
import extract
import shape

HERE = os.path.dirname(os.path.abspath(__file__))

# A group is a dict:
#   key     the constant that the group calibrates.
#   spans   the selectors of the spans that measure the group, each a (path below Prove, filter). `all` sums every
#           span at the path. `self` takes the span less its direct children. `level0` and `level_ge1` filter on the
#           span's `level` field.
#   rows    the rows of cost.py that these spans measure.
#   minus   the rows to subtract from the span time first, at constants calibrated earlier. The `NTT` span holds both
#           the encoding and the leaf hashes: the leaf hashes are subtracted at the Keccak-f constant that the
#           `Merkle` span gives, and the rest is the encoding. The order of the groups therefore matters.
#   pooled  when true, the constant pools every configuration (see the module docstring).
#   tied    in place of `key`: these constants keep the ratios they have in the stable calibration file (see the
#           module docstring).
def group(key, spans, rows, minus=(), pooled=False):
    return {"key": key, "spans": spans, "rows": list(rows), "minus": list(minus), "pooled": pooled}


COMMON = [
    group("exec_steps", [("Execute program", "all")], ["exec"]),
    group("fill_words", [("Build witness/Fill columns", "all")], ["fill"]),
    group("qkeccak_block_rounds", [("Build witness/Build q_keccak", "all")], ["qkeccak"]),
]
BUS = {
    "stable": [group("bus_leaves", [("Prove bus/Bus leaves", "all")], ["bus.leaves"]),
               group("gkr_leaves", [("Prove bus/Bus GKR", "all")], ["bus.gkr"])],
    "experimental": [group("bus_leaves_all", [("Prove bus/Bus leaves", "all")], ["bus.leaves.all"]),
                     group("gkr_leaves_all", [("Prove bus/Bus GKR", "all")], ["bus.gkr.all"])],
}
SHARED_TAIL = [
    group("ood_words", [("Commit/OOD", "all")], ["commit.ood"]),
    group("decompose_words", [("Prove bus/Bus decompose", "all")], ["bus.decompose"]),
    group("air_join", [("Prove constraints", "self")], ["air.join"]),
    group("air_eval_words", [("Prove constraints/Constraint evals", "all")], ["air.evals"]),
    group("keccak_witness", [("Keccak reduction/Witness", "all")], ["keccak.witness"]),
    group("keccak_outputs", [("Keccak reduction/Outputs", "all")], ["keccak.outputs"]),
    group("keccak_product", [("Keccak reduction/Layer/Product", "all")], ["keccak.product"]),
    group("keccak_skip", [("Keccak reduction/Layer/Skip", "all")], ["keccak.skip"]),
    group("keccak_tables", [("Keccak reduction/Layer/Tables", "all")], ["keccak.tables"]),
    group("keccak_tail", [("Keccak reduction/Layer/Tail", "all")], ["keccak.tail"]),
    group("keccak_openings", [("Keccak reduction/Openings", "all")], ["keccak.openings"]),
    group("project_words", [("PCS open/Fold round/Project", "all")], ["open.project"]),
    group("induce_words", [("PCS open/Induce", "all")], ["open.induce"]),
    group("dense_fold", [("PCS open/Fold round", "level_ge1")], ["open.dense"]),
]
GROUPS = {
    "stable": COMMON + [
        group("keccak_perms", [("Commit/Merkle", "all"), ("PCS open/Commit/Merkle", "all")],
              ["commit.merkle", "open.merkle"]),
        group("commit_bf", [("Commit/NTT", "all")], ["commit.encode"], minus=["commit.leaf"]),
        group("open_commit_bf", [("PCS open/Commit/NTT", "all")], ["open.encode"], minus=["open.leaf"]),
    ] + BUS["stable"] + SHARED_TAIL + [
        group("keccak_positions", [("Keccak reduction/Layer/Positions", "all")], ["keccak.positions"]),
        group("lanes_mults", [("PCS open/Fold round/Lanes", "all")], ["open.lanes"]),
        group("grind_perms", [("Prove bus/Bus grind", "all"), ("Commit/Grind", "all"), ("PCS open/Grind", "all"),
                              ("PCS open/Final level/Grind", "all")], ["grind.bus", "grind.whir"], pooled=True),
    ],
    # Where the experimental prover differs from the stable prover:
    #   The commitment's Merkle time is merged into NTT and is not separate: the three constants are tied.
    #   It folds the lanes with another algorithm, under one span `PCS open/Lanes`. The constant here is an
    #   equivalent throughput, on the stable prover's count.
    #   On ARM it does not skip the bus's identity leaves: the leaves step and the GKR step count every leaf.
    #   Only the bus grind has a span of its own. The other grinds fall in the self time of their parent spans.
    #   The position sumcheck of a Keccak layer has no span of its own and is not calibrated.
    "experimental": COMMON + [
        {"tied": ["commit_bf", "open_commit_bf", "keccak_perms"],
         "spans": [("Commit/NTT", "all"), ("Commit/Merkle", "all"), ("PCS open/Commit", "all")],
         "rows": ["commit.encode", "commit.leaf", "commit.merkle", "open.encode", "open.leaf", "open.merkle"],
         "minus": [], "pooled": False},
    ] + BUS["experimental"] + SHARED_TAIL + [
        group("lanes_mults", [("PCS open/Lanes", "all")], ["open.lanes"]),
        group("grind_perms", [("Prove bus/Bus grind", "all")], ["grind.bus"], pooled=True),
    ],
}


def span_seconds(run, root, path, mode):
    full = f"{root}/{path}"
    spans = [s for s in run["spans"] if s["path"] == full]
    if mode == "level0":
        spans = [s for s in spans if s["fields"].get("level") == 0]
    elif mode == "level_ge1":
        spans = [s for s in spans if s["fields"].get("level", 0) >= 1]
    total = sum(s["seconds"] for s in spans)
    if mode == "self" and spans:
        total -= sum(s["seconds"] for s in run["spans"]
                     if s["path"].startswith(full + "/") and s["depth"] == spans[0]["depth"] + 1)
    return total


def load_runs(runs_dir, prover):
    """The runs of a prover, as {configuration tag: [run, ...]}.

    Each run gains the path and the seconds of its Prove span, and the rows that the formulas give for it.
    """
    model = shape.load_model()
    out = {}
    for path in sorted(glob.glob(os.path.join(runs_dir, f"{prover}-*.json"))):
        tag = os.path.basename(path)[len(prover) + 1:].rsplit("-", 1)[0]
        with open(path, encoding="utf-8") as f:
            run = json.load(f)
        prove = extract.prove_span(run)
        if not prove:
            continue
        s = shape.shapes(model, cost.run_input(run))
        run["_root"], run["_prove"] = prove["path"], prove["seconds"]
        run["_rows"] = {c["id"]: c for c in cost.counts(model, s)}
        run["_file"] = os.path.basename(path)
        out.setdefault(tag, []).append(run)
    return out


def group_time(run, selectors):
    return sum(span_seconds(run, run["_root"], path, mode) for path, mode in selectors)


def group_sample(run, g, constants, weights=None):
    """The (operation count, seconds) of a group in one run.

    `weights` converts the counts of a tied group to one unit.
    """
    seconds = group_time(run, g["spans"])
    for row_id in g["minus"]:
        row = run["_rows"][row_id]
        seconds -= row["value"] / constants[row["key"]]
    if weights:
        return sum(run["_rows"][r]["value"] / weights[run["_rows"][r]["key"]] for r in g["rows"]), seconds
    return sum(run["_rows"][r]["value"] for r in g["rows"]), seconds


def calibrate(all_runs, reference, groups, tie=None):
    """Calibrates every constant. Returns (constants, detail).

    `reference` holds the runs of the reference workload. A pooled group uses `all_runs`.
    """
    constants, detail = {}, {}
    for g in groups:
        unit = reference[0]["_rows"][g["rows"][0]]["unit"]
        info = {"spans": [f"{path} ({mode})" for path, mode in g["spans"]], "rows": g["rows"],
                "minus_rows": g["minus"]}
        if "tied" in g:
            if not tie:
                raise SystemExit("this prover has tied constants and needs the stable calibration file of the same "
                                 "device: calibrate stable first")
            weights = {k: tie[k] for k in g["tied"]}
            factors = [c / sec for c, sec in (group_sample(r, g, constants, weights) for r in reference) if sec > 0]
            factor = statistics.median(factors)
            for k in g["tied"]:
                constants[k] = factor * weights[k]
            detail[g["tied"][0]] = {"per_second": constants[g["tied"][0]], "unit": unit, "samples": len(factors),
                                    "spread": (max(factors) - min(factors)) / factor, "tied": g["tied"],
                                    "factor_over_stable": factor,
                                    "reference_ms": 1e3 * group_sample(reference[0], g, constants, constants)[0],
                                    **info}
            continue
        key = g["key"]
        if g["pooled"]:
            count = seconds = 0.0
            per_config = []
            for runs in all_runs.values():
                samples = [group_sample(r, g, constants) for r in runs]
                c, sec = statistics.median(x[0] for x in samples), statistics.median(x[1] for x in samples)
                if sec > 0:
                    count, seconds = count + c, seconds + sec
                    per_config.append(c / sec)
            if not seconds:
                continue
            constants[key] = count / seconds
            detail[key] = {"per_second": constants[key], "unit": unit, "samples": len(per_config), "spread": None,
                           "pooled_over_configs": len(per_config),
                           # the range, over the configurations, of measured / predicted time
                           "config_range": [constants[key] / max(per_config), constants[key] / min(per_config)],
                           "reference_ms": 1e3 * group_sample(reference[0], g, constants)[0] / constants[key], **info}
            continue
        rates = [c / sec for c, sec in (group_sample(r, g, constants) for r in reference) if sec > 0]
        if not rates:
            continue
        constants[key] = statistics.median(rates)
        detail[key] = {"per_second": constants[key], "unit": unit, "samples": len(rates),
                       "spread": (max(rates) - min(rates)) / constants[key],
                       "reference_ms": 1e3 * group_sample(reference[0], g, constants)[0] / constants[key], **info}
    return constants, detail


def predict(run, constants):
    """The sum of the rows' predicted seconds."""
    return sum(row["value"] / constants[row["key"]] for row in run["_rows"].values()
               if row["key"] in constants)


def portability(all_runs, groups, constants):
    """The portability of the constants to each configuration.

    For each configuration it gives measured / predicted of each group (the median over its runs), then the measured
    Prove, the predicted Prove and their ratio.
    """
    out = {}
    for tag, runs in all_runs.items():
        ratios = {}
        for g in groups:
            key = g["tied"][0] if "tied" in g else g["key"]
            if key not in constants:
                continue
            samples = []
            for run in runs:
                seconds = group_time(run, g["spans"])
                predicted = sum(run["_rows"][r]["value"] / constants[run["_rows"][r]["key"]]
                                for r in g["rows"] + g["minus"])
                if predicted:
                    samples.append((seconds / predicted, seconds))
            if samples:
                ratios[key] = {"ratio": statistics.median(x[0] for x in samples),
                               "measured_ms": 1e3 * statistics.median(x[1] for x in samples)}
        measured = statistics.median(run["_prove"] for run in runs)
        predicted = statistics.median(predict(run, constants) for run in runs)
        out[tag] = {"prove_measured_s": measured, "prove_predicted_s": predicted,
                    "prove_ratio": measured / predicted, "runs": len(runs), "by_constant": ratios}
    return out


def machine(runs_dir):
    """The description of the machine.

    It comes from the machine.json that run_matrix.sh wrote on the machine that ran the benchmarks. Without that file
    it describes this machine.
    """
    path = os.path.join(runs_dir, "machine.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        if not m.get("threads"):
            threads = "default: one thread per physical core"
        else:
            threads = f"{m['threads']} thread" if m["threads"] == 1 else f"{m['threads']} threads"
        if m.get("pin"):
            threads += f", pinned to CPUs {m['pin']}"
        return {"cpu": m.get("cpu"), "physical_cores": m.get("cores"), "arch": m.get("arch"), "os": m.get("os"),
                "rustc": m.get("rustc"), "threads": threads, "leanvm_commit": m.get("leanvm_commit")}

    def sh(cmd):
        try:
            return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    cpu = sh("sysctl -n machdep.cpu.brand_string") or sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2")
    cores = sh("sysctl -n hw.physicalcpu") or sh("nproc")
    return {"cpu": cpu, "physical_cores": int(cores) if cores.isdigit() else None,
            "arch": platform.machine(), "os": f"{platform.system()} {platform.release()}",
            "rustc": sh("rustc --version")}


def report(result):
    lines = []
    p = result["provenance"]
    lines.append(f"Calibration: {p['prover']} prover, {p['device']} ({p['cpu']}, {p['threads']}), "
                 f"leanVM {p['leanvm_commit']}, reference workload {p['reference']} × {p['reference_runs']} runs")
    lines.append(f"  {'constant':22s} {'per second':>14s}  {'unit':19s} {'spread':>6s} {'reference':>10s}")
    for key, d in result["detail"].items():
        spread = "pooled" if d["spread"] is None else f"{d['spread']:.1%}"
        note = ""
        if "tied" in d:
            note = (f"  tied to {', '.join(d['tied'][1:])}, at {d['factor_over_stable']:.2f} times the stable "
                    f"prover's constants")
        if "config_range" in d:
            note = (f"  pooled over {d['pooled_over_configs']} configurations, where measured / predicted of one "
                    f"configuration is between {d['config_range'][0]:.2f} and {d['config_range'][1]:.2f}")
        lines.append(f"  {key:22s} {d['per_second']:14.4g}  {d['unit']:19s} {spread:>6s} "
                     f"{d['reference_ms']:8.1f}ms{note}")
    c = result["coverage"]
    lines.append(f"  reference workload: Prove measured {c['prove_measured_ms']:.0f} ms, sum of the rows' predictions "
                 f"{c['predicted_ms']:.0f} ms, coverage {c['ratio']:.1%}")
    lines.append("")
    lines.append("Portability: measured / predicted on each configuration, where 1.00 means that the constants carry "
                 "over exactly. On the right are the three groups with the largest time error.")
    lines.append(f"  {'configuration':20s} {'measured':>10s} {'predicted':>9s} {'ratio':>5s}   "
                 f"the three largest measured − predicted (ratio, difference in ms)")
    for tag, row in result["portability"].items():
        errors = sorted(((v["measured_ms"] * (1 - 1 / v["ratio"]), k, v["ratio"])
                         for k, v in row["by_constant"].items() if v["ratio"] > 0), key=lambda x: -abs(x[0]))[:3]
        worst = ", ".join(f"{k} {ratio:.2f} ({ms:+.0f})" for ms, k, ratio in errors)
        lines.append(f"  {tag:20s} {row['prove_measured_s'] * 1e3:8.0f}ms {row['prove_predicted_s'] * 1e3:7.0f}ms "
                     f"{row['prove_ratio']:5.2f}   {worst}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="derive the calibration constants from timed runs")
    ap.add_argument("--prover", required=True, choices=sorted(GROUPS))
    ap.add_argument("--device", required=True, help="a short name of the device, used in file names, for example "
                                                    "m3pro")
    ap.add_argument("--reference", default="xmss1400-r2", help="the configuration tag of the reference workload")
    ap.add_argument("--runs-dir", help="default: .build/runs/<device>")
    ap.add_argument("--out", help="default: calib/<device>-<prover>.json")
    ap.add_argument("--threads", default="default: one thread per physical core",
                    help="the thread count written to the provenance when there is no machine.json")
    args = ap.parse_args()
    args.runs_dir = args.runs_dir or os.path.join(HERE, ".build", "runs", args.device)
    all_runs = load_runs(args.runs_dir, args.prover)
    reference = all_runs.get(args.reference)
    if not reference:
        raise SystemExit(f"no run of the reference workload {args.reference} "
                         f"({args.runs_dir}/{args.prover}-{args.reference}-*.json)")
    info = {"threads": args.threads, "leanvm_commit": shape.load_model()["commit"], **machine(args.runs_dir)}
    # The experimental prover skips the bus's identity leaves only on x86_64. There its two bus steps use the stable
    # prover's drivers.
    groups = GROUPS[args.prover]
    if args.prover == "experimental" and info.get("arch") in ("x86_64", "AMD64"):
        groups = [g for g in groups if g not in BUS["experimental"]] + BUS["stable"]
    tie = None
    if any("tied" in g for g in groups):
        stable_file = os.path.join(HERE, "calib", f"{args.device}-stable.json")
        if os.path.exists(stable_file):
            with open(stable_file, encoding="utf-8") as f:
                tie = json.load(f)["constants"]
    constants, detail = calibrate(all_runs, reference, groups, tie)
    measured = statistics.median(run["_prove"] for run in reference)
    predicted = statistics.median(predict(run, constants) for run in reference)
    result = {
        "about": "Calibration constants of the leanVM cost calculator, in operations per second. Written by "
                 "calib.py: do not edit by hand.",
        "provenance": {"prover": args.prover, "device": args.device, **info, "reference": args.reference,
                       "reference_runs": len(reference), "runs": [run["_file"] for run in reference],
                       "date": datetime.date.today().isoformat()},
        "constants": constants,
        "detail": detail,
        "coverage": {"prove_measured_ms": measured * 1e3, "predicted_ms": predicted * 1e3,
                     "ratio": predicted / measured},
        "portability": portability(all_runs, groups, constants),
    }
    out = args.out or os.path.join(HERE, "calib", f"{args.device}-{args.prover}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(report(result))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
