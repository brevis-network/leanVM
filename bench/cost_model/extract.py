#!/usr/bin/env python3
"""Extraction layer: from the log of one benchmark run to a run.json.

The log comes from `leanvm-bench --tracing --repeat 1 ...` in a leanVM tree that has `probe/count.patch` applied.
`extract.py` extracts three things:

1. The span tree: each span's path, its duration in seconds and its fields.
2. The probe events: the lines whose message starts with `[count] `, parsed as {site, keys and values, enclosing span}.
3. The benchmark's report lines: the cycles, the proof size, the proving time, the peak memory, the verifying time.

After the extraction it checks the anchors (see `anchors`). If one anchor fails, the exit status is nonzero and the
run must not be used.

Usage:
    extract.py --log run.log --out run.json
    extract.py --log run.log --tree        # print only the span tree, for a person to read
"""
import argparse
import json
import re
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")
UNIT = {"ns": 1e-9, "µs": 1e-6, "us": 1e-6, "ms": 1e-3, "s": 1.0}
# Each line of tracing-forest starts with a level column 9 characters wide (such as "INFO     "), then the tree
# prefix, 3 characters per depth.
LEVEL_WIDTH = 9
SPAN = re.compile(r"^(?P<prefix>[│┝┕━ ]*)(?P<name>[^│┝┕━ ].*?) \[ (?P<dur>[\d.]+)(?P<unit>ns|µs|us|ms|s) \| "
                  r"(?P<pct>[\d.]+)% \](?P<fields>.*)$")
EVENT = re.compile(r"^(?P<prefix>[│┝┕━ ]*).*?\[count\] (?P<body>.*)$")
LEVELS = ("TRACE", "DEBUG", "INFO", "WARN", "ERROR")


def clean_lines(text):
    """Yields the lines without the color codes and without the progress lines.

    A progress line refreshes with a carriage return, so a carriage return counts as a newline.
    """
    for line in ANSI.sub("", text).replace("\r", "\n").split("\n"):
        line = line.rstrip()
        if line and "generating lean" not in line:
            yield line


def value(text):
    text = text.strip().strip('"')
    if text.startswith("[") and text.endswith("]"):
        return [value(x) for x in text[1:-1].split(",") if x.strip()]
    try:
        return int(text.replace("_", ""))
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return text


def span_fields(text):
    """The fields of a span, from ` kind: "base encode" | log_domain: 22 | lanes: 39`."""
    out = {}
    for part in text.split(" | "):
        if ": " in part:
            key, val = part.split(": ", 1)
            out[key.strip()] = value(val)
    return out


def count_fields(text):
    """A probe event, from `site key=value key=[a,b] ...`. A value holds no space."""
    site, *pairs = text.split()
    out = {}
    for pair in pairs:
        if "=" in pair:
            key, val = pair.split("=", 1)
            out[key] = value(val)
    return site, out


def parse(text):
    spans, counts, report = [], [], {}
    stack = []  # (depth, path)
    seen = {}   # path → times seen, to number the sibling spans of one name
    for line in clean_lines(text):
        in_tree = line.startswith(LEVELS) and len(line) > LEVEL_WIDTH and line[:LEVEL_WIDTH].strip() in LEVELS
        rest = line[LEVEL_WIDTH:] if in_tree else ""
        m = SPAN.match(rest) if in_tree else None
        e = EVENT.match(rest) if in_tree and not m else None
        hit = m or e
        if hit:
            depth = len(hit.group("prefix")) // 3
            while stack and stack[-1][0] >= depth:
                stack.pop()
            parent = stack[-1][1] if stack else ""
        if m:
            name = m.group("name").strip()
            path = f"{parent}/{name}" if parent else name
            nth = seen.get(path, 0)
            seen[path] = nth + 1
            spans.append({"path": path, "name": name, "depth": depth, "nth": nth,
                          "seconds": float(m.group("dur")) * UNIT[m.group("unit")],
                          "fields": span_fields(m.group("fields"))})
            stack.append((depth, path))
        elif e:
            site, kv = count_fields(e.group("body"))
            counts.append({"site": site, "span": parent, **kv})
        elif "[count] " in line:  # a probe line outside the tree, printed by the benchmark itself
            site, kv = count_fields(line.split("[count] ", 1)[1])
            counts.append({"site": site, "span": "", **kv})
        else:
            for key, pattern in (("cycles", r"cycles \(VM steps\)\s*:\s*([\d,]+)"),
                                 ("proof_kib", r"proof size\s*:\s*([\d.]+) KiB"),
                                 ("prove_s", r"proving(?: time)?\s*:\s*([\d.]+) s"),
                                 ("peak_gib", r"peak memory ([\d.]+) GiB"),
                                 ("verify_ms", r"verifying\s*:\s*([\d.]+) ms")):
                found = re.search(pattern, line)
                if found:
                    report[key] = float(found.group(1).replace(",", ""))
    return {"spans": spans, "counts": counts, "report": report}


def span_seconds(run, path, **fields):
    """The summed seconds of every span at `path` whose fields match."""
    return sum(s["seconds"] for s in run["spans"]
               if s["path"] == path and all(s["fields"].get(k) == v for k, v in fields.items()))


def find_counts(run, site):
    return [c for c in run["counts"] if c["site"] == site]


def prove_span(run):
    """The `Prove` span of a run, or None when the run does not hold exactly one. Every time is a part of this span."""
    found = [s for s in run["spans"] if s["name"] == "Prove"]
    return found[0] if len(found) == 1 else None


def anchors(run, model_path=None):
    """The anchors of a run, as [(name, holds, note)].

    If one anchor fails, the run must not be used: its log is incomplete, or the model file does not match the code
    that wrote the log. An experimental log has none of the stable prover's probes, so the last two anchors are
    skipped for it.
    """
    import shape
    model = shape.load_model(model_path)
    out = []

    def check(name, ok, note):
        out.append((name, bool(ok), note))

    prove = prove_span(run)
    if prove:
        children = sum(s["seconds"] for s in run["spans"]
                       if s["depth"] == prove["depth"] + 1 and s["path"].startswith(prove["path"] + "/"))
        share = children / prove["seconds"]
        check("span tree complete", share >= 0.95,
              f"Prove {prove['seconds']:.3f} s, its child spans sum to {share:.1%}")
    else:
        check("span tree complete", False, "the log does not hold exactly one Prove span")
    stats = next(iter(find_counts(run, "stats")), None)
    if not stats:
        check("execution stats", False, "the log has no stats probe: the benchmark was built without the probe patch")
        return out
    names = [t["name"] for t in model["tables"]]
    rows = sum(stats[n] for n in names)
    check("sum of the tables' rows = cycles", rows == stats["cycles"] == int(run["report"].get("cycles", -1)),
          f"sum of rows {rows}, probe {stats['cycles']}, report line {run['report'].get('cycles')}")
    s = shape.shapes(model, {"rows": {n: stats[n] for n in names}, "memory_used": stats["memory_used"],
                             "code_len": stats["code_len"], "log_inv_rate": stats["log_inv_rate"]})
    check("committed words", s["placed"] == stats["total_committed"],
          f"shape layer {s['placed']}, prover {stats['total_committed']}")
    tables = {c["name"]: c for c in find_counts(run, "table")}
    if not tables:
        return out
    bad = [t["name"] for t in model["tables"]
           if (t["width"], t["flushes"], t["count_cols"]) != tuple(tables.get(t["name"], {}).get(k)
                                                                  for k in ("columns", "push", "count_columns"))]
    check("static tables: columns, flushes, count columns", not bad,
          "tables that differ: " + ", ".join(bad) if bad else "all six tables match")
    layout = next(iter(find_counts(run, "layout")), {})
    sides = {c["side"]: c["leaves"] for c in find_counts(run, "bus_side")}
    whir = next(iter(find_counts(run, "whir")), {})
    got = (layout.get("stack_log"), sides.get("push"), sides.get("pull"), sides.get("count"), whir.get("queries"))
    want = (s["stack_log"], s["push_leaves"], s["push_leaves"], s["count_leaves"], s["whir"]["queries"])
    check("stack_log, leaves of the three trees, WHIR queries", got == want, f"shape layer {want}, probes {got}")
    return out


def print_tree(run):
    for s in run["spans"]:
        fields = "  ".join(f"{k}={v}" for k, v in s["fields"].items())
        print(f"{'  ' * s['depth']}{s['name']:<{max(1, 34 - 2 * s['depth'])}} {s['seconds'] * 1e3:10.3f} ms  {fields}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="benchmark log → run.json")
    ap.add_argument("--log", required=True)
    ap.add_argument("--out")
    ap.add_argument("--tree", action="store_true", help="print the span tree")
    args = ap.parse_args()
    with open(args.log, encoding="utf-8", errors="replace") as f:
        run = parse(f.read())
    run["log"] = args.log
    if args.tree:
        print_tree(run)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(run, f, ensure_ascii=False, indent=1)
    print(f"spans {len(run['spans'])}  count events {len(run['counts'])}  report {run['report']}", file=sys.stderr)
    failed = False
    for name, ok, note in anchors(run):
        failed |= not ok
        print(f"  anchor {'PASS' if ok else 'FAIL'}  {name}: {note}", file=sys.stderr)
    sys.exit(1 if failed else 0)
