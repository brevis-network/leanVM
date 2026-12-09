#!/usr/bin/env python3
"""Draws the span tree of one run as a swimlane timeline (SVG).

The timeline has one lane per stage and one row per step of the stage, with time on the horizontal axis.

The span tree holds durations, not start and end times. The steps run one after another, so laying the children of
a span end to end, in their order of appearance, gives each span its start time. A parent span's own time falls at
its end.

For each prover the run with the median Prove time is drawn.

Usage:
    tools/timeline.py --device m3pro-4t --config xmss1300-r2 --out .build/runs/m3pro-4t/timeline-xmss1300-r2.svg \\
        --title "Timeline of one Prove: 1300 leanXMSS, rate 1/4, M3 Pro, 4 threads"
"""
import argparse
import glob
import json
import os
import statistics

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The lanes (stages) and their rows. A row is (label, [(path below Prove, filter)]). The filters are those of
# calib.py: all, level_ge1.
LANES = [
    ("Execution and witness", [
        ("1  Execute program", [("Execute program", "all")]),
        ("2  Fill columns", [("Build witness/Fill columns", "all")]),
        ("3  Build q_keccak", [("Build witness/Build q_keccak", "all")]),
    ]),
    ("Commit", [
        ("4  NTT: encode and leaf hashes", [("Commit/NTT", "all")]),
        ("4  Merkle inner nodes", [("Commit/Merkle", "all")]),
        ("5  OOD sample", [("Commit/Grind", "all"), ("Commit/OOD", "all")]),
    ]),
    ("Bus (grand product)", [
        ("6  grind", [("Prove bus/Bus grind", "all")]),
        ("7  leaves", [("Prove bus/Bus leaves", "all")]),
        ("8  GKR of the three trees", [("Prove bus/Bus GKR", "all")]),
        ("9  decompose and bytecode", [("Prove bus/Bus decompose", "all")]),
    ]),
    ("table sumcheck", [
        ("10  table sumcheck", [("Prove constraints", "all")]),
    ]),
    ("Keccak GKR", [
        ("12  witness and first claim", [("Keccak reduction/Witness", "all"), ("Keccak reduction/Outputs", "all")]),
        ("13  Product of each layer", [("Keccak reduction/Layer/Product", "all")]),
        ("13  Skip of each layer", [("Keccak reduction/Layer/Skip", "all")]),
        ("13  Tables of each layer", [("Keccak reduction/Layer/Tables", "all")]),
        ("13  Tail of each layer", [("Keccak reduction/Layer/Tail", "all")]),
        ("14  two openings", [("Keccak reduction/Openings", "all")]),
    ]),
    ("WHIR opening", [
        ("16  level 0 projections", [("PCS open/Fold round/Project", "all")]),
        ("16  level 0 lane folds", [("PCS open/Fold round/Lanes", "all"), ("PCS open/Lanes", "all")]),
        ("17  later levels, commit", [("PCS open/Commit", "all")]),
        ("17  Induce", [("PCS open/Induce", "all")]),
        ("18  later levels, folds and final level", [("PCS open/Fold round", "level_ge1"),
                                                     ("PCS open/Final level", "all")]),
    ]),
]
STAGE_SPANS = {"Execution and witness": ["Execute program", "Build witness"], "Commit": ["Commit"],
               "Bus (grand product)": ["Prove bus"], "table sumcheck": ["Prove constraints"],
               "Keccak GKR": ["Keccak reduction"], "WHIR opening": ["PCS open"]}

# One hue per prover. Text uses only the two ink colors.
COLOR = {"stable": "#257de0", "experimental": "#f47230"}
INK, INK2, GRID, AXIS, BAND = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f6f6f6"
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def median_run(runs_dir, prover, config):
    runs = []
    for path in sorted(glob.glob(os.path.join(runs_dir, f"{prover}-{config}-*.json"))):
        with open(path, encoding="utf-8") as f:
            run = json.load(f)
        prove = [s for s in run["spans"] if s["name"] == "Prove"]
        if len(prove) == 1:
            runs.append((prove[0]["seconds"], path, run))
    runs.sort(key=lambda x: x[0])
    return runs[len(runs) // 2]


def with_starts(run):
    """Gives every span below Prove its start time, in seconds from the start of Prove.

    Returns ([(relative path, start, seconds, fields)], the seconds of Prove).
    """
    spans = run["spans"]
    root = next(s for s in spans if s["name"] == "Prove")
    prefix = root["path"] + "/"
    out, stack = [], [(root["depth"], 0.0, 0.0)]  # (depth, start, time used so far)
    for s in spans:
        if not s["path"].startswith(prefix):
            continue
        while stack[-1][0] >= s["depth"]:
            stack.pop()
        depth, start, used = stack[-1]
        begin = start + used
        stack[-1] = (depth, start, used + s["seconds"])
        stack.append((s["depth"], begin, 0.0))
        out.append((s["path"][len(prefix):], begin, s["seconds"], s["fields"]))
    return out, root["seconds"]


def select(spans, path, mode):
    found = [s for s in spans if s[0] == path]
    if mode == "level_ge1":
        found = [s for s in found if s[3].get("level", 0) >= 1]
    return found


def esc(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def fmt_ms(ms):
    return f"{ms:.0f} ms" if ms >= 10 else (f"{ms:.1f} ms" if ms >= 0.05 else "about 0")


def render(panels, title, subtitle, note):
    """The SVG of the panels, which are [(prover, spans, prove_seconds)]."""
    # `left` holds the lane titles and the row labels, `right` the totals after the last bars.
    left, right, plot_w = 400, 130, 1040
    width = left + plot_w + right
    row_h, bar_h, lane_gap, head = 22, 12, 10, 58
    t_max = max(p[2] for p in panels) * 1e3
    step = 250 if t_max > 1200 else (100 if t_max > 500 else 50)
    axis_max = step * (int(t_max / step) + 1)
    scale = plot_w / axis_max
    n_rows = sum(max(len(rows), 2) for _, rows in LANES)
    panel_h = head + n_rows * row_h + len(LANES) * lane_gap + 34
    height = 92 + len(panels) * panel_h + 40
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
         f'font-family="{FONT}">',
         f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
         f'<text x="24" y="38" font-size="21" font-weight="600" fill="{INK}">{esc(title)}</text>',
         f'<text x="24" y="64" font-size="13.5" fill="{INK2}">{esc(subtitle)}</text>']
    y0 = 92
    for prover, spans, prove_s in panels:
        color = COLOR.get(prover, "#257de0")
        total_ms = prove_s * 1e3
        o.append(f'<rect x="24" y="{y0 + 6}" width="14" height="14" rx="3" fill="{color}"/>')
        o.append(f'<text x="46" y="{y0 + 18}" font-size="16" font-weight="600" fill="{INK}">{prover}</text>')
        o.append(f'<text x="{46 + 9.6 * len(prover) + 10}" y="{y0 + 18}" font-size="14" fill="{INK2}">'
                 f'Prove: {total_ms:.0f} ms in all</text>')
        top = y0 + head - 16
        body_h = n_rows * row_h + len(LANES) * lane_gap
        # the grid and the time axis
        for k in range(0, axis_max + 1, step):
            x = left + k * scale
            o.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + body_h}" stroke="{GRID}" stroke-width="1"/>')
            unit = " ms" if k == axis_max else ""
            o.append(f'<text x="{x:.1f}" y="{top + body_h + 18}" font-size="12" fill="{INK2}" text-anchor="middle">'
                     f'{k}{unit}</text>')
        o.append(f'<line x1="{left}" y1="{top + body_h}" x2="{left + plot_w}" y2="{top + body_h}" stroke="{AXIS}" '
                 f'stroke-width="1"/>')
        y = top
        for i, (lane, rows) in enumerate(LANES):
            lane_h = max(len(rows), 2) * row_h + lane_gap
            if i % 2 == 0:
                o.append(f'<rect x="16" y="{y}" width="{width - 32}" height="{lane_h}" fill="{BAND}"/>')
                # the lane's band covers the grid lines: draw them again
                for k in range(0, axis_max + 1, step):
                    x = left + k * scale
                    o.append(f'<line x1="{x:.1f}" y1="{y}" x2="{x:.1f}" y2="{y + lane_h}" stroke="{GRID}" '
                             f'stroke-width="1"/>')
            stage_ms = sum(d for path in STAGE_SPANS[lane] for _, _, d, _ in select(spans, path, "all")) * 1e3
            mid = y + lane_h / 2
            o.append(f'<text x="28" y="{mid - 3:.1f}" font-size="13.5" font-weight="600" fill="{INK}">{esc(lane)}</text>')
            o.append(f'<text x="28" y="{mid + 14:.1f}" font-size="12" fill="{INK2}">{stage_ms:.0f} ms, '
                     f'{stage_ms / total_ms:.0%}</text>')
            ry = y + (lane_h - len(rows) * row_h) / 2
            for label, selectors in rows:
                bars = [b for path, mode in selectors for b in select(spans, path, mode)]
                cy = ry + row_h / 2
                o.append(f'<text x="{left - 12}" y="{cy + 4:.1f}" font-size="12.5" fill="{INK}" text-anchor="end">'
                         f'{esc(label)}</text>')
                end = 0.0
                for _, begin, dur, _ in bars:
                    w = max(dur * 1e3 * scale, 1.2)
                    x = left + begin * 1e3 * scale
                    r = min(2.5, w / 2)
                    o.append(f'<rect x="{x:.2f}" y="{cy - bar_h / 2:.1f}" width="{w:.2f}" height="{bar_h}" rx="{r:.1f}" '
                             f'fill="{color}"/>')
                    end = max(end, x + w)
                row_ms = sum(d for _, _, d, _ in bars) * 1e3
                if bars:
                    count = f" ({len(bars)} times)" if len(bars) > 2 else ""
                    o.append(f'<text x="{end + 7:.1f}" y="{cy + 4:.1f}" font-size="12" fill="{INK2}">'
                             f'{fmt_ms(row_ms)}{count}</text>')
                else:
                    o.append(f'<text x="{left + 7}" y="{cy + 4:.1f}" font-size="12" fill="{INK2}">no span of its own'
                             f'</text>')
                ry += row_h
            y += lane_h
        y0 += panel_h
    o.append(f'<text x="24" y="{height - 16}" font-size="12" fill="{INK2}">{esc(note)}</text>')
    o.append("</svg>")
    return "\n".join(o)


def main():
    ap = argparse.ArgumentParser(description="span tree → swimlane timeline (SVG)")
    ap.add_argument("--device", required=True)
    ap.add_argument("--config", required=True, help="the configuration tag, for example xmss1300-r2")
    ap.add_argument("--provers", default="stable,experimental")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--subtitle", default="The horizontal axis is the time since the start of Prove. A bar is one "
                                          "execution of a step, and the number on its right is the total of the row. "
                                          "On the left are the total of each lane and its share of Prove.")
    args = ap.parse_args()
    runs_dir = os.path.join(HERE, ".build", "runs", args.device)
    panels, files = [], []
    for prover in args.provers.split(","):
        _, path, run = median_run(runs_dir, prover, args.config)
        spans, prove_s = with_starts(run)
        panels.append((prover, spans, prove_s))
        files.append(os.path.basename(path))
    note = ("The steps run one after another. A start time is the running sum of the span durations of one run: the "
            "run with the median Prove time (" + ", ".join(files) + ").")
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(render(panels, args.title, args.subtitle, note))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
