#!/usr/bin/env python3
"""Prints, as Markdown, the three coverage tables of a device from its two calibration files.

Usage:
    tools/coverage_tables.py m3pro                      # the three tables of one calibration
    tools/coverage_tables.py speedup m3pro-1t m3pro     # the speedup from a single-thread to a multi-thread calibration
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(device, prover):
    with open(os.path.join(HERE, "calib", f"{device}-{prover}.json"), encoding="utf-8") as f:
        return json.load(f)


def span(values):
    values = [v for v in values if v is not None]
    return f"{min(values):.2f} to {max(values):.2f}" if values else "none"


def main(device):
    st, ex = load(device, "stable"), load(device, "experimental")
    print("### Constants\n")
    print("| constant | unit | stable per second | spread | experimental per second | spread |")
    print("| --- | --- | --- | --- | --- | --- |")
    keys = list(st["detail"]) + [k for k in ex["detail"] if k not in st["detail"]]
    for key in keys:
        cells = []
        for calib in (st, ex):
            d = calib["detail"].get(key)
            if d:
                spread = "pooled" if d["spread"] is None else f"{d['spread']:.0%}"
                cells += [f"{d['per_second']:.3g}", spread]
            elif key in calib["constants"]:
                cells += [f"{calib['constants'][key]:.3g}", "tied"]
            else:
                cells += ["none", "none"]
        unit = (st["detail"].get(key) or ex["detail"].get(key))["unit"]
        print(f"| `{key}` | {unit} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")

    print("\n### Measured and predicted Prove on each configuration\n")
    print("| configuration | stable measured | predicted | measured / predicted | experimental measured | predicted "
          "| measured / predicted |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for tag in st["portability"]:
        cells = []
        for calib in (st, ex):
            row = calib["portability"][tag]
            cells += [f"{row['prove_measured_s'] * 1e3:.0f} ms", f"{row['prove_predicted_s'] * 1e3:.0f} ms",
                      f"{row['prove_ratio']:.2f}"]
        print(f"| {tag} | " + " | ".join(cells) + " |")

    print("\n### Measured / predicted of each constant on the other configurations\n")
    print("| constant | stable: leanXMSS configurations | stable: other workloads "
          "| experimental: leanXMSS configurations | experimental: other workloads |")
    print("| --- | --- | --- | --- | --- |")
    for key in keys:
        cells = []
        for calib in (st, ex):
            for family in (True, False):
                cells.append(span([row["by_constant"].get(key, {}).get("ratio")
                                   for tag, row in calib["portability"].items()
                                   if tag.startswith("xmss") == family and tag != calib["provenance"]["reference"]]))
        print(f"| `{key}` | " + " | ".join(cells) + " |")


def speedup(single, multi):
    """Prints the ratio of each constant between two devices, then the measured Prove of both.

    `single` is the device calibrated on one thread, `multi` the device calibrated on several.
    """
    print("### Multi-thread speedup of each constant\n")
    print("| constant | unit | stable single-thread per second | multi-thread per second | speedup "
          "| experimental single-thread per second | multi-thread per second | speedup |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    calibs = {prover: (load(single, prover), load(multi, prover)) for prover in ("stable", "experimental")}
    keys = list(calibs["stable"][0]["constants"])
    keys += [k for k in calibs["experimental"][0]["constants"] if k not in keys]
    units = {}
    for one, _ in calibs.values():
        for key, d in one["detail"].items():
            units[key] = d["unit"]
            for tied in d.get("tied", []):
                units.setdefault(tied, "Keccak-f" if tied == "keccak_perms" else d["unit"])
    for key in keys:
        cells = []
        for prover in ("stable", "experimental"):
            one, many = calibs[prover]
            if key in one["constants"] and key in many["constants"]:
                a, b = one["constants"][key], many["constants"][key]
                cells += [f"{a:.3g}", f"{b:.3g}", f"{b / a:.1f}"]
            else:
                cells += ["none", "none", "none"]
        print(f"| `{key}` | {units.get(key, '')} | " + " | ".join(cells) + " |")
    print("\n### Measured Prove on the reference workload\n")
    print("| prover | single-thread | multi-thread | speedup |")
    print("| --- | --- | --- | --- |")
    for prover, (one, many) in calibs.items():
        a, b = one["coverage"]["prove_measured_ms"], many["coverage"]["prove_measured_ms"]
        print(f"| {prover} | {a:.0f} ms | {b:.0f} ms | {a / b:.1f} |")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "speedup":
        speedup(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "m3pro")
