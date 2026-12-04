#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot JSON (games with 14 days of daily visits) and writes a
ranked shortlist of at most 10 eligible game ids (<25,000 visits) most
likely to pass 100,000 visits within 30 days.

Model: gradient-boosted depth-3 trees (logistic loss) fitted on the 12
public practice snapshots, shipped as weights.json (bin edges + trees).
Week type is inferred from platform drift (median recent/early visits of
established games): viral weeks get up to 10 picks, normal weeks up to 3,
quiet weeks up to 2, and a week that looks dead gets an empty list.

Stdlib only. Deterministic: no randomness, no wall-clock, no network.
Usage: python3 main.py [input.json [output.json]]
Without arguments it reads the single *.in file under /input (or ./input)
and writes /output/<id>.out.
"""
import bisect
import json
import math
import os
import sys

FEATURES = [
    "log_recent", "growth", "slope7", "slope14", "fav_ratio",
    "session", "log_visits", "log_days", "spike", "last3_share",
    "log_last", "new_launch",
    "pct_growth", "pct_recent", "pct_slope7", "pct_last3",
    "proj_flat", "proj3", "gap_ratio", "proj_g",
]


def clip(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def log_slope(xs):
    ys = [math.log(1 + v) for v in xs]
    m = len(ys)
    mx = (m - 1) / 2.0
    my = sum(ys) / m
    num = sum((i - mx) * (y - my) for i, y in enumerate(ys))
    den = sum((i - mx) ** 2 for i in range(m)) or 1.0
    return num / den


def game_features(g):
    d = g["daily_visits"]
    n = len(d)
    early = d[:7]
    recent = d[7:] if n >= 14 else d[n // 2:]
    s_early = sum(early) + 1.0
    s_recent = sum(recent) + 1.0
    s_all = sum(d) + 1.0
    last3 = sum(d[-3:]) + 1.0
    f = {}
    f["log_recent"] = math.log(s_recent)
    f["growth"] = clip(math.log(s_recent / s_early), -3.0, 3.0)
    f["slope7"] = clip(log_slope(d[-7:]), -1.0, 1.0)
    f["slope14"] = clip(log_slope(d), -1.0, 1.0)
    f["fav_ratio"] = g["favorites"] / max(1, g["visits"])
    f["session"] = g["avg_session_min"]
    f["log_visits"] = math.log(max(1, g["visits"]))
    f["log_days"] = math.log(max(1, g["days_since_release"]))
    f["spike"] = (max(d) / s_all) if s_all else 0.0
    f["last3_share"] = last3 / s_all
    f["log_last"] = math.log(1 + d[-1])
    f["new_launch"] = 1.0 if g["days_since_release"] <= 14 else 0.0
    mean7 = sum(d[-7:]) / 7.0
    mean3 = sum(d[-3:]) / 3.0
    f["proj_flat"] = math.log(max(1, g["visits"]) + 30.0 * mean7 + 1.0)
    f["proj3"] = math.log(max(1, g["visits"]) + 30.0 * mean3 + 1.0)
    f["gap_ratio"] = (100000.0 - g["visits"]) / max(1.0, 30.0 * mean7)
    sl = clip(log_slope(d[-7:]), -0.2, 0.5)
    grow_sum = 0.0
    for t in range(1, 31):
        grow_sum += mean7 * math.exp(sl * t)
    f["proj_g"] = math.log(max(1, g["visits"]) + grow_sum + 1.0)
    return f


def add_percentiles(rows):
    for key, out in (("growth", "pct_growth"), ("log_recent", "pct_recent"),
                     ("slope7", "pct_slope7"),
                     ("last3_share", "pct_last3")):
        order = sorted(range(len(rows)), key=lambda i: rows[i][1][key])
        n = len(rows)
        for rank, i in enumerate(order):
            rows[i][1][out] = rank / max(1, n - 1)


def platform_drift(games):
    drifts = []
    for g in games:
        if g["visits"] >= 25000:
            e = sum(g["daily_visits"][:7]) + 1.0
            r = sum(g["daily_visits"][7:]) + 1.0
            drifts.append(r / e)
    if not drifts:
        return 1.0
    drifts.sort()
    return drifts[len(drifts) // 2]


def parse_tree(text):
    # Pre-order tokens: N<feature>.<bin> for a split, L<value> for a leaf.
    # Rebuild the nested [feature, bin, left, right] / value structure.
    toks = text.split()
    pos = [0]

    def build():
        tok = toks[pos[0]]
        pos[0] += 1
        if tok[0] == "L":
            return float(tok[1:])
        fi, b = tok[1:].split(".")
        left = build()
        right = build()
        return [int(fi), int(b), left, right]

    return build()


def load_model(path):
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    model = {}
    model["base"] = float(raw["base"])
    model["lr"] = float(raw["lr"])
    model["features"] = list(raw["features"])
    model["edges"] = {k: [float(v) for v in s.split()]
                      for k, s in raw["edges"].items()}
    model["trees"] = [parse_tree(t) for t in raw["trees"]]
    model["policy"] = dict(raw["policy"])
    return model


def predict(model, rows):
    edges = model["edges"]
    names = model["features"]
    out = []
    for gid, f in rows:
        z = model["base"]
        for tree in model["trees"]:
            node = tree
            while isinstance(node, list):
                fi, b, left, right = node
                nm = names[fi]
                v = f[nm]
                e = edges[nm]
                node = left if bisect.bisect_left(e, v) <= b else right
            z += model["lr"] * node
        p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
        out.append((p, gid))
    # Sort by probability desc, then id desc (same order as the fit script).
    out.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return out


def choose(preds, drift, pol):
    if drift >= 1.15:
        k_max = pol["k_viral"]
    elif drift >= 1.05:
        k_max = pol["k_norm"]
    else:
        k_max = pol["k_quiet"]
    if drift < pol["dead_drift"] and (not preds
                                      or preds[0][0] < pol["dead_p"]):
        return []
    picks = [gid for p, gid in preds[:k_max] if p >= pol["floor"]]
    if not picks and preds:
        picks = [preds[0][1]]
    return picks


def find_case():
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    if len(sys.argv) == 2:
        src = sys.argv[1]
        return src, None
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if in_dir:
        ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if ins:
            stem = ins[0][:-3]
            return os.path.join(in_dir, ins[0]), \
                os.path.join(out_dir, stem + ".out")
    for d in ("/input", "./input", "input"):
        if os.path.isdir(d):
            ins = sorted(f for f in os.listdir(d) if f.endswith(".in"))
            if ins:
                stem = ins[0][:-3]
                return os.path.join(d, ins[0]), "/output/" + stem + ".out"
    raise SystemExit("no input snapshot found")


def main():
    src, dst = find_case()
    if dst is None:
        stem = os.path.splitext(os.path.basename(src))[0]
        dst = "/output/" + stem + ".out"
    here = os.path.dirname(os.path.abspath(__file__))
    model = load_model(os.path.join(here, "weights.json"))
    with open(src, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    games = snap["games"]
    rows = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        rows.append((g["id"], game_features(g)))
    add_percentiles(rows)
    preds = predict(model, rows)
    drift = platform_drift(games)
    ranked = choose(preds, drift, model["policy"])
    outdir = os.path.dirname(dst)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
    with open(dst, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main()
