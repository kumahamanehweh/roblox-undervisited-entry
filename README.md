# Undervisited Radar — Roblox Breakout Ranker

[![competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kumahamanehweh/roblox-undervisited-entry/rank.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kumahamanehweh/roblox-undervisited-entry/reward.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) bounty on [make.fun](https://make.fun).

## What it does

Reads one snapshot JSON of Roblox games (14 days of daily visits, favorites,
session length, days since release) and writes a ranked shortlist of at most
10 eligible games (under 25,000 visits) most likely to pass 100,000 visits
within the following 30 days.

## Model

Gradient-boosted depth-3 trees (logistic loss, 40 rounds) over 20 features:
log recent visits, growth recent7/early7, log-slopes (7d and 14d), favorites
ratio, session length, log total visits, log days since release, spike share,
last-3-day share, log last-day visits, new-launch flag, within-snapshot
percentile ranks, and physics-style 30-day projections (flat, last-3-day,
and growth-extrapolated) plus the gap ratio to 100k visits.

Week type is inferred from platform drift — the median recent7/early7
visits ratio of established (25k+ visits) games:

- drift ≥ 1.15 (viral week): up to 10 picks
- drift ≥ 1.05 (normal week): up to 3 picks
- otherwise (quiet week): up to 2 picks — one correct rank-1 pick alone
  scores ~0.61
- drift < 0.88 and top-pick probability < 0.5 (dead week): empty list,
  which is the only way to pass a week where nothing breaks out

## Validation (leave-one-snapshot-out, 12 public practice snapshots)

| model | passes at bar 0.4 | mean score |
|---|---|---|
| naive rankers (growth / last-day / visits) | 0/12 | ~0.05 |
| logistic regression | 6/12 | 0.51 |
| GBM depth-3, 40 rounds (shipped) | 11/12 | 0.63 |

Practice scores of the shipped model (in-sample fit): p01 0.387, p02 0.613,
p03 0.765, p04 0.553, p05 0.637, p06 0.448, p07 0.861, p08 0.863, p09 0.826,
p10–p12 1.000 (dead weeks, empty list). Mean 0.746 in-sample; the honest
generalization estimate is the LOSO 0.63 / 11-of-12 above. The brief
example (ex1) also passes: it ranks g114 first and alone.

## Files

- `main.py` — stdlib-only Python 3.13 entrypoint (no third-party packages)
- `weights.json` — fitted bin edges and trees
- `README.md` — this file
- `LICENSE` — MIT

## Run

```sh
python3 main.py /path/to/snapshot.in /path/to/answer.out
```

Without arguments it reads the single `*.in` file under $MAKEFUN_INPUT_DIR
(or /input) and writes $MAKEFUN_OUTPUT_DIR/<id>.out (or /output/<id>.out).
Runs in well under the 2-second cap and is fully
deterministic (same bytes on every run).
