# NFL Stat Probability Model - Backtest
# 1. Tune settings on 2024 (spread learned from 2021-2023)
# 2. Test ONCE on 2025 (spread learned from 2021-2024)
# 3. Compare with the common "hit rate in his last 10 games" approach
#
# Run:  python3 backtest.py

import json
import os
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import model

LOCAL = "data" if os.path.exists("data/stats_player_week_2025.parquet") else None
df = model.load_data(range(2021, 2026), LOCAL)
GAMES = pd.read_csv("data/games.csv" if LOCAL else "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv")
MIN_GAIN = 0.1    # an adjustment must improve the 2024 Brier score by at least 0.1% to be used
OPTIONS = {"none": [], "home": ["home"], "weather": ["weather"], "home + weather": ["home", "weather"]}

# Lines to test for each stat, and the minimum expected value for a player to count
# (so the test focuses on players with a real role, not backups)
LINES = {
    "Passing yards": (range(150, 351, 25), 150),
    "Completions": (range(14, 31, 2), 14),
    "Rushing yards": (range(20, 121, 10), 20),
    "Carries": (range(6, 25, 2), 6),
    "Receiving yards": (range(20, 111, 10), 20),
    "Receptions": (range(2, 10), 2),
}


def last10_hit_rate(rows, thresholds):
    """Baseline: share of the player's last 10 games at or above each line.
    Also returns his plain last-10 average, used to pick which games are tested."""
    out = np.full((len(rows), len(thresholds)), np.nan)
    avg10 = np.full(len(rows), np.nan)
    vals = rows["actual"].to_numpy()
    pids = rows["player_id"].to_numpy()
    history, current = [], None
    for i in range(len(rows)):
        if pids[i] != current:
            history, current = [], pids[i]
        if len(history) >= 3:
            recent = np.array(history[-10:])
            out[i] = [(recent >= t).mean() for t in thresholds]
            avg10[i] = recent.mean()
        history.append(vals[i])
    return out, avg10


def evaluate(stat, test_season, spread_seasons, half_life, prior_games, use=()):
    column, positions = model.STATS[stat]
    thresholds, min_expected = LINES[stat]
    thresholds = list(thresholds)
    rows, _ = model.add_expected(df, column, positions, half_life, prior_games)
    baseline, avg10 = last10_hit_rate(rows, thresholds)
    # Home/away and weather adjustments, learned only from the spread seasons
    factors = {}
    if use:
        conditions = model.game_conditions(rows, GAMES)
        factors = model.learn_factors(rows, conditions, use, rows["season"].isin(spread_seasons))
        rows = model.apply_factors(rows, conditions, factors)
    table = model.build_spread(rows[rows["season"].isin(spread_seasons)])

    # The tested games are picked by the player's plain last-10 average, NOT by the model,
    # so every setting is graded on exactly the same games.
    keep = ((rows["season"] == test_season) & (rows["season_type"] == "REG") & (rows["games_before"] >= 3)
            & (avg10 >= min_expected)).to_numpy()
    test, base = rows[keep], baseline[keep]
    probs = np.array([model.prob_at_least(e, p, thresholds, table) for e, p in zip(test["expected"], test["position"])])
    hits = (test["actual"].to_numpy()[:, None] >= np.array(thresholds)[None, :]).astype(float)
    return probs, base, hits, len(test), factors


def brier(p, y):
    return float(np.mean((p - y) ** 2))


# ---------- Step 1: tune on 2024 ----------
print("Tuning on 2024...")
settings = {}
for stat in model.STATS:
    best = None
    for hl, pg in product([2, 4, 8, 16], [1, 3, 6, 10, 15]):
        probs, _, hits, _, _ = evaluate(stat, 2024, [2021, 2022, 2023], hl, pg)
        score = brier(probs, hits)
        if best is None or score < best[0]:
            best = (score, hl, pg)
    settings[stat] = {"half_life": best[1], "prior_games": best[2]}
    print(f"  {stat:<16} half-life {best[1]:>2} games, prior {best[2]} games")

# ---------- Step 1b: test home/away and weather on 2024 ----------
print("\nTesting home/away and weather on 2024...")
adjust_tests = []
for stat, s in settings.items():
    scores = {}
    for name, use in OPTIONS.items():
        probs, _, hits, _, factors = evaluate(stat, 2024, [2021, 2022, 2023], s["half_life"], s["prior_games"], use)
        scores[name] = brier(probs, hits)
    gains = {name: 100 * (scores["none"] - sc) / scores["none"] for name, sc in scores.items()}
    best = max(gains, key=gains.get)
    s["adjust"] = OPTIONS[best] if gains[best] >= MIN_GAIN else []
    adjust_tests.append({"stat": stat, **{f"{k} gain %": round(v, 2) for k, v in gains.items() if k != "none"},
                         "chosen": best if s["adjust"] else "none"})
    print(f"  {stat:<16} " + "  ".join(f"{k}: {v:+.2f}%" for k, v in gains.items() if k != "none")
          + f"  -> use {best if s['adjust'] else 'none'}")

# ---------- Step 2: test once on 2025 ----------
print("\n2025 TEST SEASON (never used for tuning)")
print(f"{'Stat':<16} {'Player-games':>12} {'Model Brier':>12} {'Last-10 Brier':>14} {'Improvement':>12}")
results, cal_p, cal_y = [], [], []
for stat, s in settings.items():
    probs, base, hits, n, factors = evaluate(stat, 2025, [2021, 2022, 2023, 2024], s["half_life"], s["prior_games"],
                                             s["adjust"])
    m, b = brier(probs, hits), brier(base, hits)
    results.append({"stat": stat, "player_games": n, "model_brier": round(m, 4), "last10_brier": round(b, 4),
                    "improvement_pct": round(100 * (b - m) / b, 1)})
    print(f"{stat:<16} {n:>12,} {m:>12.4f} {b:>14.4f} {100 * (b - m) / b:>11.1f}%")
    cal_p.append(probs.ravel())
    cal_y.append(hits.ravel())

# ---------- Calibration ----------
p, y = np.concatenate(cal_p), np.concatenate(cal_y)
bins = np.linspace(0, 1, 11)
idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
calib = pd.DataFrame({"predicted": pd.Series(p).groupby(idx).mean() * 100,
                      "actual": pd.Series(y).groupby(idx).mean() * 100,
                      "count": pd.Series(p).groupby(idx).size()}).round(1)
print("\nCALIBRATION, 2025 (all stats and lines)")
print(calib.to_string())

os.makedirs("results", exist_ok=True)
pd.DataFrame(results).to_csv("results/backtest_2025.csv", index=False)
pd.DataFrame(adjust_tests).to_csv("results/adjustment_tests_2024.csv", index=False)
calib.to_csv("results/calibration_2025.csv")
with open("results/settings.json", "w") as f:
    json.dump(settings, f, indent=2)

plt.figure(figsize=(6, 6))
plt.plot([0, 100], [0, 100], "--", color="gray", label="Perfect")
plt.plot(calib["predicted"], calib["actual"], "o-", label="Model")
plt.xlabel("Predicted chance (%)")
plt.ylabel("Actually happened (%)")
plt.title("Calibration, 2025 Test Season")
plt.legend()
plt.tight_layout()
plt.savefig("results/calibration_2025.png")
print("\nSaved results to the results folder")
