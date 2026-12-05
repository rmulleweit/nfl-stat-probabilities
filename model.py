# NFL Stat Probability Model
# How likely is a player to reach a stat line (for example, 60+ receiving yards)?
#
# Two pieces:
#   1. Expected value: what the player usually gets, from his previous games only.
#      Recent games count more, and players with few games are pulled toward
#      the average for their position.
#   2. Spread: how much real games swing around that expected value.
#      Learned from thousands of past games for players at a similar level.

import numpy as np
import pandas as pd

DATA_URL = "https://github.com/nflverse/nflverse-data/releases/download/stats_player/stats_player_week_{year}.parquet"

# Stat name shown on the site -> column in the data, and the positions it applies to
STATS = {
    "Passing yards": ("passing_yards", ["QB"]),
    "Completions": ("completions", ["QB"]),
    "Rushing yards": ("rushing_yards", ["RB", "QB"]),
    "Carries": ("carries", ["RB", "QB"]),
    "Receiving yards": ("receiving_yards", ["WR", "TE", "RB"]),
    "Receptions": ("receptions", ["WR", "TE", "RB"]),
}

HALF_LIFE = 8      # a game 8 games ago counts half as much as the most recent one
PRIOR_GAMES = 3    # every player starts with 3 "average" games blended in
N_BINS = 6         # spread is learned separately for 6 levels of expected value


def load_data(years, local_folder=None):
    """Weekly player stats from nflverse (or a local copy)."""
    frames = []
    for y in years:
        path = f"{local_folder}/stats_player_week_{y}.parquet" if local_folder else DATA_URL.format(year=y)
        frames.append(pd.read_parquet(path))
    df = pd.concat(frames, ignore_index=True)
    df = df[df["player_id"].notna() & df["position"].notna()]
    df = df[df["season_type"].isin(["REG", "POST"])]
    df["order"] = df["season"] * 100 + df["week"] + np.where(df["season_type"] == "POST", 50, 0)
    return df.sort_values(["player_id", "order"]).reset_index(drop=True)


def add_expected(df, column, positions, half_life=HALF_LIFE, prior_games=PRIOR_GAMES, prior=None):
    """For every game, the player's expected value using ONLY his earlier games."""
    rows = df[df["position"].isin(positions)].copy()
    if prior is None:
        prior = rows.groupby("position")[column].mean().to_dict()
    decay = 0.5 ** (1 / half_life)

    expected = np.empty(len(rows))
    games_before = np.empty(len(rows))
    values = rows[column].fillna(0).to_numpy(float)
    players = rows["player_id"].to_numpy()
    pos = rows["position"].to_numpy()

    total, weight, count, current = 0.0, 0.0, 0, None
    for i in range(len(rows)):
        if players[i] != current:                       # new player: reset
            total, weight, count, current = 0.0, 0.0, 0, players[i]
        p = prior[pos[i]]
        expected[i] = (total + prior_games * p) / (weight + prior_games)
        games_before[i] = count
        total = total * decay + values[i]                # then learn from this game
        weight = weight * decay + 1
        count += 1

    rows["expected"] = expected
    rows["games_before"] = games_before
    rows["actual"] = values
    return rows, prior


def build_spread(train_rows):
    """Learn how games swing around the expected value.

    For each position and level of expected value, store the ratios actual / expected.
    """
    table = {}
    for position, grp in train_rows[train_rows["games_before"] >= 1].groupby("position"):
        edges = np.quantile(grp["expected"], np.linspace(0, 1, N_BINS + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        bins = np.digitize(grp["expected"], edges[1:-1])
        ratios = {b: np.sort((grp["actual"] / grp["expected"]).to_numpy()[bins == b]) for b in range(N_BINS)}
        table[position] = {"edges": edges, "ratios": ratios}
    return table


def prob_at_least(expected, position, thresholds, table):
    """Chance the player reaches each threshold (for example 50+ yards)."""
    t = table[position]
    b = int(np.digitize([expected], t["edges"][1:-1])[0])
    ratios = t["ratios"][b]
    needed = np.asarray(thresholds, float) / max(expected, 1e-6)
    # share of historical games at least this far above the expected value
    return 1 - np.searchsorted(ratios, needed, side="left") / len(ratios)


def projection(expected, position, table):
    """The model's middle outcome: half the time he gets more, half the time less."""
    t = table[position]
    b = int(np.digitize([expected], t["edges"][1:-1])[0])
    return expected * float(np.median(t["ratios"][b]))


def current_expected(df, column, positions, prior, half_life=HALF_LIFE, prior_games=PRIOR_GAMES):
    """Expected value for each player's NEXT game, using all games so far."""
    rows = df[df["position"].isin(positions)]
    decay = 0.5 ** (1 / half_life)
    out = {}
    for pid, grp in rows.groupby("player_id", sort=False):
        vals = grp[column].fillna(0).to_numpy(float)
        w = decay ** np.arange(len(vals) - 1, -1, -1)
        p = prior[grp["position"].iloc[-1]]
        out[pid] = (np.sum(w * vals) + prior_games * p) / (np.sum(w) + prior_games)
    return out
