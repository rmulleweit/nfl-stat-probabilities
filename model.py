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


# Only the columns the model and website use (the full file has about 150), to keep memory low
KEEP_COLUMNS = ["player_id", "player_display_name", "position", "team", "opponent_team", "season", "week",
                "season_type", "game_id"] + [column for column, _ in STATS.values()]


def load_data(years, local_folder=None):
    """Weekly player stats from nflverse (or a local copy)."""
    frames = []
    for y in years:
        path = f"{local_folder}/stats_player_week_{y}.parquet" if local_folder else DATA_URL.format(year=y)
        frames.append(pd.read_parquet(path, columns=KEEP_COLUMNS))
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


# ---------------- Game conditions: home/away and weather ----------------
# Stadium locations, used for weather forecasts and past rain/snow
STADIUMS = {
    "ARI": (33.528, -112.263), "ATL": (33.755, -84.401), "BAL": (39.278, -76.623), "BUF": (42.774, -78.787),
    "CAR": (35.226, -80.853), "CHI": (41.862, -87.617), "CIN": (39.096, -84.516), "CLE": (41.506, -81.700),
    "DAL": (32.747, -97.095), "DEN": (39.744, -105.020), "DET": (42.340, -83.046), "GB": (44.501, -88.062),
    "HOU": (29.685, -95.411), "IND": (39.760, -86.164), "JAX": (30.324, -81.637), "KC": (39.049, -94.484),
    "LA": (33.954, -118.339), "LAC": (33.954, -118.339), "LV": (36.091, -115.183), "MIA": (25.958, -80.239),
    "MIN": (44.974, -93.258), "NE": (42.091, -71.264), "NO": (29.951, -90.081), "NYG": (40.814, -74.075),
    "NYJ": (40.814, -74.075), "PHI": (39.901, -75.168), "PIT": (40.447, -80.016), "SEA": (47.595, -122.332),
    "SF": (37.403, -121.970), "TB": (27.976, -82.503), "TEN": (36.167, -86.771), "WAS": (38.908, -76.865),
}

WINDY_MPH = 15     # wind at or above this counts as windy
COLD_F = 35        # temperature at or below this counts as cold
RAIN_IN = 0.1      # rain over the first 4 hours from kickoff, in inches, at or above this counts as rainy
SNOW_IN = 0.1      # snow over the first 4 hours from kickoff, in inches, at or above this counts as snowy


def weather_group(roof, temp, wind, precip=None, snow=None):
    """indoor, snow, rain, windy, cold, outdoor (normal), or unknown (no weather reported)."""
    roof, temp, wind = pd.Series(roof).reset_index(drop=True), pd.Series(temp).reset_index(drop=True), \
        pd.Series(wind).reset_index(drop=True)
    n = len(roof)
    precip = pd.Series(precip if precip is not None else [np.nan] * n).reset_index(drop=True)
    snow = pd.Series(snow if snow is not None else [np.nan] * n).reset_index(drop=True)
    return np.select([roof.isin(["dome", "closed"]), snow >= SNOW_IN, precip >= RAIN_IN, wind >= WINDY_MPH,
                      temp <= COLD_F, temp.notna() | precip.notna()],
                     ["indoor", "snow", "rain", "windy", "cold", "outdoor"], "unknown")


def add_precip(games, path="weather/game_precip.csv"):
    """Add rain and snow totals (first 4 hours from kickoff) to past outdoor games."""
    precip = pd.read_csv(path)
    return games.merge(precip, on="game_id", how="left")


def game_conditions(rows, games):
    """Home or away, and the weather group, for every game in rows."""
    cols = ["game_id", "home_team", "roof", "temp", "wind"] + [c for c in ("precip_in", "snow_in") if c in games]
    info = rows[["game_id", "team"]].merge(games[cols], on="game_id", how="left")
    home = np.where(info["team"] == info["home_team"], "home", "away")
    weather = weather_group(info["roof"], info["temp"], info["wind"], info.get("precip_in"), info.get("snow_in"))
    return {"home": pd.Series(home, index=rows.index), "weather": pd.Series(weather, index=rows.index)}


def learn_factors(rows, conditions, use, train_mask):
    """How much each condition changes a stat, learned from the training games only.

    factor = (total actual / total expected in that group) / (same for all games).
    For example, a factor of 0.85 for windy games means 15% fewer yards than usual.
    """
    factors = {}
    train = train_mask & (rows["games_before"] >= 1)
    overall = rows.loc[train, "actual"].sum() / rows.loc[train, "expected"].sum()
    for name in use:
        groups = conditions[name][train]
        sub = rows[train]
        f = (sub.groupby(groups)["actual"].sum() / sub.groupby(groups)["expected"].sum()) / overall
        factors[name] = {k: float(v) for k, v in f.items()}
        if name == "weather":
            # Normal outdoor weather is the baseline (no change); the others are compared to it
            base = factors[name].get("outdoor", 1.0)
            factors[name] = {k: v / base for k, v in factors[name].items()}
            factors[name]["unknown"] = 1.0      # no weather info: treated like normal weather
    return factors


def apply_factors(rows, conditions, factors):
    """Multiply each game's expected value by its condition factors."""
    adj = np.ones(len(rows))
    for name, f in factors.items():
        adj *= conditions[name].map(f).fillna(1.0).to_numpy()
    out = rows.copy()
    out["expected"] = out["expected"] * adj
    return out
