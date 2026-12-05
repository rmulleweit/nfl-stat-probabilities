# NFL Stat Probability - website
# Pick a current NFL player and a stat, and see how likely he is to reach each line.
#
# Run on your computer:  streamlit run app.py

import json
import os
from datetime import date

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import model

st.set_page_config(page_title="NFL Stat Probabilities", page_icon="🏈", layout="centered")

today = date.today()
CURRENT_SEASON = today.year if today.month >= 9 else today.year - 1
SEASONS = list(range(2021, CURRENT_SEASON + 1))
LOCAL = "data" if os.path.exists(f"data/stats_player_week_{CURRENT_SEASON}.parquet") else None
STEP = {"Passing yards": 25, "Completions": 2, "Rushing yards": 10, "Carries": 2,
        "Receiving yards": 10, "Receptions": 1}

with open("results/settings.json") as f:
    SETTINGS = json.load(f)


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Loading NFL data...")
def load():
    """Load every game since 2021 and prepare the model for each stat. Refreshes every 6 hours."""
    df = model.load_data(SEASONS, LOCAL)
    prepared = {}
    for stat, (column, positions) in model.STATS.items():
        s = SETTINGS[stat]
        rows, prior = model.add_expected(df, column, positions, s["half_life"], s["prior_games"])
        table = model.build_spread(rows[rows["season"] < CURRENT_SEASON])
        expected = model.current_expected(df, column, positions, prior, s["half_life"], s["prior_games"])
        prepared[stat] = (table, expected)
    return df, prepared


df, prepared = load()

# Players who have played this season, newest team listed
current = df[(df["season"] == CURRENT_SEASON) & df["position"].isin(["QB", "RB", "WR", "TE"])]
latest = current.sort_values("order").groupby("player_id").tail(1)
latest = latest.sort_values("player_display_name")
labels = {r.player_id: f"{r.player_display_name} ({r.position}, {r.team})" for r in latest.itertuples()}
last_week = int(current["week"].max())
team_last_week = current.groupby("team")["week"].max()   # each team's most recent game

# ---------------- Page ----------------
st.title("🏈 NFL Stat Probabilities")
st.write(f"Pick a player and a stat to see how likely he is to reach each line in his next game. "
         f"Includes every game played so far in the {CURRENT_SEASON} season (through Week {last_week}).")

tab_player, tab_how, tab_accuracy = st.tabs(["Player", "How it works", "Model accuracy"])

with tab_player:
    default = next((pid for pid, lab in labels.items() if lab.startswith("Puka Nacua")), list(labels)[0])
    pid = st.selectbox("Player", list(labels), index=list(labels).index(default), format_func=labels.get)
    info = latest[latest["player_id"] == pid].iloc[0]
    options = [s for s, (_, pos) in model.STATS.items() if info["position"] in pos]
    stat = st.selectbox("Stat", options)
    column = model.STATS[stat][0]
    table, expected_map = prepared[stat]
    expected = expected_map[pid]

    games = df[df["player_id"] == pid]
    recent = games.tail(10)
    season_games = games[games["season"] == CURRENT_SEASON]

    last_played = games.iloc[-1]
    # Warn only if his team has played since his last game (he may be hurt or inactive)
    if last_played["week"] < team_last_week.get(info["team"], last_played["week"]):
        st.warning(f"{info['player_display_name']} last played in Week {int(last_played['week'])}. "
                   f"He may be injured or inactive, so check his status before using these numbers.")

    c1, c2, c3 = st.columns(3)
    proj = model.projection(expected, info["position"], table)
    c1.metric("Model projection", f"{proj:.1f}", help="The middle outcome: half the time more, half the time less")
    c2.metric(f"{CURRENT_SEASON} average", f"{season_games[column].mean():.1f}", help=f"{len(season_games)} games")
    c3.metric("Last 10 games average", f"{recent[column].mean():.1f}")

    # Lines around the expected value
    step = STEP[stat]
    center = max(step, round(proj / step) * step)
    lines = [center + step * k for k in range(-3, 4) if center + step * k >= step]
    probs = model.prob_at_least(expected, info["position"], lines, table)
    hit10 = [(recent[column] >= t).mean() for t in lines]

    unit = stat.split()[-1].lower() if "yards" in stat else stat.lower()
    result = pd.DataFrame({
        "Line": [f"{t}+ {unit}" for t in lines],
        "Chance": [f"{p * 100:.0f}%" for p in probs],
        "Last 10 hit rate": [f"{h * 100:.0f}%" for h in hit10],
    })
    st.subheader(f"Chance of reaching each line")
    chart_df = pd.DataFrame({"Line": result["Line"], "Chance": probs * 100})
    bars = alt.Chart(chart_df).mark_bar(color="#1f4e79").encode(
        x=alt.X("Line:N", sort=None, title=None),
        y=alt.Y("Chance:Q", title="Chance (%)", scale=alt.Scale(domain=[0, 100])))
    labels_layer = bars.mark_text(dy=-8).encode(text=alt.Text("Chance:Q", format=".0f"))
    st.altair_chart(bars + labels_layer, width="stretch")
    st.dataframe(result, hide_index=True, width="stretch")

    custom = st.number_input("Check your own line", min_value=0.0, value=float(center), step=0.5)
    p_custom = model.prob_at_least(expected, info["position"], [custom], table)[0]
    st.write(f"**{p_custom * 100:.1f}%** chance of {custom:g}+ {unit}")

    st.subheader("Last 10 games")
    log = recent[["season", "week", "opponent_team", column]].copy()
    log["Game"] = log["season"].astype(str) + " Wk " + log["week"].astype(str) + " vs " + log["opponent_team"]
    game_chart = alt.Chart(log).mark_bar(color="#9bb7d4").encode(
        x=alt.X("Game:N", sort=None, title=None), y=alt.Y(f"{column}:Q", title=stat))
    rule = alt.Chart(pd.DataFrame({"y": [proj]})).mark_rule(color="#c0392b", strokeDash=[6, 4]).encode(y="y:Q")
    st.altair_chart(game_chart + rule, width="stretch")
    st.caption("Red dashed line = the model's projection for his next game.")

with tab_how:
    st.markdown("""
**1. Typical level.** The model starts with what the player usually gets, using only games he has already played.
Recent games count more, and players with only a few games are pulled toward the average for their position.

**2. Game-to-game swings.** Players don't hit their average every week. A receiver who averages 70 yards might get 25 one week
and 120 the next. The model learns how much games swing for players at a similar level from every game since 2021.

**3. Probability.** Combining the two gives the chance of reaching each line, like 60+ receiving yards.

**Why not just use "hit rate in his last 10 games"?** With only 10 games, one big or quiet game moves the number a lot,
and it can say 0% or 100% even though nothing in football is certain. The model uses more information and stays realistic.

Data: weekly player stats from [nflverse](https://github.com/nflverse/nflverse-data). This is a research project, not betting advice.
""")

with tab_accuracy:
    st.markdown("Tested on the full **2025 season**, after tuning on 2024 and learning game-to-game swings from 2021-2024. "
                "Brier score measures how close the probabilities were to what happened (lower is better).")
    bt = pd.read_csv("results/backtest_2025.csv")
    bt.columns = ["Stat", "Player-games", "Model Brier", "Last-10 hit rate Brier", "Improvement (%)"]
    st.dataframe(bt, hide_index=True, width="stretch")
    st.image("results/calibration_2025.png", caption="When the model says 30%, it happens about 30% of the time.")
