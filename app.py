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

SCHEDULE_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
TEAM_NAMES = {
    "ARI": "Arizona Cardinals", "ATL": "Atlanta Falcons", "BAL": "Baltimore Ravens", "BUF": "Buffalo Bills",
    "CAR": "Carolina Panthers", "CHI": "Chicago Bears", "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns",
    "DAL": "Dallas Cowboys", "DEN": "Denver Broncos", "DET": "Detroit Lions", "GB": "Green Bay Packers",
    "HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars", "KC": "Kansas City Chiefs",
    "LA": "Los Angeles Rams", "LAC": "Los Angeles Chargers", "LV": "Las Vegas Raiders", "MIA": "Miami Dolphins",
    "MIN": "Minnesota Vikings", "NE": "New England Patriots", "NO": "New Orleans Saints", "NYG": "New York Giants",
    "NYJ": "New York Jets", "PHI": "Philadelphia Eagles", "PIT": "Pittsburgh Steelers", "SEA": "Seattle Seahawks",
    "SF": "San Francisco 49ers", "TB": "Tampa Bay Buccaneers", "TEN": "Tennessee Titans", "WAS": "Washington Commanders",
}


@st.cache_data(ttl=6 * 60 * 60)
def load_schedule():
    """This season's schedule, used to find each team's next opponent."""
    path = "data/games.csv" if LOCAL else SCHEDULE_URL
    sched = pd.read_csv(path, usecols=["season", "game_type", "week", "gameday", "away_team", "home_team", "home_score"])
    return sched[sched["season"] == CURRENT_SEASON]


def next_game(team):
    """The team's next unplayed game: opponent, week, date, and home or away."""
    sched = load_schedule()
    upcoming = sched[((sched["home_team"] == team) | (sched["away_team"] == team)) & sched["home_score"].isna()]
    if upcoming.empty:
        return None
    g = upcoming.sort_values("gameday").iloc[0]
    home = g["home_team"] == team
    return {"opponent": g["away_team"] if home else g["home_team"], "week": int(g["week"]),
            "date": pd.to_datetime(g["gameday"]).strftime("%a %b %-d"), "where": "vs" if home else "at"}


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
st.markdown(f"""
<div style="background: linear-gradient(90deg, #0B2545 0%, #13315C 70%, #D50A0A 100%);
            padding: 1.4rem 1.6rem; border-radius: 12px; margin-bottom: 1rem;">
  <h1 style="color: white; margin: 0; padding: 0;">🏈 NFL Stat Probabilities</h1>
  <p style="color: #DCE6F2; margin: 0.5rem 0 0 0; font-size: 1.05rem;">
    Pick a player and a stat to see how likely he is to reach each line in his next game.
    Includes every game played so far in the {CURRENT_SEASON} season (through Week {last_week}).
  </p>
</div>
""", unsafe_allow_html=True)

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
    bars = alt.Chart(chart_df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("Line:N", sort=None, title=None),
        y=alt.Y("Chance:Q", title="Chance (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Chance:Q", legend=None,
                        scale=alt.Scale(domain=[0, 50, 100], range=["#D50A0A", "#F2B134", "#1E8449"])))
    labels_layer = alt.Chart(chart_df).mark_text(dy=-8, color="#0B2545").encode(
        x=alt.X("Line:N", sort=None), y="Chance:Q", text=alt.Text("Chance:Q", format=".0f"))
    st.altair_chart(bars + labels_layer, width="stretch")
    st.caption("Green = likely, yellow = about a coin flip, red = unlikely.")
    st.dataframe(result, hide_index=True, width="stretch")

    custom = st.number_input("Check your own line", min_value=0.0, value=float(center), step=0.5)
    p_custom = model.prob_at_least(expected, info["position"], [custom], table)[0]
    st.write(f"**{p_custom * 100:.1f}%** chance of {custom:g}+ {unit}")

    st.subheader("Last 10 games")
    log = recent[["season", "week", "opponent_team", column]].copy()
    log["Game"] = log["season"].astype(str) + " Wk " + log["week"].astype(str) + " vs " + log["opponent_team"]
    game_chart = alt.Chart(log).mark_bar(color="#13315C", cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("Game:N", sort=None, title=None), y=alt.Y(f"{column}:Q", title=stat))
    rule = alt.Chart(pd.DataFrame({"y": [proj]})).mark_rule(color="#D50A0A", strokeDash=[6, 4], size=2).encode(y="y:Q")
    st.altair_chart(game_chart + rule, width="stretch")
    st.caption("Red dashed line = the model's projection for his next game.")

    # ---------- History vs an opponent ----------
    st.subheader("History vs opponent")
    upcoming = next_game(info["team"])
    teams = sorted(TEAM_NAMES)
    default_opp = upcoming["opponent"] if upcoming else teams[0]
    if upcoming:
        st.write(f"Next game: **Week {upcoming['week']}, {upcoming['where']} {TEAM_NAMES[upcoming['opponent']]}** "
                 f"({upcoming['date']})")
    opp = st.selectbox("Opponent", teams, index=teams.index(default_opp), format_func=lambda t: TEAM_NAMES[t])

    vs = games[games["opponent_team"] == opp]
    if vs.empty:
        st.info(f"{info['player_display_name']} hasn't played the {TEAM_NAMES[opp]} since 2021.")
    else:
        all_avg = games[column].mean()
        vs_avg = vs[column].mean()
        m1, m2, m3 = st.columns(3)
        m1.metric(f"Games vs {opp}", len(vs))
        m2.metric(f"Average vs {opp}", f"{vs_avg:.1f}")
        m3.metric("Average in all games", f"{all_avg:.1f}", help="Every game since 2021")

        hist = vs[["season", "week", "team", column]].copy()
        hist["Game"] = hist["season"].astype(str) + " Wk " + hist["week"].astype(str)
        hist_chart = alt.Chart(hist).mark_bar(color="#4A7BB7", cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("Game:N", sort=None, title=None),
            y=alt.Y(f"{column}:Q", title=stat),
            tooltip=["Game", alt.Tooltip("team:N", title="Played for"), alt.Tooltip(f"{column}:Q", title=stat)])
        avg_rule = alt.Chart(pd.DataFrame({"y": [all_avg]})).mark_rule(color="#7f8c8d", strokeDash=[6, 4]).encode(y="y:Q")
        st.altair_chart(hist_chart + avg_rule, width="stretch")
        st.caption(f"Gray dashed line = his average in all games since 2021. "
                   f"{'Only ' + str(len(vs)) + ' game' + ('s' if len(vs) > 1 else '') + ', so treat this as context. ' if len(vs) < 5 else ''}"
                   f"These games are not used to change the probabilities above.")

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
