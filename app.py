# NFL Stat Probability - website
# Pick a current NFL player and a stat, and see how likely he is to reach each line.
#
# Run on your computer:  streamlit run app.py

import json
import os
import urllib.request
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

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




@st.cache_resource(ttl=6 * 60 * 60)     # one shared copy for every visitor (read-only)
def load_games():
    """Every NFL game since 2021: home team, roof, and weather. Also used to find each team's next game."""
    path = "data/games.csv" if LOCAL else SCHEDULE_URL
    cols = ["game_id", "season", "game_type", "week", "gameday", "gametime", "away_team", "home_team", "home_score",
            "location", "roof", "temp", "wind"]
    games = pd.read_csv(path, usecols=cols)
    return games[games["season"] >= SEASONS[0]]


HEADERS = {"User-Agent": "nfl-stat-probabilities (github.com/rmulleweit/nfl-stat-probabilities)"}


def fetch_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=10) as r:
        return json.load(r)


def forecast_open_meteo(lat, lon, day, kickoff):
    """Main forecast source: Open-Meteo, hourly, in °F, mph and inches."""
    url = (f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
           f"&hourly=temperature_2m,wind_speed_10m,precipitation,snowfall&temperature_unit=fahrenheit"
           f"&wind_speed_unit=mph&precipitation_unit=inch"
           f"&timezone=America%2FNew_York&start_date={day}&end_date={day}")
    hourly = fetch_json(url)["hourly"]
    i = hourly["time"].index(f"{day}T{kickoff[:2]}:00")
    return {"source": "Open-Meteo", "temp": hourly["temperature_2m"][i], "wind": hourly["wind_speed_10m"][i],
            "precip": sum(x or 0 for x in hourly["precipitation"][i:i + 4]),
            "snow": sum(x or 0 for x in hourly["snowfall"][i:i + 4])}


def forecast_met_no(lat, lon, day, kickoff):
    """Backup forecast source: the Norwegian Meteorological Institute (met.no), in °C, m/s and mm."""
    data = fetch_json(f"https://api.met.no/weatherapi/locationforecast/2.0/compact?lat={lat:.3f}&lon={lon:.3f}")
    start = datetime.fromisoformat(f"{day}T{kickoff[:2]}:00").replace(tzinfo=ZoneInfo("America/New_York"))
    start = start.astimezone(timezone.utc)
    steps = [(datetime.fromisoformat(t["time"].replace("Z", "+00:00")), t["data"]) for t in data["properties"]["timeseries"]]
    before = [s for s in steps if s[0] <= start]
    if not before or start - before[-1][0] > timedelta(hours=6):
        raise ValueError("game is too far out for the met.no forecast")
    at_kickoff = before[-1][1]
    window = [d for t, d in steps if start <= t < start + timedelta(hours=4)]
    if window and all("next_1_hours" in d for d in window):
        mm = sum(d["next_1_hours"]["details"].get("precipitation_amount", 0) for d in window)
    else:       # only 6-hour totals this far out: use 4/6 of the block that holds kickoff
        mm = at_kickoff["next_6_hours"]["details"].get("precipitation_amount", 0) * 4 / 6
    temp_c = at_kickoff["instant"]["details"]["air_temperature"]
    precip = mm / 25.4
    return {"source": "met.no", "temp": temp_c * 9 / 5 + 32, "wind": at_kickoff["instant"]["details"]["wind_speed"] * 2.237,
            "precip": precip, "snow": precip * 10 if temp_c <= 0 else 0.0}   # about 10 in of snow per inch of water


@st.cache_data(ttl=3 * 60 * 60, show_spinner=False)
def get_forecast(team, day, kickoff):
    """Temperature (°F) and wind (mph) at kickoff, plus rain and snow (inches) over the first 4 hours.
    Tries Open-Meteo, then met.no. A failure raises an error, so it isn't saved and is tried again next time."""
    lat, lon = model.STADIUMS[team]
    try:
        return forecast_open_meteo(lat, lon, day, kickoff)
    except Exception:
        return forecast_met_no(lat, lon, day, kickoff)


def next_game(team):
    """The team's next unplayed game: opponent, week, date, home or away, and weather."""
    sched = load_games()
    sched = sched[sched["season"] == CURRENT_SEASON]
    upcoming = sched[((sched["home_team"] == team) | (sched["away_team"] == team)) & sched["home_score"].isna()]
    if upcoming.empty:
        return None
    g = upcoming.sort_values("gameday").iloc[0]
    home = g["home_team"] == team
    game = {"opponent": g["away_team"] if home else g["home_team"], "week": int(g["week"]),
            "date": pd.to_datetime(g["gameday"]).strftime("%a %b %-d"), "where": "vs" if home else "at",
            "home": "home" if home else "away", "temp": None, "wind": None, "wet": None}

    # Weather: indoors, a forecast for outdoor games, or unknown (retractable roof, neutral site, too far out)
    if g["roof"] in ("dome", "closed"):
        game["weather"], game["weather_text"] = "indoor", "Indoors"
    elif g["roof"] == "outdoors" and g["location"] == "Home":
        try:
            fc = get_forecast(g["home_team"], g["gameday"], str(g["gametime"]))
        except Exception:
            fc = None
        if fc:
            game.update({k: v for k, v in fc.items() if k != "source"})
            game["weather"] = str(model.weather_group(["outdoors"], [fc["temp"]], [fc["wind"]])[0])
            game["weather_text"] = f"Outdoors, {fc['temp']:.0f}°F, wind {fc['wind']:.0f} mph (forecast from {fc['source']})"
            # Rain or snow is shown separately, not in the main numbers (see the rain/snow box)
            if fc.get("snow") is not None and fc["snow"] >= model.SNOW_IN:
                game["wet"] = "snow"
                game["weather_text"] += f", snow about {fc['snow']:.1f} in"
            elif fc.get("precip") is not None and fc["precip"] >= model.RAIN_IN:
                game["wet"] = "rain"
                game["weather_text"] += f", rain about {fc['precip']:.2f} in"
        else:
            game["weather"], game["weather_text"] = "unknown", "Outdoors, forecast not available right now"
    else:
        game["weather"], game["weather_text"] = "unknown", "Roof or site not set yet"
    return game


@st.cache_resource(ttl=6 * 60 * 60, show_spinner="Loading NFL data...")     # one shared copy for every visitor
def load():
    """Load every game since 2021 and prepare the model for each stat. Refreshes every 6 hours."""
    df = model.load_data(SEASONS, LOCAL)
    games = load_games()
    prepared = {}
    for stat, (column, positions) in model.STATS.items():
        s = SETTINGS[stat]
        rows, prior = model.add_expected(df, column, positions, s["half_life"], s["prior_games"])
        past = rows["season"] < CURRENT_SEASON

        # Rain and snow: how much they changed this stat in past outdoor games (shown in its own box)
        wet_conditions = model.game_conditions(rows, model.add_precip(games))
        wet_factors = model.learn_factors(rows, wet_conditions, ["weather"], past)["weather"]
        wet_games = rows[past].groupby(wet_conditions["weather"][past])["game_id"].nunique()
        wet = {w: (wet_factors.get(w, 1.0), int(wet_games.get(w, 0))) for w in ("rain", "snow")}

        factors = {}
        if s["adjust"]:     # home/away and weather, only for stats where they helped in testing
            conditions = model.game_conditions(rows, games)
            factors = model.learn_factors(rows, conditions, s["adjust"], past)
            rows = model.apply_factors(rows, conditions, factors)
        table = model.build_spread(rows[past])
        expected = model.current_expected(df, column, positions, prior, s["half_life"], s["prior_games"])
        prepared[stat] = (table, expected, factors, wet)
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
    table, expected_map, factors, wet = prepared[stat]
    expected = expected_map[pid]
    base_expected = expected       # before any adjustments

    # Adjust for his next game: home or away, and the weather
    upcoming = next_game(info["team"])
    changes = []
    if upcoming:
        names = {"home": "Home game", "away": "Road game", "indoor": "Indoors", "outdoor": "Normal weather",
                 "windy": "Windy (15+ mph)", "cold": "Cold (35°F or below)"}
        for name, f in factors.items():
            factor = f.get(upcoming[name], 1.0)
            expected *= factor
            if upcoming[name] in names and abs(factor - 1) >= 0.0005:
                changes.append(f"{names[upcoming[name]]} {100 * (factor - 1):+.1f}%")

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

    if upcoming:
        note = ("Adjustments: " + ", ".join(changes)) if changes else (
            "Home/away and weather didn't improve this stat in testing, so they aren't used." if not factors
            else "No adjustments for this game.")
        st.info(f"**Next game:** Week {upcoming['week']}, {upcoming['where']} {TEAM_NAMES[upcoming['opponent']]} "
                f"({upcoming['date']})  \n**{'Home' if upcoming['home'] == 'home' else 'Away'}** · "
                f"{upcoming['weather_text']}  \n{note}")

    # Rain or snow in the forecast: a separate projection, since it wasn't consistent enough in testing
    # to go into the main numbers
    wet_expected = None
    if upcoming and upcoming["wet"]:
        wet_factor, wet_n = wet[upcoming["wet"]]
        wet_expected = base_expected * factors.get("home", {}).get(upcoming["home"], 1.0) * wet_factor
        wet_proj = model.projection(wet_expected, info["position"], table)
        kind = upcoming["wet"]
        st.warning(f"**{'🌧️ Rain' if kind == 'rain' else '❄️ Snow'} in the forecast.** In past {kind}y games "
                   f"({wet_n} games since 2021), {stat.lower()} were about {abs(100 * (wet_factor - 1)):.0f}% "
                   f"{'lower' if wet_factor < 1 else 'higher'} than expected.  \n"
                   f"**{kind.capitalize()}-adjusted projection: {wet_proj:.1f}** (vs {proj:.1f} above)  \n"
                   f"This isn't in the main numbers because the effect changes a lot from season to season, "
                   f"so it didn't pass my test. The {kind}-adjusted chances are in the table below.")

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
    if wet_expected is not None:
        wet_probs = model.prob_at_least(wet_expected, info["position"], lines, table)
        result.insert(2, f"With {upcoming['wet']}", [f"{p * 100:.0f}%" for p in wet_probs])
    st.subheader(f"Chance of reaching each line")
    chart_df = pd.DataFrame({"Line": result["Line"], "Chance": probs * 100})
    bars = alt.Chart(chart_df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("Line:N", sort=None, title=None),
        y=alt.Y("Chance:Q", title="Chance (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Chance:Q", legend=None,
                        scale=alt.Scale(domain=[0, 50, 100], range=["#D50A0A", "#F2B134", "#1E8449"])),
        tooltip=[alt.Tooltip("Line:N"), alt.Tooltip("Chance:Q", title="Chance (%)", format=".0f")])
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
    teams = sorted(TEAM_NAMES)
    default_opp = upcoming["opponent"] if upcoming else teams[0]
    opp = st.selectbox("Opponent", teams, index=teams.index(default_opp), format_func=lambda t: TEAM_NAMES[t])

    vs = games[games["opponent_team"] == opp]
    if vs.empty:
        st.info(f"No data available: {info['player_display_name']} has no games against the {TEAM_NAMES[opp]} yet.")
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

**3. Home/away and weather.** The typical level is adjusted for his next game. Players get a little more at home,
and strong wind (15+ mph) cuts passing by about 14%. Each adjustment is only used for stats where it improved
the 2024 test. The forecast for outdoor games comes from [Open-Meteo](https://open-meteo.com).

**Rain and snow (shown separately).** When rain or snow is in the forecast, a separate box shows a rain- or
snow-adjusted projection. Rain cut passing yards about 9% on average since 2021, but the effect changed a lot by
season (about 20% in 2021 and 2023, about 0% in 2022 and 2024), so it didn't pass the test to go into the main numbers.

**4. Probability.** Combining these gives the chance of reaching each line, like 60+ receiving yards.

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
    st.markdown("**Home/away and weather, tested on 2024.** Improvement in Brier score from adding each one. "
                "An adjustment is used only if it improved a stat by at least 0.1%.")
    adj = pd.read_csv("results/adjustment_tests_2024.csv")
    adj.columns = ["Stat", "Home/away (%)", "Weather (%)", "Both (%)", "Used"]
    st.dataframe(adj, hide_index=True, width="stretch")
    st.image("results/calibration_2025.png", caption="When the model says 30%, it happens about 30% of the time.")
