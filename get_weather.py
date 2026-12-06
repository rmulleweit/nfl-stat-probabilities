"""Rain and snow for past outdoor NFL games, from the Open-Meteo historical weather archive.

For each outdoor home game since 2021, adds up the rain and snow (inches) over the first 4 hours from kickoff.
Writes weather/game_precip.csv, which the website uses for its rain/snow box.

Run: python3 get_weather.py
"""
import json
import time
import urllib.request

import pandas as pd

from model import STADIUMS

GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
ARCHIVE = ("https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
           "&start_date={start}&end_date={end}&hourly=precipitation,snowfall"
           "&precipitation_unit=inch&timezone=America%2FNew_York")

games = pd.read_csv(GAMES_URL)
games = games[(games["season"] >= 2021) & games["home_score"].notna()
              & games["roof"].isin(["outdoors", "open"]) & (games["location"] == "Home")]

rows = []
for team, team_games in games.groupby("home_team"):
    lat, lon = STADIUMS[team]
    url = ARCHIVE.format(lat=lat, lon=lon, start=team_games["gameday"].min(), end=team_games["gameday"].max())
    with urllib.request.urlopen(url, timeout=60) as r:
        hourly = json.load(r)["hourly"]
    index = {t: i for i, t in enumerate(hourly["time"])}
    for g in team_games.itertuples():
        i = index.get(f"{g.gameday}T{str(g.gametime)[:2]}:00")
        if i is None:
            continue
        precip = [x for x in hourly["precipitation"][i:i + 4] if x is not None]
        snow = [x for x in hourly["snowfall"][i:i + 4] if x is not None]
        if precip:
            rows.append({"game_id": g.game_id, "precip_in": round(sum(precip), 3), "snow_in": round(sum(snow), 2)})
    print(f"{team}: {len(team_games)} games")
    time.sleep(20)      # the free archive limits how much can be downloaded per minute

pd.DataFrame(rows).to_csv("weather/game_precip.csv", index=False)
print(f"Saved {len(rows)} games to weather/game_precip.csv")
