# NFL Stat Probabilities

A Python website that shows how likely any current NFL player is to reach a stat line in his next game, like **60+ receiving yards** or **250+ passing yards**.

## About This Project

Pick a player and a stat, and the site shows the chance of reaching each line (adjusted for home/away and the weather forecast), the player's recent games, his history against his next opponent (pulled from the live NFL schedule), and how the model compares to the common "hit rate in his last 10 games" approach. The model uses every NFL game since 2021, updates automatically during the season, and was tested on the full 2025 season before being used for 2026.

![Website screenshot](results/screenshot.png)

## How It Works

1. **Typical level.** For each player, the model estimates what he usually gets using only games he has already played. Recent games count more, and players with only a few games are blended toward their position's average.
2. **Game-to-game swings.** Players don't hit their average every week. The model learns how much games swing around a player's typical level from thousands of games since 2021, separately for each position and for players at different levels.
3. **Home/away and weather.** The typical level is adjusted for his next game. Normal outdoor weather is the baseline (no change). Players get a little more at home and in domes, and strong wind (15+ mph) cuts passing yards by about 14%. Weather for outdoor games comes from the [Open-Meteo](https://open-meteo.com) forecast. Each adjustment is only used for a stat if it improved the 2024 validation season by at least 0.1%.
4. **Probability.** Combining these gives the chance of reaching each line.
5. **Rain and snow (shown separately).** When the forecast has rain or snow, the site adds a box with a rain- or snow-adjusted projection and a "With rain" column in the table. It isn't part of the main numbers (see below).

Stats covered: passing yards, completions, rushing yards, carries, receiving yards, and receptions.

## 2025 Test Results

Settings were tuned on 2024, game-to-game swings were learned from 2021-2024, and the model was then tested **once** on the full 2025 season. It was compared to the "last 10 games hit rate" (the share of a player's last 10 games that reached the line).

| Stat | Player-games tested | Model Brier | Last-10 hit rate Brier | Improvement |
|---|---|---|---|---|
| Passing yards | 506 | 0.1563 | 0.1701 | 8.1% |
| Completions | 502 | 0.1597 | 0.1782 | 10.4% |
| Rushing yards | 1,118 | 0.1262 | 0.1359 | 7.2% |
| Carries | 859 | 0.1236 | 0.1367 | 9.6% |
| Receiving yards | 2,379 | 0.1297 | 0.1400 | 7.3% |
| Receptions | 2,416 | 0.1300 | 0.1380 | 5.8% |

The Brier score measures how close predicted probabilities were to what actually happened (lower is better). The model beat the last-10 hit rate on every stat.

**Calibration:** when the model said a line had about a 25% chance, it happened 24.4% of the time; at 45%, 45.7%; at 85%, 86.7%.

### Rain and snow

Rain and snow totals for 955 past outdoor games come from the [Open-Meteo historical archive](https://open-meteo.com) (first 4 hours from kickoff). A game counts as rainy or snowy with 0.1+ inches.

| Stat | Rain (59 games) | Snow (21 games) |
|---|---|---|
| Passing yards | -9% | -9% |
| Completions | -6% | -11% |
| Receiving yards | -9% | -9% |
| Receptions | -6% | -10% |
| Rushing yards | -2% | +20% |
| Carries | +2% | +5% |

Compared to normal outdoor weather, 2021-2025. Snow has only 21 games, so its numbers are rough.

### Home/away and weather

| Stat | Home/away (2024) | Weather (2024) | Both (2024) | Used | Change on 2025 |
|---|---|---|---|---|---|
| Passing yards | -0.44% | +0.41% | +0.76% | Both | +1.7% |
| Completions | +0.15% | +0.16% | +0.70% | Both | +1.3% |
| Rushing yards | +0.20% | 0.00% | +0.18% | Home/away | 0.0% |
| Carries | -0.09% | +0.09% | -0.19% | Neither | none |
| Receiving yards | +0.03% | +0.07% | +0.24% | Both | +0.4% |
| Receptions | +0.15% | -0.25% | -0.16% | Home/away | -0.3% |

Choices were made on 2024 only. On 2025 they helped passing the most, since wind matters most for throwing. Receptions got slightly worse, which I kept in the results instead of changing the choice after seeing the test season.

![Calibration](results/calibration_2025.png)

## Why Not Just Use "Last 10 Games Hit Rate"?

It's the most common way people judge player props, but with only 10 games, one big or quiet week swings the number a lot, and it often says 0% or 100% even though nothing in football is certain. The model uses more games, weights recent ones more, and stays realistic.

## Things I Learned

- **Regression to the mean is real.** Players on hot streaks usually cool off. Among the top 10% of receivers by recent average, the model's projections were lower than their recent averages, and their actual games matched the model.
- **Workload changes fast.** For carries, the best setting reacted very quickly to recent games, which makes sense because a running back's role can change week to week.
- **Rain is real but inconsistent.** Rain lowered passing yards about 9% on average, but by season it was -20% (2021), +2% (2022), -20% (2023), +1% (2024), and -8% (2025). Since 2024 was a near-zero year, adding rain made the 2024 test slightly worse, so I show it as a separate rain-adjusted projection instead of putting it in the main numbers.
- **Weather mostly matters for passing.** In games with 15+ mph wind, passing yards were about 14% lower than expected, but rushing barely changed.
- **Picking the test set matters.** An early version chose which games to test using the model's own estimates, which made results look better than they were. The final test picks games by each player's plain recent average, so every setting is graded on the same games.

## Roadmap

- [x] Probability model for six stats
- [x] Backtest on 2025 with calibration
- [x] Website with live data
- [x] History vs next opponent (shown for context)
- [ ] Opponent defense adjustment in the probabilities
- [x] Home/away and weather
- [x] Rain and snow forecast (shown as a separate projection)
- [ ] Touchdowns and combined stats (rushing + receiving yards)

## How to Run

```
pip3 install -r requirements.txt
streamlit run app.py          # opens the website in your browser
python3 backtest.py           # re-runs the 2025 test (about 1 minute)
```

The site downloads the latest data from nflverse automatically and refreshes every 6 hours.

## Files

| File | What it does |
|---|---|
| `app.py` | The website (Streamlit) |
| `model.py` | The probability model: typical level, game-to-game swings, and chances |
| `backtest.py` | Tunes settings on 2024 and tests on 2025 |
| `get_weather.py` | Downloads past rain and snow for outdoor games into `weather/game_precip.csv` |
| `weather/` | Rain and snow totals for past outdoor games |
| `results/` | Test results, home/away and weather tests, calibration chart, chosen settings, and screenshot |

## Data

Weekly player stats and schedules from [nflverse](https://github.com/nflverse/nflverse-data). Weather forecasts from [Open-Meteo](https://open-meteo.com). This is a research project, not betting advice.
