# NFL Stat Probabilities

A Python website that shows how likely any current NFL player is to reach a stat line in his next game, like **60+ receiving yards** or **250+ passing yards**.

## About This Project

Pick a player and a stat, and the site shows the chance of reaching each line, the player's recent games, his history against his next opponent (pulled from the live NFL schedule), and how the model compares to the common "hit rate in his last 10 games" approach. The model uses every NFL game since 2021, updates automatically during the season, and was tested on the full 2025 season before being used for 2026.

![Website screenshot](results/screenshot.png)

## How It Works

1. **Typical level.** For each player, the model estimates what he usually gets using only games he has already played. Recent games count more, and players with only a few games are blended toward their position's average.
2. **Game-to-game swings.** Players don't hit their average every week. The model learns how much games swing around a player's typical level from thousands of games since 2021, separately for each position and for players at different levels.
3. **Probability.** Combining the two gives the chance of reaching each line.

Stats covered: passing yards, completions, rushing yards, carries, receiving yards, and receptions.

## 2025 Test Results

Settings were tuned on 2024, game-to-game swings were learned from 2021-2024, and the model was then tested **once** on the full 2025 season. It was compared to the "last 10 games hit rate" (the share of a player's last 10 games that reached the line).

| Stat | Player-games tested | Model Brier | Last-10 hit rate Brier | Improvement |
|---|---|---|---|---|
| Passing yards | 506 | 0.1589 | 0.1701 | 6.5% |
| Completions | 502 | 0.1618 | 0.1782 | 9.2% |
| Rushing yards | 1,118 | 0.1262 | 0.1359 | 7.1% |
| Carries | 859 | 0.1236 | 0.1367 | 9.6% |
| Receiving yards | 2,379 | 0.1303 | 0.1400 | 7.0% |
| Receptions | 2,416 | 0.1296 | 0.1380 | 6.1% |

The Brier score measures how close predicted probabilities were to what actually happened (lower is better). The model beat the last-10 hit rate on every stat.

**Calibration:** when the model said a line had about a 25% chance, it happened 24.5% of the time; at 45%, 45.8%; at 85%, 87.0%.

![Calibration](results/calibration_2025.png)

## Why Not Just Use "Last 10 Games Hit Rate"?

It's the most common way people judge player props, but with only 10 games, one big or quiet week swings the number a lot, and it often says 0% or 100% even though nothing in football is certain. The model uses more games, weights recent ones more, and stays realistic.

## Things I Learned

- **Regression to the mean is real.** Players on hot streaks usually cool off. Among the top 10% of receivers by recent average, the model's projections were lower than their recent averages, and their actual games matched the model.
- **Workload changes fast.** For carries, the best setting reacted very quickly to recent games, which makes sense because a running back's role can change week to week.
- **Picking the test set matters.** An early version chose which games to test using the model's own estimates, which made results look better than they were. The final test picks games by each player's plain recent average, so every setting is graded on the same games.

## Roadmap

- [x] Probability model for six stats
- [x] Backtest on 2025 with calibration
- [x] Website with live data
- [x] History vs next opponent (shown for context)
- [ ] Opponent defense adjustment in the probabilities
- [ ] Home/away and weather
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
| `results/` | Test results, calibration chart, chosen settings, and screenshot |

## Data

Weekly player stats from [nflverse](https://github.com/nflverse/nflverse-data). This is a research project, not betting advice.
