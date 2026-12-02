# cse158r_assignment2

## Files
- `workbook.ipynb` / `workbook.html`: main submission (task, data, models, evaluation).
- `eda_draft.ipynb`: extra EDA on draft mechanics: bans and ban targeting, first selection (2026), Fearless Draft, flex picks and counterpicks.
- `eda_meta_players.ipynb`: extra EDA on meta speed (popularity half-life sweep), league similarity, player pools, novel picks, comfort vs. win rate, bot-support synergy.
- The EDA notebooks are self-contained; their first run builds and caches the cleaned games table at `data/games.pkl`.

## Setup
```
python3 -m venv .venv && .venv/bin/pip install pandas numpy matplotlib scikit-learn jupyter gdown
mkdir -p data
.venv/bin/gdown 1v6LRphp2kYciU4SXp0PCjEMuev1bDejc -O data/2025.csv   # Oracle's Elixir 2025
.venv/bin/gdown 1hnpbrUpBMS1TZI7IovfpKeZfWJH1Aptm -O data/2026.csv   # Oracle's Elixir 2026
```
