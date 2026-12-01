# Predicting NFL Play Calls: Run or Pass?

ITCS-3156 (Intro to Machine Learning) final project — De'Mico Coleman, UNC Charlotte, Fall 2026.

Predicts whether an NFL offensive play will be a **run or a pass** using only pre-snap game situation
(down, distance, field position, clock, score, formation, timeouts, win probability).
Trained on the 2022 season, tested on the full 2023 season.

| Model | Test accuracy | ROC-AUC |
|---|---|---|
| Always predict pass (baseline) | 58.2% | – |
| Logistic Regression | 70.6% | 0.760 |
| k-Nearest Neighbors | 70.9% | 0.769 |
| Random Forest | 71.7% | 0.787 |
| **Gradient Boosting** | **71.9%** | **0.787** |

## Reproduce

```bash
pip install -r requirements.txt
mkdir data
curl -L -o data/play_by_play_2022.csv.gz https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_2022.csv.gz
curl -L -o data/play_by_play_2023.csv.gz https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_2023.csv.gz
python nfl_play_prediction.py --data-dir data --out-dir outputs
```

Runtime is about 3–4 minutes on a laptop. All figures and `results.json` are written to `outputs/`.

## Files
- `nfl_play_prediction.py` — full pipeline: loading, EDA plots, preprocessing, grid-search tuning (GroupKFold by game), evaluation
- `outputs/results.json` — every metric used in the report; `outputs/table_feature_summary.csv` — feature summary (Table 1)
- Figures 1–9 in the report are regenerated into `outputs/` when you run the script

## Data
Play-by-play data from the [nflverse](https://github.com/nflverse/nflverse-data) project (nflfastR, Carl & Baldwin).
