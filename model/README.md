# Episode classifier

A logistic-regression classifier (PyTorch) that predicts whether a station-day is
a PM2.5 episode from the daily weather means (temperature, wind speed, humidity)
and the season. It tests RQ2 as a prediction task.

## Run

```
cd model
pip install -r requirements.txt
python3 train.py
```

Trains on an 80/20 stratified split, standardizes the weather features, and
weights the rare episode class (about 2.5 percent of days).

## Input and output

- Reads `cleaning/output/daily_weather_episode_2015_2024.csv.gz` (build it with the
  cleaning pipeline first if missing; it is git-ignored).
- Writes `results/model_summary.{json,md}` (metrics, confusion matrix,
  coefficients) and `results/eval_arrays.npz` (used by `charts/model_charts.py` for
  the ROC and coefficient figure).

## Result

ROC-AUC about 0.79. Recall around 0.75 with low precision, so it is a screen, not
a precise alarm. Strongest drivers are calm wind and low humidity. See
`results/model_summary.md` for exact numbers.
