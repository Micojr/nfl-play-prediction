"""
ITCS-3156 Final Project -- Predicting NFL Play Calls (Run vs. Pass)
Author: De'Mico Coleman

Pipeline:
  1. Load nflverse play-by-play data (2022 + 2023 regular/post seasons)
  2. Exploratory data analysis with visualizations
  3. Preprocessing (filtering, feature selection, missing values, scaling)
  4. Train/tune four models: Logistic Regression, k-NN, Random Forest,
     Histogram Gradient Boosting (2022 = train, 2023 = held-out test)
  5. Evaluate (accuracy, precision, recall, F1, ROC-AUC, confusion matrices,
     accuracy by down, feature importance) and save figures/tables.

Usage:
  python nfl_play_prediction.py --data-dir data --out-dir outputs
Data files expected: play_by_play_2022.csv.gz, play_by_play_2023.csv.gz
  (download from https://github.com/nflverse/nflverse-data/releases/tag/pbp)
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
FEATURES = [
    "down", "ydstogo", "yardline_100", "qtr", "game_seconds_remaining",
    "half_seconds_remaining", "score_differential", "shotgun", "no_huddle",
    "goal_to_go", "posteam_timeouts_remaining", "defteam_timeouts_remaining",
    "wp", "home",
]
NICE = {
    "down": "Down", "ydstogo": "Yards to go", "yardline_100": "Yards to end zone",
    "qtr": "Quarter", "game_seconds_remaining": "Game sec. left",
    "half_seconds_remaining": "Half sec. left", "score_differential": "Score diff.",
    "shotgun": "Shotgun", "no_huddle": "No huddle", "goal_to_go": "Goal to go",
    "posteam_timeouts_remaining": "Off. timeouts", "defteam_timeouts_remaining": "Def. timeouts",
    "wp": "Win probability", "home": "Home team",
}


def load(data_dir):
    frames = []
    for yr in (2022, 2023):
        path = os.path.join(data_dir, f"play_by_play_{yr}.csv.gz")
        if not os.path.exists(path):
            path = os.path.join(data_dir, f"pbp_{yr}.csv.gz")
        frames.append(pd.read_csv(path, low_memory=False))
    return pd.concat(frames, ignore_index=True)


def preprocess(raw):
    log = {"raw_rows": int(len(raw))}
    df = raw[raw["play_type"].isin(["run", "pass"])].copy()
    log["run_pass_rows"] = int(len(df))
    # remove two-point tries (not normal downs); plays with no down recorded
    df = df[df["two_point_attempt"].fillna(0) == 0]
    df = df[df["down"].notna()]
    log["after_filters"] = int(len(df))
    df["home"] = (df["posteam"] == df["home_team"]).astype(int)
    df["is_pass"] = (df["play_type"] == "pass").astype(int)
    log["missing_before"] = {c: int(df[c].isna().sum()) for c in FEATURES if df[c].isna().sum() > 0}
    df = df.dropna(subset=FEATURES)
    log["final_rows"] = int(len(df))
    for c in ["down", "qtr", "shotgun", "no_huddle", "goal_to_go", "home",
              "posteam_timeouts_remaining", "defteam_timeouts_remaining"]:
        df[c] = df[c].astype(int)
    return df, log


def eda(df, out):
    sns.set_theme(style="whitegrid")
    # 1 class balance by season
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ct = df.groupby(["season", "play_type"]).size().unstack()
    ct.plot.bar(ax=ax, color=["#1f77b4", "#d62728"], rot=0)
    ax.set_ylabel("Plays"); ax.set_title("Run vs. pass plays by season")
    fig.tight_layout(); fig.savefig(f"{out}/fig1_class_balance.png", dpi=200); plt.close(fig)

    # 2 pass rate by down and distance bucket
    d = df.copy()
    d["dist"] = pd.cut(d["ydstogo"], [0, 2, 5, 10, 99], labels=["1-2", "3-5", "6-10", "11+"])
    piv = d.pivot_table(index="down", columns="dist", values="is_pass", aggfunc="mean", observed=True)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    sns.heatmap(piv, annot=True, fmt=".2f", cmap="RdBu_r", vmin=0, vmax=1, ax=ax)
    ax.set_title("Pass rate by down and yards to go"); ax.set_xlabel("Yards to go"); ax.set_ylabel("Down")
    fig.tight_layout(); fig.savefig(f"{out}/fig2_pass_rate_down_distance.png", dpi=200); plt.close(fig)

    # 3 pass rate vs score differential
    s = d.groupby(pd.cut(d["score_differential"], range(-30, 31, 3)), observed=True)["is_pass"].agg(["mean", "size"])
    s = s[s["size"] > 100]
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot([iv.mid for iv in s.index], s["mean"], marker="o")
    ax.set_xlabel("Score differential (offense - defense)"); ax.set_ylabel("Pass rate")
    ax.set_title("Teams that are behind pass more")
    fig.tight_layout(); fig.savefig(f"{out}/fig3_pass_rate_score.png", dpi=200); plt.close(fig)

    # 4 shotgun effect + time remaining
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    sg = df.groupby("shotgun")["is_pass"].mean()
    axes[0].bar(["Under center", "Shotgun"], sg.values, color=["#7f7f7f", "#d62728"])
    axes[0].set_ylabel("Pass rate"); axes[0].set_title("Pass rate by formation")
    t = df.groupby(pd.cut(df["game_seconds_remaining"], range(0, 3601, 300)), observed=True)["is_pass"].mean()
    axes[1].plot([3600 - iv.mid for iv in t.index], t.values, marker="o")
    axes[1].set_xlabel("Game seconds elapsed"); axes[1].set_title("Pass rate over the game")
    fig.tight_layout(); fig.savefig(f"{out}/fig4_shotgun_time.png", dpi=200); plt.close(fig)

    # 5 correlation matrix
    fig, ax = plt.subplots(figsize=(7, 5.8))
    corr = df[FEATURES + ["is_pass"]].rename(columns={**NICE, "is_pass": "Is pass"}).corr()
    sns.heatmap(corr, cmap="RdBu_r", center=0, ax=ax, annot=True, fmt=".1f", annot_kws={"size": 6})
    ax.set_title("Feature correlation matrix")
    fig.tight_layout(); fig.savefig(f"{out}/fig5_correlation.png", dpi=200); plt.close(fig)

    desc = df[FEATURES].describe().T[["mean", "std", "min", "max"]].round(2)
    desc.index = [NICE[i] for i in desc.index]
    desc.to_csv(f"{out}/table_feature_summary.csv")
    return {
        "pass_rate_overall": float(df["is_pass"].mean()),
        "pass_rate_by_season": df.groupby("season")["is_pass"].mean().round(4).to_dict(),
        "pass_rate_shotgun": sg.round(4).to_dict(),
        "pass_rate_down_dist": piv.round(3).to_dict(),
        "corr_with_pass": corr["Is pass"].drop("Is pass").round(3).to_dict(),
    }


def build_models():
    return {
        "Logistic Regression": (
            Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))]),
            {"clf__C": [0.01, 0.1, 1, 10]},
        ),
        "k-Nearest Neighbors": (
            Pipeline([("scale", StandardScaler()), ("clf", KNeighborsClassifier())]),
            {"clf__n_neighbors": [25, 75, 151], "clf__weights": ["uniform", "distance"]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
            {"max_depth": [8, 12, None], "min_samples_leaf": [5, 20]},
        ),
        "Gradient Boosting": (
            HistGradientBoostingClassifier(random_state=SEED),
            {"learning_rate": [0.05, 0.1], "max_depth": [4, 8], "max_iter": [200, 400]},
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="outputs")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    out = args.out_dir

    df, prep_log = preprocess(load(args.data_dir))
    eda_stats = eda(df, out)

    train, test = df[df["season"] == 2022], df[df["season"] == 2023]
    Xtr, ytr, Xte, yte = train[FEATURES], train["is_pass"], test[FEATURES], test["is_pass"]
    groups = train["game_id"]  # keep plays from the same game in the same fold
    prep_log.update({"train_rows": int(len(train)), "test_rows": int(len(test))})

    results, fitted, probs = {}, {}, {}
    # baselines
    maj = int(ytr.mean() >= 0.5)
    results["Baseline: always pass"] = {"accuracy": float(accuracy_score(yte, np.full(len(yte), maj)))}
    rule = ((Xte["shotgun"] == 1) | (Xte["down"] == 3) | (Xte["ydstogo"] >= 8)).astype(int)
    results["Baseline: simple rule"] = {
        "accuracy": float(accuracy_score(yte, rule)), "f1": float(f1_score(yte, rule)),
        "rule": "pass if shotgun OR 3rd down OR 8+ yards to go"}

    cv = GroupKFold(n_splits=5)
    for name, (model, grid) in build_models().items():
        t0 = time.time()
        gs = GridSearchCV(model, grid, cv=cv, scoring="roc_auc", n_jobs=-1)
        gs.fit(Xtr, ytr, groups=groups)
        best = gs.best_estimator_
        p = best.predict_proba(Xte)[:, 1]
        yhat = (p >= 0.5).astype(int)
        fitted[name], probs[name] = best, p
        results[name] = {
            "best_params": gs.best_params_, "cv_auc": float(gs.best_score_),
            "train_accuracy": float(accuracy_score(ytr, best.predict(Xtr))),
            "accuracy": float(accuracy_score(yte, yhat)),
            "precision": float(precision_score(yte, yhat)), "recall": float(recall_score(yte, yhat)),
            "f1": float(f1_score(yte, yhat)), "roc_auc": float(roc_auc_score(yte, p)),
            "fit_seconds": round(time.time() - t0, 1),
        }
        print(name, json.dumps(results[name], default=str))

    model_names = list(fitted)
    # ROC curves
    fig, ax = plt.subplots(figsize=(5, 4))
    for n in model_names:
        fpr, tpr, _ = roc_curve(yte, probs[n])
        ax.plot(fpr, tpr, label=f"{n} (AUC={results[n]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on 2023 test set"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{out}/fig6_roc.png", dpi=200); plt.close(fig)

    # confusion matrices
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
    for ax, n in zip(axes, model_names):
        ConfusionMatrixDisplay.from_predictions(yte, (probs[n] >= .5).astype(int), display_labels=["Run", "Pass"],
                                                ax=ax, colorbar=False, values_format="d")
        ax.set_title(n, fontsize=9)
    fig.tight_layout(); fig.savefig(f"{out}/fig7_confusion.png", dpi=200); plt.close(fig)

    # accuracy by down
    by_down = {}
    for n in model_names:
        yhat = pd.Series((probs[n] >= .5).astype(int), index=Xte.index)
        by_down[n] = {int(d): float(accuracy_score(yte[Xte.down == d], yhat[Xte.down == d])) for d in [1, 2, 3, 4]}
    bd = pd.DataFrame(by_down)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    bd.plot.bar(ax=ax, rot=0); ax.set_ylim(0.5, 1); ax.set_xlabel("Down"); ax.set_ylabel("Accuracy")
    ax.set_title("Test accuracy by down"); ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{out}/fig8_acc_by_down.png", dpi=200); plt.close(fig)

    # permutation importance for best model (by AUC)
    best_name = max(model_names, key=lambda n: results[n]["roc_auc"])
    pi = permutation_importance(fitted[best_name], Xte, yte, scoring="roc_auc", n_repeats=5,
                                random_state=SEED, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=[NICE[f] for f in FEATURES]).sort_values()
    fig, ax = plt.subplots(figsize=(5, 4))
    imp.plot.barh(ax=ax, color="#2ca02c"); ax.set_xlabel("Drop in ROC-AUC when shuffled")
    ax.set_title(f"Permutation importance\n({best_name}, 2023 test set)", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{out}/fig9_importance.png", dpi=200); plt.close(fig)

    # logistic regression coefficients (standardized)
    lr = fitted["Logistic Regression"].named_steps["clf"]
    coefs = pd.Series(lr.coef_[0], index=[NICE[f] for f in FEATURES]).sort_values()

    # calibration-ish: predicted vs actual pass rate in deciles for best model
    dec = pd.qcut(probs[best_name], 10, duplicates="drop")
    calib = pd.DataFrame({"p": probs[best_name], "y": yte.values}).groupby(dec, observed=True).mean()

    summary = {
        "preprocessing": prep_log, "eda": eda_stats, "results": results,
        "accuracy_by_down": by_down, "best_model": best_name,
        "permutation_importance": imp.round(4).to_dict(),
        "lr_coefficients": coefs.round(3).to_dict(),
        "calibration_deciles": calib.round(3).values.tolist(),
        "test_pass_rate": float(yte.mean()),
    }
    with open(f"{out}/results.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print("Best model:", best_name)


if __name__ == "__main__":
    main()
