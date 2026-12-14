"""Chronological model comparison and final training pipeline."""
from __future__ import annotations

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import argparse
import json
from pathlib import Path
from typing import Callable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.features import FreightFeatureEngineer
from src.model_wrappers import (
    DirectRidgeModel,
    FullFreightPipeline,
    HybridTrendHgbModel,
    RpmEstimatorModel,
)
from src.preprocessing import FreightPreprocessor, clean_target_mask


CHRONOLOGICAL_FOLDS = [
    ("Fold 1 (May-Jun)", "2025-05-01", "2025-07-01"),
    ("Fold 2 (Jul-Aug)", "2025-07-01", "2025-09-01"),
    ("Fold 3 (Sep-Oct)", "2025-09-01", "2025-11-01"),
]


def build_candidate_models() -> dict[str, Callable[[], object]]:
    return {
        "Linear Ridge (Direct Rate)": lambda: DirectRidgeModel(alpha=10.0),
        "Ridge (RPM * Distance)": lambda: RpmEstimatorModel(
            estimator=Ridge(alpha=25.0, random_state=42),
            clean_train_only=True,
            use_one_hot=True,
            drop_trend_for_trees=False,
        ),
        "Random Forest (RPM)": lambda: RpmEstimatorModel(
            estimator=RandomForestRegressor(
                n_estimators=180,
                max_depth=18,
                min_samples_leaf=8,
                n_jobs=-1,
                random_state=42,
            ),
            clean_train_only=True,
            use_one_hot=True,
            drop_trend_for_trees=True,
        ),
        "Extra Trees (RPM)": lambda: RpmEstimatorModel(
            estimator=ExtraTreesRegressor(
                n_estimators=180,
                max_depth=20,
                min_samples_leaf=6,
                n_jobs=-1,
                random_state=42,
            ),
            clean_train_only=True,
            use_one_hot=True,
            drop_trend_for_trees=True,
        ),
        "HistGradientBoosting (L2, RPM)": lambda: RpmEstimatorModel(
            estimator=HistGradientBoostingRegressor(
                loss="squared_error",
                max_iter=450,
                learning_rate=0.045,
                max_leaf_nodes=63,
                min_samples_leaf=25,
                l2_regularization=1.0,
                categorical_features=["equipment"],
                random_state=42,
            ),
            clean_train_only=True,
            use_one_hot=False,
            drop_trend_for_trees=True,
        ),
        "HistGradientBoosting (MAE, RPM)": lambda: RpmEstimatorModel(
            estimator=HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=450,
                learning_rate=0.045,
                max_leaf_nodes=63,
                min_samples_leaf=25,
                l2_regularization=1.0,
                categorical_features=["equipment"],
                random_state=42,
            ),
            clean_train_only=True,
            use_one_hot=False,
            drop_trend_for_trees=True,
        ),
        "Hybrid Ridge-Trend + HGB (MAE)": lambda: HybridTrendHgbModel(
            ridge_alpha=400.0,
            hgb_loss="absolute_error",
        ),
    }


def evaluate_chronological_cv(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    dt = pd.to_datetime(df["date"])
    candidates = build_candidate_models()
    fold_rows = []

    for fold_name, start_str, end_str in CHRONOLOGICAL_FOLDS:
        tr_raw = df[dt < start_str].copy()
        va_raw = df[(dt >= start_str) & (dt < end_str)].copy()

        prep = FreightPreprocessor().fit(tr_raw)
        tr_clean = prep.transform(tr_raw)
        va_clean = prep.transform(va_raw)

        fe = FreightFeatureEngineer()
        X_tr = fe.fit_transform(tr_clean)
        X_va = fe.transform(va_clean)

        y_va = va_raw["posted_rate"].to_numpy(dtype=float)
        norm_mask = clean_target_mask(va_raw)

        for model_name, factory in candidates.items():
            model = factory()
            model.fit(X_tr, tr_clean)
            preds = model.predict(X_va, va_clean)

            mae = float(mean_absolute_error(y_va, preds))
            rmse = float(root_mean_squared_error(y_va, preds))
            r2 = float(r2_score(y_va, preds))
            norm_mae = float(mean_absolute_error(y_va[norm_mask], preds[norm_mask]))
            norm_rmse = float(root_mean_squared_error(y_va[norm_mask], preds[norm_mask]))
            norm_bias = float(np.mean(preds[norm_mask] - y_va[norm_mask]))

            fold_rows.append(
                {
                    "fold": fold_name,
                    "train_rows": len(tr_raw),
                    "val_rows": len(va_raw),
                    "model": model_name,
                    "mae": mae,
                    "rmse": rmse,
                    "r2": r2,
                    "clean_band_mae": norm_mae,
                    "clean_band_rmse": norm_rmse,
                    "clean_band_bias": norm_bias,
                }
            )
            print(
                f"[{fold_name}] {model_name:32s} | MAE=${mae:6.2f} | RMSE=${rmse:6.2f} | R2={r2:.5f} | Clean MAE=${norm_mae:5.2f} (bias={norm_bias:+.2f})"
            )

    folds_df = pd.DataFrame(fold_rows)
    summary_df = (
        folds_df.groupby("model", as_index=False)
        .agg(
            mean_mae=("mae", "mean"),
            mean_rmse=("rmse", "mean"),
            mean_r2=("r2", "mean"),
            mean_clean_mae=("clean_band_mae", "mean"),
            mean_clean_rmse=("clean_band_rmse", "mean"),
            fold3_mae=("mae", "last"),
            fold3_rmse=("rmse", "last"),
            fold3_r2=("r2", "last"),
        )
        .sort_values("mean_mae")
        .reset_index(drop=True)
    )
    return folds_df, summary_df


def save_comparison_chart(summary_df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=180)
    plot_df = summary_df.sort_values("mean_mae", ascending=True)
    y_pos = np.arange(len(plot_df))

    colors = ["#D95D39" if i == 0 else "#064A56" for i in range(len(plot_df))]
    axes[0].barh(y_pos, plot_df["mean_mae"], color=colors, alpha=0.9)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(plot_df["model"], fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean 3-Fold Chronological MAE ($)")
    axes[0].set_title("Model Comparison: Chronological MAE", loc="left", fontweight="bold")
    for idx, val in enumerate(plot_df["mean_mae"]):
        axes[0].text(val + 1.5, idx, f"${val:.2f}", va="center", fontsize=8)
    axes[0].spines[["top", "right"]].set_visible(False)
    axes[0].grid(axis="x", color="#D9E2E4", linewidth=0.8)

    axes[1].barh(y_pos, plot_df["mean_r2"], color=colors, alpha=0.9)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([""] * len(plot_df))
    axes[1].invert_yaxis()
    axes[1].set_xlim(max(0.75, plot_df["mean_r2"].min() - 0.02), min(0.90, plot_df["mean_r2"].max() + 0.02))
    axes[1].set_xlabel("Mean 3-Fold Chronological R²")
    axes[1].set_title("Model Comparison: Chronological R²", loc="left", fontweight="bold")
    for idx, val in enumerate(plot_df["mean_r2"]):
        axes[1].text(val + 0.001, idx, f"{val:.4f}", va="center", fontsize=8)
    axes[1].spines[["top", "right"]].set_visible(False)
    axes[1].grid(axis="x", color="#D9E2E4", linewidth=0.8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def train_final_model(train_df: pd.DataFrame, best_model_name: str) -> FullFreightPipeline:
    prep = FreightPreprocessor().fit(train_df)
    clean_df = prep.transform(train_df)
    fe = FreightFeatureEngineer()
    X_train = fe.fit_transform(clean_df)

    factory = build_candidate_models()[best_model_name]
    model = factory()
    model.fit(X_train, clean_df)
    return FullFreightPipeline(
        model_name=best_model_name,
        preprocessor=prep,
        feature_engineer=fe,
        model=model,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate models chronologically and train final pipeline.")
    parser.add_argument("--train-csv", default="data/train-test.csv")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--reports-dir", default="reports")
    args = parser.parse_args()

    train_df = pd.read_csv(args.train_csv)
    folds_df, summary_df = evaluate_chronological_cv(train_df)

    print("\n=== 3-FOLD CHRONOLOGICAL CV SUMMARY ===")
    print(summary_df.to_string(index=False))

    best_model_name = str(summary_df.iloc[0]["model"])
    print(f"\nSelected best model (lowest mean chronological MAE): {best_model_name}")

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    folds_df.to_csv(models_dir / "cv_fold_metrics.csv", index=False)
    summary_df.to_csv(models_dir / "model_comparison.csv", index=False)
    save_comparison_chart(summary_df, reports_dir / "figures" / "07_model_comparison.png")

    final_pipeline = train_final_model(train_df, best_model_name)
    artifact_path = models_dir / "freight_model.joblib"
    joblib.dump(final_pipeline, artifact_path)

    metrics_payload = {
        "best_model": best_model_name,
        "summary": summary_df.to_dict(orient="records"),
        "folds": folds_df.to_dict(orient="records"),
    }
    (models_dir / "validation_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Saved trained final artifact to {artifact_path}")


if __name__ == "__main__":
    main()
