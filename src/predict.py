"""Inference pipeline for validation predictions and December 2025 chart inputs."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def generate_validation_predictions(
    model,
    validation_csv: Path,
    template_csv: Path,
    output_paths: list[Path],
) -> pd.DataFrame:
    val_df = pd.read_csv(validation_csv)
    template_df = pd.read_csv(template_csv)

    preds = model.predict(val_df)
    pred_map = dict(zip(val_df["load_id"].astype(str), np.round(preds, 2)))

    out_df = pd.DataFrame(
        {
            "load_id": template_df["load_id"].astype(str),
            "predicted_rate": template_df["load_id"].astype(str).map(pred_map),
        }
    )
    if out_df["predicted_rate"].isna().any() or (out_df["predicted_rate"] <= 0).any():
        raise ValueError("Invalid or non-positive validation predictions detected.")

    for path in output_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(path, index=False)
    return out_df


def generate_december_predictions(
    model,
    december_csv: Path,
    output_paths: list[Path],
) -> pd.DataFrame:
    dec_df = pd.read_csv(december_csv)
    expected_cols = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    if list(dec_df.columns) != expected_cols:
        raise ValueError(f"Unexpected December columns: {list(dec_df.columns)}")

    preds = model.predict(dec_df)
    out_df = dec_df.copy()
    out_df["predicted_rate"] = np.round(preds, 2)
    if out_df["predicted_rate"].isna().any() or (out_df["predicted_rate"] <= 0).any():
        raise ValueError("Invalid or non-positive December predictions detected.")

    for path in output_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(path, index=False)
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate validation and December predictions.")
    parser.add_argument("--model-path", default="models/freight_model.joblib")
    parser.add_argument("--validation-csv", default="data/validation.csv")
    parser.add_argument("--template-csv", default="data/validation-predictions-template.csv")
    parser.add_argument("--december-csv", default="data/december-chart-inputs.csv")
    args = parser.parse_args()

    model = joblib.load(args.model_path)
    print(f"Loaded model artifact: {args.model_path} ({model.model_name})")

    val_out = generate_validation_predictions(
        model=model,
        validation_csv=Path(args.validation_csv),
        template_csv=Path(args.template_csv),
        output_paths=[Path("validation_predictions.csv"), Path("outputs/validation_predictions.csv")],
    )
    print(f"Saved {len(val_out):,} validation predictions (mean=${val_out['predicted_rate'].mean():,.2f}, median=${val_out['predicted_rate'].median():,.2f}).")

    dec_out = generate_december_predictions(
        model=model,
        december_csv=Path(args.december_csv),
        output_paths=[Path("data/december-chart-inputs.csv"), Path("outputs/december-chart-inputs.csv")],
    )
    print(
        f"Saved {len(dec_out)} December predictions "
        f"(min=${dec_out['predicted_rate'].min():,.2f}, max=${dec_out['predicted_rate'].max():,.2f})."
    )


if __name__ == "__main__":
    main()
