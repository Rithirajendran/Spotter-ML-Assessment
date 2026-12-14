"""Automated tests for preprocessing, feature engineering, inference, and output contracts."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import FreightFeatureEngineer
from src.preprocessing import FreightPreprocessor


def test_preprocessor_repairs_negative_weights_and_missing_market_index() -> None:
    train_df = pd.read_csv("data/train-test.csv").head(500)
    prep = FreightPreprocessor().fit(train_df)

    sample = pd.DataFrame(
        {
            "pickup": ["Lexington", "Fort Wayne"],
            "delivery": ["Fort Wayne", "Lexington"],
            "distance": [360.0, 360.0],
            "equipment": ["Dry Van", "Reefer"],
            "weight": [-32000.0, np.nan],
            "date": ["2025-12-01", "2025-12-04"],
            "quote_signal": [2.1, 2.2],
        }
    )
    cleaned = prep.transform(sample)
    assert "quote_signal" not in cleaned.columns
    assert cleaned["weight"].iloc[0] == 32000.0
    assert cleaned["weight_was_negative"].iloc[0] == 1.0
    assert cleaned["weight_was_missing"].iloc[1] == 1.0
    assert cleaned["market_index"].notna().all()
    assert cleaned["pickup_lat"].notna().all()


def test_feature_engineer_handles_unseen_cities() -> None:
    train_df = pd.read_csv("data/train-test.csv").head(500)
    prep = FreightPreprocessor().fit(train_df)
    clean_train = prep.transform(train_df)
    fe = FreightFeatureEngineer()
    _ = fe.fit_transform(clean_train)

    unseen = pd.DataFrame(
        {
            "pickup": ["New York"],
            "delivery": ["Allentown"],
            "pickup_lat": [40.71],
            "pickup_lon": [-74.00],
            "delivery_lat": [40.60],
            "delivery_lon": [-75.47],
            "distance": [70.0],
            "equipment": ["Dry Van"],
            "weight": [30000.0],
            "date": ["2025-12-10"],
            "market_index": [1.0],
        }
    )
    feats = fe.transform(prep.transform(unseen))
    assert not feats.isna().any().any()
    assert 1.0 <= feats["circuity_clipped"].iloc[0] <= 3.0


def test_expanding_target_encoding_has_no_future_leakage() -> None:
    """Modifying future training targets must never alter earlier encoded features."""
    raw = pd.read_csv("data/train-test.csv").head(2000).copy()
    prep = FreightPreprocessor().fit(raw)
    clean_orig = prep.transform(raw)

    # Shuffle row order to verify chronological sorting inside fit_transform
    shuffled_orig = clean_orig.sample(frac=1.0, random_state=7).copy()
    cutoff = pd.Timestamp("2025-01-08")

    shuffled_mutated = shuffled_orig.copy()
    future_mask = pd.to_datetime(shuffled_mutated["date"]) >= cutoff
    assert future_mask.any() and (~future_mask).any()
    # Corrupt all future targets strongly (still within clean bounds / above)
    shuffled_mutated.loc[future_mask, "posted_rate"] = shuffled_mutated.loc[future_mask, "distance"] * 4.25

    fe1 = FreightFeatureEngineer()
    fe2 = FreightFeatureEngineer()
    feats_orig = fe1.fit_transform(shuffled_orig)
    feats_mut = fe2.fit_transform(shuffled_mutated)

    early_mask = pd.to_datetime(shuffled_orig["date"]) < cutoff
    for col in ("pickup_rpm_te", "delivery_rpm_te", "route_rpm_te"):
        np.testing.assert_array_equal(
            feats_orig.loc[early_mask, col].to_numpy(),
            feats_mut.loc[early_mask, col].to_numpy(),
        )
        # Meanwhile, later dates after cutoff should reflect the altered past targets
        late_mask = pd.to_datetime(shuffled_orig["date"]) > cutoff
        assert not np.allclose(
            feats_orig.loc[late_mask, col].to_numpy(),
            feats_mut.loc[late_mask, col].to_numpy(),
        )

    # Same-day target leakage check: modifying another load on the same date must not alter same-day TE
    same_day = pd.Timestamp("2025-01-08")
    same_day_mut = shuffled_orig.copy()
    same_day_mask = pd.to_datetime(same_day_mut["date"]) == same_day
    assert same_day_mask.sum() > 1
    same_day_mut.loc[same_day_mask, "posted_rate"] = same_day_mut.loc[same_day_mask, "distance"] * 4.25
    feats_same_day = FreightFeatureEngineer().fit_transform(same_day_mut)
    for col in ("pickup_rpm_te", "delivery_rpm_te", "route_rpm_te"):
        np.testing.assert_array_equal(
            feats_orig.loc[same_day_mask, col].to_numpy(),
            feats_same_day.loc[same_day_mask, col].to_numpy(),
        )


def test_saved_outputs_and_model_contract() -> None:
    model = joblib.load("models/freight_model.joblib")
    val_preds = pd.read_csv("validation_predictions.csv")
    dec_preds = pd.read_csv("data/december-chart-inputs.csv")
    template = pd.read_csv("data/validation-predictions-template.csv")

    assert list(val_preds.columns) == ["load_id", "predicted_rate"]
    assert len(val_preds) == 12_000
    assert (val_preds["load_id"].values == template["load_id"].values).all()
    assert np.isfinite(val_preds["predicted_rate"]).all()
    assert (val_preds["predicted_rate"] > 0).all()

    assert list(dec_preds.columns) == [
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "date",
        "predicted_rate",
    ]
    assert len(dec_preds) == 31
    assert np.isfinite(dec_preds["predicted_rate"]).all()
    assert (dec_preds["predicted_rate"] > 0).all()
    assert Path("reports/assessment_report.pdf").is_file()
    assert Path("scorer_results/candidate_december.png").is_file()
    assert Path("outputs/candidate_december.png").is_file()
    assert Path("outputs/december-chart-inputs.csv").is_file()
    assert model.model_name == "HistGradientBoosting (L2, RPM)"
