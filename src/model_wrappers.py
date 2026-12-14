"""Serializable model wrappers for Spotter Freight Rate Prediction."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import FreightFeatureEngineer
from src.preprocessing import FreightPreprocessor, clean_target_mask


TREND_FEATURE = "days_since_start"


def prepare_feature_matrix(feat_df: pd.DataFrame, drop_trend: bool = True) -> pd.DataFrame:
    """Return a copy of engineered features, optionally dropping unbounded linear trend."""
    df = feat_df.copy()
    if drop_trend and TREND_FEATURE in df.columns:
        df = df.drop(columns=[TREND_FEATURE])
    return df


@dataclass
class DirectRidgeModel:
    """Linear Ridge baseline predicting posted_rate directly."""

    alpha: float = 10.0
    pipeline: Pipeline | None = None

    def fit(self, X: pd.DataFrame, train_df: pd.DataFrame) -> "DirectRidgeModel":
        num_cols = [c for c in X.columns if c != "equipment"]
        ct = ColumnTransformer(
            [
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore"), ["equipment"]),
            ]
        )
        self.pipeline = Pipeline([("prep", ct), ("ridge", Ridge(alpha=self.alpha, random_state=42))])
        y = train_df["posted_rate"].to_numpy(dtype=float)
        self.pipeline.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame, df: pd.DataFrame) -> np.ndarray:
        preds = self.pipeline.predict(X)
        return np.maximum(preds, 1.0)


@dataclass
class RpmEstimatorModel:
    """Wraps a regressor trained on rate-per-mile (RPM) and scales back by distance."""

    estimator: object
    clean_train_only: bool = True
    use_one_hot: bool = True
    drop_trend_for_trees: bool = True
    preprocessor: ColumnTransformer | None = None
    feature_columns: list[str] | None = None

    def fit(self, X: pd.DataFrame, train_df: pd.DataFrame) -> "RpmEstimatorModel":
        mask = clean_target_mask(train_df) if self.clean_train_only else np.ones(len(train_df), dtype=bool)
        X_sub = prepare_feature_matrix(X.loc[mask], drop_trend=self.drop_trend_for_trees)
        y_rpm = (train_df.loc[mask, "posted_rate"] / train_df.loc[mask, "distance"]).to_numpy(dtype=float)

        self.feature_columns = list(X_sub.columns)

        if self.use_one_hot:
            num_cols = [c for c in X_sub.columns if c != "equipment"]
            self.preprocessor = ColumnTransformer(
                [
                    ("num", StandardScaler(), num_cols),
                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["equipment"]),
                ]
            )
            X_mat = self.preprocessor.fit_transform(X_sub)
            self.estimator.fit(X_mat, y_rpm)
        else:
            X_cat = X_sub.copy()
            X_cat["equipment"] = X_cat["equipment"].astype("category")
            self.estimator.fit(X_cat, y_rpm)
        return self

    def predict(self, X: pd.DataFrame, df: pd.DataFrame) -> np.ndarray:
        X_sub = X[self.feature_columns].copy()
        if self.use_one_hot:
            X_mat = self.preprocessor.transform(X_sub)
            pred_rpm = self.estimator.predict(X_mat)
        else:
            X_sub["equipment"] = X_sub["equipment"].astype("category")
            pred_rpm = self.estimator.predict(X_sub)
        pred_rate = pred_rpm * df["distance"].to_numpy(dtype=float)
        return np.maximum(pred_rate, 1.0)


@dataclass
class HybridTrendHgbModel:
    """Two-stage model: regularized linear trend/seasonal base + HGB residual learner."""

    ridge_alpha: float = 400.0
    hgb_loss: str = "absolute_error"
    max_iter: int = 450
    learning_rate: float = 0.045
    max_leaf_nodes: int = 63
    min_samples_leaf: int = 25
    l2_regularization: float = 1.0
    base_pipeline: Pipeline | None = None
    hgb: HistGradientBoostingRegressor | None = None
    tree_cols: list[str] | None = None

    def fit(self, X: pd.DataFrame, train_df: pd.DataFrame) -> "HybridTrendHgbModel":
        mask = clean_target_mask(train_df)
        X_clean = X.loc[mask].copy()
        y_rpm = (train_df.loc[mask, "posted_rate"] / train_df.loc[mask, "distance"]).to_numpy(dtype=float)

        base_num = [c for c in X_clean.columns if c != "equipment"]
        ct = ColumnTransformer(
            [
                ("num", StandardScaler(), base_num),
                ("cat", OneHotEncoder(handle_unknown="ignore"), ["equipment"]),
            ]
        )
        self.base_pipeline = Pipeline([("prep", ct), ("ridge", Ridge(alpha=self.ridge_alpha, random_state=42))])
        self.base_pipeline.fit(X_clean, y_rpm)

        residuals = y_rpm - self.base_pipeline.predict(X_clean)

        X_tree = prepare_feature_matrix(X_clean, drop_trend=True)
        self.tree_cols = list(X_tree.columns)
        X_tree["equipment"] = X_tree["equipment"].astype("category")
        self.hgb = HistGradientBoostingRegressor(
            loss=self.hgb_loss,
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_leaf_nodes=self.max_leaf_nodes,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization,
            categorical_features=["equipment"],
            random_state=42,
        )
        self.hgb.fit(X_tree, residuals)
        return self

    def predict(self, X: pd.DataFrame, df: pd.DataFrame) -> np.ndarray:
        base_pred = self.base_pipeline.predict(X)
        X_tree = X[self.tree_cols].copy()
        X_tree["equipment"] = X_tree["equipment"].astype("category")
        res_pred = self.hgb.predict(X_tree)
        pred_rate = (base_pred + res_pred) * df["distance"].to_numpy(dtype=float)
        return np.maximum(pred_rate, 1.0)


@dataclass
class FullFreightPipeline:
    """End-to-end artifact pairing preprocessing, feature engineering, and trained model."""

    model_name: str
    preprocessor: FreightPreprocessor
    feature_engineer: FreightFeatureEngineer
    model: object

    def predict(self, raw_df: pd.DataFrame) -> np.ndarray:
        clean_df = self.preprocessor.transform(raw_df)
        feat_df = self.feature_engineer.transform(clean_df)
        preds = self.model.predict(feat_df, clean_df)
        preds = np.where(np.isfinite(preds), preds, 1.0)
        return np.maximum(preds, 1.0)
