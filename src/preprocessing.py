"""Data cleaning, anomaly repair, and leakage-free imputation utilities."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


RPM_CLEAN_LOW = 1.25
RPM_CLEAN_HIGH = 4.30


def _date_fourier_matrix(dates: pd.Series) -> np.ndarray:
    """Build annual and weekly Fourier basis features from a datetime Series."""
    dt = pd.to_datetime(dates)
    doy = dt.dt.dayofyear.to_numpy(dtype=float)
    dow = dt.dt.dayofweek.to_numpy(dtype=float)
    return np.column_stack(
        [
            np.sin(2.0 * np.pi * doy / 365.25),
            np.cos(2.0 * np.pi * doy / 365.25),
            np.sin(4.0 * np.pi * doy / 365.25),
            np.cos(4.0 * np.pi * doy / 365.25),
            np.sin(2.0 * np.pi * dow / 7.0),
            np.cos(2.0 * np.pi * dow / 7.0),
            np.sin(4.0 * np.pi * dow / 7.0),
            np.cos(4.0 * np.pi * dow / 7.0),
        ]
    )


def clean_target_mask(df: pd.DataFrame) -> np.ndarray:
    """Return boolean mask identifying non-corrupted training rows by rate-per-mile."""
    rpm = df["posted_rate"].to_numpy(dtype=float) / df["distance"].to_numpy(dtype=float)
    return (rpm >= RPM_CLEAN_LOW) & (rpm <= RPM_CLEAN_HIGH)


@dataclass
class MarketIndexImputer:
    """Predicts missing market_index from calendar harmonics fitted strictly on train data."""

    alpha: float = 1.0
    model: Ridge = field(default_factory=lambda: Ridge(alpha=1.0))
    fallback_median: float = 1.05

    def fit(self, df: pd.DataFrame) -> "MarketIndexImputer":
        valid = df.dropna(subset=["market_index"])
        self.fallback_median = float(valid["market_index"].median())
        x = _date_fourier_matrix(valid["date"])
        self.model = Ridge(alpha=self.alpha)
        self.model.fit(x, valid["market_index"].to_numpy(dtype=float))
        return self

    def predict(self, dates: pd.Series) -> np.ndarray:
        x = _date_fourier_matrix(dates)
        preds = self.model.predict(x)
        return np.clip(preds, 0.5, 2.0)


@dataclass
class FreightPreprocessor:
    """Leakage-free preprocessor handling missing values, negative weights, and city coords."""

    city_coords: dict[str, tuple[float, float]] = field(default_factory=dict)
    fallback_lat: float = 35.6
    fallback_lon: float = -90.9
    weight_median: float = 31_000.0
    market_imputer: MarketIndexImputer = field(default_factory=MarketIndexImputer)

    def fit(self, train_df: pd.DataFrame) -> "FreightPreprocessor":
        coords: dict[str, tuple[float, float]] = {}
        for col_city, col_lat, col_lon in [
            ("pickup", "pickup_lat", "pickup_lon"),
            ("delivery", "delivery_lat", "delivery_lon"),
        ]:
            if {col_city, col_lat, col_lon}.issubset(train_df.columns):
                sub = train_df[[col_city, col_lat, col_lon]].dropna().drop_duplicates(col_city)
                for _, row in sub.iterrows():
                    coords[str(row[col_city])] = (float(row[col_lat]), float(row[col_lon]))
        self.city_coords = coords
        if coords:
            lats = [v[0] for v in coords.values()]
            lons = [v[1] for v in coords.values()]
            self.fallback_lat = float(np.mean(lats))
            self.fallback_lon = float(np.mean(lons))

        w = pd.to_numeric(train_df["weight"], errors="coerce")
        w_abs = w.abs()
        self.weight_median = float(w_abs.median())

        self.market_imputer = MarketIndexImputer().fit(train_df)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        # Drop quote_signal due to documented monthly regime shift and zero signal in validation
        if "quote_signal" in out.columns:
            out = out.drop(columns=["quote_signal"])

        # Standardize string columns
        for col in ("pickup", "delivery", "equipment"):
            if col in out.columns:
                out[col] = out[col].astype(str).str.strip()

        # Fill coordinates if absent (e.g. December chart inputs)
        for prefix in ("pickup", "delivery"):
            lat_col, lon_col = f"{prefix}_lat", f"{prefix}_lon"
            if lat_col not in out.columns:
                out[lat_col] = out[prefix].map(lambda c: self.city_coords.get(c, (self.fallback_lat, self.fallback_lon))[0])
            else:
                missing_lat = out[lat_col].isna()
                if missing_lat.any():
                    out.loc[missing_lat, lat_col] = out.loc[missing_lat, prefix].map(
                        lambda c: self.city_coords.get(c, (self.fallback_lat, self.fallback_lon))[0]
                    )

            if lon_col not in out.columns:
                out[lon_col] = out[prefix].map(lambda c: self.city_coords.get(c, (self.fallback_lat, self.fallback_lon))[1])
            else:
                missing_lon = out[lon_col].isna()
                if missing_lon.any():
                    out.loc[missing_lon, lon_col] = out.loc[missing_lon, prefix].map(
                        lambda c: self.city_coords.get(c, (self.fallback_lat, self.fallback_lon))[1]
                    )

        # Repair negative weight sign-flip anomalies and impute missing weights
        w = pd.to_numeric(out["weight"], errors="coerce")
        out["weight_was_negative"] = (w <= 0).astype(float)
        out["weight_was_missing"] = w.isna().astype(float)
        w_clean = np.where(w <= 0, np.abs(w), w)
        out["weight"] = pd.Series(w_clean, index=out.index).fillna(self.weight_median)

        # Impute missing market_index via training-only Fourier seasonal predictor
        if "market_index" not in out.columns:
            out["market_index_was_missing"] = 1.0
            out["market_index"] = self.market_imputer.predict(out["date"])
        else:
            mi = pd.to_numeric(out["market_index"], errors="coerce")
            miss_mi = mi.isna()
            out["market_index_was_missing"] = miss_mi.astype(float)
            if miss_mi.any():
                mi = mi.copy()
                mi.loc[miss_mi] = self.market_imputer.predict(out.loc[miss_mi, "date"])
            out["market_index"] = mi

        out["distance"] = pd.to_numeric(out["distance"], errors="raise").astype(float)
        return out

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(train_df).transform(train_df)
