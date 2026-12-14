"""Feature engineering for freight rate prediction."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import numpy as np
import pandas as pd


def haversine_miles(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Compute great-circle distance in miles between coordinate pairs."""
    earth_radius_miles = 3958.7613
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * earth_radius_miles * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def bearing_sin_cos(lat1, lon1, lat2, lon2) -> tuple[np.ndarray, np.ndarray]:
    """Return sin and cos of initial compass bearing from pickup to delivery."""
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2_r - lon1_r
    y = np.sin(dlon) * np.cos(lat2_r)
    x = np.cos(lat1_r) * np.sin(lat2_r) - np.sin(lat1_r) * np.cos(lat2_r) * np.cos(dlon)
    theta = np.arctan2(y, x)
    return np.sin(theta), np.cos(theta)


def _smoothed_target_map(
    keys: pd.Series,
    target: np.ndarray,
    global_mean: float,
    smoothing: float,
) -> dict[str, float]:
    frame = pd.DataFrame({"k": keys.astype(str).values, "y": target})
    stats = frame.groupby("k")["y"].agg(["count", "mean"])
    smoothed = (stats["count"] * stats["mean"] + smoothing * global_mean) / (stats["count"] + smoothing)
    return smoothed.to_dict()


@dataclass
class FreightFeatureEngineer:
    """Generates calendar, physics, geographic, and strictly past-only route features."""

    smoothing: float = 40.0
    min_history_rows: int = 300
    initial_global_prior: float = 2.15
    block_freq: str = "D"

    ref_date: pd.Timestamp = field(default_factory=lambda: pd.Timestamp("2025-01-01"))
    global_rpm_mean: float = 2.19
    pickup_rpm_map: dict[str, float] = field(default_factory=dict)
    delivery_rpm_map: dict[str, float] = field(default_factory=dict)
    route_rpm_map: dict[str, float] = field(default_factory=dict)

    def _build_base_features(self, df: pd.DataFrame) -> pd.DataFrame:
        dt = pd.to_datetime(df["date"])
        doy = dt.dt.dayofyear.to_numpy(dtype=float)
        dow = dt.dt.dayofweek.to_numpy(dtype=float)
        dom = dt.dt.day.to_numpy(dtype=float)
        month = dt.dt.month.to_numpy(dtype=float)
        year = dt.dt.year.to_numpy(dtype=float)
        days_since_start = (dt - self.ref_date).dt.days.to_numpy(dtype=float)
        days_in_month = dt.dt.days_in_month.to_numpy(dtype=float)

        dist = df["distance"].to_numpy(dtype=float)
        weight = df["weight"].to_numpy(dtype=float)
        mi = df["market_index"].to_numpy(dtype=float)

        p_lat = df["pickup_lat"].to_numpy(dtype=float)
        p_lon = df["pickup_lon"].to_numpy(dtype=float)
        d_lat = df["delivery_lat"].to_numpy(dtype=float)
        d_lon = df["delivery_lon"].to_numpy(dtype=float)

        hav = haversine_miles(p_lat, p_lon, d_lat, d_lon)
        circuity = np.clip(dist / np.maximum(hav, 1.0), 1.0, 3.0)
        b_sin, b_cos = bearing_sin_cos(p_lat, p_lon, d_lat, d_lon)

        is_q_month = np.isin(month, [3, 6, 9, 12])
        q_end_ramp = np.where(is_q_month, np.maximum(0.0, dom - 20.0) / 10.0, 0.0)

        feat = pd.DataFrame(
            {
                "distance": dist,
                "log_distance": np.log1p(dist),
                "sqrt_distance": np.sqrt(dist),
                "inv_distance": 1.0 / dist,
                "weight": weight,
                "log_weight": np.log1p(weight),
                "weight_per_mile": weight / dist,
                "is_heavy_load": (weight >= 40_000.0).astype(float),
                "weight_was_negative": df["weight_was_negative"].to_numpy(dtype=float),
                "weight_was_missing": df["weight_was_missing"].to_numpy(dtype=float),
                "market_index": mi,
                "market_index_sq": mi ** 2,
                "market_x_inv_dist": mi / dist,
                "market_index_was_missing": df["market_index_was_missing"].to_numpy(dtype=float),
                "pickup_lat": p_lat,
                "pickup_lon": p_lon,
                "delivery_lat": d_lat,
                "delivery_lon": d_lon,
                "lat_diff": d_lat - p_lat,
                "lon_diff": d_lon - p_lon,
                "abs_lat_diff": np.abs(d_lat - p_lat),
                "abs_lon_diff": np.abs(d_lon - p_lon),
                "mid_lat": 0.5 * (p_lat + d_lat),
                "mid_lon": 0.5 * (p_lon + d_lon),
                "haversine_miles": hav,
                "circuity_clipped": circuity,
                "bearing_sin": b_sin,
                "bearing_cos": b_cos,
                "year": year,
                "month": month,
                "day": dom,
                "dayofweek": dow,
                "dayofyear": doy,
                "days_since_start": days_since_start,
                "is_weekend": (dow >= 5).astype(float),
                "is_month_end": (dom >= 25).astype(float),
                "days_to_month_end": days_in_month - dom,
                "is_quarter_end": (is_q_month & (dom >= 24)).astype(float),
                "q_end_ramp": q_end_ramp,
                "sin_dow": np.sin(2.0 * np.pi * dow / 7.0),
                "cos_dow": np.cos(2.0 * np.pi * dow / 7.0),
                "sin_doy": np.sin(2.0 * np.pi * doy / 365.25),
                "cos_doy": np.cos(2.0 * np.pi * doy / 365.25),
                "sin_dom": np.sin(2.0 * np.pi * dom / 31.0),
                "cos_dom": np.cos(2.0 * np.pi * dom / 31.0),
                "equipment": df["equipment"].astype(str).values,
            },
            index=df.index,
        )
        return feat

    def _expanding_past_target_encoding(
        self,
        dates: pd.Series,
        pickups: pd.Series,
        deliveries: pd.Series,
        routes: pd.Series,
        rpm_wins: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute strictly past-only expanding-window smoothed target encodings."""
        n = len(dates)
        p_enc = np.empty(n, dtype=float)
        d_enc = np.empty(n, dtype=float)
        r_enc = np.empty(n, dtype=float)

        time_blocks = pd.to_datetime(dates).dt.to_period(self.block_freq)
        order = np.argsort(time_blocks.to_numpy(), kind="mergesort")

        p_vals = pickups.astype(str).to_numpy()
        d_vals = deliveries.astype(str).to_numpy()
        r_vals = routes.astype(str).to_numpy()
        blocks_sorted = time_blocks.to_numpy()[order]

        past_sum_global = 0.0
        past_cnt_global = 0
        p_sum: dict[str, float] = defaultdict(float)
        p_cnt: dict[str, int] = defaultdict(int)
        d_sum: dict[str, float] = defaultdict(float)
        d_cnt: dict[str, int] = defaultdict(int)
        r_sum: dict[str, float] = defaultdict(float)
        r_cnt: dict[str, int] = defaultdict(int)

        idx = 0
        while idx < n:
            current_block = blocks_sorted[idx]
            end = idx + 1
            while end < n and blocks_sorted[end] == current_block:
                end += 1

            # Encode entire current block using ONLY strictly earlier blocks
            hist_prior = (
                past_sum_global / past_cnt_global
                if past_cnt_global > 0
                else self.initial_global_prior
            )
            has_sufficient_history = past_cnt_global >= self.min_history_rows

            for pos in range(idx, end):
                orig_i = order[pos]
                if not has_sufficient_history:
                    p_enc[orig_i] = hist_prior
                    d_enc[orig_i] = hist_prior
                    r_enc[orig_i] = hist_prior
                else:
                    pk, dk, rk = p_vals[orig_i], d_vals[orig_i], r_vals[orig_i]
                    p_enc[orig_i] = (p_sum[pk] + self.smoothing * hist_prior) / (p_cnt[pk] + self.smoothing)
                    d_enc[orig_i] = (d_sum[dk] + self.smoothing * hist_prior) / (d_cnt[dk] + self.smoothing)
                    r_enc[orig_i] = (r_sum[rk] + self.smoothing * hist_prior) / (r_cnt[rk] + self.smoothing)

            # Accumulate current block targets only after encoding the block
            for pos in range(idx, end):
                orig_i = order[pos]
                y = float(rpm_wins[orig_i])
                past_sum_global += y
                past_cnt_global += 1
                pk, dk, rk = p_vals[orig_i], d_vals[orig_i], r_vals[orig_i]
                p_sum[pk] += y
                p_cnt[pk] += 1
                d_sum[dk] += y
                d_cnt[dk] += 1
                r_sum[rk] += y
                r_cnt[rk] += 1

            idx = end

        return p_enc, d_enc, r_enc

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        self.ref_date = pd.to_datetime(train_df["date"]).min()
        feat = self._build_base_features(train_df)

        rpm = (train_df["posted_rate"] / train_df["distance"]).to_numpy(dtype=float)
        # Winsorize target when computing TE priors so 1.4% corruptions do not skew city means
        rpm_wins = np.clip(rpm, 1.25, 4.30)
        self.global_rpm_mean = float(np.mean(rpm_wins))

        routes = train_df["pickup"].astype(str) + "->" + train_df["delivery"].astype(str)

        # Strictly past-only expanding-window target encoding (zero future leakage)
        p_past, d_past, r_past = self._expanding_past_target_encoding(
            dates=train_df["date"],
            pickups=train_df["pickup"],
            deliveries=train_df["delivery"],
            routes=routes,
            rpm_wins=rpm_wins,
        )
        feat["pickup_rpm_te"] = p_past
        feat["delivery_rpm_te"] = d_past
        feat["route_rpm_te"] = r_past

        # Preserve full-training target maps for future inference (e.g. Nov-Dec validation)
        self.pickup_rpm_map = _smoothed_target_map(train_df["pickup"], rpm_wins, self.global_rpm_mean, self.smoothing)
        self.delivery_rpm_map = _smoothed_target_map(train_df["delivery"], rpm_wins, self.global_rpm_mean, self.smoothing)
        self.route_rpm_map = _smoothed_target_map(routes, rpm_wins, self.global_rpm_mean, self.smoothing)
        return feat

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        feat = self._build_base_features(df)
        routes = df["pickup"].astype(str) + "->" + df["delivery"].astype(str)
        feat["pickup_rpm_te"] = df["pickup"].astype(str).map(self.pickup_rpm_map).fillna(self.global_rpm_mean).to_numpy()
        feat["delivery_rpm_te"] = df["delivery"].astype(str).map(self.delivery_rpm_map).fillna(self.global_rpm_mean).to_numpy()
        feat["route_rpm_te"] = routes.map(self.route_rpm_map).fillna(self.global_rpm_mean).to_numpy()
        return feat
