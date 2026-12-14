"""Exploratory Data Analysis script for Spotter Freight Rate Assessment.

Generates summary statistics (saved to reports/eda_summary.json) and
high-resolution diagnostic plots in reports/figures/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PALETTE = {
    "primary": "#064A56",
    "secondary": "#1F7A8C",
    "accent": "#D95D39",
    "muted": "#6C7A80",
    "grid": "#D9E2E4",
    "Dry Van": "#064A56",
    "Reefer": "#D95D39",
    "Flatbed": "#2A9D8F",
}


def haversine_miles(lat1, lon1, lat2, lon2):
    radius = 3958.7613
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * radius * np.arcsin(np.sqrt(a))


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9DAFB3")
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.8, alpha=0.8)


def main() -> None:
    fig_dir = Path("reports/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    tr = pd.read_csv("data/train-test.csv")
    va = pd.read_csv("data/validation.csv")
    tr["date_dt"] = pd.to_datetime(tr["date"])
    va["date_dt"] = pd.to_datetime(va["date"])
    tr["ym"] = tr["date_dt"].dt.to_period("M").astype(str)
    va["ym"] = va["date_dt"].dt.to_period("M").astype(str)
    tr["rpm"] = tr["posted_rate"] / tr["distance"]
    tr["hav_miles"] = haversine_miles(tr["pickup_lat"], tr["pickup_lon"], tr["delivery_lat"], tr["delivery_lon"])
    va["hav_miles"] = haversine_miles(va["pickup_lat"], va["pickup_lon"], va["delivery_lat"], va["delivery_lon"])
    tr["circuity"] = tr["distance"] / tr["hav_miles"]
    va["circuity"] = va["distance"] / va["hav_miles"]

    # Normal band for clean EDA relationships
    norm = tr[(tr["rpm"] >= 1.25) & (tr["rpm"] <= 4.30)].copy()

    # 1. Target and RPM distributions
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), dpi=180)
    axes[0].hist(tr["posted_rate"], bins=60, color=PALETTE["primary"], alpha=0.88, edgecolor="white")
    axes[0].axvline(tr["posted_rate"].median(), color=PALETTE["accent"], linestyle="--", linewidth=1.8,
                    label=f"Median: ${tr['posted_rate'].median():,.0f}")
    axes[0].set_title("Posted Rate Distribution (Train, n=48,000)", loc="left", fontweight="bold")
    axes[0].set_xlabel("posted_rate ($)")
    axes[0].set_ylabel("Load count")
    axes[0].legend(frameon=False)
    style_axis(axes[0])

    axes[1].hist(tr["rpm"].clip(0, 6.0), bins=70, color=PALETTE["secondary"], alpha=0.88, edgecolor="white")
    axes[1].axvline(1.25, color=PALETTE["accent"], linestyle="--", linewidth=1.5, label="Outlier bounds ($1.25 - $4.30/mi)")
    axes[1].axvline(4.30, color=PALETTE["accent"], linestyle="--", linewidth=1.5)
    axes[1].set_title("Rate per Mile (clipped at $6/mi; 1.40% extreme outliers)", loc="left", fontweight="bold")
    axes[1].set_xlabel("posted_rate / distance ($/mile)")
    axes[1].set_ylabel("Load count")
    axes[1].legend(frameon=False)
    style_axis(axes[1])
    fig.tight_layout()
    fig.savefig(fig_dir / "01_target_and_rpm_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Data quality: Negative weights & quote_signal regime shift
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=180)
    neg_w = tr[tr["weight"] <= 0]["weight"]
    pos_w = tr[tr["weight"] > 0]["weight"]
    axes[0].hist(pos_w, bins=40, color=PALETTE["primary"], alpha=0.8, label=f"Valid (>0): n={len(pos_w):,}")
    axes[0].hist(neg_w, bins=30, color=PALETTE["accent"], alpha=0.9, label=f"Sign-flipped (<0): n={len(neg_w):,}")
    axes[0].set_title("Weight Distribution: Sign-Flip Anomaly (Train)", loc="left", fontweight="bold")
    axes[0].set_xlabel("weight (lb)")
    axes[0].set_ylabel("Load count")
    axes[0].legend(frameon=False)
    style_axis(axes[0])

    months = sorted(tr["ym"].unique())
    corr_rpm = [tr[(tr["ym"] == m) & (tr["rpm"].between(1.25, 4.30))]["quote_signal"].corr(
        tr[(tr["ym"] == m) & (tr["rpm"].between(1.25, 4.30))]["rpm"]) for m in months]
    corr_dist_tr = [tr[tr["ym"] == m]["quote_signal"].corr(tr[tr["ym"] == m]["distance"]) for m in months]
    va_months = sorted(va["ym"].unique())
    corr_dist_va = [va[va["ym"] == m]["quote_signal"].corr(va[va["ym"] == m]["distance"]) for m in va_months]

    all_m = months + va_months
    x = np.arange(len(all_m))
    all_dist_c = corr_dist_tr + corr_dist_va
    colors_bar = [PALETTE["primary"] if m in months else PALETTE["muted"] for m in all_m]
    axes[1].bar(x - 0.18, corr_rpm + [np.nan, np.nan], width=0.36, color=PALETTE["accent"], label="corr(quote_signal, rpm) [Train]")
    axes[1].bar(x + 0.18, all_dist_c, width=0.36, color=colors_bar, label="corr(quote_signal, distance) [Train & Val]")
    axes[1].axhline(0, color="#333333", linewidth=0.9)
    axes[1].axvline(9.5, color="#333333", linestyle=":", linewidth=1.3)
    axes[1].text(9.65, 0.85, "Val\n(Nov-Dec)", fontsize=8.5, color="#333333")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([m[5:] for m in all_m])
    axes[1].set_ylim(-1.12, 1.12)
    axes[1].set_title("quote_signal Regime Shift & Uncorrelated Validation Noise", loc="left", fontweight="bold")
    axes[1].set_xlabel("Month (2025)")
    axes[1].set_ylabel("Pearson correlation")
    axes[1].legend(frameon=False, fontsize=8.5, loc="lower left")
    style_axis(axes[1])
    fig.tight_layout()
    fig.savefig(fig_dir / "02_data_quality_and_leakage.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Distance, weight, equipment vs posted_rate / rpm
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), dpi=180)
    for eq in ["Dry Van", "Flatbed", "Reefer"]:
        sub = norm[norm["equipment"] == eq].sample(min(2500, (norm["equipment"] == eq).sum()), random_state=42)
        axes[0].scatter(sub["distance"], sub["posted_rate"], s=6, alpha=0.25, color=PALETTE[eq], label=eq)
    axes[0].set_title("Posted Rate vs Distance by Equipment", loc="left", fontweight="bold")
    axes[0].set_xlabel("distance (miles)")
    axes[0].set_ylabel("posted_rate ($)")
    axes[0].legend(frameon=False, markerscale=2.5)
    style_axis(axes[0])

    dist_bins = pd.cut(norm["distance"], [0, 200, 400, 600, 900, 1300, 1800, 2500, 3500])
    for eq in ["Dry Van", "Flatbed", "Reefer"]:
        sub = norm[norm["equipment"] == eq]
        grp = sub.groupby(dist_bins, observed=False)["rpm"].mean()
        axes[1].plot(range(len(grp)), grp.values, marker="o", linewidth=2.0, color=PALETTE[eq], label=eq)
    axes[1].set_xticks(range(len(grp)))
    axes[1].set_xticklabels(["<200", "2-400", "4-600", "6-900", "0.9-1.3k", "1.3-1.8k", "1.8-2.5k", "2.5k+"], rotation=30, fontsize=8)
    axes[1].set_title("Mean Rate per Mile Decay vs Distance", loc="left", fontweight="bold")
    axes[1].set_xlabel("Distance bucket (miles)")
    axes[1].set_ylabel("Mean rate/mile ($)")
    axes[1].legend(frameon=False)
    style_axis(axes[1])

    w_clean = norm[norm["weight"].notna()].copy()
    w_clean["abs_weight"] = w_clean["weight"].abs()
    w_bins = pd.cut(w_clean["abs_weight"], [0, 15000, 25000, 32000, 38000, 43000, 48000])
    for eq in ["Dry Van", "Flatbed", "Reefer"]:
        sub = w_clean[w_clean["equipment"] == eq]
        grp = sub.groupby(w_bins, observed=False)["rpm"].mean()
        axes[2].plot(range(len(grp)), grp.values, marker="o", linewidth=2.0, color=PALETTE[eq], label=eq)
    axes[2].set_xticks(range(len(grp)))
    axes[2].set_xticklabels(["<15k", "15-25k", "25-32k", "32-38k", "38-43k", "43k+"], rotation=25, fontsize=8)
    axes[2].set_title("Mean Rate per Mile vs Weight", loc="left", fontweight="bold")
    axes[2].set_xlabel("Weight bucket (lb)")
    axes[2].set_ylabel("Mean rate/mile ($)")
    axes[2].legend(frameon=False)
    style_axis(axes[2])
    fig.tight_layout()
    fig.savefig(fig_dir / "03_distance_weight_equipment.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Temporal trends & market_index
    daily_tr = norm.groupby("date_dt").agg(rpm=("rpm", "mean"), mi=("market_index", "mean")).sort_index()
    daily_va = va.groupby("date_dt").agg(mi=("market_index", "mean")).sort_index()
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 6.8), dpi=180, sharex=True)
    axes[0].plot(daily_tr.index, daily_tr["rpm"], color=PALETTE["primary"], linewidth=1.4, alpha=0.85, label="Daily mean RPM ($/mi)")
    axes[0].plot(daily_tr.index, daily_tr["rpm"].rolling(7, center=True).mean(), color=PALETTE["accent"], linewidth=2.2, label="7-day rolling mean")
    axes[0].set_title("Daily Mean Rate per Mile (Jan-Oct 2025, Clean Band)", loc="left", fontweight="bold")
    axes[0].set_ylabel("Rate per mile ($)")
    axes[0].legend(frameon=False)
    style_axis(axes[0])

    axes[1].plot(daily_tr.index, daily_tr["mi"], color=PALETTE["secondary"], linewidth=1.4, label="Train market_index (Jan-Oct)")
    axes[1].plot(daily_va.index, daily_va["mi"], color=PALETTE["accent"], linewidth=1.4, label="Validation market_index (Nov-Dec)")
    axes[1].set_title("Daily Mean market_index: Weekly Cycle + Annual Wave", loc="left", fontweight="bold")
    axes[1].set_ylabel("market_index")
    axes[1].set_xlabel("Date (2025)")
    axes[1].legend(frameon=False)
    style_axis(axes[1])
    fig.tight_layout()
    fig.savefig(fig_dir / "04_temporal_and_market_index.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Geographic patterns & unseen validation cities
    city_tr = norm.groupby("pickup").agg(lat=("pickup_lat", "first"), lon=("pickup_lon", "first"), rpm=("rpm", "mean")).reset_index()
    va_only = sorted(set(va["pickup"]).union(set(va["delivery"])) - set(tr["pickup"]).union(set(tr["delivery"])))
    city_va_new = va[va["pickup"].isin(va_only)].groupby("pickup").agg(lat=("pickup_lat", "first"), lon=("pickup_lon", "first")).reset_index()

    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=180)
    sc = ax.scatter(city_tr["lon"], city_tr["lat"], c=city_tr["rpm"], cmap="YlGnBu", s=95, edgecolors="#1D2D33", linewidths=0.7, label="Train cities (64)")
    ax.scatter(city_va_new["lon"], city_va_new["lat"], marker="^", s=130, color=PALETTE["accent"], edgecolors="black", linewidths=0.8, label="Unseen validation cities (8)")
    for _, row in city_va_new.iterrows():
        ax.annotate(row["pickup"], (row["lon"], row["lat"]), xytext=(5, 4), textcoords="offset points", fontsize=8, fontweight="bold", color=PALETTE["accent"])
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Mean origin rate/mile ($)")
    ax.set_title("Origin City Geography: Mean Rate/Mile & 8 Unseen Validation Cities", loc="left", fontweight="bold")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(frameon=False, loc="lower left")
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(fig_dir / "05_geographic_patterns.png", bbox_inches="tight")
    plt.close(fig)

    # 6. Correlation heatmap
    corr_df = norm[["distance", "weight", "market_index", "quote_signal", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "posted_rate", "rpm"]].copy()
    corr_df["weight_abs"] = corr_df["weight"].abs()
    corr_df = corr_df.drop(columns=["weight"])
    cmat = corr_df.corr()
    fig, ax = plt.subplots(figsize=(8.6, 6.8), dpi=180)
    im = ax.imshow(cmat.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cmat.columns)))
    ax.set_yticks(range(len(cmat.columns)))
    ax.set_xticklabels(cmat.columns, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticklabels(cmat.columns, fontsize=8.5)
    for i in range(len(cmat.columns)):
        for j in range(len(cmat.columns)):
            val = cmat.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5, color="white" if abs(val) > 0.5 else "#1D2D33")
    fig.colorbar(im, ax=ax, shrink=0.82)
    ax.set_title("Feature Correlation Matrix (Clean Training Band)", loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "06_correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "train_shape": list(tr.shape),
        "val_shape": list(va.shape),
        "train_nulls": tr.isna().sum().to_dict(),
        "val_nulls": va.isna().sum().to_dict(),
        "train_neg_weight_count": int((tr["weight"] <= 0).sum()),
        "val_neg_weight_count": int((va["weight"] <= 0).sum()),
        "train_rpm_outliers_count": int(((tr["rpm"] < 1.25) | (tr["rpm"] > 4.30)).sum()),
        "val_only_cities": va_only,
        "monthly_qs_corr_rpm": dict(zip(months, [round(float(v), 4) for v in corr_rpm])),
        "monthly_qs_corr_dist_val": dict(zip(va_months, [round(float(v), 4) for v in corr_dist_va])),
    }
    Path("reports/eda_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("Generated 6 EDA plots and reports/eda_summary.json")


if __name__ == "__main__":
    main()
