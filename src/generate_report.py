"""Generate a clean multi-page PDF assessment report at reports/assessment_report.pdf."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pandas as pd


TEAL = "#064A56"
SLATE = "#455A60"
LIGHT_BG = "#F2F6F7"
ACCENT = "#D95D39"
BORDER = "#CBD7DA"


def _new_page(figsize=(8.5, 11.0)):
    fig = plt.figure(figsize=figsize, dpi=150)
    fig.patch.set_facecolor("white")
    return fig


def _add_header(fig, title: str, subtitle: str, page_num: int):
    fig.text(0.06, 0.955, "SPOTTER ML ENGINEERING ASSESSMENT", fontsize=8.5, fontweight="bold", color=ACCENT)
    fig.text(0.06, 0.930, title, fontsize=16, fontweight="bold", color=TEAL)
    fig.text(0.06, 0.910, subtitle, fontsize=9.5, color=SLATE)
    line = plt.Line2D([0.06, 0.94], [0.898, 0.898], transform=fig.transFigure, color=TEAL, linewidth=1.5)
    fig.add_artist(line)
    fig.text(0.94, 0.025, f"Page {page_num} of 6", fontsize=8, color=SLATE, ha="right")
    fig.text(0.06, 0.025, "Spotter Freight Rate Prediction Pipeline", fontsize=8, color=SLATE)


def _add_box(fig, x, y, w, h, title, body_lines, bg=LIGHT_BG, border=BORDER):
    ax = fig.add_axes([x, y, w, h])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    rect = plt.Rectangle((0, 0), 1, 1, facecolor=bg, edgecolor=border, linewidth=1.0)
    ax.add_patch(rect)
    title_y = 0.88 if h >= 0.12 else 0.82
    body_y = 0.76 if h >= 0.12 else 0.56
    ax.text(0.03, title_y, title, fontsize=10.5, fontweight="bold", color=TEAL, va="top", parse_math=False)
    ax.text(0.03, body_y, "\n".join(body_lines), fontsize=8.5, color="#1D2D33", va="top", linespacing=1.42, parse_math=False)


def _embed_image(fig, img_path: Path, x, y, w, h, caption: str | None = None):
    ax = fig.add_axes([x, y, w, h])
    img = mpimg.imread(str(img_path))
    ax.imshow(img)
    ax.axis("off")
    if caption:
        fig.text(x, y - 0.015, caption, fontsize=8, color=SLATE, style="italic")


def build_report(output_pdf: Path) -> None:
    metrics = json.loads(Path("models/validation_metrics.json").read_text(encoding="utf-8"))
    summary_df = pd.DataFrame(metrics["summary"])
    folds_df = pd.DataFrame(metrics["folds"])
    dec_df = pd.read_csv("data/december-chart-inputs.csv")
    val_pred_df = pd.read_csv("validation_predictions.csv")

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(output_pdf) as pdf:
        # PAGE 1: Executive Summary & Dataset Overview
        fig = _new_page()
        _add_header(
            fig,
            "Freight Rate Prediction — Assessment Report",
            "End-to-end modeling, leakage detection, chronological validation, and December 2025 forecast",
            1,
        )
        _add_box(
            fig, 0.06, 0.75, 0.88, 0.13,
            "1. Project Objective & Scope",
            [
                "Build a reproducible, leakage-free machine learning pipeline to predict spot freight posted_rate ($)",
                "for 12,000 future loads in data/validation.csv (Nov-Dec 2025) and 31 fixed-lane December 2025",
                "loads (Lexington -> Fort Wayne, 360 miles, Dry Van, 32,000 lb) using data/train-test.csv (Jan-Oct 2025).",
            ],
        )
        _add_box(
            fig, 0.06, 0.54, 0.42, 0.19,
            "2. Dataset Overview",
            [
                "• Development set: 48,000 rows x 14 cols",
                "  Date span: 2025-01-01 to 2025-10-31",
                "• Validation set: 12,000 rows x 13 cols",
                "  Date span: 2025-11-01 to 2025-12-31",
                "• Equipment: Dry Van (56.7%), Reefer (25.1%),",
                "  Flatbed (18.2%) across 64 train / 72 val cities",
            ],
        )
        _add_box(
            fig, 0.52, 0.54, 0.42, 0.19,
            "3. Selected Model & Key Metrics",
            [
                f"• Winner: {metrics['best_model']}",
                f"• 3-Fold Mean MAE: ${summary_df.iloc[0]['mean_mae']:.2f}",
                f"• 3-Fold Mean RMSE: ${summary_df.iloc[0]['mean_rmse']:.2f}",
                f"• 3-Fold Mean R²: {summary_df.iloc[0]['mean_r2']:.5f}",
                f"• Clean-Band MAE (excl. 1.4% corruptions): ${summary_df.iloc[0]['mean_clean_mae']:.2f}",
                f"• Val Predictions Mean: ${val_pred_df['predicted_rate'].mean():,.2f}",
            ],
        )
        _add_box(
            fig, 0.06, 0.08, 0.88, 0.44,
            "4. Critical Exploratory & Data-Quality Findings",
            [
                "1) quote_signal Regime-Shift Leakage Trap: Monthly correlation with rate-per-mile (RPM) flips from",
                "   +0.98..+0.997 (Jan-Mar, Jun, Sep) to -0.99 (Apr-May, Jul, Oct), and collapses to pure uncorrelated",
                "   noise in Aug (r = -0.020) and in Nov-Dec validation (corr with distance = +0.017 / +0.006).",
                "   Dropping quote_signal prevents catastrophic out-of-time generalization failure.",
                "",
                "2) Sign-Flipped Weights: 292 train rows and 145 val rows have negative weights [-47,500, -5,000]",
                "   mirroring valid [5,000, 47,500] lb loads. Repaired via abs(weight) + binary anomaly flag.",
                "",
                "3) Extreme Target Corruptions (1.40%): 674 train rows exhibit extreme RPM (<$1.25 or >$4.30/mi,",
                "   spanning $0.33-$14.13/mi) uncorrelated with features. Filtering them strictly during training",
                "   (while keeping validation folds unmodified) improved direct-rate MAE by >$20/load.",
                "",
                "4) Unseen Validation Cities (8) & Circuity Outliers: Allentown, Charlotte, Chicago, Jackson,",
                "   Knoxville, Laredo, Norfolk, and San Diego appear only in validation. Geographic lat/lon features",
                "   generalize smoothly, while circuity is clipped to [1.0, 3.0] to prevent 78.5x NY-Allentown spikes.",
            ],
        )
        pdf.savefig(fig)
        plt.close(fig)

        # PAGE 2: Data Quality & Leakage Visuals
        fig = _new_page()
        _add_header(
            fig,
            "Data-Quality Treatment & Leakage Analysis",
            "Target outliers, sign-flipped weights, missing-value imputation, and quote_signal regime shifts",
            2,
        )
        _embed_image(
            fig, Path("reports/figures/01_target_and_rpm_distribution.png"),
            0.06, 0.56, 0.88, 0.30,
            "Figure 1: Posted rate distribution (left) and rate-per-mile showing 1.40% extreme target outliers (right).",
        )
        _embed_image(
            fig, Path("reports/figures/02_data_quality_and_leakage.png"),
            0.06, 0.22, 0.88, 0.30,
            "Figure 2: Sign-flipped weights (left) and monthly quote_signal regime shift vs. uncorrelated Nov-Dec validation (right).",
        )
        _add_box(
            fig, 0.06, 0.06, 0.88, 0.13,
            "Missing Value & Coordinate Imputation Policy (Zero Validation Leakage)",
            [
                "• weight (300 train / 165 val nulls): Imputed with training-set median of abs(weight) + missing indicator.",
                "• market_index (374 train / 249 val nulls, absent in Dec inputs): Imputed via training-only Fourier Ridge",
                "  (annual + weekly harmonics), achieving MAE = 0.0266 and R² = 0.803 on unseen Nov-Dec dates.",
            ],
        )
        pdf.savefig(fig)
        plt.close(fig)

        # PAGE 3: EDA Findings
        fig = _new_page()
        _add_header(
            fig,
            "Exploratory Data Analysis Findings",
            "Physical load pricing drivers, temporal/weekly market cycles, and regional geography",
            3,
        )
        _embed_image(
            fig, Path("reports/figures/03_distance_weight_equipment.png"),
            0.06, 0.63, 0.88, 0.24,
            "Figure 3: Nonlinear distance scaling (short-haul RPM premium), weight effect, and Reefer/Flatbed/Dry Van spreads.",
        )
        _embed_image(
            fig, Path("reports/figures/04_temporal_and_market_index.png"),
            0.06, 0.34, 0.88, 0.25,
            "Figure 4: Daily RPM trend with quarter-end surges (Mar/Jun/Sep) and market_index 7-day + annual cycles.",
        )
        _embed_image(
            fig, Path("reports/figures/05_geographic_patterns.png"),
            0.06, 0.06, 0.88, 0.24,
            "Figure 5: Origin rate-per-mile geography across 64 train cities and 8 unseen validation cities.",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # PAGE 4: Feature Engineering & Correlations
        fig = _new_page()
        _add_header(
            fig,
            "Feature Engineering & Leakage-Free Pipeline",
            "Domain-grounded spatial, calendar, physics, and out-of-fold target features",
            4,
        )
        _add_box(
            fig, 0.06, 0.56, 0.42, 0.31,
            "Engineered Features (49 total; 48 tree)",
            [
                "• Load Physics: distance, log/sqrt/inv_distance,",
                "  weight, log_weight, weight_per_mile, is_heavy_load",
                "• Market & Quality: market_index, market_index_sq,",
                "  market_x_inv_dist, negative/missing flags",
                "• Calendar & Freight Cycles: month, day, dow, doy,",
                "  is_weekend, is_month_end, days_to_month_end,",
                "  is_quarter_end, q_end_ramp, sin/cos harmonics,",
                "  days_since_start (excluded from tree splits)",
                "• Geography: pickup/delivery lat/lon, diffs,",
                "  midpoint, haversine_miles, circuity_clipped,",
                "  bearing sin/cos (directional lane angle)",
                "• Past-Only Target Priors: Expanding-window",
                "  daily strictly past-only Bayesian-smoothed",
                "  pickup, delivery, route RPM (m=40, min=300)",
            ],
        )
        _embed_image(
            fig, Path("reports/figures/06_correlation_heatmap.png"),
            0.50, 0.54, 0.44, 0.34,
            "Figure 6: Numeric feature correlation matrix.",
        )
        _add_box(
            fig, 0.06, 0.08, 0.88, 0.42,
            "Why Rate-Per-Mile (RPM) Target Scaling + Coordinate Generalization Works",
            [
                "1) Physics-Aligned Target Scaling: Freight rates scale roughly linearly with distance while RPM",
                "   decays hyperbolically with distance due to fixed linehaul costs (modeled via inv_distance and",
                "   log_distance). Predicting RPM = posted_rate / distance and multiplying by distance stabilizes",
                "   variance across $170 to $13,000 loads and prevents long-haul outliers from dominating loss.",
                "",
                "2) Tree Extrapolation Safety: Decision trees cannot extrapolate unbounded linear date indices",
                "   (days_since_start) into future months. Excluding raw linear trend from tree splits while",
                "   retaining cyclical sin/cos harmonics, quarter-end ramps, and Fourier-imputed market_index",
                "   prevents the +$100–$250 over-extrapolation bias seen in Ridge models on Fold 2 (Jul-Aug).",
                "",
                "3) Generalizing to Unseen Cities: Using expanding-window strictly past-only Bayesian smoothing",
                "   (m=40) for city/route priors alongside continuous lat/lon/bearing/haversine features ensures",
                "   zero temporal leakage and accurate regional pricing for the 8 unseen validation cities.",
            ],
        )
        pdf.savefig(fig)
        plt.close(fig)

        # PAGE 5: Validation Strategy & Model Comparison
        fig = _new_page()
        _add_header(
            fig,
            "Chronological Validation & Model Comparison",
            "3-fold expanding-window backtesting simulating future 2-month prediction horizons",
            5,
        )
        _add_box(
            fig, 0.06, 0.76, 0.88, 0.12,
            "Validation Split Design (Zero Future Leakage)",
            [
                "• Fold 1: Train Jan-Apr 2025 (19,110 rows) -> Validate May-Jun 2025 (9,696 rows)",
                "• Fold 2: Train Jan-Jun 2025 (28,806 rows) -> Validate Jul-Aug 2025 (9,671 rows)",
                "• Fold 3: Train Jan-Aug 2025 (38,477 rows) -> Validate Sep-Oct 2025 (9,523 rows, primary 80/20 holdout)",
            ],
        )
        # Model table
        ax_tbl = fig.add_axes([0.06, 0.45, 0.88, 0.28])
        ax_tbl.axis("off")
        cols = ["Model", "Mean MAE", "Mean RMSE", "Mean R²", "Clean MAE", "Fold 3 MAE", "Fold 3 R²"]
        cell_text = []
        for _, r in summary_df.iterrows():
            cell_text.append([
                r["model"],
                f"${r['mean_mae']:.2f}",
                f"${r['mean_rmse']:.2f}",
                f"{r['mean_r2']:.5f}",
                f"${r['mean_clean_mae']:.2f}",
                f"${r['fold3_mae']:.2f}",
                f"{r['fold3_r2']:.5f}",
            ])
        tbl = ax_tbl.table(
            cellText=cell_text,
            colLabels=cols,
            colWidths=[0.30, 0.11, 0.12, 0.11, 0.11, 0.125, 0.125],
            loc="center",
            cellLoc="center",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.8)
        tbl.scale(1.0, 1.45)
        for (row, col), cell in tbl.get_celld().items():
            if col == 0 and row > 0:
                cell._loc = "left"
            if row == 0:
                cell.set_facecolor(TEAL)
                cell.set_text_props(color="white", fontweight="bold")
            elif row == 1:
                cell.set_facecolor("#E6F2F4")
                cell.set_text_props(fontweight="bold")
            else:
                cell.set_facecolor("white")
            cell.set_edgecolor(BORDER)

        _embed_image(
            fig, Path("reports/figures/07_model_comparison.png"),
            0.06, 0.17, 0.88, 0.25,
            "Figure 7: 3-fold expanding-window chronological MAE and R² across all 7 candidate models.",
        )
        _add_box(
            fig, 0.06, 0.055, 0.88, 0.095,
            "Model Selection Reasoning",
            [
                f"HistGradientBoosting (L2, RPM) achieved the best 3-fold mean MAE (${summary_df.iloc[0]['mean_mae']:.2f}), "
                f"RMSE (${summary_df.iloc[0]['mean_rmse']:.2f}), R² ({summary_df.iloc[0]['mean_r2']:.5f}),",
                f"and clean-band MAE (${summary_df.iloc[0]['mean_clean_mae']:.2f}), outperforming Random Forest, "
                "Extra Trees, Ridge, and Hybrid Ridge+HGB across folds.",
            ],
        )
        pdf.savefig(fig)
        plt.close(fig)

        # PAGE 6: December Chart & Limitations
        fig = _new_page()
        _add_header(
            fig,
            "December 2025 Prediction Chart & Limitations",
            "Fixed-lane inference (Lexington -> Fort Wayne, 360 mi, Dry Van, 32,000 lb) & production caveats",
            6,
        )
        _embed_image(
            fig, Path("scorer_results/candidate_december.png"),
            0.06, 0.50, 0.88, 0.36,
            "Figure 8: Official score.py output chart for December 1-31, 2025.",
        )
        dec25_val = float(dec_df.loc[dec_df["date"] == "2025-12-25", "predicted_rate"].iloc[0])
        dec31_val = float(dec_df.loc[dec_df["date"] == "2025-12-31", "predicted_rate"].iloc[0])
        _add_box(
            fig, 0.06, 0.28, 0.88, 0.19,
            "December 2025 Forecast Interpretation",
            [
                f"• Predicted range across Dec 1-31: ${dec_df['predicted_rate'].min():.2f} to ${dec_df['predicted_rate'].max():.2f} "
                f"(mean ${dec_df['predicted_rate'].mean():.2f}, ~${dec_df['predicted_rate'].mean()/360.0:.2f}/mile).",
                "• Captures the weekly freight cycle (Sun/Mon troughs, Thursday peaks) driven by Fourier-imputed",
                f"  market_index and calendar features, plus the late-December Q4 year-end climb (${dec25_val:.2f} on Dec 25,",
                f"  ${dec31_val:.2f} on Dec 31), matching historical Lexington -> Fort Wayne Dry Van loads ($788-$870).",
            ],
        )
        _add_box(
            fig, 0.06, 0.06, 0.88, 0.19,
            "Limitations & Future Work",
            [
                f"• Irreducible Target Noise: ~1.40% extreme RPM outliers dominate total squared error, creating a "
                f"~${summary_df.iloc[0]['mean_rmse']:.0f} RMSE floor",
                f"  on unmodified folds despite a ${summary_df.iloc[0]['mean_clean_rmse']:.2f} 3-fold clean-band RMSE.",
                "• December market_index Availability: Because december-chart-inputs.csv omits market_index, December",
                "  predictions rely on our training-only Fourier market_index estimator (R²=0.803 on Nov-Dec validation).",
                "• Temporal Extrapolation: Tree models bound rate predictions within historical seasonal regimes; if a",
                "  multi-year structural inflation shift occurs, retraining on a rolling recent window is recommended.",
            ],
        )
        pdf.savefig(fig)
        plt.close(fig)

    print(f"Generated assessment report PDF: {output_pdf}")


if __name__ == "__main__":
    build_report(Path("reports/assessment_report.pdf"))
