"""
Analysis Script — Step 3 of the Combined Pipeline
==================================================
Reads classified_issues.csv and produces the statistical outputs
needed to answer the four Research Questions.

SETUP:
    pip install pandas scipy matplotlib seaborn

USAGE:
    python analysis.py
    python analysis.py --input output/classified_issues.csv
"""

import os
import argparse
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

OUTPUT_DIR  = "output/analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def cliffs_delta(a, b):
    """Non-parametric effect size. Returns delta and interpretation."""
    a, b = list(a), list(b)
    n = len(a) * len(b)
    more = sum(ai > bi for ai in a for bi in b)
    less = sum(ai < bi for ai in a for bi in b)
    delta = (more - less) / n
    magnitude = (
        "negligible" if abs(delta) < 0.147 else
        "small"      if abs(delta) < 0.33  else
        "medium"     if abs(delta) < 0.474 else
        "large"
    )
    return round(delta, 4), magnitude


def mannwhitney(a, b, label):
    """Run Mann-Whitney U and report results."""
    a = a.dropna()
    b = b.dropna()
    if len(a) < 5 or len(b) < 5:
        return {"test": label, "note": "insufficient data"}
    stat, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    delta, mag = cliffs_delta(a, b)
    return {
        "comparison":       label,
        "n_energy":         len(a),
        "n_control":        len(b),
        "median_energy":    round(a.median(), 2),
        "median_control":   round(b.median(), 2),
        "U_statistic":      round(stat, 2),
        "p_value":          round(p, 6),
        "significant":      p < 0.05,
        "cliffs_delta":     delta,
        "effect_magnitude": mag,
    }


def save_fig(fig, name):
    path = f"{OUTPUT_DIR}/{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Saved plot: {path}")


# ─────────────────────────────────────────────
# LOAD & PREPARE DATA
# ─────────────────────────────────────────────

def load_data(filepath):
    df = pd.read_csv(filepath, low_memory=False)

    # Parse dates
    for col in ["created_at", "closed_at", "updated_at"]:
        df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)

    # Ensure TTR is numeric
    df["ttr_days"] = pd.to_numeric(df["ttr_days"], errors="coerce")

    # Separate energy/performance issues from control (non-matching)
    df["is_energy"] = df["final_is_relevant"].astype(str).str.lower().isin(["true", "1"])

    log.info(f"Loaded {len(df)} issues | Energy: {df['is_energy'].sum()} | Control: {(~df['is_energy']).sum()}")
    return df


# ─────────────────────────────────────────────
# RQ1 — Characterization of Energy Issues
# ─────────────────────────────────────────────

def rq1_characterization(df):
    log.info("\n── RQ1: Characterization ───────────────────")
    energy_df = df[df["is_energy"]]

    # Category distribution
    cat_dist = energy_df["final_category"].value_counts().reset_index()
    cat_dist.columns = ["category", "count"]
    cat_dist["pct"] = (cat_dist["count"] / len(energy_df) * 100).round(1)
    cat_dist.to_csv(f"{OUTPUT_DIR}/rq1_category_distribution.csv", index=False)
    log.info(f"Category distribution:\n{cat_dist.to_string(index=False)}")

    # Category distribution plot
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=cat_dist, y="category", x="count", palette="Blues_d", ax=ax)
    ax.set_title("RQ1 — Distribution of Energy/Performance Issue Categories")
    ax.set_xlabel("Number of Issues")
    ax.set_ylabel("")
    for bar, (_, row) in zip(ax.patches, cat_dist.iterrows()):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                f'{row["pct"]}%', va="center", fontsize=9)
    save_fig(fig, "rq1_category_distribution")

    # Label usage comparison
    energy_labeled = (energy_df["labels"].notna() & (energy_df["labels"] != "")).mean()
    control_df     = df[~df["is_energy"]]
    control_labeled = (control_df["labels"].notna() & (control_df["labels"] != "")).mean()
    log.info(f"Issues with labels — Energy: {energy_labeled:.1%} | Control: {control_labeled:.1%}")

    # Reporter type (bot vs human)
    reporter_dist = energy_df["reporter_type"].value_counts()
    log.info(f"Reporter types:\n{reporter_dist}")

    # Issues per repo
    issues_per_repo = energy_df.groupby("repo").size().describe()
    log.info(f"Issues per repo:\n{issues_per_repo}")

    return cat_dist


# ─────────────────────────────────────────────────────────────────
# DOMAIN MAP
# ─────────────────────────────────────────────────────────────────

DOMAIN_MAP = {
    "systemd/systemd":                  "Systems",
    "yugabyte/yugabyte-db":             "Systems",
    "redis/redis":                      "Systems",
    "openssl/openssl":                  "Systems",
    "rust-lang/rust":                   "Systems",
    "curl/curl":                        "Systems",
    "libuv/libuv":                      "Systems",
    "duckdb/duckdb":                    "Systems",
    "caddyserver/caddy":                "Systems",
    "ImageMagick/ImageMagick":          "Systems",
    "spring-projects/spring-framework": "Backend",
    "golang/go":                        "Backend",
    "grpc/grpc-java":                   "Backend",
    "netty/netty":                      "Backend",
    "eclipse-vertx/vert.x":            "Backend",
    "etcd-io/etcd":                     "Backend",
    "micronaut-projects/micronaut-core":"Backend",
    "traefik/traefik":                  "Backend",
    "quarkusio/quarkus":                "Backend",
    "prestodb/presto":                  "Backend",
    "pytorch/pytorch":                  "ML/Data",
    "scikit-learn/scikit-learn":        "ML/Data",
    "dask/dask":                        "ML/Data",
    "ray-project/ray":                  "ML/Data",
    "huggingface/transformers":         "ML/Data",
    "dmlc/xgboost":                     "ML/Data",
    "lightgbm-org/LightGBM":           "ML/Data",
    "pandas-dev/pandas":                "ML/Data",
    "keras-team/keras":                 "ML/Data",
    "apache/beam":                      "ML/Data",
    "nodejs/node":                      "Frontend",
    "facebook/react":                   "Frontend",
    "vuejs/vue":                        "Frontend",
    "webpack/webpack":                  "Frontend",
    "vercel/next.js":                   "Frontend",
    "denoland/deno":                    "Frontend",
    "vitejs/vite":                      "Frontend",
    "angular/angular":                  "Frontend",
    "microsoft/vscode":                 "Frontend",
    "sveltejs/svelte":                  "Frontend",
    "flutter/flutter":                  "Mobile",
    "facebook/react-native":            "Mobile",
    "square/okhttp":                    "Mobile",
    "square/retrofit":                  "Mobile",
    "coil-kt/coil":                     "Mobile",
    "bumptech/glide":                   "Mobile",
    "google/ExoPlayer":                 "Mobile",
    "realm/realm-java":                 "Mobile",
    "Alamofire/Alamofire":              "Mobile",
    "javalin/javalin":                  "Mobile",
}

DOMAIN_ORDER  = ["Systems", "Backend", "ML/Data", "Frontend", "Mobile"]
DOMAIN_COLORS = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336"]

CATEGORIES_ORDER = [
    "memory_consumption", "responsiveness_degradation", "profiling_benchmarking",
    "computational_overhead", "performance_regression", "latency_response_time",
    "cpu_consumption", "io_network_overhead", "general_resource_waste", "energy_power_usage",
]

# ─────────────────────────────────────────────────────────────────
# RQ2 — Sustainability Concerns Across Domains
# ─────────────────────────────────────────────────────────────────

def rq2_domain(df):
    log.info("\n-- RQ2: Sustainability Concerns by Domain --")
    energy_df = df[df["is_energy"]].copy()
    energy_df["domain"] = energy_df["repo"].map(DOMAIN_MAP).fillna("Unknown")

    # -- Candidate rate per domain ----------------------------------------
    # DENOMINATOR must be the full corpus (all_issues.csv), not classified_issues.csv.
    # Using classified_issues.csv as denominator gives ~7% instead of the correct ~70%
    # because classified only contains the 6,849 candidates, not the 87,711 total.
    import os as _os
    all_issues_path = _os.path.join(_os.path.dirname(INPUT_FILE), "all_issues.csv")
    if _os.path.exists(all_issues_path):
        log.info(f"Loading full corpus from {all_issues_path} for domain rate denominator")
        full_df = pd.read_csv(all_issues_path, usecols=["repo"])
        full_df["domain"] = full_df["repo"].map(DOMAIN_MAP).fillna("Unknown")
        full_counts = full_df.groupby("domain").size().reset_index(name="total_issues")
    else:
        log.warning("all_issues.csv not found -- domain rates will use candidates as denominator (incorrect)")
        full_counts = None

    all_df = df.copy()
    all_df["domain"] = all_df["repo"].map(DOMAIN_MAP).fillna("Unknown")
    energy_counts = all_df[all_df["is_energy"]].groupby("domain").size().reset_index(name="energy_issues")

    if full_counts is not None:
        domain_stats = full_counts.merge(energy_counts, on="domain", how="left")
        domain_stats["energy_issues"] = domain_stats["energy_issues"].fillna(0).astype(int)
        domain_stats["candidate_rate"] = (domain_stats["energy_issues"] / domain_stats["total_issues"] * 100).round(1)
    else:
        domain_stats = all_df.groupby("domain").apply(lambda x: pd.Series({
            "total_issues":   len(x),
            "energy_issues":  x["is_energy"].sum(),
            "candidate_rate": round(x["is_energy"].mean() * 100, 1),
        })).reset_index()
    domain_stats = domain_stats[domain_stats["domain"].isin(DOMAIN_ORDER)]
    domain_stats["domain"] = pd.Categorical(domain_stats["domain"], categories=DOMAIN_ORDER, ordered=True)
    domain_stats = domain_stats.sort_values("domain")
    domain_stats.to_csv(f"{OUTPUT_DIR}/rq2_domain_stats.csv", index=False)
    log.info(f"Domain stats:\n{domain_stats.to_string(index=False)}")

    # ── Category distribution per domain (%) ─────────────────────
    cat_by_domain = (
        energy_df[energy_df["domain"].isin(DOMAIN_ORDER)]
        .groupby(["domain", "final_category"])
        .size()
        .reset_index(name="count")
    )
    domain_totals = cat_by_domain.groupby("domain")["count"].transform("sum")
    cat_by_domain["pct"] = (cat_by_domain["count"] / domain_totals * 100).round(1)
    cat_by_domain.to_csv(f"{OUTPUT_DIR}/rq2_category_by_domain.csv", index=False)

    # ── Heatmap: category % per domain ───────────────────────────
    pivot = cat_by_domain.pivot(index="final_category", columns="domain", values="pct").fillna(0)
    # Reorder rows and columns
    pivot = pivot.reindex([c for c in CATEGORIES_ORDER if c in pivot.index])
    pivot = pivot.reindex(columns=[d for d in DOMAIN_ORDER if d in pivot.columns])

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrRd",
                linewidths=0.5, ax=ax, cbar_kws={"label": "% of domain issues"})
    ax.set_title("RQ2 — Category Distribution by Domain (%)")
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.tight_layout()
    save_fig(fig, "rq2_category_heatmap")

    # ── Candidate rate bar chart ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(domain_stats["domain"], domain_stats["candidate_rate"],
                  color=DOMAIN_COLORS, edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars, domain_stats["candidate_rate"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f"{val}%", ha="center", va="bottom", fontsize=10)
    ax.set_title("RQ2 — Sustainability Issue Rate by Domain")
    ax.set_ylabel("% of collected issues")
    ax.set_ylim(0, domain_stats["candidate_rate"].max() * 1.2)
    plt.tight_layout()
    save_fig(fig, "rq2_domain_candidate_rate")

    log.info("RQ2 outputs saved.")


# ─────────────────────────────────────────────────────────────────
# RQ3 — Report Quality: Are Sustainability Issues Well Documented?
# ─────────────────────────────────────────────────────────────────

def rq3_quality(df):
    log.info("\n-- RQ3: Report Quality -----------------------")
    energy_df  = df[df["is_energy"] & df["quality_score"].notna()].copy()
    control_df = df[~df["is_energy"] & df["quality_score"].notna()].copy()

    # ── Overall quality comparison ────────────────────────────────
    result = mannwhitney(energy_df["quality_score"], control_df["quality_score"],
                         "energy vs control (quality score)")
    log.info(f"Quality score test:\n{result}")
    pd.DataFrame([result]).to_csv(f"{OUTPUT_DIR}/rq3_quality_mannwhitney.csv", index=False)

    # Descriptive stats
    desc = pd.DataFrame({
        "group":  ["energy_issues", "control"],
        "n":      [len(energy_df), len(control_df)],
        "mean":   [round(energy_df["quality_score"].mean(), 2),
                   round(control_df["quality_score"].mean(), 2)],
        "median": [energy_df["quality_score"].median(),
                   control_df["quality_score"].median()],
        "pct_score_0": [
            round((energy_df["quality_score"]  == 0).mean() * 100, 1),
            round((control_df["quality_score"] == 0).mean() * 100, 1),
        ],
        "pct_score_3_4": [
            round((energy_df["quality_score"]  >= 3).mean() * 100, 1),
            round((control_df["quality_score"] >= 3).mean() * 100, 1),
        ],
    })
    desc.to_csv(f"{OUTPUT_DIR}/rq3_quality_descriptive.csv", index=False)
    log.info(f"Quality descriptive:\n{desc.to_string(index=False)}")

    # ── Quality score distribution plot ──────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    score_vals = [0, 1, 2, 3, 4]
    x = np.arange(len(score_vals))
    width = 0.35
    e_counts = [round((energy_df["quality_score"]  == s).mean() * 100, 1) for s in score_vals]
    c_counts = [round((control_df["quality_score"] == s).mean() * 100, 1) for s in score_vals]
    ax.bar(x - width/2, e_counts, width, label="Energy/Perf issues", color="#e74c3c", alpha=0.8)
    ax.bar(x + width/2, c_counts, width, label="Control issues",     color="#3498db", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Score {s}" for s in score_vals])
    ax.set_ylabel("% of issues")
    ax.set_title("RQ3 — Report Quality Score Distribution")
    ax.legend()
    plt.tight_layout()
    save_fig(fig, "rq3_quality_distribution")

    # ── Quality by category ───────────────────────────────────────
    qual_by_cat = energy_df.groupby("final_category")["quality_score"].agg(
        ["mean", "median", "count"]
    ).round(2).sort_values("mean", ascending=False)
    qual_by_cat.to_csv(f"{OUTPUT_DIR}/rq3_quality_by_category.csv")
    log.info(f"Quality by category:\n{qual_by_cat}")

    # ── Quality by domain ─────────────────────────────────────────
    energy_df["domain"] = energy_df["repo"].map(DOMAIN_MAP).fillna("Unknown")
    qual_by_domain = energy_df[energy_df["domain"].isin(DOMAIN_ORDER)].groupby("domain")["quality_score"].agg(
        ["mean", "median", "count"]
    ).round(2)
    qual_by_domain.to_csv(f"{OUTPUT_DIR}/rq3_quality_by_domain.csv")
    log.info(f"Quality by domain:\n{qual_by_domain}")

    # ── Quality signals presence ──────────────────────────────────
    signals = ["has_numeric_unit", "has_reproduce_steps", "has_code_block", "has_version_info"]
    signal_rows = []
    for sig in signals:
        e_rate = energy_df["quality_signals"].str.contains(sig, na=False).mean()
        c_rate = control_df["quality_signals"].str.contains(sig, na=False).mean()
        signal_rows.append({"signal": sig,
                             "energy_pct": round(e_rate*100,1),
                             "control_pct": round(c_rate*100,1)})
    signals_df = pd.DataFrame(signal_rows)
    signals_df.to_csv(f"{OUTPUT_DIR}/rq3_quality_signals.csv", index=False)
    log.info(f"Quality signals:\n{signals_df.to_string(index=False)}")

    log.info("RQ3 outputs saved.")


# ─────────────────────────────────────────────────────────────────
# RQ4 — Are Sustainability Issues More Likely to Be Abandoned?
# ─────────────────────────────────────────────────────────────────

def rq4_abandonment(df):
    log.info("\n-- RQ4: Abandonment (Stale) Analysis --------")
    energy_df  = df[df["is_energy"]].copy()
    control_df = df[~df["is_energy"]].copy()

    def has_label(labels_str, keyword):
        if pd.isna(labels_str):
            return False
        return keyword.lower() in labels_str.lower()

    # ── Stale label rate ──────────────────────────────────────────
    energy_df["is_stale"]  = energy_df["labels"].apply(lambda x: has_label(x, "stale"))
    control_df["is_stale"] = control_df["labels"].apply(lambda x: has_label(x, "stale"))

    e_stale = energy_df["is_stale"].mean()
    c_stale = control_df["is_stale"].mean()
    log.info(f"Stale rate — Energy: {e_stale:.1%} | Control: {c_stale:.1%}")

    # Chi-square test for stale rate difference
    from scipy.stats import chi2_contingency
    contingency = [
        [energy_df["is_stale"].sum(),  len(energy_df)  - energy_df["is_stale"].sum()],
        [control_df["is_stale"].sum(), len(control_df) - control_df["is_stale"].sum()],
    ]
    chi2, p, dof, _ = chi2_contingency(contingency)
    log.info(f"Chi-square test: chi2={chi2:.3f}, p={p:.6f}, dof={dof}")

    stale_summary = pd.DataFrame([{
        "metric":          "stale_rate",
        "energy_pct":      round(e_stale * 100, 1),
        "control_pct":     round(c_stale * 100, 1),
        "chi2":            round(chi2, 3),
        "p_value":         round(p, 6),
        "significant":     p < 0.05,
    }])
    stale_summary.to_csv(f"{OUTPUT_DIR}/rq4_stale_summary.csv", index=False)

    # ── Stale rate by category ────────────────────────────────────
    stale_by_cat = energy_df.groupby("final_category").apply(lambda x: pd.Series({
        "total":      len(x),
        "stale":      x["is_stale"].sum(),
        "stale_pct":  round(x["is_stale"].mean() * 100, 1),
    })).reset_index().sort_values("stale_pct", ascending=False)
    stale_by_cat.to_csv(f"{OUTPUT_DIR}/rq4_stale_by_category.csv", index=False)
    log.info(f"Stale by category:\n{stale_by_cat.to_string(index=False)}")

    # ── Stale rate by domain ──────────────────────────────────────
    energy_df["domain"] = energy_df["repo"].map(DOMAIN_MAP).fillna("Unknown")
    stale_by_domain = energy_df[energy_df["domain"].isin(DOMAIN_ORDER)].groupby("domain").apply(
        lambda x: pd.Series({
            "total":     len(x),
            "stale":     x["is_stale"].sum(),
            "stale_pct": round(x["is_stale"].mean() * 100, 1),
        })
    ).reset_index()
    stale_by_domain.to_csv(f"{OUTPUT_DIR}/rq4_stale_by_domain.csv", index=False)
    log.info(f"Stale by domain:\n{stale_by_domain.to_string(index=False)}")

    # ── TTR for stale vs non-stale energy issues ──────────────────
    stale_ttr    = energy_df[energy_df["is_stale"]  & energy_df["ttr_days"].notna()]["ttr_days"]
    nonstale_ttr = energy_df[~energy_df["is_stale"] & energy_df["ttr_days"].notna()]["ttr_days"]
    if len(stale_ttr) > 5 and len(nonstale_ttr) > 5:
        ttr_result = mannwhitney(stale_ttr, nonstale_ttr, "stale vs non-stale energy issues (TTR)")
        log.info(f"TTR stale vs non-stale:\n{ttr_result}")
        pd.DataFrame([ttr_result]).to_csv(f"{OUTPUT_DIR}/rq4_stale_ttr.csv", index=False)

    # ── Stale rate bar chart ──────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: energy vs control
    axes[0].bar(["Energy/Perf Issues", "Control Issues"],
                [e_stale * 100, c_stale * 100],
                color=["#e74c3c", "#3498db"], alpha=0.85, edgecolor="white")
    axes[0].set_ylabel("% issues labeled stale")
    axes[0].set_title("RQ4 — Stale Rate: Energy vs Control")
    for i, v in enumerate([e_stale * 100, c_stale * 100]):
        axes[0].text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=11)

    # Right: stale rate by category
    stale_by_cat_plot = stale_by_cat[stale_by_cat["stale"] > 0].sort_values("stale_pct")
    axes[1].barh(stale_by_cat_plot["final_category"], stale_by_cat_plot["stale_pct"],
                 color="#e67e22", alpha=0.85)
    axes[1].set_xlabel("% labeled stale")
    axes[1].set_title("RQ4 — Stale Rate by Category")

    plt.tight_layout()
    save_fig(fig, "rq4_stale_analysis")

    # ── Priority label comparison ─────────────────────────────────
    priority_kw = ["priority", "critical", "urgent", "p0", "p1", "high-priority", "blocker"]
    def has_priority(labels_str):
        if pd.isna(labels_str): return False
        return any(kw in labels_str.lower() for kw in priority_kw)

    e_prio = energy_df["labels"].apply(has_priority).mean()
    c_prio = control_df["labels"].apply(has_priority).mean()
    log.info(f"Priority label rate — Energy: {e_prio:.1%} | Control: {c_prio:.1%}")

    prio_df = pd.DataFrame([{
        "metric": "priority_label_rate",
        "energy_pct": round(e_prio*100,1),
        "control_pct": round(c_prio*100,1),
    }])
    prio_df.to_csv(f"{OUTPUT_DIR}/rq4_priority_summary.csv", index=False)

    log.info("RQ4 outputs saved.")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main(input_file):
    log.info("=" * 55)
    log.info("Analysis — GitHub Energy/Performance Issues Study")
    log.info("=" * 55)

    df = load_data(input_file)

    rq1_characterization(df)
    rq2_domain(df)
    rq3_quality(df)
    rq4_abandonment(df)

    log.info(f"\n── All outputs saved to: {OUTPUT_DIR}")
    log.info("Review CSVs and plots, then include in your paper.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="output/classified_issues.csv")
    args = parser.parse_args()
    main(args.input)
