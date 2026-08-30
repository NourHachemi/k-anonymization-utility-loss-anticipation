import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os


# CONFIGURATION

DATA_PATH = "../data/diabetic_data_nettoyé.csv"

QI_SET_1 = ["race", "gender", "age"]
QI_SET_2 = ["race", "gender", "age", "time_in_hospital", "number_diagnoses"]

K_VALUES = [2, 5, 10, 20, 50]

UTILITY_COLUMNS = [
    "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency", "number_inpatient"
]

# Age generalization hierarchy
AGE_GENERALIZATION = {
    "[0-10)":  "[0-30)",
    "[10-20)": "[0-30)",
    "[20-30)": "[0-30)",
    "[30-40)": "[30-60)",
    "[40-50)": "[30-60)",
    "[50-60)": "[30-60)",
    "[60-70)": "[60-100)",
    "[70-80)": "[60-100)",
    "[80-90)": "[60-100)",
    "[90-100)":"[60-100)",
}

RESULTS_DIR = "../results/diabetes/"
os.makedirs(RESULTS_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
print(f"Dataset loaded: {df.shape}")



# PRIVACY METRICS

def compute_privacy_metrics(df, qi):
    groups = df.groupby(qi).size()
    k_min = groups.min()
    unique_count = (groups == 1).sum()
    unique_percent = unique_count / len(df) * 100
    num_classes = len(groups)
    avg_class_size = groups.mean()
    return {
        "k_min": k_min,
        "unique_percent": unique_percent,
        "num_classes": num_classes,
        "avg_class_size": avg_class_size,
        "groups": groups
    }



# UTILITY METRICS

def compute_distortion(df1, df2):
    distortions = []
    for col in UTILITY_COLUMNS:
        m1 = df1[col].mean()
        m2 = pd.to_numeric(df2[col], errors="coerce").mean()
        if m1 == 0 or pd.isna(m1) or pd.isna(m2):
            continue
        d = abs(m1 - m2) / m1
        distortions.append(d)
    return np.mean(distortions) if distortions else 0.0


def compute_corr_loss(df1, df2):
    df1_num = df1[UTILITY_COLUMNS].apply(pd.to_numeric, errors="coerce")
    df2_num = df2[UTILITY_COLUMNS].apply(pd.to_numeric, errors="coerce")
    corr1 = df1_num.corr()
    corr2 = df2_num.corr()
    diff = (corr1 - corr2).abs().values.flatten()
    diff = diff[~np.isnan(diff)]
    return diff.mean() if len(diff) > 0 else 0.0


def compute_tvd(df1, df2, categorical_cols):
    """Total Variation Distance on categorical QI columns."""
    tvd_list = []
    for col in categorical_cols:
        p = df1[col].value_counts(normalize=True)
        q = df2[col].value_counts(normalize=True)
        all_vals = p.index.union(q.index)
        p = p.reindex(all_vals, fill_value=0)
        q = q.reindex(all_vals, fill_value=0)
        tvd = 0.5 * (p - q).abs().sum()
        tvd_list.append(tvd)
    return np.mean(tvd_list) if tvd_list else 0.0


def compute_suppression_rate(df_anon, qi):
    """Proportion of rows where at least one QI was suppressed."""
    mask = df_anon[qi[0]] == "*"
    return mask.sum() / len(df_anon)



# ANONYMIZATION: SUPPRESSION

def apply_k_anonymity_suppression(df, qi, k):
    df_anon = df.copy()
    group_sizes = df_anon.groupby(qi)[qi[0]].transform("size")
    mask = group_sizes < k
    for col in qi:
        df_anon[col] = df_anon[col].astype("object")
    df_anon.loc[mask, qi] = "*"
    return df_anon



# ANONYMIZATION: GENERALIZATION

def apply_k_anonymity_generalization(df, qi, k):
    """
    Generalization-based k-anonymity.
    Generalizes the 'age' column using a 3-level hierarchy,
    then suppresses remaining small groups.
    """
    df_anon = df.copy()

    if "age" in qi:
        df_anon["age"] = df_anon["age"].map(AGE_GENERALIZATION).fillna(df_anon["age"])

    for col in qi:
        df_anon[col] = df_anon[col].astype("object")

    group_sizes = df_anon.groupby(qi)[qi[0]].transform("size")
    mask = group_sizes < k
    df_anon.loc[mask, qi] = "*"

    return df_anon



# P_SMALL

def compute_p_small(groups, k):
    total = len(groups)
    small = (groups < k).sum()
    return small / total if total > 0 else 0.0



# ANALYSIS PIPELINE

def run_analysis(qi, label, method="suppression"):
    print(f"\nRunning [{method}] analysis for: {label}")

    baseline = compute_privacy_metrics(df, qi)
    categorical_qi = [c for c in qi if df[c].dtype == object or df[c].nunique() < 30]

    results = []
    results.append({
        "method": method,
        "dataset": "original",
        "k": 1,
        "k_min": baseline["k_min"],
        "unique_percent": baseline["unique_percent"],
        "avg_class_size": baseline["avg_class_size"],
        "distortion": 0.0,
        "corr_loss": 0.0,
        "tvd": 0.0,
        "suppression_rate": 0.0,
        "p_small": np.nan
    })

    for k in K_VALUES:
        if method == "suppression":
            df_k = apply_k_anonymity_suppression(df, qi, k)
        else:
            df_k = apply_k_anonymity_generalization(df, qi, k)

        privacy = compute_privacy_metrics(df_k, qi)
        distortion = compute_distortion(df, df_k)
        corr_loss = compute_corr_loss(df, df_k)
        tvd = compute_tvd(df, df_k, categorical_qi)
        supp_rate = compute_suppression_rate(df_k, qi)
        p_small = compute_p_small(baseline["groups"], k)

        results.append({
            "method": method,
            "dataset": f"k={k}",
            "k": k,
            "k_min": privacy["k_min"],
            "unique_percent": privacy["unique_percent"],
            "avg_class_size": privacy["avg_class_size"],
            "distortion": distortion,
            "corr_loss": corr_loss,
            "tvd": tvd,
            "suppression_rate": supp_rate,
            "p_small": p_small
        })

    return pd.DataFrame(results), baseline["groups"]



# RUN ALL EXPERIMENTS

res_qi1_supp, groups_qi1 = run_analysis(QI_SET_1, "QI SET 1", method="suppression")
res_qi2_supp, groups_qi2 = run_analysis(QI_SET_2, "QI SET 2", method="suppression")
res_qi2_gen,  _          = run_analysis(QI_SET_2, "QI SET 2", method="generalization")

all_results = pd.concat([res_qi1_supp, res_qi2_supp, res_qi2_gen], ignore_index=True)
all_results.to_csv(RESULTS_DIR + "all_results_diabetes.csv", index=False)

print("\n=== RESULTS QI1 (Suppression) ===")
print(res_qi1_supp.to_string(index=False))

print("\n=== RESULTS QI2 (Suppression) ===")
print(res_qi2_supp.to_string(index=False))

print("\n=== RESULTS QI2 (Generalization) ===")
print(res_qi2_gen.to_string(index=False))



# SYNTHESIS TABLE (clean)

summary_cols = ["method", "dataset", "k_min", "unique_percent",
                "suppression_rate", "distortion", "corr_loss", "tvd"]

print("\n=== SYNTHESIS TABLE ===")
synthesis = all_results[["method", "dataset"] + summary_cols[2:]].copy()
synthesis["unique_percent"] = synthesis["unique_percent"].round(4)
synthesis["suppression_rate"] = synthesis["suppression_rate"].round(4)
synthesis["distortion"] = synthesis["distortion"].round(6)
synthesis["corr_loss"] = synthesis["corr_loss"].round(6)
synthesis["tvd"] = synthesis["tvd"].round(6)
synthesis.to_csv(RESULTS_DIR + "synthesis_table_diabetes.csv", index=False)
print(synthesis.to_string(index=False))



# PLOTS

sns.set(style="whitegrid", font_scale=1.1)
COLORS = {
    "QI1_supp": "#2196F3",
    "QI2_supp": "#FF5722",
    "QI2_gen":  "#4CAF50"
}

k_vals_plot = res_qi2_supp[res_qi2_supp["dataset"] != "original"]["k"].values


# --- Plot 1: Distortion vs k ---
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(res_qi2_supp[res_qi2_supp["k"] > 1]["k"],
        res_qi2_supp[res_qi2_supp["k"] > 1]["distortion"] * 100,
        marker='o', label="QI Set 2 -- Suppression",
        color="black", linewidth=1.5)
ax.plot(res_qi2_gen[res_qi2_gen["k"] > 1]["k"],
        res_qi2_gen[res_qi2_gen["k"] > 1]["distortion"] * 100,
        marker='s', label="QI Set 2 -- Generalization",
        color="black", linewidth=1.5, linestyle='--')
ax.set_xlabel("k")
ax.set_ylabel("Distortion (%)")
ax.set_xticks(K_VALUES)
ax.legend()
ax.grid(True, linestyle=':', linewidth=0.5, color='gray')
plt.tight_layout()
plt.savefig(RESULTS_DIR + "plot1_distortion_vs_k_article.png", dpi=300)
plt.close()
print("Plot 1 article version saved.")


# --- Plot 2: TVD vs k ---
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(res_qi1_supp[res_qi1_supp["k"] > 1]["k"],
        res_qi1_supp[res_qi1_supp["k"] > 1]["tvd"],
        marker='o', label="QI Set 1 -- Suppression", color=COLORS["QI1_supp"], linewidth=2)
ax.plot(res_qi2_supp[res_qi2_supp["k"] > 1]["k"],
        res_qi2_supp[res_qi2_supp["k"] > 1]["tvd"],
        marker='s', label="QI Set 2 -- Suppression", color=COLORS["QI2_supp"], linewidth=2)
ax.plot(res_qi2_gen[res_qi2_gen["k"] > 1]["k"],
        res_qi2_gen[res_qi2_gen["k"] > 1]["tvd"],
        marker='^', label="QI Set 2 -- Generalization", color=COLORS["QI2_gen"],
        linewidth=2, linestyle='--')
ax.set_title("Distribution Distance (TVD) vs k", fontsize=14)
ax.set_xlabel("k")
ax.set_ylabel("Total Variation Distance")
ax.set_xticks(K_VALUES)
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR + "plot2_tvd_vs_k.png", dpi=150)
plt.close()
print("Plot 2 saved.")


# --- Plot 3: Suppression Rate vs k ---
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(res_qi1_supp[res_qi1_supp["k"] > 1]["k"],
        res_qi1_supp[res_qi1_supp["k"] > 1]["suppression_rate"] * 100,
        marker='o', label="QI Set 1 -- Suppression", color=COLORS["QI1_supp"], linewidth=2)
ax.plot(res_qi2_supp[res_qi2_supp["k"] > 1]["k"],
        res_qi2_supp[res_qi2_supp["k"] > 1]["suppression_rate"] * 100,
        marker='s', label="QI Set 2 -- Suppression", color=COLORS["QI2_supp"], linewidth=2)
ax.plot(res_qi2_gen[res_qi2_gen["k"] > 1]["k"],
        res_qi2_gen[res_qi2_gen["k"] > 1]["suppression_rate"] * 100,
        marker='^', label="QI Set 2 -- Generalization", color=COLORS["QI2_gen"],
        linewidth=2, linestyle='--')
ax.set_title("Suppression Rate vs k", fontsize=14)
ax.set_xlabel("k")
ax.set_ylabel("Suppressed records (%)")
ax.set_xticks(K_VALUES)
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR + "plot3_suppression_rate_vs_k.png", dpi=150)
plt.close()
print("Plot 3 saved.")


# --- Plot 4: Correlation Loss vs k ---
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(res_qi1_supp[res_qi1_supp["k"] > 1]["k"],
        res_qi1_supp[res_qi1_supp["k"] > 1]["corr_loss"],
        marker='o', label="QI Set 1 -- Suppression", color=COLORS["QI1_supp"], linewidth=2)
ax.plot(res_qi2_supp[res_qi2_supp["k"] > 1]["k"],
        res_qi2_supp[res_qi2_supp["k"] > 1]["corr_loss"],
        marker='s', label="QI Set 2 -- Suppression", color=COLORS["QI2_supp"], linewidth=2)
ax.plot(res_qi2_gen[res_qi2_gen["k"] > 1]["k"],
        res_qi2_gen[res_qi2_gen["k"] > 1]["corr_loss"],
        marker='^', label="QI Set 2 -- Generalization", color=COLORS["QI2_gen"],
        linewidth=2, linestyle='--')
ax.set_title("Correlation Loss vs k", fontsize=14)
ax.set_xlabel("k")
ax.set_ylabel("Average correlation loss")
ax.set_xticks(K_VALUES)
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR + "plot4_corr_loss_vs_k.png", dpi=150)
plt.close()
print("Plot 4 saved.")


# --- Plot 5: P_small vs Distortion ---
fig, ax = plt.subplots(figsize=(9, 6))
supp_noorig = res_qi2_supp[res_qi2_supp["dataset"] != "original"]
gen_noorig  = res_qi2_gen[res_qi2_gen["dataset"] != "original"]

ax.plot(supp_noorig["p_small"], supp_noorig["distortion"],
        marker='o', label="QI Set 2 -- Suppression",
        color=COLORS["QI2_supp"], linewidth=2)
ax.plot(gen_noorig["p_small"], gen_noorig["distortion"],
        marker='^', label="QI Set 2 -- Generalization",
        color=COLORS["QI2_gen"], linewidth=2, linestyle='--')

for _, row in supp_noorig.iterrows():
    ax.annotate(f"k={int(row['k'])}", (row["p_small"], row["distortion"]),
                textcoords="offset points", xytext=(6, 4), fontsize=8,
                color=COLORS["QI2_supp"])

ax.set_title("Utility Loss vs Proportion of Small Groups (p_small)", fontsize=14)
ax.set_xlabel("Proportion of small groups (p_small)")
ax.set_ylabel("Distortion")
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR + "plot5_psmall_vs_distortion.png", dpi=150)
plt.close()
print("Plot 5 saved.")


# --- Plot 6: Granularity comparison ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(groups_qi1.values, bins=30, color="#2196F3", alpha=0.8, edgecolor='white')
axes[0].set_title("QI Set 1 -- Equivalence Class Distribution\n(race, gender, age)", fontsize=12)
axes[0].set_xlabel("Class size")
axes[0].set_ylabel("Count")
axes[0].set_yscale("log")

axes[1].hist(groups_qi2[groups_qi2 <= 100].values, bins=40,
             color="#FF5722", alpha=0.8, edgecolor='white')
axes[1].set_title("QI Set 2 -- Equivalence Class Distribution\n(+ time_in_hospital, number_diagnoses)", fontsize=12)
axes[1].set_xlabel("Class size (zoomed ≤ 100)")
axes[1].set_ylabel("Count")

plt.suptitle("Data Granularity: Impact of Quasi-identifier Selection", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(RESULTS_DIR + "plot6_granularity_fixed.png", dpi=150, bbox_inches='tight')
plt.close()
print("Plot 6 saved.")


# --- Plot 7: Dashboard ---
fig = plt.figure(figsize=(16, 10))
gs = gridspec.GridSpec(2, 2, figure=fig)

metrics = [
    ("distortion", "Distortion (%)", True),
    ("tvd", "TVD", False),
    ("suppression_rate", "Suppression Rate (%)", True),
    ("corr_loss", "Correlation Loss", False),
]

for idx, (metric, ylabel, pct) in enumerate(metrics):
    ax = fig.add_subplot(gs[idx // 2, idx % 2])
    y1 = res_qi2_supp[res_qi2_supp["k"] > 1][metric] * (100 if pct else 1)
    y2 = res_qi2_gen[res_qi2_gen["k"] > 1][metric] * (100 if pct else 1)
    x  = res_qi2_supp[res_qi2_supp["k"] > 1]["k"]

    ax.plot(x, y1, marker='s', label="Suppression", color=COLORS["QI2_supp"], linewidth=2)
    ax.plot(x.values, y2.values, marker='^', label="Generalization",
            color=COLORS["QI2_gen"], linewidth=2, linestyle='--')
    ax.set_title(f"{ylabel} vs k", fontsize=12)
    ax.set_xlabel("k")
    ax.set_ylabel(ylabel)
    ax.set_xticks(K_VALUES)
    ax.legend(fontsize=9)

fig.suptitle("QI Set 2 -- Suppression vs Generalization: All Utility Metrics", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(RESULTS_DIR + "plot7_dashboard_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print("Plot 7 saved.")

print("\n=== ALL DONE -- results saved in /results/ ===")