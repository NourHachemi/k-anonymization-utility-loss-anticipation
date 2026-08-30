import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os
from ucimlrepo import fetch_ucirepo


# CONFIGURATION

QI_SET_1 = ["age_binned", "sex", "race"]
QI_SET_2 = ["age_binned", "sex", "race", "occupation", "marital-status"]

K_VALUES = [2, 5, 10, 20, 50]

UTILITY_COLUMNS = [
    "hours-per-week", "capital-gain", "capital-loss", "education-num"
]

AGE_GENERALIZATION = {
    "[0-30)":  "[0-60)",
    "[30-60)": "[0-60)",
    "[60-100)":"[60-100)",
}

RESULTS_DIR = "../results/adult/"
os.makedirs(RESULTS_DIR, exist_ok=True)



# LOAD & PREPARE DATA


adult = fetch_ucirepo(id=2)
df = adult.data.features.copy()

df = df.replace(" ?", np.nan).dropna()
print(f"Dataset loaded after cleaning: {df.shape}")

for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

df["age_binned"] = pd.cut(
    df["age"],
    bins=[0, 30, 60, 100],
    labels=["[0-30)", "[30-60)", "[60-100)"],
    right=False
).astype(str)

print(f"Age distribution:\n{df['age_binned'].value_counts()}")
print(f"Dataset shape after preprocessing: {df.shape}")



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

def compute_distortion(df_original, df_anon, qi):
    mask = df_anon[qi[0]] != "*"
    df_kept = df_anon[mask]
    
    distortions = []
    for col in UTILITY_COLUMNS:
        m1 = df_original[col].mean()
        m2 = pd.to_numeric(df_kept[col], errors="coerce").mean()
        if m1 == 0 or pd.isna(m1) or pd.isna(m2):
            continue
        d = abs(m1 - m2) / m1
        distortions.append(d)
    return np.mean(distortions) if distortions else 0.0


def compute_corr_loss(df_original, df_anon, qi):
    mask = df_anon[qi[0]] != "*"
    df_kept = df_anon[mask]
    
    df1_num = df_original[UTILITY_COLUMNS].apply(pd.to_numeric, errors="coerce")
    df2_num = df_kept[UTILITY_COLUMNS].apply(pd.to_numeric, errors="coerce")
    corr1 = df1_num.corr()
    corr2 = df2_num.corr()
    diff = (corr1 - corr2).abs().values.flatten()
    diff = diff[~np.isnan(diff)]
    return diff.mean() if len(diff) > 0 else 0.0


def compute_tvd(df1, df2, categorical_cols):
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
    mask = df_anon[qi[0]] == "*"
    return mask.sum() / len(df_anon)


def compute_p_small(groups, k):
    total = len(groups)
    small = (groups < k).sum()
    return small / total if total > 0 else 0.0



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
    df_anon = df.copy()

    if "age_binned" in qi:
        df_anon["age_binned"] = df_anon["age_binned"].map(
            AGE_GENERALIZATION
        ).fillna(df_anon["age_binned"])

    for col in qi:
        df_anon[col] = df_anon[col].astype("object")

    group_sizes = df_anon.groupby(qi)[qi[0]].transform("size")
    mask = group_sizes < k
    df_anon.loc[mask, qi] = "*"

    return df_anon



# ANALYSIS PIPELINE

def run_analysis(qi, label, method="suppression"):
    print(f"\nRunning [{method}] analysis for: {label}")

    baseline = compute_privacy_metrics(df, qi)
    categorical_qi = [c for c in qi if df[c].dtype == object or df[c].nunique() < 30]

    print(f"  Equivalence classes: {baseline['num_classes']}")
    print(f"  Avg class size: {baseline['avg_class_size']:.1f}")
    print(f"  Unique records: {baseline['unique_percent']:.2f}%")

    results = []
    results.append({
        "method": method,
        "dataset": "original",
        "k": 1,
        "k_min": baseline["k_min"],
        "unique_percent": baseline["unique_percent"],
        "avg_class_size": baseline["avg_class_size"],
        "num_classes": baseline["num_classes"],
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
        distortion = compute_distortion(df, df_k, qi)
        corr_loss = compute_corr_loss(df, df_k, qi)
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
            "num_classes": privacy["num_classes"],
            "distortion": distortion,
            "corr_loss": corr_loss,
            "tvd": tvd,
            "suppression_rate": supp_rate,
            "p_small": p_small
        })
        print(f"  k={k} | p_small={p_small:.3f} | distortion={distortion*100:.4f}% | suppression={supp_rate*100:.2f}%")

    return pd.DataFrame(results), baseline["groups"]



# RUN ALL EXPERIMENTS

res_qi1_supp, groups_qi1 = run_analysis(QI_SET_1, "QI SET 1", method="suppression")
res_qi2_supp, groups_qi2 = run_analysis(QI_SET_2, "QI SET 2", method="suppression")
res_qi2_gen,  _          = run_analysis(QI_SET_2, "QI SET 2", method="generalization")

all_results = pd.concat([res_qi1_supp, res_qi2_supp, res_qi2_gen], ignore_index=True)
all_results.to_csv(RESULTS_DIR + "all_results_adult.csv", index=False)

print("\n=== RESULTS QI1 (Suppression) ===")
print(res_qi1_supp.to_string(index=False))

print("\n=== RESULTS QI2 (Suppression) ===")
print(res_qi2_supp.to_string(index=False))

print("\n=== RESULTS QI2 (Generalization) ===")
print(res_qi2_gen.to_string(index=False))



# PLOTS

sns.set(style="whitegrid", font_scale=1.1)
COLORS = {
    "QI1_supp": "#2196F3",
    "QI2_supp": "#FF5722",
    "QI2_gen":  "#4CAF50"
}

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(res_qi1_supp[res_qi1_supp["k"] > 1]["k"],
        res_qi1_supp[res_qi1_supp["k"] > 1]["distortion"] * 100,
        marker='o', label="QI Set 1 -- Suppression", color=COLORS["QI1_supp"], linewidth=2)
ax.plot(res_qi2_supp[res_qi2_supp["k"] > 1]["k"],
        res_qi2_supp[res_qi2_supp["k"] > 1]["distortion"] * 100,
        marker='s', label="QI Set 2 -- Suppression", color=COLORS["QI2_supp"], linewidth=2)
ax.plot(res_qi2_gen[res_qi2_gen["k"] > 1]["k"],
        res_qi2_gen[res_qi2_gen["k"] > 1]["distortion"] * 100,
        marker='^', label="QI Set 2 -- Generalization", color=COLORS["QI2_gen"],
        linewidth=2, linestyle='--')
ax.set_title("Adult Census -- Privacy–Utility Trade-off: Distortion vs k", fontsize=14)
ax.set_xlabel("k")
ax.set_ylabel("Distortion (%)")
ax.set_xticks(K_VALUES)
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR + "plot1_distortion_vs_k.png", dpi=150)
plt.close()
print("Plot 1 saved.")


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

ax.set_title("Adult Census -- Utility Loss vs p_small (structural predictor)", fontsize=14)
ax.set_xlabel("p_small")
ax.set_ylabel("Distortion")
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR + "plot2_psmall_vs_distortion.png", dpi=150)
plt.close()
print("Plot 2 saved.")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(groups_qi1.values, bins=30, color="#2196F3", alpha=0.8, edgecolor='white')
axes[0].set_title("QI Set 1 -- Equivalence Class Distribution\n(age, sex, race)", fontsize=12)
axes[0].set_xlabel("Class size")
axes[0].set_ylabel("Count")
axes[0].set_yscale("log")

axes[1].hist(groups_qi2[groups_qi2 <= 100].values, bins=40,
             color="#FF5722", alpha=0.8, edgecolor='white')
axes[1].set_title("QI Set 2 -- Equivalence Class Distribution\n(+ occupation, marital-status)", fontsize=12)
axes[1].set_xlabel("Class size (zoomed ≤ 100)")
axes[1].set_ylabel("Count")

plt.suptitle("Adult Census -- Data Granularity: Impact of QI Selection", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(RESULTS_DIR + "plot3_granularity.png", dpi=150, bbox_inches='tight')
plt.close()
print("Plot 3 saved.")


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
ax.set_title("Adult Census -- TVD vs k", fontsize=14)
ax.set_xlabel("k")
ax.set_ylabel("Total Variation Distance")
ax.set_xticks(K_VALUES)
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR + "plot4_tvd_vs_k.png", dpi=150)
plt.close()
print("Plot 4 saved.")

print("\n=== ALL DONE -- results saved in ../results/adult/ ===")
