import pandas as pd
import numpy as np
import os
from ucimlrepo import fetch_ucirepo


# CONFIGURATION
# X2=SEX, X3=EDUCATION, X4=MARRIAGE, X5=AGE, X1=CREDIT_LIMIT

QI_SET_1 = ["AGE_BINNED", "SEX", "EDUCATION"]
QI_SET_2 = ["AGE_BINNED", "SEX", "EDUCATION", "MARRIAGE"]

K_VALUES = [2, 5, 10, 20, 50]

UTILITY_COLUMNS = ["LIMIT_BAL", "BILL_AMT1", "BILL_AMT2", "PAY_AMT1"]

AGE_GENERALIZATION = {
    "[0-30)":  "[0-60)",
    "[30-60)": "[0-60)",
    "[60-100)":"[60-100)",
}

RESULTS_DIR = "../results/credit/"
os.makedirs(RESULTS_DIR, exist_ok=True)


# LOAD & PREPARE DATA


ds = fetch_ucirepo(id=350)
df = ds.data.features.copy()

df = df.rename(columns={
    "X1": "LIMIT_BAL", "X2": "SEX", "X3": "EDUCATION",
    "X4": "MARRIAGE", "X5": "AGE",
    "X12": "BILL_AMT1", "X13": "BILL_AMT2",
    "X18": "PAY_AMT1", "X19": "PAY_AMT2"
})

df = df.dropna()

df["SEX"] = df["SEX"].map({1: "Male", 2: "Female"})
df["EDUCATION"] = df["EDUCATION"].map({1: "graduate", 2: "university", 3: "high_school", 4: "others", 5: "others", 6: "others", 0: "others"})
df["MARRIAGE"] = df["MARRIAGE"].map({1: "married", 2: "single", 3: "others", 0: "others"})
df = df.dropna(subset=["SEX", "EDUCATION", "MARRIAGE"])

df["AGE_BINNED"] = pd.cut(
    df["AGE"], bins=[0, 30, 60, 100],
    labels=["[0-30)", "[30-60)", "[60-100)"], right=False
).astype(str)

print(f"Dataset loaded: {df.shape}")
print(f"Age distribution:\n{df['AGE_BINNED'].value_counts()}")

# PRIVACY METRICS
def compute_privacy_metrics(df, qi):
    groups = df.groupby(qi).size()
    return {"k_min": groups.min(), "unique_percent": (groups == 1).sum() / len(df) * 100,
            "num_classes": len(groups), "avg_class_size": groups.mean(), "groups": groups}

# UTILITY METRICS

def compute_distortion(df_original, df_anon, qi):
    mask = df_anon[qi[0]] != "*"
    df_kept = df_anon[mask]
    distortions = []
    for col in UTILITY_COLUMNS:
        m1 = df_original[col].mean()
        m2 = pd.to_numeric(df_kept[col], errors="coerce").mean()
        if m1 == 0 or pd.isna(m1) or pd.isna(m2): continue
        distortions.append(abs(m1 - m2) / m1)
    return np.mean(distortions) if distortions else 0.0

def compute_corr_loss(df_original, df_anon, qi):
    mask = df_anon[qi[0]] != "*"
    df_kept = df_anon[mask]
    df1_num = df_original[UTILITY_COLUMNS].apply(pd.to_numeric, errors="coerce")
    df2_num = df_kept[UTILITY_COLUMNS].apply(pd.to_numeric, errors="coerce")
    diff = (df1_num.corr() - df2_num.corr()).abs().values.flatten()
    diff = diff[~np.isnan(diff)]
    return diff.mean() if len(diff) > 0 else 0.0

def compute_tvd(df1, df2, categorical_cols):
    tvd_list = []
    for col in categorical_cols:
        p = df1[col].value_counts(normalize=True)
        q = df2[col].value_counts(normalize=True)
        all_vals = p.index.union(q.index)
        tvd_list.append(0.5 * (p.reindex(all_vals, fill_value=0) - q.reindex(all_vals, fill_value=0)).abs().sum())
    return np.mean(tvd_list) if tvd_list else 0.0

def compute_suppression_rate(df_anon, qi):
    return (df_anon[qi[0]] == "*").sum() / len(df_anon)

def compute_p_small(groups, k):
    return (groups < k).sum() / len(groups) if len(groups) > 0 else 0.0

# ANONYMIZATION

def apply_suppression(df, qi, k):
    df_anon = df.copy()
    mask = df_anon.groupby(qi)[qi[0]].transform("size") < k
    for col in qi: df_anon[col] = df_anon[col].astype("object")
    df_anon.loc[mask, qi] = "*"
    return df_anon

def apply_generalization(df, qi, k):
    df_anon = df.copy()
    if "AGE_BINNED" in qi:
        df_anon["AGE_BINNED"] = df_anon["AGE_BINNED"].map(AGE_GENERALIZATION).fillna(df_anon["AGE_BINNED"])
    for col in qi: df_anon[col] = df_anon[col].astype("object")
    mask = df_anon.groupby(qi)[qi[0]].transform("size") < k
    df_anon.loc[mask, qi] = "*"
    return df_anon

# ANALYSIS 

def run_analysis(qi, label, method="suppression"):
    print(f"\nRunning [{method}] analysis for: {label}")
    baseline = compute_privacy_metrics(df, qi)
    categorical_qi = [c for c in qi if df[c].dtype == object or df[c].nunique() < 30]
    print(f"  Classes: {baseline['num_classes']} | Avg size: {baseline['avg_class_size']:.1f} | Unique: {baseline['unique_percent']:.2f}%")

    results = [{"method": method, "dataset": "original", "k": 1,
                "k_min": baseline["k_min"], "unique_percent": baseline["unique_percent"],
                "avg_class_size": baseline["avg_class_size"], "num_classes": baseline["num_classes"],
                "distortion": 0.0, "corr_loss": 0.0, "tvd": 0.0, "suppression_rate": 0.0, "p_small": np.nan}]

    for k in K_VALUES:
        df_k = apply_suppression(df, qi, k) if method == "suppression" else apply_generalization(df, qi, k)
        privacy = compute_privacy_metrics(df_k, qi)
        p_small = compute_p_small(baseline["groups"], k)
        distortion = compute_distortion(df, df_k, qi)
        results.append({
            "method": method, "dataset": f"k={k}", "k": k,
            "k_min": privacy["k_min"], "unique_percent": privacy["unique_percent"],
            "avg_class_size": privacy["avg_class_size"], "num_classes": privacy["num_classes"],
            "distortion": distortion, "corr_loss": compute_corr_loss(df, df_k, qi),
            "tvd": compute_tvd(df, df_k, categorical_qi),
            "suppression_rate": compute_suppression_rate(df_k, qi), "p_small": p_small
        })
        print(f"  k={k} | p_small={p_small:.3f} | distortion={distortion*100:.4f}% | suppression={compute_suppression_rate(df_k, qi)*100:.2f}%")

    return pd.DataFrame(results), baseline["groups"]

# RUN EXPERIMENTS

res_qi1_supp, groups_qi1 = run_analysis(QI_SET_1, "QI SET 1", method="suppression")
res_qi2_supp, groups_qi2 = run_analysis(QI_SET_2, "QI SET 2", method="suppression")
res_qi2_gen,  _          = run_analysis(QI_SET_2, "QI SET 2", method="generalization")

all_results = pd.concat([res_qi1_supp, res_qi2_supp, res_qi2_gen], ignore_index=True)
all_results.to_csv(RESULTS_DIR + "all_results_credit.csv", index=False)

print("\n=== RESULTS QI1 (Suppression) ===")
print(res_qi1_supp.to_string(index=False))
print("\n=== RESULTS QI2 (Suppression) ===")
print(res_qi2_supp.to_string(index=False))
print("\n=== RESULTS QI2 (Generalization) ===")
print(res_qi2_gen.to_string(index=False))
print("\n=== ALL DONE -- results saved in ../results/credit/ ===")