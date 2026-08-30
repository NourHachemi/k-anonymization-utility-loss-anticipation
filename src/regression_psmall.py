import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
import os


# CONFIGURATION

RESULTS_DIR = "../results/"
OUTPUT_DIR = "../results/regression/"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# LOAD RESULTS FROM ALL DATASETS

datasets = {
    "Diabetes":   RESULTS_DIR + "diabetes/all_results_diabetes.csv",
    "Adult":      RESULTS_DIR + "adult/all_results_adult.csv",
    "Bank":       RESULTS_DIR + "bank/all_results_bank.csv",
    "Credit":     RESULTS_DIR + "credit/all_results_credit.csv",
    "Census KDD": RESULTS_DIR + "census_kdd/all_results_census_kdd.csv",
}

frames = []
for name, path in datasets.items():
    df = pd.read_csv(path)
    df_filtered = df[
        (df["dataset"] != "original") &
        (df["p_small"].notna())
    ].copy()
    df_filtered["source"] = name
    frames.append(df_filtered)

data = pd.concat(frames, ignore_index=True)

supp = data[data["method"] == "suppression"].copy()
gen  = data[data["method"] == "generalization"].copy()

markers = {"Diabetes": "o", "Adult": "s", "Bank": "^", "Credit": "D", "Census KDD": "x"}
linestyles = {"Diabetes": "-", "Adult": "--", "Bank": "-.", "Credit": ":", "Census KDD": "-"}



# PART 1 -- REGRESSION PER DATASET

print("=" * 60)
print("PART 1 -- REGRESSION PAR DATASET (suppression)")
print("=" * 60)

fig, ax = plt.subplots(figsize=(9, 6))
slopes = {}

for name, group in supp.groupby("source"):
    group_nonzero = group[group["p_small"] > 0].copy()
    if len(group_nonzero) < 3:
        continue

    x = group_nonzero["p_small"].values
    y = group_nonzero["distortion"].values

    coeffs = np.polyfit(x, y, 1)
    r2 = r2_score(y, np.polyval(coeffs, x))
    slopes[name] = coeffs[0]

    print(f"\n{name}:")
    print(f"  distortion = {coeffs[0]:.6f} * p_small + {coeffs[1]:.6f}")
    print(f"  R² = {r2:.4f}")

    ax.scatter(x, y * 100, marker=markers[name], color="black", s=50, zorder=3)
    x_line = np.linspace(x.min(), x.max(), 100)
    y_line = np.polyval(coeffs, x_line) * 100
    ax.plot(x_line, y_line, color="black", linewidth=1.2,
            linestyle=linestyles[name], label=f"{name} (R²={r2:.2f})")

ax.set_xlabel("p_small")
ax.set_ylabel("Distortion (%)")
ax.set_title("Per-dataset regression: Distortion = f(p_small)")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUTPUT_DIR + "regression_per_dataset.png", dpi=150)
plt.close()
print(f"\nFigure saved: regression_per_dataset.png")

print("\n=== SLOPES SUMMARY ===")
for name, slope in slopes.items():
    print(f"  {name}: slope = {slope:.6f}")



# PART 2 -- SUPPRESSION VS GENERALISATION

print("\n" + "=" * 60)
print("PART 2 -- ECART SUPPRESSION vs GENERALISATION vs P_SMALL")
print("=" * 60)

merged = pd.merge(
    supp[["source", "k", "p_small", "distortion"]].rename(columns={"distortion": "dist_supp"}),
    gen[["source", "k", "distortion"]].rename(columns={"distortion": "dist_gen"}),
    on=["source", "k"]
)

merged["gap"] = merged["dist_supp"] - merged["dist_gen"]

print("\nEcart (suppression - generalisation) par dataset et k :")
print(merged[["source", "k", "p_small", "dist_supp", "dist_gen", "gap"]].to_string(index=False))

r, p = stats.pearsonr(merged["p_small"].values, merged["gap"].values)
print(f"\nPearson r (gap vs p_small) global = {r:.4f}, p-value = {p:.6f}")

print("\nPer-dataset correlation (gap vs p_small):")
for name, group in merged.groupby("source"):
    if len(group) < 3:
        continue
    r, p = stats.pearsonr(group["p_small"].values, group["gap"].values)
    print(f"  {name}: r={r:.4f}, p={p:.4f}")

# PLOT
fig, ax = plt.subplots(figsize=(9, 6))
for name, group in merged.groupby("source"):
    ax.scatter(group["p_small"], group["gap"] * 100,
               marker=markers[name], color="black", s=50, label=name, zorder=3)

x_all = merged["p_small"].values
y_all = merged["gap"].values
coeffs_gap = np.polyfit(x_all, y_all, 1)
x_line = np.linspace(0, 1, 100)
y_line = np.polyval(coeffs_gap, x_line) * 100
r2_gap = r2_score(y_all, np.polyval(coeffs_gap, x_all))
ax.plot(x_line, y_line, color="black", linewidth=1.5,
        linestyle="--", label=f"Linear fit (R²={r2_gap:.3f})")

ax.axhline(0, color="black", linewidth=0.5, linestyle=":")
ax.set_xlabel("p_small")
ax.set_ylabel("Gap distortion: suppression − generalization (%)")
ax.set_title("Does the gap between suppression and generalization grow with p_small?")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUTPUT_DIR + "gap_suppression_vs_generalization.png", dpi=150)
plt.close()
print(f"\nFigure saved: gap_suppression_vs_generalization.png")

print("\n=== ALL DONE ===")