import pandas as pd
import numpy as np
import time
import os
from ucimlrepo import fetch_ucirepo

K_VALUES = [2, 5, 10, 20, 50]

datasets = {
    "Diabetes": {
        "path": "../data/diabetic_data_nettoyé.csv",
        "qi": ["race", "gender", "age", "time_in_hospital", "number_diagnoses"],
        "age_col": "age",
        "age_map": {
            "[0-10)": "[0-30)", "[10-20)": "[0-30)", "[20-30)": "[0-30)",
            "[30-40)": "[30-60)", "[40-50)": "[30-60)", "[50-60)": "[30-60)",
            "[60-70)": "[60-100)", "[70-80)": "[60-100)",
            "[80-90)": "[60-100)", "[90-100)": "[60-100)",
        }
    },
    "Adult":      {"uci_id": 2,   "qi": ["age_binned", "sex", "race", "occupation", "marital-status"]},
    "Bank":       {"uci_id": 222, "qi": ["age_binned", "job", "marital", "education"]},
    "Credit":     {"uci_id": 350, "qi": ["AGE_BINNED", "SEX", "EDUCATION", "MARRIAGE"]},
    "Census KDD": {"uci_id": 117, "qi": ["AGE_BINNED", "ASEX", "ARACE", "AMARITL", "AHGA"]},
}

AGE_MAP_GENERIC = {"[0-30)": "[0-60)", "[30-60)": "[0-60)", "[60-100)": "[60-100)"}

def prep_uci(ds_id, qi, rename_map=None, filters=None):
    ds = fetch_ucirepo(id=ds_id)
    df = ds.data.features.copy()
    if rename_map:
        df = df.rename(columns=rename_map)
    df = df.replace(" ?", np.nan).dropna()
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()
    if "age" in df.columns and "age_binned" not in df.columns:
        df["age_binned"] = pd.cut(df["age"], bins=[0,30,60,100],
            labels=["[0-30)","[30-60)","[60-100)"], right=False).astype(str)
    if "AGE" in df.columns and "AGE_BINNED" not in df.columns:
        df["AGE_BINNED"] = pd.cut(df["AGE"], bins=[0,30,60,100],
            labels=["[0-30)","[30-60)","[60-100)"], right=False).astype(str)
    if filters:
        for col, val in filters.items():
            df = df[df[col] != val]
    return df

def benchmark(df, qi, age_col, age_map, n=50):
    start = time.perf_counter()
    for _ in range(n):
        groups = df.groupby(qi).size()
        _ = {k: (groups < k).sum() / len(groups) for k in K_VALUES}
    t_psmall = (time.perf_counter() - start) / n

    start = time.perf_counter()
    for _ in range(n):
        for k in K_VALUES:
            df_anon = df.copy()
            mask = df_anon.groupby(qi)[qi[0]].transform("size") < k
            for col in qi:
                df_anon[col] = df_anon[col].astype("object")
            df_anon.loc[mask, qi] = "*"
    t_supp = (time.perf_counter() - start) / n

    start = time.perf_counter()
    for _ in range(n):
        for k in K_VALUES:
            df_anon = df.copy()
            if age_col and age_col in df_anon.columns:
                df_anon[age_col] = df_anon[age_col].map(age_map).fillna(df_anon[age_col])
            for col in qi:
                df_anon[col] = df_anon[col].astype("object")
            mask = df_anon.groupby(qi)[qi[0]].transform("size") < k
            df_anon.loc[mask, qi] = "*"
    t_gen = (time.perf_counter() - start) / n

    return t_psmall, t_supp, t_gen

print(f"{'Dataset':<15} {'Records':>10} {'p_small (ms)':>14} {'Supp x5 (ms)':>14} {'Gen x5 (ms)':>13} {'Speedup supp':>13} {'Speedup gen':>12}")
print("-" * 95)

rows = []

# Diabetes
df = pd.read_csv("../data/diabetic_data_nettoyé.csv")
qi = datasets["Diabetes"]["qi"]
age_map = datasets["Diabetes"]["age_map"]
t_p, t_s, t_g = benchmark(df, qi, "age", age_map)
rows.append({"Dataset": "Diabetes", "Records": len(df), "p_small_ms": round(t_p*1000,2), "supp_x5_ms": round(t_s*1000,2), "gen_x5_ms": round(t_g*1000,2), "speedup_supp": round(t_s/t_p,1), "speedup_gen": round(t_g/t_p,1)})
print(f"{'Diabetes':<15} {len(df):>10} {t_p*1000:>14.2f} {t_s*1000:>14.2f} {t_g*1000:>13.2f} {t_s/t_p:>13.1f}x {t_g/t_p:>11.1f}x")

# Adult
df = prep_uci(2, None)
qi = ["age_binned", "sex", "race", "occupation", "marital-status"]
t_p, t_s, t_g = benchmark(df, qi, "age_binned", AGE_MAP_GENERIC)
rows.append({"Dataset": "Adult", "Records": len(df), "p_small_ms": round(t_p*1000,2), "supp_x5_ms": round(t_s*1000,2), "gen_x5_ms": round(t_g*1000,2), "speedup_supp": round(t_s/t_p,1), "speedup_gen": round(t_g/t_p,1)})
print(f"{'Adult':<15} {len(df):>10} {t_p*1000:>14.2f} {t_s*1000:>14.2f} {t_g*1000:>13.2f} {t_s/t_p:>13.1f}x {t_g/t_p:>11.1f}x")

# Bank
df = prep_uci(222, None)
qi = ["age_binned", "job", "marital", "education"]
t_p, t_s, t_g = benchmark(df, qi, "age_binned", AGE_MAP_GENERIC)
rows.append({"Dataset": "Bank", "Records": len(df), "p_small_ms": round(t_p*1000,2), "supp_x5_ms": round(t_s*1000,2), "gen_x5_ms": round(t_g*1000,2), "speedup_supp": round(t_s/t_p,1), "speedup_gen": round(t_g/t_p,1)})
print(f"{'Bank':<15} {len(df):>10} {t_p*1000:>14.2f} {t_s*1000:>14.2f} {t_g*1000:>13.2f} {t_s/t_p:>13.1f}x {t_g/t_p:>11.1f}x")

# Credit
df = prep_uci(350, None, rename_map={"X2":"SEX","X3":"EDUCATION","X4":"MARRIAGE","X5":"AGE"})
df["SEX"] = df["SEX"].map({1:"Male",2:"Female"})
df["EDUCATION"] = df["EDUCATION"].map({1:"graduate",2:"university",3:"high_school",4:"others",5:"others",6:"others",0:"others"})
df["MARRIAGE"] = df["MARRIAGE"].map({1:"married",2:"single",3:"others",0:"others"})
df["AGE_BINNED"] = pd.cut(df["AGE"], bins=[0,30,60,100], labels=["[0-30)","[30-60)","[60-100)"], right=False).astype(str)
qi = ["AGE_BINNED", "SEX", "EDUCATION", "MARRIAGE"]
t_p, t_s, t_g = benchmark(df, qi, "AGE_BINNED", AGE_MAP_GENERIC)
rows.append({"Dataset": "Credit", "Records": len(df), "p_small_ms": round(t_p*1000,2), "supp_x5_ms": round(t_s*1000,2), "gen_x5_ms": round(t_g*1000,2), "speedup_supp": round(t_s/t_p,1), "speedup_gen": round(t_g/t_p,1)})
print(f"{'Credit':<15} {len(df):>10} {t_p*1000:>14.2f} {t_s*1000:>14.2f} {t_g*1000:>13.2f} {t_s/t_p:>13.1f}x {t_g/t_p:>11.1f}x")

# Census KDD
ds = fetch_ucirepo(id=117)
df = ds.data.features.copy()
keep = ["AAGE","ASEX","ARACE","AMARITL","AHGA"]
df = df[keep].copy()
for col in ["ASEX","ARACE","AMARITL","AHGA"]:
    df = df[df[col] != "Not in universe"]
df = df.dropna()
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()
df["AGE_BINNED"] = pd.cut(df["AAGE"], bins=[0,30,60,100], labels=["[0-30)","[30-60)","[60-100)"], right=False).astype(str)
qi = ["AGE_BINNED", "ASEX", "ARACE", "AMARITL", "AHGA"]
t_p, t_s, t_g = benchmark(df, qi, "AGE_BINNED", AGE_MAP_GENERIC)
rows.append({"Dataset": "Census KDD", "Records": len(df), "p_small_ms": round(t_p*1000,2), "supp_x5_ms": round(t_s*1000,2), "gen_x5_ms": round(t_g*1000,2), "speedup_supp": round(t_s/t_p,1), "speedup_gen": round(t_g/t_p,1)})
print(f"{'Census KDD':<15} {len(df):>10} {t_p*1000:>14.2f} {t_s*1000:>14.2f} {t_g*1000:>13.2f} {t_s/t_p:>13.1f}x {t_g/t_p:>11.1f}x")

# Save results
os.makedirs("../results/speedtest/", exist_ok=True)
pd.DataFrame(rows).to_csv("../results/speedtest/speed_benchmark.csv", index=False)
print("\nBenchmark saved to ../results/speedtest/speed_benchmark.csv")