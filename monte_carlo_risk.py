import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
N = 20000  # Monte Carlo iterations

# ---------------- RAW DATA ----------------
water = pd.DataFrame({
    "Hg": [0.73,0.69,0.71,0.06,0.05,0.005,0.001,0.04,0.67,0.87,0.004,0.002,0.007,0.07,0.09,0.065,0.045,0.058],
    "CN": [1.21,1.00,0.78,1.04,0.56,0.81,0.003,0.001,0.008,0.003,0.0045,0.003,0.0056,0.098,0.84,0.32,0.002,0.14],
})
sediment = pd.DataFrame({
    "Hg": [1.97,2.01,1.98,0.89,1.21,0.82,0.45,0.69,0.31,0.41,0.79,0.69,0.39,0.34,0.86],
    "CN": [2.57,2.59,2.58,1.34,0.79,0.95,0.52,0.19,0.21,0.17,0.34,1.12,0.01,0.07,0.085],
})

def sample_lognorm(x, n):
    """Non-parametric bootstrap resampling with small log-space jitter.
    With n=15-18 and a wide, possibly bimodal spread (near-source vs
    background-type values mixed together), fitting a single parametric
    lognormal overstates variance and produces an unrealistic tail well
    beyond observed concentrations. Bootstrapping draws directly from the
    empirical values (with replacement), preserving the real distribution
    shape; a small amount of log-space jitter (sigma=0.05) smooths the
    resampled values so the simulation isn't limited to exactly 15-18
    discrete outcomes."""
    x = np.asarray(x, dtype=float)
    draws = rng.choice(x, size=n, replace=True)
    jitter = rng.normal(0, 0.05, n)
    return draws * np.exp(jitter)

# ---------------- FIXED EXPOSURE PARAMETERS (Table 5 / 6) ----------------
FIXED = {
    "adult": dict(SAw=18000, SAs=3300, AF=0.07, EF=350, ED=30, BW_mean=70, AT=10950, CFw=0.001, CFs=1e-6),
    "child": dict(SAw=6600,  SAs=2800, AF=0.20, EF=350, ED=6,  BW_mean=15, AT=2190,  CFw=0.001, CFs=1e-6),
}
CHEM = {
    "Hg": dict(Kp=0.001, ABS=0.001, RfD_oral=3e-4,  RfD_derm=2.1e-5),
    "CN": dict(Kp=0.001, ABS=0.01,  RfD_oral=2e-2,  RfD_derm=2e-2),
}

def sample_varied(age, n):
    """Population-variable inputs: BW, IRw, ETw. Others held at regulatory default (Table 5)."""
    if age == "adult":
        BW  = np.clip(rng.normal(70, 15, n), 40, None)
        IRw = np.clip(rng.normal(2.0, 0.6, n), 0.1, None)
        ETw = rng.triangular(0.3, 0.58, 1.0, n)
    else:
        BW  = np.clip(rng.normal(15, 3.5, n), 5, None)
        IRw = np.clip(rng.normal(1.0, 0.3, n), 0.1, None)
        ETw = rng.triangular(0.5, 1.0, 1.5, n)
    return BW, IRw, ETw

def run_age_group(age):
    p = FIXED[age]
    BW, IRw, ETw = sample_varied(age, N)
    Cw = {ch: sample_lognorm(water[ch].values, N) for ch in CHEM}
    Cs = {ch: sample_lognorm(sediment[ch].values, N) for ch in CHEM}

    results = {}
    HI_total = np.zeros(N)
    for ch, c in CHEM.items():
        CDI_ing   = Cw[ch]*IRw*p["EF"]*p["ED"] / (BW*p["AT"])
        CDI_dermw = Cw[ch]*p["SAw"]*c["Kp"]*ETw*p["CFw"]*p["EF"]*p["ED"] / (BW*p["AT"])
        CDI_derms = Cs[ch]*p["CFs"]*p["SAs"]*p["AF"]*c["ABS"]*p["EF"]*p["ED"] / (BW*p["AT"])

        HQ_ing   = CDI_ing   / c["RfD_oral"]
        HQ_dermw = CDI_dermw / c["RfD_derm"]
        HQ_derms = CDI_derms / c["RfD_derm"]

        results[f"{ch}_HQ_ingestion_water"]      = HQ_ing
        results[f"{ch}_HQ_dermal_water"]         = HQ_dermw
        results[f"{ch}_HQ_dermal_sediment"]      = HQ_derms
        results[f"{ch}_HI"] = HQ_ing + HQ_dermw + HQ_derms
        HI_total += results[f"{ch}_HI"]

    results["HI_total"] = HI_total
    results["BW"], results["IRw"], results["ETw"] = BW, IRw, ETw
    results["Cw_Hg"], results["Cw_CN"] = Cw["Hg"], Cw["CN"]
    results["Cs_Hg"], results["Cs_CN"] = Cs["Hg"], Cs["CN"]
    return pd.DataFrame(results)

adult_df = run_age_group("adult")
child_df = run_age_group("child")

# ---------------- SUMMARY TABLES ----------------
def summarize(df, age):
    cols = ["Hg_HI","CN_HI","HI_total",
            "Hg_HQ_ingestion_water","Hg_HQ_dermal_water","Hg_HQ_dermal_sediment",
            "CN_HQ_ingestion_water","CN_HQ_dermal_water","CN_HQ_dermal_sediment"]
    rows = []
    for c in cols:
        v = df[c].values
        rows.append({
            "Age group": age, "Metric": c,
            "P5": np.percentile(v,5), "Median": np.percentile(v,50),
            "Mean": v.mean(), "P95 (RME)": np.percentile(v,95),
        })
    return pd.DataFrame(rows)

summary = pd.concat([summarize(adult_df,"Adult"), summarize(child_df,"Child")], ignore_index=True)
summary.to_csv("/home/claude/MC_summary_table.csv", index=False)

# ---------------- RISK CLASSIFICATION (Egbueri 2020) ----------------
def classify(hi):
    bins = [-np.inf, 0.1, 1, 4, np.inf]
    labels = ["Negligible (<0.1)","Low (0.1-1)","Medium (1-4)","High (>=4)"]
    cats = pd.cut(hi, bins=bins, labels=labels)
    return cats.value_counts(normalize=True).reindex(labels).fillna(0)*100

risk_class = pd.DataFrame({
    "Adult HI_total (%)": classify(adult_df["HI_total"]),
    "Child HI_total (%)": classify(child_df["HI_total"]),
})
risk_class.to_csv("/home/claude/MC_risk_classification.csv")

# ---------------- SENSITIVITY (Spearman rank correlation with HI_total) ----------------
def sensitivity(df):
    inputs = ["Cw_Hg","Cw_CN","Cs_Hg","Cs_CN","BW","IRw","ETw"]
    corrs = {i: stats.spearmanr(df[i], df["HI_total"]).correlation for i in inputs}
    return pd.Series(corrs).sort_values()

sens_adult = sensitivity(adult_df)
sens_child = sensitivity(child_df)

# ---------------- PLOTS ----------------
fig, axes = plt.subplots(1, 2, figsize=(11,4.5))
for ax, df, age in zip(axes, [adult_df, child_df], ["Adult","Child"]):
    ax.hist(df["HI_total"], bins=80, color="#1D9E75", edgecolor="none")
    ax.axvline(1, color="#E24B4A", linestyle="--", linewidth=1.2, label="HI = 1")
    med = np.percentile(df["HI_total"],50); p95 = np.percentile(df["HI_total"],95)
    ax.axvline(med, color="#333", linewidth=1, label=f"Median={med:.2f}")
    ax.axvline(p95, color="#888", linestyle=":", linewidth=1, label=f"P95={p95:.2f}")
    ax.set_title(f"{age}: total HI distribution (Hg+CN, all pathways)")
    ax.set_xlabel("Hazard Index (HI)"); ax.set_ylabel("Frequency")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("/home/claude/MC_HI_distributions.png", dpi=150)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(11,4.5))
for ax, sens, age in zip(axes, [sens_adult, sens_child], ["Adult","Child"]):
    colors = ["#E24B4A" if v<0 else "#185FA5" for v in sens.values]
    ax.barh(sens.index, sens.values, color=colors)
    ax.set_title(f"{age}: sensitivity of total HI\n(Spearman rank correlation)")
    ax.set_xlabel("Correlation with HI_total")
    ax.axvline(0, color="black", linewidth=0.8)
plt.tight_layout()
plt.savefig("/home/claude/MC_sensitivity_tornado.png", dpi=150)
plt.close()

print("=== SUMMARY (P5 / Median / P95) ===")
print(summary.to_string(index=False))
print("\n=== RISK CLASSIFICATION (% of Monte Carlo iterations) ===")
print(risk_class)
print("\n=== SENSITIVITY (adult) ===")
print(sens_adult.sort_values(ascending=False))
print("\n=== SENSITIVITY (child) ===")
print(sens_child.sort_values(ascending=False))
