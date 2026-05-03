"""
eda_analysis.py  (run as a script; outputs are saved as PNG charts)
-------------------------------------------------------------------
Full Exploratory Data Analysis for the Mining Incident Severity Predictor.
Run:  python notebooks/eda_analysis.py

Author: Mukesh Kumar
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns

ROOT        = Path(__file__).parent.parent
DATA_DIR    = ROOT / "data"
CLEAN_FILE  = DATA_DIR / "msha_accidents_clean.csv"
OUTPUT_DIR  = ROOT / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────────
PALETTE  = {"primary":"#E84040","secondary":"#1C2B4A","accent":"#F5A623","ok":"#27AE60"}
plt.rcParams.update({"figure.dpi":150,"font.family":"DejaVu Sans","axes.spines.top":False,
                     "axes.spines.right":False})
sns.set_style("whitegrid")

# ══════════════════════════════════════════════════════════════════════════════
# 1. Load data
# ══════════════════════════════════════════════════════════════════════════════
print("[EDA] Loading data …")
from preprocessing import run_preprocessing
df = run_preprocessing()
print(f"     Shape: {df.shape}  |  LTI rate: {df['TARGET'].mean():.2%}\n")

# ══════════════════════════════════════════════════════════════════════════════
# 2. Missing Values Heatmap
# ══════════════════════════════════════════════════════════════════════════════
miss = df.isnull().mean().sort_values(ascending=False)
miss = miss[miss > 0]

fig, ax = plt.subplots(figsize=(8, 3))
ax.barh(miss.index, miss.values * 100, color=PALETTE["primary"], edgecolor="white")
ax.set_xlabel("% Missing", fontsize=11)
ax.set_title("Missing Values per Column", fontsize=13, fontweight="bold",
             color=PALETTE["secondary"])
ax.set_facecolor("#F7F8FA")
fig.patch.set_facecolor("white")
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "eda_missing_values.png", bbox_inches="tight")
plt.close()
print("[EDA] Missing values chart saved.")

# ══════════════════════════════════════════════════════════════════════════════
# 3. Class Imbalance
# ══════════════════════════════════════════════════════════════════════════════
counts = df["TARGET"].value_counts()
labels = ["Non-LTI (0)", "LTI / Recordable (1)"]
colors = [PALETTE["ok"], PALETTE["primary"]]

fig, ax = plt.subplots(figsize=(5, 4))
wedges, texts, autos = ax.pie(counts, labels=labels, colors=colors, autopct="%1.1f%%",
                               startangle=90, pctdistance=0.75,
                               wedgeprops=dict(width=0.5, edgecolor="white", linewidth=2))
for text in texts: text.set_fontsize(11)
ax.set_title("Target Class Distribution (LTI vs Non-LTI)", fontsize=12,
             fontweight="bold", color=PALETTE["secondary"])
fig.patch.set_facecolor("white")
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "eda_class_imbalance.png", bbox_inches="tight")
plt.close()
print("[EDA] Class imbalance chart saved.")

# ══════════════════════════════════════════════════════════════════════════════
# 4. LTI Rate by Incident Type
# ══════════════════════════════════════════════════════════════════════════════
lti_by_type = (df.groupby("INCIDENT_TYPE")["TARGET"]
                 .agg(["mean","count"])
                 .sort_values("mean", ascending=False))
lti_by_type.columns = ["LTI Rate","Count"]
lti_by_type["LTI Rate %"] = lti_by_type["LTI Rate"] * 100

fig, ax = plt.subplots(figsize=(9, 4))
bars = ax.barh(lti_by_type.index, lti_by_type["LTI Rate %"],
               color=PALETTE["primary"], edgecolor="white")
ax.set_xlabel("LTI Rate (%)", fontsize=11)
ax.set_title("LTI Rate by Incident Type", fontsize=13, fontweight="bold",
             color=PALETTE["secondary"])
ax.set_facecolor("#F7F8FA")
fig.patch.set_facecolor("white")
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "eda_lti_by_incident_type.png", bbox_inches="tight")
plt.close()
print("[EDA] LTI by incident type chart saved.")

# ══════════════════════════════════════════════════════════════════════════════
# 5. LTI Rate by Shift
# ══════════════════════════════════════════════════════════════════════════════
lti_shift = df.groupby("SHIFT")["TARGET"].mean().sort_values(ascending=False) * 100
colors_shift = [PALETTE["primary"] if v >= lti_shift.max() * 0.90 else PALETTE["accent"]
                for v in lti_shift.values]

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.bar(lti_shift.index, lti_shift.values, color=colors_shift, edgecolor="white", width=0.5)
ax.set_ylabel("LTI Rate (%)", fontsize=11)
ax.set_title("LTI Rate by Shift", fontsize=13, fontweight="bold", color=PALETTE["secondary"])
ax.set_facecolor("#F7F8FA")
fig.patch.set_facecolor("white")
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "eda_lti_by_shift.png", bbox_inches="tight")
plt.close()
print("[EDA] LTI by shift chart saved.")

# ══════════════════════════════════════════════════════════════════════════════
# 6. Experience Distribution (LTI vs Non-LTI)
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 4))
for label, color, name in [(1, PALETTE["primary"], "LTI"), (0, PALETTE["ok"], "Non-LTI")]:
    data = df[df["TARGET"] == label]["EXPERIENCE_TOTAL_YRS"].dropna()
    ax.hist(data, bins=40, alpha=0.65, label=name, color=color, edgecolor="white")
ax.set_xlabel("Total Experience (years)", fontsize=11)
ax.set_ylabel("Count", fontsize=11)
ax.set_title("Experience Distribution: LTI vs Non-LTI", fontsize=13,
             fontweight="bold", color=PALETTE["secondary"])
ax.legend()
ax.set_facecolor("#F7F8FA")
fig.patch.set_facecolor("white")
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "eda_experience_distribution.png", bbox_inches="tight")
plt.close()
print("[EDA] Experience distribution chart saved.")

# ══════════════════════════════════════════════════════════════════════════════
# 7. LTI Trend Over Time (yearly)
# ══════════════════════════════════════════════════════════════════════════════
df["YEAR"] = pd.to_datetime(df["ACCIDENT_DT"]).dt.year
yearly = df.groupby("YEAR").agg(total=("TARGET","count"), lti=("TARGET","sum"))
yearly["rate"] = yearly["lti"] / yearly["total"] * 100

fig, ax1 = plt.subplots(figsize=(10, 4))
ax2 = ax1.twinx()
ax1.bar(yearly.index, yearly["total"], color="#D0D8E8", label="Total Incidents", width=0.7)
ax2.plot(yearly.index, yearly["rate"], color=PALETTE["primary"], lw=2.5,
         marker="o", markersize=5, label="LTI Rate %")
ax1.set_ylabel("Total Incidents", fontsize=11)
ax2.set_ylabel("LTI Rate (%)", fontsize=11)
ax1.set_title("Annual Mining Incidents & LTI Rate Trend", fontsize=13,
              fontweight="bold", color=PALETTE["secondary"])
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
fig.patch.set_facecolor("white")
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "eda_yearly_trend.png", bbox_inches="tight")
plt.close()
print("[EDA] Yearly trend chart saved.")

# ══════════════════════════════════════════════════════════════════════════════
# 8. LTI Rate by Commodity
# ══════════════════════════════════════════════════════════════════════════════
lti_comm = df.groupby("COMMODITY")["TARGET"].mean().sort_values(ascending=False) * 100

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.bar(lti_comm.index, lti_comm.values,
       color=[PALETTE["primary"] if v >= lti_comm.max()*0.90 else PALETTE["accent"]
              for v in lti_comm.values],
       edgecolor="white", width=0.5)
ax.set_ylabel("LTI Rate (%)", fontsize=11)
ax.set_title("LTI Rate by Mine Commodity", fontsize=13, fontweight="bold",
             color=PALETTE["secondary"])
ax.set_facecolor("#F7F8FA")
fig.patch.set_facecolor("white")
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "eda_lti_by_commodity.png", bbox_inches="tight")
plt.close()
print("[EDA] LTI by commodity chart saved.")

# ══════════════════════════════════════════════════════════════════════════════
# 9. Summary insights
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  KEY EDA INSIGHTS")
print("="*60)
print(f"  Dataset size         : {len(df):,} rows")
print(f"  Overall LTI rate     : {df['TARGET'].mean()*100:.1f}%")
print(f"  Highest-risk shift   : {lti_shift.idxmax()} ({lti_shift.max():.1f}%)")
print(f"  Safest shift         : {lti_shift.idxmin()} ({lti_shift.min():.1f}%)")
print(f"  Most dangerous type  : {lti_by_type.index[0]} ({lti_by_type['LTI Rate %'].iloc[0]:.1f}%)")
print(f"  Riskiest commodity   : {lti_comm.idxmax()} ({lti_comm.max():.1f}%)")
print("="*60)
print("\n[EDA] All charts saved to /models/")
