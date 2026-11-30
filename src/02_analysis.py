# %% [markdown]
# # Stage 2 - Analysis: answering the 8 business questions
# Each question gets a table, a chart and a statistical test. Charts are saved in
# `outputs/figures/`, tables in `outputs/tables/`, and the key numbers in
# `outputs/key_findings.json` (the report and README use those same numbers).

# %% Setup - libraries, folders, data
import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # lets the script run without a screen

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")
pd.set_option("display.width", 120)

try:
    ROOT = Path(__file__).resolve().parent.parent  # when run as a script
except NameError:  # when run inside Jupyter (the notebook lives in /notebooks)
    ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

FIG_DIR = ROOT / "outputs" / "figures"
TABLE_DIR = ROOT / "outputs" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 150, "axes.titleweight": "bold"})

TARGET = "charges in INR"
BMI_ORDER = ["Underweight", "Normal", "Overweight", "Obese"]
AGE_ORDER = ["18-29", "30-39", "40-49", "50-59", "60+"]
REGION_ORDER = ["northeast", "northwest", "southeast", "southwest"]
SMOKER_ORDER = ["no", "yes"]
SMOKER_PAL = {"no": "#4c9fd0", "yes": "#e4572e"}  # same colours for smoker status in every chart

df = pd.read_csv(ROOT / "data" / "processed" / "medibuddy_merged.csv")
df["bmi_category"] = pd.Categorical(df["bmi_category"], categories=BMI_ORDER, ordered=True)
df["age_group"] = pd.Categorical(df["age_group"], categories=AGE_ORDER, ordered=True)
print("Loaded:", df.shape)

findings = {}  # key numbers are collected here and saved at the end


def save_fig(fig, name):
    """Save a chart into outputs/figures and show it."""
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def summarise(by, data=None):
    """Policies, mean, median and std of charges for each group."""
    d = df if data is None else data
    return d.groupby(by, observed=True)[TARGET].agg(
        policies="count", mean="mean", median="median", std="std"
    ).round(2)


def share(x):
    return float(x)


# %% [markdown]
# ## Q2 - What is the average amount spent per policy?
# This is the Workflow file's last step: `df['charges in INR'].mean()`. We also show the
# median, because the charges are right-skewed (a few very expensive policies pull the mean up).

# %% Q2 - Average amount spent per policy
c = df[TARGET]
findings["q2"] = {
    "policies": int(len(df)), "mean": share(c.mean()), "median": share(c.median()),
    "std": share(c.std()), "min": share(c.min()), "max": share(c.max()),
    "total": share(c.sum()), "skew": share(c.skew()),
}
print(f"Policies analysed          : {len(df):,}")
print(f"AVERAGE charge per policy  : INR {c.mean():,.2f}")
print(f"Median charge per policy   : INR {c.median():,.2f}")
print(f"Std deviation              : INR {c.std():,.2f}")
print(f"Smallest / largest policy  : INR {c.min():,.2f} / INR {c.max():,.2f}")
print(f"Skewness                   : {c.skew():.2f} (> 1 means strongly right-skewed)")

# Average charge for every group of every variable (saved for the report)
frames = []
for col in ["sex", "smoker", "region", "children", "bmi_category", "age_group"]:
    t = summarise(col).reset_index().rename(columns={col: "group"})
    t["group"] = t["group"].astype(str)
    t.insert(0, "variable", col)
    frames.append(t)
by_group = pd.concat(frames, ignore_index=True)
by_group.to_csv(TABLE_DIR / "average_charge_by_group.csv", index=False)
print("\nAverage charge by group (first rows):")
print(by_group.head(8).to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 4.5))
sns.histplot(c, bins=40, kde=True, ax=ax, color="#4c9a8a")
ax.axvline(c.mean(), color="crimson", ls="--", label=f"Mean = {c.mean():,.0f}")
ax.axvline(c.median(), color="navy", ls=":", label=f"Median = {c.median():,.0f}")
ax.set(title="Distribution of charges per policy", xlabel="Charges (INR)", ylabel="Number of policies")
ax.legend()
save_fig(fig, "01_charges_distribution.png")

# %% [markdown]
# ## Q1 - Does the gender of the person matter?
# We compare male and female charges (this is the "gender and charges histogram" step of the
# Workflow file), test whether the difference is real, and check whether something else
# (such as smoking) explains it.

# %% Q1 - Gender
male = df.loc[df["sex"] == "male", TARGET]
female = df.loc[df["sex"] == "female", TARGET]
sex_tbl = summarise("sex")
welch = stats.ttest_ind(male, female, equal_var=False)
mwu = stats.mannwhitneyu(male, female, alternative="two-sided")
smoker_share = pd.crosstab(df["sex"], df["smoker"], normalize="index") * 100
chi2_p = stats.chi2_contingency(pd.crosstab(df["sex"], df["smoker"]))[1]
sex_smoker = df.groupby(["sex", "smoker"])[TARGET].mean().unstack().round(2)

print(sex_tbl.to_string())
print(f"\nMale mean is {100 * (male.mean() / female.mean() - 1):.1f}% higher than female mean")
print(f"Welch t-test on means      : p = {welch.pvalue:.4f}")
print(f"Mann-Whitney U (robust)    : p = {mwu.pvalue:.4f}  (compares the typical/median policy)")
print("\n% of each gender who smoke:")
print(smoker_share.round(1).to_string())
print(f"Smoker share differs by gender? chi-square p = {chi2_p:.4f}")
print("\nMean charge by gender AND smoker status:")
print(sex_smoker.to_string())

findings["q1"] = {
    "mean_male": share(male.mean()), "mean_female": share(female.mean()),
    "median_male": share(male.median()), "median_female": share(female.median()),
    "pct_diff_mean": share(100 * (male.mean() / female.mean() - 1)),
    "welch_p": share(welch.pvalue), "mannwhitney_p": share(mwu.pvalue),
    "smoker_pct_male": share(smoker_share.loc["male", "yes"]),
    "smoker_pct_female": share(smoker_share.loc["female", "yes"]),
    "smoker_share_chi2_p": share(chi2_p),
    "male_nonsmoker": share(sex_smoker.loc["male", "no"]),
    "female_nonsmoker": share(sex_smoker.loc["female", "no"]),
    "male_smoker": share(sex_smoker.loc["male", "yes"]),
    "female_smoker": share(sex_smoker.loc["female", "yes"]),
    "count_male": int(len(male)), "count_female": int(len(female)),
}

fig, ax = plt.subplots(figsize=(8, 4.5))
sns.histplot(data=df, x=TARGET, hue="sex", bins=40, element="step", alpha=0.35, ax=ax)
ax.set(title="Charges by gender (histogram)", xlabel="Charges (INR)", ylabel="Number of policies")
save_fig(fig, "02_gender_charges_histogram.png")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
sns.boxplot(data=df, x="sex", y=TARGET, ax=axes[0])
axes[0].set(title="Charges by gender", xlabel="", ylabel="Charges (INR)")
sns.barplot(data=df, x="smoker", y=TARGET, hue="sex", order=SMOKER_ORDER, errorbar=None, ax=axes[1])
axes[1].set(title="Mean charge by smoker status and gender", xlabel="Smoker", ylabel="Mean charge (INR)")
save_fig(fig, "03_gender_boxplot_and_smoker.png")

# %% [markdown]
# ## Q3 - Should there be separate policies for each region?
# We compare charges across the four regions and also check whether the regions differ in
# the things that drive cost (smoking, BMI, age).

# %% Q3 - Region
region_tbl = summarise("region")
groups = [g[TARGET].values for _, g in df.groupby("region")]
anova = stats.f_oneway(*groups)
kruskal = stats.kruskal(*groups)
profile = df.groupby("region").agg(
    avg_age=("age", "mean"), avg_bmi=("bmi", "mean"),
    smoker_pct=("smoker", lambda s: 100 * (s == "yes").mean()),
).round(2)
region_smoker = df.groupby(["region", "smoker"])[TARGET].mean().unstack().round(2)
kw_nonsmoker = stats.kruskal(*[g[TARGET].values for _, g in df[df["smoker"] == "no"].groupby("region")])
kw_smoker = stats.kruskal(*[g[TARGET].values for _, g in df[df["smoker"] == "yes"].groupby("region")])

print(region_tbl.to_string())
print(f"\nANOVA (means)              : p = {anova.pvalue:.4f}")
print(f"Kruskal-Wallis (robust)    : p = {kruskal.pvalue:.4f}")
print(f"Kruskal-Wallis, non-smokers only: p = {kw_nonsmoker.pvalue:.4f}")
print(f"Kruskal-Wallis, smokers only    : p = {kw_smoker.pvalue:.4f}")
print("\nWhat each region looks like:")
print(profile.to_string())
print("\nMean charge by region and smoker status:")
print(region_smoker.to_string())

hi, lo = region_tbl["mean"].idxmax(), region_tbl["mean"].idxmin()
findings["q3"] = {
    "means": {k: share(v) for k, v in region_tbl["mean"].items()},
    "medians": {k: share(v) for k, v in region_tbl["median"].items()},
    "highest_region": hi, "lowest_region": lo,
    "gap_pct": share(100 * (region_tbl.loc[hi, "mean"] / region_tbl.loc[lo, "mean"] - 1)),
    "anova_p": share(anova.pvalue), "kruskal_p": share(kruskal.pvalue),
    "kruskal_nonsmoker_p": share(kw_nonsmoker.pvalue), "kruskal_smoker_p": share(kw_smoker.pvalue),
    "smoker_pct": {k: share(v) for k, v in profile["smoker_pct"].items()},
    "avg_bmi": {k: share(v) for k, v in profile["avg_bmi"].items()},
}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
sns.boxplot(data=df, x="region", y=TARGET, order=REGION_ORDER, ax=axes[0])
axes[0].set(title="Charges by region", xlabel="", ylabel="Charges (INR)")
sns.barplot(data=df, x="region", y=TARGET, order=REGION_ORDER, errorbar=("ci", 95), ax=axes[1])
axes[1].set(title="Mean charge by region (with 95% confidence interval)", xlabel="", ylabel="Mean charge (INR)")
save_fig(fig, "04_region_charges.png")

# %% [markdown]
# ## Q4 - Does the number of dependents (children) change the amount claimed?

# %% Q4 - Children / dependents
children_tbl = summarise("children")
kw_children = stats.kruskal(*[g[TARGET].values for _, g in df.groupby("children")])
rho_children = stats.spearmanr(df["children"], df[TARGET])
children_smoker = df.groupby(["children", "smoker"])[TARGET].agg(["count", "mean"]).round(2)

print(children_tbl.to_string())
print(f"\nKruskal-Wallis across children groups: p = {kw_children.pvalue:.6f}")
print(f"Spearman correlation (children vs charges): rho = {rho_children.statistic:.3f}, p = {rho_children.pvalue:.6f}")
print("\nBy smoker status (count, mean):")
print(children_smoker.unstack().to_string())

findings["q4"] = {
    "means": {str(k): share(v) for k, v in children_tbl["mean"].items()},
    "counts": {str(k): int(v) for k, v in children_tbl["policies"].items()},
    "kruskal_p": share(kw_children.pvalue), "spearman_rho": share(rho_children.statistic),
    "spearman_p": share(rho_children.pvalue),
    "pearson_r": share(df["children"].corr(df[TARGET])),
}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
sns.barplot(data=df, x="children", y=TARGET, errorbar=None, ax=axes[0], color="#66a61e")
for i, (k, row) in enumerate(children_tbl.iterrows()):
    axes[0].text(i, row["mean"], f"n={int(row['policies'])}", ha="center", va="bottom", fontsize=8)
axes[0].set(title="Mean charge by number of children", xlabel="Children", ylabel="Mean charge (INR)")
sns.barplot(data=df, x="children", y=TARGET, hue="smoker", hue_order=SMOKER_ORDER, palette=SMOKER_PAL, errorbar=None, ax=axes[1])
axes[1].set(title="Split by smoker (only 4 smokers have 4-5 children)", xlabel="Children", ylabel="Mean charge (INR)")
save_fig(fig, "05_children_charges.png")

# %% [markdown]
# ## Q5 - Does BMI give the company an idea of the claim amount?

# %% Q5 - BMI
bmi_tbl = summarise("bmi_category")
pear = stats.pearsonr(df["bmi"], df[TARGET])
spear = stats.spearmanr(df["bmi"], df[TARGET])
ns = df[df["smoker"] == "no"]
sm = df[df["smoker"] == "yes"]
spear_ns = stats.spearmanr(ns["bmi"], ns[TARGET])
spear_sm = stats.spearmanr(sm["bmi"], sm[TARGET])
bmi_smoker_mean = df.groupby(["bmi_category", "smoker"], observed=True)[TARGET].agg(["count", "mean"]).round(2)

print(bmi_tbl.to_string())
print(f"\nPearson correlation  BMI vs charges (all)       : r = {pear.statistic:.3f}  (p = {pear.pvalue:.2e})")
print(f"Spearman correlation BMI vs charges (all)       : rho = {spear.statistic:.3f}")
print(f"Spearman, NON-smokers only                      : rho = {spear_ns.statistic:.3f}  (p = {spear_ns.pvalue:.4f})")
print(f"Spearman, SMOKERS only                          : rho = {spear_sm.statistic:.3f}  (p = {spear_sm.pvalue:.4f})")
print("\nMean charge by BMI category and smoker status (count, mean):")
print(bmi_smoker_mean.unstack().to_string())

findings["q5"] = {
    "means": {k: share(v) for k, v in bmi_tbl["mean"].items()},
    "counts": {k: int(v) for k, v in bmi_tbl["policies"].items()},
    "pearson_r": share(pear.statistic), "pearson_p": share(pear.pvalue),
    "spearman_rho": share(spear.statistic),
    "spearman_nonsmoker": share(spear_ns.statistic), "spearman_nonsmoker_p": share(spear_ns.pvalue),
    "spearman_smoker": share(spear_sm.statistic), "spearman_smoker_p": share(spear_sm.pvalue),
}

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
sns.barplot(data=df, x="bmi_category", y=TARGET, order=BMI_ORDER, errorbar=None, ax=axes[0], color="#fc8d62")
for i, (k, row) in enumerate(bmi_tbl.loc[BMI_ORDER].iterrows()):
    axes[0].text(i, row["mean"], f"n={int(row['policies'])}", ha="center", va="bottom", fontsize=8)
axes[0].set(title="Mean charge by BMI category", xlabel="", ylabel="Mean charge (INR)")
sns.scatterplot(data=df, x="bmi", y=TARGET, hue="smoker", hue_order=SMOKER_ORDER, palette=SMOKER_PAL, alpha=0.6, ax=axes[1])
axes[1].axvline(30, color="grey", ls="--")
axes[1].set(title="BMI vs charges (dashed line = BMI 30)", xlabel="BMI", ylabel="Charges (INR)")
save_fig(fig, "06_bmi_charges.png")

# %% [markdown]
# ## Q6 - Is it needed to know whether the person is a smoker?

# %% Q6 - Smoker vs non-smoker
smoker_tbl = summarise("smoker")
mw_smoker = stats.mannwhitneyu(sm[TARGET], ns[TARGET], alternative="two-sided")
ratio = sm[TARGET].mean() / ns[TARGET].mean()
pol_share = 100 * len(sm) / len(df)
spend_share = 100 * sm[TARGET].sum() / df[TARGET].sum()

print(smoker_tbl.to_string())
print(f"\nSmokers cost {ratio:.2f}x as much as non-smokers on average")
print(f"Mann-Whitney U: p = {mw_smoker.pvalue:.2e}")
print(f"Smokers are {pol_share:.1f}% of policies but {spend_share:.1f}% of total spending")

findings["q6"] = {
    "mean_smoker": share(sm[TARGET].mean()), "mean_nonsmoker": share(ns[TARGET].mean()),
    "median_smoker": share(sm[TARGET].median()), "median_nonsmoker": share(ns[TARGET].median()),
    "ratio": share(ratio), "mannwhitney_p": share(mw_smoker.pvalue),
    "smokers": int(len(sm)), "nonsmokers": int(len(ns)),
    "policy_share_pct": share(pol_share), "spend_share_pct": share(spend_share),
    "min_smoker": share(sm[TARGET].min()), "max_nonsmoker": share(ns[TARGET].max()),
}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
sns.boxplot(data=df, x="smoker", y=TARGET, order=SMOKER_ORDER, hue="smoker", palette=SMOKER_PAL, legend=False, ax=axes[0])
axes[0].set(title="Charges: smokers vs non-smokers", xlabel="Smoker", ylabel="Charges (INR)")
pd.DataFrame({"Share of policies": [100 - pol_share, pol_share],
              "Share of total spending": [100 - spend_share, spend_share]},
             index=["Non-smokers", "Smokers"]).T.plot(kind="bar", stacked=True, ax=axes[1],
                                                       color=[SMOKER_PAL["no"], SMOKER_PAL["yes"]], rot=0)
axes[1].set(title="Smokers: small share of policies, large share of spending", ylabel="Percent")
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
save_fig(fig, "07_smoker_charges.png")

# %% [markdown]
# ## Q7 - Does age have any barrier on the insurance claimed?

# %% Q7 - Age
age_tbl = summarise("age_group")
pear_age = stats.pearsonr(df["age"], df[TARGET])
spear_age = stats.spearmanr(df["age"], df[TARGET])
age_smoker = df.groupby(["age_group", "smoker"], observed=True)[TARGET].mean().unstack().round(2)
slope_ns = np.polyfit(ns["age"], ns[TARGET], 1)[0]
slope_sm = np.polyfit(sm["age"], sm[TARGET], 1)[0]

print(age_tbl.to_string())
print(f"\nPearson  age vs charges : r = {pear_age.statistic:.3f}")
print(f"Spearman age vs charges : rho = {spear_age.statistic:.3f}")
print(f"Age range in the data   : {df['age'].min()} to {df['age'].max()}")
print(f"Straight-line trend, non-smokers: about +{slope_ns:,.0f} INR per extra year of age")
print(f"Straight-line trend, smokers    : about +{slope_sm:,.0f} INR per extra year of age")
print("\nMean charge by age group and smoker status:")
print(age_smoker.to_string())

findings["q7"] = {
    "means": {k: share(v) for k, v in age_tbl["mean"].items()},
    "medians": {k: share(v) for k, v in age_tbl["median"].items()},
    "counts": {k: int(v) for k, v in age_tbl["policies"].items()},
    "pearson_r": share(pear_age.statistic), "spearman_rho": share(spear_age.statistic),
    "age_min": int(df["age"].min()), "age_max": int(df["age"].max()),
    "slope_nonsmoker": share(slope_ns), "slope_smoker": share(slope_sm),
    "nonsmoker_means": {k: share(v) for k, v in age_smoker["no"].items()},
    "smoker_means": {k: share(v) for k, v in age_smoker["yes"].items()},
}

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
sns.scatterplot(data=df, x="age", y=TARGET, hue="smoker", hue_order=SMOKER_ORDER, palette=SMOKER_PAL, alpha=0.6, ax=axes[0])
axes[0].set(title="Age vs charges", xlabel="Age", ylabel="Charges (INR)")
sns.barplot(data=df, x="age_group", y=TARGET, hue="smoker", hue_order=SMOKER_ORDER, palette=SMOKER_PAL, order=AGE_ORDER, errorbar=None, ax=axes[1])
axes[1].set(title="Mean charge by age group and smoker status", xlabel="Age group", ylabel="Mean charge (INR)")
save_fig(fig, "08_age_charges.png")

# %% [markdown]
# ## Q8 - Can the company offer discounts based on health status (BMI)?
# The data contains what MediBuddy *spent* on each policy, not the premium it charged, so we
# cannot compute an exact discount percentage. What we can do is measure how much cheaper
# the healthier groups are to insure, which sets the limit for any discount.

# %% Q8 - BMI-based discounts
mean_ns = ns.groupby("bmi_category", observed=True)[TARGET].mean()
mean_sm = sm.groupby("bmi_category", observed=True)[TARGET].mean()
cnt_ns = ns.groupby("bmi_category", observed=True)[TARGET].count()
cnt_sm = sm.groupby("bmi_category", observed=True)[TARGET].count()

normal_ns = mean_ns["Normal"]
gap_obese_vs_normal_ns = 100 * (mean_ns["Obese"] / normal_ns - 1)
normal_vs_nonsmoker_avg = 100 * (normal_ns / ns[TARGET].mean() - 1)
nonobese_sm = sm.loc[sm["bmi"] < 30, TARGET].mean()
obese_sm = sm.loc[sm["bmi"] >= 30, TARGET].mean()
obese_vs_nonobese_sm = 100 * (obese_sm / nonobese_sm - 1)

print("NON-smokers - mean charge by BMI category:")
print(pd.DataFrame({"policies": cnt_ns, "mean": mean_ns.round(2)}).to_string())
print("\nSMOKERS - mean charge by BMI category:")
print(pd.DataFrame({"policies": cnt_sm, "mean": mean_sm.round(2)}).to_string())
print(f"\nNon-smokers: obese policies cost {gap_obese_vs_normal_ns:.1f}% more than normal-BMI policies")
print(f"Non-smokers: normal-BMI policies cost {abs(normal_vs_nonsmoker_avg):.1f}% less than the average non-smoker policy")
print(f"Smokers: BMI >= 30 costs {obese_vs_nonobese_sm:.1f}% more than BMI < 30 "
      f"({obese_sm:,.0f} vs {nonobese_sm:,.0f})")

findings["q8"] = {
    "nonsmoker_means": {k: share(v) for k, v in mean_ns.items()},
    "smoker_means": {k: share(v) for k, v in mean_sm.items()},
    "nonsmoker_counts": {k: int(v) for k, v in cnt_ns.items()},
    "smoker_counts": {k: int(v) for k, v in cnt_sm.items()},
    "gap_obese_vs_normal_nonsmoker_pct": share(gap_obese_vs_normal_ns),
    "normal_vs_nonsmoker_avg_pct": share(normal_vs_nonsmoker_avg),
    "smoker_obese_mean": share(obese_sm), "smoker_nonobese_mean": share(nonobese_sm),
    "smoker_obese_vs_nonobese_pct": share(obese_vs_nonobese_sm),
}

fig, ax = plt.subplots(figsize=(8.5, 4.8))
sns.barplot(data=df, x="bmi_category", y=TARGET, hue="smoker", hue_order=SMOKER_ORDER, palette=SMOKER_PAL, order=BMI_ORDER, errorbar=None, ax=ax)
ax.set(title="Mean charge by BMI category and smoker status", xlabel="BMI category", ylabel="Mean charge (INR)")
save_fig(fig, "09_bmi_smoker_interaction.png")

# %% [markdown]
# ## Overview - how the variables relate to each other

# %% Correlation heatmap and save findings
enc = pd.DataFrame({
    "age": df["age"], "bmi": df["bmi"], "children": df["children"],
    "sex_male": (df["sex"] == "male").astype(int),
    "smoker_yes": (df["smoker"] == "yes").astype(int),
    TARGET: df[TARGET],
})
corr = enc.corr().round(3)
corr.to_csv(TABLE_DIR / "correlation_matrix.csv")
print(corr[TARGET].sort_values(ascending=False).to_string())
findings["correlation_with_charges"] = {k: share(v) for k, v in corr[TARGET].items() if k != TARGET}

fig, ax = plt.subplots(figsize=(7, 5.5))
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f", ax=ax)
ax.set_title("Correlation between variables")
save_fig(fig, "10_correlation_heatmap.png")

with open(ROOT / "outputs" / "key_findings.json", "w") as f:
    json.dump(findings, f, indent=2)
print("\nSaved outputs/key_findings.json and", len(list(FIG_DIR.glob('*.png'))), "figures so far")
