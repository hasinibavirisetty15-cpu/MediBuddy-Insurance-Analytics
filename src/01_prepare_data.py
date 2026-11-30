# %% [markdown]
# # Stage 1 - Load, check, merge and prepare the data
# The MediBuddy data comes in two Excel files. Both describe the same 1,338 policies and
# share one column, `Policy no.`. This stage loads them, checks their quality, merges them
# into one table and saves it as `data/processed/medibuddy_merged.csv`.

# %% Step 1 - Import libraries and set up folders
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.width", 120)

try:
    ROOT = Path(__file__).resolve().parent.parent  # when run as a script
except NameError:  # when run inside Jupyter (the notebook lives in /notebooks)
    ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
print("Project folder:", ROOT.name)

# %% [markdown]
# ## Step 2 - Load both files
# The Workflow file uses `pd.read_csv` for the first file, but both files are Excel (`.xlsx`),
# so `pd.read_excel` is the correct function for both.

# %% Step 2 - Load the two Excel files
df1 = pd.read_excel(RAW_DIR / "Medibuddy_Insurance_Data_Price_1_2.xlsx")
df2 = pd.read_excel(RAW_DIR / "Medibuddy_insurance_data_personal_details_1_2.xlsx")

print("Price file (df1)    :", df1.shape, "->", list(df1.columns))
print("Personal file (df2) :", df2.shape, "->", list(df2.columns))
print()
print(df1.head().to_string())
print()
print(df2.head().to_string())

# %% [markdown]
# ## Step 3 - Data-quality checks
# Before merging we check for missing values, duplicates, wrong data types, odd category
# spellings and impossible values.

# %% Step 3 - Data-quality checks
for name, d in [("Price file (df1)", df1), ("Personal file (df2)", df2)]:
    print(f"--- {name} ---")
    print("Rows x columns       :", d.shape)
    print("Missing values       :", int(d.isna().sum().sum()))
    print("Fully duplicated rows:", int(d.duplicated().sum()))
    print("Repeated Policy no.  :", int(d["Policy no."].duplicated().sum()))
    print("Policy no. format ok :", bool(d["Policy no."].str.match(r"^PLC\d{6}$").all()))
    print("Data types:")
    print(d.dtypes.to_string())
    print()

print("sex values     :", df1["sex"].value_counts().to_dict())
print("smoker values  :", df2["smoker"].value_counts().to_dict())
print("region values  :", df2["region"].value_counts().to_dict())
print("children values:", df2["children"].value_counts().sort_index().to_dict())
print()
print(df1[["age", "bmi", "charges in INR"]].describe().round(2).to_string())

same_keys = set(df1["Policy no."]) == set(df2["Policy no."])
print("\nBoth files contain exactly the same Policy numbers:", same_keys)

# Plausibility checks (the script stops with an error if any of these fail)
assert df1["age"].between(18, 64).all(), "unexpected age"
assert df1["bmi"].between(15, 55).all(), "unexpected BMI"
assert (df1["charges in INR"] > 0).all(), "non-positive charge"
assert same_keys and len(df1) == len(df2)
print("All quality checks passed - the data is clean, so no cleaning fixes were needed.")

# %% [markdown]
# ## Step 4 - Merge
# The Workflow file shows `pd.concat(df1, df2, on='Charges in INR')`. That cannot work:
# `concat` has no `on=` option and `charges` is not a shared key. The two files are linked by
# `Policy no.`, so the correct tool is `pd.merge`.

# %% Step 4 - Merge the two files on Policy no.
df = pd.merge(df1, df2, on="Policy no.", how="inner", validate="one_to_one")
assert len(df) == 1338 and df.isna().sum().sum() == 0
print("Merged table:", df.shape)
print(df.head().to_string())

# %% Step 5 - Outlier check (decide, do not blindly delete)
q1, q3 = df["charges in INR"].quantile([0.25, 0.75])
upper = q3 + 1.5 * (q3 - q1)
high = df[df["charges in INR"] > upper]
print(f"Charges above the IQR upper fence ({upper:,.0f}): {len(high)} policies")
print(f"  of which smokers: {(high['smoker'] == 'yes').sum()} ({(high['smoker'] == 'yes').mean():.0%})")

q1b, q3b = df["bmi"].quantile([0.25, 0.75])
bmi_fence = q3b + 1.5 * (q3b - q1b)
print(f"BMI above the IQR upper fence ({bmi_fence:.1f}): {(df['bmi'] > bmi_fence).sum()} policies")
print("Decision: KEEP them. These are genuine high-cost policies (mostly smokers / high BMI),"
      " exactly what the company needs to understand and predict.")

# %% [markdown]
# ## Step 6 - Add two helper columns for the analysis
# * `bmi_category` uses the standard WHO bands: Underweight < 18.5, Normal 18.5-24.9,
#   Overweight 25-29.9, Obese 30 and above.
# * `age_group` groups ages into decades (the data only covers ages 18-64).

# %% Step 6 - Create bmi_category and age_group, then save
df["bmi_category"] = pd.cut(
    df["bmi"], bins=[0, 18.5, 25, 30, 100], right=False,
    labels=["Underweight", "Normal", "Overweight", "Obese"],
).astype(str)
df["age_group"] = pd.cut(
    df["age"], bins=[17, 29, 39, 49, 59, 100],
    labels=["18-29", "30-39", "40-49", "50-59", "60+"],
).astype(str)

print(df["bmi_category"].value_counts().to_string())
print(df["age_group"].value_counts().sort_index().to_string())

out_path = PROCESSED_DIR / "medibuddy_merged.csv"
df.to_csv(out_path, index=False)
print("\nSaved:", out_path.relative_to(ROOT), "| shape:", df.shape)
