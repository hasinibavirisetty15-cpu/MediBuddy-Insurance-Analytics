# %% [markdown]
# # Stage 3 - Machine-learning model to predict `charges in INR`
# Plan:
# 1. Split the data into a **training set (80%)** and a **test set (20%)**. The test set is
#    locked away and used only once, at the very end.
# 2. Compare several models using **5-fold cross-validation on the training set only**.
# 3. **Tune the hyperparameters** of Random Forest, Gradient Boosting, HistGradientBoosting and
#    Ridge regression with `RandomizedSearchCV`, and try a blended ensemble of them.
# 4. Pick the winner by cross-validation, then score it **once** on the test set.

# %% Setup - libraries, folders, data
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from scipy.stats import loguniform
from sklearn.compose import TransformedTargetRegressor
from sklearn.base import clone
from sklearn.ensemble import (GradientBoostingRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor, VotingRegressor)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate, train_test_split

warnings.filterwarnings("ignore")
pd.set_option("display.width", 140)

try:
    ROOT = Path(__file__).resolve().parent.parent  # when run as a script
except NameError:  # when run inside Jupyter (the notebook lives in /notebooks)
    ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

sys.path.insert(0, str(ROOT / "src"))
from medibuddy_features import RAW_FEATURES, TARGET, build_pipeline  # noqa: E402

FIG_DIR = ROOT / "outputs" / "figures"
TABLE_DIR = ROOT / "outputs" / "tables"
MODEL_DIR = ROOT / "outputs" / "models"
for d in (FIG_DIR, TABLE_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 150, "axes.titleweight": "bold"})
SEED = 42


def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


df = pd.read_csv(ROOT / "data" / "processed" / "medibuddy_merged.csv")
print("Loaded:", df.shape)

# %% [markdown]
# ## Step 1 - Choose features and split the data
# * Target (what we predict): `charges in INR`.
# * Features: age, sex, bmi, children, smoker, region.
# * `Policy no.` is only an ID, so it is **not** used as a feature.
# * The split is *stratified by smoker* so that train and test contain the same share of smokers.

# %% Step 1 - Train / test split
X = df[RAW_FEATURES]
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=df["smoker"]
)
print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")
print(f"Smokers in train: {(X_train['smoker'] == 'yes').mean():.1%} | in test: {(X_test['smoker'] == 'yes').mean():.1%}")

cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = {"r2": "r2", "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"}

# %% [markdown]
# ## Step 2 - Baseline and default models
# The analysis showed that smokers behave very differently and that BMI matters mostly for
# smokers. So besides the plain features we also try a few *engineered* features (obese flag,
# smoker x BMI, smoker x age, age squared). See `src/medibuddy_features.py`.

# %% Step 2 - Cross-validate the baseline and default models
candidates = {
    "Linear Regression (raw features)": build_pipeline(LinearRegression(), engineered=False, scale=True),
    "Linear Regression (+ engineered features)": build_pipeline(LinearRegression(), engineered=True, scale=True),
    "Random Forest (default)": build_pipeline(RandomForestRegressor(random_state=SEED), engineered=True),
    "Gradient Boosting (default)": build_pipeline(GradientBoostingRegressor(random_state=SEED), engineered=True),
    "HistGradientBoosting (default)": build_pipeline(HistGradientBoostingRegressor(random_state=SEED), engineered=True),
}


def cv_scores(pipe):
    res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING)
    return {
        "cv_r2": res["test_r2"].mean(), "cv_r2_std": res["test_r2"].std(),
        "cv_rmse": -res["test_rmse"].mean(), "cv_mae": -res["test_mae"].mean(),
    }


rows = []
for name, pipe in candidates.items():
    rows.append({"model": name, **cv_scores(pipe)})
    print(f"{name:45s} CV R2 = {rows[-1]['cv_r2']:.4f}   CV RMSE = {rows[-1]['cv_rmse']:,.0f}")

# %% [markdown]
# ## Step 3 - Hyperparameter tuning
# `RandomizedSearchCV` tries random combinations of settings for each model (30 for the tree
# models, 20 for Ridge), scoring each with 5-fold cross-validation, and keeps the combination
# with the lowest RMSE.

# %% Step 3 - Tune Ridge, Random Forest, Gradient Boosting and HistGradientBoosting
N_ITER = 30

search_space = {
    "Ridge Regression (tuned, + engineered features)": (
        Ridge(),
        {"alpha": [0.001, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300]},
        True,  # scale the numbers first (Ridge needs this)
    ),
    "Random Forest (tuned)": (
        RandomForestRegressor(random_state=SEED),
        {"n_estimators": [100, 200, 300, 500], "max_depth": [3, 4, 5, 6, 8, 10, None],
         "min_samples_split": [2, 5, 10, 20], "min_samples_leaf": [1, 2, 4, 8, 12, 20],
         "max_features": [1.0, 0.8, 0.5, "sqrt"]},
        False,
    ),
    "Gradient Boosting (tuned)": (
        GradientBoostingRegressor(random_state=SEED),
        {"n_estimators": [50, 100, 150, 200, 300, 500], "learning_rate": [0.01, 0.02, 0.05, 0.1, 0.2],
         "max_depth": [1, 2, 3, 4], "min_samples_leaf": [1, 5, 10, 20, 40],
         "subsample": [0.6, 0.8, 1.0], "max_features": [None, 0.8, 0.5]},
        False,
    ),
    "HistGradientBoosting (tuned)": (
        HistGradientBoostingRegressor(random_state=SEED),
        {"learning_rate": [0.01, 0.02, 0.05, 0.1, 0.2], "max_iter": [50, 100, 200, 300, 500],
         "max_leaf_nodes": [4, 8, 15, 31], "max_depth": [None, 2, 3, 4, 6],
         "min_samples_leaf": [5, 10, 20, 40], "l2_regularization": [0.0, 0.1, 1.0, 10.0]},
        False,
    ),
}

tuned = {}
best_params = {}
for name, (est, grid, scale) in search_space.items():
    n_combos = int(np.prod([len(v) for v in grid.values()]))
    search = RandomizedSearchCV(
        build_pipeline(est, engineered=True, scale=scale),
        {f"model__{k}": v for k, v in grid.items()},
        n_iter=min(N_ITER, n_combos), cv=cv, scoring=SCORING, refit="rmse", random_state=SEED, n_jobs=1,
    )
    search.fit(X_train, y_train)
    tuned[name] = search.best_estimator_
    best_params[name] = {k.replace("model__", ""): (v if not isinstance(v, np.generic) else v.item())
                         for k, v in search.best_params_.items()}
    print(f"{name}\n  best settings: {best_params[name]}")
    rows.append({"model": name, **cv_scores(search.best_estimator_)})
    print(f"  CV R2 = {rows[-1]['cv_r2']:.4f}   CV RMSE = {rows[-1]['cv_rmse']:,.0f}\n")

# One more idea: predict log(charges) and convert back (helps when data is very skewed).
gb_best = clone(tuned["Gradient Boosting (tuned)"].named_steps["model"])
log_pipe = build_pipeline(
    TransformedTargetRegressor(regressor=gb_best, func=np.log1p, inverse_func=np.expm1), engineered=True
)
tuned["Gradient Boosting (tuned, log target)"] = log_pipe
rows.append({"model": "Gradient Boosting (tuned, log target)", **cv_scores(log_pipe)})
print(f"Gradient Boosting (tuned, log target)  CV R2 = {rows[-1]['cv_r2']:.4f}   CV RMSE = {rows[-1]['cv_rmse']:,.0f}")

# Another idea: average the predictions of the tuned Ridge, Gradient Boosting and HistGradientBoosting.
ensemble = VotingRegressor([
    ("ridge", clone(tuned["Ridge Regression (tuned, + engineered features)"])),
    ("gb", clone(tuned["Gradient Boosting (tuned)"])),
    ("hgb", clone(tuned["HistGradientBoosting (tuned)"])),
])
tuned["Ensemble (tuned Ridge + GB + HGB average)"] = ensemble
rows.append({"model": "Ensemble (tuned Ridge + GB + HGB average)", **cv_scores(ensemble)})
print(f"Ensemble (tuned Ridge + GB + HGB)      CV R2 = {rows[-1]['cv_r2']:.4f}   CV RMSE = {rows[-1]['cv_rmse']:,.0f}")

# %% [markdown]
# ## Step 4 - Compare all models and pick the winner
# The winner is chosen **only by cross-validation RMSE on the training data**.
# Test-set scores are shown for transparency but are not used for choosing.

# %% Step 4 - Comparison table and winner
all_models = {**candidates, **tuned}
test_rows = []
for name, pipe in all_models.items():
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    test_rows.append({"model": name, "test_r2": r2_score(y_test, pred),
                      "test_rmse": rmse(y_test, pred), "test_mae": mean_absolute_error(y_test, pred)})

comparison = pd.DataFrame(rows).merge(pd.DataFrame(test_rows), on="model")
comparison = comparison.sort_values("cv_rmse").reset_index(drop=True)
comparison.round(4).to_csv(TABLE_DIR / "model_comparison.csv", index=False)
print(comparison.round(4).to_string(index=False))

best_name = comparison.loc[0, "model"]
print(f"\nWINNER (lowest cross-validation RMSE): {best_name}")

fig, ax = plt.subplots(figsize=(9, 5))
plot_df = comparison.sort_values("cv_r2")
ax.barh(plot_df["model"], plot_df["cv_r2"], xerr=plot_df["cv_r2_std"], color="#66c2a5", capsize=3)
ax.set(xlim=(plot_df["cv_r2"].min() - 0.05, 1.0), xlabel="Cross-validated R2 (higher is better)",
       title="Model comparison (5-fold cross-validation on training data)")
save_fig(fig, "11_model_comparison.png")

# %% [markdown]
# ## Step 5 - Final evaluation on the untouched test set
# The winner is evaluated once on the 20% test data that no model has been tuned on.

# %% Step 5 - Final model scores
final = all_models[best_name]
final.fit(X_train, y_train)
pred_test = final.predict(X_test)
pred_train = final.predict(X_train)

metrics = {
    "model": best_name,
    "test_r2": float(r2_score(y_test, pred_test)),
    "test_rmse": rmse(y_test, pred_test),
    "test_mae": float(mean_absolute_error(y_test, pred_test)),
    "train_r2": float(r2_score(y_train, pred_train)),
    "train_rmse": rmse(y_train, pred_train),
    "cv_r2": float(comparison.loc[0, "cv_r2"]), "cv_rmse": float(comparison.loc[0, "cv_rmse"]),
    "cv_mae": float(comparison.loc[0, "cv_mae"]),
    "baseline_test_r2": float(comparison.loc[comparison["model"] == "Linear Regression (raw features)", "test_r2"].iloc[0]),
    "baseline_test_rmse": float(comparison.loc[comparison["model"] == "Linear Regression (raw features)", "test_rmse"].iloc[0]),
    "baseline_test_mae": float(comparison.loc[comparison["model"] == "Linear Regression (raw features)", "test_mae"].iloc[0]),
    "mean_charge_test": float(y_test.mean()),
    "n_train": int(len(X_train)), "n_test": int(len(X_test)),
}
print(f"Model            : {best_name}")
print(f"Test  R2         : {metrics['test_r2']:.4f}  (share of the variation in charges explained)")
print(f"Test  RMSE       : INR {metrics['test_rmse']:,.0f}")
print(f"Test  MAE        : INR {metrics['test_mae']:,.0f}  (average size of the prediction error)")
print(f"Train R2         : {metrics['train_r2']:.4f}  (compare with test R2 to check overfitting)")
print(f"CV R2 (5-fold)   : {metrics['cv_r2']:.4f}")
print(f"Baseline linear regression test R2 = {metrics['baseline_test_r2']:.4f}, "
      f"RMSE = {metrics['baseline_test_rmse']:,.0f}")

# Error by group - where is the model weaker?
err = pd.DataFrame({"smoker": X_test["smoker"].values, "abs_error": np.abs(y_test.values - pred_test),
                    "actual": y_test.values})
by_smoker = err.groupby("smoker").agg(policies=("abs_error", "size"), mae=("abs_error", "mean"),
                                      mean_actual=("actual", "mean")).round(0)
by_smoker["mae_pct_of_mean"] = (100 * by_smoker["mae"] / by_smoker["mean_actual"]).round(1)
by_smoker.to_csv(TABLE_DIR / "test_error_by_smoker.csv")
print("\nTest error by smoker status:")
print(by_smoker.to_string())
metrics["mae_nonsmoker"] = float(by_smoker.loc["no", "mae"])
metrics["mae_smoker"] = float(by_smoker.loc["yes", "mae"])

# %% Charts - actual vs predicted, residuals
resid = y_test.values - pred_test
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(y_test, pred_test, alpha=0.6, s=18, color="#4c9a8a")
lim = [0, max(y_test.max(), pred_test.max()) * 1.02]
axes[0].plot(lim, lim, "r--", label="Perfect prediction")
axes[0].set(title=f"Actual vs predicted charges (test set, R2 = {metrics['test_r2']:.3f})",
            xlabel="Actual charges (INR)", ylabel="Predicted charges (INR)")
axes[0].legend()
axes[1].scatter(pred_test, resid, alpha=0.6, s=18, color="#e78ac3")
axes[1].axhline(0, color="k", ls="--")
axes[1].set(title="Residuals (actual - predicted)", xlabel="Predicted charges (INR)", ylabel="Error (INR)")
save_fig(fig, "12_actual_vs_predicted_and_residuals.png")

# %% [markdown]
# ## Step 6 - Which inputs does the model rely on?
# Permutation importance shuffles one input column at a time and measures how much the test
# R2 drops. A big drop means the model depends on that input.

# %% Step 6 - Permutation importance
perm = permutation_importance(final, X_test, y_test, n_repeats=30, random_state=SEED, scoring="r2")
imp = pd.DataFrame({"feature": RAW_FEATURES, "r2_drop": perm.importances_mean,
                    "std": perm.importances_std}).sort_values("r2_drop", ascending=False)
imp.round(4).to_csv(TABLE_DIR / "feature_importance.csv", index=False)
print(imp.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(imp["feature"][::-1], imp["r2_drop"][::-1], xerr=imp["std"][::-1], color="#fc8d62", capsize=3)
ax.set(title="Feature importance (drop in test R2 when the feature is shuffled)", xlabel="R2 drop")
save_fig(fig, "13_feature_importance.png")

# %% [markdown]
# ## Step 7 - Save the model and the results

# %% Step 7 - Save model, metrics and settings
joblib.dump(final, MODEL_DIR / "best_model.joblib")
results = {
    "metrics": metrics,
    "best_params": best_params.get(best_name, "default settings"),
    "all_tuned_params": best_params,
    "importance": {r.feature: float(r.r2_drop) for r in imp.itertuples()},
    "split": {"test_size": 0.2, "random_state": SEED, "cv_folds": 5, "search_iterations_per_model": N_ITER},
    "sklearn_version": sklearn.__version__,
}
with open(ROOT / "outputs" / "model_results.json", "w") as f:
    json.dump(results, f, indent=2)

# Reload the saved file and check it gives identical predictions
reloaded = joblib.load(MODEL_DIR / "best_model.joblib")
assert np.allclose(reloaded.predict(X_test), pred_test)
print("Saved outputs/models/best_model.joblib and outputs/model_results.json (reload check passed)")
