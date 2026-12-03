# %% 1. Decide what would justify two models
# UCI Bank Marketing: https://doi.org/10.24432/C5K306
# Compare model structure and calibration at the same pre-call budget.
# Development only: the final 20% is not fit, calibrated, or scored here.
# Run all cells in Spyder. Set CSV_PATH if bank-full.csv is not detected.
from pathlib import Path
from hashlib import sha256
from math import ceil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CSV_PATH = None
SCRIPT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
FILE = "bank-full.csv"
SOURCE_SHA256 = "d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d"
NUMERIC = ["age", "balance"]
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan"]
BASE = NUMERIC + CATEGORICAL
HISTORY = "has_history"
INTERACTION = "history_x_housing"
TARGET = "subscribed"

# Windows are in source-row fractions, not verified dates. 0.60-0.80 is
# the original validation block defined by canonical Notebook 01.
WINDOWS = [(0.60, 0.65, 0.70), (0.65, 0.70, 0.75), (0.70, 0.75, 0.80)]


def load_bank():
    candidates = [Path(CSV_PATH).expanduser()] if CSV_PATH else [
        folder / relative_path
        for folder in (SCRIPT_DIR, SCRIPT_DIR.parent, Path.cwd())
        for relative_path in (FILE, f"data/raw/{FILE}", f"bank/{FILE}")
    ]
    source = next((path for path in candidates if path.is_file()), None)
    if source is None:
        raise FileNotFoundError("Set CSV_PATH to the original UCI bank-full.csv.")
    # Match canonical 01's original CSV bytes, including source order.
    if sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Use the unchanged official UCI bank-full.csv from bank.zip.")
    data = pd.read_csv(source, sep=";")
    if data.shape != (45_211, 17):
        raise ValueError(f"Expected original bank-full.csv; got {data.shape}.")
    data[TARGET] = data["y"].map({"yes": 1, "no": 0})
    if data[TARGET].isna().any():
        raise ValueError("Unexpected subscription label.")
    data[HISTORY] = data["previous"].gt(0).astype(int)
    # A single interaction lets the housing effect differ by history group.
    data[INTERACTION] = data[HISTORY] * data["housing"].eq("yes").astype(int)
    return data


# %% 2. Keep feature construction and calibration inside each forward split
def make_model(extra=(), boosting=False):
    parts = [
        ("scale", StandardScaler(), NUMERIC),
        ("encode", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ]
    if extra:
        parts.append(("model_terms", "passthrough", list(extra)))
    return Pipeline([
        ("features", ColumnTransformer(parts)),
        ("classifier", GradientBoostingClassifier(random_state=42) if boosting
         else LogisticRegression(max_iter=1000)),
    ])


def fit_model(train, extra=(), boosting=False):
    features = BASE + list(extra)
    model = make_model(extra, boosting)
    model.fit(train[features], train[TARGET])
    return model, features


def raw_score(fitted, rows):
    model, features = fitted
    return pd.Series(model.decision_function(rows[features]), index=rows.index)


def calibrate(raw_calibration, labels, raw_test):
    # to_frame makes each raw score one feature for the logistic calibration map.
    assert raw_calibration.index.equals(labels.index)
    model = LogisticRegression().fit(raw_calibration.to_frame("score"), labels)
    # Record the slope: only a positive map preserves score ordering.
    return model.predict_proba(raw_test.to_frame("score"))[:, 1], float(model.coef_[0, 0])


def group_logits(models, rows):
    scores = pd.Series(index=rows.index, dtype=float)
    for group, model in models.items():
        selected = rows.loc[rows[HISTORY].eq(group)]
        if not selected.empty:
            scores.loc[selected.index] = raw_score(model, selected)
    if scores.isna().any():
        raise ValueError("Some records have no group score.")
    return scores


def check_group_labels(part, name):
    for group in (0, 1):
        grouped = part.loc[part[HISTORY].eq(group), TARGET]
        if grouped.nunique() != 2:
            raise ValueError(f"{name}: history group {group} needs both labels.")


def score_strategies(train, calibration, test):
    # Both labels must exist in each group for training and calibration.
    for matrix, name in [(train, "train"), (calibration, "calibration")]:
        check_group_labels(matrix, name)

    results = test[[TARGET, HISTORY]].copy()
    results["source_row"] = results.index
    slopes = {}
    for name, extra, boosting in [
        ("pooled_common", (), False),
        ("pooled_history", (HISTORY,), False),
        ("pooled_housing_interaction", (HISTORY, INTERACTION), False),
        ("boosted_history", (HISTORY,), True),
    ]:
        fitted = fit_model(train, extra, boosting)
        test_logits = raw_score(fitted, test)
        results[name + "_raw"] = expit(test_logits)
        results[name + "_cal"], slopes[name + "_cal"] = calibrate(
            raw_score(fitted, calibration), calibration[TARGET], test_logits
        )

    # Hold the two base fits fixed while changing the calibration map.
    models = {g: fit_model(train.loc[train[HISTORY].eq(g)]) for g in (0, 1)}
    cal_raw = group_logits(models, calibration)
    test_raw = group_logits(models, test)
    results["segmented_raw"] = expit(test_raw)
    results["segmented_shared_cal"], slopes["segmented_shared_cal"] = calibrate(
        cal_raw, calibration[TARGET], test_raw
    )
    results["segmented_group_cal"] = np.nan
    for group in (0, 1):
        cal_idx = calibration.index[calibration[HISTORY].eq(group)]
        test_idx = test.index[test[HISTORY].eq(group)]
        if len(test_idx):
            probabilities, slope = calibrate(
                cal_raw.loc[cal_idx], calibration.loc[cal_idx, TARGET], test_raw.loc[test_idx]
            )
            results.loc[test_idx, "segmented_group_cal"] = probabilities
            slopes[f"segmented_group_cal_{group}"] = slope
    assert not results.isna().any().any()
    return results, slopes


# %% 3. Measure shortlist value and distinguish ranking from score scale
def evaluate(scores, strategy, k):
    top = scores.sort_values([strategy, "source_row"], ascending=[False, True]).head(k)
    assert len(top) == k
    hits = int(top[TARGET].sum())
    observed = scores[TARGET].mean()
    row = {
        "strategy": strategy,
        "test_records": len(scores),
        "test_rate": scores[TARGET].mean(),
        "budget": k,
        "subscribers": hits,
        "precision_at_k": hits / k,
        "expected_random": k * scores[TARGET].mean(),
        "history_in_top_k": int(top[HISTORY].sum()),
        "lift_at_k": hits / k / observed,
        "ap": average_precision_score(scores[TARGET], scores[strategy]),
        "mean_score": scores[strategy].mean(),
        "log_loss": log_loss(scores[TARGET], scores[strategy], labels=[0, 1]),
        "roc_auc": roc_auc_score(scores[TARGET], scores[strategy]),
        "brier": brier_score_loss(scores[TARGET], scores[strategy]),
    }
    groups = []
    for group, sub in scores.groupby(HISTORY):
        groups.append({
            "strategy": strategy,
            HISTORY: group,
            "rows": len(sub),
            "observed_rate": sub[TARGET].mean(),
            "mean_score": sub[strategy].mean(),
            "log_loss": log_loss(sub[TARGET], sub[strategy], labels=[0, 1]),
            "brier": brier_score_loss(sub[TARGET], sub[strategy]),
            "within_group_auc": (
                roc_auc_score(sub[TARGET], sub[strategy]) if sub[TARGET].nunique() == 2 else float("nan")
            ),
            "top_k_rows": int(top[HISTORY].eq(group).sum()),
        })
    return row, groups


# %% 4. Visualize score reliability and test a small decision under drift
def reliability(scores, variants, window):
    """Fixed bins make raw and calibrated scores directly comparable."""
    bins = [-0.001, .025, .05, .075, .10, .15, .20, .30, .50, 1]
    rows = []
    for group, part in [("All", scores), ("No prior", scores[scores[HISTORY].eq(0)]),
                        ("Prior", scores[scores[HISTORY].eq(1)])]:
        for variant in variants:
            frame = part[[TARGET, variant]].rename(columns={variant: "p"})
            frame = frame.assign(bin=pd.cut(frame["p"], bins=bins))
            points = frame.groupby("bin", observed=True).agg(
                mean_score=("p", "mean"), observed_rate=(TARGET, "mean"), n=(TARGET, "size")
            )
            rows.extend(points.reset_index(drop=True).assign(
                block=window, group=group, variant=variant
            ).to_dict("records"))
    return rows


def plot_diagnostics(reliability_table, results):
    # Show representative raw/calibrated pairs; the table covers every model.
    variants = ["pooled_history_raw", "pooled_history_cal",
                "segmented_raw", "segmented_group_cal"]
    blocks = results["block"].unique()
    fig, axes = plt.subplots(3, len(blocks), figsize=(13, 9), sharex=True, sharey=True)
    points = reliability_table[reliability_table["variant"].isin(variants)]
    limit = min(1, max(.20, 1.05 * points[["mean_score", "observed_rate"]].max().max()))
    for i, group in enumerate(["All", "No prior", "Prior"]):
        for j, block in enumerate(blocks):
            ax = axes[i, j]
            ax.plot([0, limit], [0, limit], color="gray", linestyle=":", linewidth=1)
            for variant in variants:
                part = points[(points["group"] == group) & (points["block"] == block)
                              & (points["variant"] == variant)]
                # Marker area indicates bin size; small bins are noisier.
                ax.scatter(part["mean_score"], part["observed_rate"],
                           s=12 + 2 * np.sqrt(part["n"]), alpha=.7, label=variant)
            ax.set(title=f"{block} | {group}", xlim=(0, limit), ylim=(0, limit))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9)
    fig.suptitle("Reliability by development block and prior-contact group")
    fig.supxlabel("Mean predicted probability", y=.06)
    fig.supylabel("Observed subscription rate")
    fig.tight_layout(rect=(.02, .09, 1, .95))

    chart = results[~results["strategy"].eq("constant_train_rate")].pivot(
        index="strategy", columns="block", values="lift_at_k"
    ).plot.barh(figsize=(9, 6))
    chart.axvline(1, color="gray", linestyle=":", linewidth=1)
    chart.set(xlabel="Lift at 10% capacity vs random selection",
              ylabel="", title="Shortlist performance across development blocks")
    chart.figure.tight_layout()
    plt.show()


def stress_test(scores, k, block):
    """Toy policy: uniform call cost, variable synthetic value, up to k calls."""
    rng = np.random.default_rng(2026)
    # Fixed across scenarios within the block; generated independently of labels.
    value = rng.uniform(50, 150, size=len(scores))
    cost = 8.0
    base = scores["pooled_history_raw"].clip(1e-8, 1 - 1e-8)
    base_odds = logit(base)
    scenarios = {
        "base": expit(base_odds),
        "overall_odds_x0.6": expit(base_odds + np.log(.6)),
        "overall_odds_x1.5": expit(base_odds + np.log(1.5)),
        "prior_group_odds_x0.6": expit(base_odds + np.log(.6) * scores[HISTORY]),
    }
    rows, shortlist = [], set()
    for scenario, p in scenarios.items():
        net = p * value - cost
        ranked = pd.DataFrame({"net": net, "source_row": scores["source_row"]})
        selected = ranked[ranked["net"].gt(0)].sort_values(
            ["net", "source_row"], ascending=[False, True]
        ).head(k)
        chosen = set(selected["source_row"])
        if scenario == "base":
            shortlist = chosen
        # Revalue both selections at the same scenario probabilities.
        fixed = ranked[ranked["source_row"].isin(shortlist)]["net"].sum()
        assert len(chosen) <= k and selected["net"].sum() >= fixed - 1e-8
        rows.append({"block": block, "scenario": scenario, "calls": len(chosen),
                     "budget_used_pct": 100 * len(chosen) / k, "contact_cost": cost * len(chosen),
                     "retained_base_calls": len(chosen & shortlist),
                     "changed_rows": len(chosen ^ shortlist), "scenario_net": selected["net"].sum(),
                     "fixed_base_list_net_at_scenario": fixed})
    return rows


# %% 5. Run the forward-only development comparisons
def main():
    bank = load_bank()
    summary, diagnostics, counts, slopes_rows, points, stress = [], [], [], [], [], []

    for train_fraction, calibration_fraction, end_fraction in WINDOWS:
        a, b, c = [int(len(bank) * f) for f in (train_fraction, calibration_fraction, end_fraction)]
        assert 0 < a < b < c <= int(len(bank) * 0.80)
        train, calibration, test = bank.iloc[:a], bank.iloc[a:b], bank.iloc[b:c]
        assert train.index.max() < calibration.index.min() <= calibration.index.max() < test.index.min()
        block = f"{calibration_fraction:.0%} to {end_fraction:.0%}"
        for stage, part in [("training", train), ("calibration", calibration), ("evaluation", test)]:
            for group, grp in part.groupby(HISTORY):
                counts.append({"block": block, "stage": stage, HISTORY: group,
                               "rows": len(grp), "positives": int(grp[TARGET].sum()),
                               "observed_rate": grp[TARGET].mean()})
        scores, slopes = score_strategies(train, calibration, test)
        slopes_rows.extend({"block": block, "map": key, "slope": slope}
                           for key, slope in slopes.items())
        scores["constant_train_rate"] = train[TARGET].mean()
        k = ceil(.10 * len(test))
        variants = scores.columns.difference([TARGET, HISTORY, "source_row"], sort=False)
        for strategy in variants:
            row, groups = evaluate(scores, strategy, k)
            summary.append({"block": block, **row})
            diagnostics.extend({"block": block, **g} for g in groups)
        points.extend(reliability(scores, variants, block))
        stress.extend(stress_test(scores, k, block))

    results = pd.DataFrame(summary)
    group_stats = pd.DataFrame(diagnostics)
    support = pd.DataFrame(counts)
    calibration_slopes = pd.DataFrame(slopes_rows)
    reliability_table = pd.DataFrame(points)
    stress_results = pd.DataFrame(stress)
    print("Training, calibration, and evaluation label counts by history")
    print(support.round(4).to_string(index=False))
    print("\nSame-budget historical subscribers captured")
    print(results.pivot(index="strategy", columns="block", values="subscribers").to_string())
    print("\nLog loss (lower is better)")
    print(results.pivot(index="strategy", columns="block", values="log_loss").round(4).to_string())
    variants = ["pooled_history_raw", "pooled_history_cal", "segmented_raw", "segmented_group_cal"]
    print("\nRepresentative group diagnostics (all variants are in group_stats)")
    print(group_stats[group_stats["strategy"].isin(variants)].round(4).to_string(index=False))
    print("\nCalibration slopes by block (positive preserves ranking within its map)")
    print(calibration_slopes.pivot(index="map", columns="block", values="slope").round(3).to_string())
    print("\nSynthetic decision sensitivity: illustrative currency units, not causal profit")
    print(stress_results.round(2).to_string(index=False))
    plot_diagnostics(reliability_table, results)
    return results, group_stats, support, calibration_slopes, reliability_table, stress_results


if __name__ == "__main__":
    results, group_stats, support, calibration_slopes, reliability_table, stress_results = main()
