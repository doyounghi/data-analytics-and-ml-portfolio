# %% [markdown]
# Notebook 05 | Expected value per initial contact (Spyder)

# %% Setup and helper functions
from pathlib import Path
from hashlib import sha256
from math import ceil
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

PROJECT_FOLDER = "04_bank_marketing_history_segmentation"
PROTOCOL = Path("reports/01_split_protocol.json")
KEYS = ["source_row", "block"]
RAW = "pooled_history_raw"
CAL = "pooled_history_cal"
VALUE = "synthetic_value_if_subscribed_eur"
COST = "synthetic_call_cost_eur"
MINUTES = "synthetic_call_minutes"
ELIGIBLE = "synthetic_eligible"
EV_RAW = "expected_net_proxy_raw_eur"
EV_CAL = "expected_net_proxy_cal_eur"
POLICIES = {
    "probability": (RAW, "rank_probability"),
    "value_raw": (EV_RAW, "rank_value_raw"),
    "value_calibrated": (EV_CAL, "rank_value_calibrated"),
}


def project_directory():
    """Find the project using Notebook 01's split protocol as the anchor."""
    cwd = Path.cwd()
    for parent in (cwd, *cwd.parents):
        for folder in (parent, parent / PROJECT_FOLDER):
            if (folder / PROTOCOL).is_file():
                return folder
    raise FileNotFoundError("Open the project folder or run Notebook 01.")


def fingerprint(path):
    """Hash the exact bytes so stale or mixed-generation exports fail."""
    return sha256(path.read_bytes()).hexdigest()


def verified_csv(directory, filename, manifest, notebook):
    """Read a CSV only if its checksum and row count match the upstream manifest."""
    path = directory / filename
    metadata = manifest["outputs"][filename]
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path.name}. Run Notebook {notebook} first.")
    if fingerprint(path) != metadata["sha256"]:  # Detect changed CSV bytes before parsing.
        raise ValueError(f"{path.name} does not match its manifest. Rerun Notebook {notebook}.")
    result = pd.read_csv(path, float_precision="round_trip")
    if len(result) != metadata["rows"]:
        raise ValueError(f"Wrong row count in {path.name}.")
    return result


def load_inputs(project):
    """Load the 02 scores and 03 economics with their matching source protocol."""
    directory = project / "data/processed"
    protocol = json.loads((project / PROTOCOL).read_text(encoding="utf-8"))
    manifests = {}
    for stage, name in [("02", "02_development_scores_manifest.json"),
                        ("03", "03_synthetic_manifest.json")]:
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name}. Run Notebook {stage} in Jupyter first.")
        manifests[stage] = json.loads(path.read_text(encoding="utf-8"))
        if manifests[stage]["source_protocol"] != protocol:
            raise ValueError(f"Notebook {stage} used a different source or split protocol.")
    scores = verified_csv(directory, "02_development_scores.csv", manifests["02"], "02")  # Check score provenance.
    economics = verified_csv(directory, "03_synthetic_campaign_inputs.csv", manifests["03"], "03")  # Check synthetic inputs.
    if set(scores) != set(KEYS + [RAW, CAL]):
        raise ValueError("The score handoff must contain keys and the two probabilities only.")
    return scores, economics, protocol, manifests


def expected_keys(protocol):
    """Reconstruct Notebook 02's development ranges without reading any source rows."""
    start = protocol["train_end_exclusive"]
    end = protocol["validation_end_exclusive"]
    n_rows = protocol["rows"]
    if not 0 < start < end < n_rows:
        raise ValueError("Invalid source-order boundaries.")
    bounds = [start + ((end - start) * step + 2) // 4 for step in range(5)]
    return pd.DataFrame([
        (row, f"{cal_end / n_rows:.0%} to {eval_end / n_rows:.0%}")
        for cal_end, eval_end in zip(bounds[1:-1], bounds[2:])
        for row in range(cal_end, eval_end)
    ], columns=KEYS)


def join_by_key(left, right):
    """Require non-null, unique keys and complete two-way coverage."""
    for frame, label in [(left, "left"), (right, "right")]:
        if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
            raise ValueError(f"{label}: missing or duplicate contact-episode keys.")
        if not pd.api.types.is_integer_dtype(frame["source_row"]):
            raise ValueError(f"{label}: source_row must be an integer.")
    joined = left.merge(right, on=KEYS, how="outer", indicator=True, validate="one_to_one")
    if not joined["_merge"].eq("both").all():
        raise ValueError(f"Key coverage mismatch: {joined['_merge'].value_counts().to_dict()}")
    return joined.drop(columns="_merge").sort_values(KEYS).reset_index(drop=True)


def validate_inputs(scores, economics, protocol, score_manifest):
    """Verify the exact development grid, valid inputs and the fitted fold metadata."""
    expected = expected_keys(protocol)  # Recreate the same row and block keys as Notebook 02.
    join_by_key(expected, scores[KEYS])  # Reject holdout rows and mislabeled or missing blocks.
    joined = join_by_key(scores, economics)  # Match each score to the right synthetic economics.
    ranges = joined.groupby("block", sort=False)["source_row"].agg(["min", "max"])
    folds = score_manifest["folds"]
    if score_manifest["model"] != "pooled_history_logistic":
        raise ValueError("Expected the pooled logistic model with a prior-contact flag.")
    if len(folds) != len(ranges) or {f["block"] for f in folds} != set(ranges.index):
        raise ValueError("Fold metadata must cover every development block exactly once.")
    previous_end = protocol["train_end_exclusive"]
    for fold in sorted(folds, key=lambda f: f["eval_start"]):
        bounds = ranges.loc[fold["block"]]
        if (fold["train_end"] != previous_end or fold["eval_start"] != bounds["min"]
                or fold["eval_end"] != bounds["max"] + 1
                or not previous_end < fold["eval_start"]
                or not np.isfinite(fold["sigmoid_slope"]) or fold["sigmoid_slope"] <= 0):
            raise ValueError("Invalid fit, calibration or evaluation boundaries, or nonpositive slope.")
        # This calibration slice ends at eval_start, where the next fold's training ends.
        previous_end = fold["eval_start"]
    for col in [RAW, CAL]:
        if not np.isfinite(joined[col]).all() or not joined[col].between(0, 1).all():
            raise ValueError(f"{col}: expected finite probabilities from zero to one.")
    for col in [VALUE, COST, MINUTES]:
        if not np.isfinite(joined[col]).all() or not joined[col].gt(0).all():
            raise ValueError(f"{col}: expected positive, finite economics.")
    for col in ["synthetic_permission", "synthetic_reachable_number", ELIGIBLE]:
        if not pd.api.types.is_bool_dtype(joined[col]) or joined[col].isna().any():
            raise ValueError(f"{col}: expected non-missing booleans.")
    permitted_and_reachable = joined["synthetic_permission"] & joined["synthetic_reachable_number"]
    if not joined[ELIGIBLE].equals(permitted_and_reachable):
        raise ValueError("Eligibility must equal permission AND reachable number.")
    return joined


def score_candidates(joined):
    """Compute break-even and expected-net proxies; rank only eligible rows within blocks."""
    scored = joined.assign(
        break_even_probability=joined[COST] / joined[VALUE],
        expected_net_proxy_raw_eur=joined[RAW] * joined[VALUE] - joined[COST],
        expected_net_proxy_cal_eur=joined[CAL] * joined[VALUE] - joined[COST],
    )
    eligible = scored.loc[scored[ELIGIBLE]]
    for metric, rank in POLICIES.values():
        ordered = eligible.sort_values(["block", metric, "source_row"], ascending=[True, False, True])
        # Break ties by stable source row; reindex leaves the ineligible ranks blank.
        scored[rank] = (ordered.groupby("block").cumcount() + 1).reindex(scored.index).astype("Int64")
    return scored


def diagnostics(scored):
    """Compare complete pools and top-k lists; no cash or staffing limits are applied here."""
    blocks, shortlists = [], []
    for block, pool in scored.groupby("block", sort=False):
        eligible = pool.loc[pool[ELIGIBLE]]
        k = min(len(eligible), ceil(.10 * len(pool)))
        baseline = eligible.nsmallest(k, "rank_probability")
        baseline_keys = set(baseline["source_row"])
        raw_value_keys = set(eligible.nsmallest(k, "rank_value_raw")["source_row"])
        cal_probability_keys = set(eligible.sort_values([CAL, "source_row"], ascending=[False, True])
                                   .head(k)["source_row"])
        if cal_probability_keys != baseline_keys:
            raise ValueError("Positive sigmoid should preserve the probability shortlist.")
        blocks.append({
            "block": block, "rows": len(pool), "eligible": len(eligible), "top_k": k,
            "positive_raw": int(eligible[EV_RAW].gt(0).sum()),
            "positive_calibrated": int(eligible[EV_CAL].gt(0).sum()),
            "crossed_break_even": int(eligible[EV_RAW].gt(0).ne(eligible[EV_CAL].gt(0)).sum()),
            "raw_to_cal_value_replacements": k - len(raw_value_keys.intersection(
                eligible.nsmallest(k, "rank_value_calibrated")["source_row"])),
        })
        for policy, (_, rank) in POLICIES.items():
            selected = eligible.nsmallest(k, rank)
            shortlists.append({
                "block": block, "ranking": policy, "calls": len(selected),
                "replaced_vs_probability": k - len(baseline_keys.intersection(selected["source_row"])),
                "synthetic_minutes": selected[MINUTES].sum(), "synthetic_cost_eur": selected[COST].sum(),
                "net_on_raw_basis_eur": selected[EV_RAW].sum(),
                "net_on_cal_basis_eur": selected[EV_CAL].sum(),
            })
    return pd.DataFrame(blocks), pd.DataFrame(shortlists)


def plot_sensitivity(summary):
    """Show the break-even sensitivity across the three development blocks."""
    view = summary.set_index("block")[["positive_raw", "positive_calibrated"]]
    view = view.rename(columns={"positive_raw": "Raw probability",
                                "positive_calibrated": "Recalibrated probability"})
    ax = view.plot.bar(color=["#4874a3", "#1b866e"], rot=0, figsize=(8, 3.8))
    ax.set(title="Eligible episodes above break-even", ylabel="Candidate episodes", xlabel="Development block")
    ax.legend(frameon=False)
    ax.figure.tight_layout()
    return ax.figure


def write_outputs(project, scored, summary, comparison, protocol, inputs):
    """Save the reusable candidate table plus separate reporting and provenance."""
    processed = project / "data/processed"
    reports = project / "reports"
    exports = {
        "data/processed/05_contact_value_candidates.csv": scored,
        "reports/05_value_by_block.csv": summary,
        "reports/05_shortlist_sensitivity.csv": comparison,
    }
    output_metadata = {}
    for relative, frame in exports.items():
        path = project / relative
        frame.to_csv(path, index=False, lineterminator="\n")
        output_metadata[relative] = {"sha256": fingerprint(path), "rows": len(frame)}  # Record exact output bytes.
    manifest = {
        "schema_version": 1, "source_protocol": protocol, "keys": KEYS,
        "scope": "development only, 65% to 80%; no outcomes or post-call scores",
        "metric": "response probability * synthetic contribution if subscribed - synthetic attempt cost",
        "primary_proxy_column": EV_RAW,
        "sensitivity_proxy_column": EV_CAL,
        "primary_rationale": "Notebook 02's provisional ranker; neither version is validated for real decisions.",
        "folds": inputs["02"]["folds"],
        "upstream_files": {
            f"data/processed/{name}": fingerprint(processed / name)  # Record the score and economics lineage.
            for name in ["02_development_scores_manifest.json", "02_development_scores.csv",
                         "03_synthetic_manifest.json", "03_synthetic_campaign_inputs.csv",
                         "03_synthetic_operating_limits.csv"]
        },
        "operating_limits": "data/processed/03_synthetic_operating_limits.csv",
        "comparison": "fixed top k = ceil(10% of block size), bounded by eligibility; not a feasible schedule",
        "outputs": output_metadata,
    }
    # Carry the exact limits version forward without using it for the ranking.
    limits = "03_synthetic_operating_limits.csv"
    if manifest["upstream_files"][f"data/processed/{limits}"] != inputs["03"]["outputs"][limits]["sha256"]:
        raise ValueError("Operating limits do not match Notebook 03's manifest.")
    (processed / "05_contact_value_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

# %% 1. Match scores to the right economics
project = project_directory()  # Locate the project using Notebook 01's split protocol.
scores, economics, protocol, manifests = load_inputs(project)  # Verify and load 02/03 handoffs.
joined = validate_inputs(scores, economics, protocol, manifests["02"])  # Verify exact development keys and input values.

source_coverage = joined.groupby("block", sort=False).agg(
    rows=("source_row", "size"), first_source_row=("source_row", "min"),
    last_source_row=("source_row", "max"), eligible=(ELIGIBLE, "sum"),
)
display(source_coverage)

# %% 2. Score each eligible candidate
scored = score_candidates(joined)  # Calculate break-even probabilities, net proxies and eligible ranks.
first_block = scored["block"].iloc[0]
example_columns = ["source_row", RAW, VALUE, COST, "break_even_probability", EV_RAW, "rank_probability", "rank_value_raw"]
example_pool = scored.loc[scored["block"].eq(first_block) & scored[ELIGIBLE]]
print(f"{first_block}: first three episodes by raw value proxy")
display(example_pool.nsmallest(3, "rank_value_raw")[example_columns].round(4))

# %% 3. Compare rankings and probability assumptions
summary, comparison = diagnostics(scored)  # Compare fixed-size lists under identical valuation assumptions.
print("Break-even and value-ranking sensitivity by block")
display(summary)
sensitivity_figure = plot_sensitivity(summary)  # Visualize how many eligible episodes clear break-even.
plt.show()

# %% 3b. Compare fixed-size rankings
print("Fixed-size comparison: probability, raw value, and recalibrated value")
display(comparison.round(2))

# %% 4. Save the handoff to Notebook 06
write_outputs(project, scored, summary, comparison, protocol, manifests)  # Save candidate rows, diagnostics and provenance.
print("Saved candidate and manifest files in data/processed/; saved two summary tables in reports/.")
