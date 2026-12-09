# %% [markdown]
# # 03 · Synthetic campaign economics and operating inputs
#
# **Decision this supports:** What information would a bank need to turn a subscription ranking into an outreach plan?
#
# - **Given:** Notebook 01’s source fingerprint and split rules, Notebook 02’s three evaluation windows, and explicit assumptions about deposits, calls, consent and staffing.
# - **Use:** A seeded synthetic data generator and operating scenarios. No predictive model is fitted here.
# - **To:** Create a reproducible input table for scoring and optimization without pretending UCI contains actual economics or operational records.
#
# The only UCI-derived field exported is the **zero-based source row position**, with block labels derived from the saved split. It is not a customer ID. No UCI predictors, outcomes, call durations, or model scores enter the generator. Only the three evaluation blocks in 65%–80% are included. The final 20% is not scored or exported.

# %%
import json
from hashlib import sha256
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

PROJECT_FOLDER = "04_bank_marketing_history_segmentation"
PROTOCOL_FILE = Path("reports/01_split_protocol.json")
CSV_PATH = None  # Set only if the original bank-full.csv has moved.
SEED = 2026
EXPORT_INPUTS = True

# All of these settings are illustrative, not estimated from UCI.
ASSUMPTIONS = {
    "deposit_principal_eur": {"left": 2_000, "mode": 6_000, "right": 18_000},
    "annual_margin_rate": {"left": .008, "mode": .018, "right": .032},
    "term_months": 12,
    "servicing_cost_on_subscription_eur": 12.0,
    "planned_call_minutes": {"left": 2, "mode": 4, "right": 9},
    "fixed_cost_per_attempt_eur": 1.25,
    "cost_per_agent_minute_eur": .45,
    "permission_probability": .88,
    "reachable_number_probability": .94,
}
OPERATING_CASES = [
    {"scenario": "tight", "agents": 2, "minutes_per_agent": 100, "cash_budget_eur": 230, "call_cap_share": .05},
    {"scenario": "base", "agents": 4, "minutes_per_agent": 150, "cash_budget_eur": 450, "call_cap_share": .10},
    {"scenario": "expanded", "agents": 6, "minutes_per_agent": 240, "cash_budget_eur": 820, "call_cap_share": .065},
]

# %%
def load_protocol():
    """Locate and confirm the exact source version used by Notebook 01."""
    cwd = Path.cwd()
    for folder in (cwd, *cwd.parents):
        for project in (folder, folder / PROJECT_FOLDER):
            path = project / PROTOCOL_FILE
            if not path.is_file():
                continue
            protocol = json.loads(path.read_text(encoding="utf-8"))
            source = Path(CSV_PATH).expanduser() if CSV_PATH else project / protocol["source_file"]
            if not source.is_file():
                raise FileNotFoundError(f"{source} not found. Set CSV_PATH if it moved.")
            # Check the file bytes; do not load any observed outcomes or features.
            if sha256(source.read_bytes()).hexdigest() != protocol["source_sha256"]:
                raise ValueError("Source CSV does not match Notebook 01's fingerprint.")
            return project, protocol
    raise FileNotFoundError("Run Notebook 01 to create the split protocol, then rerun Notebook 03.")


def build_row_keys(protocol):
    """Recreate Notebook 02's three evaluation blocks without loading labels."""
    dev_start = protocol["train_end_exclusive"]
    dev_end = protocol["validation_end_exclusive"]
    n_rows = protocol["rows"]
    if not 0 < dev_start < dev_end < n_rows or dev_end - dev_start < 4:
        raise ValueError("Split protocol has invalid or insufficient development rows.")
    # Notebook 02 splits validation into four equal parts, rounding half rows up.
    # Its first quarter calibrates the first model; only the last three are evaluated.
    validation_rows = dev_end - dev_start
    quarter_offsets = [(validation_rows * quarter + 2) // 4 for quarter in range(5)]
    edges = [dev_start + offset for offset in quarter_offsets]
    blocks = []
    for start, end in zip(edges[1:-1], edges[2:]):
        label = f"{start / n_rows:.0%} to {end / n_rows:.0%}"
        blocks.append(pd.DataFrame({"source_row": np.arange(start, end), "block": label}))
    return pd.concat(blocks, ignore_index=True)


def generate_inputs(keys, assumptions, seed):
    """Add fictional economics and outreach flags, independent of source attributes."""
    rng = np.random.default_rng(seed)
    rows = keys.copy()
    n = len(rows)
    rows["synthetic_principal_eur"] = rng.triangular(**assumptions["deposit_principal_eur"], size=n).round(2)
    rows["synthetic_annual_margin_rate"] = rng.triangular(**assumptions["annual_margin_rate"], size=n).round(6)
    years = assumptions["term_months"] / 12
    margin = rows["synthetic_principal_eur"] * rows["synthetic_annual_margin_rate"] * years
    rows["synthetic_value_if_subscribed_eur"] = (margin - assumptions["servicing_cost_on_subscription_eur"]).round(2)

    rows["synthetic_call_minutes"] = rng.triangular(**assumptions["planned_call_minutes"], size=n).round(1)
    minute_cost = assumptions["cost_per_agent_minute_eur"] * rows["synthetic_call_minutes"]
    rows["synthetic_call_cost_eur"] = (assumptions["fixed_cost_per_attempt_eur"] + minute_cost).round(2)
    rows["synthetic_permission"] = rng.random(n) < assumptions["permission_probability"]
    rows["synthetic_reachable_number"] = rng.random(n) < assumptions["reachable_number_probability"]
    # A row is eligible only when both simulated gates are satisfied.
    rows["synthetic_eligible"] = rows["synthetic_permission"] & rows["synthetic_reachable_number"]
    return rows


def build_limits(keys, cases):
    """Return one independent budget and staffing limit per block and scenario."""
    cohort_sizes = keys.groupby("block", sort=False).size()
    limits = []
    for block, n in cohort_sizes.items():
        for case in cases:
            limits.append({
                "block": block,
                "scenario": case["scenario"],
                "synthetic_agents": case["agents"],
                "synthetic_minutes_per_agent": case["minutes_per_agent"],
                "synthetic_staff_minutes": case["agents"] * case["minutes_per_agent"],
                "synthetic_cash_budget_eur": case["cash_budget_eur"],
                "synthetic_contact_cap": int(np.ceil(n * case["call_cap_share"])),
                "candidate_rows": n,
            })
    return pd.DataFrame(limits)


def capacity_check(rows, limits):
    """Measure single-limit capacity on actual synthetic eligible rows, ignoring value."""
    checks = []
    for case in limits.itertuples(index=False):
        eligible = rows.loc[rows["block"].eq(case.block) & rows["synthetic_eligible"]]
        # Sum exact cents and tenths to avoid floating-point noise at a limit.
        cents = np.sort(eligible["synthetic_call_cost_eur"].mul(100).round().astype(int))
        tenths = np.sort(eligible["synthetic_call_minutes"].mul(10).round().astype(int))
        cash_only = int(np.count_nonzero(cents.cumsum() <= case.synthetic_cash_budget_eur * 100))
        staff_only = int(np.count_nonzero(tenths.cumsum() <= case.synthetic_staff_minutes * 10))
        cap = case.synthetic_contact_cap
        checks.append({
            "block": case.block, "scenario": case.scenario, "contact_cap": cap,
            "max_calls_cash_only": cash_only, "max_calls_staff_only": staff_only,
            "cap_reachable_under_cash_and_staff": cap <= min(cash_only, staff_only),
        })
    return pd.DataFrame(checks)


def verify_inputs(rows, limits, keys, protocol, assumptions, cases):
    """Fail if keys, economics, eligibility or capacity are internally inconsistent."""
    pd.testing.assert_frame_equal(rows[["source_row", "block"]], keys)
    assert rows["source_row"].is_unique and not rows.isna().any().any()
    assert rows["source_row"].min() >= protocol["train_end_exclusive"]
    assert rows["source_row"].max() < protocol["validation_end_exclusive"]
    assert all(col.startswith("synthetic_") for col in rows.columns if col not in keys.columns)
    for col, assumption in [
        ("synthetic_principal_eur", "deposit_principal_eur"),
        ("synthetic_annual_margin_rate", "annual_margin_rate"),
        ("synthetic_call_minutes", "planned_call_minutes"),
    ]:
        bounds = assumptions[assumption]
        assert rows[col].between(bounds["left"], bounds["right"]).all(), col
    expected_value = (
        rows["synthetic_principal_eur"] * rows["synthetic_annual_margin_rate"]
        * (assumptions["term_months"] / 12) - assumptions["servicing_cost_on_subscription_eur"]
    ).round(2)
    expected_cost = (
        assumptions["fixed_cost_per_attempt_eur"]
        + assumptions["cost_per_agent_minute_eur"] * rows["synthetic_call_minutes"]
    ).round(2)
    np.testing.assert_allclose(rows["synthetic_value_if_subscribed_eur"], expected_value)
    np.testing.assert_allclose(rows["synthetic_call_cost_eur"], expected_cost)
    assert rows["synthetic_call_cost_eur"].gt(0).all()
    eligible = rows["synthetic_permission"] & rows["synthetic_reachable_number"]
    assert rows["synthetic_eligible"].equals(eligible)
    assert len(limits) == keys["block"].nunique() * len(cases)
    assert not limits.duplicated(["block", "scenario"]).any()
    assert limits["synthetic_contact_cap"].between(1, limits["candidate_rows"]).all()
    assert limits["synthetic_cash_budget_eur"].gt(0).all()
    assert (limits["synthetic_staff_minutes"] ==
            limits["synthetic_agents"] * limits["synthetic_minutes_per_agent"]).all()


def write_handoff(project, protocol, rows, limits, assumptions, cases, seed):
    """Save two joinable tables plus a manifest identifying their provenance."""
    output = project / "data" / "processed"
    output.mkdir(parents=True, exist_ok=True)
    inputs_file = output / "03_synthetic_campaign_inputs.csv"
    limits_file = output / "03_synthetic_operating_limits.csv"
    manifest_file = output / "03_synthetic_manifest.json"
    rows.to_csv(inputs_file, index=False)
    limits.to_csv(limits_file, index=False)
    manifest = {
        "schema_version": 1,
        "scenario_revision": "distinct capacity bottlenecks",
        "scope": "development only; 03 is not a model or causal evaluation",
        "seed": seed,
        "source_protocol": protocol,
        "row_key": "source_row: zero-based row position in fingerprinted CSV; not a customer ID",
        "derived_fields": ["source_row", "block", "candidate_rows"],
        "synthetic_fields": sorted(col for col in (*rows.columns, *limits.columns)
                                   if col.startswith("synthetic_")),
        "scenario": "fictional configuration identifier; same candidate rows across scenarios",
        "currency": "illustrative EUR",
        "assumptions": assumptions,
        "operating_cases": cases,
        "outputs": {
            path.name: {"sha256": sha256(path.read_bytes()).hexdigest(), "rows": count}
            for path, count in [(inputs_file, len(rows)), (limits_file, len(limits))]
        },
    }
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return output

# %% [markdown]
# ## 1. Generate the pre-call inputs
#
# **Deposit value is not the deposit balance.** The fictional value if someone subscribes is projected margin over the term, minus servicing cost. The customer’s principal is not bank revenue. The entire draw is synthetic, including the principal and margin.
#
# **Call cost and availability are also assumptions.** The call cost is incurred per attempt, even if nobody subscribes. Planned minutes are generated independently of the historical calls. Permission and a reachable number are separate, fictional gates; do not interpret them as real consent or legal clearance. No UCI attributes drive the economics or those eligibility decisions.

# %%
project, protocol = load_protocol()  # Verify the exact source and load the saved split.
keys = build_row_keys(protocol)  # Match the three evaluation blocks in Notebook 02.
inputs = generate_inputs(keys, ASSUMPTIONS, SEED)  # Attach seeded fictional economics and eligibility.

by_block = inputs.groupby("block", sort=False).agg(
    candidate_rows=("source_row", "size"),
    eligible_rows=("synthetic_eligible", "sum"),
    eligible_share=("synthetic_eligible", "mean"),
    median_value_if_subscribed_eur=("synthetic_value_if_subscribed_eur", "median"),
    median_call_cost_eur=("synthetic_call_cost_eur", "median"),
    median_call_minutes=("synthetic_call_minutes", "median"),
)
display(by_block.round(3))

# %% [markdown]
# ## 2. Check the synthetic distributions
#
# Use these plots to catch unrealistic inputs or coding mistakes, not to claim that the figures represent the bank. The left plot is **conditional value if a customer subscribes**, not expected profit from making a call. The right plot shows capacity inputs, not observed talk time.

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
axes[0].hist(inputs["synthetic_value_if_subscribed_eur"], bins=24, color="#196d75")
axes[0].set(xlabel="Conditional contribution (fictional EUR)", ylabel="Candidate rows")
axes[1].hist(inputs["synthetic_call_minutes"], bins=14, color="#ba6d30")
axes[1].set(xlabel="Planned minutes per attempt", ylabel="Candidate rows")
fig.tight_layout()
display(fig)
plt.close(fig)

# %% [markdown]
# ## 3. Set capacity for each scenario
#
# Tight, base and expanded all use the **same** candidate rows, cost estimates and eligibility flags. Only the limits change. Each evaluation block represents a separate planning exercise, so budgets are not shared across blocks.
#
# - **Tight: staff time.** 200 minutes, €230 and 113–114 calls. Even 100 two-minute calls fit under the cash budget; the contact cap is redundant here.
# - **Base: cash and staff time.** 600 minutes, €450 and 226–227 calls. Cash is more restrictive for short-call mixes; time is more restrictive for long-call mixes. The unrounded crossover is about 4.17 minutes per call. The contact cap is redundant here.
# - **Expanded: contact cap.** 1,440 minutes, €820 and 147 calls (6.5% rounded up). Even 147 nine-minute calls use only 1,323 minutes and €779.10. This case has more staff and cash, but also a separate contact ceiling.
#
# The capacity check counts how many of the cheapest or shortest eligible rows fit under each limit separately. Here cost is nondecreasing in planned duration, so the shortest list also minimizes cost and establishes whether the cap is feasible. None of these checks uses expected value. In 06, re-solve with each limit lifted to see which ones actually change value or the selected list.

# %%
limits = build_limits(keys, OPERATING_CASES)  # Turn staffing and budget assumptions into block-level limits.
verify_inputs(inputs, limits, keys, protocol, ASSUMPTIONS, OPERATING_CASES)  # Check bounds, keys and formulas.
display(limits.set_index(["block", "scenario"]))
diagnostics = capacity_check(inputs, limits)  # Check whether eligible calls can reach each cap.
print("Single-limit capacity on eligible rows (not an optimized call list)")
display(diagnostics.set_index(["block", "scenario"]))

if EXPORT_INPUTS:
    output_dir = write_handoff(  # Export the separate synthetic inputs, limits and provenance manifest.
        project, protocol, inputs, limits, ASSUMPTIONS, OPERATING_CASES, SEED
    )
    print("Saved three handoff files under data/processed/.")

# %% [markdown]
# ## Handoff to the next stages
#
# - **`03_synthetic_campaign_inputs.csv`**: one row per UCI source episode in the three development evaluation blocks. Join later predictions on **source row + block**, with a one-to-one check, only after confirming the same source fingerprint. The row key is not a person, so this exercise does not enforce one call per unique customer.
# - **`03_synthetic_operating_limits.csv`**: one row per **block + scenario**. Use one scenario at a time when comparing policies under equal constraints.
# - **`03_synthetic_manifest.json`**: seed, split, assumptions and output fingerprints. Generated files are separate from the original UCI data.
#
# The generator draws the same fictional economics for all three capacity scenarios, independently of UCI attributes. Linking principal to balance or accounting for foregone margin from an existing deposit would be separate sensitivity tests. Keep 05–07 on the same development blocks. The final 20% is reserved, not a prescriptive result.
#
# **Notebook 05** turns probability and value into a contact score. A response-based proxy is `p_response × conditional_value − call_cost`. That does **not** tell us the value caused by calling. Incremental value would require `(p_call − p_no_call) × conditional_value − call_cost`. UCI has no randomized no-call group; such probabilities must be hypothetical in this demo or estimated in a future experiment. **Notebook 06** applies the resource and eligibility constraints. This notebook does not rank or select anyone.
