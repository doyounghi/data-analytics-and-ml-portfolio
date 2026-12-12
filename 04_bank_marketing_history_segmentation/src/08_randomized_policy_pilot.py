# %% [markdown]
# # 08 | Test the outreach policy in a simulated pilot
#
# **Given:** Eligible development episodes, pre-call raw scores, synthetic economics and the base operating limits.
# **Use:** Matched-batch randomization, binary optimization, a synthetic outcome generator, and paired intention-to-treat analysis.
# **To:** Show how to test MILP against value-greedy when both policies have the same capacity.
#
# Notebook 07 compares lists using a modeled value score. This notebook asks what an experiment would measure. The data do not contain actual outcomes for an uncalled counterfactual. No UCI outcome labels or reserved final 20% rows are used here.

# %% [markdown]
# ## Setup | Verify the inputs and define the experiment

# %%
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.stats import t

PROJECT = "04_bank_marketing_history_segmentation"
PROTOCOL = "reports/01_split_protocol.json"
MANIFEST = "reports/07_policy_manifest.json"
BENCHMARK = "reports/07_policy_benchmark.csv"
CANDIDATES = "data/processed/05_contact_value_candidates.csv"
LIMITS = "data/processed/03_synthetic_operating_limits.csv"
KEY = "source_row"
SCORE = "pooled_history_raw"
VALUE = "expected_net_proxy_raw_eur"
COST = "synthetic_call_cost_eur"
CONTRIBUTION = "synthetic_value_if_subscribed_eur"
ELIGIBLE = "synthetic_eligible"
RESOURCES = ["staff_tenths", "cash_cents", "contacts"]
ARMS = ("value_greedy", "milp")
PAIRS_PER_BLOCK = 6
ASSIGNMENT_SEED = 20261209
OUTCOME_SEED = 20261210
TOL = 1e-6


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def project_root():
    for parent in (Path.cwd(), *Path.cwd().parents):
        for candidate in (parent, parent / PROJECT):
            if (candidate / PROTOCOL).is_file():
                return candidate
    raise FileNotFoundError("Open the Bank Marketing project folder.")


def units(numbers, scale):
    scaled = np.asarray(numbers, dtype=float) * scale
    rounded = np.rint(scaled)
    if not np.isfinite(scaled).all() or (scaled < 0).any() or not np.allclose(scaled, rounded, atol=1e-8, rtol=0):
        raise ValueError("Invalid resource amount or unexpected precision.")
    return rounded.astype(np.int64)


def load_inputs(root):
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    protocol = json.loads((root / PROTOCOL).read_text(encoding="utf-8"))
    if manifest["evaluation_probability"] != SCORE:
        raise ValueError("Expected Notebook 07's raw score basis.")
    pins = {
        CANDIDATES: manifest["inputs"][CANDIDATES],
        LIMITS: manifest["inputs"][LIMITS],
        BENCHMARK: manifest["outputs"][BENCHMARK]["sha256"],
    }
    for filename, expected in pins.items():
        if digest(root / filename) != expected:
            raise ValueError(f"{filename} differs from the Notebook 07 handoff.")
    candidates = pd.read_csv(root / CANDIDATES, float_precision="round_trip")
    base = pd.read_csv(root / LIMITS).query("scenario == 'base'").set_index("block")
    start, end = protocol["train_end_exclusive"], protocol["validation_end_exclusive"]
    edges = [start + ((end - start) * i + 2) // 4 for i in range(5)]
    for left, right in zip(edges[1:-1], edges[2:]):
        block = f"{left / protocol['rows']:.0%} to {right / protocol['rows']:.0%}"
        observed = candidates.loc[candidates["block"].eq(block), KEY].sort_values()
        if not np.array_equal(observed.to_numpy(), np.arange(left, right)):
            raise ValueError(f"Invalid development keys for {block}.")
    if candidates[KEY].duplicated().any() or len(candidates) != end - edges[1] or set(base.index) != set(candidates["block"]) or not base.index.is_unique:
        raise ValueError("Unexpected development rows or base operating limits.")
    if not pd.api.types.is_bool_dtype(candidates[ELIGIBLE]) or not candidates[SCORE].between(0, 1).all():
        raise ValueError("Expected complete synthetic eligibility and probabilities.")
    if not np.isfinite(candidates[[VALUE, COST, CONTRIBUTION]]).all().all() or not np.allclose(
        candidates[VALUE], candidates[SCORE] * candidates[CONTRIBUTION] - candidates[COST], atol=TOL, rtol=0
    ):
        raise ValueError("The value proxy does not reconcile.")
    candidates["staff_tenths"] = units(candidates["synthetic_call_minutes"], 10)
    candidates["cash_cents"] = units(candidates[COST], 100)
    candidates["contacts"] = 1
    base["staff_tenths"] = units(base["synthetic_staff_minutes"], 10)
    base["cash_cents"] = units(base["synthetic_cash_budget_eur"], 100)
    base["contacts"] = units(base["synthetic_contact_cap"], 1)
    return candidates, base[RESOURCES], pins


def assign_batches(candidates, base):
    """Build two matched batches per pair before randomly labeling the policies."""
    rng = np.random.default_rng(ASSIGNMENT_SEED)
    assigned, budget_rows, reserved = [], [], []
    for block, pool in candidates.loc[candidates[ELIGIBLE]].groupby("block", sort=True):
        pool = pool.sort_values([SCORE, KEY])
        if len(pool) % 2:
            # Reserve one row before assignment by source key, not by the outcome.
            reserve_key = int(pool[KEY].max())
            reserved.append(reserve_key)
            pool = pool.loc[pool[KEY].ne(reserve_key)]
        adjacent = pool[KEY].to_numpy().reshape(-1, 2)
        capacity = base.loc[block].to_numpy(dtype=np.int64) // (2 * PAIRS_PER_BLOCK)
        for num in range(PAIRS_PER_BLOCK):
            matched = adjacent[num::PAIRS_PER_BLOCK]
            pair = f"{block} / {num + 1}"
            assignment = rng.permutation(ARMS)
            for side, arm in enumerate(assignment):
                rows = pool.set_index(KEY).loc[matched[:, side]].reset_index()
                batch = f"{pair} / batch {side + 1}"
                assigned.append(rows.assign(pair=pair, batch=batch, arm=arm))
                budget_rows.append({"block": block, "pair": pair, "batch": batch, "arm": arm,
                                    **dict(zip(RESOURCES, capacity.tolist()))})
    roster = pd.concat(assigned, ignore_index=True)
    budgets = pd.DataFrame(budget_rows)
    eligible_ids = set(candidates.loc[candidates[ELIGIBLE], KEY])
    assert len(reserved) == len(set(reserved)) and set(roster[KEY]).isdisjoint(reserved)
    assert roster[KEY].is_unique and set(roster[KEY]).union(reserved) == eligible_ids
    counts = roster.groupby(["pair", "arm"]).size().unstack()
    assert len(counts) == len(base) * PAIRS_PER_BLOCK and counts[ARMS[0]].eq(counts[ARMS[1]]).all()
    assert (budgets.groupby("block")[RESOURCES].sum().sort_index() <= base.sort_index()).all().all()
    return roster, budgets, reserved

# %% [markdown]
# ### Policy, outcome and analysis helpers

# %%
def choose_calls(batch, capacity, arm):
    """Use the same allocation rules as Notebook 07, within this assigned batch."""
    pool = batch.loc[batch[VALUE].gt(0)]
    if pool.empty:
        return []
    if arm == ARMS[0]:
        ranked = pool.sort_values([VALUE, KEY], ascending=[False, True])
        remaining = capacity.copy()
        selected = []
        for key, *needed in ranked[[KEY, *RESOURCES]].itertuples(index=False, name=None):
            used = np.asarray(needed, dtype=np.int64)
            if (used <= remaining).all():
                selected.append(key)
                remaining -= used
        return selected
    if arm != ARMS[1]:
        raise ValueError(f"Unknown arm: {arm}")
    pool = pool.sort_values(KEY)
    values = pool[VALUE].to_numpy()
    solver = milp(
        c=-values, integrality=np.ones(len(pool), dtype=int), bounds=Bounds(0, 1),
        constraints=LinearConstraint(pool[RESOURCES].to_numpy(dtype=np.int64).T, 0, capacity),
        options={"mip_rel_gap": 0.0, "time_limit": 30.0},
    )
    if solver.status != 0 or solver.x is None:
        raise RuntimeError(f"Optimal pilot solve not certified: {solver.message}")
    decisions = np.rint(solver.x)
    if not np.allclose(decisions, solver.x, rtol=0, atol=TOL) or not np.isin(decisions, [0, 1]).all():
        raise ValueError("The pilot solver did not return binary decisions.")
    select = decisions.astype(bool)
    if not np.isclose(values[select].sum(), -solver.mip_dual_bound, rtol=0, atol=TOL):
        raise ValueError("The pilot objective does not reconcile to its bound.")
    return pool.loc[select, KEY].tolist()


def allocate(roster, budgets):
    selections, usage = [], []
    for case in budgets.itertuples(index=False):
        batch = roster.loc[roster["batch"].eq(case.batch)]
        capacity = np.array([case.staff_tenths, case.cash_cents, case.contacts])
        keys = choose_calls(batch, capacity, case.arm)  # Select only from this assigned batch.
        rows = batch.loc[batch[KEY].isin(keys)]
        used = rows[RESOURCES].sum().to_numpy(dtype=np.int64)
        if len(keys) != len(rows) or not rows[ELIGIBLE].all() or (used > capacity).any():
            raise ValueError(f"Invalid outreach list in {case.batch}.")
        selections.extend(keys)
        usage.append({
            "block": case.block, "pair": case.pair, "batch": case.batch, "arm": case.arm,
            "assigned": len(batch), "mean_pre_call_score": float(batch[SCORE].mean()),
            "calls": len(rows), "cash_eur": used[1] / 100,
            "minutes_used": used[0] / 10, "calls_cap": capacity[2],
            "cash_cap_eur": capacity[1] / 100, "minutes_cap": capacity[0] / 10,
            "screening_value_eur": float(rows[VALUE].sum()),
        })
    assert len(selections) == len(set(selections))
    result = roster.sort_values(KEY).assign(called=lambda d: d[KEY].isin(selections))
    return result, pd.DataFrame(usage)


def simulate_outcomes(assigned, uplift_multiplier):
    """Simulate a possible outcome path, independently of policy assignment."""
    d = assigned.copy()
    rng = np.random.default_rng(OUTCOME_SEED)
    chance_without_call = 0.60 * d[SCORE].to_numpy()
    hypothetical_uplift = uplift_multiplier * (0.015 + 0.25 * d[SCORE].to_numpy())
    chance_with_call = np.minimum(1.0, chance_without_call + hypothetical_uplift)
    chance = np.where(d["called"], chance_with_call, chance_without_call)
    raw_draws = rng.random(len(d))  # Same draw by source row in both sensitivity worlds.
    d["synthetic_probability"] = chance
    d["subscribed"] = (raw_draws < chance).astype(int)
    d["call_spend_eur"] = np.where(d["called"], d[COST], 0.0)
    d["net_eur"] = d["subscribed"] * d[CONTRIBUTION] - d["call_spend_eur"]
    d["oracle_expected_net_eur"] = chance * d[CONTRIBUTION] - d["call_spend_eur"]
    return d


def pair_differences(outcomes, metric):
    """Difference between assigned-batch means, one difference per matched pair."""
    if not outcomes[KEY].is_unique:
        raise ValueError("Expected one row per assigned episode; aggregate events before joining.")
    if outcomes[metric].isna().any():
        raise ValueError("Missing outcome rows cannot be dropped silently.")
    means = outcomes.groupby(["pair", "arm"])[metric].mean().unstack()
    if set(means) != set(ARMS) or means.isna().any().any():
        raise ValueError("Both policies must be represented within each matched pair.")
    return means["milp"] - means["value_greedy"]


def paired_estimate(outcomes, metric):
    differences = pair_differences(outcomes, metric)  # Equivalent to pair-fixed-effect regression on batch means.
    n = len(differences)
    if n < 2:
        raise ValueError("Paired inference needs more than one pair.")
    effect = float(differences.mean())
    se = differences.std(ddof=1) / np.sqrt(n)
    half_width = t.ppf(0.975, df=n - 1) * se  # Paired t interval, approximate with 18 pairs.
    signed_sums = np.array([0.0])
    for increment in differences:
        signed_sums = np.concatenate((signed_sums + increment, signed_sums - increment))
    p_exact = float(np.mean(np.abs(signed_sums / n) >= abs(effect) - 1e-12))
    return dict(metric=metric, paired_batches=n, estimate=effect, ci95_low=effect - half_width,
                ci95_high=effect + half_width, sharp_null_p_value=p_exact)


def arm_summary(outcomes):
    totals = outcomes.groupby("arm", sort=False).agg(
        assigned=(KEY, "size"), called=("called", "sum"), subscriptions=("subscribed", "sum"),
        subscription_rate=("subscribed", "mean"), net_eur=("net_eur", "sum"),
        net_eur_per_assigned=("net_eur", "mean"), spend_eur=("call_spend_eur", "sum"),
    )
    return totals.reindex(ARMS).reset_index()


def verify_itt_fixture():
    fixture = pd.DataFrame({
        KEY: [1, 2, 3, 4], "pair": ["example"] * 4,
        "arm": ["value_greedy", "value_greedy", "milp", "milp"],
        "called": [True, False, True, True], "subscribed": [1, 0, 1, 0],
        "net_eur": [10, 0, 10, -2], "call_spend_eur": [2, 0, 2, 2],
    })
    counts = arm_summary(fixture)  # A called-only denominator would return 100% versus 50%.
    assert counts["assigned"].tolist() == [2, 2] and counts["subscription_rate"].tolist() == [0.5, 0.5]
    assert pair_differences(fixture, "subscribed").iloc[0] == 0
    assert pair_differences(fixture, "net_eur").iloc[0] == -1
    try:
        pair_differences(pd.concat([fixture, fixture.iloc[:1]]), "subscribed")
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicated episodes must fail the ITT audit.")


def save_outputs(root, assignments, audit, summary, estimates, sensitivity, reserved, pins):
    columns = [KEY, "block", "pair", "batch", "arm", "called", "synthetic_probability", "subscribed",
               "call_spend_eur", "net_eur", "oracle_expected_net_eur"]
    outputs = {
        "data/processed/08_simulated_assignments.csv": assignments[columns],
        "reports/08_batch_capacity_audit.csv": audit,
        "reports/08_arm_summary.csv": summary,
        "reports/08_policy_itt.csv": estimates,
        "reports/08_uplift_sensitivity.csv": sensitivity,
    }
    hashes = {}
    for path, frame in outputs.items():
        frame.to_csv(root / path, index=False, lineterminator="\n")
        hashes[path] = {"rows": len(frame), "sha256": digest(root / path)}
    metadata = {
        "scope": "simulated outcomes on the 65%-80% development episodes only",
        "primary_metric": "equal-pair mean difference in synthetic net EUR per assigned episode",
        "assignment_seed": ASSIGNMENT_SEED, "outcome_seed": OUTCOME_SEED,
        "pairs_per_time_block": PAIRS_PER_BLOCK, "source_rows_reserved_prior_to_assignment": reserved,
        "response_generator": {"p_without_call": "0.6 * raw_score", "uplift_if_called": "min(1-p_without_call, multiplier*(0.015+0.25*raw_score))"},
        "input_sha256": {**pins, MANIFEST: digest(root / MANIFEST), PROTOCOL: digest(root / PROTOCOL)},
        "outputs": hashes,
    }
    (root / "reports/08_policy_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

# %% [markdown]
# ## 1. Assign policies before outreach
#
# Within each of the three time blocks, match adjacent eligible episodes on the raw pre-call score, then spread those matched episodes across six pairs of batches. Randomly assign one complete batch in each pair to MILP and the other to value-greedy. If a block has an odd eligible count, reserve one episode before assignment. Every assigned episode stays in the analysis.
#
# Divide each block's base resources across its twelve batches equally, rounding down to whole slots, cents and tenths of a minute. No transfers between batches. This is a **split-capacity pilot**, not another full-capacity comparison: rounding and smaller batches can change the size of the solver's advantage. We randomize batches because selected calls within the same batch compete for resources.

# %%
verify_itt_fixture()  # Catch denominator errors and duplicate episode rows before simulating.
root = project_root()  # Find the canonical project location.
candidates, budget, pins = load_inputs(root)  # Verify source split, handoff hashes and raw value.
roster, batches, reserved = assign_batches(candidates, budget)  # Freeze matched batches and draw each policy label.
# Summarize pre-call covariates across all assigned episodes, before selecting calls.
pre_call_balance = (
    roster.groupby("arm")[[SCORE, CONTRIBUTION, VALUE]]
    .mean()
    .rename(columns={
        SCORE: "mean_pre_call_score",
        CONTRIBUTION: "mean_contribution_eur",
        VALUE: "mean_value_proxy_eur",
    })
    .reindex(ARMS)
)
display(pre_call_balance.round(5))

# %% [markdown]
# The balance table is descriptive and episode-weighted. The second batch receives the higher or tied score from each adjacent match; policy labels are randomized within each pair, so neither policy is systematically assigned that side.

# %%
assigned, capacity_audit = allocate(roster, batches)  # Rebuild call lists within assigned batches, not from Notebook 07 rosters.
block_arm_usage = capacity_audit.groupby(["block", "arm"], sort=False)[
    ["assigned", "calls", "calls_cap", "minutes_used", "minutes_cap", "cash_eur", "cash_cap_eur"]
].sum()
display(block_arm_usage.round(2))

# %% [markdown]
# ## 2. Simulate outcomes for everyone assigned
#
# For illustration, the no-call subscription probability is 60% of the raw score. A called episode gets an additional 1.5 percentage points plus a quarter of its raw score, capped at a total probability of 100%. These inputs are assumptions, not estimates. Either arm can have uncalled subscribers; call cost applies to every attempted call. Synthetic net contribution is subscription contribution minus attempt cost.
#
# The arm table is descriptive and episode-weighted. The next table estimates the policy contrast with equal weight per matched pair.

# %%
outcomes = simulate_outcomes(assigned, uplift_multiplier=1.0)  # Apply the hypothetical response model to all assigned episodes.
assert len(outcomes) == len(roster) and outcomes[KEY].is_unique
summary = arm_summary(outcomes)  # Keep uncalled episodes in both arm denominators.
display(summary.round(4))

# %% [markdown]
# ## 3. Estimate the policy effect using matched pairs
#
# **Primary:** Difference in synthetic net euros per assigned episode. **Secondary:** Difference in subscription probability. Subtract the two assigned-batch means within each pair and average the 18 pair differences equally; this is equivalent to a batch-mean regression with pair fixed effects. It is an intention-to-treat estimate for the policy offered to the batch. Do not compare called customers alone.
#
# The paired t interval is approximate. The exact sign-flip p-value tests the sharp no-policy-effect null by enumerating both possible assignments in each pair. Neither statistic validates the response generator or forecasts a real pilot result.

# %%
effects = pd.DataFrame([paired_estimate(outcomes, name) for name in ("net_eur", "subscribed")])  # Use pairs, not episode rows, as independent units.
readable = effects.copy()
rate = readable["metric"].eq("subscribed")
readable.loc[rate, ["estimate", "ci95_low", "ci95_high"]] *= 100
readable["metric"] = ["Net EUR per assigned episode", "Subscription rate (percentage points)"]
display(readable.round(4))

# %% [markdown]
# **Readout.** The simulated MILP-minus-greedy contrast was €+0.71 per assigned episode (paired 95% interval €-1.85 to €+3.27). Treat it as one draw under the stated assumptions, not a forecast or a recommendation to roll out.

# %% [markdown]
# ### Check whether a few pairs drive the result

# %%
by_pair = pair_differences(outcomes, "net_eur")  # Keep each pair visible, not just the average.
figure, ax = plt.subplots(figsize=(9, 4.3), constrained_layout=True)
ax.scatter(by_pair.values, range(len(by_pair)), color="#36797b")
ax.axvline(0, color="#7c838b", linewidth=1)
ax.axvline(by_pair.mean(), color="#ad602a", linestyle="--", label="Equal-pair average")
ax.set_yticks(range(len(by_pair)), labels=by_pair.index, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("MILP minus value-greedy (synthetic EUR per assigned episode)")
ax.legend(loc="best")
plt.show()
plt.close(figure)

# %% [markdown]
# ## 4. Separate the simulated draw from the assumed mechanism
#
# Hold assignments, calls, and random outcome draws fixed. Recalculate the contrast under zero, half and full assumed response uplift. The oracle column uses the probabilities from the generator, so it shows the expected contrast for these particular assigned batches if the specified assumptions were true. The simulated draw adds outcome noise. With zero uplift the policies cannot change subscriptions by calling; finite-sample assignment differences and different call spending can still produce a contrast.
#
# A real pilot needs fresh cohorts, a capacity plan, prespecified minimum meaningful effect and power based on independent batches, reliable cost and outcome feeds, and safeguards against cross-batch interference. To estimate the incremental effect of making calls, add a randomized no-call arm. This two-arm design compares policies, not calling versus not calling.

# %%
rows = []
for multiplier in (0.0, 0.5, 1.0):
    current = simulate_outcomes(assigned, uplift_multiplier=multiplier)  # Revalue the same pilot under another response assumption.
    rows.append({
        "uplift_multiplier": multiplier,
        "simulated_net_eur_itt": pair_differences(current, "net_eur").mean(),
        "oracle_net_eur_itt": pair_differences(current, "oracle_expected_net_eur").mean(),
        "simulated_subscriptions_itt_pp": 100 * pair_differences(current, "subscribed").mean(),
    })
sensitivity = pd.DataFrame(rows)
display(sensitivity.round(4))

# %% [markdown]
# **Readout.** At zero uplift, calls cannot change subscription outcomes. The oracle still shows +EUR 0.1221 per assigned episode: for this random assignment, the MILP batches start with +EUR 0.1350 more expected organic contribution and spend EUR 0.0129 more on calls (both contrasts weight pairs equally). Matching balances raw scores closely, but does not match on conditional contribution or on the product of the score and contribution.
#
# From zero to full uplift, the oracle rises by EUR 0.0682 per assigned episode. Call lists and costs are fixed, so the spend difference is already in both oracle levels; do not subtract it again. The simulated estimate falls from +EUR 0.97 to +EUR 0.71 because the same random draws produce 12 additional subscriptions for value-greedy versus 11 for MILP, with different contribution amounts. No arm loses subscribers as assumed uplift rises; the difference between arms can still shrink in one draw.
#
# Only 408 of 5,644 assigned episodes are called (7.2%), and the full-uplift 95% interval has a EUR 2.56 half-width, much wider than the modeled uplift contrast. Before a real pilot, choose a minimum worthwhile gain and power the experiment using the number and variability of independent batch pairs. Consider matching on predicted organic contribution or adjusting for a prespecified pre-treatment measure that predicts net contribution. Neither adjustment changes what this simulation can establish.

# %% [markdown]
# ## 5. Reproduce the pilot
#
# The assignment file has one row per assigned episode and includes uncalled rows. The four tables under reports record resource use, arm totals, paired ITT estimates, and outcome assumptions. The manifest pins the inputs, seeds and outputs. All outcomes and contribution values in this stage are synthetic.

# %%
save_outputs(root, outcomes, capacity_audit, summary, effects, sensitivity, reserved, pins)  # Export audited results with their provenance.
reserved_count = len(reserved)
reserved_label = "row" if reserved_count == 1 else "rows"
print(
    f"Saved {len(outcomes):,} assigned episodes across {len(batches)} batches "
    f"and {len(batches) // 2} matched pairs; {reserved_count} eligible "
    f"{reserved_label} reserved before assignment."
)
