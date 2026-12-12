# %% [markdown]
# # 07 | Compare outreach policies under the same limits
#
# **Given:** Notebook 05's pre-call candidate scores, Notebook 03's synthetic costs and limits, and Notebook 06's audited raw-score lists.
# **Use:** Seeded random packing, probability and value ranking, binary integer optimization, and a lower-contribution stress test.
# **To:** Decide when optimization beats a simpler rule, and distinguish a capacity stop from a break-even stop.
#
# The unit is a source contact episode, not a unique customer. The three development blocks span 65%–80% of the file. No observed outcomes, reserved rows, or Notebook 04 evidence are used. All modeled values are proxies, not actual or incremental profit.

# %%
from pathlib import Path
from hashlib import sha256
from itertools import combinations
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy.optimize import Bounds, LinearConstraint, milp

PROJECT = "04_bank_marketing_history_segmentation"
PROTOCOL = "reports/01_split_protocol.json"
MANIFEST = "data/processed/06_optimization_manifest.json"
CANDIDATES = "data/processed/05_contact_value_candidates.csv"
LIMITS = "data/processed/03_synthetic_operating_limits.csv"
LISTS = "data/processed/06_optimized_call_lists.csv"
AUDIT = "reports/06_resource_audit.csv"
KEY = "source_row"
P = "pooled_history_raw"
VALUE = "expected_net_proxy_raw_eur"
ELIGIBLE = "synthetic_eligible"
CONTRIBUTION = "synthetic_value_if_subscribed_eur"
COST = "synthetic_call_cost_eur"
RESOURCES = ["staff_tenths", "cash_cents", "contacts"]
SCENARIOS = ("tight", "base", "expanded")
POLICIES = ("random_pack", "probability_greedy", "value_greedy", "milp")
RANDOM_SEED = 20261209
RANDOM_DRAWS = 200
STRESS_FACTOR = 0.20
TOL = 1e-6


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def find_project():
    for parent in (Path.cwd(), *Path.cwd().parents):
        for root in (parent, parent / PROJECT):
            if (root / PROTOCOL).is_file():
                return root
    raise FileNotFoundError("Open the Bank Marketing project and run Notebook 06.")


def integer_units(values, factor):
    scaled = np.asarray(values, dtype=float) * factor
    if not np.isfinite(scaled).all() or (scaled < 0).any():
        raise ValueError("Capacity and resource inputs must be finite and nonnegative.")
    if not np.allclose(scaled, np.rint(scaled), atol=1e-8, rtol=0):
        raise ValueError("A resource does not match the documented input precision.")
    return np.rint(scaled).astype(np.int64)


def load_inputs(root):
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    protocol = json.loads((root / PROTOCOL).read_text(encoding="utf-8"))
    if manifest["source_protocol"] != protocol or manifest["reference_basis"] != "raw":
        raise ValueError("Notebook 06 source split or score basis does not match.")
    pins = {name: manifest["inputs"][name] for name in (CANDIDATES, LIMITS)}
    pins.update({name: manifest["outputs"][name]["sha256"] for name in (LISTS, AUDIT)})
    for name, expected in pins.items():
        if digest(root / name) != expected:
            raise ValueError(f"{name} changed; rerun the upstream notebook.")
    candidates, limits, lists, audit = [
        pd.read_csv(root / name, float_precision="round_trip") for name in (CANDIDATES, LIMITS, LISTS, AUDIT)
    ]
    start = protocol["train_end_exclusive"]
    end = protocol["validation_end_exclusive"]
    edges = [start + ((end - start) * i + 2) // 4 for i in range(5)]
    groups = {}
    for left, right in zip(edges[1:-1], edges[2:]):
        block = f"{left / protocol['rows']:.0%} to {right / protocol['rows']:.0%}"
        groups[block] = np.arange(left, right)
    if set(candidates["block"]) != groups.keys() or candidates[KEY].duplicated().any():
        raise ValueError("Expected unique source rows in exactly three development blocks.")
    for block, keys in groups.items():
        seen = candidates.loc[candidates["block"].eq(block), KEY].sort_values().to_numpy()
        if not np.array_equal(seen, keys):
            raise ValueError(f"Missing or unexpected source rows in {block}.")
    cases = [(block, scenario) for block in groups for scenario in SCENARIOS]
    if len(limits) != len(cases) or set(zip(limits["block"], limits["scenario"])) != set(cases):
        raise ValueError("Expected one capacity row per development block and scenario.")
    limits = limits.set_index(["block", "scenario"]).loc[cases].reset_index()
    for dest, source, factor in zip(RESOURCES, ["synthetic_staff_minutes", "synthetic_cash_budget_eur", "synthetic_contact_cap"], [10, 100, 1]):
        limits[dest] = integer_units(limits[source], factor)
    candidates["staff_tenths"] = integer_units(candidates["synthetic_call_minutes"], 10)
    candidates["cash_cents"] = integer_units(candidates[COST], 100)
    candidates["contacts"] = 1
    if not pd.api.types.is_bool_dtype(candidates[ELIGIBLE]) or not candidates[P].between(0, 1).all():
        raise ValueError("Invalid eligibility or raw response probability.")
    if not np.isfinite(candidates[[VALUE, CONTRIBUTION, COST]]).all().all() or not np.allclose(
        candidates[VALUE], candidates[P] * candidates[CONTRIBUTION] - candidates[COST], atol=1e-8, rtol=0
    ):
        raise ValueError("Raw net proxies do not reconcile to probabilities and unit economics.")
    lists = lists.loc[lists["optimized_for"].eq("raw")]
    audit = audit.loc[audit["basis"].eq("raw")].set_index(["block", "scenario"])
    if audit.index.has_duplicates or set(audit.index) != set(cases) or not audit["status"].eq(0).all() or not audit["gap"].eq(0).all():
        raise ValueError("Missing or uncertified Notebook 06 results.")
    if lists.duplicated(["block", "scenario", KEY]).any() or set(zip(lists["block"], lists["scenario"])) - set(cases):
        raise ValueError("Selection keys in Notebook 06 do not have the expected grain.")
    return candidates, limits, lists, audit, pins


def pack_in_order(ordered, capacity):
    """Skip an item that does not fit, then try lower-ranked items."""
    remaining = np.array(capacity, dtype=np.int64)
    taken = []
    resources = ordered[RESOURCES].to_numpy(dtype=np.int64)
    for position, needed in enumerate(resources):
        if remaining[2] == 0:
            break
        if (needed <= remaining).all():
            taken.append(position)
            remaining -= needed
    return ordered.iloc[taken]


def solve_positive(pool, capacity):
    """Optimize positive stress values only; fail if the solve is not certified."""
    positive = pool.loc[pool[VALUE].gt(0)].sort_values(KEY)
    if positive.empty:
        return positive
    values = positive[VALUE].to_numpy()
    matrix = positive[RESOURCES].to_numpy(dtype=np.int64).T
    result = milp(
        c=-values,
        integrality=np.ones(len(positive), dtype=int),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, -np.inf, capacity),
        options={"mip_rel_gap": 0.0, "time_limit": 30.0},
    )
    if result.status != 0 or result.x is None:
        raise RuntimeError(f"Stress optimizer did not certify an optimum: {result.message}")
    binary = np.rint(result.x)
    if not np.allclose(binary, result.x, atol=TOL, rtol=0) or not np.isin(binary, [0, 1]).all():
        raise ValueError("Stress optimizer returned nonbinary decisions.")
    chosen = positive.loc[binary.astype(bool)]
    if not np.isclose(chosen[VALUE].sum(), -result.mip_dual_bound, atol=TOL, rtol=0):
        raise ValueError("Stress objective does not reconcile to the solver's bound.")
    return chosen


def score(pool, keys, capacity):
    """Measure resources, modeled outcomes, and jointly addable calls on one score basis."""
    if len(keys) != len(set(keys)) or not set(keys).issubset(set(pool[KEY])):
        raise ValueError("A policy selected duplicate or ineligible episodes.")
    chosen = pool.loc[pool[KEY].isin(keys)].sort_values(KEY)
    slack = capacity - chosen[RESOURCES].sum().to_numpy(dtype=np.int64)
    if (slack < 0).any():
        raise ValueError("A policy exceeded a resource limit.")
    remaining = pool.loc[~pool[KEY].isin(keys)]
    can_fit = (remaining[RESOURCES].to_numpy() <= slack).all(axis=1)
    positive = remaining[VALUE].gt(TOL)
    negative = remaining[VALUE].lt(-TOL)
    expected = float(chosen[P].sum())
    return {
        "calls": len(chosen), "expected_subscriptions": expected,
        "net_proxy_eur": float(chosen[VALUE].sum()),
        "minutes_used": (capacity[0] - slack[0]) / 10,
        "cash_used_eur": (capacity[1] - slack[1]) / 100,
        "minutes_slack": slack[0] / 10, "cash_slack_eur": slack[1] / 100,
        "contacts_slack": int(slack[2]),
        "positive_remaining": int(positive.sum()),
        "positive_joint_fit": int((positive & can_fit).sum()),
        "negative_joint_fit": int((negative & can_fit).sum()),
        "near_zero_joint_fit": int((~positive & ~negative & can_fit).sum()),
        "negative_selected": int(chosen[VALUE].lt(-TOL).sum()),
    }


def baseline_policies(pool, capacity, milp_keys, rng):
    probability_order = pool.sort_values([P, KEY], ascending=[False, True])
    value_order = pool.loc[pool[VALUE].gt(0)].sort_values([VALUE, KEY], ascending=[False, True])
    probability = pack_in_order(probability_order, capacity)  # Follow probability rank with a skip rule.
    greedy = pack_in_order(value_order, capacity)  # Use the same positive-value screen as the solver.
    by_policy = {
        "probability_greedy": probability[KEY].tolist(),
        "value_greedy": greedy[KEY].tolist(),
        "milp": milp_keys,
    }
    random_scores = []
    for _ in range(RANDOM_DRAWS):
        shuffled = pool.iloc[rng.permutation(len(pool))]
        selected = pack_in_order(shuffled, capacity)  # Randomize order, not the set of feasible lists.
        random_scores.append(score(pool, selected[KEY].tolist(), capacity))
    return by_policy, pd.DataFrame(random_scores)


def stop_reason(metrics):
    if metrics["positive_joint_fit"]:
        return "positive call fits"
    if metrics["positive_remaining"]:
        return "capacity or whole-call fit"
    if metrics["negative_joint_fit"]:
        return "break-even cutoff"
    return "no positive remaining; no negative fits"


def verify_fixtures():
    def enumerate_best(pool, capacity):
        best = (0.0, ())
        for count in range(1, len(pool) + 1):
            for keys in combinations(pool[KEY], count):
                candidate = pool.loc[pool[KEY].isin(keys)]
                if (candidate[RESOURCES].sum().to_numpy() <= capacity).all():
                    best = max(best, (candidate[VALUE].sum(), keys))
        return best

    packing = pd.DataFrame({
        KEY: ["A", "B", "C"], RESOURCES[0]: [60, 45, 45], RESOURCES[1]: [600, 450, 450],
        RESOURCES[2]: 1, VALUE: [13.0, 6.0, 6.0], P: 0.10,
    })
    capacity = np.array([100, 1000, 3])
    assert enumerate_best(packing, capacity) == (13.0, ("A",))
    baseline = score(packing, ["A"], capacity)
    assert baseline["positive_remaining"] == 2 and baseline["positive_joint_fit"] == 0
    assert stop_reason(baseline) == "capacity or whole-call fit"
    for extra, expected in [([5, 0, 0], 13.0), ([0, 50, 0], 13.0), ([5, 50, 0], 19.0)]:
        assert enumerate_best(packing, capacity + extra)[0] == expected

    margins = pd.DataFrame({
        KEY: list("ABCD"), RESOURCES[0]: [60, 70, 40, 40], RESOURCES[1]: [300, 400, 190, 220],
        RESOURCES[2]: 1, P: [0.20, 0.10, 0.15, 0.08], CONTRIBUTION: [80, 120, 25, 25],
        COST: [3.0, 4.0, 1.90, 2.20],
    })
    capacity = np.array([180, 1000, 3])
    margins[VALUE] = margins[P] * margins[CONTRIBUTION] - margins[COST]
    assert enumerate_best(margins, capacity)[1] == ("A", "B", "C")
    margins[VALUE] = margins[P] * margins[CONTRIBUTION] * 0.5 - margins[COST]
    chosen = solve_positive(margins, capacity)  # Compare a real solver to the enumerated best set.
    assert chosen[KEY].tolist() == ["A", "B"]
    assert enumerate_best(margins, capacity) == (7.0, ("A", "B"))
    assert stop_reason(score(margins, ["A", "B"], capacity)) == "break-even cutoff"


def evaluate_baseline(candidates, limits, lists, audit):
    records, draws, rosters = [], [], {}
    for case_id, case in enumerate(limits.itertuples(index=False)):
        pool = candidates.loc[candidates["block"].eq(case.block) & candidates[ELIGIBLE]].sort_values(KEY)
        capacity = np.array([case.staff_tenths, case.cash_cents, case.contacts])
        key = (case.block, case.scenario)
        identity = {"block": case.block, "scenario": case.scenario}
        chosen = lists.loc[lists["block"].eq(case.block) & lists["scenario"].eq(case.scenario), KEY].tolist()
        raw_check = score(pool, chosen, capacity)  # Match the upstream certified selection to its audit row.
        record = audit.loc[key]
        if raw_check["calls"] != record["calls"] or not np.isclose(raw_check["net_proxy_eur"], record["selected_value_eur"], atol=TOL, rtol=0) or raw_check["positive_joint_fit"]:
            raise ValueError(f"Notebook 06 list does not reconcile in {key}.")
        rng = np.random.default_rng(np.random.SeedSequence([RANDOM_SEED, case_id]))
        policies, random_results = baseline_policies(pool, capacity, chosen, rng)  # Compare under identical limits.
        draws.append(random_results.assign(**identity, draw=np.arange(1, RANDOM_DRAWS + 1)))
        base_means = random_results.mean(numeric_only=True).to_dict()
        records.append({**identity, "policy": POLICIES[0], "shared_with_milp": np.nan, **base_means})
        for name, ids in policies.items():
            measures = score(pool, ids, capacity)
            if measures["net_proxy_eur"] > raw_check["net_proxy_eur"] + TOL:
                raise ValueError("A feasible comparator exceeds the upstream optimum.")
            rosters[(*key, name)] = ids
            records.append({**identity, "policy": name, "shared_with_milp": len(set(ids).intersection(chosen)), **measures})
    baseline = pd.DataFrame(records)
    random_trials = pd.concat(draws, ignore_index=True)
    return baseline, random_trials, rosters


def run_stress(candidates, limits, rosters):
    records = []
    for case in limits.itertuples(index=False):
        pool = candidates.loc[candidates["block"].eq(case.block) & candidates[ELIGIBLE]].copy()
        capacity = np.array([case.staff_tenths, case.cash_cents, case.contacts])
        key = (case.block, case.scenario)
        pool[VALUE] = pool[P] * pool[CONTRIBUTION] * STRESS_FACTOR - pool[COST]
        frozen = rosters[(*key, "milp")]
        adapted = solve_positive(pool, capacity)[KEY].tolist()  # Re-optimize under the lower contribution.
        before = score(pool, frozen, capacity)  # Revalue the original selection without changing it.
        after = score(pool, adapted, capacity)
        if after["positive_joint_fit"] or after["negative_selected"] or after["net_proxy_eur"] + TOL < before["net_proxy_eur"]:
            raise ValueError(f"The stress optimum failed its independent audit in {key}.")
        records.append({
            "block": case.block, "scenario": case.scenario,
            "frozen_calls": before["calls"], "frozen_negative_calls": before["negative_selected"],
            "frozen_net_proxy_eur": before["net_proxy_eur"], "adapted_vs_frozen_eur": after["net_proxy_eur"] - before["net_proxy_eur"],
            **{f"adapted_{k}": v for k, v in after.items()}, "stop_reason": stop_reason(after),
        })
    return pd.DataFrame(records)


def save_outputs(root, baseline, draws, stress, pins):
    tables = {
        "reports/07_policy_benchmark.csv": baseline,
        "reports/07_random_packing_trials.csv": draws,
        "reports/07_contribution_stress.csv": stress,
    }
    checksums = {}
    for name, frame in tables.items():
        path = root / name
        frame.to_csv(path, index=False, lineterminator="\n")
        checksums[name] = {"rows": len(frame), "sha256": digest(path)}
    manifest = {
        "scope": "65%–80% development blocks only; modeled proxy, not realized profit",
        "evaluation_probability": P, "scenario_order": SCENARIOS,
        "random_seed": RANDOM_SEED, "random_draws_per_case": RANDOM_DRAWS,
        "stress_conditional_contribution_multiplier": STRESS_FACTOR,
        "notebook_06_manifest_sha256": digest(root / MANIFEST), "inputs": pins, "outputs": checksums,
    }
    (root / "reports/07_policy_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

# %% [markdown]
# ## 1. Freeze the comparison before looking at results
#
# All policies use the same eligible episodes and staff, cash and contact ceilings. The list sizes may differ. A ranked policy scans the whole list, skipping calls that do not fit. Probability and random policies do not see expected value. Value-greedy and MILP both exclude nonpositive modeled contributions, so their gap isolates the benefit of optimizing the packing step.
#
# The random baseline averages 200 seeded random orders per case. Its spread is variation from the ordering rule, not sampling uncertainty or a confidence interval. Run the two small fixtures first to distinguish a packing stop with slack from a break-even stop.

# %%
verify_fixtures()  # Prove both stop explanations with hand-enumerated examples.
project = find_project()  # Locate the saved split protocol.
candidates, limits, lists, audit, pins = load_inputs(project)  # Validate the handoff before comparing policies.
display(limits[["block", "scenario", "synthetic_staff_minutes", "synthetic_cash_budget_eur", "synthetic_contact_cap"]])

# %% [markdown]
# ## 2. Compare predicted subscriptions, modeled value and resource use
#
# Use raw probabilities for every policy, including the Notebook 06 MILP. Expected subscriptions sum the probabilities of the selected episodes; this is not a causal effect. Random packing rows show means across 200 separate feasible lists. Shared call counts apply only to the deterministic policies.

# %%
baseline, random_draws, rosters = evaluate_baseline(candidates, limits, lists, audit)  # Reuse and audit Notebook 06's raw selections.
columns = ["block", "scenario", "policy", "calls", "expected_subscriptions", "net_proxy_eur",
           "minutes_used", "cash_used_eur", "shared_with_milp"]
display(baseline[columns].round(2))

# %% [markdown]
# **Subscriptions versus net contribution.** Probability ranking projects more subscriptions in all six base and expanded cases, but delivers 53%–68% of the MILP's modeled net contribution. In the 75%–80% expanded case, it projects 15.14 subscriptions versus 12.19. Under tight staffing, the MILP fits 55–57 calls versus 39–40, projects more subscriptions in two blocks, and nearly ties in the third (3.71 versus 3.73), while improving modeled net contribution in all three.

# %% [markdown]
# ## 3. Is the solver worth it over value-greedy?
#
# The change from probability to value ranking includes both the economics and the positive-value screen. The change from value-greedy to MILP holds both constant and isolates the optimization benefit. Read this difference in euros first; a large percentage from a small denominator can be misleading.

# %%
by_value = baseline.pivot(index=["block", "scenario"], columns="policy", values="net_proxy_eur")
by_value = by_value.reindex(pd.MultiIndex.from_frame(limits[["block", "scenario"]]))
gaps = pd.DataFrame({
    "value_greedy_minus_probability_eur": by_value["value_greedy"] - by_value["probability_greedy"],
    "milp_minus_value_greedy_eur": by_value["milp"] - by_value["value_greedy"],
})
interval = random_draws.groupby(["block", "scenario"])["net_proxy_eur"].quantile([0.10, 0.90]).unstack()
display(gaps.join(interval.rename(columns={0.10: "random_p10_eur", 0.90: "random_p90_eur"})).round(2))

# %% [markdown]
# ### Value of optimizing the call list
#
# Each bar compares the certified optimizer with the same-value greedy rule under one operating case.

# %%
figure, ax = plt.subplots(figsize=(8.8, 4.0), constrained_layout=True)
labels = [f"{block} / {scenario}" for block, scenario in gaps.index]
ax.barh(labels, gaps["milp_minus_value_greedy_eur"], color="#36797b")
ax.invert_yaxis()
ax.set_xlabel("Additional modeled value versus value-greedy (€)")
ax.set_title("What the solver adds under the same score and limits")
plt.show()
plt.close(figure)

# %% [markdown]
# **Readout.** The MILP ties value-greedy in all three expanded cases. The 147 highest-value eligible calls already fit. Across tight and base cases the solver adds €76.24–€159.36 (6.2%–13.3% versus value-greedy).
#
# **Why the solver gains.** Value-greedy ranks by absolute net value per call. Under tight and base limits, the MILP selects shorter calls on average, fitting 55–57 versus 42–45 calls in tight and 144–148 versus 123–130 in base. Ranking by value per minute is a possible heuristic, but it is not tested here and does not account for cash and slot constraints together.

# %% [markdown]
# ## 4. Stress contribution without changing probabilities or capacity
#
# Reduce the contribution conditional on subscribing to 20% of its baseline value. This deliberately severe scenario is an illustration, not a bank estimate. Compare the original MILP list revalued under stress with a fresh optimized list. If positive candidates remain but none fit the remaining resources jointly, capacity or whole-call packing is stopping outreach. If none remain and a negative call still fits, break-even is stopping outreach. If neither condition isolates a cause, report that ambiguity.

# %%
stress = run_stress(candidates, limits, rosters)  # Separate revaluation from changing the list.
columns = ["block", "scenario", "frozen_calls", "adapted_calls", "frozen_negative_calls",
           "frozen_net_proxy_eur", "adapted_net_proxy_eur", "adapted_vs_frozen_eur",
           "adapted_positive_remaining", "adapted_positive_joint_fit", "adapted_negative_joint_fit", "stop_reason"]
display(stress[columns].round(2))

# %% [markdown]
# **Readout.** In the 70%–75% block, the stress-optimal list takes 93 calls in both base and expanded, down from 148 and 147. No positive call remains, while negative calls still fit. In the seven other cases, positive calls remain but none fit within the remaining time, cash and slots together.

# %% [markdown]
# ## 5. Hand off to the randomized policy test
#
# Start with a practical comparator rather than trusting a modeled gain. If value-greedy captures nearly all the MILP's value under an operating scenario, it is the harder and more useful benchmark. Notebook 08 can randomize policy assignment before any outreach, hold operating capacity comparable, and analyze everyone assigned, including episodes not selected for outreach. These results do not replace a real randomized pilot.

# %%
save_outputs(project, baseline, random_draws, stress, pins)  # Save checksummed policy and stress readouts.
print(f"Saved {len(baseline)} policy summaries, {len(random_draws)} random draws, and {len(stress)} stress cases.")
