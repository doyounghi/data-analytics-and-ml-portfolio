# %% [markdown]
# # 06 | Choose a feasible outreach list
#
# **Given:** Notebook 05’s candidate-level value proxies, expected call costs, planned minutes, and simulated eligibility, plus Notebook 03’s scenario limits.
# **Use:** Binary mixed-integer linear programming with [SciPy’s MILP solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html).
# **To:** Choose which initial calls to make and show what changes when probabilities or capacity change.
#
# Notebook 02 estimates the probability, Notebook 05 attaches a value to a possible call, and this notebook chooses the calls. A row is a source episode, not a unique person. This example uses the same three development blocks (65%–80%) and fictional economics. It does not estimate incremental profit, schedule agents, or read the holdout or post-call evidence.

# %% [markdown]
# ## Setup: inputs, solver and output helpers
#
# Use the same environment as Notebook 05. Run Notebooks 02, 03 and 05 to produce the local handoff files. Notebook 04 is not an input.

# %%
from pathlib import Path
from hashlib import sha256
from itertools import combinations
import json

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from IPython.display import display

PROJECT = "04_bank_marketing_history_segmentation"
PROTOCOL = Path("reports/01_split_protocol.json")
MANIFEST = Path("data/processed/05_contact_value_manifest.json")
CANDIDATES = "data/processed/05_contact_value_candidates.csv"
LIMITS = "data/processed/03_synthetic_operating_limits.csv"
VALUE = {"raw": "expected_net_proxy_raw_eur", "calibrated": "expected_net_proxy_cal_eur"}
PROBABILITY = {"raw": "pooled_history_raw", "calibrated": "pooled_history_cal"}
ELIGIBLE = "synthetic_eligible"
COST = "synthetic_call_cost_eur"
TIME = "synthetic_call_minutes"
KEYS = ["block", "source_row"]
RESOURCES = ["staff_tenths", "cash_cents", "contacts"]
SCENARIOS = ("tight", "base", "expanded")
CHECK_TOL = 1e-6


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def locate_project():
    """Find the split protocol from the project, notebooks, or repository folder."""
    for parent in (Path.cwd(), *Path.cwd().parents):
        for root in (parent, parent / PROJECT):
            if (root / PROTOCOL).is_file():
                return root
    raise FileNotFoundError("Open the Bank Marketing project or run Notebook 01.")


def integer_units(values, factor, label):
    """Represent exported decimal units exactly, rejecting extra precision."""
    scaled = np.asarray(values, dtype=float) * factor
    nearest = np.rint(scaled)
    if (not np.isfinite(scaled).all() or (scaled < 0).any()
            or not np.allclose(scaled, nearest, rtol=0, atol=1e-8)):
        raise ValueError(f"Invalid {label}: expected nonnegative values at the exported precision.")
    return nearest.astype("int64")


def load_inputs(root):
    """Check the pinned handoffs, exact development keys and scenario grain."""
    protocol = json.loads((root / PROTOCOL).read_text(encoding="utf-8"))
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    if manifest["source_protocol"] != protocol or manifest["operating_limits"] != LIMITS:
        raise ValueError("Notebook 05 source protocol or operating limits do not match.")
    meta = manifest["outputs"][CANDIDATES]
    pinned = {CANDIDATES: meta["sha256"], LIMITS: manifest["upstream_files"][LIMITS]}
    for relative, digest in pinned.items():
        if fingerprint(root / relative) != digest:  # Check that the saved inputs belong to the same run.
            raise ValueError(f"{relative} differs from the Notebook 05 manifest.")
    candidates = pd.read_csv(root / CANDIDATES, float_precision="round_trip")
    limits = pd.read_csv(root / LIMITS)
    if len(candidates) != meta["rows"] or candidates[KEYS].isna().any().any() or candidates.duplicated(KEYS).any():
        raise ValueError("Expected one candidate per development key.")
    if not pd.api.types.is_integer_dtype(candidates["source_row"]):
        raise ValueError("Source row keys must be integers.")
    start, end = protocol["train_end_exclusive"], protocol["validation_end_exclusive"]
    edges = [start + ((end - start) * step + 2) // 4 for step in range(5)]
    blocks = {}
    for begin, stop in zip(edges[1:-1], edges[2:]):
        block = f"{begin / protocol['rows']:.0%} to {stop / protocol['rows']:.0%}"
        blocks[block] = np.arange(begin, stop)
    if set(candidates["block"]) != set(blocks):
        raise ValueError("Unexpected development block.")
    for block, rows in blocks.items():
        actual = candidates.loc[candidates["block"].eq(block), "source_row"].sort_values()
        if not np.array_equal(actual.to_numpy(), rows):
            raise ValueError(f"Wrong candidate keys in {block}.")
    expected = {(block, scenario) for block in blocks for scenario in SCENARIOS}
    if len(limits) != len(expected) or set(zip(limits["block"], limits["scenario"])) != expected:
        raise ValueError("Expected one row per block and operating scenario.")
    if not limits["candidate_rows"].eq(limits["block"].map({k: len(v) for k, v in blocks.items()})).all():
        raise ValueError("Operating scenario candidate counts do not match.")
    if not pd.api.types.is_bool_dtype(candidates[ELIGIBLE]) or candidates[ELIGIBLE].isna().any():
        raise ValueError("Eligibility must be boolean and complete.")
    if not np.isfinite(candidates[list(VALUE.values())]).all().all():
        raise ValueError("Expected value must be finite.")
    candidates["staff_tenths"] = integer_units(candidates[TIME], 10, "planned minutes")  # Convert to tenths.
    candidates["cash_cents"] = integer_units(candidates[COST], 100, "attempt cost")  # Convert to cents.
    if (candidates[["staff_tenths", "cash_cents"]] <= 0).any().any():
        raise ValueError("Each call must consume positive time and cash.")
    candidates["contacts"] = 1
    for target, original, factor in zip(RESOURCES,
            ["synthetic_staff_minutes", "synthetic_cash_budget_eur", "synthetic_contact_cap"], [10, 100, 1]):
        limits[target] = integer_units(limits[original], factor, target)  # Match units to the call coefficients.
    return candidates.sort_values(KEYS).reset_index(drop=True), limits, manifest


def solve_calls(pool, capacity, basis):
    """Maximize the named value proxy; return selected rows and an independent feasibility audit."""
    value_column = VALUE[basis]
    # Dropping nonpositive rows cannot lower the maximum: all limits are upper bounds.
    choices = pool.loc[pool[ELIGIBLE] & pool[value_column].gt(0)].sort_values("source_row")
    capacity = np.asarray(capacity, dtype="int64")
    if choices.empty:
        return choices.copy(), {"status": 0, "solver_ran": False, "gap": 0.0,
                                "bound_eur": 0.0, "selected_value_eur": 0.0}
    values = choices[value_column].to_numpy()
    matrix = choices[RESOURCES].to_numpy(dtype="int64").T
    result = milp(
        c=-values,  # SciPy minimizes, so negate the contribution to maximize it.
        integrality=np.ones(len(choices), dtype=int),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, -np.inf, capacity),
        options={"mip_rel_gap": 0.0, "time_limit": 30.0},
    )
    if result.status != 0 or result.x is None:
        raise RuntimeError(f"Optimal solve not certified (status {result.status}): {result.message}")
    rounded = np.rint(result.x)
    if (not np.allclose(result.x, rounded, rtol=0, atol=CHECK_TOL)
            or not np.isin(rounded, [0, 1]).all()):
        raise ValueError("Solver did not return a binary selection within tolerance.")
    selected = choices.loc[rounded.astype(bool)].copy()
    # Re-sum the rows in integer units, rather than trusting floating-point solver slack.
    used = selected[RESOURCES].sum().to_numpy(dtype="int64")
    objective = float(selected[value_column].sum())
    if ((used > capacity).any() or not selected[ELIGIBLE].all()
            or selected.duplicated(KEYS).any()
            or not np.isclose(objective, -result.fun, atol=CHECK_TOL, rtol=0)
            or not np.isfinite(result.mip_dual_bound)
            or not np.isclose(objective, -result.mip_dual_bound, atol=CHECK_TOL, rtol=0)):
        raise ValueError("The selected rows failed the independent feasibility or objective audit.")
    return selected, {"status": int(result.status), "solver_ran": True, "gap": float(result.mip_gap),
                      "bound_eur": float(-result.mip_dual_bound), "selected_value_eur": objective}


def verify_small_cases():
    """Confirm optimality by enumeration on a one-cent boundary and a zero-call case."""
    toy = pd.DataFrame({"block": "fixture", "source_row": list(range(5)), ELIGIBLE: [True]*3+[False, True],
                        "staff_tenths": [40, 50, 60, 20, 20], "cash_cents": [305, 350, 395, 215, 215],
                        "contacts": 1, VALUE["raw"]: [7., 6., 8., 40., -1.]})
    for cash, expected in [(655, [0, 1]), (654, [2])]:
        cap = np.array([90, cash, 2])
        selected, audit = solve_calls(toy, cap, "raw")  # Check eligibility and the last cent.
        feasible_values = []
        for k in range(3):
            for indexes in combinations(toy.index[toy[ELIGIBLE]], k):
                rows = toy.loc[list(indexes)]
                if (rows[RESOURCES].sum().to_numpy() <= cap).all():
                    feasible_values.append(rows[VALUE["raw"]].sum())
        assert selected["source_row"].tolist() == expected
        assert audit["selected_value_eur"] == max(feasible_values)
    selected, audit = solve_calls(toy.iloc[3:], [90, 655, 2], "raw")  # Leave capacity unused if nothing adds value.
    assert selected.empty and audit["selected_value_eur"] == 0


def build_lists(candidates, limits):
    """Solve both bases for each scenario and record score, resource slack, and overlap."""
    usage, sensitivity, selected = [], [], []
    for case in limits.itertuples(index=False):
        pool = candidates.loc[candidates["block"].eq(case.block)]
        cap = np.array([case.staff_tenths, case.cash_cents, case.contacts])
        solved = {}
        for basis in VALUE:
            rows, audit = solve_calls(pool, cap, basis)  # Change only the objective; keep the feasible set fixed.
            expected_subscriptions = float(rows[PROBABILITY[basis]].sum())  # Sum the selected episodes' probabilities.
            solved[basis] = rows
            selected.append(rows.assign(scenario=case.scenario, optimized_for=basis))
            staff, cash, calls = rows[RESOURCES].sum().to_numpy(dtype=int)
            slack = cap - [staff, cash, calls]
            remaining = pool.loc[pool[ELIGIBLE] & pool[VALUE[basis]].gt(0)
                                 & ~pool["source_row"].isin(rows["source_row"])]
            can_add = (remaining[RESOURCES].to_numpy() <= slack).all(axis=1).any()
            if can_add:
                raise ValueError("A positive candidate fits the unused capacity; audit the solution.")
            usage.append({"block": case.block, "scenario": case.scenario, "basis": basis, "calls": calls,
                          "expected_subscriptions": expected_subscriptions,
                          "minutes_used": staff/10, "cash_used_eur": cash/100,
                          "minutes_slack": slack[0]/10, "cash_slack_eur": slack[1]/100,
                          "contacts_slack": int(slack[2]), "positive_unselected": len(remaining),
                          **audit})
        raw, cal = solved["raw"], solved["calibrated"]
        raw_keys, cal_keys = set(raw["source_row"]), set(cal["source_row"])
        row = {"block": case.block, "scenario": case.scenario, "shared": len(raw_keys & cal_keys),
               "raw_only": len(raw_keys - cal_keys), "calibrated_only": len(cal_keys - raw_keys)}
        for label, rows in solved.items():
            for basis, column in VALUE.items():
                row[f"{label}_list_on_{basis}_eur"] = float(rows[column].sum())
        row["raw_basis_loss_from_cal_list_eur"] = row["raw_list_on_raw_eur"] - row["calibrated_list_on_raw_eur"]
        row["cal_basis_loss_from_raw_list_eur"] = row["calibrated_list_on_calibrated_eur"] - row["raw_list_on_calibrated_eur"]
        if min(row["raw_basis_loss_from_cal_list_eur"], row["cal_basis_loss_from_raw_list_eur"]) < -CHECK_TOL:
            raise ValueError("A cross-scored list beats its own-basis optimum.")
        sensitivity.append(row)
    return pd.DataFrame(usage), pd.DataFrame(sensitivity), pd.concat(selected, ignore_index=True)


def relax_limits(candidates, limits, solutions):
    """Re-solve the raw objective at fixed capacity increments, singly and jointly."""
    results = []
    increments = {"staff +5 min": [50, 0, 0], "cash +EUR 5": [0, 500, 0],
                  "cap +1": [0, 0, 1], "staff and cash": [50, 500, 0]}
    for case in limits.itertuples(index=False):
        pool = candidates.loc[candidates["block"].eq(case.block)]
        main = solutions.loc[solutions["block"].eq(case.block) & solutions["scenario"].eq(case.scenario)
                             & solutions["optimized_for"].eq("raw")]
        baseline = main[VALUE["raw"]].sum()
        capacity = np.array([case.staff_tenths, case.cash_cents, case.contacts], dtype="int64")
        for change, extra in increments.items():
            rows, audit = solve_calls(pool, capacity+extra, "raw")  # Re-solve; slack alone is not a marginal value.
            gain = audit["selected_value_eur"] - baseline
            if gain < -CHECK_TOL:
                raise ValueError("Relaxing an upper bound cannot reduce the optimum.")
            results.append({"block": case.block, "scenario": case.scenario, "change": change,
                            "gain_eur": 0.0 if abs(gain)<CHECK_TOL else gain,
                            "added_to_list": len(set(rows["source_row"]) - set(main["source_row"])),
                            "removed_from_list": len(set(main["source_row"]) - set(rows["source_row"])),
                            "gap": audit["gap"]})
    return pd.DataFrame(results)


def save_outputs(root, usage, sensitivity, selections, relaxations, upstream):
    """Export verified call lists, compact diagnostics, and reproducibility metadata."""
    files = {"data/processed/06_optimized_call_lists.csv": selections,
             "reports/06_resource_audit.csv": usage, "reports/06_value_basis_comparison.csv": sensitivity,
             "reports/06_capacity_relaxations.csv": relaxations}
    outputs = {}
    for name, table in files.items():
        path = root / name
        table.to_csv(path, index=False, lineterminator="\n")
        outputs[name] = {"rows": len(table), "sha256": fingerprint(path)}  # Record each exact CSV.
    manifest = {"schema_version": 1, "source_protocol": upstream["source_protocol"],
                "source_manifests": {"05": fingerprint(root/MANIFEST)},
                "inputs": {f: fingerprint(root/f) for f in (CANDIDATES, LIMITS)},
                "scope": "synthetic development only, 65% to 80%; one row per selected episode/block/scenario/basis",
                "solver": {"api": "scipy.optimize.milp", "backend": "HiGHS", "scipy": scipy.__version__,
                          "mip_rel_gap": 0.0, "time_limit_seconds": 30.0},
                "objective_columns": VALUE, "reference_basis": "raw", "resource_units": RESOURCES,
                "outputs": outputs}
    (root/"data/processed/06_optimization_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")

# %% [markdown]
# ## 1. Translate the decision into a model
#
# Let xᵢ be 1 if we choose episode i for a call and 0 if we leave it unselected. Planned call duration is an input, not a decision variable. Maximize the sum of expected-net proxies for selected episodes, with three ceilings: total staff time, total attempt cost, and the number of contacts. Ineligible episodes cannot be chosen. There is no minimum number of calls, so an empty list is feasible and nonpositive-value rows can be dropped without changing the maximum.
#
# ### Check the model before trusting the large run
#
# In a five-episode fixture, the €40 episode is ineligible and the negative-value episode is optional. With nine minutes and a two-call cap, A+B fits at €6.55 and returns €13. At €6.54, that pair no longer fits and C alone returns €8. Enumeration verifies both optima. Money is audited in integer cents and time in tenths of a minute. Objective values are not rounded before optimization.

# %%
verify_small_cases()  # Compare the MILP with enumeration and verify an empty-list case.
project = locate_project()  # Find the saved split protocol.
candidates, limits, upstream = load_inputs(project)  # Validate input hashes and candidate/scenario keys.
display(limits[["block", "scenario", "synthetic_staff_minutes", "synthetic_cash_budget_eur", "synthetic_contact_cap"]])

# %% [markdown]
# ## 2. Solve all nine operating cases
#
# For each block and scenario, solve once using raw probabilities as the reference and once using recalibrated probabilities as a sensitivity check. Expected subscriptions sum the selected episodes’ probabilities on the basis used to build the list. This is a modeled total, not observed or incremental subscriptions. The list with the highest value is not necessarily the longest list. The cash and time amounts are fictional. Idle time, unspent cash, and unused call slots can coexist with a deep positive-value pool if no additional whole call fits. The solver status and its bound are checked before any result is exported.

# %%
usage, comparisons, selections = build_lists(candidates, limits)  # Solve both objectives and audit all selected rows.
usage_columns = ["block", "scenario", "basis", "calls", "expected_subscriptions", "minutes_slack", "cash_slack_eur",
                 "contacts_slack", "positive_unselected", "selected_value_eur", "gap"]
display(usage[usage_columns].round(3))

# %% [markdown]
# ## 3. Separate a change in list from a change in valuation
#
# Read down each valuation basis to compare the two lists under the same probabilities. Read across one list to see what changing the probabilities does to its projected net contribution. List overlap alone does not tell us how costly the swaps are. The loss columns are the gap to the best list under that basis, not measured campaign losses.

# %%
display(comparisons.round(2))

# %% [markdown]
# ## 4. Test whether more capacity is worth anything
#
# Re-solve the raw objective with five extra staff minutes, five extra euros, or one extra contact slot. Also increase staff and cash together to detect a trade-off that a one-at-a-time test can miss. These are finite scenario changes, not shadow prices. Full usage does not establish a positive payoff from the next unit; a different list can even tie the same objective. Conversely, some slack does not establish that a constraint is irrelevant.

# %%
relaxations = relax_limits(candidates, limits, selections)  # Measure finite gains with fresh solves.
view = relaxations.pivot(index=["block", "scenario"], columns="change", values="gain_eur")
scenario_order = pd.MultiIndex.from_product(
    [limits["block"].drop_duplicates(), SCENARIOS], names=view.index.names
)
view = view.reindex(scenario_order)  # Match the scenario order used in the earlier tables.
display(view[["staff +5 min", "cash +EUR 5", "cap +1", "staff and cash"]].round(2))

# %% [markdown]
# ## 5. Hand off the optimized lists
#
# The selected-episode CSV is keyed by (block, scenario, optimized_for, source_row). The resource audit, two-basis comparison, relaxation results, and manifest explain how it is built. Notebook 07 can evaluate comparison policies under the same limits and add a higher-cost or lower-margin stress case. The optimizer does not send calls, constrain time-of-day or distribute work among individual agents.

# %%
save_outputs(project, usage, comparisons, selections, relaxations, upstream)  # Save the audited lists and checksums.
print(f"Saved {len(usage)} audited solves, {len(selections)} selected-episode rows, and {len(relaxations)} capacity checks.")
