# %% [markdown]
# # 04 | Update a subscription probability after a call
#
# **Decision:** After a real interaction is logged, which open cases move up or down the follow-up queue?
#
# - **Given:** An initial subscription probability, evidence observed so far, and conditional likelihoods for each possible next response.
# - **Use:** Sequential Bayesian odds updating within a fixed 30-day campaign window.
# - **To:** Show how new evidence can change a follow-up ranking without confusing interest with consent, or prediction with the effect of a call.
#
# This proof of concept uses fictional prospects, initial scores, and interaction histories. The production handoff would use an as-of pre-call score from Notebook 02; that notebook does not yet export row-level scores. No UCI rows, outcomes, or holdout data are read. Do not feed post-call scores into Notebook 05's initial-contact list.

# %%
import json
from hashlib import sha256
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.ticker import PercentFormatter

PROJECT_FOLDER = "04_bank_marketing_history_segmentation"
EXPORT_DEMO = True
HORIZON_DAYS = 30
# Each value is (P(event | subscriber, history), P(event | non-subscriber, history)).
# The event categories are mutually exclusive at each evidence stage.
# For second attempts, the subscriber distribution puts more weight on declined than on opt_out.
LIKELIHOODS = {
    "first_attempt": {
        "info_requested": (.50, .15), "no_answer": (.20, .35),
        "declined": (.08, .20), "opt_out": (.02, .10), "other": (.20, .20),
    },
    "after_info_requested": {
        "callback_requested": (.50, .35), "no_answer": (.15, .25),
        "declined": (.14, .15), "opt_out": (.01, .05), "other": (.20, .20),
    },
    "after_no_answer": {
        "callback_requested": (.32, .10), "no_answer": (.30, .45),
        "declined": (.17, .20), "opt_out": (.01, .05), "other": (.20, .20),
    },
}

PRIORS = {"A": .15, "B": .28, "C": .22, "D": .30, "E": .18, "F": .12}
# No event for E: an unmade call is not a no-answer response.
DEMO_EVENTS = [
    ("A", 1, 2, "info_requested"), ("A", 2, 5, "callback_requested"),
    ("B", 1, 2, "no_answer"), ("B", 2, 5, "no_answer"),
    ("C", 1, 2, "declined"), ("D", 1, 2, "opt_out"),
    ("F", 1, 2, "no_answer"), ("F", 2, 5, "callback_requested"),
]
STOP_EVENTS = {"declined", "opt_out"}

# %%
def validate_likelihoods(tables):
    """Require a positive, normalized event distribution for each class and context."""
    for context, events in tables.items():
        probabilities = np.asarray(list(events.values()), dtype=float)
        valid_shape = probabilities.ndim == 2 and probabilities.shape[1] == 2
        if not valid_shape or not ((probabilities > 0) & (probabilities < 1)).all():
            raise ValueError(f"Invalid conditional probabilities for {context}.")
        if not np.allclose(probabilities.sum(axis=0), [1, 1], rtol=0, atol=1e-12):
            raise ValueError(f"Conditional probabilities must add to one for {context}.")


def bayes_update(prior, p_event_if_subscribed, p_event_if_not, strength=1.0):
    """Multiply prior odds by the event likelihood ratio, then convert back to probability."""
    if not 0 < prior < 1 or not 0 <= strength <= 1:
        raise ValueError("Use a prior strictly between 0 and 1 and strength in [0, 1].")
    if not 0 < p_event_if_subscribed <= 1 or not 0 < p_event_if_not <= 1:
        raise ValueError("Event likelihoods must be positive probabilities.")
    midpoint = (p_event_if_subscribed + p_event_if_not) / 2
    p_yes = midpoint + strength * (p_event_if_subscribed - midpoint)
    p_no = midpoint + strength * (p_event_if_not - midpoint)
    ratio = p_yes / p_no
    posterior_odds = (prior / (1 - prior)) * ratio
    return posterior_odds / (1 + posterior_odds), ratio


def score_paths(priors, events, tables, strength=1.0):
    """Replay ordered evidence and return an audit trail plus a gated follow-up ranking."""
    if events.duplicated(["demo_id", "attempt"]).any():
        raise ValueError("Each fictional attempt must have one outcome.")
    if not events["demo_id"].isin(priors).all():
        raise ValueError("Each fictional attempt needs a known initial score.")
    steps, latest = [], []
    for demo_id, prior in priors.items():
        if not 0 < prior < 1:
            raise ValueError("Initial probabilities must be strictly between 0 and 1.")
        path = events.loc[events["demo_id"].eq(demo_id)].sort_values("attempt")
        probability = prior
        last_day, event, context = 0, "not_attempted", "first_attempt"
        for expected_attempt, row in enumerate(path.itertuples(index=False), start=1):
            if row.attempt != expected_attempt or not last_day < row.day <= HORIZON_DAYS:
                raise ValueError(f"{demo_id}: gaps, ties or dates outside the campaign window.")
            if row.event not in tables.get(context, {}):
                raise ValueError(f"{demo_id}: invalid event after {event}.")
            p_yes, p_no = tables[context][row.event]
            updated, ratio = bayes_update(probability, p_yes, p_no, strength)  # Use only the new evidence given this history.
            steps.append({
                "demo_id": demo_id, "attempt": row.attempt, "day": row.day,
                "history_context": context, "event": row.event,
                "p_before": probability, "likelihood_ratio": ratio, "p_after": updated,
            })
            probability, last_day, event = updated, row.day, row.event
            # Only the two specified first-attempt outcomes open a second evidence stage.
            context = f"after_{event}" if expected_attempt == 1 else "no_more_evidence"
        if event in STOP_EVENTS:
            status = f"stop: {event}"
        elif event == "not_attempted":
            status = "initial outreach only"
        elif last_day >= HORIZON_DAYS:
            status = "window closed"
        elif event == "other":
            status = "manual review"
        else:
            status = "follow-up demo"
        latest.append({
            "demo_id": demo_id, "p_initial": prior, "p_latest": probability,
            "last_event": event, "status": status,
        })
    ranking = pd.DataFrame(latest)
    ranking["initial_rank"] = ranking["p_initial"].rank(ascending=False, method="min").astype(int)
    active = ranking["status"].eq("follow-up demo")
    ranking["follow_up_rank"] = ranking["p_latest"].where(active).rank(ascending=False, method="min").astype("Int64")
    ranking = ranking.sort_values(["follow_up_rank", "initial_rank", "demo_id"], na_position="last")
    return pd.DataFrame(steps).sort_values(["day", "demo_id"]), ranking


def project_directory():
    """Locate the Bank Marketing project whether run from the root, notebooks or src."""
    cwd = Path.cwd()
    for parent in (cwd, *cwd.parents):
        for candidate in (parent, parent / PROJECT_FOLDER):
            if (candidate / "reports/01_split_protocol.json").is_file():
                return candidate
    raise FileNotFoundError("Open Notebook 04 or set Spyder's working directory inside the Bank Marketing project.")


def write_demo(destination, events, audit, ranking, sensitivity):
    """Write fictional attempt data, updates and provenance under the reports folder."""
    destination.mkdir(parents=True, exist_ok=True)
    outputs = {
        "04_synthetic_interactions.csv": events,
        "04_bayesian_update_trace.csv": audit,
        "04_synthetic_follow_up_ranking.csv": ranking,
        "04_likelihood_sensitivity.csv": sensitivity,
    }
    manifest = {
        "schema_version": 1, "scope": "illustrative only; no UCI scores, rows or outcomes",
        "decision_target": f"subscription by day {HORIZON_DAYS} under a fixed illustrative campaign protocol",
        "demo_keys": "demo_id is fictional; never join to source_row from Notebooks 02 or 03",
        "conditional_likelihoods": LIKELIHOODS, "initial_probabilities": PRIORS,
        "likelihood_pair_order": ["event_given_subscription", "event_given_no_subscription"],
        "outputs": {},
    }
    for name, frame in outputs.items():
        path = destination / name
        frame.to_csv(path, index=False, float_format="%.10f")
        manifest["outputs"][name] = {
            "rows": len(frame), "sha256": sha256(path.read_bytes()).hexdigest(),
        }
    (destination / "04_bayesian_demo_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

# %% [markdown]
# ## 1. Specify what counts as evidence
#
# The target stays the same: subscription by day 30 under the same illustrative outreach protocol. The remaining window shrinks as evidence arrives; this demo does not fit a time-decay model. Before any call, use the initial score. After the call, use only the recorded event.
#
# If 50% of future subscribers and 15% of non-subscribers request information, the likelihood ratio is 0.50 / 0.15 = 3.33. A 15% prior has odds 0.15 / 0.85; multiplying by 3.33 and converting back gives 37.0%, not 50%.
#
# A callback request after asking for information is less surprising than one after a missed call. Use a different likelihood for each prior history, not two independent generic boosts. All values below are assumptions.

# %%
validate_likelihoods(LIKELIHOODS)  # Verify each context gives valid conditional distributions.
likelihood_table = pd.DataFrame([
    {"history_context": context, "event": event, "p_if_subscribed": pair[0],
     "p_if_not_subscribed": pair[1], "likelihood_ratio": pair[0] / pair[1]}
    for context, choices in LIKELIHOODS.items()
    for event, pair in choices.items()
])
display(likelihood_table.round(3).set_index(["history_context", "event"]))

# %% [markdown]
# ## 2. Replay the call histories in order
#
# Each row is one observed fictional attempt, with at most two evidence updates per prospect. An opt-out closes the case even if the modeled probability stays above zero: consent is a rule, not a score. In both second-attempt contexts, the assumed opt-out likelihood ratio is 0.20 (1% / 5%), matching the first-attempt ratio. This reduces odds, not probability, to one fifth of their prior value at full strength. A decline also ends outreach in this demo. No attempt means no new observation; E's probability stays unchanged.

# %%
events = pd.DataFrame(DEMO_EVENTS, columns=["demo_id", "attempt", "day", "event"])
audit, ranking = score_paths(PRIORS, events, LIKELIHOODS)  # Update each case in time order, then rank open follow-ups.
print("Attempt-by-attempt update audit")
display(audit.round(4).set_index(["demo_id", "attempt"]))
print("Latest probabilities and eligible follow-up queue")
display(ranking.round(4).set_index("demo_id"))

# %% [markdown]
# ## 3. Visualize what moved the ranking
#
# Compare A (information request, then callback request) with B (two missed calls). They start in the opposite order. F also requests a callback, but its earlier missed call gives it a different likelihood ratio from A's. Rising probability still does not tell us the effect of actually making another call.

# %%
fig, ax = plt.subplots(figsize=(9, 4))
for demo_id in ("A", "B", "F"):
    path = audit.loc[audit["demo_id"].eq(demo_id)]
    ax.plot([0, *path["day"]], [PRIORS[demo_id], *path["p_after"]], marker="o", label=demo_id)
ax.set(xlabel="Campaign day", ylabel="Illustrative subscription probability", xticks=[0, 2, 5], ylim=(0, .55))
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend(title="Fictional case")
ax.grid(axis="y", alpha=.25)
fig.tight_layout()
display(fig)
plt.close(fig)

# %% [markdown]
# ## 4. Stress-test the assumptions and define the handoff
#
# Blend each class's event distribution toward the pairwise average. At 50% strength, evidence has less contrast; at 0%, the likelihood ratio is exactly one and scores stay at their initial values. Contact rules stay the same. This sensitivity is not evidence that the default probabilities are calibrated.
#
# **What changes:** A ranks first at half and full strength. B stays ahead of F at half strength, but F passes B at full strength. The order depends on assumed likelihoods, so estimate and validate those likelihoods on real campaign data before using them to run a queue.
#
# Notebook 05 should use **pre-call** development scores from 02 plus the synthetic economics from 03. The example in 04 can inform a future follow-up workflow, but its fictional IDs and post-call scores do not join to those files. A real version needs timestamped interaction logs, reliable exposure and consent records, an as-of score, and outcomes measured against a consistent horizon. Estimating the benefit of a callback needs a separate causal design.

# %%
cases = []
for strength in (0.0, .5, 1.0):
    _, result = score_paths(PRIORS, events, LIKELIHOODS, strength)  # Test weaker signal without changing the observed events.
    cases.append(result.assign(evidence_strength=strength))
sensitivity = pd.concat(cases, ignore_index=True)
print("Latest probability by evidence strength (all cases)")
display(sensitivity.pivot(index="demo_id", columns="evidence_strength", values="p_latest").round(4))
print("Queue rank by evidence strength (eligible cases only; 1 = first)")
open_cases = sensitivity.loc[sensitivity["follow_up_rank"].notna()]
display(open_cases.pivot(index="demo_id", columns="evidence_strength", values="follow_up_rank"))
neutral = sensitivity.loc[sensitivity["evidence_strength"].eq(0)]
assert np.allclose(neutral["p_latest"], neutral["p_initial"])
assert ranking.set_index("demo_id").loc["E", "p_latest"] == PRIORS["E"]
assert ranking.loc[ranking["last_event"].isin(STOP_EVENTS), "follow_up_rank"].isna().all()
half_strength = open_cases.loc[open_cases["evidence_strength"].eq(.5)].sort_values("follow_up_rank")
assert half_strength["demo_id"].tolist() == ["A", "B", "F"]
assert ranking.loc[ranking["follow_up_rank"].notna(), "demo_id"].tolist() == ["A", "F", "B"]

# Isolate both later opt-out branches without changing the worked cases or exports.
opt_out_checks = pd.DataFrame(
    [("X", 1, 2, "info_requested"), ("X", 2, 5, "opt_out"),
     ("Y", 1, 2, "no_answer"), ("Y", 2, 5, "opt_out")],
    columns=events.columns,
)
opt_out_audit, opt_out_ranking = score_paths({"X": .30, "Y": .30}, opt_out_checks, LIKELIHOODS)  # Verify both second-attempt opt-outs lower odds and close the case.
late_opt_outs = opt_out_audit.loc[opt_out_audit["attempt"].eq(2)]
assert np.allclose(late_opt_outs["likelihood_ratio"], .20)
assert late_opt_outs["p_after"].lt(late_opt_outs["p_before"]).all()
assert opt_out_ranking["status"].eq("stop: opt_out").all()
assert opt_out_ranking["follow_up_rank"].isna().all()
assert np.isclose(audit.loc[(audit["demo_id"].eq("A")) & (audit["attempt"].eq(1)), "p_after"].iat[0], 10/27)
if EXPORT_DEMO:
    project = project_directory()  # Locate the project before writing reports.
    write_demo(project / "reports", events, audit, ranking, sensitivity)  # Export fictional evidence, traces, ranks and checksums.
    print("Saved Notebook 04 demo tables and manifest under reports/.")
