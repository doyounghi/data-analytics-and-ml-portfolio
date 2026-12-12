"""Render the README chart from the Notebook 07 policy benchmark."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ("tight", "base", "expanded")
BLOCKS = ("65% to 70%", "70% to 75%", "75% to 80%")
POLICIES = ("value_greedy", "milp")


def policy_gains(path):
    """Return incremental modeled net versus value-greedy, in percent."""
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["policy"] in POLICIES]
    values = {
        (row["scenario"], row["block"], row["policy"]): float(row["net_proxy_eur"])
        for row in rows
    }
    expected = {(s, b, p) for s in SCENARIOS for b in BLOCKS for p in POLICIES}
    if set(values) != expected or len(rows) != len(expected):
        raise ValueError("Expected one benchmark row per scenario, block, and policy.")
    gains = {}
    for scenario in SCENARIOS:
        for block in BLOCKS:
            baseline = values[scenario, block, "value_greedy"]
            if baseline <= 0:
                raise ValueError("The percent comparison requires positive baseline net.")
            gains[scenario, block] = 100 * (values[scenario, block, "milp"] - baseline) / baseline
    return gains


def main():
    gains = policy_gains(ROOT / "reports/07_policy_benchmark.csv")  # Read Notebook 07's shared-basis results.
    fig, ax = plt.subplots(figsize=(9.3, 4.65))
    fig.patch.set_facecolor("#f6f8fb")
    ax.set_facecolor("#f6f8fb")
    colors = ("#175a80", "#2c8194", "#8497a1")
    rows = list(gains)
    offsets = [0, 1, 2, 3.65, 4.65, 5.65, 7.3, 8.3, 9.3]
    for y, (scenario, block) in zip(offsets, rows):
        amount = gains[scenario, block]
        color = colors[SCENARIOS.index(scenario)]
        if abs(amount) < 1e-8:
            ax.scatter(0, y, s=18, color=color, zorder=4, clip_on=False)
            label = "Tie"
        else:
            ax.barh(y, amount, height=0.58, color=color)
            label = f"{amount:+.1f}%"
        ax.text(amount + 0.28, y, label, va="center", color="#183241", fontsize=10)
    ax.set(yticks=offsets, yticklabels=[f"{s.title()}  |  {b}" for s, b in rows],
           xlim=(0, max(15, max(gains.values()) + 1.7)), ylim=(9.95, -0.65),
           xlabel="Change in modeled net contribution vs. value-greedy (%)")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dbe3ea", linewidth=0.7)
    ax.tick_params(length=0, pad=8, colors="#304958")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.subplots_adjust(left=0.28, right=0.97, top=0.79, bottom=0.19)
    fig.text(0.06, 0.92, "Optimization helps when time or cash is scarce",
             fontsize=17, fontweight="bold", color="#152d3a")
    fig.text(0.06, 0.86, "Three development blocks per operating scenario",
             fontsize=10.5, color="#425b68")
    fig.text(0.06, 0.047, "Source: Notebook 07. Synthetic costs and margins; not realized or incremental profit.",
             fontsize=9, color="#425b68")
    dest = ROOT / "assets/policy_tradeoff.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Wrote {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
