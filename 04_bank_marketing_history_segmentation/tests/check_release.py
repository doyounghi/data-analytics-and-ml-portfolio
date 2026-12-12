"""Cheap, offline integrity checks for the public Bank Marketing project."""
import ast
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

PROJECT = Path(__file__).resolve().parents[1]
PORTFOLIO = PROJECT.parent
LINK = re.compile(r"!?\[[^\]\n]*\]\(([^)\s]+)\)")


def check_release():
    failures = []
    for doc in (PORTFOLIO / "README.md", PROJECT / "README.md"):
        for target in LINK.findall(doc.read_text(encoding="utf-8")):
            url = urlsplit(target)
            if url.scheme or url.netloc or not url.path:
                continue
            source = doc.parent / unquote(url.path)
            if not source.exists():
                failures.append(f"{doc.relative_to(PORTFOLIO)}: broken link {target}")
    notebooks = sorted((PROJECT / "notebooks").glob("*.ipynb"))
    if [p.name.split("_", 1)[0] for p in notebooks] != [f"{n:02}" for n in range(9)]:
        failures.append("Expected the canonical Notebook 00-08 sequence.")
    for path in notebooks:
        payload = json.loads(path.read_text(encoding="utf-8"))
        cells = [cell for cell in payload["cells"] if cell["cell_type"] == "code"]
        if not cells or [c["execution_count"] for c in cells] != list(range(1, len(cells) + 1)):
            failures.append(f"{path.name}: expected complete, sequential saved execution counts.")
        if any(o["output_type"] == "error" for c in cells for o in c.get("outputs", [])):
            failures.append(f"{path.name}: saved error output.")
    expected_scripts = {p.stem for p in notebooks[2:]} | {"plot_policy_tradeoff"}
    scripts = sorted((PROJECT / "src").glob("*.py"))
    if {p.stem for p in scripts} != expected_scripts:
        failures.append("Unexpected or missing companion/plotting script.")
    for path in scripts:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    chart = PROJECT / "assets/policy_tradeoff.png"
    if not chart.is_file() or not chart.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"):
        failures.append("Expected the checked-in README PNG.")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Checked README links, {len(notebooks)} notebooks, {len(scripts)} scripts, and chart.")


if __name__ == "__main__":
    check_release()
