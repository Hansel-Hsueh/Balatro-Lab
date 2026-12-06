"""Run the fixed Blue portfolio comparison and paired independent confirmation."""
import json
import subprocess
import sys
import time
from pathlib import Path

from az_campaign import read, write
from copy_session import OUT


def wait_for(p):
    while not p.is_file():
        time.sleep(5)


def evaluate(name, source, panel, extra=()):
    dest = OUT / name
    if not (dest / "summary.json").exists():
        subprocess.run([sys.executable, "-u", "copy_portfolio.py", "dev", "--p", str(source),
                        "--out", name, "--panel", str(panel), *extra], check=True)
    rows = read(dest / "games01.json")
    assert {r["seed"] for r in rows} == set(read(panel)["seeds"])
    return rows


def paired(rows, prior):
    reference = {r["seed"]: r["win"] for r in prior}
    assert len(reference) == len(rows) == len(set(r["seed"] for r in rows))
    changed = [r["win"] - reference[r["seed"]] for r in rows]
    return dict(wins=sum(r["win"] for r in rows), baseline=sum(reference.values()),
                improved=changed.count(1), lost=changed.count(-1), n=len(rows))


def main():
    directory = OUT / "blue-dec03-selection"
    directory.mkdir(exist_ok=True)
    portfolio = Path("runs/ladder/bluePortfolioDec03")
    base = OUT / "blue-fit-1/candidate18.json"
    table = OUT / "blue-joker-fit-dec03/build_table.json"
    first = OUT / "blue-dev-18/plan.json"
    second = OUT / "blue-valid2-prior/plan.json"
    choices = [
        ("blue-portfolio-r05-dev", portfolio / "candidate05.json", None, 1),
        ("blue-portfolio-r10-dev", portfolio / "candidate10.json", None, 1),
        ("blue-fitted-shop-medium-dev", base, table, 1),
        ("blue-fitted-shop-strong-dev", base, table, 2),
        ("blue-combined-shop-dev", portfolio / "candidate10.json", table, 1),
    ]
    plan = dict(candidates=[c[0] for c in choices], development=first.as_posix(),
                confirmation=second.as_posix(), ranking="development wins; listed order breaks ties",
                qualify="positive net paired wins on both panels; confirm only one candidate")
    if (directory / "plan.json").exists():
        assert read(directory / "plan.json") == plan
    else:
        write(directory / "plan.json", plan)
    baseline = read(first.parent / "games01.json")
    results = {}
    for name, source, table_path, strength in choices:
        wait_for(source)
        extra = []
        if table_path:
            wait_for(table_path)
            extra = ["--table", str(table_path), "--strength", str(strength)]
        # First candidate is already running in a separately tracked foreground process.
        if name == choices[0][0] and (OUT / name / "plan.json").exists():
            wait_for(OUT / name / "summary.json")
        results[name] = paired(evaluate(name, source, first, extra), baseline)
        write(directory / "development.json", results)
        print(name, results[name], flush=True)
    best = max(results, key=lambda k: results[k]["wins"])
    result = dict(selected=best, development=results[best], qualified=False)
    if results[best]["wins"] > results[best]["baseline"]:
        rows = evaluate("blue-dec03-confirm", OUT / best / "candidate.json", second)
        result["confirmation"] = paired(rows, read(second.parent / "games01.json"))
        result["qualified"] = result["confirmation"]["improved"] > result["confirmation"]["lost"]
    write(directory / "decision.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
