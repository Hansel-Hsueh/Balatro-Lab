"""Train public phase routes on the next unlocked stake of each unfinished deck."""
import sys
from pathlib import Path
import numpy as np
from achievement_decks import check_gate, inventory, stage_path
from achievement_gate import certified
from az_campaign import ROOT, read, seeds, sig, write
from blue_benchmark import runner
from blue_recovery import reference
from blue_relay import ROUTES, evaluate, files, fit_options, prototype, variant
from copy_blue_select import paired
from ladder_store import encode, sha


def routes_for(start, generation):
    rng = np.random.default_rng(70841 + generation)
    options = [tuple(start)]
    if generation == 1:
        options.extend(tuple(r) for r in ROUTES)
        options.extend((expert,) * 8 for expert in range(1, 4))
    else:
        for changes in (1, 1, 2, 2, 3, 3, 4, 4, 6, 8):
            r = list(start)
            for i in rng.choice(8, changes, replace=False):
                r[i] = (r[i] + int(rng.integers(1, 4))) % 4
            options.append(tuple(r))
    return list(dict.fromkeys(options))


def train(back, stake, generation):
    if max(inventory()[back], default=0) + 1 != stake or certified(back, stake)[0] >= 24:
        return
    st = stage_path(back, stake)
    d = st / f"purple-relay-{generation:03}"
    d.mkdir(exist_ok=True)
    _, base = check_gate(back, stake)
    pf = d / "plan.json"
    if not pf.exists():
        donors = files(back, stake)
        model = prototype(base, donors)
        start = list(base.get("blue_relay", {}).get("route", ROUTES[0]))
        if generation > 1:
            previous = d.with_name(f"purple-relay-{generation - 1:03}")
            start = read(previous / "candidate01.json")["blue_relay"]["route"]
        ref = reference(st)
        plan = dict(back=back, stake=stake, generation=generation, model=model,
                    reference=ref.relative_to(ROOT).as_posix(), reference_hash=sig(ref),
                    routes=routes_for(start, generation), panels=[32, 48, 64, 80],
                    trainer=sig(__file__))
        write(pf, plan)
    plan = read(pf)
    assert plan["trainer"] == sig(__file__)
    model = plan["model"]
    ref = ROOT / plan["reference"]
    assert sig(ref) == plan["reference_hash"]
    routes = plan["routes"]
    tag = f"PURPLE-RELAY-{back}-{stake}-{generation}"
    a, b, c, e = plan["panels"]
    scores = fit_options(model, seeds(tag + "-FIT", a), routes, d / "train-initial.json")
    ranking = sorted(range(len(routes)), key=lambda j: -scores[j])[:4]
    finalists = [routes[j] for j in ranking]
    scores = fit_options(model, seeds(tag + "-SELECT", b), finalists, d / "train-finalists.json")
    route = finalists[int(np.argmax(scores))]
    winner = variant(model, route)
    write(d / "candidate01.json", winner)
    def reject(reason):
        write(d / "decision.json", dict(best=1, first={}, confirm=None, qualified=False, reason=reason))
    for q in st.rglob("protocol.json"):
        if q.parent == d or not (q.parent/"candidate.json").exists():
            continue
        old = read(q.parent/"candidate.json")
        if old.get("blue_relay") == winner["blue_relay"]:
            reject("identical route already formally examined")
            return
    # A constant route implements its single donor exactly, even when the wrapper and hashes differ.
    if len(set(route)) == 1:
        from blue_benchmark import behavior
        donor = read(ROOT / model["blue_relay"]["experts"][route[0]]["file"])
        if any(behavior(read(q.parent / "candidate.json")) == behavior(donor)
               for q in st.rglob("protocol.json") if q.parent != d and (q.parent/"candidate.json").exists()):
            reject("single donor already formally examined on this stake")
            return
    result = {}
    for label, n in (("A", c), ("B", e)):
        cohort = seeds(tag + "-HELD-" + label, n)
        baseline = d / f"baseline-{label}.json"
        held = d / f"held-{label}-1.json"
        if not baseline.exists():
            write(baseline, runner(read(ref), cohort))
        if not held.exists():
            write(held, evaluate(winner, cohort))
        result[label] = paired(read(held), read(baseline))
        write(d / "development.json", result)
        print(back, stake, generation, label, result[label], flush=True)
        if result[label]["improved"] <= result[label]["lost"]:
            break
    good = len(result) == 2 and all(r["improved"] > r["lost"] for r in result.values())
    write(d / "decision.json", dict(best=1, first={"1":result["A"]}, confirm=result.get("B"), qualified=good))
    if good and certified(back, stake)[0] < 24:
        from achievement_budget_gate import qualify
        qualify(back, stake, d.name, evaluate)


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
