"""Calibrate visible joker purchases on the trained Plasma Purple player."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT/".runtime/copyfast/python"))
import numpy as np
from az_campaign import read, seeds, sig, write
from blue_lineup_trade import FIT, Trader
from copy_blue_select import paired
from copy_portfolio import PortfolioActor
from copy_rescue import Rescue
from ladder_checked import run
from ladder_e import Delta
from ladder_finetune import deploy
from ladder_store import encode, sha

OUT = ROOT / "runs/ladder-copy60"


def evaluate(p, ss, quick=False):
    adviser = Trader(p) if "blue_trade" in p else None
    class Shopper(PortfolioActor if quick else Rescue):
        def act(self, env, active):
            op, cm, ds, extra = super().act(env, active)
            if adviser:
                adviser.apply(env, active, op, cm, ds)
            return op, cm, ds, extra
    model, cfg = deploy(p)
    net = Delta()
    net.restore(p["delta"])
    net.eval()
    args = dict(p=p, net=net, stats={})
    if not quick:
        args["cfg"] = cfg
    rows, _ = run(model, cfg, ss, p["w"], 9 if quick else p["guard"], p["level"],
                  len(ss), False, 0, 0 if quick else p["look"], True, stake=6,
                  actor_cls=Shopper, actor_kw=args, skip=True)
    return rows, dict(adviser.stats) if adviser else {}


def train(generation):
    d = OUT / f"stake-6-purple-lineup-{generation:03}"
    d.mkdir(exist_ok=True)
    source = OUT / "stake-6-backbone-first/candidate12.json"
    parent = read(source)
    rng = np.random.default_rng(12990 + generation)
    rules = [[2, .12, .022], [3, .23, .035], [4, .095, .02]] if generation == 1 else [
        [int(rng.integers(1, 6)), round(float(rng.uniform(.025,.50)),4),
         round(float(rng.uniform(.005,.075)),4)] for _ in range(3)]
    plan = dict(trainer=sig(__file__), parent=sig(source), rules=rules, fit=32, validation=[64,80])
    if (d/"plan.json").exists():
        assert read(d/"plan.json") == plan
    else:
        write(d/"plan.json",plan)
    tag = f"PURPLE-PLASMA-LINEUP-{generation}"
    scores = []
    for j, rule in enumerate(rules, 1):
        cfg = dict(settings=rule, source=sig(ROOT/"blue_lineup_trade.py"),
                   value=sig(FIT/"values.json"), capacity=sig(ROOT/".runtime/balatro_market_preview.pyd"))
        p = dict(parent, back="b_plasma", blue_trade=cfg)
        write(d/f"candidate{j:02}.json",p)
        f = d/f"train-{j}.json"
        if not f.exists():
            rows, stats = evaluate(p,seeds(tag+"-FIT",32),quick=True)
            write(d/f"stats-{j}.json",stats)
            write(f,rows)
        rows = read(f)
        scores.append(sum(row["win"]+.007*row["proof"]["before_ante"] for row in rows))
        print("Plasma lineup calibration",generation,j,scores[-1],flush=True)
    best = int(np.argmax(scores))+1
    p = read(d/f"candidate{best:02}.json")
    for f in OUT.glob("stake-6-*/official/protocol.json"):
        if f.parent.parent != d and sha(encode(p)) == read(f).get("candidate_sha256"):
            write(d/"decision.json",dict(best=best,qualified=False,reason="candidate already examined"))
            return
    results = {}
    for label,n in zip(("A","B"),plan["validation"]):
        ss = seeds(tag+"-HELD-"+label,n)
        for path, model in ((d/f"baseline-{label}.json",parent),(d/f"held-{label}-{best}.json",p)):
            if not path.is_file():
                rows, stats = evaluate(model,ss)
                write(path,rows)
                if model is p:
                    write(d/f"stats-{label}.json",stats)
        results[label] = paired(read(d/f"held-{label}-{best}.json"),read(d/f"baseline-{label}.json"))
        write(d/"development.json",results)
        if results[label]["improved"] <= results[label]["lost"]:
            break
    good = len(results)==2 and all(z["improved"]>z["lost"] for z in results.values())
    write(d/"decision.json",dict(best=best,first={str(best):results["A"]},confirm=results.get("B"),qualified=good))


if __name__=="__main__":
    assert sys.argv[1:3]==["b_plasma","6"]
    train(int(sys.argv[3]))
