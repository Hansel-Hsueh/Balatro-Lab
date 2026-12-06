"""Paired development of alternate clearing plays on the complete Purple policy."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".runtime/copyfast/python"))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from az_campaign import read, sig, summ, write
from copy_blue_select import paired
from copy_rescue import Rescue
from copy_session import OUT
from ladder_checked import run
from ladder_e import Delta
from ladder_finetune import deploy
from ladder_store import encode, sha
from native_visible import CENTER, E
from native_hand_preview import SEALS
from public_finish import PAYOFF_JOKERS, choose
from sim_public_view import round_view


class Finisher(Rescue):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.relevant = [CENTER[k] for k in PAYOFF_JOKERS]

    def act(self, env, active):
        op, cm, ds, grad = super().act(env, active)
        moves = np.asarray(env.guard_moves(op.tolist(), cm.tolist(), ds.tolist(),
                                          self.p["guard"], self.p["level"]))
        op = moves[:, 0].astype(np.int32)
        cm = moves[:, 1].astype(np.uint32)
        ds = moves[:, 2].astype(np.int32)
        for ix in np.flatnonzero(active & (env.glob_i[:, 0] == 1) & (env.glob_f[:, 154] == 0)):
            i = int(ix)
            row = env.ops[i, op[i]]
            if row[0] != 21 or env.ops_f[i, op[i], 2] < .999:
                continue
            ids = env.tok_i[i, :env.n_tokens[i]]
            held = ids[ids[:, 0] == 2]
            hand = ids[ids[:, 0] == 1]
            if not (np.any(np.isin(held[:, 1], self.relevant)) or np.any(hand[:, 4] == E.index("m_gold"))
                    or np.any(np.isin(hand[:, 6], [SEALS.index("Blue"), SEALS.index("Gold")]))):
                continue
            g = env.game(i)
            view = round_view(g.encode(0, False, False, False), "b_plasma", self.p["stake"])
            if view is None:
                continue
            current = int(row[5]) & 0xffffffff
            options = [int(s.split()[1]) for s in g.legal_codes() if s.startswith("play ")]
            free = max(0, round(float((env.glob_f[i, 12] - env.glob_f[i, 13]) * 2)))
            self.events["finish_checked"] += 1
            chosen = choose(view, current, options, free)
            if chosen != current:
                generic = np.flatnonzero(env.ops[i, :env.n_ops[i], 0] == 3)
                assert len(generic) == 1 and chosen in options
                op[i], cm[i], ds[i] = generic[0], chosen, 0
                self.events["finish_changed"] += 1
        self.stats.update(self.events)
        return op, cm, ds, grad


def evaluate(m, c, p, panel):
    net = Delta()
    net.restore(p["delta"])
    net.eval()
    stats = {}
    rows, _ = run(m, c, panel, p["w"], 0, p["level"], len(panel), False, 0, p["look"], True,
                  stake=p["stake"], actor_cls=Finisher, actor_kw=dict(p=p, net=net, cfg=c, stats=stats), skip=True)
    return rows, stats


def main():
    q = argparse.ArgumentParser()
    q.add_argument("--parent", required=True)
    q.add_argument("--reference", required=True)
    q.add_argument("--out", required=True)
    args = q.parse_args()
    parent = read(args.parent)
    d = OUT / args.out
    d.mkdir(exist_ok=True)
    parts = ["copy_finish.py", "public_finish.py", "native_hand_preview.py", "sim_public_view.py",
             "native_preview/src/finish.rs", ".runtime/balatro_finish_preview.pyd"]
    p = dict(parent, finish_search={f:sig(ROOT / f) for f in parts})
    plan = dict(parent=sha(encode(parent)), candidate=sha(encode(p)), panels=[64, 80],
                reference=args.reference, rules="Confirm positive paired net wins on the second panel.")
    if (d / "plan.json").exists():
        assert plan == read(d / "plan.json")
    else:
        write(d / "candidate.json", p)
        write(d / "plan.json", plan)
    m, c = deploy(p)
    results = {}
    for key, label in [("A", "dev"), ("B", "confirm")]:
        prior = OUT / (args.reference + "-" + label) / "games01.json"
        baseline = read(prior)
        ss = read(OUT / f"stake-{p['stake']}-selection" / f"panel-{key}.json")["seeds"]
        assert set(ss) == {r["seed"] for r in baseline}
        fp = d / (key + "-games.json")
        if not fp.exists():
            rr, stats = evaluate(m, c, p, ss)
            write(fp, rr)
            write(d / (key + "-metrics.json"), dict(**summ(rr), search=stats))
        results[key] = paired(read(fp), baseline)
        write(d / "development.json", results)
        print("Clearing hand comparisons", key, results[key], flush=True)
        if results[key]["improved"] <= results[key]["lost"]:
            break
    write(d / "decision.json", dict(results=results, confirmed="B" in results and
          results["B"]["improved"] > results["B"]["lost"]))


if __name__ == "__main__":
    main()
