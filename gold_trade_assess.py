"""Compare a learned Gold Stake trade policy with its parent on two fixed seed sets."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".runtime/copyfast/python"))
import numpy as np
from az_campaign import actioncode, read, seeds, sig, write
from achievement_decks import proof
from copy_blue_select import paired
from gold_route import games
from gold_trades import BASE, OUTPUT, actor, guard, offers, ordinary_env
from ladder_finetune import deploy
from ladder_store import encode, sha, verdict
from native_visible import CENTER, J


class TradePolicy:
    def __init__(self, p):
        self.coef = np.array(p["matched_trade"])
        self.margin = p["minimum_gain"]
        self.missing = {CENTER[k] for k in p["missing_at_fit"]}
        self.pending = {}
        self.traded = {}
        self.stats = Counter()

    def choice(self, observation, slot, base):
        i = slot
        e = observation
        phase = int(e.glob_i[i, 0])
        if phase not in (2, 3):
            self.pending.pop(i, None)
            return base
        f = e.glob_f[i]
        stamp = (phase, round(float(f[0])*8), round(float(f[1])*24))
        pending = self.pending.pop(i, None)
        if pending is not None and pending[:3] == stamp:
            ids = e.tok_i[i, :e.n_tokens[i]]
            rows = e.ops[i, :e.n_ops[i]]
            current = tuple(int(x) for x in ids[ids[:,0] == 2,1])
            if current == pending[6]:
                for j, row in enumerate(rows):
                    t = row[1]
                    if row[0] == (8 if phase == 2 else 15) and row[7] == pending[3] and not row[3] and not row[6]:
                        if ids[t, 1] == pending[4] and ids[t, 5] == pending[5]:
                            self.stats["confirmed"] += 1
                            return j
            self.stats["offer_changed"] += 1
        if self.traded.get(i) == stamp:
            return base
        opportunities = offers(e, i, base, self.missing)
        if not opportunities:
            return base
        self.stats["considered"] += 1
        best = max(opportunities, key=lambda op: op[1] @ self.coef)
        if float(best[1] @ self.coef) <= self.margin:
            return base
        self.pending[i], self.traded[i] = best[5], stamp
        self.stats["sold"] += 1
        return best[2]


def evaluate(m, cfg, p, ss):
    n = len(ss)
    e = ordinary_env(cfg, n)
    e.set_seeds(list(range(n)), ss)
    policy = actor(m, p)
    trader = TradePolicy(p)
    active = np.ones(n, bool)
    result = [None]*n
    tapes = [[] for _ in ss]
    missing = set(p["missing_at_fit"])
    for _ in range(1700):
        if not active.any():
            break
        op, cm, dst = guard(e, policy, active, 20)
        before = {}
        for i in np.flatnonzero(active):
            j = trader.choice(e, int(i), int(op[i]))
            if j != op[i]:
                op[i], cm[i], dst[i] = j, 0, 0
            ac = actioncode(e.ops[i, j], cm[i], dst[i])
            tapes[i].append(ac)
            if e.glob_f[i, 0] == 1. and e.glob_f[i, 29] > .5 and e.glob_i[i, 0] == 1:
                before[i] = (e.game(int(i)), ac)
        _, done, tr = e.step(op, cm, dst)
        assert not np.any(tr & active)
        ended = {r[0]:r for r in e.pop_episodes()}
        audit = e.audit_last()
        for i in np.flatnonzero(active & done):
            pr = proof(audit[i], before.get(i))
            w = verdict(pr)
            ep = ended[i]
            assert ep[1] == ss[i] and ep[2:4] == ("b_checkered",8) and ep[5] == bool(w) and not ep[9] and not ep[10]
            held = []
            if w:
                g, ac = before[i]
                g.step(ac)
                assert g.is_terminal() and g.run_won
                held = [v for k,v in g.canonical().items() if k.startswith("jokers.") and k.endswith(".key") and v in J]
                assert len(held) == np.count_nonzero(g.encode(0,False,False,False)["tok_i"][:,0] == 2)
            result[i] = dict(seed=ss[i],back="b_checkered",stake=8,win=w,proof=pr,tape=tapes[i],
                             held_at_win=held,unstamped_at_win=sorted(set(held)&missing),error=False,truncated=False)
            active[i] = False
    assert not active.any() and e.invalid_actions() == 0
    return result, dict(trader.stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--waves",type=int,default=12)
    args = parser.parse_args()
    out = OUTPUT/"assessment"
    out.mkdir(exist_ok=True)
    results = {}
    source = read(BASE/"decision.json")
    parent_round = max(source["results"],key=lambda k:(source["results"][k]["wins"],source["results"][k]["potential_carries"]))
    parent = read(BASE/f"candidate{int(parent_round):02}.json")
    plan = dict(parent=sha(encode(parent)), source=sig(__file__), checkpoints=[args.waves//2,args.waves],
                first=80, second=96, metric="wins followed by potential new gold stickers on a win")
    if (out/"plan.json").exists():
        assert plan==read(out/"plan.json")
    else:write(out/"plan.json",plan)
    m,cfg = deploy(parent)
    for phase, tag, n in [("A","CHECKERED-GOLD-CARRY-DEV-A",80),("B","CHECKERED-GOLD-TRADE-CONFIRM-B",96)]:
        ss = seeds(tag,n)
        ref = BASE/f"dev-{parent_round}.json" if phase=="A" else out/"parent-B.json"
        if not ref.exists():
            rr=games(m,cfg,parent,ss,[parent["gold_route"]],np.zeros(n,int),set(parent["missing_at_fit"]),False)
            write(ref,rr)
        baseline = read(ref)
        assert {r["seed"] for r in baseline}==set(ss)
        checkpoints = plan["checkpoints"] if phase=="A" else [best]
        results[phase] = {}
        for k in checkpoints:
            cp = OUTPUT/f"candidate{k:02}.json"
            while not cp.exists():
                time.sleep(10)
            p = read(cp)
            assert p["trade_training"]["parent"]==plan["parent"] and p["trade_training"]["source"]==sig(ROOT/"gold_trades.py")
            fp=out/f"panel-{phase}-{k}.json"
            if not fp.exists():
                rr,stats=evaluate(m,cfg,p,ss)
                write(fp,rr)
                write(out/f"search-{phase}-{k}.json",stats)
            rr=read(fp)
            result=paired(rr,baseline)
            result.update(potential_carries=sum(len(r["unstamped_at_win"]) for r in rr),
                          baseline_carries=sum(len(r["unstamped_at_win"]) for r in baseline))
            results[phase][k]=result
            write(out/"development.json",results)
            print("Gold trade development",phase,k,result,flush=True)
        if phase=="A":
            best=max(checkpoints,key=lambda k:(results["A"][k]["wins"],results["A"][k]["potential_carries"]))
            if results["A"][best]["wins"]<=results["A"][best]["baseline"]:
                break
    confirmed="B" in results and results["B"][best]["wins"]>results["B"][best]["baseline"]
    write(out/"decision.json",dict(best=best,confirmed=confirmed,results=results))


if __name__=="__main__":
    main()
