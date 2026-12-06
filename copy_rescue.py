"""Compare shop decisions through the next boss in fresh, independent possible worlds.

On the real simulation trajectory the only operations are the chosen legal actions.
The extra VecEnv binding batches the hypothetical continuations. Formal tapes are
also replayed with the original simulator in a separate interpreter.
"""
import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".runtime/copyfast/python"))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from az_campaign import az, read, write, sig, seeds, summ
from copy_decisions import env as new_env
from copy_portfolio import PortfolioActor
from copy_session import OUT
from ladder_checked import run
from ladder_e import Delta
from ladder_finetune import deploy
from ladder_store import encode, sha
from native_visible import CENTER


class Rescue(PortfolioActor):
    def __init__(self, *args, cfg, p, net, **kwargs):
        super().__init__(*args, p=p, net=net, **kwargs)
        self.cfg, self.p = cfg, p
        self.fast = PortfolioActor(p["w"], self.core.base, False, np.random.default_rng(95),
                                   0, p=p, net=net, stats={})
        self.last = {}
        self.after_sale = {}
        self.events = Counter()

    def candidates(self, e, i, chosen):
        f = e.glob_f[i]
        ante = round(float(f[0]) * 8)
        phase = int(e.glob_i[i, 0])
        ops = e.ops[i, :e.n_ops[i]]
        kind = int(ops[chosen, 0])
        stamp = (ante, round(float(f[1])*24), phase)
        if phase != 2 or kind != 13 or ante < 2 or f[33] < .5:
            return None
        if f[156] > 1.15 and f[159] > .86:
            return None
        # At most one end-shop comparison per ante. Cash spent threat-hunting
        # when the model already wins the sampled boss has no positive target.
        if self.last.get(i) == ante or f[7] * 25 < 6:
            return None
        ti = e.tok_i[i, :e.n_tokens[i]]
        tf = e.tok_f[i, :len(ti)]
        ops_map = {int(op[1]): j for j,op in enumerate(ops) if op[0]==8 and not op[3] and not op[6]}
        contenders = []
        for j, op in enumerate(ops):
            k, t = int(op[0]), int(op[1])
            if k == 12:
                contenders.append((1.3, j, ("reroll",), None))
            if k == 11 and CENTER["p_buffoon_normal_1"] <= ti[t,1] <= CENTER["p_buffoon_mega_1"]:
                contenders.append((1.1, j, (f"open {op[7]}",), None))
            if k in (8, 9, 10) and t >= 0 and not op[3] and not op[6]:
                word = {8:"buy", 9:"buy_use", 10:"redeem"}[k]
                tail = " 0" if k == 9 else ""
                priority = float(tf[t,26]) + .30 * (ti[t,5] == 1)
                if ti[t,1] in (CENTER["v_grabber"], CENTER["v_nacho_tong"], CENTER["j_mr_bones"]):
                    priority += .8
                contenders.append((priority, j, (f"{word} {op[7]}{tail}",), None))
        sales = [(j,int(op[1])) for j,op in enumerate(ops) if op[0] == 6]
        held = ti[ti[:,0]==2,1].tolist()
        for t in np.flatnonzero((ti[:,0]==4) & (ti[:,1]>=2) & (ti[:,1]<152)):
            if t in ops_map or not sales:
                continue
            elite = ti[t,1] in [CENTER[k] for k in ("j_bull","j_blueprint","j_brainstorm","j_stuntman","j_burglar","j_mr_bones")]
            for j, old in sales:
                if ti[old,1] in (CENTER["j_blueprint"],CENTER["j_brainstorm"],CENTER["j_mr_bones"]):
                    continue
                if f[7]*25 + tf[old,3]*10 - tf[t,2]*10 < f[31]*20 - .01:
                    continue
                prior = float(tf[t,26] + tf[old,26]) + .55*elite
                if prior < .18:
                    continue
                slot = int(ti[t,7])
                old_pos = int(ti[old,7])
                lock = (stamp, held[:old_pos]+held[old_pos+1:], slot, int(ti[t,1]), int(ti[t,5]))
                contenders.append((prior, j, (f"sell_joker {old_pos}",f"buy {slot}"), lock))
        if not contenders:
            return None
        choices = [(chosen, ("end_shop",), None)]
        groups = set()
        for _, j, seq, lock in sorted(contenders, key=lambda x:-x[0]):
            family = seq[0].split()[0]
            if family not in groups:
                groups.add(family)
                choices.append((j, seq, lock))
            if len(choices) == 4:
                break
        self.last[i] = ante
        return (i, ante, stamp[1], choices, e.game(int(i)))

    def trials(self, groups, selections, worlds, name):
        jobs = []
        scores = {}
        for k, ((_, ante, rnd, choices, game), selected) in enumerate(zip(groups,selections)):
            for w in range(worlds):
                sample = game.clone()
                sample.resample_hidden(f"RS-{name}-{ante}-{rnd}-{w}")
                for j in selected:
                    branch = sample.clone()
                    key = (k,j,w)
                    try:
                        for act in choices[j][1]:
                            branch.step(act)
                    except (RuntimeError,ValueError):
                        scores[key] = 0
                        continue
                    if branch.is_terminal():
                        scores[key] = int(branch.run_won)
                    else:
                        jobs.append((key, ante, branch))
        for offset in range(0,len(jobs),144):
            batch = jobs[offset:offset+144]
            n = len(batch)
            imagined = new_env(self.cfg,n,self.p["stake"])
            imagined.install_worlds([r[2] for r in batch])
            initial = np.array([r[1] for r in batch])
            active = np.ones(n,bool)
            for _ in range(420):
                if not active.any():
                    break
                op, cm, ds, _ = self.fast.act(imagined,active)
                _, done, trunc = imagined.step(op,cm,ds)
                assert not np.any(trunc & active)
                endpoints = {r[0]:r for r in imagined.pop_episodes()}
                audit = np.asarray(imagined.audit_last())
                reached = (audit[:,5]>initial) & (audit[:,6]==4) & (audit[:,13]==audit[:,14]+1)
                for i in np.flatnonzero(active & (done|reached)):
                    if done[i]:
                        assert not endpoints[i][9] and not endpoints[i][10]
                        won = bool(endpoints[i][5])
                        assert won == bool(audit[i,9])
                    else:
                        won = bool(reached[i])
                    scores[batch[i][0]] = int(won)
                    active[i] = False
            assert not active.any() and imagined.invalid_actions()==0
        self.events[name+"_continuations"] += len(scores)
        return scores

    def act(self,e,active):
        op, cm, ds, extra = super().act(e,active)
        groups = []
        for i in np.flatnonzero(active):
            i = int(i)
            follow = self.after_sale.pop(i,None)
            if follow:
                stamp, expected, slot, center, ed = follow
                ti = e.tok_i[i,:e.n_tokens[i]]
                now = (round(e.glob_f[i,0]*8), round(e.glob_f[i,1]*24), int(e.glob_i[i,0]))
                if now==stamp and ti[ti[:,0]==2,1].tolist()==expected:
                    for j,row in enumerate(e.ops[i,:e.n_ops[i]]):
                        t = row[1]
                        if row[0]==8 and row[7]==slot and ti[t,1]==center and ti[t,5]==ed:
                            op[i],cm[i],ds[i]=j,0,0
                            self.events["swaps_confirmed"] += 1
                            break
                    continue
            entry = self.candidates(e,i,int(op[i]))
            if entry is not None:
                groups.append(entry)
        if not groups:
            return op,cm,ds,extra
        self.events["decisions"] += len(groups)
        screen, confirm = self.p["rescue_worlds"]
        choices = [list(range(len(g[3]))) for g in groups]
        first = self.trials(groups,choices,screen,"screen")
        finalists, opts = [], []
        for i, which in enumerate(choices):
            count = lambda j:sum(first[i,j,k] for k in range(screen))
            leader = max(which,key=count)
            if leader!=0 and count(leader)>count(0):
                finalists.append(groups[i])
                opts.append([0,leader])
        if finalists:
            second = self.trials(finalists,opts,confirm,"confirm")
            for i,(group,(_,j)) in enumerate(zip(finalists,opts)):
                deltas = [second[i,j,k]-second[i,0,k] for k in range(confirm)]
                if sum(deltas)>=2 and deltas.count(1)>=2*deltas.count(-1)+1:
                    slot,_,_,choices,_=group
                    new,seq,lock=choices[j]
                    op[slot],cm[slot],ds[slot]=new,0,0
                    if lock:
                        self.after_sale[slot]=lock
                    self.events["selected_"+seq[0].split()[0]]+=1
        self.stats.update(self.events)
        return op,cm,ds,extra


def go(m,c,p,panel,batch):
    delta=Delta()
    delta.restore(p["delta"])
    delta.eval()
    stats={}
    rows,_=run(m,c,panel,p["w"],p["guard"],p["level"],batch,False,0,p["look"],True,
               stake=p["stake"],actor_cls=Rescue,actor_kw=dict(p=p,net=delta,cfg=c,stats=stats),skip=True)
    print("Rescue decisions",stats,flush=True)
    return rows


def main():
    q=argparse.ArgumentParser()
    q.add_argument("verb",choices=["dev","gate"])
    q.add_argument("--p",required=True)
    q.add_argument("--out",required=True)
    q.add_argument("--panel")
    a=q.parse_args()
    p=read(a.p)
    if "rescue_worlds" not in p:
        p=dict(p,rescue_worlds=[5,12],rescue_src=sig(__file__),rescue_sim=sig(az.__file__))
    assert p["rescue_src"]==sig(__file__) and p["rescue_sim"]==sig(az.__file__)
    assert p.get("option") and not p.get("build_table")
    d=OUT/a.out
    d.mkdir(exist_ok=False)
    write(d/"candidate.json",p)
    model,cfg=deploy(p)
    if a.verb=="gate":
        from copy_curriculum import registry,source_unchanged
        import copy_decisions
        s,_=registry()
        assert source_unchanged() and p["parent_sha256"]==sig(s.stage(p["stake"]-1)/"frozen/model")
        copy_decisions.play=go
        copy_decisions.gate(s,p["stake"],p,model,cfg,d)
        cmd="""from az_campaign import read,az,sig
from ladder_store import verdict
import sys
p=read(sys.argv[1]); assert sig(az.__file__)==p['engine']
for r in read(sys.argv[2])['games']:
 g=az.Game(r['seed'],'b_plasma',p['stake'],False)
 for a in r['tape']: g.step(a)
 assert g.is_terminal() and g.run_won==bool(verdict(r['proof']))==bool(r['win']) and g.chips==r['proof']['score'] and g.ante==r['proof']['after_ante']
"""
        subprocess.run([sys.executable,"-c",cmd,str(d/"candidate.json"),str(d/"gate.json")],check=True)
        write(d/"upstream-replay.json",dict(n=40,engine=p["engine"],gate=sig(d/"gate.json")))
    else:
        ss=read(a.panel)["seeds"]
        write(d/"plan.json",dict(seeds=ss,sha=sha(encode(p))))
        rows=go(model,cfg,p,ss,len(ss))
        write(d/"games01.json",rows)
        write(d/"summary.json",summ(rows))
        print("Development",summ(rows),flush=True)


if __name__=="__main__":
    main()
