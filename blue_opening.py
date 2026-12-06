"""Use paired shop continuation values while a deck still has an empty joker slot."""
from collections import Counter
from functools import lru_cache
import sys
import numpy as np
from achievement_decks import check_gate,inventory,proof,stage_path
from achievement_gate import certified
from az_campaign import ROOT,actioncode,make_env,read,seeds,sig,write
from blue_build_value import Controller,base_actor
from blue_opening_fit import OUT,options
from copy_blue_select import paired
from ladder_store import encode,sha,verdict
from shop_loss_risk import NativeShopping,PUBLIC_FIELDS

RULES=[(.015,2),(.045,1),(.085,1)]


@lru_cache(None)
def weights(path,digest):
    file=(ROOT/path).resolve()
    assert file==OUT/"values.json" and sig(file)==digest
    data=read(file);assert data["source"]==sig(ROOT/"blue_opening_fit.py")
    from blue_opening_fit import ANTE_FIT
    plan=OUT/"plan.json"
    assert sig(plan)==data["plan"] and read(plan)["prior"]==sig(ANTE_FIT/"values.json")
    return np.asarray(data["weights"])


def validate(p):
    att=p["blue_opening"];assert att["source"]==sig(__file__)
    return weights(att["file"],att["hash"])


class Opening:
    def __init__(self,p):
        self.beta=validate(p);self.limit,self.count=p["blue_opening"]["rule"];self.back=p["back"]
        self.spent={};self.pending={};self.stats=Counter()

    def step(self,obs,i,choice):
        ops=obs["ops"];f=obs["glob_f"];k=ops[choice,0]
        if k not in (8,11,12,13):return choice
        stamp=round(float(f[0])*8),round(float(f[1])*24)
        prev,n=self.spent.get(i,(None,0))
        if stamp!=prev:n=0
        if n>=self.count:return choice
        moves=options(obs,self.back)
        if len(moves)<2:return choice
        reference=actioncode(ops[choice],0,0)
        if reference not in moves:return choice
        self.stats["eligible"]+=1
        ranked=[(x@self.beta,code,j) for code,(j,x,kind) in moves.items()]
        val,code,j=max(ranked,key=lambda item:(item[0],item[1]==reference))
        if j==choice or val-moves[reference][1]@self.beta<=self.limit:return choice
        self.spent[i]=stamp,n+1;self.stats["changes"]+=1;self.stats[code.split()[0]]+=1
        return j

    def apply(self,env,active,op,cm,ds):
        for i in np.flatnonzero(active&(env.glob_i[:,0]==2)):
            obs={k:getattr(env,k)[i] for k in PUBLIC_FIELDS}
            j=self.step(obs,int(i),int(op[i]))
            if j!=op[i]:op[i],cm[i],ds[i]=j,0,0


class NativeOpening(NativeShopping):
    def __init__(self,p):self.policy=Opening(p)

    def act(self,v,action,why):
        new,reason=super().act(v,action,why)
        return (new,"matched_early_shop") if new!=action else (new,reason)


def anchor(st):
    choices=[]
    for f in [st/"summary.json",*st.glob("*/summary.json")]:
        if not f.exists():continue
        q=read(f);fp=f.parent/"candidate.json"
        if not fp.exists() or q.get("replayed")!=40:continue
        p=read(fp)
        if any(k in p for k in ("blue_relay","blue_hand_order","tag_weights","market_student","public_guard","adaptive_market","round_policy","specialist_source")):continue
        if "blue_opening" in p and fp!=st/"candidate.json":continue
        assert q["candidate_sha256"]==sha(encode(p))
        choices.append((q["wins"],fp==st/"candidate.json",str(fp)))
    if not choices:return None
    from pathlib import Path
    return Path(max(choices)[2])


def run(p,cohort,adviser):
    actor,c=base_actor(p);back,stake=p["back"],p["stake"]
    if "blue_value" in p:actor=Controller(actor,p)
    n=len(cohort);e=make_env(c,num_envs=n,seed=78853,backs=[back],stakes=[stake],endless=False,max_ante=8,
        threads=4,snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip="budget" in p)
    e.set_seeds(list(range(n)),cohort);active=np.ones(n,bool);out=[None]*n;tapes=[[] for _ in cohort]
    for _ in range(1600):
        if not active.any():break
        op,cm,ds,_=actor.act(e,active)
        if "budget" in p:
            r=np.asarray(e.guard_moves(op.tolist(),cm.tolist(),ds.tolist(),p["guard"],1))
            op,cm,ds=r[:,0].astype(np.int32),r[:,1].astype(np.uint32),r[:,2].astype(np.int32)
        if adviser:adviser.apply(e,active,op,cm,ds)
        snap={}
        for i in np.flatnonzero(active):
            cmd=actioncode(e.ops[i,op[i]],cm[i],ds[i]);tapes[i].append(cmd)
            if e.glob_f[i,0]==1 and e.glob_f[i,29]>.5 and e.ops[i,op[i],0]==6:snap[i]=(e.game(int(i)),cmd)
        _,done,tr=e.step(op,cm,ds);assert not np.any(tr&active)
        end={r[0]:r for r in e.pop_episodes()};last=e.audit_last()
        for i in np.flatnonzero(active&done):
            pr=proof(last[i],snap.get(i));win=verdict(pr);ep=end[i]
            assert bool(win)==ep[5] and ep[1]==cohort[i] and ep[2:4]==(back,stake) and not ep[9] and not ep[10]
            out[i]=dict(seed=cohort[i],back=back,stake=stake,win=win,proof=pr,tape=tapes[i],error=False,truncated=False)
            active[i]=False
    assert not active.any() and not e.invalid_actions()
    return out,dict(adviser.stats) if adviser else {}


def evaluate(p,ss):
    return run(p,ss,Opening(p) if "blue_opening" in p else None)[0]


def train(back,stake):
    if stake>5 or max(inventory().get(back,{}),default=0)+1!=stake or certified(back,stake)[0]>=24:return
    st=stage_path(back,stake);d=st/"blue-opening-1";d.mkdir(exist_ok=True);_,initial=check_gate(back,stake)
    fp=anchor(st)
    if fp is None:
        write(d/"decision.json",dict(best=0,first={},confirm=None,qualified=False,reason="no compatible trained incumbent"));return
    base=read(fp);vf=OUT/"values.json"
    plan=dict(source=sig(__file__),parent=sig(fp),public_fit=sig(vf),settings=[list(x) for x in RULES],fit_games=64,dev=[64,80])
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    ss=seeds(f"BLUE-OPENING-SELECT-{back}-{stake}",64);ranks=[]
    for j,rule in enumerate(RULES,1):
        cfg=dict(source=plan["source"],file=vf.relative_to(ROOT).as_posix(),hash=plan["public_fit"],rule=list(rule))
        cand=dict(base,initial_attempt=sha(encode(initial)),blue_opening=cfg);cp=d/f"candidate{j:02}.json"
        if cp.exists():assert read(cp)==cand
        else:write(cp,cand)
        f=d/f"train-{j}.json"
        if not f.exists():
            rows,stats=run(cand,ss,Opening(cand));write(f,rows);write(d/f"stats-{j}.json",stats)
        ranks.append(sum(r["win"] for r in read(f)))
    best=int(np.argmax(ranks))+1;cand=read(d/f"candidate{best:02}.json");held={};confirm=None
    for label,n in zip(("A","B"),plan["dev"]):
        panel=seeds(f"BLUE-OPENING-VALIDATE-{back}-{stake}-{label}",n);ref=d/f"baseline-{label}.json"
        assert not set(panel)&set(ss)
        if not ref.exists():write(ref,evaluate(base,panel))
        f=d/f"held-{label}-{best}.json"
        if not f.exists():
            rows,stats=run(cand,panel,Opening(cand));write(f,rows);write(d/f"stats-{label}.json",stats)
        held[label]=paired(read(f),read(ref));write(d/"development.json",held)
        print("Early shop",back,stake,label,held[label],flush=True)
        if label=="B":confirm=held[label]
        if label=="A" and held[label]["improved"]<=held[label]["lost"]:break
    a=held["A"];absolute=bool(confirm and a["wins"]*5>=3*a["n"] and confirm["wins"]*5>=3*confirm["n"] and
        a["wins"]+confirm["wins"]>a["baseline"]+confirm["baseline"])
    good=bool(confirm and (confirm["improved"]>confirm["lost"] or absolute))
    write(d/"decision.json",dict(best=best,first={str(best):a},confirm=confirm,qualified=good,absolute_target=absolute,selection_plan=sig(d/"plan.json")))
    if good and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,folder=d.name,alternative=evaluate)


if __name__=="__main__":train(sys.argv[1],int(sys.argv[2]))
