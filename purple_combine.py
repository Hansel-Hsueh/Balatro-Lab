"""Train compatible combinations of independently studied improvements on a stronger frozen core."""
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
from achievement_decks import check_gate,inventory,proof,stage_path
from achievement_gate import certified
from achievement_skip import NoAutomaticSkip
from az_campaign import ROOT,actioncode,make_env,read,seeds,sig,write
from blue_build_value import base_actor,Controller
from blue_recovery import reference
from copy_blue_select import paired
from ladder_store import encode,sha,verdict
from native_visible import T

FAMILIES={"purple_first_tag":"tag","purple_planets":"shop","purple_search":"shop","purple_swap":"shop","purple_farm":"hand"}
CORE=("w","lowrank","budget","guard","phase_choices","phase_experts","vote_rules","blue_value")


def source_options(st):
    best={}
    for key,family in FAMILIES.items():
        d=st/(key.replace("_","-")+"-1");f=d/"decision.json"
        if not f.exists():continue
        choice=read(f);k=choice.get("best");a=choice.get("first",{}).get(str(k));b=choice.get("confirm") or {}
        if not a or a["improved"]+a["lost"]<2:continue
        gain=a["improved"]-a["lost"]+b.get("improved",0)-b.get("lost",0)
        if gain<0:continue
        file=d/f"candidate{int(k):02}.json";p=read(file)
        if key not in p:continue
        rank=(gain/(a["n"]+b.get("n",0)),a["wins"]/a["n"])
        if family not in best or rank>best[family][0]:
            best[family]=(rank,dict(key=key,file=file.relative_to(ROOT).as_posix(),hash=sig(file),start=1,end=1 if family=="tag" else 8))
    return [best[k][1] for k in ("tag","shop","hand") if k in best]


def core_file(st):
    from purple_league import EXTERNAL
    options=[]
    for f in (st/"summary.json",*st.glob("*/summary.json")):
        cp=f.parent/"candidate.json"
        if not f.is_file() or not cp.exists():continue
        p=read(cp);s=read(f)
        if any(p.get(k) for k in EXTERNAL if k not in FAMILIES) or p.get("purple_combine"):continue
        if s.get("replayed")==40:options.append((s["wins"],str(cp),cp))
    if options:return max(options)[-1]
    from purple_league import donor_pool
    return donor_pool(st.parent.name,int(st.name[6:]))[0]


def identity(p):
    data={k:p[k] for k in CORE if k in p}
    if p.get("purple_combine"):
        overlay=[]
        for part in p["purple_combine"]["components"]:
            q=read(ROOT/part["file"]);overlay.append([part["key"],part["start"],part["end"],q[part["key"]]])
    else:
        overlay=[[k,1,1 if FAMILIES[k]=="tag" else 8,p[k]] for k in FAMILIES if k in p]
    return sha(encode([data,sorted(overlay,key=lambda x:x[0])]))


def validate(p):
    assert p["purple_combine"]["source"]==sig(__file__)
    parts=p["purple_combine"]["components"];assert 0<len(parts)<=3
    assert len({FAMILIES[part["key"]] for part in parts})==len(parts)
    for part in parts:
        f=(ROOT/part["file"]).resolve()
        assert f.is_relative_to(ROOT/"runs/achievement-decks") and sig(f)==part["hash"] and 1<=part["start"]<=part["end"]<=8


class Composite:
    def __init__(self,p):
        validate(p);self.p=p;self.tag=None;self.engines=[]
        for part in p["purple_combine"]["components"]:
            key=part["key"];q=dict(p);q[key]=read(ROOT/part["file"])[key]
            if key=="purple_first_tag":
                from purple_first_tag import validate as tag_validate
                tag_validate(q);self.tag=q;continue
            if key=="purple_planets":
                from purple_planets import PlanetPlan as Adviser
            elif key=="purple_farm":
                from purple_farm import Hands as Adviser
            elif key=="purple_swap":
                from purple_swap_policy import Exchanges as Adviser
            else:
                from purple_public_policy import ConfirmedSearch as Adviser
            self.engines.append((part["start"],part["end"],Adviser(q)))

    def native(self,v,cmd,why):
        if self.tag:
            from purple_first_tag import native
            cmd,why=native(self.tag,v,cmd,why)
        for start,end,engine in self.engines:
            if start<=v["ante"]<=end:cmd,why=engine.native(v,cmd,why)
        return cmd,why

    def apply(self,e,active,op,cm,ds,t):
        if self.tag and t==0:
            take={T.index(k)+1 for k in self.tag["purple_first_tag"]["take"]}
            for i in np.flatnonzero(active&np.isin(e.glob_i[:,5],list(take))):
                opts=np.flatnonzero(e.ops[i,:e.n_ops[i],0]==1)
                if len(opts)==1:op[i],cm[i],ds[i]=opts[0],0,0
        antes=np.rint(e.glob_f[:,0]*8)
        for start,end,engine in self.engines:
            selected=active&(antes>=start)&(antes<=end)
            if selected.any():engine.apply(e,selected,op,cm,ds)


def evaluate(p,panel):
    a,c=base_actor(p);program=Composite(p)
    if program.tag and "budget" not in p:
        for head in a.actors if hasattr(a,"actors") else [a]:head.m=NoAutomaticSkip(head.m)
    if "blue_value" in p:a=Controller(a,p)
    n=len(panel);e=make_env(c,num_envs=n,seed=51583,backs=[p["back"]],stakes=[p["stake"]],endless=False,max_ante=8,
            threads=3,snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip="budget" in p or program.tag is not None)
    e.set_seeds(list(range(n)),panel);active=np.ones(n,bool);rows=[None]*n;tapes=[[] for _ in panel]
    for t in range(1600):
        if not active.any():break
        op,cm,ds,_=a.act(e,active)
        if "budget" in p:
            out=np.asarray(e.guard_moves(op.tolist(),cm.tolist(),ds.tolist(),p["guard"],1))
            op,cm,ds=out[:,0].astype(np.int32),out[:,1].astype(np.uint32),out[:,2].astype(np.int32)
        program.apply(e,active,op,cm,ds,t);snap={}
        for i in np.flatnonzero(active):
            code=actioncode(e.ops[i,op[i]],cm[i],ds[i]);tapes[i].append(code)
            if e.glob_f[i,0]==1 and e.glob_f[i,29]>.5 and e.ops[i,op[i],0]==6:snap[i]=e.game(int(i)),code
        _,done,tr=e.step(op,cm,ds);assert not np.any(active&tr)
        ends={r[0]:r for r in e.pop_episodes()};last=e.audit_last()
        for i in np.flatnonzero(active&done):
            pr=proof(last[i],snap.get(i));win=verdict(pr);r=ends[i]
            assert r[1]==panel[i] and r[2:4]==(p["back"],p["stake"]) and r[5]==win and not r[9] and not r[10]
            rows[i]=dict(seed=panel[i],stake=p["stake"],back=p["back"],win=win,proof=pr,error=False,truncated=False,tape=tapes[i]);active[i]=False
    assert not active.any() and not e.invalid_actions()
    return rows


def train(back,stake):
    from purple_league import actual
    if max(inventory()[back],default=0)+1!=stake or certified(back,stake)[0]>=24:return
    st=stage_path(back,stake);_,base=check_gate(back,stake);d=st/"purple-combine-1";d.mkdir(exist_ok=True)
    pf=d/"plan.json"
    if not pf.exists():
        parts=source_options(st);assert parts
        core=core_file(st);ref=reference(st)
        layouts=[]
        for amount in range(len(parts),0,-1):
            for subset in combinations(parts,amount):layouts.append(list(subset))
        late=[dict(m,start=4) if m["key"]!="purple_first_tag" else m for m in parts]
        if late not in layouts:layouts.append(late)
        write(pf,dict(source=sig(__file__),base=core.relative_to(ROOT).as_posix(),base_hash=sig(core),
                reference=ref.relative_to(ROOT).as_posix(),ref_hash=sig(ref),layouts=layouts,panels=[40,64,80]))
    plan=read(pf);cp=ROOT/plan["base"];ref=ROOT/plan["reference"];assert sig(cp)==plan["base_hash"] and sig(ref)==plan["ref_hash"] and sig(__file__)==plan["source"]
    raw=read(cp);p={k:base[k] for k in ("back","stake","source","engine","parent","backbone")};p["initial_attempt"]=sha(encode(base))
    p.update({k:raw[k] for k in (*CORE,"budget_source","phase_source","vote_source") if k in raw})
    issued={identity(read(q.parent/"candidate.json")) for q in st.rglob("protocol.json") if q.parent!=d and (q.parent/"candidate.json").exists()}
    tag=f"PURPLE-STACK-{back}-{stake}"
    exclusion=d/"prior-seeds.json"
    if not exclusion.exists():
        used=set();parents={cp.parent}
        for layout in plan["layouts"]:
            for part in layout:
                parents.add((ROOT/part["file"]).parent)
                if part["key"] in ("purple_search","purple_swap"):
                    from purple_branch_fit import OUT
                    used.update(read(OUT/"fit.json")["training_seeds"])
        for folder in parents:
            for pattern in ("games[0-9]*.json","train-*.json","held-*.json","baseline-*.json","prior-seeds.json","positions.json"):
                for f in folder.glob(pattern):
                    v=read(f)
                    if isinstance(v,dict):used.update(v.get("training_seeds",[]))
                    elif isinstance(v,list):used.update(r if isinstance(r,str) else r["seed"] for r in v if isinstance(r,str) or isinstance(r,dict) and "seed" in r)
        for suffix,n in zip(("-FIT","-A","-B"),plan["panels"]):
            cohort=set(seeds(tag+suffix,n));assert not cohort&used;used.update(cohort)
        write(exclusion,sorted(used))
    scores={}
    for j,layout in enumerate(plan["layouts"],1):
        cand=dict(p,purple_combine=dict(source=sig(__file__),components=layout))
        if identity(cand) in issued:continue
        fp=d/f"candidate{j:02}.json";write(fp,cand);f=d/f"train-choice-{j}.json"
        if not f.exists():write(f,evaluate(cand,seeds(tag+"-FIT",40)))
        scores[j]=sum(r["win"]+.005*r["proof"]["before_ante"] for r in read(f))
    if not scores:
        write(d/"decision.json",dict(qualified=False,best=0,first={},confirm=None,reason="all possible policies already examined"));return
    j=max(scores,key=scores.get);winner=read(d/f"candidate{j:02}.json");held={};changed=0
    for label,n in zip(("A","B"),plan["panels"][1:]):
        ss=seeds(tag+"-"+label,n);f=d/f"held-{label}-{j}.json";b=d/f"baseline-{label}.json"
        if not b.exists():write(b,actual(read(ref),ss))
        if not f.exists():write(f,evaluate(winner,ss))
        rr=read(f);baseline=read(b);r=paired(rr,baseline);held[label]=r;write(d/"development.json",held)
        old={w["seed"]:w["tape"] for w in baseline};changed+=sum(w["tape"]!=old[w["seed"]] for w in rr)
        if r["improved"]<=r["lost"]:break
    good=len(held)==2 and changed>=8 and all(r["improved"]>r["lost"] for r in held.values())
    write(d/"decision.json",dict(qualified=good,best=j,first={str(j):held["A"]},confirm=held.get("B"),changed=changed))
    if good and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,d.name,evaluate)


if __name__=="__main__":train(sys.argv[1],int(sys.argv[2]))
