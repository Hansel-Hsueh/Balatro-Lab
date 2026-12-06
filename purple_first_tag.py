"""Learn the value of skipping the first small blind from matched complete games per visible tag."""
from collections import defaultdict
import sys
import numpy as np
from achievement_decks import check_gate,inventory,proof,stage_path
from achievement_gate import certified
from achievement_skip import NoAutomaticSkip
from az_campaign import ROOT,actioncode,az,make_env,read,seeds,sig,write
from blue_build_value import Controller,base_actor
from blue_opening import anchor
from copy_blue_select import paired
from ladder_store import encode,sha,verdict
from native_visible import T


TAGS=tuple("tag_uncommon tag_rare tag_foil tag_holo tag_polychrome tag_investment tag_coupon tag_charm tag_economy tag_skip".split())


def validate(p):
    conf=p["purple_first_tag"]
    assert conf["source"]==sig(__file__) and set(conf["take"])<=set(TAGS)


def native(p,v,action,why):
    if v["state"]!="BLIND_SELECT" or v["ante"]!=1 or v["round"]!=0 or action not in ("select","skip"):
        return action,why
    blinds=v["blinds"]
    if blinds and blinds[0]["status"]=="Select" and blinds[0].get("tag") in p["purple_first_tag"]["take"] and "skip" in v["legal"]:
        return "skip","matched_opening_tag"
    return action,why


def games(p,cohort,forced=None):
    validate(p)
    cfg=p["purple_first_tag"]
    take={T.index(t)+1 for t in cfg["take"]}
    actor,c=base_actor(p)
    if "budget" not in p:
        for head in (actor.actors if hasattr(actor,"actors") else [actor]):
            head.m=NoAutomaticSkip(head.m)
    if "blue_value" in p:actor=Controller(actor,p)
    out=[]
    for off in range(0,len(cohort),80):
        ss=cohort[off:off+80];n=len(ss)
        e=make_env(c,num_envs=n,seed=932141,backs=[p["back"]],stakes=[p["stake"]],endless=False,max_ante=8,
                   threads=3,snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip=True)
        e.set_seeds(list(range(n)),ss)
        active=np.ones(n,bool);rows=[None]*n;tapes=[[] for _ in ss]
        for step in range(1800):
            if not active.any():break
            op,cm,ds,_=actor.act(e,active)
            if step==0:
                assert np.all(e.glob_i[:,0]==0) and np.all(e.glob_f[:,1]==0)
                for i in range(n):
                    tag=int(e.glob_i[i,5]);force=forced[off+i] if forced is not None else (1 if tag in take else None)
                    if force is not None:
                        opts=np.flatnonzero(e.ops[i,:e.n_ops[i],0]==force)
                        assert len(opts)==1
                        op[i],cm[i],ds[i]=opts[0],0,0
            if "budget" in p:
                mv=np.asarray(e.guard_moves(op.tolist(),cm.tolist(),ds.tolist(),p["guard"],1))
                op,cm,ds=mv[:,0].astype(np.int32),mv[:,1].astype(np.uint32),mv[:,2].astype(np.int32)
            snap={}
            for i in np.flatnonzero(active):
                ac=actioncode(e.ops[i,op[i]],cm[i],ds[i]);tapes[i].append(ac)
                if e.glob_f[i,0]==1 and e.glob_f[i,29]>.5 and e.ops[i,op[i],0]==6:snap[i]=(e.game(int(i)),ac)
            _,done,tr=e.step(op,cm,ds);assert not np.any(active&tr)
            last=e.audit_last();eps={r[0]:r for r in e.pop_episodes()}
            for i in np.flatnonzero(done&active):
                pr=proof(last[i],snap.get(i));w=verdict(pr);ep=eps[i]
                assert ep[1]==ss[i] and ep[2:4]==(p["back"],p["stake"]) and ep[5]==w and not ep[9] and not ep[10]
                rows[i]=dict(seed=ss[i],back=p["back"],stake=p["stake"],win=w,proof=pr,error=False,truncated=False,tape=tapes[i])
                active[i]=False
        assert not active.any() and e.invalid_actions()==0
        out.extend(rows)
    return out


def train(back,stake):
    if max(inventory()[back],default=0)+1!=stake or certified(back,stake)[0]>=24:return
    st=stage_path(back,stake);d=st/"purple-first-tag-1";d.mkdir(exist_ok=True)
    _,base=check_gate(back,stake);ref=anchor(st)
    if ref is None:
        write(d/"decision.json",dict(best=0,qualified=False,reason="no compatible parent"));return
    pf=d/"plan.json";label=f"PURPLE-TAG-PAIRS-{back}-{stake}"
    if not pf.exists():
        q=read(ref)
        if any(k in q for k in ("blue_opening","blue_draw","blue_trade","purple_planets","purple_first_tag")):
            write(d/"decision.json",dict(best=0,qualified=False,reason="parent has a separate action controller"));return
        buckets=defaultdict(list)
        for seed in seeds(label+"-TRAIN",3000):
            data=az.Game(seed,back,stake,False).encode(0,False,False,False)
            tag=T[int(data["glob_i"][5])-1]
            if tag in TAGS and len(buckets[tag])<16:buckets[tag].append(seed)
            if sum(map(len,buckets.values()))==16*len(TAGS):break
        assert all(len(buckets[t])==16 for t in TAGS)
        write(pf,dict(source=sig(__file__),reference=ref.relative_to(ROOT).as_posix(),hash=sig(ref),
                      training=dict(buckets),panels=[64,80],rule="positive on both paired halves, at least two net training wins; independent paired gain on both panels"))
    plan=read(pf);ref=ROOT/plan["reference"]
    assert sig(__file__)==plan["source"] and sig(ref)==plan["hash"]
    p=dict(read(ref),initial_attempt=sha(encode(base)),purple_first_tag=dict(source=sig(__file__),take=[]))
    ss=[s for t in TAGS for s in plan["training"][t]]
    for k in range(0,len(ss),32):
        f=d/f"train-{k//32:02}.json"
        if not f.exists():
            batch=[s for s in ss[k:k+32] for _ in range(2)]
            write(f,games(p,batch,[0,1]*(len(batch)//2)))
    rows=[r for f in sorted(d.glob("train-*.json")) for r in read(f)]
    chosen=[];results={}
    for i,t in enumerate(TAGS):
        rr=rows[i*32:(i+1)*32]
        delta=[int(b["win"])-int(a["win"]) for a,b in zip(rr[::2],rr[1::2])]
        assert all(a["tape"][0]=="select" and b["tape"][0]=="skip" and a["seed"]==b["seed"] for a,b in zip(rr[::2],rr[1::2]))
        results[t]=[sum(delta[:8]),sum(delta[8:])]
        if min(results[t])>0:chosen.append(t)
    write(d/"training-result.json",results)
    if not chosen:
        write(d/"decision.json",dict(best=0,qualified=False,reason="no tag improved both training halves"));return
    winner=dict(p,purple_first_tag=dict(p["purple_first_tag"],take=chosen))
    write(d/"candidate01.json",winner)
    held={};used=set(ss)
    for group,n in zip(("A","B"),plan["panels"]):
        panel=seeds(label+"-"+group,n);assert not set(panel)&used;used.update(panel)
        for f,model in ((d/f"baseline-{group}.json",p),(d/f"held-{group}-1.json",winner)):
            if not f.exists():write(f,games(model,panel))
        held[group]=paired(read(d/f"held-{group}-1.json"),read(d/f"baseline-{group}.json"));write(d/"development.json",held)
        if held[group]["improved"]<=held[group]["lost"]:break
    good=len(held)==2 and all(r["improved"]>r["lost"] for r in held.values())
    write(d/"decision.json",dict(best=1,qualified=good,first={"1":held["A"]},confirm=held.get("B")))
    if good and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,d.name,games)


if __name__=="__main__":train(sys.argv[1],int(sys.argv[2]))
