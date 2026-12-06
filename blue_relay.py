"""Fit a stage-specific selection of previously successful players to public round and shop conditions."""
from pathlib import Path
import sys
import numpy as np
from achievement_decks import check_gate,inventory,stage_path,proof
from achievement_gate import certified
from az_campaign import ROOT,Actor,actioncode,make_env,read,seeds,sig,write
from blue_build_value import Controller,base_actor
from copy_blue_select import paired
from ladder_store import encode,sha,verdict

# Reference, an economic shop policy, a winning blue-stake combat policy, and the Painted market specialist.
ROUTES=[[0]*8,[1,1,1,1,1,0,0,0],[1,1,3,3,3,0,0,0],[0,1,1,3,3,2,2,2],
        [1,3,1,1,3,0,2,2],[0,3,3,3,3,2,0,2],[1,1,3,1,0,2,0,0],[0,1,0,3,1,0,2,0],
        [0,0,3,3,3,2,2,0],[1,3,3,1,3,3,2,2],[0,3,0,1,0,3,0,2],[1,1,3,3,3,2,3,3]]


def files(back,stake):
    st=stage_path(back,stake);choices=[]
    for f in [st/"summary.json",*st.glob("*/summary.json")]:
        if not f.is_file():continue
        q=read(f);fp=f.parent/"candidate.json"
        if not fp.exists() or q.get("replayed")!=40:continue
        p=read(fp)
        if "blue_relay" in p and fp==st/"candidate.json":
            return [ROOT/x["file"] for x in p["blue_relay"]["experts"]]
        if any(k in p for k in ("blue_hand_order","blue_relay","market_student","public_guard","round_policy","tag_weights","adaptive_market","specialist_source")):continue
        choices.append((q["wins"],fp==st/"candidate.json",str(fp)))
    if not choices:raise ValueError(f"No supported reference for {back}/{stake}")
    origin=Path(max(choices)[2])
    donor_paths=[stage_path("b_erratic",4)/"econ-transfer-1/candidate.json",
                 stage_path("b_magic",5)/"focused-1/candidate.json",
                 stage_path("b_painted",4)/"blue-build-1/candidate.json"]
    for f in donor_paths:
        assert read(f.parent.parent/"native-win.json")["candidate_sha256"]==sha(encode(read(f)))
    return [origin,*donor_paths]


def validate(p):
    cfg=p["blue_relay"];assert cfg["source"]==sig(__file__)
    assert len(cfg["route"])==8 and all(type(x) is int and 0<=x<4 for x in cfg["route"])
    assert len(cfg["experts"])==4
    experts=[]
    for entry in cfg["experts"]:
        path=(ROOT/entry["file"]).resolve()
        assert path.is_relative_to(ROOT/"runs/achievement-decks") and sig(path)==entry["hash"]
        q=read(path);assert "blue_relay" not in q
        experts.append(dict(q,back=p["back"],stake=p["stake"]))
    return experts


def bucket(phase,ante,hands,discards,money,jokers):
    return np.where(phase==0,0,np.where(phase==2,np.where(jokers<3,1,np.where((money<20)&(ante<6),2,3)),
             np.where(phase==3,4,np.where(ante<3,5,np.where((hands<=1)|(ante>=6),7,6)))))


class MaskSkip:
    def __init__(self,model):self.model=model

    def __getattr__(self,key):return getattr(self.model,key)

    def encode(self,obs,T=None,O=None):
        cls,tok,emb,logits=self.model.encode(obs,T=T,O=O)
        return cls,tok,emb,logits.masked_fill(obs.ops[:,:,0]==1,-1.e8)


class Relay:
    def __init__(self,p):
        self.experts=validate(p);self.actors=[]
        for q in self.experts:
            a,self.cfg=base_actor(q)
            if "budget" not in q:
                for head in a.actors if hasattr(a,"actors") else [a]:head.m=MaskSkip(head.m)
            if "blue_value" in q:a=Controller(a,q)
            self.actors.append(a)
        self.guards=np.array([q.get("guard",0) if "budget" in q else 0 for q in self.experts],dtype=int)


class NativeRelay:
    def __init__(self,p):
        from achievement_native import DeckPlayer
        self.controllers=[DeckPlayer(q) for q in validate(p)]
        self.route=p["blue_relay"]["route"]

    def act(self,v):
        phase={"BLIND_SELECT":0,"SELECTING_HAND":1,"SHOP":2,"ROUND_EVAL":4}.get(v["state"],3)
        state=int(bucket(phase,v["ante"],v["hands"],v["discards"],v["money"],len(v.get("jokers") or [])))
        action,why=self.controllers[self.route[state]].act(v)
        return action,"blue_relay_"+str(self.route[state])+"_"+why


def simulate(p,panel,routes=None,assign=None,full=True):
    relay=Relay(p);routes=np.asarray(routes if routes is not None else [p["blue_relay"]["route"]],int)
    if assign is None:assign=np.zeros(len(panel),int)
    result=[];back,stake=p["back"],p["stake"]
    for offset in range(0,len(panel),96):
        ss=panel[offset:offset+96];n=len(ss);group=assign[offset:offset+n]
        e=make_env(relay.cfg,num_envs=n,seed=15380,backs=[back],stakes=[stake],endless=False,max_ante=8,threads=4,
                   snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip=True)
        e.set_seeds(list(range(n)),ss);active=np.ones(n,bool);rows=[None]*n;tapes=[[] for _ in ss]
        for _ in range(1800):
            if not active.any():break
            f=e.glob_f;slots=bucket(e.glob_i[:,0],np.rint(f[:,0]*8),np.rint(f[:,5]*5),np.rint(f[:,6]*5),
                                    np.rint(f[:,7]*25),np.rint(f[:,11]*5));choice=routes[group,slots]
            # obtain legal fillers also for auto-reset slots
            op,cm,ds,_=relay.actors[0].act(e,active&(choice==0))
            for j in (1,2,3):
                take=active&(choice==j)
                if take.any():
                    a,b,c,_=relay.actors[j].act(e,take)
                    op[take],cm[take],ds[take]=a[take],b[take],c[take]
            guard=relay.guards[choice]
            for level in np.unique(guard[active]):
                if not level:continue
                select=active&(guard==level)&(e.glob_i[:,0]==1)
                if select.any():
                    moves=np.asarray(e.guard_moves(op.tolist(),cm.tolist(),ds.tolist(),int(level) if full else 6,1))
                    op[select]=moves[select,0];cm[select]=moves[select,1];ds[select]=moves[select,2]
            snap={}
            for i in np.flatnonzero(active):
                row=e.ops[i,op[i]]
                if full or (e.glob_f[i,0]==1 and e.glob_f[i,29]>.5 and row[0]==6):
                    raw=actioncode(row,cm[i],ds[i])
                    if full:tapes[i].append(raw)
                    if e.glob_f[i,0]==1 and e.glob_f[i,29]>.5 and row[0]==6:snap[i]=e.game(int(i)),raw
            _,done,tr=e.step(op,cm,ds);assert not np.any(tr&active)
            ends={r[0]:r for r in e.pop_episodes()};last=e.audit_last()
            for i in np.flatnonzero(active&done):
                pr=proof(last[i],snap.get(i));win=verdict(pr);v=ends[i]
                assert win==v[5] and v[1]==ss[i] and v[2:4]==(back,stake) and not v[9] and not v[10]
                rows[i]=dict(back=back,stake=stake,seed=ss[i],option=int(group[i]),win=win,proof=pr,error=False,truncated=False)
                if full:rows[i]["tape"]=tapes[i]
                active[i]=False
        assert not active.any() and e.invalid_actions()==0
        result.extend(rows)
    return result


def evaluate(p,ss):return simulate(p,ss)


def prototype(base,paths):
    parent=sha(encode(base))
    q={k:base[k] for k in ("back","stake","source","engine","backbone","w","parent")}
    q.update(initial_attempt=parent,blue_relay=dict(source=sig(__file__),experts=[dict(file=f.relative_to(ROOT).as_posix(),hash=sig(f)) for f in paths],
                                                 route=ROUTES[0]))
    return q


def variant(p,route):
    return dict(p,blue_relay=dict(p["blue_relay"],route=list(map(int,route))))


def fit_options(p,ss,routes,file):
    if not file.exists():
        ids=np.tile(np.arange(len(routes)),len(ss))
        rows=simulate(p,[s for s in ss for _ in routes],routes,ids,False);write(file,rows)
    rows=read(file)
    return [sum(r["win"]+.015*min(8,r["proof"]["before_ante"]) for r in rows if r["option"]==j) for j in range(len(routes))]


def child(p,d):
    plan=dict(source=sig(__file__),seed_model=sha(encode(p)),groups=48,rounds=3)
    if (d/"blue-transfer-plan.json").exists():assert read(d/"blue-transfer-plan.json")==plan
    else:write(d/"blue-transfer-plan.json",plan)
    for t in range(3):
        cp=d/f"candidate{t+1:02}.json"
        if cp.exists():p=read(cp);continue
        route=p["blue_relay"]["route"];r=[route]
        for k in (1+t,5+t):
            for expert in range(4):
                if expert!=route[k]:
                    v=route.copy();v[k]=expert;r.append(v)
        ss=seeds(f"BLUE-CHILD-{p['back']}-{p['stake']}-{t}",48)
        scores=fit_options(p,ss,r,d/f"games{t+1:02}.json")
        p=variant(p,r[int(np.argmax(scores))]);write(cp,p)
    return p


def train(back,stake):
    if max(inventory().get(back,{}),default=0)+1!=stake or stake>5 or certified(back,stake)[0]>=24:return
    st=stage_path(back,stake);d=st/"blue-relay-1";d.mkdir(exist_ok=True);_,base=check_gate(back,stake)
    paths=files(back,stake);p=prototype(base,paths);anchor=base["blue_relay"]["route"] if "blue_relay" in base else ROUTES[0]
    routes=list(dict.fromkeys(tuple(r) for r in [anchor,*ROUTES]));first_n=40
    plan=dict(model=sha(encode(p)),source=sig(__file__),fit=[first_n,64],stages=[64,80],routes=[list(v) for v in routes],reference=list(anchor))
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    ss=seeds(f"BLUE-RELAY-SCHOOL-{back}-{stake}-A",first_n)
    scores=fit_options(p,ss,routes,d/"train-initial.json")
    best=int(np.argmax(scores));rank=np.argsort(-np.asarray(scores),kind="stable").tolist()[:4]
    finalists=[routes[j] for j in rank]
    route=routes[best]
    for i in (0,2,3,6,7):
        # Compare one local change with the selected group of successful policies.
        donor=routes[rank[1]][i] if routes[rank[1]][i]!=route[i] else (route[i]+1)%4
        v=list(route);v[i]=donor
        if tuple(v) not in finalists:finalists.append(tuple(v))
    print("Paired relay training",back,stake,rank,flush=True)
    ss=seeds(f"BLUE-RELAY-SCHOOL-{back}-{stake}-B",64)
    sc=fit_options(p,ss,finalists,d/"train-finalists.json")
    selected=int(np.argmax(sc));choose=finalists[selected];pnew=variant(p,choose);write(d/"candidate01.json",pnew)
    if choose==tuple(anchor):
        write(d/"decision.json",dict(best=1,qualified=False,confirm=None,first={},reason="incumbent selected on fresh training panel"));return
    held={};confirm=None
    for label,n in zip(("A","B"),plan["stages"]):
        ss=seeds(f"BLUE-RELAY-VALIDATE-{back}-{stake}-{label}",n);ref=d/f"baseline-{label}.json"
        if not ref.exists():write(ref,evaluate(variant(p,anchor),ss))
        f=d/f"held-{label}-1.json"
        if not f.exists():write(f,evaluate(pnew,ss))
        held[label]=paired(read(f),read(ref));write(d/"development.json",held)
        print("Independent relay",back,stake,label,held[label],flush=True)
        if label=="A" and held[label]["improved"]<=held[label]["lost"]:break
        if label=="B":confirm=held[label]
    a=held["A"];absolute=bool(confirm and a["wins"]*5>=3*a["n"] and confirm["wins"]*5>=3*confirm["n"] and
        a["wins"]+confirm["wins"]>a["baseline"]+confirm["baseline"])
    good=bool(confirm and (confirm["improved"]>confirm["lost"] or absolute))
    write(d/"decision.json",dict(best=1,first={"1":a},confirm=confirm,qualified=good,absolute_target=absolute,selection_plan=sig(d/"plan.json")))
    if good and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,folder=d.name,alternative=evaluate)


if __name__=="__main__":train(sys.argv[1],int(sys.argv[2]))
