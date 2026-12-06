"""Learn when one visible shop decision changes the outcome of a full game."""
from collections import Counter
from functools import lru_cache
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if __name__ == "__main__" and sys.argv[1:2] in (["gold"], ["purple"]):
    sys.path.insert(0, str(ROOT / ".runtime/copyfast/python"))
import numpy as np
from az_campaign import az, actioncode, make_env, read, seeds, sig, write
from copy_blue_select import paired
from copy_session import OUT
from ladder_finetune import deploy
from ladder_store import encode, sha, verdict
from shop_loss_risk import GOLD, KNOBS, NativeShopping, Shopping, corpus, features, sigmoid

CUTOFFS = [.015, .055, .10]
KINDS = ("save_reroll", "save_purchase", "extra_reroll", "purchase", "exchange")


def paths(domain):
    if domain == "purple":
        return (OUT/"stake-6-backbone-first/candidate12.json", OUT/"stake-6-risk-shopping/risk-fit.json", OUT/"stake-6-matched-spend")
    return GOLD/"checkered-route-1/candidate08.json", GOLD/"checkered-risk-shopping/risk-fit.json", GOLD/"checkered-matched-spend"


@lru_cache(None)
def binding(domain):
    _, risk, _ = paths(domain)
    return dict(source=sig(__file__), proposals=sig(ROOT/"shop_loss_risk.py"), risk=sig(risk),
                training_runner=sig(ROOT/"gold_trades.py"), scoring=sig(ROOT/"market_assess.py"), domain=domain)


def portal(domain):
    risk = read(paths(domain)[1])
    return Shopping(dict(shop_risk=dict(source=binding(domain)["proposals"], weights=risk["weights"],
                                         settings=[.12, 5, 1, .10])))


def proposal(d, choice, core):
    ops=d["ops"][:int(d["n_ops"])]; f=d["glob_f"]
    if f[33]<.5 or int(ops[choice,0]) not in (8,12,13):
        return None
    ids=d["tok_i"][:int(d["n_tokens"])]; vals=d["tok_f"][:len(ids)]
    held=ids[:,0]==2
    exit_index=np.flatnonzero(ops[:,0]==13)
    if not len(exit_index):
        return None
    current=int(ops[choice,0]); target=0; follow=None; item=None
    risk=float(sigmoid(features(d)@core.beta))
    if current in (8,12):
        target=int(exit_index[0]);kind="save_reroll" if current==12 else "save_purchase"
        if current==8:
            item=int(ops[choice,1])
            if not (ids[item,0]==4 and 2<=ids[item,1]<152 and ops[choice,3]==0 and ops[choice,6]==0):
                return None
    else:
        core.spent.clear();core.pending.clear()
        target=core.step(d,0,choice)
        if target==choice:
            return None
        action=int(ops[target,0]);follow=core.pending.pop(0,None)
        kind={12:"extra_reroll",8:"purchase",6:"exchange"}[action]
        if action==8:item=int(ops[target,1])
        elif follow:
            matches=np.flatnonzero((ids[:,0]==4)&(ids[:,7]==follow[1])&(ids[:,1]==follow[2]))
            if len(matches)!=1:return None
            item=int(matches[0])
    price=float(f[14])*5 if item is None else float(vals[item,2])*10
    sale=int(ops[target,1]) if follow else None
    gain=float(vals[item,26]) if item is not None else 0.
    if sale is not None:
        price-=float(vals[sale,3])*10;gain+=float(vals[sale,26])
    rank=-core.beta[-150+int(ids[item,1])-2] if item is not None else 0.
    cash=float(f[7])*25
    state=np.asarray([1.,float(f[0]),risk,min(cash,80)/25.,min(max(0,cash-price),60)/25.,
                      float(f[11]),float(f[10]-f[11]),float(np.clip(f[155],-3,3)),float(np.clip(f[158],-3,3)),
                      price/10.,gain,float(rank),float(sum(vals[held,18])),float(f[0])*risk])
    one=np.asarray([float(name==kind) for name in KINDS])
    x=np.r_[state,one,np.outer(one,state[[1,2,3,6,8,9,10,11]]).ravel()]
    return target,follow,kind,x


class Conditional(Shopping):
    def __init__(self,p):
        cfg=p["paired_spend"];domain=cfg["binding"]["domain"]
        assert cfg["binding"]==binding(domain)
        self.core=portal(domain);self.pending={};self.spent={};self.stats=Counter()
        self.coef=np.asarray(cfg["weights"]);self.minimum=cfg["minimum"]

    def step(self,d,i,choice):
        ops=d["ops"][:int(d["n_ops"])];f=d["glob_f"]
        stamp=(round(float(f[0])*8),round(float(f[1])*24))
        follow=self.pending.pop(i,None)
        if follow:
            ids=d["tok_i"][:int(d["n_tokens"])];held=ids[:,0]==2
            when,slot,key,edition,remaining=follow
            if when==stamp and tuple(ids[held,1])==remaining:
                for j,r in enumerate(ops):
                    t=int(r[1])
                    if r[0]==8 and r[7]==slot and ids[t,1]==key and ids[t,5]==edition:
                        self.stats["completed_exchange"]+=1
                        return j
        if self.spent.get(i)==stamp:return choice
        candidate=proposal(d,choice,self.core)
        if candidate is None:return choice
        j,follow,kind,x=candidate
        if x@self.coef<=self.minimum:return choice
        self.stats[kind]+=1;self.spent[i]=stamp
        if follow:self.pending[i]=follow
        return j


class NativeConditional(NativeShopping):
    def __init__(self,p):
        self.policy=Conditional(p)

    def act(self,v,action,reason):
        new,why=super().act(v,action,reason)
        return (new,"paired_shop_outcome") if new!=action else (new,why)


def cases(domain,base,total):
    pool={row["seed"]:row for file in corpus(domain) for row in read(file)}
    order=sorted(pool,key=lambda s:hashlib.sha256(("paired-shop-positions/"+s).encode()).digest())
    found=0;core=portal(domain);counter=Counter()
    for seed in order:
        row=pool[seed];g=az.Game(seed,base.get("back","b_plasma"),base["stake"],False)
        seen=[];rng=np.random.default_rng(int(hashlib.sha256(seed.encode()).hexdigest()[:16],16))
        for command in row["tape"]:
            if command in ("reroll","end_shop") or command.startswith("buy "):
                obs=g.encode(0,False,True,False);ops=obs["ops"][:int(obs["n_ops"])]
                match=[j for j,k in enumerate(ops[:,0]) if k in (8,12,13) and actioncode(ops[j],0,0)==command]
                if len(match)==1:
                    option=proposal(obs,match[0],core)
                    if option is not None:
                        j,follow,kind,x=option
                        proposed=[actioncode(ops[j],0,0)]
                        if follow:proposed.append(f"buy {int(follow[1])}")
                        key=(kind,int(g.ante))
                        seen.append((key,float(rng.random()),g.clone(),command,proposed,x))
            g.step(command)
        assert g.is_terminal() and bool(g.run_won)==bool(row["win"]) and g.chips==row["proof"]["score"]
        if seen:
            key,_,root,move,other,x=min(seen,key=lambda k:(counter[k[0]],k[1]))
            counter[key]+=1;found+=1
            yield root,dict(seed=seed,kind=key[0],ante=key[1],incumbent=move,options=[dict(actions=other,features=x.tolist())])
        if found==total:return
    raise RuntimeError(f"only found {found} complete natural cases")


def plasma_outcome(model,cfg,p,jobs):
    from achievement_decks import proof
    from copy_portfolio import PortfolioActor
    from ladder_e import Delta
    n=len(jobs);e=make_env(cfg,num_envs=n,seed=25911,backs=["b_plasma"],stakes=[6],endless=False,max_ante=8,
                threads=4,snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip=True)
    e.install_worlds([world for _,world in jobs])
    head=Delta();head.restore(p["delta"]);head.eval()
    actor=PortfolioActor(p["w"],model,False,np.random.default_rng(4431),0,p=p,net=head,stats={})
    active=np.ones(n,bool);result={}
    for _ in range(1500):
        if not active.any():break
        op,cm,ds,_=actor.act(e,active)
        move=np.asarray(e.guard_moves(op.tolist(),cm.tolist(),ds.tolist(),6,1))
        op,cm,ds=move[:,0].astype(np.int32),move[:,1].astype(np.uint32),move[:,2].astype(np.int32)
        snap={}
        for i in np.flatnonzero(active&(e.glob_f[:,0]==1)&(e.glob_f[:,29]>.5)&(e.glob_i[:,0]==1)):
            snap[i]=e.game(int(i)),actioncode(e.ops[i,op[i]],cm[i],ds[i])
        _,done,tr=e.step(op,cm,ds);assert not np.any(active&tr)
        episodes={r[0]:r for r in e.pop_episodes()};last=e.audit_last()
        for i in np.flatnonzero(active&done):
            pr=proof(last[i],snap.get(i));win=int(verdict(pr));ep=episodes[i]
            assert bool(win)==ep[5] and not ep[9] and not ep[10]
            result[jobs[i][0]]=win,0,pr["before_ante"];active[i]=False
    assert not active.any() and e.invalid_actions()==0
    return result


def endpoints(domain,model,cfg,p,wave,positions,worlds):
    from gold_trades import outcome_batch
    todo=[];results={}
    def drain():
        if domain=="gold":
            results.update(outcome_batch(model,cfg,p,todo,set(p["missing_at_fit"])))
        else:
            results.update(plasma_outcome(model,cfg,p,todo))
        todo.clear()
    for i,(root,row) in enumerate(positions):
        for k in range(worlds):
            sampled=root.clone();sampled.resample_hidden(f"MATCHED-SPEND-{domain}-{wave}-{i}-{k}")
            for j,actions in enumerate(([row["incumbent"]],row["options"][0]["actions"])):
                branch=sampled.clone()
                for action in actions:
                    assert action in branch.legal_codes()
                    branch.step(action)
                todo.append(((i,k,j),branch))
                if len(todo)==64:drain()
    if todo:drain()
    rows=[]
    for i,(_,row) in enumerate(positions):
        row["branches"]=[[results[i,k,j] for j in (0,1)] for k in range(worlds)]
        rows.append(row)
    return rows


def evaluate(p,ss,quick=False):
    adviser=Conditional(p)
    if "gold_route" in p:
        from market_assess import regular_games
        return regular_games(p,ss,quick=quick,after_guard=adviser)
    from copy_portfolio import PortfolioActor
    from copy_rescue import Rescue
    from ladder_checked import run
    from ladder_e import Delta
    class ShopActor(PortfolioActor if quick else Rescue):
        def act(self,env,active):
            op,cm,ds,extra=super().act(env,active)
            adviser.apply(env,active,op,cm,ds,"b_plasma",p["stake"])
            return op,cm,ds,extra
    model,cfg=deploy(p);head=Delta();head.restore(p["delta"]);head.eval()
    kw=dict(p=p,net=head,stats={})
    if not quick:kw["cfg"]=cfg
    rows,_=run(model,cfg,ss,p["w"],9 if quick else p["guard"],p["level"],len(ss),False,0,0 if quick else p["look"],True,
               stake=p["stake"],actor_cls=ShopActor,actor_kw=kw,skip=True)
    return rows,dict(adviser.stats)


def train(domain,smoke):
    from itertools import islice
    from gold_trades import fit
    from gold_route import games as gold_games
    src,risk,d=paths(domain);p=read(src);m,c=deploy(p)
    if smoke:
        positions=list(cases(domain,p,3));rows=endpoints(domain,m,c,p,0,positions,2)
        print("Verified full matched futures",domain,[(r["kind"],r["branches"]) for r in rows],flush=True)
        return
    d.mkdir(exist_ok=True);plan=dict(binding=binding(domain),parent=sha(encode(p)),waves=12,positions=24,worlds=4,
                    cutoffs=CUTOFFS,selection_games=96,inputs={f.relative_to(ROOT).as_posix():sig(f) for f in corpus(domain)})
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    stream=cases(domain,p,plan["waves"]*plan["positions"]);records=[]
    for wave in range(plan["waves"]):
        positions=list(islice(stream,plan["positions"]));assert len(positions)==plan["positions"]
        out=d/f"wave{wave+1:02}.json"
        if not out.exists():write(out,endpoints(domain,m,c,p,wave,positions,plan["worlds"]))
        rr=read(out);assert [r["seed"] for r in rr]==[r["seed"] for _,r in positions]
        records.extend(rr)
        print("Matched shop futures",domain,wave+1,len(records),flush=True)
    weights,held=fit(records);write(d/"fit.json",held)
    ranks={};ss=seeds("PAIRED-SPEND-TRAIN-"+domain,plan["selection_games"])
    training=set(read(risk)["training_seeds"]);assert not training.intersection(ss)
    for j,q in enumerate(CUTOFFS,1):
        candidate=dict(p,paired_spend=dict(binding=binding(domain),weights=weights,minimum=q,fit=sig(d/"fit.json")))
        cp=d/f"candidate{j:02}.json"
        if cp.exists():assert read(cp)==candidate
        else:write(cp,candidate)
        f=d/f"train-{j}.json"
        if not f.exists():
            rows,stats=evaluate(candidate,ss,True);write(f,rows);write(d/f"stats-{j}.json",stats)
        ranks[j]=sum(r["win"] for r in read(f))
    best=max(ranks,key=ranks.get);candidate=read(d/f"candidate{best:02}.json");held={}
    for label,n in (("A",64 if domain=="purple" else 80),("B",80 if domain=="purple" else 96)):
        if domain=="purple":
            panel=read(OUT/"stake-6-selection"/f"panel-{label}.json")["seeds"]
            ref=OUT/("stake-6-backbone-12-dev" if label=="A" else "stake-6-backbone-12-confirm")/"games01.json"
        else:
            panel=seeds("CHECKERED-GOLD-CARRY-DEV-A" if label=="A" else "MATCHED-SPEND-CONFIRM-GOLD",n)
            ref=GOLD/"checkered-route-1/dev-8.json" if label=="A" else d/"parent-B.json"
            if not ref.exists():write(ref,gold_games(m,c,p,panel,[p["gold_route"]],np.zeros(n,int),set(p["missing_at_fit"]),False))
        assert not (training|set(ss)).intersection(panel)
        f=d/f"held-{label}.json"
        if not f.exists():
            rows,stats=evaluate(candidate,panel);write(f,rows);write(d/f"stats-{label}.json",stats)
        held[label]=paired(read(f),read(ref));write(d/"development.json",held)
        print("Matched spend validation",domain,label,held[label],flush=True)
        if held[label]["improved"]<=held[label]["lost"]:break
    b=held.get("B");write(d/"decision.json",dict(best=best,results=held,qualified=bool(b and b["improved"]>b["lost"])))


if __name__=="__main__":
    assert sys.argv[1] in ("gold","purple")
    train(sys.argv[1],"--smoke" in sys.argv[2:])
