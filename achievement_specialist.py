"""Deck-specific low-rank policy training after a failed all-deck qualification."""
import argparse
import os
from pathlib import Path
import secrets
import time

os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import torch

from achievement_decks import check_gate, episodes as initial_episodes, inventory, proof, stage_path
from az_campaign import Actor, ROOT, actioncode, az, make_env, read, seeds, sig, write
from ladder_finetune import Specialist, deploy, learnmodel, optimizer_data, pack, update
from ladder_store import encode, sha, verdict
from copy_blue_select import paired


class ShopPolicy:
    def __init__(self, model):
        self.model=model

    def __getattr__(self, name):
        return getattr(self.model,name)

    def encode(self,o,T=None,O=None):
        cls,tok,oe,logits=self.model.encode(o,T=T,O=O)
        l=logits.clone()
        kind=o.ops[:,:l.shape[1],0]
        f=o.glob_f
        for i in torch.where((kind==1).any(-1))[0].tolist():
            ix=torch.where(o.tok_i[i,:,0]==9)[0]
            tag=int(o.glob_i[i,6 if len(ix)>1 and o.tok_f[i,ix[1],2]>.5 else 5])
            a=round(float(f[i,0])*8)
            cash=float(f[i,7])*25
            bonus=-14.
            if tag==7 and a<=3 and cash<40:bonus=3.
            elif tag==24 and 20<=cash<=75:bonus=2.4
            elif a==1 and tag in (4,5,6,13,17,21):bonus=1.2
            elif tag==3 and a<=4 and f[i,11]>=.65:bonus=.9
            start=torch.where(kind[i]==0)[0][0]
            l[i,kind[i]==1]=l[i,start]+bonus
        target=o.ops[:,:l.shape[1],1].clamp(0,o.tok_f.shape[1]-1)
        items=o.tok_f[torch.arange(len(l))[:,None],target]
        risk=(1.1-f[:,159,None]).clamp(0,1.1)*(f[:,33,None]>.5)
        cash=f[:,7,None]*25
        shop=(o.glob_i[:,0]==2)[:,None]
        l+=shop*risk*((kind==12)*(cash>=11)*1.8-(kind==13)*(cash>=7)*1.4+
                      ((kind==8)|(kind==9))*items[:,:,26].clamp(-1,2)*1.1+
                      (kind==11)*(f[:,11,None]<.64)*1.1)
        return cls,tok,oe,l


class DeckActor(Specialist):
    def __init__(self, model, p, train, key):
        self.base=model
        self.wrap=ShopPolicy(model)
        self.p=p
        Actor.__init__(self,p["w"],self.wrap,train,np.random.default_rng(key))

    def __del__(self):
        pass


def play(model,c,p,ss,train=False,key=1):
    n=len(ss)
    deck,stake=p["back"],p["stake"]
    e=make_env(c,num_envs=n,seed=96526,backs=[deck],stakes=[stake],endless=False,max_ante=8,
               threads=5,snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip=True)
    e.set_seeds(list(range(n)),ss)
    actor=DeckActor(model,p,train,key)
    active=np.ones(n,bool)
    traces=[[] for _ in ss]
    tapes=[[] for _ in ss]
    ret=np.zeros((n,4))
    result=[None]*n
    while active.any():
        op,cm,ds,extra=actor.act(e,active)
        v=np.asarray(e.guard_moves(op.tolist(),cm.tolist(),ds.tolist(),5 if train else p["guard"],1))
        op=v[:,0].astype(np.int32);cm=v[:,1].astype(np.uint32);ds=v[:,2].astype(np.int32)
        selected=e.ops[np.arange(n),op]
        checkpoints={}
        for i in np.flatnonzero(active):
            ac=actioncode(selected[i],cm[i],ds[i])
            if not train:tapes[i].append(ac)
            if e.glob_f[i,0]==1 and e.glob_f[i,29] and selected[i,0]==6:
                checkpoints[i]=(e.game(int(i)),ac)
        _,done,trunc=e.step(op,cm,ds)
        episodes={r[0]:r for r in e.pop_episodes()}
        q=np.asarray(e.audit_last())
        assert not np.any(trunc&active)
        for i in np.flatnonzero(active):
            a=q[i]
            boss_clear=bool(a[2] and a[6]==4 and a[13]==a[14]+1 and a[5]>a[0])
            win=float(a[9] and boss_clear and a[0]==8)
            delta=min(1.,a[7]/max(1,a[3]))-min(1.,a[4]/max(1,a[3]))
            parts=(win,.04*float(boss_clear and a[0]<8),.002*max(0.,delta)*float(a[12]),0.)
            ret[i]+=parts
            x=extra.get(i) if not v[i,3] else None
            if train and (x is not None or any(parts)):
                traces[i].append((int(a[0]),int(a[1]),x,parts))
            if done[i]:
                ep=episodes[i]
                assert ep[1]==ss[i] and ep[2]==deck and ep[3]==stake and not ep[9] and not ep[10]
                pr=proof(a.tolist(),checkpoints.get(i))
                passed=verdict(pr)
                assert passed==int(ep[5])==ret[i,0]
                result[i]=dict(seed=ss[i],win=passed,ret=ret[i].tolist(),ante=int(a[0]),
                               proof=pr,back=deck,stake=stake,error=False,truncated=False)
                if not train:result[i]["tape"]=tapes[i]
                active[i]=False
    assert e.invalid_actions()==0
    return result,traces


def candidate_key(p):
    return sha(encode(p))


def train(d,p,rounds):
    plan=dict(start=candidate_key(p),rounds=rounds,batch=144,checkpoints=[rounds//2,rounds],
              learning_rate=.00031,source=sig(__file__),tag=f"GENERIC-LR-{p['back']}-{p['stake']}-01")
    if (d/"training-plan.json").exists():
        assert read(d/"training-plan.json")==plan
    else:
        write(d/"training-plan.json",plan)
    last=max((int(f.stem[9:]) for f in d.glob("candidate[0-9]*.json")),default=0)
    if last==rounds:return
    if last:p=read(d/f"candidate{last:02}.json")
    m,c,params=learnmodel(p)
    optimizer=torch.optim.AdamW(params.values(),lr=plan["learning_rate"],weight_decay=.004)
    if last:optimizer.load_state_dict(torch.load(d/f"opt{last:02}.pt",weights_only=True))
    for i in range(last,rounds):
        start=time.monotonic()
        actor,c=deploy(p)
        rows,trace=play(actor,c,p,seeds(plan["tag"],144,i*144),True,71539+i)
        stats=update(m,params,optimizer,optimizer_data(trace,rows),i+1200,6000)
        p=dict(p,lowrank=pack(params),training=dict(round=i+1,n=(i+1)*144))
        write(d/f"games{i+1:02}.json",rows)
        write(d/f"metrics{i+1:02}.json",dict(**stats,wins=sum(r["win"] for r in rows)))
        torch.save(optimizer.state_dict(),d/f"opt{i+1:02}.pt")
        write(d/f"candidate{i+1:02}.json",p)
        print("Specialist training",p["back"],p["stake"],i+1,sum(r["win"] for r in rows),"/144",
              round(time.monotonic()-start,1),"s",flush=True)


def panel(d,label,model_config,ss,prior=False):
    rowfile=d/(label+".json")
    if rowfile.exists():
        rows=read(rowfile)
        assert {r["seed"] for r in rows}==set(ss)
        return rows
    m,c=deploy(model_config)
    if prior:
        rows=initial_episodes(m,c,model_config,ss)[0]
    else:
        rows=play(m,c,model_config,ss)[0]
    write(rowfile,rows)
    print("Panel",label,sum(r["win"] for r in rows),"/",len(ss),flush=True)
    return rows


def qualify(d,p):
    path=d/"protocol.json"
    if not path.exists():
        used=set()
        for f in d.glob("*.json"):
            if f.name.startswith(("games","dev","confirm","baseline")):
                data=read(f)
                if isinstance(data,list):used.update(r["seed"] for r in data)
        for base in (ROOT/"runs/achievement-decks",ROOT/".runtime/copy60/ladder",ROOT/".runtime/ladder_private"):
            for f in base.rglob("protocol.json"):
                used.update(read(f).get("seeds",[]))
        ss=set()
        while len(ss)<40:
            key="".join(secrets.choice("23456789ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(8))
            if key not in used:ss.add(key)
        write(d/"candidate.json",p)
        write(path,dict(sha256=candidate_key(p),back=p["back"],stake=p["stake"],seeds=sorted(ss),minimum=24,
                        before_wins=inventory().get(p["back"],{})))
    prot=read(path)
    assert candidate_key(p)==prot["sha256"]
    rows=panel(d,"formal-tapes",p,prot["seeds"])
    for r in rows:
        g=az.Game(r["seed"],p["back"],p["stake"],False)
        for code in r["tape"]:g.step(code)
        assert g.is_terminal() and g.run_won==bool(verdict(r["proof"]))==bool(r["win"])
        assert g.ante==r["proof"]["after_ante"] and g.chips==r["proof"]["score"]
        r["replayed"]=True
    wins=sum(r["win"] for r in rows)
    write(d/"gate.json",rows)
    write(d/"summary.json",dict(back=p["back"],stake=p["stake"],wins=wins,n=40,replayed=40,
                                minimum=24,candidate_sha256=candidate_key(p)))
    print("Specialist gate",wins,"/40",flush=True)


def main():
    q=argparse.ArgumentParser()
    q.add_argument("back")
    q.add_argument("stake",type=int)
    q.add_argument("--rounds",type=int,default=20)
    a=q.parse_args()
    count,base=check_gate(a.back,a.stake)
    assert count<24
    parent=stage_path(a.back,a.stake)
    d=parent/"specialist-1"
    d.mkdir(exist_ok=True)
    p=dict(base,lowrank="",guard=20,specialist_source=sig(__file__),
           initial_attempt=candidate_key(base),algorithm="generic deck specialist")
    train(d,p,a.rounds)
    develop=seeds(f"GENERIC-HELD-{a.back}-{a.stake}-A",64)
    confirm=seeds(f"GENERIC-HELD-{a.back}-{a.stake}-B",80)
    original=panel(d,"baseline-dev",base,develop,True)
    scores={}
    for i in [a.rounds//2,a.rounds]:
        h=read(d/f"candidate{i:02}.json")
        scores[i]=paired(panel(d,f"dev-{i}",h,develop),original)
    best=max(scores,key=lambda i:scores[i]["wins"])
    outcome=dict(first=scores,best=best,qualified=False)
    if scores[best]["wins"]>scores[best]["baseline"]:
        h=read(d/f"candidate{best:02}.json")
        original=panel(d,"baseline-confirm",base,confirm,True)
        outcome["confirm"]=paired(panel(d,"confirm",h,confirm),original)
        outcome["qualified"]=outcome["confirm"]["improved"]>outcome["confirm"]["lost"]
    write(d/"decision.json",outcome)
    print("Development decision",outcome,flush=True)
    if outcome["qualified"]:qualify(d,h)


if __name__=="__main__":
    main()
