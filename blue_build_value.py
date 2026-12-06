"""Apply outcome-fitted joker, synergy and planet values to the deployed policy's legal market choices."""
import argparse
from functools import lru_cache
import numpy as np
import torch
from achievement_decks import check_gate,inventory,proof,stage_path
from achievement_gate import certified
from az_campaign import ROOT,Actor,actioncode,make_env,read,seeds,sig,write
from blue_build_fit import OUT
from copy_blue_select import paired
from ladder_finetune import deploy
from ladder_store import encode,sha,verdict
from native_visible import CENTER,H

PLANETS="eris ceres planet_x neptune mars earth jupiter saturn venus uranus mercury pluto".split()
RULES=[[.65,.3,.65,.9,.2],[1.2,.55,.8,1.25,.35],[1.6,1.1,1.,1.7,.6],
       [.9,.8,1.6,1.,.15],[1.5,.25,.45,2.4,.1],[.65,.65,1.1,2.2,.55]]


@lru_cache(None)
def tables(path,weight):
    path=ROOT/path
    assert sig(path)==weight
    fit=read(path);assert fit["source"]==sig(ROOT/"blue_build_fit.py")
    keys=np.arange(150);codes=(np.minimum(keys[:,None],keys)*173+np.maximum(keys[:,None],keys)*31+13)%96
    pair=np.asarray([np.asarray(a["pair"])[codes] for a in fit["results"]],np.float32)
    for v in pair:np.fill_diagonal(v,0)
    return (np.asarray([a["joker"] for a in fit["results"]],np.float32),pair,
            np.asarray([a["hand"] for a in fit["results"]],np.float32))


def validate(p):
    cfg=p["blue_value"]
    assert cfg["source"]==sig(__file__) and len(cfg["settings"])==5
    assert cfg["file"]==(OUT/"values.json").relative_to(ROOT).as_posix()
    return tables(cfg["file"],cfg["weight"])


class MarketModel:
    def __init__(self,original,p):
        self.model=original;self.joker,self.pairs,self.hand=validate(p)
        self.planet=np.full(max(CENTER.values())+1,-1,int)
        for i,k in enumerate(PLANETS):self.planet[CENTER["c_"+k]]=i

    def __getattr__(self,name):
        return getattr(self.model,name)

    def encode(self,obs,T=None,O=None):
        cls,tok,emb,logits=self.model.encode(obs,T=T,O=O)
        phase=obs.glob_i[:,0].numpy()
        active=np.flatnonzero((phase==2)|(phase==3))
        if not len(active):return cls,tok,emb,logits
        ids=obs.tok_i.numpy()[active];vf=obs.tok_f.numpy()[active];f=obs.glob_f.numpy()[active]
        ops=obs.ops.numpy()[active];n=len(active);batch=np.arange(n)[:,None]
        stage=(np.rint(f[:,0]*8)>2).astype(int)+(np.rint(f[:,0]*8)>5)
        owned=(ids[:,:,0]==2)&(ids[:,:,1]>=2)&(ids[:,:,1]<152)
        goods=((ids[:,:,0]==4)|(ids[:,:,0]==7))&(ids[:,:,1]>=2)&(ids[:,:,1]<152)
        token=(ids[:,:,1]-2).clip(0,149);bag=np.zeros((n,150),np.float32)
        row,col=np.nonzero(owned);np.add.at(bag,(row,token[row,col]),1.)
        a,b,c,d,e=self.current[active].T[:,:,None]
        together=np.zeros_like(bag)
        for k in range(3):
            group=stage==k
            if group.any():together[group]=bag[group]@self.pairs[k]
        rating=(a*self.joker[stage]+b*together)[batch,token]
        rating+=.28*(ids[:,:,5]==1)+.46*(ids[:,:,5]==2)+.82*(ids[:,:,5]==3)+.55*(ids[:,:,5]==4)
        rating-=.25*vf[:,:,16]+.32*vf[:,:,18]
        idx=ops[:,:,1].clip(0,ids.shape[1]-1);kind=ops[:,:,0]
        cand=rating[batch,idx];price=vf[batch,idx,2]
        buy=(kind==8)|(kind==15);isgood=goods[batch,idx]
        cash=f[:,7,None]*25;full=owned.sum(axis=1)[:,None]>=np.rint(f[:,10,None]*5)
        available=goods&(vf[:,:,2]*10<=cash+3)
        best=np.max(np.where(available,rating,-12),axis=1,keepdims=True)
        cheap=np.clip((25-cash)/17.,0,1)*np.minimum(price,1.2)
        adjust=buy*isgood*(cand-.23*cheap)
        sell=(kind==6)&owned[batch,idx]&full
        adjust+=sell*(d*np.clip(best-cand-.58,0,2.4)-.4*np.maximum(cand,0))
        hand_key=self.planet[ids[batch,idx,1].clip(0,len(self.planet)-1)]
        hval=self.hand[stage[:,None],hand_key.clip(0,11)]
        levels=np.zeros((n,12));hand_tokens=ids[:,:,0]==10
        r,t=np.nonzero(hand_tokens);ix=ids[r,t,1]-CENTER[H[0]];ok=(ix>=0)&(ix<12)
        levels[r[ok],ix[ok]]=vf[r[ok],t[ok],0]*10
        planet=(hand_key>=0)&(buy|(kind==9)|(kind==5))
        adjust+=planet*c*np.clip(hval+.23*np.log1p(np.maximum(0,levels[batch,hand_key.clip(0,11)]-1)),-1.5,1.8)
        pressure=(1.15-np.minimum(f[:,156],f[:,159])).clip(0,1.25)[:,None]
        roll=(np.clip((cash-17)/16.,-1.25,1.5)+pressure*(cash>=8)) * e
        adjust+=roll*((kind==12)-.5*(kind==13))
        out=logits.clone();out[torch.as_tensor(active)]+=torch.from_numpy(adjust.astype(np.float32))
        return cls,tok,emb,out


class Controlled:
    def __init__(self,base,owner,p):
        self.original=base;self.owner=owner;self.wrapper=MarketModel(base.m,p);base.m=self.wrapper

    def act(self,env,active):
        used=active&((env.n_ops!=1)|(env.ops[:,0,2]>0)|(env.ops[:,0,6]>0))
        self.wrapper.current=self.owner.options[self.owner.ids[used]] if self.owner.ids is not None else np.broadcast_to(self.owner.options[0],(int(used.sum()),5))
        return self.original.act(env,active)


class Controller:
    def __init__(self,actor,p,options=None):
        self.options=np.asarray(options if options is not None else [p["blue_value"]["settings"]],np.float32)
        self.ids=None
        if hasattr(actor,"actors"):
            actor.actors=[Controlled(a,self,p) for a in actor.actors];self.actor=actor
        else:self.actor=Controlled(actor,self,p)

    def act(self,env,active):
        return self.actor.act(env,active)


def base_actor(p):
    if "phase_choices" in p:
        if "vote_rules" in p:
            from achievement_vote import VoteActor
            a=VoteActor(p)
        else:
            from achievement_phase_policy import RoutedActor
            a=RoutedActor(p)
        return a,a.cfg
    m,c=deploy(p)
    if "budget" in p:
        from budget_backbone_fit import FixedBudget
        m=FixedBudget(m,[p["budget"]])
    return Actor(p["w"],m,False,np.random.default_rng(712)),c


def games(p,panel,options=None,assignment=None,tapes=True):
    back,stake=p["back"],p["stake"];a,c=base_actor(p)
    if "blue_value" in p:a=Controller(a,p,options)
    result=[]
    for offset in range(0,len(panel),80):
        ss=panel[offset:offset+80];n=len(ss)
        if assignment is not None:a.ids=np.asarray(assignment[offset:offset+n])
        env=make_env(c,num_envs=n,seed=8031,backs=[back],stakes=[stake],endless=False,max_ante=8,threads=4,
                     snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip="budget" in p)
        env.set_seeds(list(range(n)),ss);active=np.ones(n,bool);out=[None]*n;tape=[[] for _ in ss]
        for _ in range(1600):
            if not active.any():break
            op,cm,ds,_=a.act(env,active)
            if "budget" in p:
                arr=np.asarray(env.guard_moves(op.tolist(),cm.tolist(),ds.tolist(),p["guard"] if tapes else 6,1))
                op,cm,ds=arr[:,0].astype(np.int32),arr[:,1].astype(np.uint32),arr[:,2].astype(np.int32)
            snap={}
            for i in np.flatnonzero(active):
                row=env.ops[i,op[i]]
                if tapes or (env.glob_f[i,0]==1 and env.glob_f[i,29]>.5 and row[0]==6):
                    ac=actioncode(row,cm[i],ds[i])
                    if tapes:tape[i].append(ac)
                    if env.glob_f[i,0]==1 and env.glob_f[i,29]>.5 and row[0]==6:snap[i]=env.game(int(i)),ac
            _,done,tr=env.step(op,cm,ds);assert not np.any(active&tr)
            end={r[0]:r for r in env.pop_episodes()};last=env.audit_last()
            for i in np.flatnonzero(active&done):
                ep=end[i];pr=proof(last[i],snap.get(i));w=verdict(pr)
                assert ep[1]==ss[i] and ep[2:4]==(back,stake) and bool(w)==ep[5] and not ep[9] and not ep[10]
                item=dict(seed=ss[i],back=back,stake=stake,win=w,proof=pr,error=False,truncated=False)
                if tapes:item["tape"]=tape[i]
                if assignment is not None:item["option"]=int(assignment[offset+i])
                out[i]=item;active[i]=False
        assert not active.any() and not env.invalid_actions()
        result.extend(out)
    return result


def evaluate(p,seeds):
    return games(p,seeds)


def incumbent(st):
    choices=[]
    for f in sorted([st/"summary.json",*st.glob("*/summary.json")]):
        if not f.exists():continue
        q=read(f);cp=f.parent/"candidate.json"
        if q.get("replayed")!=40 or not cp.exists():continue
        p=read(cp)
        if "blue_value" in p and f.parent!=st:continue
        if any(k in p for k in ("tag_weights","market_student","public_guard","adaptive_market","round_policy","specialist_source")):continue
        assert q["candidate_sha256"]==sha(encode(p))
        choices.append((q["wins"],f.parent==st,cp))
    return max(choices)[2]


def train(back,stake):
    assert stake<=5
    if max(inventory().get(back,{}),default=0)+1!=stake or certified(back,stake)[0]>=24:return
    st=stage_path(back,stake);d=st/"blue-build-1";d.mkdir(exist_ok=True)
    _,initial=check_gate(back,stake);parent_file=incumbent(st);base=read(parent_file)
    data=OUT/"values.json";training=set(read(data)["training_seeds"])
    plan=dict(parent=sig(parent_file),file=parent_file.relative_to(ROOT).as_posix(),source=sig(__file__),
              fit=sig(data),knobs=RULES,groups=64,finalist_groups=80,dev=[64,80])
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    candidates=[]
    for j,r in enumerate(RULES,1):
        cfg=dict(source=plan["source"],file=data.relative_to(ROOT).as_posix(),weight=plan["fit"],settings=r,parent=plan["parent"])
        p=dict(base,initial_attempt=sha(encode(initial)),blue_value=cfg);cp=d/f"candidate{j:02}.json"
        if cp.exists():assert read(cp)==p
        else:write(cp,p)
        candidates.append(p)
    ranks={};contenders=list(range(len(RULES)))
    for group,n in enumerate((plan["groups"],plan["finalist_groups"])):
        ss=seeds(f"BLUE-BUILD-FIT-{back}-{stake}-{group}",n);assert not set(ss)&training;training.update(ss)
        count=len(contenders);which=np.tile(np.arange(count),n);f=d/f"train-{group}.json"
        if not f.exists():write(f,games(candidates[contenders[0]],[s for s in ss for _ in contenders],
                                        [RULES[k] for k in contenders],which,tapes=False))
        rr=read(f)
        for j,k in enumerate(contenders):
            ranks[k]=ranks.get(k,0)+sum(r["win"] for r in rr if r["option"]==j)
        contenders=sorted(contenders,key=lambda k:-ranks[k])[:2]
        print("Build ranking",back,stake,group,ranks,flush=True)
    best=contenders[0]+1;p=candidates[best-1];held={};confirm=None
    for label,n in zip(("A","B"),plan["dev"]):
        ss=seeds(f"BLUE-BUILD-HELD-{back}-{stake}-{label}",n);assert not training&set(ss);training.update(ss)
        f=d/f"baseline-{label}.json"
        if not f.exists():write(f,evaluate(base,ss))
        new=d/f"held-{label}-{best}.json"
        if not new.exists():write(new,evaluate(p,ss))
        held[label]=paired(read(new),read(f))
        write(d/"development.json",held);print("Paired build",back,stake,label,held[label],flush=True)
        if held[label]["improved"]<=held[label]["lost"]:break
        if label=="B":confirm=held[label]
    good=bool(confirm and confirm["improved"]>confirm["lost"])
    write(d/"decision.json",dict(best=best,first={str(best):held["A"]},confirm=confirm,qualified=good))
    if good and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,folder=d.name,alternative=evaluate)


if __name__=="__main__":
    q=argparse.ArgumentParser();q.add_argument("back");q.add_argument("stake",type=int)
    a=q.parse_args();train(a.back,a.stake)
