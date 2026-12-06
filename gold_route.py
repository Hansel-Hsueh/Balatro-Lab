"""Learn flush investment, joker synergy and late sticker carries on the cleared Checkered deck."""
import argparse
import os
import time

os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import torch
from az_campaign import ROOT,Actor,actioncode,make_env,read,seeds,sig,write
from achievement_budget import BudgetModel,D
from achievement_decks import inventory,proof
from gold_collection import sticker_counts
from ladder_finetune import deploy
from ladder_store import encode,sha,verdict
from native_visible import CENTER,J

N=D+10
class Route(BudgetModel):
    def __init__(self,model,options,missing):
        options=np.asarray(options,np.float32)
        super().__init__(model,options[:,:D])
        self.route=options[:,D:];self.missing=np.array([CENTER[k] for k in missing])

    def encode(self,o,T=None,O=None):
        cls,tok,oe,l=super().encode(o,T,O)
        op=o.ops.numpy();k=op[:,:,0];t=op[:,:,1].clip(0,o.tok_i.shape[1]-1)
        i=np.arange(len(k))[:,None];ids=o.tok_i.numpy();tf=o.tok_f.numpy()
        c=ids[i,t,1];item=tf[i,t];f=o.glob_f.numpy()
        def key(words):return np.isin(c,[CENTER[s] for s in words.split()])
        def own(j):return np.any((ids[:,:,0]==2)&(ids[:,:,1]==CENTER[j]),axis=1)[:,None]
        acquire=((k==8)|(k==9)|(k==15)).astype(np.float32)
        take=(acquire-(k==6)*.7)
        room=f[:,10,None]-f[:,11,None];late=f[:,0,None];safe=np.minimum(f[:,156,None],f[:,159,None])
        z=np.zeros((*k.shape,10),np.float32)
        z[:,:,0]=acquire*key("c_jupiter")
        z[:,:,1]=take*key("j_arrowhead j_bloodstone j_tribe j_crafty j_droll")
        z[:,:,2]=take*(key("j_hanging_chad")*(1+own("j_photograph").astype(float))+
                      key("j_photograph")*(1+own("j_hanging_chad").astype(float)))
        z[:,:,3]=(k==10)*key("v_telescope v_overstock_norm v_grabber v_paint_brush")
        z[:,:,4]=acquire*(ids[i,t,6]==3)*(1.4-late)
        z[:,:,5]=acquire*key("c_moon c_sun c_star c_world")*(
            (key("c_moon")|key("c_star"))*-.6+(key("c_sun")*own("j_bloodstone"))+
            (key("c_world")*own("j_arrowhead")))
        z[:,:,6]=((k==8)|(k==15))*np.isin(c,self.missing)*(late>=.80)*(
            (room>.05)*.55+(ids[i,t,5]==4)*1.1)*(safe>.75)
        z[:,:,7]=take*(item[:,:,16]*(.95-.6*late)+item[:,:,18]*(1.25-.5*late))
        z[:,:,8]=acquire*key("c_death c_hanged_man c_chariot c_justice")*late
        z[:,:,9]=take*key("j_oops j_sock_and_buskin j_ancient j_blueprint j_brainstorm")
        weights=self.route[self.which]
        return cls,tok,oe,l+torch.from_numpy(np.einsum("bod,bd->bo",z,weights))


def batch(m,c,p,ss,pop,assignment,missing,training):
    n=len(ss);e=make_env(c,num_envs=n,seed=54216,backs=["b_checkered"],stakes=[8],endless=False,max_ante=8,
                          threads=5,snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip=True)
    e.set_seeds(list(range(n)),ss);policy=Route(m,pop,missing);actor=Actor(p["w"],policy,False,np.random.default_rng(22))
    active=np.ones(n,bool);rows=[None]*n;tapes=[[] for _ in ss]
    while active.any():
        simple=(e.n_ops==1)&(e.ops[:,0,2]==0)&(e.ops[:,0,6]==0)
        policy.which=assignment[active&~simple]
        op,cm,dest,_=actor.act(e,active)
        moves=np.asarray(e.guard_moves(op.tolist(),cm.tolist(),dest.tolist(),6 if training else 20,1))
        op=moves[:,0].astype(np.int32);cm=moves[:,1].astype(np.uint32);dest=moves[:,2].astype(np.int32)
        chosen=e.ops[np.arange(n),op];final={}
        for i in np.flatnonzero(active):
            ac=actioncode(chosen[i],cm[i],dest[i])
            if not training:tapes[i].append(ac)
            if e.glob_f[i,0]==1 and e.glob_f[i,29] and e.glob_i[i,0]==1:
                final[i]=(e.game(int(i)),ac)
        _,done,tr=e.step(op,cm,dest);ends={x[0]:x for x in e.pop_episodes()};audit=e.audit_last()
        assert not np.any(tr&active)
        for i in np.flatnonzero(done&active):
            ep=ends[i];pr=proof(audit[i],final.get(i));w=verdict(pr)
            assert ep[1]==ss[i] and ep[2:4]==("b_checkered",8) and ep[5]==bool(w) and not ep[9] and not ep[10]
            owned=[]
            if w:
                g,ac=final[i];g=g.clone();g.step(ac)
                assert g.is_terminal() and g.run_won
                owned=[v for k,v in g.canonical().items() if k.startswith("jokers.") and k.endswith(".key") and v in J]
                assert len(owned)==int(np.sum(g.encode(0,False,False,False)["tok_i"][:,0]==2))
            rows[i]=dict(seed=ss[i],win=w,option=int(assignment[i]),proof=pr,held_at_win=owned,
                         unstamped_at_win=sorted(set(owned)&missing),back="b_checkered",stake=8,error=False,truncated=False)
            if not training:rows[i]["tape"]=tapes[i]
            active[i]=False
    assert e.invalid_actions()==0
    return rows


def games(m,c,p,ss,pop,assign,missing,training):
    out=[]
    for j in range(0,len(ss),110):out+=batch(m,c,p,ss[j:j+110],pop,assign[j:j+110],missing,training)
    return out


def main():
    q=argparse.ArgumentParser();q.add_argument("--rounds",type=int,default=16);a=q.parse_args()
    assert inventory().get("b_checkered",{}).get(8,0)>0
    previous=ROOT/"runs/gold-collection/checkered-first"
    selected=read(previous/"choice.json")["round"];parent=previous/f"candidate{selected:02}.json"
    d=ROOT/"runs/gold-collection/checkered-route-1";d.mkdir(exist_ok=True)
    if not (d/"plan.json").exists():
        known=sticker_counts()
        write(d/"plan.json",dict(rounds=a.rounds,parent=sig(parent),source=sig(__file__),
                                 missing=sorted(k for k in J if not known.get(k)),domain="already cleared Checkered gold",
                                 groups=40,dirs=4,checkpoints=[a.rounds//2,a.rounds]))
    plan=read(d/"plan.json");assert (plan["rounds"],plan["parent"],plan["source"])==(a.rounds,sig(parent),sig(__file__))
    missing=set(plan["missing"]);p=read(parent);m,c=deploy(p)
    mu=np.r_[np.zeros(D),[.9,.8,.6,.7,.55,.35,.4,-.7,.3,.5]]
    mom=np.zeros(N);var=np.zeros(N)
    for i in range(a.rounds):
        cp=d/f"candidate{i+1:02}.json";state=d/f"stats{i+1:02}.json"
        if cp.exists():
            p=read(cp);mu=np.array(p["gold_route"]);s=read(state);mom=np.array(s["mom"]);var=np.array(s["var"]);continue
        rng=np.random.default_rng(54885+i);dirs=np.linalg.qr(rng.normal(size=(N,4)))[0].T*N**.5
        sd=.9/(1+.02*i);pop=np.vstack([mu+sd*dirs,mu-sd*dirs,mu[None]]).clip(-4,4)
        fs=seeds("GOLD-CARRY-ES-DEC03",40,40*i);ss=[];idx=[]
        for seed in fs:
            for opt in rng.permutation(len(pop)):ss.append(seed);idx.append(opt)
        rr=games(m,c,p,ss,pop,np.array(idx),missing,True);scores={j:{} for j in range(len(pop))}
        for r in rr:scores[r["option"]][r["seed"]]=r["win"]*(1+.07*len(r["unstamped_at_win"]))+.042*min(8,r["proof"]["before_ante"])
        s=np.array([[scores[j][seed] for seed in fs] for j in scores])
        grad=(s[:4]-s[4:8]).mean(1)@dirs/(4*sd)
        mom=.60*mom+.40*grad;var=.88*var+.12*grad**2
        mu=(.993*mu+.24*(mom/(1-.60**(i+1)))/(np.sqrt(var/(1-.88**(i+1)))+.018)).clip(-3,3)
        p=dict(p,gold_route=mu.tolist(),sticker_training=dict(round=i+1,games=(i+1)*len(rr)),
               missing_at_fit=plan["missing"],route_source=sig(__file__))
        write(d/f"games{i+1:02}.json",rr);write(state,dict(mom=mom.tolist(),var=var.tolist()))
        write(cp,p);print("Gold carry fit",i+1,sum(r["win"] for r in rr),"/",len(rr),flush=True)
    before=read(previous/f"round-{selected}-games.json");ss=seeds("CHECKERED-GOLD-CARRY-DEV-A",80)
    results={}
    for i in plan["checkpoints"]:
        pp=read(d/f"candidate{i:02}.json");fp=d/f"dev-{i}.json"
        if not fp.exists():
            write(fp,games(m,c,pp,ss,[pp["gold_route"]],np.zeros(80,int),missing,False))
        rr=read(fp)
        results[i]=dict(wins=sum(r["win"] for r in rr),potential_carries=sum(len(r["unstamped_at_win"]) for r in rr))
    write(d/"decision.json",dict(results=results,baseline=sum(r["win"] for r in before),n=len(ss)))
    print("Gold development",results,flush=True)


if __name__=="__main__":main()
