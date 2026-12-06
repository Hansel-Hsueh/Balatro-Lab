"""Train a selective skip policy while keeping every other ordinary-deck decision fixed."""
import argparse
import os

os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from achievement_decks import check_gate, episodes, proof, stage_path
from az_campaign import Actor, ROOT, actioncode, az, make_env, read, seeds, sig, write
from copy_blue_select import paired
from ladder_finetune import deploy
from ladder_store import encode, sha, verdict


class NoAutomaticSkip:
    def __init__(self,model):
        self.base=model

    def __getattr__(self,key):
        return getattr(self.base,key)

    def encode(self,o,T=None,O=None):
        cls,tok,oe,logits=self.base.encode(o,T=T,O=O)
        return cls,tok,oe,logits.masked_fill(o.ops[:,:logits.shape[1],0]==1,-1.e8)


def features(gi,gf,ids,values,ops,base):
    if gi[0]!=0 or ops[base,0]!=0:
        return None
    alternate=np.flatnonzero(ops[:,0]==1)
    blinds=np.flatnonzero(ids[:,0]==9)
    if not len(alternate) or len(blinds)!=3 or values[blinds[:2],6].any():
        return None
    second=bool(values[blinds[1],2] or values[blinds[1],7])
    tag=int(gi[6 if second else 5])
    cash=float(gf[7])*25
    # Estimate the value of the visible tag in shop dollars. The parameters
    # are trained on actual full-game outcomes, including the lost shop.
    amounts={1:5.,2:8.,3:9.,4:7.,5:8.,6:9.,7:25.,8:5.,10:5.,11:6.,12:6.,
             13:8.,14:float(gf[35])*50,15:float(gf[34])*20,16:8.,17:14.,
             18:3.,19:3.,20:4.,21:6.,22:5.,23:7.,24:min(max(cash,0.),40.)}
    if tag not in amounts:return None
    late=float(gf[0])
    room=max(0.,float(gf[10]-gf[11]))
    safe=min(2.,max(0.,float(gf[156])))
    edition=tag in (1,2,3,4,5,6)
    booster=tag in (10,11,12,13,16)
    money=tag in (7,14,15,22,24)
    X=np.array([1.,min(40.,amounts[tag])/15.,float(second),float(gf[1]<.025),
                late,room,float(edition)*room,float(booster),float(money),
                max(0.,1.-cash/25),np.clip(safe-1.,-1.,1.),float(tag==7),
                float(tag==24),float(tag==17),float(tag==13),float(tag==3)*late])
    return int(alternate[0]),X


START=np.array([-1.2,1.,-.32,-.5,-.25,-.20,.15,.1,0.,.10,.16,.12,.02,.15,.23,.05])


def batch(m,c,p,ss,weights,index,training):
    n=len(ss);deck,stake=p["back"],p["stake"]
    e=make_env(c,num_envs=n,seed=10133,backs=[deck],stakes=[stake],endless=False,max_ante=8,
               threads=5,snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip=True)
    e.set_seeds(list(range(n)),ss)
    actor=Actor(p["w"],NoAutomaticSkip(m),False,np.random.default_rng(93))
    active=np.ones(n,bool);rows=[None]*n;skips=np.zeros(n,int);tape=[[] for _ in ss]
    for _ in range(1600):
        if not active.any():break
        op,cm,ds,_=actor.act(e,active)
        pre={}
        for i in np.flatnonzero(active):
            obs=features(e.glob_i[i],e.glob_f[i],e.tok_i[i,:e.n_tokens[i]],e.tok_f[i,:e.n_tokens[i]],
                         e.ops[i,:e.n_ops[i]],int(op[i]))
            if obs and obs[1]@weights[index[i]]>0:
                op[i],cm[i],ds[i]=obs[0],0,0
                skips[i]+=1
            raw=actioncode(e.ops[i,op[i]],cm[i],ds[i])
            if not training:tape[i].append(raw)
            if e.glob_f[i,0]==1. and e.glob_f[i,29] and e.ops[i,op[i],0]==6:
                pre[i]=(e.game(int(i)),raw)
        _,done,tr=e.step(op,cm,ds)
        assert not np.any(tr&active)
        end={r[0]:r for r in e.pop_episodes()};a=e.audit_last()
        for i in np.flatnonzero(active&done):
            pr=proof(a[i],pre.get(i));w=verdict(pr);ep=end[i]
            assert ep[1]==ss[i] and ep[2:4]==(deck,stake) and ep[5]==bool(w) and not ep[9] and not ep[10]
            rows[i]=dict(seed=ss[i],back=deck,stake=stake,win=w,proof=pr,error=False,truncated=False,
                         option=int(index[i]),skips=int(skips[i]))
            if not training:rows[i]["tape"]=tape[i]
            active[i]=False
    assert not active.any() and e.invalid_actions()==0
    return rows


def games(m,c,p,ss,pop,idx,training):
    rows=[]
    for j in range(0,len(ss),108):
        rows.extend(batch(m,c,p,ss[j:j+108],pop,idx[j:j+108],training))
    return rows


def evaluate(p,ss):
    m,c=deploy(p)
    return games(m,c,p,ss,np.array([p["tag_weights"]]),np.zeros(len(ss),int),False)


def main():
    q=argparse.ArgumentParser();q.add_argument("back");q.add_argument("stake",type=int)
    q.add_argument("--rounds",type=int,default=14)
    a=q.parse_args()
    wins,base=check_gate(a.back,a.stake)
    assert wins<24 and not base.get("budget") and not base.get("specialist_source")
    st=stage_path(a.back,a.stake);d=st/"tag-1";d.mkdir(exist_ok=True)
    tag=f"SELECTIVE-TAG-{a.back}-{a.stake}-DEC03"
    plan=dict(parent=sha(encode(base)),source=sig(__file__),tag=tag,rounds=a.rounds,groups=36,
              points=[a.rounds//2,a.rounds],ranking="two separate net-positive paired panels before a new formal test")
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    tag_model=dict(base,initial_attempt=plan["parent"],tag_source=plan["source"])
    model,cfg=deploy(base);mu=START.copy();mom=np.zeros_like(mu);var=np.zeros_like(mu)
    for t in range(a.rounds):
        cp=d/f"candidate{t+1:02}.json";state=d/f"fit{t+1:02}.json"
        if cp.exists():
            cfgp=read(cp);mu=np.array(cfgp["tag_weights"])
            stt=read(state);mom=np.array(stt["mom"]);var=np.array(stt["var"]);continue
        rng=np.random.default_rng(78519+t)
        dirs=np.linalg.qr(rng.normal(size=(len(mu),4)))[0].T*len(mu)**.5
        sd=.36/(1+t*.025);pop=np.vstack([mu+sd*dirs,mu-sd*dirs,[mu]])
        cohort=seeds(tag,36,36*t);ss=[];idx=[]
        for s in cohort:
            for j in rng.permutation(len(pop)):
                ss.append(s);idx.append(j)
        rr=games(model,cfg,base,ss,pop,np.array(idx),True)
        vals={j:{} for j in range(len(pop))}
        for r in rr:vals[r["option"]][r["seed"]]=r["win"]+.020*min(8,r["proof"]["before_ante"])
        mat=np.array([[v[key] for key in cohort] for v in vals.values()])
        gradient=(mat[:4]-mat[4:8]).mean(1)@dirs/(4*sd)
        mom=.60*mom+.40*gradient;var=.9*var+.1*gradient**2
        mu=(.995*mu+.14*(mom/(1-.6**(t+1)))/(np.sqrt(var/(1-.9**(t+1)))+.025)).clip(-3,3)
        write(d/f"games{t+1:02}.json",rr)
        write(state,dict(mom=mom.tolist(),var=var.tolist()))
        write(cp,dict(tag_model,tag_weights=mu.tolist(),tag_round=t+1))
        print("Tag training",a.back,a.stake,t+1,len(rr),flush=True)
    result={}
    for label,n in [("A",64),("B",80)]:
        ss=seeds(f"GENERIC-HELD-{a.back}-{a.stake}-{label}",n)
        name="baseline-dev.json" if label=="A" else "baseline-confirm.json"
        ref=st/"budget-1"/name
        if not ref.exists():
            ref=d/name
            if not ref.exists():write(ref,episodes(model,cfg,base,ss)[0])
        prior=read(ref)
        assert {r["seed"] for r in prior}==set(ss)
        result[label]={}
        points=plan["points"] if label=="A" else [best]
        for k in points:
            p=read(d/f"candidate{k:02}.json")
            fp=d/f"held-{label}-{k}.json"
            if not fp.exists():
                write(fp,games(model,cfg,p,ss,np.array([p["tag_weights"]]),np.zeros(n,int),False))
            result[label][k]=paired(read(fp),prior)
            write(d/"development.json",result)
            print("Tag development",a.back,a.stake,label,k,result[label][k],flush=True)
        if label=="A":
            best=max(points,key=lambda k:result["A"][k]["wins"])
            if result["A"][best]["wins"]<=result["A"][best]["baseline"]:break
    confirmation=result.get("B",{}).get(best)
    good=bool(confirmation and confirmation["wins"]>confirmation["baseline"])
    write(d/"decision.json",dict(first=result["A"],best=best,confirm=confirmation,qualified=good))
    if good:
        from achievement_budget_gate import qualify
        qualify(a.back,a.stake,folder="tag-1",alternative=evaluate)


if __name__=="__main__":main()
