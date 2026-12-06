"""Learn when a second shop opinion actually increases Gold Stake wins in matched continuations."""
from pathlib import Path
import sys
import os

ROOT=Path(__file__).resolve().parent
if __name__=="__main__" and sys.argv[1:2]==["train"]:
    sys.path.insert(0,str(ROOT/".runtime/copyfast/python"))
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import torch
from az_campaign import actioncode,read,seeds,sig,write
from copy_blue_select import paired
from ladder_finetune import deploy
from ladder_store import encode,sha
from market_student import Advisor,sample

OUT=ROOT/"runs/gold-collection/checkered-shop-pairs"
ROUTE=ROOT/"runs/gold-collection/checkered-route-1"
TEACHER=ROOT/"runs/achievement-training/teacher-markets/student-4/policy.pt"
KINDS=(6,8,9,10,11,12,13)


def parent():
    rank=read(ROUTE/"decision.json")["results"]
    best=max(rank,key=lambda k:(rank[k]["wins"],rank[k]["potential_carries"]))
    return read(ROUTE/f"candidate{int(best):02}.json"),best


@torch.inference_mode()
def advice(e,slots,op,model):
    inputs=[];eligible=[]
    for i in slots:
        data=sample(e,i,"b_checkered",8,int(op[i]))
        if data:
            x,j=data;inputs.append(x);eligible.append((i,j))
    if not inputs:return {}
    tensors=[torch.from_numpy(np.stack(v)) for v in zip(*inputs)]
    prob=model(*tensors).softmax(-1).numpy()
    result={}
    for n,(i,choices) in enumerate(eligible):
        top=int(prob[n].argmax());j=choices[top];base=int(op[i])
        if j==base or e.ops[i,j,3] or e.ops[i,j,6] or prob[n,top]<.5:continue
        pos=choices.index(base);a,b=inputs[n][-1][[pos,top]]
        f=e.glob_f[i]
        move=np.eye(len(KINDS))[KINDS.index(int(b[0]))]-np.eye(len(KINDS))[KINDS.index(int(a[0]))]
        old,new=(int(e.ops[i,k,1]) for k in (base,j))
        def gain(t):
            return float(np.clip(e.tok_f[i,t,26],-2.,2.)) if t>=0 else 0.
        strength=np.clip(min(f[156],f[159]),0.,2.)
        ctx=[1.,f[0],min(2.,f[7]),f[10]-f[11],strength,float(f[7]<.8),prob[n,top],prob[n,pos]]
        x=np.r_[ctx,move,move*f[0],move*min(2.,f[7]),move*strength,b[2:]-a[2:],gain(new),gain(old),
                (gain(new)-gain(old))*f[0]]
        result[i]=(j,x)
    return result


def cases(m,c,p,wave,count,model):
    from gold_trades import actor,guard,ordinary_env
    n=48;e=ordinary_env(c,n);policy=actor(m,p);active=np.ones(n,bool)
    ss=seeds(f"GOLD-PAIRED-SHOP-OPENINGS-{wave}",3400)
    e.set_seeds(list(range(n)),ss[:n]);generation=np.arange(n);pos=n
    rng=np.random.default_rng(191413+wave);seen=set();out=[];mix=[0]*3
    for _ in range(7000):
        op,cm,ds=guard(e,policy,active,6)
        slots=np.flatnonzero((e.glob_i[:,0]==2)&(rng.random(n)<.50))
        for i,(j,x) in advice(e,slots,op,model).items():
            ante=round(float(e.glob_f[i,0])*8);group=0 if ante<3 else 1 if ante<5 else 2
            seed=ss[generation[i]]
            if seed in seen or mix[group]>=int(np.ceil(count/3)):continue
            g=e.game(int(i))
            actions=[actioncode(e.ops[i,op[i]],cm[i],ds[i]),actioncode(e.ops[i,j],0,0)]
            assert len(set(actions))==2 and all(a in g.legal_codes() for a in actions)
            seen.add(seed);mix[group]+=1;out.append((g,actions,x,seed,ante))
            if len(out)==count:
                assert e.invalid_actions()==0
                return out
        _,done,tr=e.step(op,cm,ds);assert not np.any(tr)
        e.pop_episodes();ends=np.flatnonzero(done).tolist()
        if ends:
            assert pos+len(ends)<=len(ss)
            e.set_seeds(ends,ss[pos:pos+len(ends)])
            for i in ends:generation[i]=pos;pos+=1
    raise RuntimeError("could not fill training strata")


def train():
    from gold_trades import outcome_batch
    p,_=parent();m,c=deploy(p);model=Advisor(TEACHER,[0.,0.,1]).model
    OUT.mkdir(exist_ok=True)
    plan=dict(code=sig(__file__),parent=sha(encode(p)),teacher=sig(TEACHER),waves=12,cases=30,draws=4,
              hold="entire source opening",comparison="freeze candidate from training and evaluate on two original-engine panels")
    if (OUT/"plan.json").exists():assert read(OUT/"plan.json")==plan
    else:write(OUT/"plan.json",plan)
    rows=[]
    for wave in range(plan["waves"]):
        f=OUT/f"wave{wave+1:02}.json"
        if not f.exists():
            sampled=cases(m,c,p,wave,plan["cases"],model);batch=[];results={};rr=[]
            for j,(g,actions,x,seed,ante) in enumerate(sampled):
                rr.append(dict(seed=seed,ante=ante,actions=actions,x=x.tolist()))
                for k in range(plan["draws"]):
                    world=g.clone();world.resample_hidden(f"GOLD-SHOP-PAIR-{wave}-{j}-{k}")
                    for side,act in enumerate(actions):
                        branch=world.clone();branch.step(act)
                        batch.append(((j,k,side),branch))
                        if len(batch)==80:
                            results.update(outcome_batch(m,c,p,batch,set(p["missing_at_fit"])));batch=[]
            if batch:results.update(outcome_batch(m,c,p,batch,set(p["missing_at_fit"])))
            for j,r in enumerate(rr):
                r["outcomes"]=[[results[j,k,side] for side in (0,1)] for k in range(plan["draws"])]
            write(f,rr);print("Gold shop disagreements",wave+1,len(rr),len(results),flush=True)
        rows+=read(f)
    assert len({r["seed"] for r in rows})==len(rows)
    X=np.asarray([r["x"] for r in rows]);Y=[]
    def reward(v):
        win,carries,ante=v;return win+.012*min(ante,8)+.01*win*carries
    for r in rows:Y.append(np.mean([reward(b)-reward(a) for a,b in r["outcomes"]]))
    order=np.random.default_rng(14177).permutation(len(Y));hold=order[::5];fit=np.setdiff1d(order,hold)
    Y=np.asarray(Y)
    def ridge(ix):
        x=X[ix];scale=np.maximum(x.std(0),.35);scale[0]=1.
        z=x/scale;return np.linalg.solve(z.T@z+32.*np.eye(z.shape[1]),z.T@Y[ix])/scale
    pred=X[hold]@ridge(fit);selected=pred>.02
    report=dict(held=len(hold),selected=int(selected.sum()),held_selected_gain=float(Y[hold][selected].mean()) if selected.any() else None,
                held_overall=float(Y[hold].mean()),held_mse=float(np.mean((pred-Y[hold])**2)),coefficients=ridge(order).tolist())
    write(OUT/"fit.json",report)


class Pairs:
    def __init__(self,p):
        self.model=Advisor(TEACHER,[0.,0.,1]).model;self.policy=p["shop_pairs"]
        assert self.policy["source"]==sig(__file__) and self.policy["teacher"]==sig(TEACHER)
        self.used={};self.stats=dict(checked=0,changed=0)

    def apply(self,e,active,op,cm,ds,back,stake):
        assert (back,stake)==("b_checkered",8)
        slots=np.flatnonzero(active&(e.glob_i[:,0]==2))
        for i,(j,x) in advice(e,slots,op,self.model).items():
            mark=tuple(np.rint(e.glob_f[i,:2]*[8,24]).astype(int))
            self.stats["checked"]+=1
            if self.used.get(i)==mark or x@self.policy["coefficients"]<=self.policy["threshold"]:continue
            op[i]=j;cm[i]=ds[i]=0;self.used[i]=mark;self.stats["changed"]+=1


def evaluate(p,ss,quick=False):
    from market_assess import regular_games
    return regular_games(p,ss,quick=quick,after_guard=Pairs(p))


def assess():
    from gold_route import games
    base,k=parent();model,cfg=deploy(base)
    fit=read(OUT/"fit.json");keys=[.015,.045,.09];best=None;score=-1
    for idx,threshold in enumerate(keys,1):
        p=dict(base,shop_pairs=dict(source=sig(__file__),teacher=sig(TEACHER),fit=sig(OUT/"fit.json"),
                                    threshold=threshold,coefficients=fit["coefficients"]))
        f=OUT/f"candidate{idx:02}.json";write(f,p)
        ff=OUT/f"train-{idx}.json"
        if not ff.exists():
            rows,stats=evaluate(p,seeds("GOLD-SHOP-PAIR-SELECTION",120),True);write(ff,rows);write(OUT/f"stats-{idx}.json",stats)
        val=sum(r["win"] for r in read(ff))
        if val>score:score=val;best=idx
    p=read(OUT/f"candidate{best:02}.json");result={}
    for label,n in (("A",80),("B",96)):
        ss=seeds("CHECKERED-GOLD-CARRY-DEV-A" if label=="A" else "GOLD-SHOP-PAIR-CHECK-B",n)
        ref=ROUTE/f"dev-{k}.json" if label=="A" else OUT/"parent-B.json"
        if not ref.exists():write(ref,games(model,cfg,base,ss,[base["gold_route"]],np.zeros(n,int),set(base["missing_at_fit"]),False))
        f=OUT/f"held-{label}.json"
        if not f.exists():
            rows,stats=evaluate(p,ss);write(f,rows);write(OUT/f"interventions-{label}.json",stats)
        rows=read(f);result[label]=paired(rows,read(ref))
        result[label]["potential_carries"]=sum(len(r["unstamped_at_win"]) for r in rows)
        if result[label]["improved"]<=result[label]["lost"]:break
    good="B" in result and result["B"]["improved"]>result["B"]["lost"]
    write(OUT/"decision.json",dict(best=best,qualified=good,results=result))
    print("Gold paired shop development",result,flush=True)


if __name__=="__main__":
    if sys.argv[1:] == ["train"]:
        train()
        import subprocess
        subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),"assess"],check=True)
    elif sys.argv[1:] == ["assess"]:assess()
    else:raise SystemExit("use train or assess")
