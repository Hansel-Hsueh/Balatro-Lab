"""Learn paired terminal advantages of buying the first available scoring resources."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from collections import Counter
from functools import lru_cache
import hashlib
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
if __name__=="__main__":sys.path.insert(0,str(ROOT/".runtime/copyfast/python"))
import numpy as np
from achievement_decks import proof,stage_path
from az_campaign import Actor,actioncode,az,make_env,read,sig,write
from blue_build_fit import OUT as ANTE_FIT,DECKS
from ladder_finetune import deploy
from ladder_store import verdict
from native_visible import CENTER

OUT=ROOT/"runs/achievement-training/blue-opening-pairs"
STAGES=[("b_black",3),("b_nebula",5),("b_abandoned",5),("b_erratic",5),("b_painted",5),("b_anaglyph",4)]
BUFFOON={v for k,v in CENTER.items() if k.startswith("p_buffoon")}
IDENTITY=32


@lru_cache(1)
def card_value():
    return np.asarray([s["joker"] for s in read(ANTE_FIT/"values.json")["results"]])


def options(obs,back):
    f=obs["glob_f"];ante=round(8*float(f[0]));phase=int(obs["glob_i"][0])
    if phase!=2 or ante>6:return {}
    nt=int(obs["n_tokens"]);ids=obs["tok_i"][:nt];ft=obs["tok_f"][:nt]
    held=(ids[:,0]==2);slots=round(float(f[10])*5);owned=int(sum(held));free=slots-owned
    if free<=0:return {}
    cash=round(float(f[7])*25);floor=round(float(f[31])*20)
    risk=np.clip(1.1-min(float(f[156]),float(f[159])),-1.5,1.5)
    result={};stage=int(ante>2)+int(ante>5)
    for j,op in enumerate(obs["ops"][:int(obs["n_ops"])]):
        k=int(op[0]);t=int(op[1]);key=int(ids[t,1]);price=0.;rating=0.;preview=0.;ed=0;per=0;rental=0
        if k==8 and ids[t,0]==4 and 2<=key<152 and op[3]==0 and op[6]==0:
            kind=0;price=round(float(ft[t,2])*10);rating=card_value()[stage,key-2];preview=float(ft[t,26]);ed=int(ids[t,5]);per=ft[t,16];rental=ft[t,18]
        elif k==11 and key in BUFFOON:kind=1;price=round(float(ft[t,2])*10)
        elif k==12:kind=2;price=round(float(f[14])*5)
        elif k==13:kind=3
        else:continue
        if k!=13 and cash-price<floor:continue
        typ=np.eye(4)[kind]
        context=[1.,ante/8.,min(3.,cash/15.),free/5.,owned/5.,risk,float(f[37]),
                 float(owned==0),float(free>=2),float(cash<15),float(cash>=25)]
        effects=[price/10., max(0,min(5,cash//5)-min(5,(cash-price)//5))/3.,
                 min(2.,(cash-price)/20),rating,float(np.clip(preview,-3,3)),
                 float(ed==1),float(ed==2),float(ed==3),float(ed==4),per,rental,
                 rating*free/5,rating*ante/8,risk*rating,risk*preview]
        identity=np.zeros(IDENTITY)
        if kind==0:identity[(key*17+5)%IDENTITY]=1.
        deck=np.zeros((len(STAGES),4))
        where=[x[0] for x in STAGES]
        if back in where:deck[where.index(back)]=typ
        x=np.r_[np.outer(typ,context).ravel(),effects,identity,deck.ravel()]
        result[actioncode(op,0,0)]=(j,x,kind)
    return result if any(o[2] in (0,1) for o in result.values()) else {}


def data_files(back,stake):
    st=stage_path(back,stake)
    files=[st/"blue-hands-1/train-1.json",*sorted(st.glob("teacher-shop-*/train-1.json"))]
    return [f for f in files if f.exists()]


def cases(back,stake,n):
    pool={}
    for f in data_files(back,stake):
        for r in read(f):pool.setdefault(r["seed"],r)
    population=sorted(pool,key=lambda k:hashlib.sha256(("shopgame/"+k).encode()).digest())
    found=[];counts=Counter()
    for seed in population:
        row=pool[seed];g=az.Game(seed,back,stake,False);opps=[];rounds=set()
        rng=np.random.default_rng(int(hashlib.sha256(seed.encode()).hexdigest()[:12],16))
        for move in row["tape"]:
            if g.ante<=6 and g.phase=="shop" and g.round not in rounds and (move in ("reroll","end_shop") or move.startswith(("buy ","open "))):
                obs=g.encode(0,False,True,False);acts=options(obs,back)
                if move in acts and len(acts)>1:
                    rounds.add(g.round);alt=[k for k in acts if k!=move]
                    alt.sort(key=lambda k:(acts[k][2]>1,rng.random()))
                    diff=next((k for k in alt[1:] if acts[k][2]!=acts[alt[0]][2]),None)
                    keys=[move,alt[0]]+([diff] if diff else [])
                    group=(int(g.ante>2),int(g.ante>4),acts[move][2],min(2,int(sum(obs["tok_i"][:obs["n_tokens"],0]==2))))
                    opps.append((group,rng.random(),g.clone(),dict(seed=seed,ante=g.ante,actions=keys,
                                 features=[acts[k][1].tolist() for k in keys])))
            g.step(move)
        assert g.is_terminal() and bool(g.run_won)==bool(row["win"]) and g.chips==row["proof"]["score"]
        for _ in range(2):
            if not opps:break
            selected=min(range(len(opps)),key=lambda j:(counts[opps[j][0]],opps[j][1]))
            group,_,root,case=opps.pop(selected);counts[group]+=1;found.append((root,case))
            if len(found)==n:return found
    raise RuntimeError(f"only {len(found)} eligible positions for {back}/{stake}")


def rollout(model,cfg,p,jobs):
    back,stake=p["back"],p["stake"];n=len(jobs)
    e=make_env(cfg,num_envs=n,seed=13264,backs=[back],stakes=[stake],endless=False,max_ante=8,threads=4,
       snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip=False)
    e.install_worlds([g for _,g in jobs]);actor=Actor(p["w"],model,False,np.random.default_rng(551))
    active=np.ones(n,bool);out={}
    for _ in range(1600):
        if not active.any():break
        op,cm,ds,_=actor.act(e,active);snap={}
        for i in np.flatnonzero(active&(e.glob_f[:,0]==1)&(e.glob_f[:,29]>.5)&(e.glob_i[:,0]==1)):
            snap[i]=(e.game(int(i)),actioncode(e.ops[i,op[i]],cm[i],ds[i]))
        _,done,tr=e.step(op,cm,ds);assert not np.any(active&tr)
        ep={r[0]:r for r in e.pop_episodes()};last=e.audit_last()
        for i in np.flatnonzero(active&done):
            pr=proof(last[i],snap.get(i));won=verdict(pr)
            assert won==ep[i][5] and not ep[i][9] and not ep[i][10]
            out[jobs[i][0]]=[int(won),pr["before_ante"]];active[i]=False
    assert not active.any() and not e.invalid_actions();return out


def collect(back,stake,plan):
    st=stage_path(back,stake);p=read(st/"candidate.json");m,c=deploy(p);positions=cases(back,stake,plan["positions"])
    rows=[]
    for wave in range(0,len(positions),12):
        file=OUT/f"{back}-{stake}-wave{wave//12:02}.json";part=positions[wave:wave+12]
        if not file.exists():
            todo=[];end={}
            for i,(root,row) in enumerate(part):
                for k in range(plan["worlds"]):
                    world=root.clone();world.resample_hidden(f"BLUE-PAIR-{back}-{stake}-{wave}-{i}-{k}")
                    for j,code in enumerate(row["actions"]):
                        branch=world.clone();assert code in branch.legal_codes();branch.step(code);todo.append(((i,k,j),branch))
                        if len(todo)==72:end.update(rollout(m,c,p,todo));todo=[]
            if todo:end.update(rollout(m,c,p,todo))
            result=[]
            for i,(_,row) in enumerate(part):
                result.append(dict(row,branches=[[end[i,k,j] for j in range(len(row["actions"]))] for k in range(plan["worlds"])]))
            write(file,result)
        rr=read(file);assert [r["seed"] for r in rr]==[r["seed"] for _,r in part]
        rows+=rr
        print("Matched early-shop choices",back,stake,wave+len(part),flush=True)
    return rows


def solve(rows):
    x=[];y=[];h=[]
    for row in rows:
        fs=np.asarray(row["features"]);ends=np.asarray(row["branches"])
        utility=ends[:,:,0]+.018*np.minimum(8,ends[:,:,1])
        held=int(hashlib.sha256(("shop-holdout/"+row["seed"]).encode()).hexdigest()[:8],16)%5==0
        for j in range(1,len(fs)):
            x.append(fs[j]-fs[0]);y.append(float((utility[:,j]-utility[:,0]).mean()));h.append(held)
    x,y,h=np.asarray(x),np.asarray(y),np.asarray(h);assert h.sum()>=40
    def ridge(a,b):
        scale=np.maximum(.45,a.std(0));z=a/scale
        return np.linalg.solve(z.T@z+30*np.eye(z.shape[1]),z.T@b)/scale
    test=x[h]@ridge(x[~h],y[~h]);top=test>.045
    return dict(weights=ridge(x,y).tolist(),examples=len(y),held=int(h.sum()),held_mse=float(np.mean((test-y[h])**2)),
                held_constant_mse=float(np.mean((y[h]-y[~h].mean())**2)),preferred=int(top.sum()),
                held_preferred_value=float(y[h][top].mean()) if top.any() else None)


def main():
    OUT.mkdir(exist_ok=True)
    sources={f.relative_to(ROOT).as_posix():sig(f) for back,n in STAGES for f in data_files(back,n)}
    plan=dict(source=sig(__file__),sources=sources,prior=sig(ANTE_FIT/"values.json"),positions=60,worlds=4)
    pf=OUT/"plan.json"
    if pf.exists():assert read(pf)==plan
    else:write(pf,plan)
    rows=[]
    for b,n in STAGES:rows+=collect(b,n,plan)
    fit=solve(rows);fit.update(source=sig(__file__),training_seeds=sorted({r["seed"] for r in rows}),plan=sig(pf))
    file=OUT/"values.json"
    if file.exists():assert read(file)==fit
    else:write(file,fit)
    print("Opening policy fitted",fit["examples"],fit["held"],fit["held_mse"],flush=True)


if __name__=="__main__":main()
