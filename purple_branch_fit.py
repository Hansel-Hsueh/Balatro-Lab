"""Learn paired public market preferences from divergent training games on the same opening."""
from collections import Counter,defaultdict
import hashlib
from pathlib import Path
import numpy as np
from az_campaign import ROOT,actioncode,az,read,sig,write
from native_visible import CENTER
from sim_public_view import signed_exp

OUT=ROOT/"runs/achievement-training/purple-branch-preferences"
KINDS=(6,8,9,10,11,12,13,15,16)
ITEMS=["joker","planet","tarot","voucher","arcana","celestial","buffoon","standard","spectral","other"]


def category(key):
    if key.startswith("j_"):return "joker"
    if key.startswith("v_"):return "voucher"
    if key.startswith("p_"):return key.split("_")[1]
    if key.startswith("c_"):
        return "planet" if key in {"c_"+k for k in "eris ceres planet_x neptune mars earth jupiter saturn venus uranus mercury pluto black_hole".split()} else "tarot"
    return "other"


NAMES={v:k for k,v in CENTER.items()}


def features(o):
    n=int(o["n_ops"]);nt=int(o["n_tokens"]);ids=o["tok_i"][:nt];values=o["tok_f"][:nt]
    f=o["glob_f"];ante=float(f[0]);cash=float(f[7]);area=int(o["glob_i"][0])
    if area not in (2,3):return {}
    owned=ids[:,0]==2
    slots=float(f[10])*5;free=slots-owned.sum();risk=np.clip(1-min(float(f[156]),float(f[159])),-1,1.5)
    context=np.array([1.,ante,ante**2,min(cash,3.),float(cash<.6),min(2.,max(0.,cash-1)),
                      min(2.,max(0.,free))/2,risk,float(area==3),float(owned.sum()<=2),
                      float(f[157]),float(f[160]),np.clip(float(f[14]),0,3)/2])
    hands=ids[:,0]==10
    level=float(np.max(values[hands,0])) if hands.any() else 0.
    candidates={}
    for j,row in enumerate(o["ops"][:n]):
        kind=int(row[0])
        if kind not in KINDS or row[2]!=0 or row[3]!=0 or row[6]>1:continue
        idx=int(row[1]);subject=kind in (6,8,9,10,11,15)
        z=values[idx] if subject else np.zeros(values.shape[1]);key=NAMES.get(int(ids[idx,1]),"") if subject else ""
        name=category(key);item=ITEMS.index(name) if name in ITEMS else 9
        direction=-1. if kind==6 else 1.
        buy=kind in (8,9,10,11);price=float(z[2]) if buy else 0.
        if kind==12:price=float(f[14])/2
        if kind==6:price=-float(z[3])
        spend=price*10/25
        families=np.zeros((len(KINDS),len(context)));families[KINDS.index(kind)]=context
        item_features=np.zeros((len(ITEMS),6));lookup=np.zeros(64)
        if subject:
            item_features[item]=direction*np.array([1,ante,risk,min(2.,cash),level,free>0])
            lookup[(int(ids[idx,1])*31+3)%64]=direction
        gain=np.clip(z[26:30],-3,3)*direction;edition=int(ids[idx,5]) if subject else 0
        details=np.r_[price,price*ante,price*risk,min(2.,cash-spend),int(cash>=1 and cash-spend<1),
                      gain,gain*ante,gain*risk,float(z[15])*direction,float(z[18])*direction,
                      np.eye(5)[edition]*direction if subject and edition<5 else np.zeros(5)]
        cmd=actioncode(row,0,0)
        candidates[cmd]=(j,np.r_[families.ravel(),item_features.ravel(),lookup,details].astype(np.float32))
    return candidates


def load_games(plan):
    result=defaultdict(dict)
    for fname,digest in plan["files"].items():
        f=ROOT/fname;assert sig(f)==digest
        rows=read(f)
        if not isinstance(rows,list) or not rows or not isinstance(rows[0],dict) or "tape" not in rows[0]:continue
        for r in rows:
            if not r.get("back") or r.get("stake",0)<3 or not r.get("tape"):continue
            from ladder_store import verdict
            assert not r.get("error") and not r.get("truncated") and verdict(r["proof"])==bool(r["win"])
            result[(r["back"],r["stake"],r["seed"])][tuple(r["tape"])]=bool(r["win"])
    return result


def examples(games):
    x=[];groups=[];seen=set()
    for (back,stake,seed),paths in sorted(games.items()):
        if len(set(paths.values()))!=2:continue
        for tape,won in paths.items():
            checked=az.Game(seed,back,stake,False)
            for action in tape:checked.step(action)
            assert checked.is_terminal() and checked.run_won==won
        wins=[a for a in paths if paths[a]];loss=[b for b in paths if not paths[b]]
        branches=defaultdict(set)
        for a in wins:
            for b in loss:
                k=next((j for j,(u,v) in enumerate(zip(a,b)) if u!=v),None)
                if k is not None:branches[a[:k]].add((a[k],b[k]))
        for prefix,moves in branches.items():
            g=az.Game(seed,back,stake,False)
            for cmd in prefix:g.step(cmd)
            if g.phase not in ("shop","pack"):continue
            choices=features(g.encode(0,True,True,False))
            for winner,loser in moves:
                if winner not in choices or loser not in choices or (loser,winner) in moves:continue
                diff=choices[winner][1]-choices[loser][1]
                if np.any(diff):x.append(diff);groups.append(seed);seen.add(seed)
    return np.array(x),np.array(groups),seen


def fit(x,groups,lam):
    counts=Counter(groups)
    weights=np.array([1./np.sqrt(counts[s]) for s in groups]);w=np.zeros(x.shape[1])
    # Squared shrinkage also stabilizes features shared by ordinal market actions.
    for _ in range(15):
        pred=1/(1+np.exp(-np.clip(x@w,-24,24)));var=np.maximum(.001,pred*(1-pred))*weights
        grad=x.T@((pred-1)*weights)+lam*w
        step=np.linalg.solve((x.T*var)@x+lam*np.eye(len(w)),grad)
        w-=step
        if np.max(np.abs(step))<1e-5:break
    return w


def main():
    OUT.mkdir(exist_ok=True,parents=True);pf=OUT/"plan.json"
    if not pf.exists():
        fs=sorted(f for f in (ROOT/"runs/achievement-decks").glob("b_*/stake-*/*/train-*.json") if "confirm" not in f.parent.name)
        write(pf,dict(source=sig(__file__),files={f.relative_to(ROOT).as_posix():sig(f) for f in fs},ridge=32.,
                      test_fold=4,rule="seed-grouped held accuracy above 53% and log loss below log(2)"))
    plan=read(pf);assert plan["source"]==sig(__file__)
    games=load_games(plan);x,group,seen=examples(games)
    split=np.array([int(hashlib.sha256(("purple-pairs/"+s).encode()).hexdigest()[:8],16)%5 for s in group])
    test=split==plan["test_fold"];assert test.sum()>100 and len(seen)>200
    w=fit(x[~test],group[~test],plan["ridge"]);s=x[test]@w
    acc=float(np.mean((s>0)+.5*(s==0)));loss=float(np.logaddexp(0,-s).mean())
    eligible=acc>.53 and loss<np.log(2.)
    result=dict(source=sig(__file__),plan=sig(pf),positions=len(x),unique_branch_seeds=len(seen),
                total_distinct_complete_tapes=sum(len(a) for a in games.values()),held_positions=int(test.sum()),
                held_accuracy=acc,held_log_loss=loss,eligible=bool(eligible),training_seeds=sorted({k[2] for k in games}),
                weights=fit(x,group,plan["ridge"]).tolist() if eligible else [])
    write(OUT/"fit.json",result);print({k:v for k,v in result.items() if k not in ("training_seeds","weights")},flush=True)


if __name__=="__main__":main()
