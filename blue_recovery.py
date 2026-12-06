"""Refine a deck policy from reachable training positions and fresh openings, with paired continuations."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
if sys.argv[1:2]==["--learn"]:sys.path.insert(0,str(ROOT/".runtime/copyfast/python"))
import hashlib
import subprocess
import numpy as np
import torch
from achievement_decks import inventory,stage_path,check_gate,proof
from achievement_gate import certified
from achievement_shared import BasePolicy,examples,ordinary
from az_campaign import actioncode,az,make_env,read,seeds,sig,write
from budget_backbone_fit import Learner
from copy_blue_select import paired
from ladder_finetune import deploy,learnmodel,pack,update
from ladder_store import encode,sha,verdict


def reference(st):
    entries=[]
    for f in [st/"summary.json",*st.glob("*/summary.json")]:
        if not f.exists():continue
        summary=read(f);cp=f.parent/"candidate.json"
        if summary.get("replayed")==40 and cp.exists():
            assert summary["candidate_sha256"]==sha(encode(read(cp)))
            entries.append((summary["wins"],cp.parent==st,cp))
    return max(entries)[-1]


def initializer(base,examined):
    p=examined
    if "blue_relay" in p:
        from blue_relay import validate as experts
        p=experts(p)[p["blue_relay"]["route"][7]]
    if "phase_choices" in p:
        index=p["phase_choices"][4] if "vote_rules" not in p else 0
        adapter=p["phase_experts"][index]["lowrank"]
    else:adapter=p.get("lowrank","")
    out={k:base[k] for k in ("back","stake","source","backbone","parent","engine")}
    out.update(w=p["w"],lowrank=adapter,initial_attempt=sha(encode(base)),recovery_source=sig(__file__))
    if "budget" in p:out.update(budget=p["budget"],guard=p["guard"],budget_source=p["budget_source"])
    return out


def evaluate(p,ss):
    if "blue_draw" in p:
        from blue_draw_equity import evaluate as runner
    elif "blue_opening" in p:
        from blue_opening import evaluate as runner
    elif "blue_relay" in p:
        from blue_relay import evaluate as runner
    elif "blue_hand_order" in p:
        from blue_hand_order import exam as runner
    elif "blue_value" in p:
        from blue_build_value import evaluate as runner
    elif "vote_rules" in p:
        from achievement_vote import evaluate as runner
    elif "phase_choices" in p:
        from achievement_phase_policy import evaluate as runner
    elif "budget" in p:
        from economic_transfer import evaluate as runner
    elif "market_student" in p:
        from market_assess import evaluate as runner
    elif "public_guard" in p:
        from ordinary_public_guard import evaluate as runner
    elif "tag_weights" in p:
        from achievement_skip import evaluate as runner
    else:runner=ordinary
    return runner(p,ss)


def pool(st,d,base,plan):
    count=0;states=[];seen=set()
    for part in plan["tapes"]:
        file=ROOT/part
        assert sig(file)==plan["tapes"][part]
        for row in read(file):
            seed=row["seed"]
            if seed in seen:continue
            seen.add(seed)
            g=az.Game(seed,base["back"],base["stake"],False);visits={}
            rng=np.random.default_rng(int(hashlib.sha256(("ante-state/"+seed).encode()).hexdigest()[:12],16))
            for act in row["tape"]:
                if g.ante>=2 and (g.phase=="shop" or g.phase=="blind_select" or g.phase=="round" and g.chips==0):
                    bucket=0 if g.ante<=3 else 1 if g.ante<=5 else 2
                    when=float(rng.random())
                    if bucket not in visits or when>visits[bucket][0]:visits[bucket]=when,g.clone(),g.ante
                g.step(act)
            assert g.is_terminal() and g.run_won==bool(row["win"]) and g.chips==row["proof"]["score"]
            for section,(_,snapshot,ante) in visits.items():states.append((seed,snapshot,ante,section,int(row["win"])))
            count+=1
    assert count>=40 and len(states)>65
    info=dict(sources=plan["tapes"],games=count,positions=len(states),training_seeds=sorted(seen))
    if (d/"positions.json").exists():assert read(d/"positions.json")==info
    else:write(d/"positions.json",info)
    return states


def collect(p,model,cfg,jobs,key):
    back,stake=p["back"],p["stake"];n=len(jobs)
    e=make_env(cfg,num_envs=n,seed=49238,backs=[back],stakes=[stake],endless=False,max_ante=8,threads=4,snapshot_prob=0.,
               practice_prob=0.,order_label_rate=0.,allow_skip="budget" in p)
    e.install_worlds([g for _,_,_,g in jobs])
    actor=Learner(model,p,key) if "budget" in p else BasePolicy(model,p,key)
    active=np.ones(n,bool);ret=np.zeros((n,4));traces=[[] for _ in jobs];rows=[None]*n
    for _ in range(1600):
        if not active.any():break
        op,cm,ds,samples=actor.act(e,active)
        overwritten=np.zeros(n,bool)
        if "budget" in p:
            m=np.asarray(e.guard_moves(op.tolist(),cm.tolist(),ds.tolist(),6,1));overwritten=m[:,3].astype(bool)
            op,cm,ds=m[:,0].astype(np.int32),m[:,1].astype(np.uint32),m[:,2].astype(np.int32)
        special={}
        for i in np.flatnonzero(active&(e.glob_f[:,0]==1)&(e.glob_f[:,29]>.5)&(e.glob_i[:,0]==1)):
            special[i]=e.game(int(i)),actioncode(e.ops[i,op[i]],cm[i],ds[i])
        _,done,tr=e.step(op,cm,ds);assert not np.any(tr&active)
        end={v[0]:v for v in e.pop_episodes()};last=e.audit_last()
        for i in np.flatnonzero(active):
            a=last[i];clear=bool(a[2] and a[6]==4 and a[5]>a[0] and a[13]==a[14]+1)
            won=int(clear and a[0]==8 and a[9]);progress=np.clip(a[7]/max(1,a[3]),0,1)-np.clip(a[4]/max(1,a[3]),0,1)
            reward=(won,.025*int(clear and a[0]<8),.001*int(a[12])*max(0,progress),0.)
            ret[i]+=reward;sample=None if overwritten[i] else samples.get(i)
            if sample is not None or any(reward):traces[i].append((int(a[0]),int(a[1]),sample,reward))
            if done[i]:
                pr=proof(a,special.get(i));ep=end[i];group,seed,ante,_=jobs[i]
                assert verdict(pr)==bool(won)==ep[5] and ep[2:4]==(back,stake) and not ep[9] and not ep[10]
                rows[i]=dict(seed=seed,group=group,start_ante=ante,win=won,proof=pr,ret=ret[i].tolist())
                active[i]=False
    assert not active.any() and e.invalid_actions()==0
    return rows,traces


def learn(d):
    plan=read(d/"plan.json");base=read(d/"initial.json");st=d.parent;states=pool(st,d,base,plan)
    completed=max((int(f.stem[9:]) for f in d.glob("candidate[0-9][0-9].json")),default=0)
    p=read(d/f"candidate{completed:02}.json") if completed else base
    net,cfg,params=learnmodel(p);opt=torch.optim.AdamW(params.values(),lr=.00023,weight_decay=.008)
    if completed:opt.load_state_dict(torch.load(d/f"optimizer{completed:02}.pt",weights_only=True))
    for t in range(completed,plan["rounds"]):
        progress=inventory()
        if max(progress.get(base["back"],{}),default=0)+1!=base["stake"]:return
        model,cfg=deploy(p);rng=np.random.default_rng(523810+t)
        jobs=[];seq=0
        fresh=seeds(f"BLUE-RECOVERY-FRESH-{base['back']}-{base['stake']}",plan["fresh"],t*plan["fresh"])
        for seed in fresh:
            world=az.Game(seed,base["back"],base["stake"],False);jobs.extend((seq,seed,1,world.clone()) for _ in range(3));seq+=1
        for section in range(3):
            for victory in (0,1):
                group=[s for s in states if s[3:]==(section,victory)]
                if not group:group=[s for s in states if s[3]==section]
                if not group:group=states
                for j in rng.choice(len(group),size=plan["per_stratum"],replace=len(group)<plan["per_stratum"]):
                    seed,root,ante,_,_=group[int(j)];world=root.clone()
                    world.resample_hidden(f"BLUE-RECOVERY-{base['back']}-{base['stake']}-{t}-{seq}")
                    jobs.extend((seq,seed,ante,world.clone()) for _ in range(3));seq+=1
        rows=[];data=[]
        for off in range(0,len(jobs),72):
            rr,tr=collect(p,model,cfg,jobs[off:off+72],22107+t*100+off)
            data+=examples([dict(r,seed=str(r["group"])) for r in rr],tr);rows+=rr
        del model
        stats=update(net,params,opt,data,t+81500,5500)
        p=dict(base,lowrank=pack(params),recovery_round=t+1)
        write(d/f"games{t+1:02}.json",rows);write(d/f"fit{t+1:02}.json",stats)
        torch.save(opt.state_dict(),d/f"optimizer{t+1:02}.pt");write(d/f"candidate{t+1:02}.json",p)
        print("Recovery curriculum",base["back"],base["stake"],t+1,len(rows),flush=True)


def train(back,stake):
    if max(inventory().get(back,{}),default=0)+1!=stake or stake>5 or certified(back,stake)[0]>=24:return
    st=stage_path(back,stake);d=st/"blue-recovery-1";d.mkdir(exist_ok=True);_,base=check_gate(back,stake)
    if (d/"plan.json").exists():
        plan=read(d/"plan.json");ref=ROOT/plan["reference"];assert sig(ref)==plan["reference_hash"] and plan["source"]==sig(__file__)
    else:
        ref=reference(st);initial=initializer(base,read(ref));fileset=[f for f in (st/"blue-hands-1/train-1.json",*sorted(st.glob("teacher-shop-*/train-1.json"))) if f.exists()]
        if not fileset:
            data=d/"train-openings.json"
            if not data.exists():write(data,evaluate(read(ref),seeds(f"BLUE-RECOVERY-BANK-{back}-{stake}",80)))
            fileset=[data]
        plan=dict(source=sig(__file__),reference=ref.relative_to(ROOT).as_posix(),reference_hash=sig(ref),initial=sha(encode(initial)),
                  tapes={f.relative_to(ROOT).as_posix():sig(f) for f in fileset},fresh=12,per_stratum=6,
                  rounds=24,checks=[12,24],panels=[64,80],selection="independent total wins against deployed reference")
        write(d/"initial.json",initial);write(d/"plan.json",plan)
    if not (d/f"candidate{plan['rounds']:02}.json").exists():
        subprocess.run([sys.executable,"-B","-u",__file__,"--learn",str(d)],check=True)
    if max(inventory().get(back,{}),default=0)+1!=stake:return
    held={};b=None
    for label,n in zip(("A","B"),plan["panels"]):
        ss=seeds(f"BLUE-RECOVERY-HELD-{back}-{stake}-{label}",n)
        assert not set(ss)&set(read(d/"positions.json")["training_seeds"])
        basefile=d/f"baseline-{label}.json"
        if not basefile.exists():write(basefile,evaluate(read(ref),ss))
        held[label]={}
        for k in plan["checks"] if label=="A" else [best]:
            f=d/f"held-{label}-{k}.json"
            if not f.exists():write(f,evaluate(read(d/f"candidate{k:02}.json"),ss))
            held[label][k]=paired(read(f),read(basefile))
        write(d/"development.json",held)
        if label=="A":
            best=max(held[label],key=lambda k:held[label][k]["wins"])
            if held[label][best]["improved"]<=held[label][best]["lost"]:break
        else:b=held[label][best]
    good=bool(b and b["improved"]>b["lost"])
    write(d/"decision.json",dict(best=best,first=held["A"],confirm=b,qualified=good))
    if good and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,folder=d.name,alternative=evaluate)


if __name__=="__main__":
    if sys.argv[1]=="--learn":learn(Path(sys.argv[2]))
    else:train(sys.argv[1],int(sys.argv[2]))
