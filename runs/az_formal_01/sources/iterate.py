"""Reward-driven cross-entropy policy search; validation selects, fresh holdout confirms.
All games start at ante 1 from random-like independent seeds, never reset a losing game.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import argparse, hashlib, json, math, secrets, shutil, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from jackdaw.bridge import SimBackend
from jackdaw.bridge.backend import RPCError
from agent import visible, blind, dic
from train import seed_for
from reward_v2 import AnteRewards
from outcome import final_proof
from plasma_policy import D, FEATURES, options

ROOT=Path(__file__).resolve().parent
def write(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)
def read(path):return json.loads(path.read_text(encoding='utf8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def src_id():return {n:sha(ROOT/n) for n in ('iterate.py','plasma_policy.py','reward_v2.py','agent.py','train.py','outcome.py')}
def wilson(w,n):
    if not n:return [0.,1.]
    p=w/n;k=1.95996398454;den=1+k*k/n;ctr=(p+k*k/(2*n))/den;d=k*math.sqrt(p*(1-p)/n+k*k/(4*n*n))/den
    return [ctr-d,ctr+d]
def masked(raw):
    v=visible(raw)
    for c,orig in zip(v['hand'],dic(raw.get('hand')).get('cards',[])):
        c['seal']='' if c['hidden'] else dic(orig.get('modifier')).get('seal','')
    v['used_vouchers']=[x for x in (raw.get('used_vouchers') or []) if isinstance(x,str)]
    return v
def single(z,seed):
    game=SimBackend()
    v=masked(game.handle('start',{'deck':'PLASMA','stake':'BLACK','seed':seed}))
    r=AnteRewards();total=[0.]*4;maxa=1;reject=0
    for step in range(1,1001):
        for _,m,p in options(v,z):
            try:n=masked(game.handle(m,p))
            except RPCError as e:
                if e.data.get('name') not in ('BAD_REQUEST','INVALID_STATE','NOT_ALLOWED'):raise
                reject+=1;continue
            break
        else:raise ValueError("no permitted candidate in "+str(v['state']))
        parts=r.step(v,m,n);total=[x+y for x,y in zip(total,parts)]
        maxa=max(maxa,min(n['ante_num'],8))
        if r.won or n['state']=='GAME_OVER':
            return {'seed':seed,'win':int(r.won),'end_proof':final_proof(v,m,n),'ante':maxa,'seen':sorted(r.boss_seen),'onehand':sorted(r.boss_onehand),'r':total,'steps':step,'reject':reject}
        v=n
    raise RuntimeError("1000 decisions limit -- failed run")
def worker(task):
    z,seeds=task;rows=[]
    for s in seeds:
        try:rows.append(single(z,s))
        except Exception as e:rows.append({'seed':s,'win':0,'ante':1,'seen':[],'onehand':[],'r':[0.]*4,'steps':0,'reject':0,'error':f'{type(e).__name__}: {e}'})
    return rows
def panels(pool,policies,seeds):
    tasks=[(z,seeds[j:j+6]) for z in policies for j in range(0,len(seeds),6)]
    result=list(pool.map(worker,tasks))
    n=(len(seeds)+5)//6
    return [[row for batch in result[i*n:(i+1)*n] for row in batch] for i in range(len(policies))]
def summary(rows):
    n=len(rows);w=sum(r['win'] for r in rows)
    return dict(n=n,wins=w,rate=w/n,ci95=wilson(w,n),mean_ante=float(np.mean([r['ante'] for r in rows])),
                mean_reward=np.mean([r['r'] for r in rows],axis=0).tolist(),steps=sum(r['steps'] for r in rows),
                late_boss={str(a):{'reached':sum(a in r['seen'] for r in rows),'single':sum(a in r['onehand'] for r in rows)} for a in range(5,9)},
                false_win_flags=sum(bool(r.get('end_proof',{}).get('raw_won')) and not r['win'] for r in rows),
                errors=sum('error' in r for r in rows),first_error=next((r['error'] for r in rows if 'error' in r),None))
def valkey(s):return (-s['errors'],s['wins'],s['mean_ante'])
def compact(s):return (s['wins'],s['n'],round(s['mean_ante'],3),s['errors'])
def verify_gate():
    gate=read(ROOT/'runs/verify.json')
    if not (gate.get('passed') and gate.get('cold_resume_match') and gate.get('original_files_unchanged')):raise ValueError('native smoke test required; no native game is accessed here')
def simulate(args):
    out=ROOT/'runs'/args.name
    if Path(args.name).name!=args.name:raise ValueError('invalid experiment name')
    out.mkdir(exist_ok=True)
    verify_gate()
    statefile=out/'state.json';historyfile=out/'rounds.json';ver=src_id()
    if statefile.exists():
        st=read(statefile)
        if st['code']!=ver:raise ValueError('policy/trainer code changed; use a new run name')
        if (args.validation,args.pop,args.games,args.seed)!=(st['validation'],st['pop'],st['games'],st['rng']):raise ValueError('resume requires same protocol, including validation size')
        hist=read(historyfile)[:st['next_round']]
    else:
        st=dict(code=ver,validation=args.validation,pop=args.pop,games=args.games,rng=args.seed,next_round=0,
                center=[0.]*D,spread=[1.3]*D,champion=[0.]*D,champion_round=0,features=list(FEATURES))
        if args.init:
            inp=read(Path(args.init));assert inp['features']==list(FEATURES);st['center']=st['champion']=inp['champion'];st['init']=sha(Path(args.init))
        hist=[]
    tag=hashlib.blake2s(args.name.encode(),digest_size=4).hexdigest();vseeds=[seed_for('V2val'+tag,i) for i in range(args.validation)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if 'best' not in st:
            rows=panels(pool,[st['champion']],vseeds)[0];st['initial']=st['best']=summary(rows)
            print('Initial validation (wins,n,mean ante,errors)', compact(st['initial']),flush=True)
            write(out/'val_initial.json',rows);write(statefile,st);write(historyfile,hist)
        for gen in range(st['next_round'],st['next_round']+args.rounds):
            rng=np.random.default_rng([args.seed,gen]);center=np.asarray(st['center']);spread=np.asarray(st['spread'])
            noise=rng.standard_normal(((args.pop+1)//2,D))
            theta=np.clip(center+np.concatenate(([np.zeros(D)],noise,-noise))[:args.pop]*spread,-4.,4.)
            # Distinct training seeds each generation, paired across policies to reduce seed noise.
            seeds=[seed_for('M2train'+tag,gen*args.games+j) for j in range(args.games)]
            cluster=panels(pool,theta,seeds);scores=[summary(x) for x in cluster]
            aux=[1.,1.,.75,.5,.25,0.][min(gen,5)]
            def fit(i):
                win,*h=scores[i]['mean_reward'];return (-scores[i]['errors'],win+aux*sum(h))
            order=sorted(range(len(theta)),key=fit,reverse=True)
            top=theta[order[:max(3,len(theta)//4)]]
            center=np.clip(.30*center+.7*top.mean(axis=0),-4,4)
            spread=np.clip(.65*spread+.35*top.std(axis=0),.32,1.65)
            proposals=[center.tolist(),theta[order[0]].tolist()]
            results=panels(pool,proposals,vseeds);vals=[summary(x) for x in results]
            j=max(range(len(vals)),key=lambda i:valkey(vals[i]))
            if valkey(vals[j])>valkey(st['best']):
                st.update(champion=proposals[j],best=vals[j],champion_round=gen+1)
                write(out/'val_best.json',results[j])
            st.update(next_round=gen+1,center=center.tolist(),spread=spread.tolist())
            files=out/'checkpoints';files.mkdir(exist_ok=True)
            write(files/f'round{gen+1:03}.json',dict(round=gen+1,features=list(FEATURES),center=proposals[0],train_winner=proposals[1],validation=vals,champion=st['champion'],code=ver))
            rec=dict(round=gen+1,train_episodes=len(theta)*len(seeds),unique_train_seeds=len(seeds),aux_weight=aux,training_policies=scores,validation=vals,best_round=st['champion_round'],best=st['best'])
            hist.append(rec);write(historyfile,hist);write(statefile,st)
            print('round',gen+1,'train episodes',rec['train_episodes'],'val candidates',[compact(s) for s in vals],'champion',compact(st['best']),flush=True)
    return out
def test_final(out,n,workers):
    verify_gate()
    if n<1000:raise ValueError('at least 1000 test games')
    d=out/'final';d.mkdir(exist_ok=False) # never replace or retest an already opened panel in this run
    st=read(out/'state.json');assert src_id()==st['code']
    pick=d/'frozen.json';write(pick,dict(champion=st['champion'],features=st['features'],round=st['champion_round'],code=st['code']))
    # Precommit to N and weights before random nonce for never-used test panel.
    nonce=secrets.token_hex(16);seeds=[seed_for('F2'+nonce,i) for i in range(n)]
    assert len(set(seeds))==n
    write(d/'protocol.json',dict(weights_sha256=sha(pick),n=n,nonce=nonce,strict_lower_bound=.50,require_no_errors=True))
    policies=[read(pick)['champion'],[0.]*D]
    with ProcessPoolExecutor(max_workers=workers) as pool:rows=panels(pool,policies,seeds)
    res=[summary(x) for x in rows]
    for label,data in zip(('trained','prior'),rows):write(d/(label+'.json'),data)
    summ=dict(trained=res[0],prior=res[1],met=(res[0]['ci95'][0]>.50 and res[0]['errors']==0),weights_sha256=sha(pick))
    write(d/'summary.json',summ);print('final:',json.dumps(summ),flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--rounds',type=int,default=4);p.add_argument('--pop',type=int,default=14)
    p.add_argument('--games',type=int,default=32);p.add_argument('--validation',type=int,default=144)
    p.add_argument('--seed',type=int,default=71041);p.add_argument('--workers',type=int,default=6)
    p.add_argument('--name',default='frontier_v2');p.add_argument('--init');p.add_argument('--final',type=int,default=0)
    args=p.parse_args()
    if not(0<=args.rounds<=64 and args.pop>=4 and args.validation>=1 and args.games>=1 and 1<=args.workers<=10):raise ValueError("invalid budget")
    out=simulate(args)
    if args.final:test_final(out,args.final,args.workers)
if __name__=='__main__':main()
