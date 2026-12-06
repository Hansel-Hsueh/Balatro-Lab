"""Bounded BW60 paired development. Run from the project root; fresh output only."""
import contextlib, gzip, hashlib, json, math, os, secrets, time, traceback
from collections import deque,Counter
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from black_white_collect import choices, advance, replay, compact, seed, digest, project, Game, IllegalActionError
from black_white_teacher_v2 import decide as baseline
from black_white_teacher_g60_bank import decide as challenger

ROOT=Path('runs/black-white-goal60'); D=ROOT/'r01-bank'; SIDES=('v2','bank')

def dump(p,x):p.write_text(json.dumps(x,indent=2),encoding='utf8')

def episode(job):
    panel,side,ss,trace=job; out=D/panel/side; idx=[]; rejects=0; v={};proof={}
    try:
        g=Game.new(back='b_black',stake=1,seed=ss);key=secrets.randbits(64);hist=deque(maxlen=8);v=project(g.player_view(key)); assert (v['deck'],v['stake'])==('b_black',1)
        policy=baseline if side=='v2' else challenger
        with (gzip.open(out/(ss+'.jsonl.gz'),'wt',encoding='utf8',compresslevel=1) if trace else contextlib.nullcontext()) as f:
            for step in range(1,1201):
                old=v;cs=choices(old);allowed=list(cs)
                while allowed:
                    a=policy(old,allowed)
                    try:v,proof=advance(g,old,a,key,hist)
                    except IllegalActionError:allowed.remove(a);rejects+=1;continue
                    break
                else:raise ValueError('exhausted public actions')
                choice=cs.index(a);idx.append((choice,len(cs)))
                if f:f.write(compact(dict(view=old,choice=choice,count=len(cs),action=a.engine()))+'\n')
                if proof['clear'] or v['state']=='GAME_OVER':break
                if v['ante_num']>8:raise ValueError('uncertified transition')
            else:raise ValueError('step cap')
            row=dict(seed=ss,win=proof['clear'],ante=old['ante_num'],steps=step,rejected=rejects,proof=proof)
            if f:f.write(compact(dict(end=row))+'\n')
    except Exception:
        row=dict(seed=ss,win=False,ante=v.get('ante_num'),steps=len(idx),error=traceback.format_exc(),proof=proof)
    return row,idx

def wilson(w,n):
    p=w/n;z=1.96;den=1+z*z/n;c=p+z*z/(2*n);rad=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n));return [(c-rad)/den,(c+rad)/den]

def main():
    D.mkdir(parents=True,exist_ok=False)
    prior={str(p):json.loads(p.read_text())['seeds'] for ver in ('black-white-v1','black-white-v2') for p in Path('runs',ver).rglob('plan.json')}; used=set().union(*prior.values());panels={}
    for tag,n in [('dev-A',96),('confirm-01',128)]:
        seeds=[seed('BW60-'+tag,i) for i in range(n)];assert len(set(seeds))==n and not used.intersection(seeds);panels[tag]=seeds;used.update(seeds)
    dump(ROOT/'seeds-r01.json',dict(use='development only; dev-A fixed; confirm-01 sealed for r01',prior=list(prior),seeds=panels))
    oldplan=json.loads(Path('runs/black-white-v2/final-v2/plan.json').read_text());files=list(oldplan['hashes'])+['black_white_teacher_g60_bank.py',Path(__file__).name];hashes={p:digest(Path(p)) for p in files};assert all(hashes[p]==h for p,h in oldplan['hashes'].items())
    dump(D/'plan.json',dict(panels=panels,workers=8,hashes=hashes,engine=version('jackdaw'),sides=SIDES,full_traces='first 4 on dev-A per side',promotion='both net positive, one-sided exact discordance p<=0.05 on confirmation, zero errors',use='dev only'))
    summary={}
    for panel,seeds in panels.items():
        results={}; stats={};n=len(seeds)
        for side in SIDES:
            out=D/panel/side;out.mkdir(parents=True);jobs=[(panel,side,s,panel=='dev-A' and i<4) for i,s in enumerate(seeds)]
            start=time.perf_counter()
            with ProcessPoolExecutor(8) as ex, gzip.open(out/'indices.jsonl.gz','wt',encoding='utf8') as f:
                rows=[]
                for row,idx in ex.map(episode,jobs):
                    rows.append(row);f.write(compact(dict(seed=row['seed'],indices_counts=idx))+'\n')
            sec=time.perf_counter()-start;w=sum(r['win'] for r in rows);stats[side]=dict(wins=w,n=n,rate=w/n,wilson95=wilson(w,n),seconds=sec,games_s=n/sec,errors=sum('error' in r for r in rows),loss_antes=dict(Counter(r['ante'] for r in rows if not r['win'])))
            results[side]=rows;dump(out/'report.json',dict(**stats[side],results=rows));print(panel,side,stats[side],flush=True)
            if panel=='dev-A':dump(out/'replay.json',[dict(seed=r['seed'],steps=replay((out,r))) for r in rows[:4] if 'error' not in r])
        pairs=Counter(str(int(a['win']))+str(int(b['win'])) for a,b in zip(*results.values()));g=pairs['01'];l=pairs['10'];p=sum(math.comb(g+l,k) for k in range(g,g+l+1))/2**(g+l);summary[panel]=dict(stats=stats,pairs=pairs,net=g-l,p_one_sided=p);dump(D/'paired.json',summary)

if __name__=='__main__':main()
