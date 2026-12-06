"""Collect clone-ready public trajectories or replay them independently. Use a fresh output directory."""
import argparse, gzip, hashlib, json, math, os, secrets, time
from pathlib import Path
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from jackdaw.core import Game, IllegalActionError
from black_white_teacher import decide
from outcome import final_proof
from player_actions import moves
from player_observation import project

ROOT=Path(__file__).resolve().parent

def compact(x):return json.dumps(x,separators=(',',':'),ensure_ascii=False)
def seed(tag,i):return hashlib.sha256(f'black-white-clone-1/{tag}/{i}'.encode()).hexdigest()[:8].upper()
def choices(v):return moves(v,allow_swap=v['state']=='SHOP')
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def advance(g,v,a,key,hist):
    g.step(a.engine());n=project(g.player_view(key));proof=final_proof(v,a.trace()[0],n)
    items=[{'source_zone':z,'slot':i,**v[z][i]} for z,i in a.targets];hist.append((dict(op=a.op,ante_num=v['ante_num'],round_num=v['round_num']),items));n['history']=list(hist)
    return n,proof

def collect(job):
    directory,ss,teacher=job
    policy=decide
    if teacher=='v2':from black_white_teacher_v2 import decide as policy
    path=directory/(ss+'.jsonl.gz');tmp=path.with_suffix('.partial');g=Game.new(back='b_black',stake=1,seed=ss);key=secrets.randbits(64);v=project(g.player_view(key));assert (v['deck'],v['stake'])==('b_black',1);hist=deque(maxlen=8);reject=0
    with gzip.open(tmp,'wt',encoding='utf8',compresslevel=1) as f:
        for step in range(1,1201):
            all_moves=choices(v);allowed=list(all_moves);old=v
            while allowed:
                a=policy(old,allowed)
                try:v,proof=advance(g,old,a,key,hist)
                except IllegalActionError:allowed.remove(a);reject+=1;continue
                break
            else:raise RuntimeError(('no action',ss,step))
            f.write(compact(dict(view=old,choice=all_moves.index(a),count=len(all_moves),action=a.engine()))+'\n')
            if proof['clear'] or v['state']=='GAME_OVER':break
            if v['ante_num']>8:raise RuntimeError(('uncertified final transition',ss,proof))
        else:raise RuntimeError(('cap',ss))
        result=dict(seed=ss,win=proof['clear'],ante=old['ante_num'],steps=step,rejected=reject,proof=proof);f.write(compact(dict(end=result))+'\n')
    os.replace(tmp,path);return result

def replay(job):
    directory,row=job;ss=row['seed'];g=Game.new(back='b_black',stake=1,seed=ss);key=secrets.randbits(64);v=project(g.player_view(key));hist=deque(maxlen=8);done=False;steps=0
    with gzip.open(directory/(ss+'.jsonl.gz'),'rt',encoding='utf8') as f:
        for s in f:
            x=json.loads(s)
            if 'end' in x:
                assert done and x['end']==row and steps==row['steps'] and proof==row['proof'] and proof['clear']==row['win'];assert not f.readline();return steps
            assert not done and compact(v)==compact(x['view']);cs=choices(v);a=cs[x['choice']];assert len(cs)==x['count'] and a.engine()==x['action'];steps+=1
            v,proof=advance(g,v,a,key,hist);done=proof['clear'] or v['state']=='GAME_OVER'
    raise ValueError('missing terminal record')

def run():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--panel',default='heldout-A');p.add_argument('--games',type=int,default=128);p.add_argument('--workers',type=int,default=8);p.add_argument('--replay',action='store_true');p.add_argument('--teacher',choices=('v1','v2'),default='v1');a=p.parse_args();d=a.output
    if a.replay:
        report=json.loads((d/'report.json').read_text());start=time.perf_counter()
        with ProcessPoolExecutor(a.workers) as ex:steps=sum(ex.map(replay,[(d,r) for r in report['results']]))
        summary=dict(games=len(report['results']),steps=steps,seconds=time.perf_counter()-start);(d/'replay.json').write_text(compact(summary));print(summary);return
    assert a.games>0 and a.workers>0;d.mkdir(parents=True,exist_ok=False);ss=[seed(a.panel,i) for i in range(a.games)];assert len(set(ss))==len(ss)
    plan=dict(teacher='black-white/'+a.teacher[1:],schema='public-view-choice/1',deck='b_black',stake=1,workers=a.workers,panel=a.panel,seeds=ss,engine=version('jackdaw'),hashes={p:digest(ROOT/p) for p in ['black_white_teacher.py','black_white_collect.py','player_observation.py','player_actions.py','outcome.py','copy_score.py','native_visible.py','native_hand_preview.py','native_market_preview.py','.runtime/balatro_round_preview.pyd','.runtime/balatro_visible_preview.pyd']+(['black_white_teacher_v2.py','black_white_round_v2.py','.runtime/balatro_candidate_preview.pyd','.runtime/balatro_blue_draw.pyd'] if a.teacher=='v2' else [])});(d/'plan.json').write_text(compact(plan))
    start=time.perf_counter()
    with ProcessPoolExecutor(a.workers) as ex:rows=list(ex.map(collect,[(d,s,a.teacher) for s in ss]))
    sec=time.perf_counter()-start;n=len(rows);w=sum(r['win'] for r in rows);steps=sum(r['steps'] for r in rows);u=w/n;z=1.96;c=u+z*z/(2*n);rad=z*math.sqrt(u*(1-u)/n+z*z/(4*n*n));den=1+z*z/n
    report=dict(n=n,wins=w,rate=u,wilson95=[(c-rad)/den,(c+rad)/den],workers=a.workers,seconds=sec,games_s=n/sec,steps=steps,steps_s=steps/sec,loss_antes=dict(Counter(r['ante'] for r in rows if not r['win'])),compressed_bytes=sum(f.stat().st_size for f in d.glob('*.gz')));print(report);(d/'report.json').write_text(json.dumps(dict(**report,results=rows),indent=2))

if __name__=='__main__':run()
