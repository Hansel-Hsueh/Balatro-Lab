"""Campaign freeze -> fixed panel blocks -> independent re-count. No model call in audit."""
import argparse,math,secrets,hashlib,json,shutil,time,sys
from pathlib import Path
import numpy as np
from az_campaign import (ROOT,AZROOT,WEIGHTS,SHA,seeds,sig,read,write,init_model,run,az)
D=ROOT/'runs'/'az_formal_01'
FILES=['az_campaign.py','az_guard.rs','az_quickmask.rs','az_patch.py','az_look.py','az_tape.py','az_final.py','az_build.ps1','iterate.py']
N=2000; BLOCK=125
def former_seeds():
    old=set()
    def visit(v):
        if isinstance(v,dict):
            if isinstance(v.get('seed'),str):old.add(v['seed'])
            for x in v.values():visit(x)
        elif isinstance(v,list):
            for x in v:visit(x)
    for d in (ROOT/'runs').iterdir():
        if not d.is_dir() or d==D:continue
        for pat in ('games*.json','results.json','val_*.json','final/trained.json','final/prior.json'):
            for path in d.glob(pat):visit(read(path))
    # Older CEM training seed panels and early policy-gradient pilots.
    from train import seed_for
    old.update(seed_for('TRAIN',i) for i in range(1152))
    for nm in ('frontier_v2a','frontier_v2b','plasma_strict01'):
        st=read(ROOT/'runs'/nm/'state.json');t=hashlib.blake2s(nm.encode(),digest_size=4).hexdigest()
        old.update(seed_for('M2train'+t,i) for i in range(st['next_round']*st['games']))
    return old
def freeze():
    if D.exists():raise RuntimeError('formal panel already exists; never replace or redraw')
    D.mkdir();(D/'sources').mkdir()
    for f in FILES:shutil.copyfile(ROOT/f,D/'sources'/f)
    shutil.copyfile(AZROOT/'LICENSE',D/'sources'/'AnteZero-LICENSE.txt')
    w=read(ROOT/'runs/az_plasma_t1/adapter04.json');assert w['backbone']==sig(WEIGHTS)==SHA
    artifacts={f:sig(D/'sources'/f) for f in FILES}
    f=dict(backbone=SHA,pretrained='AnteZero v0.2.0',w=w['w'],guard=14,level=2,look=2,batch=48,threads=5,
           source=artifacts,upstream_zip=sig(AZROOT.parent/'src-v020.zip'),binary=sig(az.__file__),
           rule='vanilla 1.0.1o b_plasma, stake 4; one full unlock normal fresh run, no rerolling episode seed; strict final boss',
           primary='fixed 2000 seeds; two-sided Wilson 95% lower bound > 0.50. All assigned games in denominator. Zero errors/truncations.',
           telemetry='Post-step before reset. No GAME_OVER win. Ante 8 boss -> ROUND_EVAL, DEFEATED, ante increase, clears+1 and reached target or spent Mr Bones.')
    write(D/'frozen.json',f)
    freeze_hash=sig(D/'frozen.json')
    # A random nonce is drawn AFTER the artifact is frozen. Games are never screened by result.
    nonce=secrets.token_hex(24);past=former_seeds();ss=seeds(nonce,N)
    assert len(set(ss))==N and not(set(ss)&past),'seed collision: abort before simulation'
    write(D/'panel.json',dict(frozen_sha256=freeze_hash,n=N,blocksize=BLOCK,nonce=nonce,seeds=ss,n_previous_excluded=len(past)))
    print('frozen/public commits:',freeze_hash,sig(D/'panel.json'),flush=True)
def inputs():
    f=read(D/'frozen.json');p=read(D/'panel.json')
    assert f['binary']==sig(az.__file__) and f['backbone']==sig(WEIGHTS) and p['frozen_sha256']==sig(D/'frozen.json')
    assert all(sig(ROOT/k)==h==sig(D/'sources'/k) for k,h in f['source'].items())
    assert len(p['seeds'])==len(set(p['seeds']))==p['n']==N and p['seeds']==seeds(p['nonce'],N)
    return f,p
def blocks(lo,hi):
    f,p=inputs();m,c=init_model(f['threads'])
    assert 0<=lo<hi<=N//BLOCK
    for b in range(lo,hi):
        path=D/f'block{b:02}.json'
        if path.exists():raise RuntimeError(f'already executed: {b} (no replay/retry)')
        sl=p['seeds'][b*BLOCK:(b+1)*BLOCK];start=time.monotonic()
        rows,_=run(m,c,sl,f['w'],f['guard'],f['level'],f['batch'],False,look=f['look'],tapes=True)
        assert len(rows)==len(sl) and {r['seed'] for r in rows}==set(sl)
        write(path,rows)
        print(f'block {b+1}/{N//BLOCK} complete, {len(rows)} games ({time.monotonic()-start:.1f}s); no interim win rate',flush=True)
def audit():
    f,p=inputs();rows=[]
    for b in range(N//BLOCK):rows+=read(D/f'block{b:02}.json')
    assert len(rows)==len(set(r['seed'] for r in rows))==N and {r['seed'] for r in rows}==set(p['seeds'])
    sl=0;counts={a:[0,0] for a in range(5,9)}
    for r in rows:
        t=r['proof'];assert len(r['tape'])==r['steps'] and r['steps']>0
        ok=(t['before_ante']==8 and t['after_ante']>8 and t['phase0']==1 and t['phase1']==4 and t['boss'] and t['boss_defeated'] and t['raw_won']
            and t['played'] and r['tape'][-1].startswith('play ') and t['cleared_before']+1==t['cleared_after'] and t['target']>0
            and (t['score']>=t['target'] or t['bones'] and t['score']>=t['target']/4))
        assert int(ok)==r['win']==r['ret'][0] and bool(ok)==t['run_won']
        assert r['ret'][1]<=.280000001 and r['ret'][2]<=.040000001 and r['ret'][3]<=.016000001
        sl+=int(ok)
        for a in counts:
            counts[a][0]+=int(a in r['seen']);counts[a][1]+=int(a in r['single'])
    # Independent Wilson implementation, not the training selection routine.
    z=1.959963984540054;ctr=(sl+z*z/2)/(N+z*z);rad=z*math.sqrt(sl*(N-sl)/N+z*z/4)/(N+z*z)
    ci=[ctr-rad,ctr+rad]
    s=dict(wins=sl,n=N,rate=sl/N,ci95=ci,met=ci[0]>.5,late_boss={str(k):dict(reached=v[0],single=v[1]) for k,v in counts.items()},
           false_win_flags=sum(r['proof']['raw_won'] and not r['win'] for r in rows),errors=0,truncated=0,engine='AnteZero v0.2.0 (native 1.0.1o rules)',
           primary='fresh all-unlocked simulator; not personal-save or live-game win rate',frozen_sha256=sig(D/'frozen.json'),panel_sha256=sig(D/'panel.json'),
           blocks=[sig(D/f'block{i:02}.json') for i in range(N//BLOCK)])
    write(D/'summary.json',s);print(json.dumps({k:v for k,v in s.items() if k!='blocks'}))
if __name__=='__main__':
    par=argparse.ArgumentParser();par.add_argument('kind',choices=('freeze','run','audit'));par.add_argument('--lo',type=int);par.add_argument('--hi',type=int);a=par.parse_args()
    if a.kind=='freeze':freeze()
    if a.kind=='run':blocks(a.lo,a.hi)
    if a.kind=='audit':audit()
