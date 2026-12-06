"""Independent read-only certification of a completed F2 panel; no simulation, no retrying.
Optionally archive the exact enumerated policy/trainer sources in the frozen run.
"""
import argparse,hashlib,json,math,shutil
from pathlib import Path
from train import seed_for
from iterate import wilson
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf8'))
def verify(run,archive=False):
    d=run/'final';p=read(d/'protocol.json');f=read(d/'frozen.json');rows=read(d/'trained.json');s=read(d/'summary.json')
    digest=hashlib.sha256((d/'frozen.json').read_bytes()).hexdigest()
    assert p['weights_sha256']==s['weights_sha256']==digest
    n=len(rows);assert n>=1000 and p['n']==n
    seeds=[r['seed'] for r in rows]
    assert len(set(seeds))==n and seeds==[seed_for('F2'+p['nonce'],i) for i in range(n)]
    assert all(x.startswith('F') for x in seeds) # other phases use disjoint prefixes
    w=0;errors=0
    for r in rows:
        if 'error' in r:
            errors+=1;assert r['win']==0;continue
        t=r['end_proof']
        # Recompute success from the run-ending evidence. A raw won flag on GAME_OVER is a loss.
        ok=bool(t['state']=='ROUND_EVAL' and t['before_ante']==8 and t['after_ante']>8 and t['boss_status']=='DEFEATED' and t['target'] and t['raw_won'] and
                (t['score']>=t['target'] or (t['mr_bones'] and t['score']>=t['target']*.25)))
        assert int(ok)==r['win'] and r['win']==r['r'][0];w+=int(ok)
    ci=wilson(w,n)
    assert (w,errors)==(s['trained']['wins'],s['trained']['errors'])
    assert all(abs(x-y)<1e-11 for x,y in zip(ci,s['trained']['ci95']))
    assert bool(s['met'])==(ci[0]>.50 and errors==0)
    if archive:
        for name,h in f['code'].items():
            assert Path(name).name==name and name.endswith('.py')
            dst=d/'sources'/name;src=ROOT/name
            if dst.exists():assert hashlib.sha256(dst.read_bytes()).hexdigest()==h;continue
            assert hashlib.sha256(src.read_bytes()).hexdigest()==h,('source differs',name)
            dst.parent.mkdir(exist_ok=True);shutil.copyfile(src,dst)
    return dict(wins=w,n=n,ci95=ci,met=bool(s['met']),errors=errors)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--archive',action='store_true');args=p.parse_args()
    print(json.dumps(verify(args.run,args.archive)))
