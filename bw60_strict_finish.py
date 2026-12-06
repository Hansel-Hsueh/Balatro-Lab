"""Count a completed final-blind transition WITHOUT referee credit as a loss. No teacher changes.
Re-run the original locked panel in order, with complete tapes and independent replay for every seed.
"""
import argparse,gzip,json,os,secrets,time
from concurrent.futures import ProcessPoolExecutor
from collections import deque,Counter
from pathlib import Path
from black_white_collect import compact,advance,choices,Game,project,IllegalActionError,digest
from bw60_panel import files,init,wilson

def terminal(v,p):
    if p['clear'] or v['state']=='GAME_OVER':return True
    if v['ante_num']<=8:return False
    assert p['before_ante']==8 and v['state']=='ROUND_EVAL' and p['boss_status']=='DEFEATED',p
    return True # crossed Ante 8, not credited unless final_proof.clear

def game(job):
    out,ss,verify=job;g=Game.new(back='b_black',stake=1,seed=ss);key=secrets.randbits(64);v=project(g.player_view(key));assert (v['deck'],v['stake'])==('b_black',1);hist=deque(maxlen=8);reject=0;fn=out/(ss+'.jsonl.gz');tmp=fn.with_suffix('.partial');
    with gzip.open(fn if verify else tmp,'rt' if verify else 'wt',encoding='utf8',compresslevel=1) as f:
        for step in range(1,1201):
            cs=choices(v);old=v
            if verify:
                x=json.loads(f.readline());assert compact(v)==compact(x['view']) and len(cs)==x['count'];a=cs[x['choice']];assert a.engine()==x['action'];v,p=advance(g,v,a,key,hist)
            else:
                from black_white_collect import decide
                allowed=list(cs)
                while allowed:
                    a=decide(v,allowed)
                    try:v,p=advance(g,v,a,key,hist)
                    except IllegalActionError:allowed.remove(a);reject+=1;continue
                    break
                else:raise RuntimeError(('no candidates',ss,step))
                f.write(compact(dict(view=old,choice=cs.index(a),count=len(cs),action=a.engine()))+'\n')
            if terminal(v,p):break
        else:raise RuntimeError(('cap',ss))
        row=dict(seed=ss,win=p['clear'],ante=p['before_ante'],steps=step,proof=p,uncredited=not p['clear'] and v['ante_num']>8)
        if verify:
            end=json.loads(f.readline())['end'];assert not f.readline() and all(end[k]==x for k,x in row.items());return row
        f.write(compact(dict(end=dict(**row,rejected=reject)))+'\n')
    os.replace(tmp,fn);return row

def main():
    q=argparse.ArgumentParser();q.add_argument('plan',type=Path);q.add_argument('output',type=Path);a=q.parse_args();cfg=json.loads(a.plan.read_text());out=a.output;out.mkdir(parents=True,exist_ok=False);assert cfg['hashes']==files();ss=cfg['seeds'];assert len(ss)==len(set(ss))==512 and cfg['formal'];save=lambda p,x:(out/p).write_text(json.dumps(x,indent=2));save('plan.json',dict(**cfg,original=str(a.plan),strict_finish_hash=digest(Path(__file__)),accounting='identical policy and seeds; a completed but uncertified transition receives zero credit'))
    start=time.perf_counter()
    with ProcessPoolExecutor(cfg['workers'],initializer=init,initargs=(cfg['mode'],)) as ex:rows=list(ex.map(game,[(out,s,False) for s in ss]))
    sec=time.perf_counter()-start;n=len(rows);w=sum(r['win'] for r in rows);steps=sum(r['steps'] for r in rows);report=dict(n=n,wins=w,rate=w/n,wilson95=wilson(w,n),seconds=sec,games_s=n/sec,steps=steps,steps_s=steps/sec,uncredited=sum(r['uncredited'] for r in rows),bytes=sum(f.stat().st_size for f in out.glob('*.gz')));save('report.json',dict(**report,results=rows));print(report,flush=True)
    start=time.perf_counter()
    with ProcessPoolExecutor(cfg['workers']) as ex:verified=list(ex.map(game,[(out,s,True) for s in ss]))
    assert rows==verified and cfg['hashes']==files();save('replay.json',dict(games=n,steps=steps,seconds=time.perf_counter()-start,passed=w>=308));print('replayed',steps,'passed',w>=308)
if __name__=='__main__':main()
