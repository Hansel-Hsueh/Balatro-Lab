"""Run the released-teacher transfer on Jackdaw. No scheduling; all games retained."""
import argparse,json,time,os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import Counter
from importlib.metadata import version
from black_white_collect import collect,replay,digest,seed
from black_white_g60_dev01 import wilson
from functools import partial

ROOT=Path(__file__).resolve().parent
LAB=ROOT/'runs/black-white-goal60'

def init(mode):
    import black_white_collect as bc
    from bw60_transfer import decide,teacher
    teacher();bc.decide=partial(decide,mode=mode)

def files():
    names='bw60_panel.py bw60_transfer.py black_white_collect.py black_white_g60_dev01.py black_white_teacher_v2.py black_white_teacher_g60_bank.py black_white_teacher.py black_white_round_v2.py player_observation.py player_actions.py outcome.py native_visible.py native_history.py native_public_build.py native_hand_preview.py native_market_preview.py native_candidates.py az_campaign.py achievement_native.py copy_score.py copy_play.py .runtime/antezero/antezero-v0.2.0.pt .runtime/balatro_candidate_preview.pyd .runtime/balatro_market_preview.pyd .runtime/balatro_visible_preview.pyd .runtime/balatro_blue_draw.pyd .runtime/balatro_round_preview.pyd'.split()
    names.extend(str(p.relative_to(ROOT)) for p in (ROOT/'.runtime/antezero/antezero-0.2.0/agent/src/antezero_agent').rglob('*.py'));return {p:digest(ROOT/p) for p in names}

def main():
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('mode',choices=['market','full']);p.add_argument('games',type=int);p.add_argument('--workers',type=int,default=8);p.add_argument('--formal',action='store_true');a=p.parse_args();d=LAB/a.name
    ss=[seed('BW60-transfer/'+a.name,i) for i in range(a.games)];assert len(set(ss))==len(ss)
    # The dev-A panel may recur in historical manifests; no candidate here reuses even dev seeds.
    used=set()
    for base in ('black-white-v1','black-white-v2','black-white-goal60'):
        for f in (ROOT/'runs'/base).rglob('plan.json'):
            x=json.loads(f.read_text());used.update(x.get('seeds',[]));[used.update(v) for v in x.get('panels',{}).values()]
    assert not used.intersection(ss)
    assert not a.formal or a.games==512
    hashes=files();d.mkdir(parents=True,exist_ok=False);save=lambda f,x:(d/f).write_text(json.dumps(x,indent=2),encoding='utf8');save('plan.json',dict(hashes=hashes,mode=a.mode,formal=a.formal,seeds=ss,workers=a.workers,engine=version('jackdaw'),target='308/512 + complete replay'))
    start=time.perf_counter()
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(a.mode,)) as ex: rows=list(ex.map(collect,[(d,s,'custom') for s in ss]))
    sec=time.perf_counter()-start;w=sum(r['win'] for r in rows);steps=sum(r['steps'] for r in rows);report=dict(n=len(rows),wins=w,rate=w/len(rows),wilson95=wilson(w,len(rows)),secs=sec,games_s=len(rows)/sec,steps=steps,steps_s=steps/sec,loss_antes=dict(Counter(r['ante'] for r in rows if not r['win'])));save('report.json',dict(**report,results=rows));print(report,flush=True)
    start=time.perf_counter()
    with ProcessPoolExecutor(a.workers) as ex:verified=sum(ex.map(replay,[(d,r) for r in rows]))
    assert verified==steps and hashes==files();save('replay.json',dict(games=len(rows),steps=verified,seconds=time.perf_counter()-start,formal_pass=a.formal and w>=308));print('replayed',verified,flush=True)

if __name__=='__main__':main()
