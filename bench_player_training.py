"""Fixed-seed CPU worker benchmark. All writes, including fsynced checkpoints, are temporary."""
import argparse
import hashlib
import json
import os
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import lab_experiment as lab
from lab_files import read_json
from lab_trace import Tape
from attention_spec import AttentionSpec


def run_bench(args):
    spec=AttentionSpec(3,4,64)
    if args.checkpoint:
        initial=read_json(Path(args.checkpoint));lab.clean_checkpoint(initial);initial['model_spec']=lab.checkpoint_spec(initial).to_dict()
    else:
        initial=lab.blank_checkpoint('b_black',1,'bench',lab.DEFAULT.copy(),spec)
    back,stake=initial['back'],initial['stake'];initial={**initial,'slot':'bench','config':{**initial['config'],'every':0}}
    import cProfile,pstats
    profile=cProfile.Profile() if args.profile else None
    timings=[];digest=weights=None;steps=0;threads=lab.torch_threads()
    for _ in range(args.repeats):
        seen=[]
        class CountTape(Tape):
            def record(self,summary):
                rec=super().record(summary);seen.append((rec['steps'],rec['win'],rec['reward'],rec['tape']));return rec
        with tempfile.TemporaryDirectory(prefix='balatro-bench-') as tmp,patch.object(lab,'DATA',Path(tmp)),patch.object(lab,'Tape',CountTape):
            slot=lab.selection(back,stake,'bench');lab.save(slot/'latest.json',initial)
            lab.run(back,stake,'bench','batch',2);seen.clear()  # warm imports, Torch and worker caches
            if profile:profile.enable()
            t=time.perf_counter();lab.run(back,stake,'bench','batch',args.games);timings.append(time.perf_counter()-t)
            if profile:profile.disable()
            final=read_json(slot/'latest.json');assert len(seen)==args.games and final['games']==initial['games']+2+args.games
            steps=sum(r[0] for r in seen);this=hashlib.sha256(json.dumps(seen,sort_keys=True).encode()).hexdigest()
            weight=hashlib.sha256(final['network']['f32'].encode('ascii')).hexdigest()
            if digest is not None and (digest!=this or weights!=weight):raise RuntimeError('Non-repeatable benchmark')
            digest,weights=this,weight
    if profile:pstats.Stats(profile).strip_dirs().sort_stats('cumtime').print_stats(40)
    median=statistics.median(timings)
    print(json.dumps(dict(shape=initial['model_spec'],back=back,stake=stake,start=initial['games']+2,games=args.games,steps=steps,
                          threads=threads,seconds=timings,steps_s=steps/median,games_min=60*args.games/median,trajectory_hash=digest,weight_hash=weights)))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--games',type=int,default=32);p.add_argument('--repeats',type=int,default=3);p.add_argument('--checkpoint',help='optional trusted read-only starting checkpoint');p.add_argument('--profile',action='store_true');p.add_argument('--threads',type=int,choices=range(1,17));a=p.parse_args()
    if min(a.games,a.repeats)<1:p.error('games and repeats must be positive')
    if a.threads is not None:os.environ['BALATRO_LAB_TORCH_THREADS']=str(a.threads)
    run_bench(a)
