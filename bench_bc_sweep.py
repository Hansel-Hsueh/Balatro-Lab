"""Compare warmed game-scheduled BC on identical complete episodes, starting from a paused job.

Read-only inputs. Includes per-game tail batches, cache reads, gradient transfer and AdamW;
excludes startup, scan, checkpoint writes and game validation. Each trial resets model AND Adam.
"""
import argparse
import json
from pathlib import Path
import random
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from bc_data import batches, scan, fingerprint
from bc_features import FeatureCache
from bc_lanes import BCLanes
from black_white_bc import load_optimizer
from lab_files import read_json
from lab_clone_pretrain import _episode_path, _settings, sources
from player_attention import restore


def benchmark(args):
    job = args.job.resolve()
    s = _settings(read_json(job/'settings.json'))
    selected = read_json(job/'selection.json')
    cp = read_json(job/'model/latest.json')
    cursor = cp['bc_cursor']
    if selected['settings'] != s or cursor['contract'] != fingerprint(s):
        raise ValueError('benchmark requires a matching pinned game schedule')
    source = sources()[s['source']]
    pinned = dict(selected['files'])
    manifest = read_json(job/'model/manifest.json')
    if fingerprint(manifest) != cp['behavior_clone']['manifest_sha256']:
        raise ValueError('BC manifest changed')
    by_hash = {sha: name for name, sha in pinned.items()}
    epoch, i = divmod(cursor['games'], len(pinned))
    def ordered(epoch):
        rows = sorted(manifest['train'], key=lambda x: x['seed'])
        random.Random(s['seed']+epoch).shuffle(rows)
        return rows
    panel = (ordered(epoch)[i:] + ordered(epoch+1))[:args.games+1]
    if len(panel) < args.games+1:
        raise ValueError('not enough episodes for benchmark')
    paths = [_episode_path(source, by_hash[r['sha256']]) for r in panel]
    expected = dict(zip(paths,(r['sha256'] for r in panel)))
    torch.set_num_threads(1)
    def reset():
        model = restore(cp['network'])
        opt = torch.optim.AdamW(model.parameters(), lr=s['rate'], weight_decay=1e-4)
        load_optimizer(opt, job/'model'/cursor['optimizer_file'], cursor['optimizer_sha256'])
        return model, opt
    with TemporaryDirectory() as tmp, FeatureCache(tmp, 1) as cache:
        episodes = {e.path:e for e in scan(list(dict.fromkeys(paths)), expected_digests=expected, feature_cache=cache)}
        warm, *cases = [episodes[p] for p in paths]
        print(json.dumps(dict(from_game=cursor['games'], spec=cp['model_spec'], seeds=[e.seed for e in cases],
                              network_sha256=cp['behavior_clone']['network_sha256'])), flush=True)
        for w in args.lanes:
            with BCLanes(w, 1) as pool:
                model,opt = reset()
                for batch in batches([warm], max(args.batch_sizes), buffer_size=max(args.batch_sizes)):
                    pool.train_batch(model,opt,batch)
                records = {b:[] for b in args.batch_sizes}
                for rep in range(args.repeats):
                    order=list(args.batch_sizes)
                    random.Random(123+rep).shuffle(order)
                    for b in order:
                        model,opt = reset(); steps=updates=hits=0; ce=0.
                        t=perf_counter()
                        for e in cases:
                            for batch in batches([e], b, buffer_size=b):
                                loss,n=pool.train_batch(model,opt,batch)
                                steps+=len(batch); ce+=len(batch)*loss; hits+=n; updates+=1
                        seconds=perf_counter()-t
                        record=dict(batch=b,lanes=pool.lanes,rep=rep,decisions=steps,updates=updates,seconds=seconds,
                                    decisions_s=steps/seconds,train_ce=ce/steps,accuracy=hits/steps)
                        print(json.dumps(record),flush=True);records[b].append(record['decisions_s'])
                for b,v in records.items():
                    print(json.dumps(dict(batch=b,lanes=w,median_decisions_s=round(median(v),1))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job',type=Path,required=True,help='paused game-scheduled BC directory or extracted backup')
    p.add_argument('--batch-sizes',nargs='+',type=int,choices=range(1,65),default=[16,32,64])
    p.add_argument('--lanes',nargs='+',type=int,choices=range(1,9),default=[4,6,8])
    p.add_argument('--games',type=int,default=12)
    p.add_argument('--repeats',type=int,default=2)
    a=p.parse_args()
    if min(a.games,a.repeats)<1:p.error('positive game/repeat counts required')
    benchmark(a)
