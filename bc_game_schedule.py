"""Game-boundary BC scheduler. Teacher episodes are training only; validation plays the game."""
import math
from pathlib import Path
import random
import re
from time import monotonic, perf_counter

import torch

from attention_spec import AttentionSpec
from bc_data import batches, check_evaluation_seeds, fingerprint
from bc_lanes import BCLanes
from bc_tuning import effective
from black_white_bc import save_optimizer, load_optimizer
import lab_experiment as lab
from lab_files import read_json, save_json
from lab_speed import BatchRate
from player_attention import BC_HEAD, dump, fresh_model, restore

SCHEMA = 'balatro-behavior-clone/games-2'


def provenance(value):
    """Portable seed fence, including the fixed panel used for model selection."""
    keys = {'schema','objective','train_seeds','validation_seeds','manifest_sha256',
            'network_sha256','epochs','updates','games_seen'}
    if (set(value) != keys or value['schema'] != SCHEMA or value['objective'] != 'executed-action-ce'
            or any(type(value[k]) is not int or value[k] < 0 for k in ('epochs','updates','games_seen'))
            or any(not isinstance(value[k], str) or not re.fullmatch('[0-9a-f]{64}',value[k])
                   for k in ('manifest_sha256','network_sha256'))):
        raise ValueError('invalid game-scheduled BC provenance')
    for key,limit in [('train_seeds',5000),('validation_seeds',256)]:
        seeds=value[key]
        if not isinstance(seeds,list) or not 1<=len(seeds)<=limit or any(not isinstance(s,str) or not 1<=len(s)<=64 for s in seeds):
            raise ValueError('invalid BC seeds')
    check_evaluation_seeds(value['train_seeds'],None)
    check_evaluation_seeds(value['validation_seeds'],{'train_seeds':value['train_seeds']})
    if value['epochs'] != value['games_seen']//len(value['train_seeds']):
        raise ValueError('BC epoch and game cursor disagree')
    return dict(value)


def panel(base, count):
    # Numeric start, stride two, rendered as eight hex characters for the engine.
    return [f'{base+2*i:08X}' for i in range(count)]


def metrics(totals):
    loss,hits,n=totals
    return dict(loss=loss/n if n else None,accuracy=hits/n if n else None,decisions=n)


def run(directory, settings, episodes, *, resume):
    d=Path(directory);out=d/'model';out.mkdir(exist_ok=True)
    latest,best_path=out/'latest.json',out/'best.json'
    episodes=sorted(episodes,key=lambda e:e.seed)
    n=len(episodes);total=n*settings['rounds']
    if n!=settings['episodes'] or len({(e.back,e.stake) for e in episodes})!=1:
        raise ValueError('BC training tapes must match the requested count and use one deck/stake')
    back,stake=episodes[0].back,episodes[0].stake
    train_seeds=[e.seed for e in episodes];valid_seeds=panel(settings['verify_seed'],settings['verify_games'])
    check_evaluation_seeds(train_seeds,None)
    check_evaluation_seeds(valid_seeds,{'train_seeds':train_seeds})
    manifest=dict(schema=SCHEMA,train=[e.identity() for e in episodes],fixed_panel=valid_seeds)
    identity=fingerprint(manifest);spec=AttentionSpec.parse(settings['model_spec']);contract=fingerprint(settings)
    cursor=dict(contract=contract,games=0,updates=0,sums=[0.,0,0],history=[],validations=[],best=None,
                pending_validation=False,best_optimizer=None)
    cp=None
    if latest.is_file():
        if not resume:raise FileExistsError('BC latest already exists')
        cp=read_json(latest);p=provenance(cp['behavior_clone']);cursor=cp['bc_cursor']
        if (cursor['contract']!=contract or cp['games']!=0 or (cp['back'],cp['stake'])!=(back,stake)
                or cp['model_spec']!=spec.to_dict() or p['manifest_sha256']!=identity or p['train_seeds']!=train_seeds
                or p['validation_seeds']!=valid_seeds or p['network_sha256']!=fingerprint(cp['network'])
                or p['games_seen']!=cursor['games'] or p['updates']!=cursor['updates'] or not 0<=cursor['games']<=total
                or len(cursor['history'])!=p['epochs'] or fingerprint(read_json(out/'manifest.json'))!=identity):
            raise ValueError('BC 快照与训练配置、权重、数据或验证面板不符')
        model=restore(cp['network'],spec)
    else:
        if best_path.exists():raise ValueError('latest 缺失，不能从 best 猜测进度')
        save_json(out/'manifest.json',manifest)
        model=fresh_model(spec,seed=settings['seed'],head_kind=BC_HEAD)
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings['rate'],weight_decay=1e-4)
    if cp:
        filename=cursor['optimizer_file']
        if not re.fullmatch(r'optimizer-[0-9]+-[0-9a-f]{12}\.npz',filename):raise ValueError('invalid optimizer reference')
        load_optimizer(optimizer,out/filename,cursor['optimizer_sha256'])
        if cursor['best'] and cursor['best']['games']==cursor['games']:
            old=read_json(best_path) if best_path.is_file() else None
            if not old or old.get('behavior_clone')!=p:
                save_json(best_path,cp)  # repair a crash between latest and best publication
    performance=effective(d,cp,settings)
    batch_size=performance['batch_size']
    saved=cursor['games'] if cp else None
    save_marker,verify_marker,pause=(d/k for k in ('save','verify','pause'))
    last_report=0.
    rate=BatchRate()

    def report(status,phase,*,force=True):
        nonlocal last_report
        now=monotonic()
        if not force and now-last_report<.5:return
        last_report=now
        row=metrics(cursor['sums'])
        if not row['decisions'] and cursor['history']:row=cursor['history'][-1]['train']
        info=dict(status=status,phase=phase,round=cursor['games']//n,rounds=settings['rounds'],
                  games=cursor['games'],total_games=total,latest_games=saved,steps_s=rate.steps_s(),performance=performance,**row,
                  history=cursor['history'][-20:],validations=cursor['validations'],best=cursor['best'])
        save_json(d/'progress.json',info)
        return info

    def commit(*,improved=False):
        nonlocal saved
        g=cursor['games'];name,digest=save_optimizer(optimizer,out,g)
        cursor.update(optimizer_file=name,optimizer_sha256=digest)
        if improved:cursor['best_optimizer']=name
        network=dump(model)
        info=dict(schema=SCHEMA,objective='executed-action-ce',epochs=g//n,updates=cursor['updates'],games_seen=g,
                  train_seeds=train_seeds,validation_seeds=valid_seeds,manifest_sha256=identity,network_sha256=fingerprint(network))
        snap=lab.blank_checkpoint(back,stake,'bc-game',lab.config(lab.DEFAULT),spec)
        snap.update(network=network,init_seed=settings['seed'],behavior_clone=info,bc_cursor=cursor)
        save_json(latest,snap)
        if improved:save_json(best_path,snap)
        saved=g
        # Only the optimizer states referenced by live snapshots need to survive.
        for old in out.glob('optimizer-*.npz'):
            if old.name not in (name,cursor['best_optimizer']):old.unlink(missing_ok=True)

    def validate(lanes):
        report('running','validation');g=cursor['games']
        try:
            result=lanes.validate(model,valid_seeds,back=back,stake=stake,step_cap=settings['verify_cap'])
        except Exception:
            # Keep this trained model resumable; retry the same pending panel
            # before taking another optimizer step. Never rank partial panels.
            cursor['pending_validation']=True;commit();report('failed','validation');raise
        record=dict(games=g,**result)
        improved=cursor['best'] is None or result['wins']>cursor['best']['wins']
        if improved:cursor['best']=record
        cursor['validations']=(cursor['validations']+[record])[-20:]
        cursor['pending_validation']=False
        commit(improved=improved)
        verify_marker.unlink(missing_ok=True)

    prior_epoch=None
    with BCLanes(performance['lanes'],settings['threads']) as lanes:
        if cursor['pending_validation']:validate(lanes)
        while cursor['games']<total:
            epoch,index=divmod(cursor['games'],n)
            if epoch!=prior_epoch:
                order=episodes.copy();random.Random(settings['seed']+epoch).shuffle(order);prior_epoch=epoch
            e=order[index];report('running','train',force=False)
            started=perf_counter()
            for batch in batches([e],batch_size,buffer_size=batch_size):
                loss,hits=lanes.train_batch(model,optimizer,batch)
                sums=cursor['sums'];sums[0]+=loss*len(batch);sums[1]+=hits;sums[2]+=len(batch);cursor['updates']+=1
                if not math.isfinite(sums[0]):raise RuntimeError('non-finite BC loss')
                first=not rate.samples
                rate.record(len(batch),perf_counter()-started)
                report('running','train',force=first)
                started=perf_counter()
            g=cursor['games']=cursor['games']+1
            if g%n==0:
                if not cursor['sums'][2]:raise ValueError('本轮训练集没有可学习的多候选步骤')
                cursor['history'].append(dict(round=g//n,train=metrics(cursor['sums'])))
                cursor['sums']=[0.,0,0]
            every=settings['verify_every'];save_every=settings['save_every']
            if verify_marker.exists() or (every and (g%every==0 or g==total)):
                validate(lanes)
            if save_marker.exists() or pause.exists() or g==total or (save_every and g%save_every==0):
                if saved!=g:commit()
                save_marker.unlink(missing_ok=True)
            if pause.exists() and g<total:return report('paused','train')
        return report('done','done')
