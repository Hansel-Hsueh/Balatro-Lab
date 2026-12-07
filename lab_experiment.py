"""Workbench: player-visible entity attention. No upstream models or weights."""
import os, re, secrets, time
from lab_files import read_json, save_json as save
from lab_reward import Bill, REWARD_KEYS, budget_config, first_ante_rewards
from lab_speed import TrainingPulse
from attention_spec import AttentionSpec, DEFAULT_SPEC, MAX_CHECKPOINT_BYTES
from opening_assist import DEFAULT_SAMPLES, MAX_SAMPLES
from lab_trace import KEEP_TRAIN, KEEP_VALID, Tape, append_block, append_point, upgrade_blocks
from pathlib import Path
from sys import float_info
ROOT=Path(__file__).resolve().parent
DATA=Path(os.environ.get('BALATRO_LAB_EXPERIMENT_HOME',ROOT/'runs/interactive-lab'))
BACKS=['b_'+x for x in 'red blue yellow green black magic nebula ghost abandoned checkered zodiac painted anaglyph plasma erratic'.split()]
STAKES='WHITE RED GREEN BLACK BLUE PURPLE ORANGE GOLD'.split()
TRAIN_DEFAULT=dict(rate=.035,every=500,size=8,opening_assist=False,opening_samples=DEFAULT_SAMPLES)
LEGACY_REWARD_DEFAULT=dict(small=1.,big=1.,boss=1.,blind_progress=.3,loss_discard_penalty=0.)
DEFAULT=TRAIN_DEFAULT|first_ante_rewards()
SPACE='player-attn-v1'
FORMAT='balatro-player-attn/1'
LIMITS=dict(every=(0,10000),size=(1,64),opening_samples=(1,MAX_SAMPLES),loss_discard_penalty=(0,20))
LEGACY_LIMITS={k:(0,20) for k in LEGACY_REWARD_DEFAULT if k not in LIMITS}

def selection(back,stake,slot='main'):
    if back not in BACKS or type(stake)!=int or not 1<=stake<=8:raise ValueError('无效牌组或注色')
    if not isinstance(slot,str) or not re.fullmatch(r'[a-z0-9_\u3400-\u4dbf\u4e00-\u9fff-]{1,32}',slot):raise ValueError('实验名限 1–32 个汉字、小写英文字母、数字、短横线或下划线')
    return DATA/SPACE/back/f'stake-{stake}'/('exp-'+slot)

def config(c):
    if not isinstance(c,dict):raise ValueError('奖励配方不完整')
    c={'opening_assist':False,'opening_samples':DEFAULT_SAMPLES,'loss_discard_penalty':0.,**c}
    limits=LIMITS
    if REWARD_KEYS & c.keys():
        expected=DEFAULT.keys()
    else:
        # Flat recipes remain readable by old checkpoints and standalone runs.
        if 'clear' in c and not {'small','big','boss'} & c.keys():
            old=c.pop('clear');c.update(small=old,big=old,boss=old)
        if 'chips1000' in c and 'blind_progress' not in c:
            old=c.pop('chips1000')
            if type(old) not in (int,float) or not 0<=old<=20:raise ValueError('旧筹码参数无效')
            # Do not reinterpret a per-1000-chip rate as a per-blind budget.
            c['blind_progress']=LEGACY_REWARD_DEFAULT['blind_progress'] if old else 0.
        expected=TRAIN_DEFAULT.keys()|LEGACY_REWARD_DEFAULT.keys()
        limits=LIMITS|LEGACY_LIMITS
    if c.keys()!=expected or type(c['opening_assist']) is not bool:raise ValueError('奖励配方不完整')
    rate=c['rate']
    # Large JSON integers must still fit the floating-point step size.
    if type(rate) not in (int,float) or not 0<rate<=float_info.max:raise ValueError('学习率须为有限正数')
    for k,(lo,hi) in limits.items():
        if type(c[k]) not in (int,float) or not lo<=c[k]<=hi or (k in ('every','size','opening_samples') and type(c[k])!=int):raise ValueError('参数超出范围：'+k)
    return budget_config(c) if 'ante_rewards' in c else c


def default_config(c):
    c=config(c)
    # Legacy knobs have no exact equivalent in a bounded win budget. Seed
    # the shared reward controls from the new preset; keep non-reward settings.
    return c if 'ante_rewards' in c else {k:c[k] for k in TRAIN_DEFAULT}|first_ante_rewards()

def batch_count(value):
    if type(value)!=int or not 1<=value<=1000:raise ValueError("批次局数须为 1–1000")
    return value

DEFAULT_WORKERS=8
DEFAULT_MINIBATCH=8

def thread_count(value):
    if type(value)!=int or not 1<=value<=16:raise ValueError('CPU 线程数须为 1–16 的整数')
    return value

def worker_count(value):
    if type(value)!=int or not 1<=value<=16:raise ValueError('并行进程数须为 1–16 的整数')
    return value

def minibatch_size(value):
    if type(value)!=int or not 1<=value<=64:raise ValueError('更新批大小须为 1–64 的整数')
    return value

def workbench_defaults():
    path=DATA/'workbench-defaults.json'
    if not path.exists():
        return dict(config=config(DEFAULT),model_spec=DEFAULT_SPEC.to_dict(),count=10,
                    threads=torch_threads(),workers=worker_processes(),minibatch=minibatch_episodes(),revision='factory')
    pref=read_json(path)
    return dict(config=default_config(pref['config']),model_spec=AttentionSpec.parse(pref['model_spec']).to_dict(),
                count=batch_count(pref['count']),
                threads=thread_count(pref['threads']) if 'threads' in pref else torch_threads(),
                workers=worker_count(pref['workers']) if 'workers' in pref else worker_processes(),
                minibatch=minibatch_size(pref['minibatch']) if 'minibatch' in pref else minibatch_episodes(),
                revision=pref['revision'])

def remember_defaults(cfg,spec,count):
    prefs=workbench_defaults()
    values=dict(config=default_config(cfg),model_spec=spec.to_dict(),count=batch_count(count))
    if not (DATA/'workbench-defaults.json').exists() or any(prefs[k]!=v for k,v in values.items()):
        save(DATA/'workbench-defaults.json',values|dict(threads=prefs['threads'],workers=prefs['workers'],minibatch=prefs['minibatch'],revision=secrets.token_hex(12)))

def remember_threads(value,workers=None,minibatch=None):
    # Runtime preference only. Keep the recipe/structure revision unchanged.
    prefs=workbench_defaults();prefs['threads']=thread_count(value)
    if workers is not None:prefs['workers']=worker_count(workers)
    if minibatch is not None:prefs['minibatch']=minibatch_size(minibatch)
    save(DATA/'workbench-defaults.json',prefs)

def initialize_defaults():
    # One-time migration under the server's single-instance lock. Never seed
    # defaults from whichever slot a browser happens to view first.
    path=DATA/'workbench-defaults.json'
    if path.exists():
        saved=read_json(path)
        if not {'ante_rewards','loss_discard_penalty'} <= saved['config'].keys():
            save(path,saved|dict(config=default_config(saved['config']),revision=secrets.token_hex(12)))
        return
    job=read_json(DATA/'active.json') if (DATA/'active.json').exists() else {}
    files=(DATA/SPACE).glob('*/stake-*/exp-*/latest.json')
    last=max(files,key=lambda p:p.stat().st_mtime_ns,default=None)
    source=read_json(last) if last else {}
    count=job.get('count',10) if last and all(source.get(k)==job.get(k) for k in ('back','stake','slot')) else 10
    remember_defaults(source.get('config',DEFAULT),checkpoint_spec(source),count)

def checkpoint_spec(cp):
    # Earlier v1 files have no shape metadata: their implementation was fixed.
    return AttentionSpec.parse(cp.get('model_spec',DEFAULT_SPEC.to_dict()))

def blank_checkpoint(back,stake,slot,cfg,spec):
    return dict(format=FORMAT,back=back,stake=stake,slot=slot,games=0,wins=0,network=None,
                model_spec=spec.to_dict(),config=cfg,history=[],validation=[])

def checkpoint(back,stake,slot='main'):
    f=selection(back,stake,slot)/'latest.json'
    if f.exists():
        cp=read_json(f);legacy_reward='chips1000' in cp['config']
        cp['config']=config(cp['config']);cp['model_spec']=checkpoint_spec(cp).to_dict()
        if legacy_reward and (cp['games'] or cp['validation']):
            # In memory until the next save. Preserve weights and old curves but
            # do not mix rewards, best scores or unfinished buckets across rules.
            cp.update(stage=cp.get('stage',0)+1,stage_start=cp['games'],pending=None,valid_samples=[])
        upgrade_blocks(cp);return cp
    if (DATA/'workbench-defaults.json').exists():
        pref=workbench_defaults()
        return blank_checkpoint(back,stake,slot,pref['config'],AttentionSpec.parse(pref['model_spec']))
    # Only carry non-reward preferences from the old linear backend.
    legacy=DATA/'neutral-v2'/f.parent.relative_to(DATA/SPACE)/'latest.json'
    cfg=default_config(read_json(legacy)['config']) if legacy.is_file() else config(DEFAULT)
    return blank_checkpoint(back,stake,slot,cfg,DEFAULT_SPEC)

def current_best(cp,d):
    rows=cp.get('validation') or []
    return bool(rows and rows[-1].get('stage',0)==cp.get('stage',0) and (d/'best.json').is_file())

def validation_replays(cp,d):
    # Match the committed sample IDs, not the file's existence. This also
    # guards the interval between replacing the replay file and latest.json.
    ids={r['id'] for r in cp.get('valid_samples',[]) if 'id' in r}
    path=d/'validation.json'
    if not ids:return {'rows':[]}
    try:rows=read_json(path)['rows']
    except FileNotFoundError:return {'rows':[]}
    return {'rows':[r for r in rows if r.get('id') in ids]}

def change_recipe(cp,cfg,*,mastery=False):
    # Budget changes do not change the current policy. A new warm-up segment
    # starts a stage when it actually commits, not when the budget is edited.
    unchanged={'every','opening_samples'}
    if mastery:unchanged.add('opening_assist')  # legacy switch doesn't change this policy
    changed=any(cfg.get(k)!=cp['config'].get(k) for k in (cfg.keys()|cp['config'].keys())-unchanged)
    if changed and (cp['games'] or cp['validation']):
        cp['stage']=cp.get('stage',0)+1
        cp['stage_start']=cp['games']
        cp['pending']=None
        cp['valid_samples']=[]
    cp['config']=cfg

def clean_checkpoint(cp):
    if not isinstance(cp,dict) or cp.get('format')!=FORMAT:raise ValueError('仅接受玩家视图注意力 v1 检查点，不载入旧模型')
    selection(cp['back'],cp['stake'],cp['slot']);cp={**cp,'config':config(cp['config'])}
    if type(cp['games'])!=int or type(cp['wins'])!=int or not 0<=cp['wins']<=cp['games']<=100000000:raise ValueError('无效局数')
    from player_attention import restore,PRIOR_HEAD,BC_HEAD
    if cp['games'] and cp['network'] is None:raise ValueError('缺少已训练参数')
    spec=checkpoint_spec(cp);model=restore(cp['network'],spec);cp['model_spec']=spec.to_dict()
    result={k:cp[k] for k in ('format','back','stake','slot','games','wins','config','model_spec','network')}|dict(history=[],validation=[])
    if model.head_kind==BC_HEAD and cp['config']['opening_assist']:
        raise ValueError('行为克隆模型不使用首盲老师，请关闭开局预训练')
    if 'behavior_clone' in cp:
        from black_white_bc import clean_progress
        if cp['network'] is None or model.head_kind!=BC_HEAD:raise ValueError('行为克隆记录和权重版本不相符')
        result['behavior_clone']=clean_progress(cp['behavior_clone'])
    if 'opening_mastery' in cp:
        from opening_mastery import clean_progress
        if cp['network'] is None or model.head_kind!=PRIOR_HEAD:raise ValueError('课程进度和权重版本不相符')
        result['opening_mastery']=clean_progress(cp['opening_mastery'])
    if 'opening_pretrain' in cp:
        if model.head_kind in (PRIOR_HEAD,BC_HEAD):raise ValueError('旧首盲预训练记录不适用于此模型')
        from opening_pretrain import clean_progress
        if cp['network'] is None:raise ValueError('预训练进度缺少权重')
        result['opening_pretrain']=clean_progress(cp['opening_pretrain'])
    if 'init_seed' in cp:
        if type(cp['init_seed'])!=int or not 0<=cp['init_seed']<2**53:raise ValueError('无效的模型初始化种子')
        result['init_seed']=cp['init_seed']
    return result

def torch_threads():
    raw=os.environ.get('BALATRO_LAB_TORCH_THREADS','1')
    if not re.fullmatch(r'(?:[1-9]|1[0-6])',raw):
        raise ValueError('BALATRO_LAB_TORCH_THREADS 须为 1–16 的整数')
    return int(raw)

def worker_processes():
    raw=os.environ.get('BALATRO_LAB_WORKERS')
    if raw is None:return DEFAULT_WORKERS
    if not re.fullmatch(r'(?:[1-9]|1[0-6])',raw):
        raise ValueError('BALATRO_LAB_WORKERS 须为 1–16 的整数')
    return int(raw)

def minibatch_episodes():
    raw=os.environ.get('BALATRO_LAB_MINIBATCH')
    if raw is None:return DEFAULT_MINIBATCH
    if not re.fullmatch(r'(?:[1-9]|[1-5][0-9]|6[0-4])',raw):
        raise ValueError('BALATRO_LAB_MINIBATCH 须为 1–64 的整数')
    return int(raw)

def _prefer_performance_cores(threads=1):
    # Prevent Windows 11 from throttling a headless CREATE_NO_WINDOW worker into
    # EcoQoS or migrating single-thread training onto low-power LP-E cores.
    if os.name!='nt':return
    try:
        import ctypes,struct
        from ctypes import wintypes
        k32=ctypes.WinDLL('kernel32',use_last_error=True)
        k32.GetCurrentProcess.restype=wintypes.HANDLE
        k32.GetCurrentThread.restype=wintypes.HANDLE
        k32.SetProcessInformation.argtypes=(wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD)
        k32.SetProcessInformation.restype=wintypes.BOOL
        k32.SetThreadInformation.argtypes=(wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD)
        k32.SetThreadInformation.restype=wintypes.BOOL
        class _PowerThrottle(ctypes.Structure):
            _fields_=[('Version',ctypes.c_uint32),('ControlMask',ctypes.c_uint32),('StateMask',ctypes.c_uint32)]
        proc=k32.GetCurrentProcess();th=k32.GetCurrentThread()
        opt=_PowerThrottle(1,1,0)  # PROCESS/THREAD_POWER_THROTTLING_EXECUTION_SPEED = off
        k32.SetProcessInformation(proc,4,ctypes.byref(opt),ctypes.sizeof(opt))
        k32.SetThreadInformation(th,3,ctypes.byref(opt),ctypes.sizeof(opt))
        k32.GetSystemCpuSetInformation.argtypes=(ctypes.c_void_p,wintypes.ULONG,ctypes.POINTER(wintypes.ULONG),wintypes.HANDLE,wintypes.ULONG)
        k32.GetSystemCpuSetInformation.restype=wintypes.BOOL
        sz=wintypes.ULONG(0)
        k32.GetSystemCpuSetInformation(None,0,ctypes.byref(sz),0,0)
        if not sz.value:return
        buf=ctypes.create_string_buffer(sz.value)
        if not k32.GetSystemCpuSetInformation(buf,sz.value,ctypes.byref(sz),0,0):return
        off=0;cpus=[]
        while off+20<=sz.value:
            rec_sz,rec_type,cid,_grp,_lp,_core,_llc,_numa,eff=struct.unpack_from('<IIIHBBBBB',buf,off)
            if rec_sz==0:break
            if rec_type==0:cpus.append((cid,eff))
            off+=rec_sz
        classes={eff for _,eff in cpus}
        if len(classes)<=1:return
        top=max(classes);fast=[cid for cid,eff in cpus if eff==top]
        if len(fast)<threads:return
        arr=(wintypes.ULONG*len(fast))(*fast)
        k32.SetProcessDefaultCpuSets.argtypes=(wintypes.HANDLE,ctypes.POINTER(wintypes.ULONG),wintypes.ULONG)
        k32.SetProcessDefaultCpuSets.restype=wintypes.BOOL
        k32.SetThreadSelectedCpuSets.argtypes=(wintypes.HANDLE,ctypes.POINTER(wintypes.ULONG),wintypes.ULONG)
        k32.SetThreadSelectedCpuSets.restype=wintypes.BOOL
        k32.SetProcessDefaultCpuSets(proc,arr,len(fast))
        k32.SetThreadSelectedCpuSets(th,arr,len(fast))
    except Exception:
        pass

def run(back,stake,slot,mode,count,run_id=None):
    from train import seed_for
    from player_attention import restore,dump,checkpoint_head,PRIOR_HEAD,BC_HEAD
    from player_runner import episode,apply_update
    import numpy as np
    import torch
    prefs=workbench_defaults() if (DATA/'workbench-defaults.json').exists() else None
    threads=torch_threads()
    workers=worker_processes() if 'BALATRO_LAB_WORKERS' in os.environ or prefs is None else prefs['workers']
    minibatch=minibatch_episodes() if 'BALATRO_LAB_MINIBATCH' in os.environ or prefs is None else prefs['minibatch']
    d=selection(back,stake,slot);cp=checkpoint(back,stake,slot);cfg=cp['config']
    need_train_pool=workers>1 and minibatch>1 and (mode=='continuous' or (mode=='batch' and count>=4))
    need_valid_pool=workers>1 and cfg['size']>=4 and (mode=='validate' or mode=='continuous' or (cfg['every'] and count>=cfg['every']))
    from opening_pretrain import needs_warmup,warmup
    progress=cp.get('opening_pretrain');budget=cfg['opening_samples']
    kind=checkpoint_head(cp['network'],checkpoint_spec(cp));prior=kind==PRIOR_HEAD
    if kind==BC_HEAD and cfg['opening_assist']:
        raise ValueError('行为克隆模型不使用首盲老师，请关闭开局预训练')
    do_opening=kind not in (PRIOR_HEAD,BC_HEAD) and mode!='validate' and cfg['opening_assist'] and needs_warmup(back,progress,budget)
    need_opening_pool=do_opening and workers>1 and minibatch>1
    use_pool=need_train_pool or need_valid_pool or need_opening_pool
    if use_pool:
        torch.set_num_threads(1)
    else:
        _prefer_performance_cores(threads)
        torch.set_num_threads(threads)
    model=restore(cp['network'],checkpoint_spec(cp));kw=dict(back=back,stake=stake);pause=DATA/'pause'
    def heartbeat(data):
        # A locked optional telemetry file must never halt a training job.
        try:save(DATA/'live.json',data,timeout=.05)
        except OSError:pass
    pulse=TrainingPulse(run_id or secrets.token_hex(12),cp['games'],cp['wins'],heartbeat)
    # Mastery is version-specific and mandatory before RL, never before validation.
    # The small fixed course runs locally; do not spawn an episode pool until it passes.
    if prior and mode!='validate':
        import opening_mastery as course
        old=cp.get('opening_mastery')
        if course.needs_warmup(old):
            if pause.exists():return
            def commit_mastery(state):
                stage=cp.get('stage',0)
                if state['samples']>(old or {}).get('samples',0):
                    if any(rows and rows[-1].get('stage',0)==stage for rows in (cp['history'],cp['validation'],cp.get('blocks'))):
                        cp.update(stage=stage+1,stage_start=cp['games'],pending=None,valid_samples=[])
                cp.update(network=dump(model),opening_mastery=state)
                save(d/'latest.json',cp)
                if cp.get('stage',0)!=stage:
                    # Readers use latest.json to gate these artifacts. Delete
                    # them only after the new stage and its weights are durable.
                    (d/'validation.json').unlink(missing_ok=True)
                    (d/'best.json').unlink(missing_ok=True)
                pulse.mastery(state,course.EPOCH_SIZE)
            report=lambda state:pulse.mastery(state,course.EPOCH_SIZE)
            report(old or dict(status='running',samples=0,validated=0))
            if not course.warmup(model,old,pause.exists,commit_mastery,batch=minibatch,on_progress=report):return
            if pause.exists():return
    pool=None
    if use_pool and not pause.exists():
        from lab_workers import EpisodePool
        pool_workers=min(workers,max(minibatch if need_train_pool or need_opening_pool else 1,
                                     cfg['size'] if need_valid_pool else 1))
        pool=EpisodePool(pool_workers,model,cfg,back,stake,opening=need_opening_pool)
    try:
        if do_opening:
            def commit_opening(state):
                old=cp.get('opening_pretrain',{})
                if state['samples']>old.get('samples',0):
                    stage=cp.get('stage',0)
                    if any(rows and rows[-1].get('stage',0)==stage for rows in (cp['history'],cp['validation'],cp.get('blocks'))):
                        cp.update(stage=stage+1,stage_start=cp['games'],pending=None,valid_samples=[])
                cp.update(network=dump(model),opening_pretrain=dict(state))
                save(d/'latest.json',cp)
                pulse.pretraining(state,state['total'])
            if not warmup(model,back,stake,progress,pause.exists,commit_opening,total=budget,
                          batch=minibatch,pool=pool if need_opening_pool else None,
                          on_progress=lambda state:pulse.pretraining(state,state['total'])):return
            if pause.exists():return
        def valid():
            seeds=[seed_for('HOLDOUT',i) for i in range(cfg['size'])]
            if kind==BC_HEAD:
                from bc_data import check_evaluation_seeds
                seeds=check_evaluation_seeds(seeds,cp.get('behavior_clone'))
            pulse.begin('validate',cfg['size'])
            rows=[];samples=[];stamp=str(time.time_ns())
            if pool is not None and cfg['size']>=4:
                items=[(i,seeds[i],i<KEEP_VALID) for i in range(cfg['size'])]
                results=pool.validate(model,items,on_done=pulse.validated,should_stop=pause.exists)
                if results is None:return
                for i,seed,r,bd,td in results:
                    row_v=dict(games=cp['games'],first_small=bd['first_small'],seed=seed,win=r['win'],ante=r['ante'],clears=bd['clears'],chips=bd['chips'],loss_discards=bd['loss_discards'],reward=sum(bd['parts']),id='v'+stamp+'-'+str(i))
                    rows.append(row_v)
                    if td is not None:
                        t=Tape();t.frames.extend(td[0]);t.steps=td[1];t.last_input=td[2]
                        samples.append(t.record(row_v))
            else:
                for i in range(cfg['size']):
                    if pause.exists():return
                    seed=seeds[i];t=Tape() if i<KEEP_VALID else None;bill=Bill(cfg)
                    r,_=episode(model,seed,np.random.default_rng(i),bill=bill,observe=pulse.observer(t),**kw)
                    rows.append(dict(games=cp['games'],first_small=bill.first_small,seed=seed,win=r['win'],ante=r['ante'],clears=bill.clears,chips=bill.chips,loss_discards=bill.loss_discards,reward=sum(bill.parts),id='v'+stamp+'-'+str(i)))
                    if t is not None:samples.append(t.record(rows[-1]))
                    pulse.validated()
            row=dict(stage=cp.get('stage',0),games=cp['games'],n=len(rows),first_small=sum(x['first_small'] for x in rows),wins=sum(x['win'] for x in rows),ante=sum(x['ante'] for x in rows)/len(rows),reward=sum(x['reward'] for x in rows)/len(rows))
            save(d/'validation.json',dict(rows=samples))
            cp['valid_samples']=rows[:KEEP_VALID];cp['validation']=append_point(cp['validation'],row);save(d/'latest.json',cp)
            best=d/'best.json';old=read_json(best)['validation'][-1] if best.exists() else None
            if old is None or old.get('stage',0)!=row['stage'] or (row['wins']/row['n'],row['ante'])>(old['wins']/old['n'],old['ante']):save(best,cp)
        if mode=='validate':valid();return
        done=0
        while not pause.exists() and (mode=='continuous' or done<count):
            rem=count-done if mode=='batch' else minibatch
            b=min(minibatch,rem)
            if cfg['every']:
                to_valid=cfg['every']-(cp['games']%cfg['every'])
                b=min(b,to_valid)
            pulse.begin('train');started=time.perf_counter()
            if b==1:
                g=cp['games'];seed=seed_for('TRAIN',g);bill=Bill(cfg);t=Tape()
                r,updates=episode(model,seed,np.random.default_rng(67128+g),training=True,bill=bill,observe=pulse.observer(t),**kw)
                apply_update(model,updates,cfg['rate'])
                cp.update(network=dump(model),games=g+1,wins=cp['wins']+r['win'],last=dict(seed=seed,progress=bill.progress,first_small=bill.first_small,counts=bill.counts,clears=bill.clears,chips=bill.chips,loss_discards=bill.loss_discards,parts=bill.parts,reward=sum(bill.parts),ante=r['ante'],win=r['win']))
                row=dict(stage=cp.get('stage',0),games=g+1,id='t'+str(g+1),**cp['last'])
                save(d/f'train-trace-{(g+1)%KEEP_TRAIN}.json',t.record(row))
                cp['history']=(cp['history']+[row])[-120:];append_block(cp,g+1,row['reward'],row['ante'])
                save(d/'latest.json',cp);done+=1
                pulse.trained(r['steps'],time.perf_counter()-started,cp['games'],cp['wins']);pulse.publish()
            else:
                g0=cp['games']
                if need_train_pool:
                    items=[(g0+k,seed_for('TRAIN',g0+k),True) for k in range(b)]
                    results,updates=pool.train_batch(model,items)
                else:
                    results=[];acc=None
                    for k in range(b):
                        gk=g0+k;seed=seed_for('TRAIN',gk);bill=Bill(cfg);t=Tape()
                        r,u=episode(model,seed,np.random.default_rng(67128+gk),training=True,bill=bill,observe=pulse.observer(t),**kw)
                        if acc is None:acc=[x.to(torch.float64) for x in u]
                        else:
                            for a,x in zip(acc,u):a.add_(x)
                        bd=dict(progress=bill.progress,first_small=bill.first_small,counts=bill.counts,clears=bill.clears,chips=bill.chips,loss_discards=bill.loss_discards,parts=bill.parts)
                        results.append((gk,seed,r,bd,(list(t.frames),t.steps,t.last_input)))
                    updates=[(a/b).to(torch.float32) for a in acc]
                apply_update(model,updates,cfg['rate'])
                net=dump(model);stage=cp.get('stage',0)
                trace_start=max(0,b-KEEP_TRAIN)
                for idx,(gk,seed,r,bd,td) in enumerate(results):
                    last=dict(seed=seed,progress=bd['progress'],first_small=bd['first_small'],counts=bd['counts'],clears=bd['clears'],chips=bd['chips'],loss_discards=bd['loss_discards'],parts=bd['parts'],reward=sum(bd['parts']),ante=r['ante'],win=r['win'])
                    cp.update(games=gk+1,wins=cp['wins']+r['win'],last=last)
                    row=dict(stage=stage,games=gk+1,id='t'+str(gk+1),**last)
                    t=Tape();t.frames.extend(td[0]);t.steps=td[1];t.last_input=td[2]
                    rec=t.record(row)
                    if idx>=trace_start:save(d/f'train-trace-{(gk+1)%KEEP_TRAIN}.json',rec)
                    cp['history']=(cp['history']+[row])[-120:];append_block(cp,gk+1,row['reward'],row['ante'])
                cp['network']=net
                save(d/'latest.json',cp);done+=b
                per_game=(time.perf_counter()-started)/b
                for gk,_,r,_,_ in results:
                    pulse.trained(r['steps'],per_game,gk+1,cp['wins'])
                pulse.publish()
            if cfg['every'] and cp['games']%cfg['every']==0:valid()
    finally:
        if pool is not None:pool.close()

if __name__=='__main__':
    import sys,msvcrt
    back,stake,slot,mode,count,*run_id=sys.argv[1:];assert mode in ('batch','continuous','validate');DATA.mkdir(exist_ok=True,parents=True)
    with (DATA/'worker.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1);run(back,int(stake),slot,mode,int(count),*run_id)
