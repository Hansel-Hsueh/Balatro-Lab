"""Local pretraining job registry and worker entrypoint. No formal RL files are written."""
import msvcrt
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import lab_experiment as lab
from lab_clone_pretrain import GAME_SCHEDULE, game_options, sources
from lab_files import read_json, save_json

_worker = _job = None


def root():
    return lab.DATA/'pretrain'


def directory(kind, slot):
    if kind not in ('bc', 'fixed'):
        raise ValueError('未知预训练模式')
    # Reuse the workbench slot validator, including its safe path prefix.
    return root()/kind/lab.selection('b_black', 1, slot).name


def optional(path, default=None):
    try:
        return read_json(path)
    except FileNotFoundError:
        return default


def active(busy):
    if _worker is not None and _worker.poll() is None:
        return _job
    if busy(root()/'worker.lock'):
        return read_json(root()/'active.json')
    return None


def best_path(kind, slot):
    d = directory(kind, slot)
    if kind=='fixed':return d/'best.json'
    if optional(d/'settings.json',{}).get('schedule')==GAME_SCHEDULE:return d/'model/best.json'
    return d/'model/best-bc.json'


def base_path(kind,slot,version):
    if version=='best':return best_path(kind,slot)
    if version=='latest' and kind=='bc':return directory(kind,slot)/'model/latest.json'
    raise ValueError('无效的预训练基座版本')


def _inherited(kind, defaults):
    cfg = None
    if kind == 'fixed':
        cfg = deepcopy(defaults['config'])
        cfg['opening_assist'] = False
        # Rate comes from the pretraining form, not from this GET preview.
        del cfg['rate']
    return dict(model_spec=defaults['model_spec'].copy(), config=cfg)


def _can_resume(d, kind, status):
    pin = d/('selection.json' if kind == 'bc' else 'latest.json')
    return status != 'done' and pin.is_file()


def state(kind, slot, busy):
    d = directory(kind, slot)
    job = active(busy)
    own = job == dict(kind=kind, slot=slot)
    settings = optional(d/'settings.json')
    progress = optional(d/'progress.json', {})
    status = progress.get('status')
    error = optional(d/'error.json', '')
    if error:
        progress['status'] = 'failed'
    elif settings and not own and status not in ('paused', 'done'):
        progress['status'] = 'interrupted'
    elif own and not status:
        progress['status'] = 'starting'
    return dict(slots=sorted(p.name[4:] for p in d.parent.glob('exp-*') if (p/'settings.json').is_file()),
                sources=[dict(id=s, name='黑牌组 · 白注 · 5,000 局老师轨迹' if s=='train-transfer-5000' else s)
                         for s in sources()] if kind=='bc' else [],
                inherited=_inherited(kind, lab.workbench_defaults()),
                settings=settings, progress=progress, active=job, pausing=own and (d/'pause').exists(),
                can_resume=not own and _can_resume(d, kind, status),
                saving=own and (d/'save').is_file(),verifying=own and (d/'verify').is_file(),
                has_latest=kind=='bc' and (d/'model/latest.json').is_file(),
                has_best=best_path(kind, slot).is_file(), error=error)


def checked(kind, slot, raw):
    if not isinstance(raw, dict):
        raise ValueError('预训练配置须为对象')
    def integer(key, lo, hi):
        v = raw.get(key)
        if type(v) is not int or not lo <= v <= hi:
            raise ValueError(f'{key} 须为 {lo} 至 {hi} 的整数')
        return v
    def number(key, lo, hi):
        v = raw.get(key)
        if type(v) not in (float, int) or not lo <= v <= hi:
            raise ValueError(f'{key} 超出范围')
        return v
    defaults = lab.workbench_defaults()
    inherited = _inherited(kind, defaults)
    s = dict(rounds=integer('rounds', 1, 1000), seed=integer('seed', 0 if kind=='bc' else 1-2**53, 2**53-1),
             rate=number('rate', 0, sys.float_info.max), threads=defaults['threads'],
             model_spec=inherited['model_spec'])
    if s['rate']==0:
        raise ValueError('学习率须为有限正数')
    if kind=='bc':
        src=raw.get('source')
        if not isinstance(src,str) or src not in sources():
            raise ValueError('请选择本地老师训练集')
        return dict(s,source=src,episodes=integer('episodes',1,5000),batch_size=integer('batch_size',1,64),**game_options(raw))
    back,stake=raw.get('back'),raw.get('stake')
    lab.selection(back,stake,slot)
    return dict(s, slot=slot, back=back, stake=stake, train_size=integer('train_size', 1, 1024),
                valid_size=integer('valid_size', 1, 256), epsilon=number('epsilon', 0, 1),
                config=lab.config(dict(inherited['config'], rate=s['rate'])))


def action(obj, busy):
    global _worker, _job
    kind, slot, op = (obj[k] for k in ('kind','slot','action'))
    d = directory(kind,slot)
    ident=dict(kind=kind,slot=slot)
    current=active(busy)
    if op in ('save','verify'):
        if current!=ident or kind!='bc' or optional(d/'settings.json',{}).get('schedule')!=GAME_SCHEDULE:
            raise ValueError('仅可操作正在运行的新版行动克隆任务')
        (d/op).touch()
        return '已请求局后刷新 latest' if op=='save' else '已请求局后固定实战验证；胜率提高才更新 best'
    if op=='pause':
        if current != ident:
            raise ValueError('此预训练任务不在运行')
        (d/'pause').touch()
        legacy=kind=='bc' and optional(d/'settings.json',{}).get('schedule')!=GAME_SCHEDULE
        return '将在本轮结束后保存并暂停' if legacy else '将在本局结束后保存并暂停'
    if current:
        raise ValueError('请先暂停当前预训练任务或等待其完成')
    if op=='start':
        cfg=checked(kind,slot,obj.get('settings'))
        if d.exists():
            raise ValueError('此预训练存档已存在，请续跑或换用新名称')
        d.mkdir(parents=True,exist_ok=False)
        save_json(d/'settings.json',cfg)
    elif op=='resume':
        if not _can_resume(d, kind, optional(d/'progress.json', {}).get('status')):
            raise ValueError('没有可续跑的快照，或任务已完成')
        cfg=read_json(d/'settings.json')
    else:
        raise ValueError('未知预训练操作')
    (d/'pause').unlink(missing_ok=True)
    (d/'error.json').unlink(missing_ok=True)
    env=dict(os.environ, BALATRO_LAB_EXPERIMENT_HOME=str(lab.DATA.resolve()),
             BALATRO_LAB_TORCH_THREADS=str(cfg['threads']), PYTHONIOENCODING='utf-8')
    save_json(root()/'active.json',ident)
    try:
        with (d/'worker.log').open('ab') as log:
            _worker=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),kind,slot,op],
                                     cwd=lab.ROOT,env=env,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
    except OSError as e:
        save_json(d/'error.json',str(e));raise
    _job=ident
    return '已启动独立预训练任务，不修改正式实验'


def work(kind, slot, op):
    d=directory(kind,slot)
    try:
        with (root()/'worker.lock').open('a+b') as lock:
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            if read_json(root()/'active.json') != dict(kind=kind,slot=slot):
                raise RuntimeError('不是当前预训练任务')
            if kind=='bc':
                from lab_clone_pretrain import run
            else:
                from lab_fixed_pretrain import run
            run(d,read_json(d/'settings.json'),resume=op=='resume')
    except Exception as exc:
        save_json(d/'error.json',f'{type(exc).__name__}: {exc}'[:2000]);raise


if __name__=='__main__':
    work(*sys.argv[1:])
