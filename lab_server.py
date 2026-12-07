"""Balatro Lab local web application. Launch.cmd starts this server and opens the browser."""
import argparse
import ctypes
from datetime import datetime
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import msvcrt
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, quote, urlsplit
from urllib.request import urlopen
import webbrowser
import zipfile

import lab_experiment as lab
import lab_pretrain_jobs as pretrain
from ladder_store import _table
from lab_files import read_json

ROOT=Path(__file__).resolve().parent
STATE=ROOT/".runtime/copy60"
GATES=ROOT/"runs/achievement-decks"
GAME=Path("D:/Apps/Steam/steamapps/common/Balatro/Balatro.exe")
UI=ROOT/"web_lab"
LANES={"backbone":"策略微调","economy":"商店经济","phases":"阶段策略","market":"商店决策","vote":"多模型决策","frontier":"新注适配",
       "matched-purple":"紫注商店对照","matched-gold":"金注商店对照","voter-refit":"三模型偏好训练",
       "blue-build-1":"蓝注 · 古怪与浮雕","blue-build-2":"蓝注 · 彩绘与废弃","blue-build-3":"蓝注 · 黑色与星云",
       "blue-hands-1":"蓝注出牌一组","blue-hands-2":"蓝注出牌二组","blue-relay-1":"星云与黑色策略",
       "blue-relay-2":"废弃与浮雕策略","blue-relay-3":"彩绘与古怪策略","blue-opening-1":"前期商店一组","blue-opening-2":"前期商店二组","blue-draw-1":"弃牌验证一组","blue-draw-2":"弃牌验证二组","blue-recovery-1":"局面续训一组","blue-recovery-2":"局面续训二组","blue-trade-1":"小丑阵容比较","blue-follow-1":"蓝注连续训练一组","blue-follow-2":"蓝注连续训练二组"}
NAMES=dict(zip(lab.BACKS,"红色 蓝色 黄色 绿色 黑色 魔法 星云 幽灵 废弃 方格 黄道 彩绘 浮雕 等离子 古怪".split()))
COLORS=["白","红","绿","黑","蓝","紫","橙","金"]
SPRITES={"jokers":"Jokers.png","backs":"Enhancers.png"}
TOKEN=secrets.token_urlsafe(32)
STATE_LOCK=threading.RLock()
EXP=None
EXP_INFO={}
MANUAL=None
CAMPAIGN=None
SNAPSHOT=(0,None)


def read(path,default=None):
    try:return read_json(path)
    except FileNotFoundError:return default


def busy(path):
    if not path.is_file():return False
    try:
        with path.open("r+b") as stream:
            try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:return True
            stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
    except FileNotFoundError:pass
    return False


@lru_cache(maxsize=2)
def art(key):
    with zipfile.ZipFile(GAME) as z:
        return z.read("resources/textures/2x/"+SPRITES[key])


def date(path):
    return datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(timespec="seconds")


def game_receipts():
    audit=read(GATES/"current-audit.json")
    items=[]
    for r in audit["receipts"]:
        f=(ROOT/r["file"]).resolve()
        if not f.is_relative_to(ROOT/"runs") or not f.is_file():continue
        tape=f.parent/"actions.jsonl"
        if f.name=="native-win.json":tape=f.parent/"native/actions.jsonl"
        ident=f.relative_to(ROOT).as_posix()
        items.append(dict(key=ident,back=r["back"],stake=r["stake"],score=r["score"],attempt=r["native_attempt"],
                          formal=r["formal"],date=date(f),replay=tape.is_file(),tape=tape))
    return sorted(items,key=lambda r:r["date"],reverse=True)


def native_replay(key):
    found=next((r for r in game_receipts() if r["key"]==key and r["replay"]),None)
    if not found:raise ValueError("没有找到这局的动作记录")
    answer=[]
    with found["tape"].open(encoding="utf8") as stream:
        for line in stream:
            row=json.loads(line)
            if row.get("attempt")!=found["attempt"] or not row.get("action"):continue
            v=row.get("state",{})
            answer.append({**{k:v.get(k) for k in ("ante","round","money","chips","blind","hands","discards","state","terminal")},
                           "action":row["action"]})
    return answer


def gate_history():
    sets={k:[] for k in NAMES}
    for back in NAMES:
        for f in [*(GATES/back).glob("stake-*/summary.json"),*(GATES/back).glob("stake-*/*/summary.json")]:
            v=read(f)
            if v.get("back")==back and v.get("n")==40 and {"wins","stake"}<=v.keys():
                sets[back].append(dict(stake=v["stake"],wins=v["wins"],date=date(f)))
    for f in (ROOT/"runs/gold-collection").glob("*/official/summary.json"):
        v=read(f)
        if v["n"]==40:sets["b_checkered"].append(dict(stake=8,wins=v["wins"],date=date(f)))
    for f in (STATE/"ladder").glob("stake-*/frozen/receipt.json"):
        v=read(f);sets["b_plasma"].append(dict(stake=v["stake"],wins=v["wins"],date=date(f)))
    for f in (STATE/"ladder").glob("stake-*/gate-result.json"):
        if not (f.parent/"frozen/receipt.json").exists():
            v=read(f);sets["b_plasma"].append(dict(stake=v["stake"],wins=sum(r["win"] for r in v["games"]),date=date(f)))
    return {k:sorted(rows,key=lambda r:r["date"]) for k,rows in sets.items()}


def main_state():
    global SNAPSHOT
    if SNAPSHOT[1] is not None and time.monotonic()-SNAPSHOT[0]<3:return SNAPSHOT[1]
    audit=read(GATES/"current-audit.json");meta=read(STATE/"session.json")
    if not re.fullmatch(r"PiBalatroLadder-[a-f0-9]{12}",meta["identity"]):raise ValueError("副本身份无效")
    profile=_table((Path(os.environ["APPDATA"])/meta["identity"]/"1/profile.jkr").read_bytes())
    gates=gate_history()
    decks=[]
    for back,name in NAMES.items():
        w=profile["deck_usage"].get(back,{}).get("wins",{})
        decks.append(dict(id=back,name=name,wins=[w.get(i,0) for i in range(1,9)],gates=gates[back]))
    lanes=[]
    pending_blue=any(not d["wins"][4] for d in decks)
    pending_purple=any(not d["wins"][5] for d in decks)
    lane_titles=dict(LANES)
    lane_titles["stage-preparation"]="新解锁注级 · 训练与验收"
    lane_titles["blue-weight-transfer"]="全蓝注 · 检查点参数融合"
    lane_titles.update({"purple-relay-1":"紫注 · 黄色组","purple-relay-2":"紫注 · 黄道组","purple-relay-3":"紫注 · 蓝色组","purple-plasma":"紫注 · 等离子商店","purple-selection":"紫注 · 已训练策略对照","purple-recovery":"紫注 · 续局强化学习","purple-planets":"紫注 · 牌型升级与商店支出","purple-first-tag":"紫注 · 首盲标签对照","purple-growth":"等离子 · 小丑成长","purple-triplet":"等离子 · 同开局强化学习","purple-confirm":"逐注 · 128 局独立确认","purple-farm":"紫注 · 成长型小丑出牌","purple-voter":"紫注 · 投票策略强化学习","purple-search":"紫注 · 公开商店推演","purple-swap":"紫注 · 商店换牌","purple-committee":"紫注 · 跨牌组投票","purple-combine":"紫注 · 组合策略"})
    lane_titles.update({"blue-benchmark-1":"固定对照一组","blue-benchmark-2":"固定对照二组"})
    for key,title in lane_titles.items():
        active=busy(STATE/f"train-{key}.lock")
        if not active and ((pending_purple and not key.startswith(("purple-","blue-")) and key not in ("frontier","stage-preparation")) or
                           (not pending_purple and key.startswith("purple-")) or
                           (not pending_blue and key.startswith("blue-"))):continue
        v=read(STATE/f"train-{key}-status.json",{})
        cmd=v.get("command") or []
        detail=None
        if (key.startswith("purple-") or key=="blue-weight-transfer") and len(cmd)>=2 and cmd[1] in NAMES:
            deck=cmd[1]; number=int(cmd[2]) if len(cmd)>2 else 6
            generation=int(cmd[3]) if len(cmd)>3 and cmd[3].isdigit() else 1
            stage=GATES/deck/f"stake-{number}"
            if key in ("purple-farm","purple-search","purple-swap") and deck=="b_plasma":folder=ROOT/"runs/ladder-copy60"/f"stake-6-{key}-001"
            elif key=="blue-weight-transfer":folder=stage/f"blue-swa-fusion-{generation:03}"
            elif key=="purple-triplet":folder=ROOT/"runs/ladder-copy60"/f"stake-6-purple-triplet-{generation:03}"
            elif key=="purple-growth":folder=ROOT/"runs/ladder-copy60/stake-6-purple-growth-001"
            elif key=="purple-plasma":folder=ROOT/"runs/ladder-copy60"/f"stake-6-purple-lineup-{generation:03}"
            elif key.startswith("purple-relay"):folder=stage/f"purple-relay-{generation:03}"
            elif key in ("purple-recovery","purple-voter","purple-committee"):folder=stage/f"{key}-{generation:03}"
            elif key=="purple-confirm" and len(cmd)>3:
                if cmd[0]=="purple_absolute.py":
                    folders=[d for d in stage.glob("purple-absolute-*") if read(d/"plan.json",{}).get("model","").endswith("/"+cmd[3])]
                else:
                    folders=[d for d in stage.glob("purple-confirm-*") if read(d/"plan.json",{}).get("source_model","").split("/")[-2:-1]==[cmd[3]]]
                folder=max(folders,key=lambda d:d.stat().st_mtime,default=stage/"purple-confirm-1")
            else:folder=stage/(key+"-1")
            form=read(folder/"summary.json",{}) or read(folder/"official/summary.json",{})
            held=read(folder/"development.json",{})
            if form:detail=f"正式测试 {form['wins']}/{form['n']}"
            elif held:
                label=list(held)[-1];group=held[label]
                if "wins" not in group:group=max(group.values(),key=lambda x:x["wins"])
                detail=f"验证 {label} · {group['wins']}/{group['n']}，原策略 {group['baseline']}/{group['n']}"
            elif key in ("purple-recovery","purple-triplet","purple-voter"):
                steps=sorted(int(f.stem[9:]) for f in folder.glob("candidate*.json") if f.stem[9:].isdigit())
                detail=f"训练第 {max(steps,default=0)} 轮"
            elif key=="purple-confirm":
                chunks=len(list(folder.glob("chunk-*.json")))
                target=12 if cmd[0]=="purple_absolute.py" else 8
                detail=f"独立对照 · 已完成 {chunks}/{target} 批"
            elif (folder/"selection.json").exists() or (folder/"train-finalists.json").exists():detail="正在验证入选策略"
            else:detail=f"策略比较 · 已完成 {len(list(folder.glob('train-*.json')))} 批"
        if key.startswith("matched-"):
            folder=ROOT/("runs/gold-collection/checkered-matched-spend" if key=="matched-gold" else "runs/ladder-copy60/stake-6-matched-spend")
            plan=read(folder/"plan.json",{})
            if plan:
                if (folder/"decision.json").is_file():
                    detail="已通过开发验证" if read(folder/"decision.json")["qualified"] else "未通过开发验证"
                else:
                    finished=len(list(folder.glob("wave[0-9][0-9].json")))
                    detail=f"{finished}/{plan['waves']} 批" if finished<plan["waves"] else "验证中"
        if key=="voter-refit" and len(cmd)==3 and cmd[1] in NAMES and cmd[2].isdigit():
            folder=GATES/cmd[1]/("stake-"+cmd[2])/"vote-tuning-1"
            plan=read(folder/"plan.json",{})
            if plan:
                n=len(list(folder.glob("candidate[0-9][0-9].json")))
                detail=f"{NAMES[cmd[1]]} · {n}/{plan['rounds']} 轮" if n<plan["rounds"] else f"{NAMES[cmd[1]]} · 验证中"
        if key.startswith("purple-") and not active and pending_purple and busy(STATE/"train-purple-supervisor.lock"):
            detail="等待调度或下一注解锁"
        if key=="stage-preparation" and not active and pending_purple:detail="等待新注级解锁"
        lanes.append(dict(id=key,title=title,alive=active,command=cmd,
                          deck=next((x for x in cmd if x in NAMES),None),checked=v.get("checked"),detail=detail))
    entries=[{k:v for k,v in item.items() if k!="tape"} for item in game_receipts()]
    result=dict(decks=decks,receipts=entries,lanes=lanes,slot=audit["slot"],verified=audit["timestamp"],
                achievements=audit["steam_unlocked"],total=audit["steam_total"],gold=audit["gold_decks"],
                stickers=audit["gold_stickers"],wins=audit["new_verified_wins"],missing=audit["missing_steam"],
                watching=busy(STATE/"goal-watch.lock"),paused=(STATE/"stop-after-current-game").exists(),
                playing=busy(STATE/"controller.lock"),root=str(ROOT))
    SNAPSHOT=time.monotonic(),result
    return result


def model_locked(cp,d):
    return bool(cp['games'] or cp['network'] is not None or cp['validation'] or (d/'best.json').is_file())

def experiment_live():
    # High-frequency route: bounded heartbeat only; never read model weights,
    # growing histories, native audits or the worker log for a tick.
    active=bool((EXP is not None and EXP.poll() is None) or busy(lab.DATA/"worker.lock"))
    info=EXP_INFO or read(lab.DATA/"active.json",{})
    live=read(lab.DATA/"live.json",{}) if active and info.get("run") else {}
    return dict(active=active,job=info,pausing=active and (lab.DATA/"pause").exists(),
                pulse=live if active and live and live.get("run")==info.get("run") else None)


def slot_revision(d):
    try:s=(d/'latest.json').stat()
    except FileNotFoundError:return None
    return f'{s.st_mtime_ns}:{s.st_size}'


def transfer(cp,d,obj):
    # Source is the selected experiment. Do not accept filesystem paths from the UI.
    target=obj['target'];back,stake,slot=(target[k] for k in ('back','stake','slot'))
    out=lab.selection(back,stake,slot)
    if out==d:raise ValueError("来源和目标不能是同一个存档")
    version=obj.get('version','latest')
    if version not in ('latest','best'):raise ValueError("无效的来源版本")
    if version=='best':
        if not lab.current_best(cp,d):raise ValueError("来源没有当前配置的验证最佳模型")
        source=read(d/'best.json')
        if source.get('stage',0)!=cp.get('stage',0):raise ValueError("来源最佳版本已过期")
    else:source=cp
    if source.get('network') is None:raise ValueError("来源还没有可迁移的权重")
    if (source['back'],source['stake'],source['slot'])!=(cp['back'],cp['stake'],cp['slot']):raise ValueError("来源文件与实验不匹配")
    source=lab.clean_checkpoint(source)
    revision=slot_revision(out);ident=dict(back=back,stake=stake,slot=slot)
    if revision is not None and obj.get('replace_target')!={**ident,'revision':revision}:
        raise ValueError("目标已存在或已更改，请重新确认替换，或选择新的实验名")
    new=lab.blank_checkpoint(back,stake,slot,source['config'],lab.checkpoint_spec(source))
    new.update(network=source['network'],origin={k:source[k] for k in ('back','stake','slot','games')}|dict(version=version))
    if 'count' in source:new['count']=source['count']
    if 'opening_mastery' in source:new['opening_mastery']=source['opening_mastery']  # generic course; paired with these weights
    if 'behavior_clone' in source:new['behavior_clone']=source['behavior_clone']
    lab.save(out/'latest.json',new)
    for f in [out/'best.json',out/'validation.json',*(out/f'train-trace-{i}.json' for i in range(lab.KEEP_TRAIN))]:
        f.unlink(missing_ok=True)
    return "模型已复制到目标牌组，目标局数从 0 开始，尚未启动训练"


def experiment_state(back,stake,slot):
    from player_attention import parameter_count,checkpoint_head,SPLIT_HEAD,ORDERED_HEAD,PRIOR_HEAD,BC_HEAD
    cp=lab.checkpoint(back,stake,slot)
    state={k:v for k,v in cp.items() if k not in ('w','network')}
    status=experiment_live();info=status['job'];error=""
    if EXP is not None and EXP.poll() not in (0,None) and (back,stake,slot)==tuple(info.get(k) for k in ('back','stake','slot')):
        f=lab.DATA/"worker.log"
        if f.is_file():
            log=f.read_text(encoding="utf8",errors="replace")
            error=("保存检查点失败，原存档未被覆盖。请检查文件是否被占用及写入权限，详情见 runs/interactive-lab/worker.log。"
                   if 'PermissionError' in log and '.tmp' in log and ('latest.json' in log or 'best.json' in log) else log[-450:])
    d=lab.selection(back,stake,slot)
    spec=lab.checkpoint_spec(cp);kind=checkpoint_head(cp.get('network'),spec)
    return dict(checkpoint=state,action_head=kind,default_action_head=kind if kind in (PRIOR_HEAD,BC_HEAD) else SPLIT_HEAD,supports_public_prior=True,can_upgrade_split=kind==ORDERED_HEAD,
                defaults=lab.workbench_defaults(),factory_config=lab.DEFAULT,revision=slot_revision(d),has_network=cp.get('network') is not None,space=lab.SPACE,parameters=parameter_count(spec,kind),
                model_locked=model_locked(cp,d),max_import_bytes=lab.MAX_CHECKPOINT_BYTES,**status,error=error,slots=sorted(p.name[4:] for p in d.parent.glob("exp-*") if (p/"latest.json").exists()),best=lab.current_best(cp,d))


def new_prior(back,stake,slot,cfg,spec):
    from player_attention import dump,fresh_model,PRIOR_HEAD
    cp=lab.blank_checkpoint(back,stake,slot,cfg,spec);seed=secrets.randbits(53)
    cp.update(network=dump(fresh_model(spec,head_kind=PRIOR_HEAD,seed=seed)),init_seed=seed)
    return cp


def new_clone(back,stake,slot,cfg,spec):
    from player_attention import dump,fresh_model,BC_HEAD
    if cfg['opening_assist']:raise ValueError('行为克隆模型不使用首盲老师，请关闭开局预训练')
    cp=lab.blank_checkpoint(back,stake,slot,cfg,spec);seed=secrets.randbits(53)
    cp.update(network=dump(fresh_model(spec,head_kind=BC_HEAD,seed=seed)),init_seed=seed)
    return cp


def apply_config_group(obj, cp, d, *, prior, clone):
    """Merge only explicitly applied fields into two distinct configurations."""
    prefs=lab.workbench_defaults()
    if obj['revision']!=slot_revision(d) or obj['defaults_revision']!=prefs['revision']:
        raise ValueError('存档或默认配置已更改，请刷新后重新确认')
    group=obj['group'];values=obj['values']
    shape=lab.AttentionSpec.parse(prefs['model_spec'])
    if group=='model':
        shape=lab.AttentionSpec.parse(values)
        lab.remember_defaults(prefs['config'],shape,prefs['count'])
        return '已应用新模型的默认结构；已有存档未改动'
    groups={'training':set(lab.TRAIN_DEFAULT)-{'every','size'}|{'count'},
            'validation':{'every','size'}, 'reward':lab.REWARD_KEYS|{'loss_discard_penalty'}}
    if group not in groups or not isinstance(values,dict) or values.keys()!=groups[group]:
        raise ValueError('配置分组或字段不符')
    values=values.copy()
    count=lab.batch_count(values.pop('count',prefs['count']))
    def merged(old):
        # Only an explicit reward edit migrates a legacy flat recipe.
        if group=='reward':old={k:old[k] for k in lab.TRAIN_DEFAULT}
        return lab.config(old|values)
    cfg=merged(cp['config']);default_cfg=merged(prefs['config'])
    if clone and cfg['opening_assist']:raise ValueError('行为克隆模型不能启用首盲老师')
    stage=cp.get('stage',0)
    lab.change_recipe(cp,cfg,mastery=prior)
    cp['count']=count if group=='training' else cp.get('count',prefs['count'])
    lab.save(d/'latest.json',cp)
    if stage!=cp.get('stage',0):
        for name in ('best.json','validation.json'):(d/name).unlink(missing_ok=True)
    lab.remember_defaults(default_cfg,shape,count)
    return '本组配置已应用，其他组未更改，未启动任务'


def launch_experiment(back,stake,slot,action,count,cp,prefs):
    global EXP,EXP_INFO
    (lab.DATA/"pause").unlink(missing_ok=True)
    run_id=secrets.token_hex(12);threads=prefs['threads'];workers=prefs['workers'];minibatch=prefs['minibatch']
    env=dict(os.environ,BALATRO_LAB_TORCH_THREADS=str(threads),BALATRO_LAB_WORKERS=str(workers),BALATRO_LAB_MINIBATCH=str(minibatch))
    with (lab.DATA/"worker.log").open("wb") as log:
        EXP=subprocess.Popen([sys.executable,"-B","-u",str(ROOT/"lab_experiment.py"),back,str(stake),slot,action,str(count),run_id],cwd=ROOT,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW,env=env)
    EXP_INFO=dict(run=run_id,back=back,stake=stake,slot=slot,mode=action,count=count,threads=threads,workers=workers,minibatch=minibatch,start_games=cp["games"]);lab.save(lab.DATA/"active.json",EXP_INFO)


def experiment_action(action,obj):
    if action=='threads':
        lab.remember_threads(obj['threads'],obj.get('workers'),obj.get('minibatch'))
        return '运行性能设置已保存，下次启动训练或验证时生效'
    back,stake,slot=obj["back"],obj["stake"],obj["slot"];d=lab.selection(back,stake,slot)
    if action=="pause":
        (lab.DATA/"pause").touch();return "将在本局结束后暂停"
    if (EXP and EXP.poll() is None) or busy(lab.DATA/"worker.lock"):raise ValueError("请先等待当前任务结束")
    cp=lab.checkpoint(back,stake,slot)
    from player_attention import checkpoint_head,PRIOR_HEAD,BC_HEAD
    kind=checkpoint_head(cp['network'],lab.checkpoint_spec(cp));prior=kind==PRIOR_HEAD;clone=kind==BC_HEAD
    if action=='apply_group':return apply_config_group(obj,cp,d,prior=prior,clone=clone)
    if action in ('batch','continuous','validate') and obj.get('use_saved') is True:
        prefs=lab.workbench_defaults()
        if obj['revision']!=slot_revision(d) or (obj['revision'] is None and obj.get('defaults_revision',prefs['revision'])!=prefs['revision']):
            raise ValueError('存档或默认配置已更改，请刷新后重试')
        count=lab.batch_count(cp.get('count',prefs['count']))
        if 'count' not in cp or not (d/'latest.json').is_file():
            cp['count']=count;lab.save(d/'latest.json',cp)
        launch_experiment(back,stake,slot,action,count,cp,prefs)
        return '已按生效配置启动，未应用表单草稿'
    if action=='upgrade_split':
        ident=dict(back=back,stake=stake,slot=slot,revision=slot_revision(d))
        if obj.get('confirm_upgrade')!=ident:raise ValueError('存档已变化或未确认升级，请刷新后重试')
        from player_attention import restore,dump
        if cp['network'] is None:raise ValueError('此实验尚无旧权重')
        model=restore(cp['network'],lab.checkpoint_spec(cp));model.upgrade_ordered()
        backup='before-split-'+secrets.token_hex(8)+'.json'
        lab.save(d/backup,lab.read_json(d/'latest.json'))
        cp.update(network=dump(model),stage=cp.get('stage',0)+1,stage_start=cp['games'],pending=None,valid_samples=[])
        lab.save(d/'latest.json',cp)
        return '已升级为出牌/弃牌独立评分，保留局数与出牌权重。原检查点备份：'+backup
    if action=="reinitialize":
        # Acknowledgement is tied to this exact slot and saved revision, even for
        # two zero-game checkpoints. Never act on a stale browser confirmation.
        ident=dict(back=back,stake=stake,slot=slot,revision=slot_revision(d))
        if obj.get('confirm_reinit')!=ident:raise ValueError("存档已变化或未确认，请刷新后重新确认随机初始化")
        from player_attention import fresh_model,dump
        spec=lab.checkpoint_spec(cp)
        if prior:fresh=new_prior(back,stake,slot,cp['config'],spec)
        elif clone:fresh=new_clone(back,stake,slot,cp['config'],spec)
        else:
            seed=secrets.randbits(53);fresh=lab.blank_checkpoint(back,stake,slot,cp['config'],spec)
            fresh.update(network=dump(fresh_model(spec,seed=seed)),init_seed=seed)
        if 'count' in cp:fresh['count']=cp['count']
        fresh['stage']=cp.get('stage',0)+1
        lab.save(d/'latest.json',fresh)
        for f in [d/'best.json',d/'validation.json',*(d/f'train-trace-{i}.json' for i in range(lab.KEEP_TRAIN))]:
            f.unlink(missing_ok=True)
        return "当前实验已用新的随机权重初始化，进度归零；没有启动训练"
    if action=="transfer":return transfer(cp,d,obj)
    if action=="import":
        src=lab.clean_checkpoint(obj["checkpoint"])
        if (src["back"],src["stake"])!=(back,stake) or (d/"latest.json").exists():raise ValueError("请选相同牌组和注色，并导入到未使用的实验名")
        src["slot"]=slot;lab.save(d/"latest.json",src);return "检查点已载入新实验"
    current=lab.checkpoint_spec(cp)
    requested=lab.AttentionSpec.parse(obj["model_spec"]) if "model_spec" in obj else current
    prefs=lab.workbench_defaults()
    if obj.get('defaults_revision',prefs['revision'])!=prefs['revision']:
        raise ValueError("默认配置已在其他页面更新。本次未保存，请刷新页面后再修改。")
    preferred=lab.AttentionSpec.parse(obj['default_model_spec']) if 'default_model_spec' in obj else requested
    count=lab.batch_count(obj.get('count',prefs['count']))
    raw=obj["config"]
    if isinstance(raw,dict) and not lab.REWARD_KEYS & raw.keys():raise ValueError("奖励规则已更新，请刷新工作台后再保存")
    cfg=lab.config(raw)
    if clone and cfg['opening_assist']:raise ValueError('行为克隆模型不使用首盲老师，请关闭开局预训练')
    if action=='new_prior':
        dest=obj['dest'];out=lab.selection(back,stake,dest)
        if out.exists() or slot==dest:raise ValueError('请使用未使用过的独立实验名')
        lab.save(out/'latest.json',new_prior(back,stake,dest,cfg,requested))
        return '已新建独立先验模型；首次训练先按牌型验收，未更改来源或启动训练'
    blank=new_prior if prior else new_clone if clone else lab.blank_checkpoint
    if action=="fork":
        dest=obj["dest"];out=lab.selection(back,stake,dest)
        if dest==slot or out.exists():raise ValueError("请使用未使用过的分支名")
        if requested!=current:
            lab.save(out/"latest.json",blank(back,stake,dest,cfg,requested))
            lab.remember_defaults(cfg,preferred,count)
            return "已按新结构创建实验，从零开始；默认设置已保存"
        cp.update(slot=dest,config=cfg,validation=[],valid_samples=[],history=[],blocks=[],pending=None);cp.pop('last',None);lab.save(out/"latest.json",cp);lab.remember_defaults(cfg,preferred,count);return "已保存独立分支和工作台默认设置"
    if action not in ("config","batch","continuous","validate"):raise ValueError("未知操作")
    reset=requested!=current
    old_stage=cp.get('stage',0)
    if reset:
        if model_locked(cp,d) and obj.get('confirm_reset')!=dict(back=back,stake=stake,slot=slot,
                games=cp['games'],stage=old_stage,old=current.to_dict(),new=requested.to_dict()):
            raise ValueError("结构不同，无法续用权重。请确认在当前实验重置模型。")
        cp=blank(back,stake,slot,cfg,requested)
        cp['stage']=old_stage+1
    else:lab.change_recipe(cp,cfg,mastery=prior)
    cp['count']=count
    # Commit latest first. Never unlink or overwrite it as part of cleanup.
    lab.save(d/"latest.json",cp)
    if cp.get('stage',0)!=old_stage:
        files=[d/'best.json',d/'validation.json']
        if reset:files.extend(d/f'train-trace-{i}.json' for i in range(lab.KEEP_TRAIN))
        for f in files:f.unlink(missing_ok=True)
    if action=="config":
        lab.remember_defaults(cfg,preferred,count)
        return "已保存默认配置并重置当前模型（0 局）" if reset else "已保存为工作台默认配置，保留当前模型和局数"
    launch_experiment(back,stake,slot,action,count,cp,prefs)
    lab.remember_defaults(cfg,preferred,count)
    return "本地模拟任务已启动，设置已保存为工作台默认值"


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def respond(self,body,kind,status=200,headers=None):
        self.send_response(status);self.send_header("Content-Type",kind)
        self.send_header("Content-Length",str(len(body)));self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Cache-Control","private, max-age=3600" if kind=="image/png" else "no-store")
        for k,v in (headers or {}).items():self.send_header(k,v)
        self.end_headers()
        try:self.wfile.write(body)
        except (ConnectionResetError,BrokenPipeError,ConnectionAbortedError):pass
    def json(self,value,status=200,headers=None):
        self.respond(json.dumps(value,ensure_ascii=False,allow_nan=False).encode(),"application/json; charset=utf-8",status,headers)
    def local(self):return self.headers.get("Host")==f"127.0.0.1:{self.server.server_port}"
    def do_GET(self):
        if not self.local():return self.send_error(403)
        u=urlsplit(self.path);q=parse_qs(u.query)
        try:
            if u.path=="/":
                page=(UI/"index.html").read_text(encoding="utf8").replace("{{TOKEN}}",TOKEN)
                return self.respond(page.encode(),"text/html; charset=utf-8")
            if u.path in ("/app.js","/style.css"):
                kind="text/javascript" if u.path.endswith(".js") else "text/css"
                return self.respond((UI/u.path[1:]).read_bytes(),kind+"; charset=utf-8")
            if u.path.startswith("/art/") and u.path[5:] in SPRITES:return self.respond(art(u.path[5:]),"image/png")
            if u.path=="/api/identity":return self.json(dict(app="Balatro Lab",root=str(ROOT)))

            if u.path in ("/api/pretrain","/api/pretrain/base"):
                kind=q['kind'][0];slot=q['slot'][0]
                if u.path.endswith('/base'):
                    version=q.get('version',['best'])[0]
                    path=pretrain.base_path(kind,slot,version)
                    if not path.is_file():raise ValueError('尚无可下载的 '+version+' 基座')
                    name=quote(f'{kind}-{slot}-{version}.json',safe='')
                    base=read_json(path)
                    base.pop('bc_cursor',None)  # export weights/provenance; Adam and the cursor stay in the job
                    return self.json(base,headers={'Content-Disposition':
                        f"attachment; filename=\"{kind}-{version}.json\"; filename*=UTF-8''{name}"})
                with STATE_LOCK:info=pretrain.state(kind,slot,busy)
                return self.json(dict(info,decks=[dict(id=k,name=v) for k,v in NAMES.items()]))
            if u.path=="/api/live":
                with STATE_LOCK:return self.json(experiment_live())
            if u.path=="/api/model-size":
                from player_attention import parameter_count,PRIOR_HEAD,SPLIT_HEAD,BC_HEAD
                spec=lab.AttentionSpec.parse({k:int(q[k][0]) for k in ("layers","heads","width")})
                head=q.get('head',[PRIOR_HEAD if q.get('prior')==['1'] else SPLIT_HEAD])[0]
                if head not in (PRIOR_HEAD,SPLIT_HEAD,BC_HEAD):raise ValueError('未知的候选动作头')
                return self.json(dict(parameters=parameter_count(spec,head)))
            if u.path=="/api/player-input":
                from jackdaw.core import Game
                from jackdaw.engine.actions import SelectBlind
                from player_observation import project,tokens
                from player_actions import moves,behavior_choices
                from player_attention import checkpoint_head,SPLIT_HEAD,PRIOR_HEAD,BC_HEAD
                back=q["back"][0];stake=int(q["stake"][0]);lab.selection(back,stake)
                g=Game.new(back=back,stake=stake,seed='LABVIEW1');g.step(SelectBlind())
                v=project(g.player_view(secrets.randbits(64)))
                cp=lab.checkpoint(back,stake,q.get('slot',['main'])[0]);kind=checkpoint_head(cp['network'],lab.checkpoint_spec(cp))
                actions=behavior_choices(v) if kind==BC_HEAD else moves(v,legacy_hand_swap=kind not in (SPLIT_HEAD,PRIOR_HEAD))
                return self.json(dict(schema=v["schema"],rows=tokens(v),actions=len(actions)))
            if u.path=="/api/state":
                with STATE_LOCK:return self.json(main_state())
            if u.path=="/api/replay":return self.json(native_replay(q["key"][0]))
            if u.path in ("/api/experiment","/api/export","/api/validation","/api/trace"):
                back=q["back"][0];stake=int(q["stake"][0]);slot=q.get("slot",["main"])[0];d=lab.selection(back,stake,slot)
                with STATE_LOCK:
                    if u.path=="/api/export":
                        best=q.get("version")==["best"]
                        cp=lab.checkpoint(back,stake,slot)
                        if best:
                            if not lab.current_best(cp,d):raise ValueError("当前配置尚无最佳检查点")
                            result=read(d/"best.json")
                            if result.get('stage',0)!=cp.get('stage',0):raise ValueError("当前配置尚无最佳检查点")
                            cp=result
                        cp['model_spec']=lab.checkpoint_spec(cp).to_dict()
                        name=f'{back}-{stake}-{slot}-{cp["games"]}.json'
                        fallback=name if name.isascii() else f'{back}-{stake}-checkpoint-{cp["games"]}.json'
                        return self.json(cp,headers={"Content-Disposition":f"""attachment; filename="{fallback}"; filename*=UTF-8''{quote(name,safe='')}"""})
                    if u.path=="/api/trace":
                        ident=q["id"][0]
                        if re.fullmatch(r"t[0-9]{1,12}",ident):rows=[read(d/f"train-trace-{int(ident[1:])%lab.KEEP_TRAIN}.json",{})]
                        elif re.fullmatch(r"v[0-9]{1,24}-[0-9]{1,2}",ident):rows=lab.validation_replays(lab.checkpoint(back,stake,slot),d)["rows"]
                        else:raise ValueError("无效轨迹编号")
                        return self.json(next((r for r in rows if r.get("id")==ident),None))
                    if u.path=="/api/validation":return self.json(lab.validation_replays(lab.checkpoint(back,stake,slot),d))
                    return self.json(experiment_state(back,stake,slot))
            return self.send_error(404)
        except (KeyError,ValueError,IndexError) as e:return self.json({"error":str(e)},400)
        except (OSError,RuntimeError) as e:return self.json({"error":str(e)},503)
    def do_POST(self):
        global MANUAL,CAMPAIGN,SNAPSHOT
        if not self.local() or self.headers.get("Origin")!=f"http://{self.headers.get('Host')}" or not secrets.compare_digest(self.headers.get("X-Lab-Token",""),TOKEN):
            return self.send_error(403)
        try:
            n=int(self.headers.get("Content-Length","0"))
            limit=lab.MAX_CHECKPOINT_BYTES+65536 if self.path=="/api/experiment" else 500000
            if not 0<n<=limit:return self.send_error(413)
            obj=json.loads(self.rfile.read(n));action=obj["action"]
            with STATE_LOCK:
                if self.path=="/api/experiment":message=experiment_action(action,obj)
                elif self.path=="/api/pretrain":message=pretrain.action(obj,busy)
                elif self.path=="/api/campaign":
                    if action=="pause":
                        (STATE/"stop-after-current-game").touch();message="当前原生对局结束后暂停挑战，模拟训练继续"
                    elif action=="resume":
                        raise ValueError("旧训练队列已停用。")
                    elif action=="manual":
                        if (MANUAL is not None and MANUAL.poll() is None) or busy(STATE/"controller.lock"):
                            raise ValueError("副本正在使用。可先点「局后暂停挑战」，待当前对局结束再打开。")
                        if any(Path(os.environ["APPDATA"],read(STATE/"session.json")["identity"],f).exists() for f in ("request","ready")):
                            raise ValueError("副本有待确认的自动操作，请先接续阶梯挑战")
                        from copy_session import cmdrows
                        if any(r and r[0].lower() in ("balatro.exe","piladdernative.exe","piladdermanual.exe","pibalatroprobe.exe") for r in cmdrows()):
                            raise ValueError("请先关闭当前 Balatro 窗口再打开副本")
                        MANUAL=subprocess.Popen([sys.executable,str(ROOT/"lab_server.py"),"--manual"],cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW)
                        message="正在打开 1 号档副本"
                    else:raise ValueError("未知操作")
                    SNAPSHOT=(0,None)
                else:return self.send_error(404)
            return self.json({"message":message})
        except (TypeError,ValueError,KeyError,OSError,RuntimeError) as e:return self.json({"error":str(e)},400)


def main():
    p=argparse.ArgumentParser();p.add_argument("--no-browser",action="store_true");p.add_argument("--manual",action="store_true")
    p.add_argument("--port",type=int,default=0)
    args=p.parse_args()
    if args.manual:
        from copy_stage_run import controller_lock
        from open_copy_vanilla import build
        from copy_session import live,cmdrows
        with (STATE/"manual-session.lock").open("a+b") as lock:
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            with controller_lock():
                if live() or any(r and r[0].lower() in ("balatro.exe","piladdernative.exe","piladdermanual.exe","pibalatroprobe.exe") for r in cmdrows()):
                    raise RuntimeError("请先关闭当前 Balatro 窗口")
                exe=build();subprocess.run([exe],cwd=exe.parent,check=True)
        return
    lab.DATA.mkdir(parents=True,exist_ok=True)
    record=lab.DATA/"server.json"
    with (lab.DATA/"server.lock").open("a+b") as lock:
        lock.seek(0)
        try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            url=read(record)["url"]
            if not re.fullmatch(r"http://127\.0\.0\.1:\d{1,5}/",url):raise RuntimeError("无效的本地服务地址")
            with urlopen(url+"api/identity",timeout=3) as resp:
                if json.load(resp)!={"app":"Balatro Lab","root":str(ROOT)}:raise RuntimeError("服务身份不匹配")
            print('Balatro Lab is already running:',url,flush=True)
            print('Close the original workbench console to stop the server; this is only a launcher window.',flush=True)
            if not args.no_browser:webbrowser.open(url)
            return
        lab.initialize_defaults()
        with ThreadingHTTPServer(("127.0.0.1",args.port),Handler) as srv:
            url=f"http://127.0.0.1:{srv.server_port}/"
            lab.save(record,dict(url=url,pid=os.getpid(),root=str(ROOT)))
            print("Balatro Lab",url,flush=True)
            if not args.no_browser:webbrowser.open(url)
            srv.serve_forever()


if __name__=="__main__":main()
