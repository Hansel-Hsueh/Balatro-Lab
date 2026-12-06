"""Summarize real profile wins, gold stickers and the most recent native Steam query."""
from datetime import datetime
from pathlib import Path
import re
import os
import zipfile

from achievement_decks import LAB, inventory
from az_campaign import ROOT, read
from copy_session import GAME, OUT, target
from ladder_store import _table, read as read_bytes


def comparison_studies():
    from blue_priority import pending
    progress=inventory()
    remaining=pending(progress)
    if remaining:
        names=dict(b_red="红色",b_blue="蓝色",b_yellow="黄色",b_green="绿色",b_magic="魔法",b_ghost="幽灵",b_zodiac="黄道",b_plasma="等离子",b_black="黑色",b_painted="彩绘",b_anaglyph="浮雕",b_abandoned="废弃",b_nebula="星云",b_erratic="古怪")
        methods={"blue-build-1":"小丑组合","blue-hands-1":"出牌次序","blue-relay-1":"分局面选策略",
                 "blue-draw-1":"弃牌选择","blue-opening-1":"前期商店","blue-recovery-1":"续局训练",
                 "blue-swa-1":"后期策略微调","econ-transfer-backbone":"经济策略微调","tag-1":"跳盲标签"}
        stakes=["","白","红","绿","黑","蓝","紫","橙","金"]
        studies=[]
        for deck in sorted(remaining):
            n=max(progress.get(deck,{}),default=0)+1
            folder=LAB/deck/f"stake-{n}"
            available=[folder/m for m in methods if (folder/m/"development.json").is_file()]
            for trial in folder.glob("purple-*"):
                if (trial/"development.json").exists():
                    available.append(trial);methods[trial.name]={"relay":"分局面选策略","recovery":"续局强化学习","selection":"已训练策略对照","planets":"升级牌型","farm":"成长小丑出牌","first":"首盲标签","search":"公开商店推演","swap":"商店换牌","voter":"投票策略续训","committee":"跨牌组投票"}.get(trial.name.split("-")[1],"紫注训练")
            if not available or n>6:continue
            latest=max(available,key=lambda d:(d/"development.json").stat().st_mtime)
            studies.append((f"{names.get(deck,deck)}{stakes[n]}注 · {methods[latest.name]}",latest))
        if "b_plasma" in remaining:
            plasma=[f.parent for f in OUT.glob("stake-6-purple-*/development.json")]
            if plasma:studies.append(("等离子紫注 · 最近独立对照",max(plasma,key=lambda q:(q/"development.json").stat().st_mtime)))
        return studies
    return [
        ("古怪蓝注 · 继承黑注策略",LAB/"b_erratic/stake-5/econ-transfer-backbone"),
        ("黄色紫注 · 三模型续训",LAB/"b_yellow/stake-6/vote-tuning-1"),
        ("等离子紫注 · 商店决策",OUT/"stake-6-matched-spend"),
        ("方格金注 · 商店决策",ROOT/"runs/gold-collection/checkered-matched-spend")]


def summarize():
    m, directory = target()
    profile = _table(read_bytes(directory / "1/profile.jkr"))
    decks = inventory()
    stickers = sorted(k for k,r in profile["joker_usage"].items() if r.get("wins",{}).get(8))
    bags = sorted([*LAB.glob("*/*/native/platform-*.json"), *LAB.glob("*/stake-8/gold-replays/*/platform-*.json"),
                   *OUT.glob("stake-*-native/platform-*.json"),
                   OUT / "platform-after-black.json"], key=lambda f:f.stat().st_mtime, reverse=True)
    report = next(f for f in bags if read(f).get("steam_ok"))
    steam = read(report)
    link = lambda f:f.relative_to(ROOT).as_posix()
    stake_names = ["尚无胜场","白","红","绿","黑","蓝","紫","橙","金"]
    with zipfile.ZipFile(GAME) as archive:
        loc = archive.read("localization/zh_CN.lua").decode("utf8")
    names = {k:v for k,v in re.findall(r'\b(b_[a-z_]+)\s*=\s*\{\s*name\s*=\s*"([^"]+)"',loc)}
    ordered = "b_red b_blue b_yellow b_green b_black b_magic b_nebula b_ghost b_abandoned b_checkered b_zodiac b_painted b_anaglyph b_plasma b_erratic".split()
    initial=_table(read_bytes(ROOT/".runtime/copy60/exports/black-cleared/1/profile.jkr"))
    initial_decks=initial["deck_usage"]
    added=sum(sum(w.values())-sum(initial_decks.get(k,{}).get("wins",{}).values()) for k,w in decks.items())
    remaining=sum(8-max(decks.get(k,{}),default=0) for k in ordered)
    lines = ["# Balatro 全成就进度","",f"更新于 {datetime.now().astimezone():%Y-%m-%d %H:%M %z}。",
             "",f"Steam 已解锁 **{sum(steam['earned'].values())}/31**。副本里已有 **{sum(bool(v.get(8)) for v in decks.values())}/15** 个牌组通过金注，**{len(stickers)}/150** 张小丑拿到金贴纸。[Steam 只读核验]({link(report)})",
             "",f"与等离子黑注通关时的副本相比，游戏已记入 **{added} 个新胜场**。按各牌组当前最高胜注，到全牌组金注还需至少 **{remaining} 次逐注首胜**。",
             "",f"牌组进度取自持续游玩的 1 号档副本 `{m['identity']}`。游戏关闭后可从 [副本入口](Open-Balatro-Copy.cmd) 打开。","",
             "| 牌组 | 原生最高胜注 | 本轮新增的原生胜场 | 最近一注的正式模拟验收 |","|---|---|---|---|"]
    from blue_priority import pending
    missing=pending(decks,6)
    purple_count=len(ordered)-len(missing)
    blue_count=len(ordered)-len(pending(decks,5))
    purple_left=sum(max(0,6-max(decks.get(deck,{}),default=0)) for deck in missing)
    remaining_names="、".join(names.get(deck,deck) for deck in ordered if deck in missing)
    lines[9:9]=[f"紫注已通关 **{purple_count}/15** 个牌组，蓝注已通关 **{blue_count}/15** 个牌组。"+(f"还差 **{purple_left} 次逐注首胜**，涉及{remaining_names}。" if missing else "全部牌组均已有紫注胜场。"),""]
    blue_missing=pending(decks,5)
    if blue_missing:
        left=sum(max(0,5-max(decks.get(b,{}),default=0)) for b in blue_missing)
        lines[9:9]=[f"**当前优先：全蓝注。** 还差 **{left} 次逐注首胜**，涉及"+"、".join(names.get(b,b) for b in ordered if b in blue_missing)+"。蓝注补齐后再推进全紫注。",""]
    for deck in ordered:
        highest = max(decks.get(deck,{}),default=0)
        receipts = sorted((LAB / deck).glob("stake-*/native-win.json"))
        gates = sorted([*(LAB / deck).glob("stake-*/summary.json"),*(LAB / deck).glob("stake-*/*/summary.json")],
                       key=lambda f:(int(next(x for x in f.parts if x.startswith("stake-")).split("-")[1]),f.stat().st_mtime))
        native = "、".join(f"[{stake_names[read(f)['stake']]}]({link(f)})" for f in receipts) or "—"
        repeats=sorted((LAB/deck).glob("stake-8/gold-replays/*/receipt.json"))
        if repeats:
            native+=f"；[金注重打 {len(repeats)} 胜]({link(repeats[-1])})"
        gate = "—"
        if gates:
            attempts = [(f,read(f)) for f in gates]
            last_stake = max(q["stake"] for _,q in attempts)
            gate = " → ".join(f"[{stake_names[last_stake]} {q['wins']}/{q['n']}]({link(f)})"
                              for f,q in attempts if q["stake"]==last_stake)
        if deck == "b_plasma":
            frozen = sorted(OUT.glob("stake-*-native/receipt.json"))
            native = "、".join(f"[{stake_names[read(f)['stake']]}]({link(f)})" for f in frozen) or "—"
            candidates = sorted((ROOT / ".runtime/copy60/ladder").glob("stake-*/gate-result.json"))
            if candidates:
                f = candidates[-1]
                q = read(f)
                gate = f"[{stake_names[q['stake']]} {sum(r['win'] for r in q['games'])}/40](LADDER60.md)"
        if deck=="b_checkered":
            attempts=sorted((ROOT/"runs/gold-collection").glob("*/official/summary.json"),key=lambda path:path.stat().st_mtime)
            if attempts:
                gate=" → ".join(f"[金 {read(path)['wins']}/40]({link(path)})" for path in attempts)
        lines.append(f"| {names.get(deck,deck)} | {stake_names[highest]} | {native} | {gate} |")
    lines += ["","正式验收先锁定策略，再抽取 40 个新种子，每个种子一局。达到 24 胜后才进入该牌组该注的原生挑战。原生胜场取游戏写入的精确牌组及注色计数。",
              "","[等离子阶梯与蓝注训练记录](LADDER60.md)"]
    route = ROOT/"runs/gold-collection/checkered-route-1/decision.json"
    if route.is_file():
        r=read(route)
        pick=max(r["results"].values(),key=lambda it:(it["wins"],it["potential_carries"]))
        lines += ["","## 小丑金贴纸","",
                  f"方格牌组已在起始副本中通关金注。其贴纸策略在同一批 {r['n']} 个开发种子上由 {r['baseline']} 胜提高到 {pick['wins']} 胜。"
                  f"胜局共携带 {pick['potential_carries']} 张次起始副本缺少金贴纸的小丑，同一小丑可以重复出现。实际金贴纸数量取自副本里每张小丑的金注胜场。[开发对局]({link(route)})"]
    latest_gold=sorted((ROOT/"runs/gold-collection").glob("*/official/summary.json"),key=lambda path:path.stat().st_mtime)
    if latest_gold:
        g=latest_gold[-1];q=read(g)
        lines+=["",f"最新方格金注策略在固定正式考卷上赢了 {q['wins']}/{q['n']} 局。全部 {q['replayed']} 局均已从头回放核验。"
                f"[方格金注验收]({link(g)})"]
    comparison=[]
    for name,folder in comparison_studies():
        record=folder/"development.json"
        if not record.exists():continue
        measured=read(record);first=measured["A"]
        selected=None if "wins" in first else max(first,key=lambda k:first[k]["wins"])
        def score(label):
            result=measured.get(label)
            if not result:return "—"
            row=result if selected is None else result[selected]
            return f"{row['baseline']} → {row['wins']} 胜 / {row['n']} 局"
        comparison.append(f"| [{name}]({link(record)}) | {score('A')} | {score('B')} |")
    if comparison:
        lines+=["","## 近期训练的独立对照","","每组在相同种子上比较原策略和新策略。通过开发验证后才发放 40 局正式考卷。","",
                "| 牌组与策略 | 第一组（原 → 新） | 第二组（原 → 新） |","|---|---|---|",*comparison]
    audit=LAB/"current-audit.json"
    if audit.exists():
        ar=read(audit)
        lines+=["",f"最近一次逐笔核对确认了 {ar['new_verified_wins']} 个新胜场，并核对了原档的四个文件。"
                   f"[核验时间、文件哈希与逐局凭据]({link(audit)})"]
    report_file = ROOT / "ACHIEVEMENTS.md"
    tmp = report_file.with_suffix(f".{os.getpid()}.md.tmp")
    tmp.write_text("\n".join(lines)+"\n",encoding="utf8")
    tmp.replace(report_file)
    print(lines[4])


if __name__=="__main__":
    summarize()
