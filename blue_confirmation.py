"""Confirm one unexamined economic candidate on a third independent Blue-priority cohort."""
from pathlib import Path
from achievement_decks import check_gate,episodes,inventory,stage_path
from achievement_gate import certified
from az_campaign import ROOT,read,seeds,sig,write
from copy_blue_select import paired
from economic_transfer import evaluate,validate
from ladder_finetune import deploy
from ladder_store import encode,sha


def study(back,stake):
    st=stage_path(back,stake);src=st/"econ-transfer-1";d=st/"blue-confirm-1"
    if stake>5 or inventory()[back].get(stake) or not (src/"decision.json").exists():return
    if certified(back,stake)[0]>=24:return
    old=read(src/"decision.json");k=old["best"];a=old["first"][str(k)];b=old.get("confirm")
    if not b or (src/"protocol.json").exists() or read(src/"plan.json")["reference"]!=[None,None]:return
    prior={key:a[key]+b[key] for key in ("wins","baseline","improved","lost","n")}
    if prior["wins"]*5<3*prior["n"] or prior["improved"]<=prior["lost"]:return
    _,base=check_gate(back,stake);p=read(src/f"candidate{k:02}.json");validate(p);h=sha(encode(p))
    for f in st.rglob("protocol.json"):
        if f!=d/"protocol.json" and read(f).get("sha256")==h:return
    used=set();raw=[]
    for label in ("A","B"):
        rows=read(src/f"held-{label}-{k}.json")
        panel={r["seed"] for r in rows};assert not panel&used;used|=panel;raw+=rows
    assert sum(r["win"] for r in raw)==prior["wins"] and len(used)==prior["n"]
    for f in [*src.glob("games*.json"),*src.glob("train-*.json")]:used.update(r["seed"] for r in read(f))
    fresh=seeds(f"BLUE-INDEPENDENT-128-{back}-{stake}",128);assert not set(fresh)&used
    d.mkdir(exist_ok=True);plan=dict(source=sig(__file__),sha=h,prior_file=sig(src/"decision.json"),
           selection="one frozen unexamined economic policy; pooled previous wins >=60% and paired net gain",
           confirmation="both strict paired gain on 128 fresh openings and pooled over three cohorts >=60%",prior=prior,seeds=fresh)
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan);write(d/"candidate01.json",p);write(d/"prior-seeds.json",sorted(used))
    ref=d/"baseline-C.json";out=d/"held-C-1.json"
    if not ref.exists():
        m,c=deploy(base);write(ref,episodes(m,c,base,fresh)[0])
    if not out.exists():write(out,evaluate(p,fresh))
    result=paired(read(out),read(ref));assert result["n"]==128
    ready=result["improved"]>result["lost"] and 5*(prior["wins"]+result["wins"])>=3*(prior["n"]+128)
    write(d/"decision.json",dict(best=1,first={"1":prior},confirm=result,qualified=ready))
    print("Independent Blue validation",back,stake,prior,result,ready,flush=True)
    if ready and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,folder=d.name,alternative=evaluate)


if __name__=="__main__":
    for b,ws in inventory().items():
        if not ws.get(5) and max(ws,default=0)<5:study(b,max(ws,default=0)+1)
