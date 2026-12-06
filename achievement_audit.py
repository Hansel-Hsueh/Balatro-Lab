"""Reconcile the signed panels and native receipts with profile 1 and a native Steam query."""
from collections import Counter
from datetime import datetime
import time

from achievement_decks import LAB
from achievement_gate import certified
from az_campaign import ROOT,read,write,sig
from copy_curriculum import registry
from copy_session import OUT,R,counter,target
from ladder_store import _table, capture, encode, read as bytes_at, sha


def victories(profile):
    return Counter({(k,int(i)):n for k,x in profile["deck_usage"].items()
                    for i,n in x.get("wins",{}).items() if n})


def scan():
    m,copy=target();stage,_=registry()
    initial=_table(bytes_at(R/"exports/black-cleared/1/profile.jkr"))
    # The three-part profile can gain an entry just before the terminal files
    # are written. Take a short retry if a live game is finishing right now.
    for attempt in range(4):
        current=_table(bytes_at(copy/"1/profile.jkr"))
        old,new=victories(initial),victories(current)
        delta=new.copy();delta.subtract(old)
        delta=Counter({k:v for k,v in delta.items() if v})
        assert all(n>0 for n in delta.values())
        proofs=Counter();entries=[]
        for f in LAB.glob("*/*/native-win.json"):
            r=read(f);back,stake=r["back"],r["stake"]
            wins,p,where=certified(back,stake)
            assert wins>=24 and r["candidate_sha256"]==sha(encode(p))
            assert r["terminal"]["terminal"]=="won" and r["original_verified"]
            proofs[back,stake]+=1
            entries.append(dict(back=back,stake=stake,candidate=r["candidate_sha256"],formal=wins,
                                native_attempt=r["attempt"],score=r["terminal"]["chips"],file=f.relative_to(ROOT).as_posix()))
        for f in LAB.glob("*/stake-8/gold-replays/*/receipt.json"):
            r=read(f);back=r["back"];st=LAB/back/"stake-8"
            if back=="b_checkered" and not (st/"native-win.json").exists():
                from specialist_exam import gold_certificate
                wins,p,where=gold_certificate()
            else:wins,p,where=certified(back,8)
            assert wins>=24 and r["stake"]==8 and r["candidate_sha256"]==sha(encode(p))
            assert r["qualification"]==where.relative_to(ROOT).as_posix()
            if (st/"native-win.json").exists():assert read(st/"native-win.json")["candidate_sha256"]==r["candidate_sha256"]
            assert r["terminal"]["terminal"]=="won" and r["original_verified"]
            before,after=[read(f.parent/name) for name in ("gold-jokers-before.json","gold-jokers-after.json")]
            new=sorted(k for k,x in after.items() if x and not before.get(k))
            assert r["gold_jokers"]["new"]==new
            proofs[back,8]+=1
            entries.append(dict(back=back,stake=8,candidate=r["candidate_sha256"],formal=wins,
                                native_attempt=r["attempt"],new_gold_jokers=new,score=r["terminal"]["chips"],
                                file=f.relative_to(ROOT).as_posix()))
        for f in OUT.glob("stake-*-native/receipt.json"):
            frozen=read(f);n=frozen["stake"];st=stage.stage(n);r=read(st/"native-proof.json")
            assert read(st/"frozen/receipt.json")==frozen and frozen["wins"]==stage.gate_count(n)
            assert frozen["wins"]>=24 and frozen["counts"][1]==frozen["counts"][0]+1
            assert r["original_verified"] and r["terminal"]["terminal"]=="won"
            proofs["b_plasma",n]+=1
            entries.append(dict(back="b_plasma",stake=n,candidate=frozen["candidate_sha256"],formal=frozen["wins"],
                                native_attempt=r["attempt"],score=r["terminal"]["chips"],file=f.relative_to(ROOT).as_posix()))
        if proofs==delta:break
        time.sleep(2)
    assert proofs==delta,(proofs,delta)
    original=counter()
    assert original==m["source"]
    queries=[*LAB.glob("*/*/native/platform-*.json"),*LAB.glob("*/stake-8/gold-replays/*/platform-*.json"),
             *OUT.glob("stake-*-native/platform-*.json"),OUT/"platform-after-black.json"]
    source=max((f for f in queries if read(f).get("steam_ok")),key=lambda f:f.stat().st_mtime)
    steam=read(source)
    decks=sum(bool(r.get("wins",{}).get(8)) for r in current["deck_usage"].values())
    stickers=sum(bool(r.get("wins",{}).get(8)) for r in current["joker_usage"].values())
    report=dict(timestamp=datetime.now().astimezone().isoformat(),identity=m["identity"],slot=1,
                new_verified_wins=sum(proofs.values()),receipts=sorted(entries,key=lambda r:(r["back"],r["stake"])),
                original_files_sha256=original["files"],original_matches_initial=True,gold_decks=decks,
                gold_stickers=stickers,steam_unlocked=sum(steam["earned"].values()),steam_total=len(steam["earned"]),
                missing_steam=steam["missing"],steam_query=source.relative_to(ROOT).as_posix())
    write(LAB/"current-audit.json",report)
    print({k:report[k] for k in ("new_verified_wins","original_matches_initial","gold_decks","gold_stickers","steam_unlocked")})


if __name__=="__main__":scan()
