"""Passively compare predictions with ordinary native scores, using only acknowledged UI replies."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import time

from native_hand_preview import visible_scores


def read(path):
    return json.loads(path.read_bytes())


def main():
    q=argparse.ArgumentParser()
    q.add_argument("--seconds",type=int,default=360)
    q.add_argument("--out",required=True)
    a=q.parse_args()
    root=Path(__file__).resolve().parent
    native=root/".runtime/copy60"
    identity=read(native/"session.json")["identity"]
    mailbox=Path(os.environ["APPDATA"])/identity
    out=root/"runs/achievement-decks"/a.out
    out.mkdir(exist_ok=False)
    samples=defaultdict(dict);stamp=None
    elapsed=0.;last=time.monotonic()
    while elapsed<a.seconds:
        now=time.monotonic();elapsed+=min(.2,now-last);last=now
        try:
            st=(mailbox/"reply").stat()
            fingerprint=(st.st_mtime_ns,st.st_size)
            if fingerprint!=stamp:
                data=read(mailbox/"reply")
                if data.get("state")=="SELECTING_HAND" and data.get("deck_catalog"):
                    pid=read(native/"pid.json")
                    samples[pid["pid"],data["deck"],data["stake"]][data["serial"]]=data
                stamp=fingerprint
        except (OSError,ValueError,KeyError):pass
        time.sleep(.005)
    counts=Counter();details=[];byboss=defaultdict(Counter)
    for (_,deck,stake),sampleset in samples.items():
        path=(root/f"runs/ladder-copy60/stake-{stake}-native" if deck=="b_plasma" else
              root/f"runs/achievement-decks/{deck}/stake-{stake}/native")/"actions.jsonl"
        for line in path.read_text(encoding="utf8").splitlines():
            event=json.loads(line)
            if "action" not in event:continue
            old=event["previous"];v=sampleset.get(old["serial"])
            if not v or any(v[k]!=old[k] for k in ("ante","round","chips","money","state")):continue
            masks=[int(ac.split()[1]) for ac in v["legal"] if ac.startswith("play ")]
            if event["action"].split()[0] not in ("play","discard","sell_joker") or not masks:continue
            results=visible_scores(v,masks)
            if not results:continue
            bymask={r[0]:r for r in results};best=max(results,key=lambda r:(r[4],r[1]))
            counts["observed_decisions"]+=1
            action=event["action"];label=None
            if action.startswith("play "):
                mask=int(action.split()[1]);_,pred,low,high,chance=bymask[mask]
                real=event["state"]["chips"]-old["chips"]
                if real<0:continue
                counts["compared_plays"]+=1
                if low==high:
                    counts["deterministic"]+=1
                    if abs(pred-real)>max(1,abs(real)*.002):
                        counts["deterministic_disagreement"]+=1
                        byboss[v["current"]]["mismatch"]+=1
                        label="score"
                    else:byboss[v["current"]]["exact"]+=1
            else:
                real=pred=None
                if best[4]>=.999:
                    label="finish_available";counts[label]+=1
            if label and len(details)<100:
                details.append(dict(label=label,action=action,actual=real,predicted=pred,
                                    best=best[1],why=event["why"],view=v))
    (out/"examples.json").write_text(json.dumps(details,ensure_ascii=False),encoding="utf8")
    summary=dict(counts=counts,by_boss=byboss,observed_reply_states=sum(map(len,samples.values())))
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    print(summary,flush=True)


if __name__=="__main__":main()
