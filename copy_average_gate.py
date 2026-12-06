"""Issue one formal Purple panel if the fitted mixture improves both fixed checks."""
import argparse
import subprocess
import sys
import time
from az_campaign import read,sig
from copy_curriculum import registry,source_unchanged
from copy_session import OUT
from ladder_store import encode,sha


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--study",choices=["stake-6-adapter-mixture","stake-6-cross-deck"],default="stake-6-adapter-mixture")
    args=parser.parse_args()
    study=OUT/args.study
    result=study/"decision.json"
    while not result.exists():time.sleep(10)
    decision=read(result)
    if not decision["confirmed"]:
        print("Purple mixture retained as development data, with no formal panel",flush=True)
        return
    for label in ("A","B"):
        x=decision["development"][label]
        assert x["wins"]>x["baseline"] and x["improved"]>x["lost"] and x["changed_games"]>0
    cp=study/f"candidate{decision['best']:02}.json"
    p=read(cp);stage,_=registry();n=p["stake"]
    assert n==6 and p["parent_sha256"]==sig(stage.stage(5)/"frozen/model")
    assert sha(encode(p))==decision["candidate"] and source_unchanged()
    d=OUT/("stake-6-mixture-formal" if args.study=="stake-6-adapter-mixture" else "stake-6-cross-deck-formal")
    if (d/"upstream-replay.json").exists():return
    if (stage.stage(n)/"frozen/receipt.json").exists():return
    if (stage.stage(n)/"gate-result.json").exists() and stage.gate_count(n)>=24:return
    subprocess.run([sys.executable,"-u","copy_rescue.py","gate","--p",str(cp),"--out",d.name],check=True)


if __name__=="__main__":main()
