"""Compare full inherited planners on two fixed panels at a newly unlocked stake."""
import argparse
import subprocess
import sys
import time
from az_campaign import ROOT, read, seeds, write
from copy_blue_select import paired
from copy_session import OUT


def evaluate(out, candidate, panel):
    d=OUT/out
    if not (d/"summary.json").is_file():
        subprocess.run([sys.executable,"-u","copy_rescue.py","dev","--p",str(candidate),
                        "--out",out,"--panel",str(panel)],check=True)
    return read(d/"games01.json")


def assess(stake):
    training=OUT/f"stake-{stake}-backbone-first"
    while not (training/"init.json").exists():time.sleep(8)
    d=OUT/f"stake-{stake}-selection";d.mkdir(exist_ok=True)
    choices={
        "backbone-12":training/"candidate12.json",
        "backbone-24":training/"candidate24.json",
        "market-9":ROOT/f"runs/ladder/stake{stake}Portfolio1/candidate09.json",
        "market-18":ROOT/f"runs/ladder/stake{stake}Portfolio1/candidate18.json"}
    plan=dict(stake=stake,checkpoints=list(choices),development=64,confirmation=80,
              ranking="development wins, listed order breaks ties; confirm winner only")
    if (d/"plan.json").is_file():assert plan==read(d/"plan.json")
    else:write(d/"plan.json",plan)
    for k,n in [("A",64),("B",80)]:
        f=d/f"panel-{k}.json"
        if not f.exists():write(f,dict(seeds=seeds(f"FULL-LADDER-STAKE-{stake}-{k}-DEC03",n)))
    baseline=evaluate(f"stake-{stake}-transfer-dev",training/"init.json",d/"panel-A.json")
    scores={}
    while len(scores)<len(choices):
        ready=[k for k,cp in choices.items() if k not in scores and cp.exists()]
        if not ready:time.sleep(7);continue
        for k in ready:
            scores[k]=paired(evaluate(f"stake-{stake}-{k}-dev",choices[k],d/"panel-A.json"),baseline)
            write(d/"development.json",scores)
            print("Stake development",stake,k,scores[k],flush=True)
    best=max(choices,key=lambda k:scores[k]["wins"])
    result=dict(best=best,development=scores[best])
    base=evaluate(f"stake-{stake}-transfer-confirm",training/"init.json",d/"panel-B.json")
    rows=evaluate(f"stake-{stake}-{best}-confirm",choices[best],d/"panel-B.json")
    result["confirmation"]=paired(rows,base)
    write(d/"decision.json",result)
    print("Stake confirmation",result,flush=True)


if __name__=="__main__":
    q=argparse.ArgumentParser();q.add_argument("stake",type=int,choices=[6,7,8])
    assess(q.parse_args().stake)
