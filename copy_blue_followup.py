"""Matched development and independent confirmation for the extended Blue training."""
from pathlib import Path
import subprocess
import sys
import time

from az_campaign import read, write
from copy_blue_select import paired
from copy_session import OUT


if __name__=="__main__":
    folder=OUT/"blue-dec03-selection"
    dev=OUT/"blue-portfolio-r10-dev"
    confirm=OUT/"blue-dec03-confirm"
    series={
        "synergy":("copy_synergy.py",OUT/"blue-synergy-fit-dec03",[13,26]),
        "extension":("copy_portfolio.py",Path("runs/ladder/bluePortfolioDec03"),[22,34]),
    }
    inputs={f"{family}-{i}":(family,program,trained/f"candidate{i:02}.json")
            for family,(program,trained,rounds) in series.items() for i in rounds}
    results={}
    while len(results)<len(inputs):
        ready=[k for k,(_,_,p) in inputs.items() if k not in results and p.is_file()]
        if not ready:
            time.sleep(6)
            continue
        for name in ready:
            family,program,candidate=inputs[name]
            out="blue-"+name+"-dev"
            target=OUT/out
            if not (target/"summary.json").exists():
                subprocess.run([sys.executable,"-u",program,"dev","--p",str(candidate),"--out",out,
                                "--panel",str(dev/"plan.json")],check=True)
            results[name]=paired(read(target/"games01.json"),read(dev/"games01.json"))
            write(folder/"extended-development.json",results)
            print(name,results[name],flush=True)
            keys=[f"{family}-{i}" for i in series[family][2]]
            if all(k in results for k in keys):
                winner=max(keys,key=lambda k:results[k]["wins"])
                decision=dict(best=winner,development=results[winner],qualified=False)
                if results[winner]["wins"]>results[winner]["baseline"]:
                    other=f"blue-{family}-confirm"
                    target=OUT/other
                    if not (target/"summary.json").exists():
                        subprocess.run([sys.executable,"-u",program,"dev","--p",
                                        str(OUT/f"blue-{winner}-dev"/"candidate.json"),"--out",other,
                                        "--panel",str(confirm/"plan.json")],check=True)
                    score=paired(read(target/"games01.json"),read(confirm/"games01.json"))
                    decision.update(confirmation=score,qualified=score["improved"]>score["lost"])
                write(folder/f"{family}-decision.json",decision)
                print(family,decision,flush=True)
