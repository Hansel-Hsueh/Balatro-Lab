"""Resume the public teaching corpus; keep truncated training trajectories out of the fit."""
import os
os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"]="1"
import sys
import numpy as np
import torch
from az_campaign import ROOT,read,seeds,sig,write
from teacher_markets import LAB,Trace,WEIGHT,WEIGHT_HASH


def main():
    sys.path[:0]=[str(ROOT/".runtime/forkei-python"),str(ROOT/".runtime/forkei-teacher/engine-py/python")]
    import evalkit
    plan=read(LAB/"plan.json")
    assert sig(WEIGHT)==plan["weight"]==WEIGHT_HASH and sig(ROOT/"teacher_markets.py")==plan["source"]
    assert sig(ROOT/".runtime/forkei-python/balatro_env.pyd")==plan["binding"]
    amendment=dict(first_part=2,step_cap=700,source=sig(__file__),cohort="same preselected training seeds",
        incomplete="persist every outcome, exclude the entire capped game from demonstrations")
    cp=LAB/"continuation.json"
    if cp.exists():assert read(cp)==amendment
    else:write(cp,amendment)
    torch.set_num_threads(4);model=evalkit.load_policy(str(WEIGHT),torch.device("cpu"))
    cases=[("b_plasma",6),("b_checkered",8),("b_blue",6),("b_ghost",5),
           ("b_plasma",6),("b_checkered",8),("b_painted",3),("b_red",6),
           ("b_plasma",6),("b_checkered",8),("b_black",3),("b_magic",5),
           ("b_green",6),("b_nebula",5),("b_zodiac",6),("b_yellow",6)]
    for k in range(1,plan["parts"]):
        path=LAB/f"shops{k+1:03}.npz";receipt=LAB/f"games{k+1:03}.json"
        if path.exists() and receipt.exists():continue
        deck,stake=cases[k%len(cases)];n=plan["batch"];ss=seeds("SP320M-SHOP-DEMONSTRATIONS-DEC03",n,k*n)
        trace=Trace(evalkit,deck,stake,ss)
        rows,_=evalkit.run_panel(model,ss,device=torch.device("cpu"),stake=stake,deck=deck,unlock="full",
            threads=4,chunk=64,amp_dtype=None,step_cap=amendment["step_cap"],trace=trace)
        assert len(rows)==len(ss)==len(set(ss)) and {r["seed"] for r in rows}==set(ss)
        finished={trace.index[r["seed"]] for r in rows if not r["truncated"]}
        complete=[r for r in trace.data if r[0] in finished]
        assert complete and trace.skipped["extended_or_unmapped"]<.05*len(trace.data)
        games,ctx,held,cons,stock,items,label,nchoices=(np.asarray(values) for values in zip(*complete))
        tmp=path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,game=(games+k*n).astype(np.int32),ctx=ctx,held=held,cons=cons,stock=stock,
                            items=items,label=label.astype(np.uint8),nchoices=nchoices.astype(np.uint8))
        tmp.replace(path)
        write(receipt,dict(deck=deck,stake=stake,seeds=ss,completed=len(finished),wins=sum(r["won"] for r in rows if not r["truncated"]),
              capped_seeds=[r["seed"] for r in rows if r["truncated"]],decisions=len(complete),outcomes=rows,
              skipped=dict(trace.skipped),continuation=sig(cp)))
        print("Shop demonstrations",k+1,deck,stake,len(finished),"/",n,len(complete),flush=True)


if __name__=="__main__":main()
