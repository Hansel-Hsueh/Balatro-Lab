"""Check whether a next-blind survival tie-break actually adds correct choices on untouched cases."""
import numpy as np
import torch
from az_campaign import az,read,sig,write
from purple_branch_fit import OUT,load_games
from purple_exchange_probe import selections
from purple_public_shop import reconstruct
from purple_rollout_probe import OUTCOME,forecast

DIR=OUTCOME/"replication"


def main():
    DIR.mkdir(exist_ok=True);initial=read(OUTCOME/"plan.json");reserved=set(initial["cases"])
    cases=[x for x in selections(load_games(read(OUT/"plan.json"))) if x[0] not in reserved]
    plan=dict(source=sig(__file__),probe=sig(OUTCOME/"result.json"),cases=[r[0] for r in cases],worlds=4,
              immediate_limit=.06,survival_difference=.25,rule="override only with distinct next-blind survival, positive pooled gain on preceding and new cases, and positive gain on at least 8 new changed rankings")
    pf=DIR/"plan.json"
    if pf.exists():assert read(pf)==plan
    else:write(pf,plan)
    torch.set_num_threads(2);out=[]
    for off in range(0,len(cases),8):
        f=DIR/f"batch-{off:03}.json"
        if f.exists():out+=read(f);continue
        rows=[];jobs=[];selected=[]
        for _,seed,back,stake,pre,a,b in cases[off:off+8]:
            g=az.Game(seed,back,stake,False)
            for c in pre:g.step(c)
            o=g.encode(0,True,True,False);w=reconstruct(o,back,stake);r=dict(seed=seed);rows.append(r)
            if w:
                tag=f"{back}-{stake}-{round(o['glob_f'][0]*8)}-{round(o['glob_f'][1]*24)}"
                jobs.append((w,tag,[a,b]));selected.append(r)
        for r,(base,blend,surv) in zip(selected,forecast(jobs)):
            if np.isfinite(blend).all():r.update(immediate=float((base[:,0]-base[:,1]).mean()),blend=float((blend[:,0]-blend[:,1]).mean()),next_blind=float((surv[:,0]-surv[:,1]).mean()))
        write(f,rows);out+=rows
    def tally(rows):
        changes=[r for r in rows if "blend" in r and abs(r["immediate"])<=.06 and abs(r["next_blind"])>=.25 and
                 r["next_blind"]*r["blend"]>0 and (r["blend"]>0)!=(r["immediate"]>0)]
        return len(changes),sum(r["blend"]>0 for r in changes),sum(r["immediate"]>0 for r in changes)
    first=[r for f in OUTCOME.glob("batch-*.json") for r in read(f)]
    n,w,b=tally(out);pn,pw,pb=tally(first)
    result=dict(cases=len(out),comparable=sum("blend" in r for r in out),new_changed=n,new_better=w,new_worse=b,
                previous_changed=pn,previous_better=pw,previous_worse=pb,eligible=bool(n>=8 and w>b and w+pw>b+pb),plan=sig(pf))
    write(DIR/"result.json",result);print(result,flush=True)


if __name__=="__main__":main()
