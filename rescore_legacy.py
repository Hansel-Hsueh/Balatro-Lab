"""One-shot strict rescore of previously *claimed* winning rows, not a new test panel."""
import json
from pathlib import Path
import numpy as np
import phase_b
from iterate import ROOT,read,write,seed_for
from train import episode
import iterate
from outcome import final_proof
def main():
    rng=np.random.default_rng(0);groups={}
    for k in ('terminal','boss','both'):
        out=ROOT/'runs'/('pilot_'+k);prev=read(out/'results.json');w=np.load(out/'policy.npz')['w']
        claims=[r['seed'] for r in prev['paired'] if r['trained']['win']]
        confirmed=sum(episode(w,s,rng)[0]['win'] for s in claims)
        groups['pilot_'+k]=dict(n=len(prev['paired']),old_wins=len(claims),strict_wins=confirmed)
    for label in ('frontier_v2a','frontier_v2b'):
        if label.endswith('b'): phase_b.setup()
        out=ROOT/'runs'/label;st=read(out/'state.json')
        for fname,panel,weights in [('val_best.json','validation',st['champion']),('final/trained.json','old_holdout',st['champion'])]:
            if not (out/fname).exists():continue
            rows=read(out/fname)
            wins=[iterate.single(weights,r['seed']) for r in rows if r['win']]
            groups[label+'_'+panel]=dict(n=len(rows),old_wins=len(wins),strict_wins=sum(r['win'] for r in wins),
                    examples=[r['end_proof'] for r in wins[:3]])
    write(ROOT/'runs'/'metric_audit.json',groups)
    for k,d in groups.items():print(k,d['old_wins'],d['strict_wins'],d['n'])
if __name__=='__main__':main()
