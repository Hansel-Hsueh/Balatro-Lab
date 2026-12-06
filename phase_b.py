"""Run phase B without mutating the versioned phase-A trainer or rolling back old artifacts."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import iterate as it
from policy_b import D,FEATURES,Policy
base_src_id=it.src_id
base_single=it.single
base_masked=it.masked
def source():
    return base_src_id() | {p:it.sha(it.ROOT/p) for p in ('policy_b.py','phase_b.py')}
def mask2(raw):
    v=base_masked(raw)
    for a in ('shop','pack','jokers'):
        for c,o in zip(v[a],it.dic(raw.get(a)).get('cards',[])):
            c['seal']='' if c['hidden'] else it.dic(o.get('modifier')).get('seal','')
    return v
def episode(z,seed):
    # A new memory with no hidden information for every episode, including failures.
    it.options=Policy()
    return base_single(z,seed)
def setup():
    it.src_id=source;it.single=episode;it.masked=mask2;it.D=D;it.FEATURES=FEATURES
def main():
    setup()
    it.ProcessPoolExecutor=partial(ProcessPoolExecutor,initializer=setup)
    it.main()
if __name__=='__main__':main()
