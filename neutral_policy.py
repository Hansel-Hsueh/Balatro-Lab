"""Unscored action proposals and observable descriptors, shared by all decks."""
from itertools import combinations
from functools import lru_cache
import zlib
import numpy as np

DIM=128
@lru_cache(4096)
def bucket(key):return zlib.crc32(key.encode('utf8'))%DIM

def candidates(env,v):
    # The bridge list provides representative play/discard actions, NOT every subset.
    acts=[];features=[];seen=set();hand=v['hand'];cards=[]
    for c in hand:
        cards.append(tuple(bucket(k+':'+str(c[k])) for k in ('rank','suit','enh','edition','debuff')))
    groups=set()
    for a in env.legal_actions():
        req=env.request_for(a)
        if not req:continue
        method,args=req
        if method in ('play','discard'):groups.add(method);continue
        if method=='rearrange':continue  # no table rearrangement in this action space
        key=(method,str(sorted(args.items())))
        if key in seen:continue
        seen.add(key);acts.append((method,args))
    offset=len(acts)
    for method in sorted(groups):
        for n in range(1,min(5,len(hand))+1):
            for ix in combinations(range(len(hand)),n):acts.append((method,{'cards':list(ix)}))
    X=np.zeros((len(acts),DIM));context={}
    for i,(m,args) in enumerate(acts):
        if m not in context:
            f=np.zeros(DIM);f[bucket(m)]=1;f[bucket(m+v['state'])]+=1;f[bucket(m+'ante')]+=v['ante_num']/8;f[bucket(m+'money')]+=v['money']/25
            for k,n in [('hands_left',4),('discards_left',3)]:f[bucket(m+k)]+=v['round'][k]/n
            context[m]=f
        X[i]=context[m]
        if i>=offset:
            ix=args['cards'];X[i,bucket(m+':n:'+str(len(ix)))]+=1
            for j in ix:
                for b in cards[j]:X[i,(b+bucket(m))%DIM]+=.2
        else:
            for k,j in args.items():
                area={'card':'shop' if m=='buy' else 'pack','joker':'jokers','consumable':'consumables','pack':'packs','voucher':'vouchers'}.get(k)
                if area and type(j)==int and 0<=j<len(v[area]):X[i,bucket(m+':'+v[area][j]['key'])]+=1
    return acts,X,np.zeros(len(acts))
