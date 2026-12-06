"""Factor the main action into its family and a concrete choice within the family."""
import numpy as np
import torch


def families(actions,*,separate_items=False):
    groups=[[],[],[],[]] if separate_items else [[],[],[]]
    for i,a in enumerate(actions):
        k=0 if a.op=='PlayHand' else 1 if a.op=='Discard' else 2 if not separate_items or a.op=='UseConsumable' else 3
        groups[k].append(i)
    return [(k,rows) for k,rows in enumerate(groups) if rows]


def joint_logits(raw,gate,groups):
    """Equivalent flat logits for diagnostics. A class gets no extra mass for having more subsets."""
    if gate is None or len(groups)==1:return raw
    rows=[];scores=[]
    for kind,ix in groups:
        rows.extend(ix);scores.append(gate[kind]+raw[ix].log_softmax(0))
    return torch.empty_like(raw).index_copy(0,torch.tensor(rows,device=raw.device),torch.cat(scores))


def draw(raw,training,rng):
    if raw is None or len(raw)==1:
        if training:rng.choice(1,p=[1.])
        return 0,None
    ls=raw.log_softmax(0);scores=ls.detach().double().numpy()
    if not np.isfinite(scores).all():raise RuntimeError('非有限策略分数')
    if training:
        p=np.exp(scores);j=int(rng.choice(len(p),p=p/p.sum()))
        return j,ls[j]
    return int(rng.choice(np.flatnonzero(scores==scores.max()))),None


@torch.no_grad()
def explain_choice(raw,gate,groups,j):
    """Replay-only probabilities on the final (possibly rejection-masked) options."""
    names=('play','discard','use','other')
    probs=gate[[k for k,_ in groups]].softmax(0).tolist()
    rows=next(rows for _,rows in groups if j in rows)
    return dict(category_probs={names[k]:round(p,5) for (k,_),p in zip(groups,probs)},
                within_prob=round(raw[rows].softmax(0)[rows.index(j)].item(),5))


def choose(raw,gate,groups,training,rng,*,family_logits=None):
    if gate is None or len(groups)<=1:return draw(raw,training,rng)
    k,lp=draw(gate[[kind for kind,_ in groups]],training,rng)
    rows=groups[k][1]
    # The within-family log-probability has no gradient to other families.
    # Read it directly when available, rather than backpropagating zeros
    # through all branches via the flattened diagnostic logits.
    j,within=draw(raw[rows] if family_logits is None else family_logits[k],training,rng)
    return rows[j],lp if within is None else lp+within
