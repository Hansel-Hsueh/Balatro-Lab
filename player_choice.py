"""Factor the main action into its family and a concrete choice within the family."""
import numpy as np
import torch


def families(actions,*,separate_items=False):
    groups=[[],[],[],[]] if separate_items else [[],[],[]]
    for i,a in enumerate(actions):
        k=0 if a.op=='PlayHand' else 1 if a.op=='Discard' else 2 if not separate_items or a.op=='UseConsumable' else 3
        groups[k].append(i)
    return [(k,rows) for k,rows in enumerate(groups) if rows]


def merge_families(scores,groups):
    if len(scores)==1:return scores[0]
    flat=torch.cat(scores)
    start=0
    for _,rows in groups:
        end=start+len(rows)
        if rows[0]!=start or rows[-1]!=end-1:
            order=[i for _,ix in groups for i in ix]
            return torch.empty_like(flat).index_copy(0,torch.tensor(order,device=flat.device),flat)
        start=end
    return flat


def joint_family_logits(scores,gate,groups):
    """Equivalent flat logits; a family gets no extra mass for having more actions."""
    if gate is not None and len(groups)>1:
        scores=[gate[k]+v.log_softmax(0) for v,(k,_) in zip(scores,groups)]
    return merge_families(scores,groups)


def joint_logits(raw,gate,groups):
    if gate is None or len(groups)==1:return raw
    return joint_family_logits([raw[ix] for _,ix in groups],gate,groups)


def action_logp(raw,gate,groups,j):
    """Score a known action without drawing again (e.g. replayed policy credit)."""
    if raw is None or len(raw)==1:return None
    if gate is None or len(groups)<=1:return raw.log_softmax(0)[j]
    f,rows=next((f,rows) for f,(_,rows) in enumerate(groups) if j in rows)
    lp=gate[[k for k,_ in groups]].log_softmax(0)[f]
    return lp+raw[rows].log_softmax(0)[rows.index(j)]


def choice_entropy(raw,gate,groups):
    """Entropy of the learned distribution over primary controls, before epsilon mixing."""
    if raw is None or len(raw)<2:return None

    def entropy(logits):
        logp=logits.log_softmax(0)
        return -(logp.exp()*logp).sum()

    if gate is None or len(groups)<=1:return entropy(raw)
    # H(family, action) = H(family) + E_family[H(action | family)].
    logp=gate[[kind for kind,_ in groups]].log_softmax(0)
    p=logp.exp();result=-(p*logp).sum()
    for k,(_,rows) in enumerate(groups):
        if len(rows)>1:result=result+p[k]*entropy(raw[rows])
    return result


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
