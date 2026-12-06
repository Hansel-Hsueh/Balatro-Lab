"""Labels arrive after commitment. Nothing here is added to the environment reward."""
from math import expm1, log1p

import torch
from torch.nn import functional as F

from player_preview import next_plain_opportunity


def local_modules(model):
    return model.forecast.effect,model.draw_forecast,model.value


class LocalUpdates:
    """Episode-local reductions. Workers return updates; they never mutate weights."""
    def __init__(self,model):
        self.model=model;self.slots={id(p):i for i,p in enumerate(model.parameters())}
        self.local={};self.boards=[];self.rewards=[]

    @torch.no_grad()
    def record(self,ctx,reward):
        board=ctx.board.detach();self.boards.append(board);self.rewards.append(reward)
        return self.model.value(board).item()  # same pre-action baseline for every possible action

    def supervise(self,module,loss):
        grads=torch.autograd.grad(loss,tuple(module.parameters()))
        if module in self.local:
            count,total=self.local[module];torch._foreach_add_(total,grads);self.local[module]=(count+1,total)
        else:self.local[module]=(1,list(grads))

    def finish(self,updates):
        # Same undiscounted reward-to-go as the actor. Fit only the critic, not
        # the action heads or encoder, using detached PRE-action representations.
        g=0.;returns=[]
        for r in reversed(self.rewards):g=r+g;returns.append(g)
        with torch.enable_grad():
            value=self.model.value(torch.cat(self.boards)).squeeze(1)
            self.supervise(self.model.value,F.smooth_l1_loss(value,value.new_tensor(returns[::-1])))
        for module,(count,grads) in self.local.items():
            for p,grad in zip(module.parameters(),grads):updates[self.slots[id(p)]].add_(grad,alpha=-1./count)


def _chips(logged):return round(expm1(max(0.,min(700.,logged.detach().item()))),2)


def settled(model,ctx,proposed,before_chips,n,args,learning,*,candidate=None,replay=True):
    if proposed.op=='PlayHand':
        # ctx is the accepted pre-action layout; fallbacks use the original.
        fit=learning is not None and not ctx.hints.simple
        if not (fit or replay):return
        observed=max(0.,n['round']['chips']-before_chips)
        if fit or candidate is None:
            with torch.no_grad():
                h,panel=model._play_features(ctx,[proposed]) if candidate is None else (candidate.hidden,candidate.features)
            with torch.set_grad_enabled(fit):
                pred=model.forecast(h,panel,ctx)[0]
                if fit:learning.supervise(model.forecast.effect,F.smooth_l1_loss(pred,pred.new_tensor(log1p(observed))))
        else:pred=candidate.estimate[0]
        if replay:
            hint=ctx.hints.play(tuple(i for _,i in proposed.targets))
            if hint:args['hand_hint']=dict(kind=hint.kind,level=hint.level,chips=hint.chips,mult=hint.mult)
            args.update(forecast_chips=_chips(pred),actual_chips=observed)
    elif proposed.op=='Discard':
        # Only an actually drawn, ordinary fully visible hand supplies a label.
        # A next-hand opportunity is NOT chips earned by discarding.
        target=next_plain_opportunity(n) if learning is not None and ctx.hints.simple else None
        if target is None and not replay:return
        if target is not None or candidate is None:
            with torch.no_grad():
                h,odds=model.discard_features(ctx,[proposed]) if candidate is None else (candidate.hidden,candidate.features)
            with torch.set_grad_enabled(target is not None):
                pred=model.draw_forecast(h,ctx.discard_memory,odds)[0]
                if target is not None:
                    learning.supervise(model.draw_forecast,F.smooth_l1_loss(pred,pred.new_tensor(log1p(target))))
                    if replay:args['next_plain_best']=target
        else:pred=candidate.estimate[0]
        if replay:args['forecast_next_best']=_chips(pred)
