"""A decision loop with a one-way public observation boundary (no live save access)."""
from collections import deque
import math
from random import Random
import secrets
from typing import NamedTuple
import torch
from jackdaw.core import Game, IllegalActionError
from lab_experiment import RL_DEFAULTS, rl_options
from outcome import true_win
from player_actions import moves, behavior_choices
from player_attention import PRIOR_HEAD, SPLIT_HEAD, ORDERED_HEAD, LEGACY_HEAD, BC_HEAD
from player_choice import action_logp, choose, draw, families, explain_choice, choice_entropy
from player_order import order_groups, choose_order, order_logp, submit_ordered
from player_observation import project


def _choose_epsilon(raw,gate,groups,rng,epsilon):
    """Sample (1-epsilon)*policy + epsilon*Uniform over the remaining controls."""
    if raw is None or len(raw)==1:return 0,None
    n=len(raw)
    if epsilon==1:return int(rng.integers(n)),None
    if rng.random()<epsilon:
        j=int(rng.integers(n))
        logp=action_logp(raw,gate,groups,j)
        if not torch.isfinite(logp):raise RuntimeError('非有限策略分数')
    else:j,logp=choose(raw,gate,groups,True,rng)
    # Differentiate the actual sampling distribution, not the base policy or
    # just the sampled branch. At epsilon=1 there is no actor gradient.
    return j,_mixture_logp(logp,epsilon,n)


def _mixture_logp(logp,epsilon,n):
    return torch.logaddexp(logp+math.log1p(-epsilon),logp.new_tensor(math.log(epsilon)-math.log(n)))


def _split_pick(model,ctx,actions,hand_count,training,rng,*,index=None):
    """The split gate depends only on the board, not on any candidate score."""
    groups=families(actions);lp=None
    if len(groups)==1:k=0
    else:
        gate=model.family_gate(ctx[1])[0, [f for f,_ in groups]]
        if index is None:k,lp=draw(gate,training,rng)
        else:
            k=next(k for k,(_,rows) in enumerate(groups) if index in rows)
            lp=gate.log_softmax(0)[k]
    family,rows=groups[k]
    if len(rows)==1:
        if index is None and training:draw(None,True,rng)  # keep the one-option draw
        return rows[0],lp
    vals=model.score_family(ctx,actions if len(groups)==1 else [actions[i] for i in rows],family,hand_count=hand_count)
    if index is None:j,within=draw(vals,training,rng)
    else:j=rows.index(index);within=vals.log_softmax(0)[j]
    return rows[j],(within if lp is None else lp if within is None else lp+within)


class _Credit(NamedTuple):
    step:int
    view:dict
    choices:list
    remaining:list | None
    index:int
    baseline:float
    order:tuple
    permutation:tuple
    accept:bool | None
    lazy_split:bool


class EpisodeStepLimit(RuntimeError):
    """No verified outcome and no episode updates to commit."""


def _discounted_returns(rewards,gamma):
    returns=[0.]*len(rewards);g=0.
    for i in range(len(rewards)-1,-1,-1):
        g=rewards[i]+gamma*g
        returns[i]=g
    return returns


def _add_grads(params,updates,objective,*,allow_unused,alpha):
    grads=torch.autograd.grad(objective,params,allow_unused=allow_unused)
    pairs=[(u,g) for u,g in zip(updates,grads) if g is not None]
    if pairs:
        out,nonzero=zip(*pairs)
        torch._foreach_add_(out,nonzero,alpha=alpha)


def _finish_prior(learning,updates,returns,indices=None):
    # Same LocalUpdates reductions as the default path. Only the critic uses
    # discounted/sampled returns; actual chip and discard labels remain full-step.
    from torch.nn.functional import smooth_l1_loss
    boards,targets=learning.boards,returns
    if indices is not None:
        boards=[boards[i] for i in indices];targets=[targets[i] for i in indices]
    with torch.enable_grad():
        value=learning.model.value(torch.cat(boards)).squeeze(1)
        learning.supervise(learning.model.value,smooth_l1_loss(value,value.new_tensor(targets)))
    for module,(count,grads) in learning.local.items():
        for p,grad in zip(module.parameters(),grads):updates[learning.slots[id(p)]].add_(grad,alpha=-1./count)


def _replay_credit(model,frames,returns,params,updates,*,step,epsilon,entropy_coef,kind):
    """Re-score only retained, credited decisions. Never draw or step the game here."""
    scale=step/len(frames);work=[]
    for frame in frames:
        n=len(frame.choices) if frame.remaining is None else len(frame.remaining)
        gain=returns[frame.step]-frame.baseline
        actor=bool(gain) and (bool(frame.order) or (n>1 and epsilon<1))
        entropy=bool(entropy_coef) and n>1
        if actor or entropy:work.append((frame,gain if actor else 0.,entropy))
    # Bound padded attention and candidate graphs even with sample_steps=128.
    use_batch=kind in (SPLIT_HEAD,PRIOR_HEAD,BC_HEAD,ORDERED_HEAD,LEGACY_HEAD) and hasattr(model,'board_context_batch')
    with torch.enable_grad():
        for start in range(0,len(work),16):
            shard=work[start:start+16]
            contexts=model.board_context_batch([f.view for f,_,_ in shard]) if use_batch else [None]*len(shard)
            objectives=[]
            for (frame,gain,entropy),ctx in zip(shard,contexts):
                choices=frame.choices;remaining=frame.remaining;j=frame.index;view=frame.view
                actions=choices if remaining is None else [choices[i] for i in remaining]
                parts=[]
                if len(actions)>1 and (entropy or (gain and epsilon<1)):
                    if frame.lazy_split:
                        _,lp=_split_pick(model,ctx,actions,len(view['hand']),True,None,index=j)
                        parts.append(lp*gain)
                    else:
                        selecting=view['state']=='SELECTING_HAND'
                        if kind in (PRIOR_HEAD,BC_HEAD,SPLIT_HEAD):
                            if ctx is None:ctx=model.board_context(view)
                            scores=actions if kind in (PRIOR_HEAD,BC_HEAD) else choices
                            raw,gate,groups=model.decision_scores(ctx,scores,selecting)
                            if scores is not actions:
                                raw=raw[remaining]
                                if gate is not None:groups=families(actions)
                        elif ctx is not None:
                            raw,gate,groups=model.decision_scores(ctx,choices,selecting)
                            if remaining is not None:raw=raw[remaining]
                        else:
                            raw,gate,groups=model(view,choices),None,None
                            if remaining is not None:raw=raw[remaining]
                        if gain and epsilon<1:
                            lp=action_logp(raw,gate,groups,j)
                            if epsilon:lp=_mixture_logp(lp,epsilon,len(actions))
                            parts.append(lp*gain)
                        if entropy:parts.append(choice_entropy(raw,gate,groups)*entropy_coef)
                if gain and frame.order:
                    if ctx is None:ctx=model.board_context(view)
                    move=actions[j]
                    priority=model.order_priority(ctx,move,len(view['hand']))
                    parts.append(order_logp(priority,frame.order,frame.permutation)*gain)
                    if frame.accept is not None:
                        alternative=model.reordered_context(ctx,frame.permutation)
                        lp=model.order_logits(ctx,alternative,move,frame.permutation).log_softmax(0)[int(frame.accept)]
                        parts.append(lp*gain)
                if parts:objectives.append(sum(parts))
            if objectives:_add_grads(params,updates,torch.stack(objectives).sum(),allow_unused=True,alpha=scale)


def episode(model,seed,rng,*,back,stake,bill,training=False,observe=None,
            epsilon=0.,limit_clone_swaps=False,gamma=RL_DEFAULTS['gamma'],entropy_coef=RL_DEFAULTS['entropy_coef'],
            step_cap=RL_DEFAULTS['step_cap'],sample_steps=RL_DEFAULTS['sample_steps']):
    """Sample committed decisions for gradients only; validation uses only step_cap.

    Entropy covers the learned primary controls, not epsilon exploration or the
    conditional permutation/acceptance policy (which still receives return credit).
    A nonterminal cap hit aborts the episode rather than reporting a result.
    """
    if not 0<=epsilon<=1:raise ValueError('探索概率须为 0–1')
    rl_options(dict(gamma=gamma,entropy_coef=entropy_coef,step_cap=step_cap,sample_steps=sample_steps))
    game=Game.new(back=back,stake=stake,seed=seed)
    # Key is independent of panel seed/RNG. Opaque handles are discarded by project().
    key=secrets.randbits(64);view=project(game.player_view(key));history=deque(maxlen=8)
    if (view['deck'],view['stake'])!=(back,stake):raise RuntimeError('开局牌组或注色不符')
    kind=getattr(model,'head_kind',None);prior=kind==PRIOR_HEAD;clone=kind==BC_HEAD
    split=prior or clone or kind==SPLIT_HEAD
    params=list(model.parameters()) if training else []
    updates=[torch.zeros_like(p) for p in params]
    actor_params=params;actor_updates=updates
    learning=None
    if prior:
        from prior_feedback import LocalUpdates,local_modules,settled
        from prior_policy import chosen_candidate
        if training:
            learning=LocalUpdates(model)
            # Only action log-probabilities enter the eligibility trace. Keep
            # the full flat update layout for local labels and worker IPC.
            local={id(p) for m in (*local_modules(model),model.forecast.calibrate) for p in m.parameters()}
            actor_params=[];actor_updates=[]
            for p,u in zip(params,updates):
                if id(p) not in local:actor_params.append(p);actor_updates.append(u)
    sampled=[] if training and sample_steps else None
    if sampled is not None:
        # Derive a stable, independent stream without consuming an action draw.
        # Include the initial generator state for repeated visits to a fixed seed.
        state=getattr(getattr(rng,'bit_generator',None),'state',None)
        sample_rng=Random(f'rl-step-sample:{seed}:{state!r}')
        rewards=[]
    elig=[torch.zeros_like(p) for p in actor_params] if sampled is None else []
    zones=('jokers',) if split else ('hand','jokers')
    opts={'legacy_hand_swap':True} if kind in (ORDERED_HEAD,LEGACY_HEAD) else {}
    swaps=0;rejected=0;ante=1;model.train(training)
    for step in range(1,step_cap+1):
        # Reservoir sampling: each committed decision, including forced ones,
        # has min(1, sample_steps / total_steps) probability of being retained.
        slot=-1
        if sampled is not None:slot=step-1 if step<=sample_steps else sample_rng.randrange(step)
        track_actor=training and sampled is None
        # Split models only have standalone joker reorders. Hand permutations
        # terminate inside a committed plan; they do not advance policy time.
        limit=sum(len(view[z])*(len(view[z])-1)//2 for z in zones)
        choices=behavior_choices(view) if clone else moves(view,allow_swap=swaps<limit,**opts)
        if clone and limit_clone_swaps and swaps>=limit:
            # Fixed-panel greedy evaluation must not loop on reversible swaps.
            choices=[a for a in choices if a.op!='SwapJokersRight']
        if not choices:raise RuntimeError('当前决策没有动作：'+view['state'])
        ctx=gate=groups=logits=None;batches=[]
        selecting=view['state']=='SELECTING_HAND'
        lazy_split=(kind==SPLIT_HEAD and selecting and not (training and (epsilon or entropy_coef))
                    and hasattr(model,'score_family'))
        prior_flat=observe is not None or bool(training and (epsilon or entropy_coef))
        # Prior's detached local targets can require their own backward during
        # rollout, so use no_grad instead of inference tensors for that head.
        def rollout_context():
            return torch.inference_mode() if sampled is not None and not prior else torch.set_grad_enabled(track_actor)
        with rollout_context():
            if split and len(choices)>1:
                ctx=model.board_context(view)
                if not lazy_split:
                    kw={'batches':batches,'flat':prior_flat} if prior else {}
                    logits,gate,groups=model.decision_scores(ctx,choices,selecting,**kw)
            elif len(choices)>1:logits=model(view,choices)
        available=None
        while available is None or available:
            with rollout_context():
                local_gate=gate
                if lazy_split and ctx is not None:
                    actions=choices if available is None else [choices[i] for i in available]
                    j,logp=_split_pick(model,ctx,actions,len(view['hand']),training,rng)
                else:
                    if (prior or clone) and available is not None:
                        batches=[]
                        kw={'batches':batches,'flat':prior_flat} if prior else {}
                        raw,local_gate,bags=model.decision_scores(ctx,[choices[i] for i in available],selecting,**kw)
                    else:
                        raw=logits if available is None else logits[available]
                        bags=groups if available is None or gate is None else families([choices[i] for i in available])
                    family_logits=[b.logits for b in batches] if prior and local_gate is not None else None
                    if training and epsilon:j,logp=_choose_epsilon(raw,local_gate,bags,rng,epsilon)
                    else:j,logp=choose(raw,local_gate,bags,training,rng,family_logits=family_logits)
                move=choices[j if available is None else available[j]]
                layout=permutation=();accept=alternative=after=None
                order=order_groups(view,move,verified_neutral=prior) if split and not clone else ()
                collect=order or (move.op in ('PlayHand','Discard') and (learning is not None or observe is not None))
                candidate=chosen_candidate(batches,j) if prior and collect else None
                if order and ctx is None:ctx=model.board_context(view)
                if order:
                    priorities=model.order_priority(ctx,move,len(view['hand']))
                    layout,order_lp=choose_order(priorities,order,training,rng,log_prob=track_actor)
                    permutation=layout
                    if order_lp is not None:logp=order_lp if logp is None else logp+order_lp
                    if prior and layout:
                        alternative=model.reordered_context(ctx,layout)
                        after=model.order_candidate(alternative,move)
                        candidate=model.order_candidate(ctx,move) if candidate is None else candidate
                        accept,lp=model.decide_order(ctx,alternative,move,layout,training,rng,before=candidate,after=after)
                        if lp is not None:logp=lp if logp is None else logp+lp
                        if not accept:layout=()
            proposed=move
            try:move,order_info=submit_ordered(game,move,layout)
            except IllegalActionError:
                # Only an actually submitted control may be refused. Never ask the
                # engine to reveal which hypothetical actions work or what they'd score.
                if available is None:available=list(range(len(choices)))
                del available[j];rejected+=1;continue
            break
        else:raise RuntimeError('所有公开候选均被拒绝：'+view['state'])
        n=project(game.player_view(key));method,args=move.trace();args.update(order_info);reward=bill(view,method,n)
        baseline=0.
        if prior and (learning is not None or observe is not None):
            if proposed.op in ('PlayHand','Discard') or learning is not None:
                if ctx is None:
                    with torch.no_grad():ctx=model.board_context(view)
                ordered='hand_order' in order_info
                settled(model,alternative if ordered else ctx,proposed,view['round']['chips'],n,args,learning,
                        candidate=after if ordered else candidate,replay=observe is not None)
                if learning is not None:baseline=learning.record(ctx,reward)
            if observe is not None and local_gate is not None:args.update(explain_choice(raw,local_gate,bags,j))
        entropy=None
        if track_actor and entropy_coef:
            with torch.enable_grad():entropy=choice_entropy(raw,local_gate,bags)
        if sampled is not None:
            rewards.append(reward)
            if slot<sample_steps:
                frame=_Credit(step-1,view,choices,available,j,baseline,order,permutation,accept,lazy_split)
                if slot==len(sampled):sampled.append(frame)
                else:sampled[slot]=frame
        elif training:
            if gamma!=1. and elig:torch._foreach_mul_(elig,gamma)
            if logp is not None:
                grads=torch.autograd.grad(logp,actor_params,allow_unused=split,retain_graph=entropy is not None)
                pairs=[(i,g) for i,g in enumerate(grads) if g is not None]
                if pairs:
                    indices,nonzero=zip(*pairs)
                    torch._foreach_add_([elig[i] for i in indices],nonzero)
                    if baseline:torch._foreach_add_([actor_updates[i] for i in indices],nonzero,alpha=-baseline)
            if reward and elig:torch._foreach_add_(actor_updates,elig,alpha=reward)
            if entropy is not None:_add_grads(actor_params,actor_updates,entropy,allow_unused=True,alpha=entropy_coef)
        if observe is not None:observe(view,method,args,n,reward)
        ante=max(ante,min(8,n['ante_num']));win=true_win(view,method,n)
        if win or n['state']=='GAME_OVER':
            if sampled is not None:
                returns=_discounted_returns(rewards,gamma)
                sampled.sort(key=lambda frame:frame.step)
                _replay_credit(model,sampled,returns,actor_params,actor_updates,step=step,
                               epsilon=epsilon,entropy_coef=entropy_coef,kind=kind)
                if learning is not None:_finish_prior(learning,updates,returns,[f.step for f in sampled])
            elif learning is not None:
                if gamma==1.:learning.finish(updates)
                else:_finish_prior(learning,updates,_discounted_returns(learning.rewards,gamma))
            return dict(win=int(win),ante=ante,steps=step,reject=rejected),updates
        items=[{'source_zone':z,'slot':i,**view[z][i]} for z,i in move.targets]
        history.append((dict(op=move.op,ante_num=view['ante_num'],round_num=view['round_num']),items))
        n['history']=list(history);swaps=swaps+1 if move.op.startswith('Swap') else 0;view=n
    raise EpisodeStepLimit(f'超过单局安全步数（{step_cap}），未记为失败或写入梯度')


def apply_update(model,updates,rate):
    # Episodic REINFORCE (plus optional entropy and model-specific local targets).
    params=list(model.parameters())
    if not params or not updates:return
    if len(params)!=len(updates):raise ValueError('参数与更新数量不匹配')
    groups=[(params,updates,rate)]
    if getattr(model,'head_kind',None)==PRIOR_HEAD:
        # Local targets are in different units from episode return. A single
        # outlier chip label must not clip the actor's update or vice versa.
        from prior_feedback import local_modules
        index={id(p):i for i,p in enumerate(params)};local=set();groups=[]
        for module in local_modules(model):
            ps=list(module.parameters());ix=[index[id(p)] for p in ps];local.update(ix)
            groups.append((ps,[updates[i] for i in ix],.02))
        actor=[i for i in range(len(params)) if i not in local]
        groups.append(([params[i] for i in actor],[updates[i] for i in actor],rate))
    steps=[]
    for _,grads,lr in groups:
        total=torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
        if not torch.isfinite(total):raise RuntimeError('非有限梯度范数，拒绝更新参数')
        steps.append(lr*min(1.,1./(total.item()+1e-6)))
    with torch.no_grad():
        for (ps,grads,_),step in zip(groups,steps):torch._foreach_add_(ps,grads,alpha=step)
