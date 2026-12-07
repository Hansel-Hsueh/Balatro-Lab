"""A decision loop with a one-way public observation boundary (no live save access)."""
from collections import deque
import secrets
import torch
from jackdaw.core import Game, IllegalActionError
from outcome import true_win
from player_actions import moves, behavior_choices
from player_attention import PRIOR_HEAD, SPLIT_HEAD, ORDERED_HEAD, LEGACY_HEAD, BC_HEAD
from player_choice import choose, families, explain_choice
from player_order import order_groups, choose_order, submit_ordered
from player_observation import project


def episode(model,seed,rng,*,back,stake,bill,training=False,observe=None):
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
    elig=[torch.zeros_like(p) for p in actor_params]
    zones=('jokers',) if split else ('hand','jokers')
    opts={'legacy_hand_swap':True} if kind in (ORDERED_HEAD,LEGACY_HEAD) else {}
    swaps=0;rejected=0;ante=1;model.train(training)
    for step in range(1,1201):
        # Split models only have standalone joker reorders. Hand permutations
        # terminate inside a committed plan; they do not advance policy time.
        limit=sum(len(view[z])*(len(view[z])-1)//2 for z in zones)
        choices=behavior_choices(view) if clone else moves(view,allow_swap=swaps<limit,**opts)
        if not choices:raise RuntimeError('当前决策没有动作：'+view['state'])
        ctx=gate=groups=None;batches=[]
        with torch.set_grad_enabled(training):
            if split and len(choices)>1:
                ctx=model.board_context(view)
                kw={'batches':batches} if prior else {}
                logits,gate,groups=model.decision_scores(ctx,choices,view['state']=='SELECTING_HAND',**kw)
            else:logits=model(view,choices) if len(choices)>1 else None
        available=None
        while available is None or available:
            with torch.set_grad_enabled(training):
                local_gate=gate
                if (prior or clone) and available is not None:
                    batches=[]
                    kw={'batches':batches} if prior else {}
                    raw,local_gate,bags=model.decision_scores(ctx,[choices[i] for i in available],view['state']=='SELECTING_HAND',**kw)
                else:
                    raw=logits if available is None else logits[available]
                    bags=groups if available is None or gate is None else families([choices[i] for i in available])
                family_logits=[b.logits for b in batches] if prior and local_gate is not None else None
                j,logp=choose(raw,local_gate,bags,training,rng,family_logits=family_logits)
                move=choices[j if available is None else available[j]]
                layout=();alternative=after=None
                order=order_groups(view,move,verified_neutral=prior) if split and not clone else ()
                collect=order or (move.op in ('PlayHand','Discard') and (learning is not None or observe is not None))
                candidate=chosen_candidate(batches,j) if prior and collect else None
                if order and ctx is None:ctx=model.board_context(view)
                if order:
                    priorities=model.order_priority(ctx,move,len(view['hand']))
                    layout,order_lp=choose_order(priorities,order,training,rng)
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
        if training:
            if logp is not None:
                grads=torch.autograd.grad(logp,actor_params,allow_unused=split)
                pairs=[(i,g) for i,g in enumerate(grads) if g is not None]
                if pairs:
                    indices,nonzero=zip(*pairs)
                    torch._foreach_add_([elig[i] for i in indices],nonzero)
                    if baseline:torch._foreach_add_([actor_updates[i] for i in indices],nonzero,alpha=-baseline)
            if reward:torch._foreach_add_(actor_updates,elig,alpha=reward)
        if observe is not None:observe(view,method,args,n,reward)
        ante=max(ante,min(8,n['ante_num']));win=true_win(view,method,n)
        if win or n['state']=='GAME_OVER':
            if learning is not None:learning.finish(updates)
            return dict(win=int(win),ante=ante,steps=step,reject=rejected),updates
        items=[{'source_zone':z,'slot':i,**view[z][i]} for z,i in move.targets]
        history.append((dict(op=move.op,ante_num=view['ante_num'],round_num=view['round_num']),items))
        n['history']=list(history);swaps=swaps+1 if move.op.startswith('Swap') else 0;view=n
    raise RuntimeError('超过单局安全步数，未记为失败或写入梯度')


def apply_update(model,updates,rate):
    # Episodic, undiscounted REINFORCE: sum_t r_t sum_{i<=t} grad log pi_i.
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
