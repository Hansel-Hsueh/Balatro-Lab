"""Read-only inspector: pass synthetic visible states through the real ranker."""
from agent import candidates, visible, options_hand, HANDS


def example(scene):
    if scene not in ('hand','pressure','shop','blind'):raise ValueError('未知示例')
    target=8000 if scene=='pressure' else 300
    raw=dict(state={'shop':'SHOP','blind':'BLIND_SELECT'}.get(scene,'SELECTING_HAND'),money=7,ante_num=1,round=dict(chips=0,hands_left=4,discards_left=3,reroll_cost=5),blinds={'small':dict(type='SMALL',status='SELECT' if scene=='blind' else 'CURRENT',score=target,tag_name='Investment Tag')},jokers={'limit':5},consumables={'limit':2})
    hand=['AS','KS','9S','6S','KH','KD','4C','7H'];glyph=dict(S='♠',H='♥',D='♦',C='♣');cards=[glyph[c[1]]+c[0] for c in hand]
    raw['hand']={'cards':[dict(value=dict(rank=c[0],suit=c[1])) for c in hand]}
    raw['shop']={'cards':[dict(key='j_blue_joker',set='JOKER',cost={'buy':5}),dict(key='c_mercury',set='PLANET',cost={'buy':3})]}
    v=visible(raw);actions,_,bias=candidates(v);plays={ix:(score,HANDS[t]) for score,t,ix in options_hand(v)[0]};rows=[]
    for (method,args),val in zip(actions,bias):
        ix=tuple(args.get('cards',[]));label={'play':'出牌','discard':'弃牌','buy':'购买','next_round':'离开商店','reroll':'刷新商店','select':'进入盲注','skip':'跳过盲注'}[method];detail='';est=None
        if ix:detail=' '.join(cards[i] for i in ix)
        if method=='play':est,kind=plays[ix];detail+=' · '+kind
        if method=='buy':detail=['蓝色小丑 · $5','水星 · $3'][args['card']]
        rows.append(dict(label=label,detail=detail,score=float(val),estimate=est,indices=list(ix)))
    return dict(cards=cards if scene in ('hand','pressure') else [],rows=sorted(rows,key=lambda r:-r['score']),context={'hand':'小盲注 · 目标 300 · 4 次出牌 / 3 次弃牌','pressure':'同一手牌 · 目标提高到 8,000 · 4 次出牌 / 3 次弃牌','shop':'现金 $7 · 空小丑栏 · 刷新 $5','blind':'小盲注 · 跳过可得投资标签'}[scene],note={'shop':'早期优先补小丑，筹码类有加分；价格和购买后现金不足 $5 会扣分。','blind':'进入盲注的基础偏好是 2.3；投资标签虽在可跳过列表中，偏好只有 0.5。'}.get(scene,'每种可达牌型只提名一种出法。能覆盖剩余目标的出牌有加分；差距很大时，弃牌会因保留同花或对子潜力而上升。当前估分沿用等离子公式，不是普通牌组的引擎实得分。'))
