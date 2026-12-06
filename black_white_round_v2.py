"""Tactical override in a projected public hand; never inspect the actual next draw."""
from black_white_teacher import masks, round_move as fallback
from native_hand_preview import arguments,visible_scores,R
from native_market_preview import front
from balatro_blue_draw import choose_draw
from balatro_candidate_preview import policy_candidates
from collections import defaultdict
import random
from balatro_round_preview import choose_tactic

def draw_trials(args,pool,pm,dm,hand,needed,now,left,ds):
    """Paired redraws from the unordered catalog. Compare affordable draws to the current play.
    The same hypothetical draw is used for every candidate (not sampled from the game)."""
    suits=defaultdict(list);ranks=defaultdict(list);faces=args[4];full=(1<<len(hand))-1;valid=set(dm)
    for i,c in enumerate(hand):
        if c.get('debuff'):continue
        if c.get('rank') in R:ranks[R.index(c['rank'])+2].append(i);suits[c.get('suit')].append(i)
    keeps=[set(ix) for ix in suits.values() if 2<=len(ix)<=4];gs=sorted(ranks.values(),key=len,reverse=True)
    keeps.extend(set(x) for x in gs[:3]);keeps.extend([set(sum(gs[:2],[])),set()]);
    for a in range(1,11):
        ix=[ranks[x if x>1 else 14][0] for x in range(a,a+5) if ranks.get(x if x>1 else 14)]
        if len(ix)>=3:keeps.append(set(ix))
    # Supplement with the best current scoring core; never discard a valuable held seal by tiebreak.
    preserve=sorted(range(len(hand)),key=lambda i:(hand[i].get('seal')=='Blue' or hand[i].get('key')=='m_steel',not hand[i].get('debuff'),faces[i][1]))
    options=set()
    for keep in keeps:
        m=sum(1<<i for i in [i for i in preserve if i not in keep][:5])
        if m in valid and m.bit_count()<=len(pool):options.add(m)
    if not options:return None
    rng=random.Random(41839+left*31+ds);draws=[rng.sample(pool,min(5,len(pool))) for _ in range(6)];vals=[]
    for m in sorted(options):
        k=m.bit_count();remain=[c for i,c in enumerate(faces) if not(m>>i&1)];nums=list(args[3]);nums[7]-=1;nums[9]+=1;nums[11]-=k
        res=[]
        for draw in draws:
            # front() has [suit,rank,enh,edition,seal,bonus]; played-ante flag unknown.
            extra=[[s,r,e,ed,se,False,bon,False,False] for s,r,e,ed,se,bon in draw[:k]]
            top=policy_candidates(*args[:3],nums,remain+extra,*args[5:],1)
            res.append(min(needed,top[0][1]) if top else 0)
        vals.append((sum(res)/len(res),m))
    val,m=max(vals)
    if val>min(needed,now)*(1.07+.06*(ds==1)) or left==1 and now<needed:return m
    return None

def select(v,choices):
    r=v['round'];b=v['board'];hand=v['hand'];bl=next(x for x in v['blinds'].values() if x['status']=='CURRENT');needed=max(1,bl['score']-r['chips']);left=r['hands_left'];ds=r['discards_left'];ks=set()
    js=[]
    for c in v['jokers']:
        j=dict(c);ks.add(c.get('key'))
        for src,dst in [('chips','bonus'),('target_rank','rank'),('target_suit','suit')]:
            if src in c:j[dst]=c[src]
        js.append(j)
    w=dict(deck=v['deck'],stake=v['stake'],ante=v['ante_num'],round=v['round_num'],current=bl['key'],blind=bl['score'],chips=r['chips'],levels=v['hands'],hand=hand,jokers=js,money=v['money'],hands=left,discards=ds,base_hands=left+r['hands_played'],base_discards=ds+r['discards_used'],hand_limit=b['hand_size'],joker_limit=b['joker_slots'],draw_n=b['deck_size'],total_n=sum(c['count'] for c in v['catalog']),disabled=v['current'].get('disabled'),skips=b['skips'],pchance=b['probabilities_normal'],hands_played=r['hands_played'],discards_used=r['discards_used'],tarot_usage=sum(n for k,n in v['usage'].items() if k.startswith('c_') and k not in PLANETS),played_hands={k:h['played_this_round'] for k,h in v['hands'].items()})
    args=arguments(w)
    if not args:return fallback(v,choices)
    pp=tuple(a for a in choices if a.op=='PlayHand');pm=masks(pp);dd=tuple(a for a in choices if a.op=='Discard');dm=masks(dd);rows=visible_scores(w,list(pm),4)
    if not rows:return fallback(v,choices)
    def utility(row):
        m,s,lo,hi,ch=row
        # Once enough, preserve blue seals and engineer a useful scaling hand instead of maximizing wasted overscore.
        save=sum((2.4*(c.get('seal')=='Blue')+1.1*(c.get('key')=='m_gold')+.24*(c.get('key')=='m_glass')) for i,c in enumerate(hand) if not m>>i&1) if lo>=needed else 0
        grow=(.35 if 'j_square' in ks and m.bit_count()==4 else 0)
        return (lo>=needed,save+grow if lo>=needed else ch,.8*min(s,2*needed)+.2*lo,m.bit_count())
    m,s,lo,hi,ch=max(rows,key=utility);play=pp[pm.index(m)]
    if lo>=needed and dm and left>=2 and w['draw_n']>=5 and not ks.intersection({'j_banner','j_green_joker','j_ramen','j_blackboard','j_raised_fist'}) and bl['key'] not in ('bl_hook','bl_fish','bl_serpent'):
        eligible=[row for row in rows if row[2]>=needed*1.16];protected=min(eligible,key=lambda row:row[0].bit_count())[0] if eligible else None
        if protected is not None:
            mail={j.get('rank') for j in js if j.get('key')=='j_mail'};burnt='j_burnt' in ks and r['discards_used']==0
            blue=any(c.get('seal')=='Blue' and c.get('remaining',0)>0 for c in v['catalog']) and len(v['consumables'])<b['consumable_slots']
            benefit=[5*(c.get('seal')=='Purple')+3*(c.get('rank') in mail)+.55*blue+.85*burnt-6*(c.get('seal')=='Blue' or c.get('key') in ('m_gold','m_steel')) for c in hand]
            opts=[(sum(benefit[i] for i in range(len(hand)) if d>>i&1),idx) for idx,d in enumerate(dm) if not(d&protected)]
            if opts and max(opts)[0]>1:return dd[max(opts)[1]]
    if lo>=needed or not dm:return play
    pool=sorted(front(c) for c in v['catalog'] for _ in range(c.get('remaining',0)))
    if len(pool)!=w['draw_n'] or not pool:return fallback(v,choices)
    if v['ante_num']<=2 and v['current'].get('key') in ('bl_small','bl_big') and left*s<1.5*needed:
        better=draw_trials(args,pool,pm,dm,hand,needed,s,left,ds)
        if better is not None:return dd[dm.index(better)]
    start=(False,m)
    if left==1 and hi<needed and v['ante_num']>=3:
        start=choose_draw(*args,pool,start,list(pm),list(dm),3)
    swap,m=choose_tactic(*args,pool,start,list(pm),list(dm),6,16)
    if not swap and left==1 and ds and hi<needed:
        # A certainly losing last play cannot be preferable to a redraw; preserve the most promising core.
        if start[0]:swap,m=start
        else:
            suit={};rank={}
            for i,c in enumerate(hand):
                if not c.get('debuff'):
                    suit.setdefault(c.get('suit'),[]).append(i);rank.setdefault(c.get('rank'),[]).append(i)
            keep=max(([len(ids)+min(1,v['hands'].get('Flush',{}).get('level',1)*.09),ids] for ids in suit.values() if 0<len(ids)<5),default=[0,[]]);pairs=sorted((ids for ids in rank.values() if len(ids)>=2),key=len,reverse=True);ids=sum(pairs[:2],[])[:4];keep=max(keep,[len(ids)+.22,ids]);protect=set(keep[1]);m=max(dm,key=lambda z:sum((1-.45*(c.get('key')=='m_steel')-3*(i in protect)) for i,c in enumerate(hand) if z>>i&1));swap=True
    return dd[dm.index(m)] if swap else pp[pm.index(m)]

PLANETS=set('c_pluto c_mercury c_uranus c_venus c_saturn c_jupiter c_earth c_mars c_neptune c_planet_x c_ceres c_eris'.split())
