"""Training-only public-card score labels for the first small blind."""
DEFAULT_SAMPLES = 4096
MAX_SAMPLES = 100000
RANK = {str(i):i for i in range(2,11)} | {'Jack':11,'Queen':12,'King':13,'Ace':14}
SUITS = {'Hearts','Diamonds','Spades','Clubs'}


def eligible(v):
    return (v['state']=='SELECTING_HAND' and v['ante_num']==1 and v['deck']!='b_plasma'
            and not v['jokers'] and v['blinds']['Small']['status']=='CURRENT'
            and bool(v['hand']) and all(not c.get('hidden') and c.get('key')=='c_base'
            and c.get('rank') in RANK and c.get('suit') in SUITS and not c.get('edition')
            and not c.get('seal') and not c.get('debuff') and not c.get('perma_bonus') for c in v['hand']))


def _eval_selected(ranks,suits,nom,levels,ix):
    k=len(ix)
    if k==1:
        lv=levels['High Card'];return (lv['chips']+nom[ix[0]])*lv['mult']
    if k==2:
        i0,i1=ix[0],ix[1];r0,r1=ranks[i0],ranks[i1]
        if r0==r1:lv=levels['Pair'];return (lv['chips']+nom[i0]+nom[i1])*lv['mult']
        lv=levels['High Card'];return (lv['chips']+(nom[i0] if r0>r1 else nom[i1]))*lv['mult']
    if k==3:
        i0,i1,i2=ix[0],ix[1],ix[2];r0,r1,r2=ranks[i0],ranks[i1],ranks[i2]
        if r0==r1==r2:lv=levels['Three of a Kind'];return (lv['chips']+nom[i0]+nom[i1]+nom[i2])*lv['mult']
        if r0==r1:lv=levels['Pair'];return (lv['chips']+nom[i0]+nom[i1])*lv['mult']
        if r0==r2:lv=levels['Pair'];return (lv['chips']+nom[i0]+nom[i2])*lv['mult']
        if r1==r2:lv=levels['Pair'];return (lv['chips']+nom[i1]+nom[i2])*lv['mult']
        lv=levels['High Card']
        mx=nom[i0] if (r0>r1 and r0>r2) else (nom[i1] if r1>r2 else nom[i2])
        return (lv['chips']+mx)*lv['mult']
    if k==4:
        i0,i1,i2,i3=ix[0],ix[1],ix[2],ix[3]
        (a0,n0),(a1,n1),(a2,n2),(a3,n3)=sorted(((ranks[i0],nom[i0]),(ranks[i1],nom[i1]),(ranks[i2],nom[i2]),(ranks[i3],nom[i3])))
        if a0==a3:lv=levels['Four of a Kind'];return (lv['chips']+n0+n1+n2+n3)*lv['mult']
        if a0==a2:lv=levels['Three of a Kind'];return (lv['chips']+n0+n1+n2)*lv['mult']
        if a1==a3:lv=levels['Three of a Kind'];return (lv['chips']+n1+n2+n3)*lv['mult']
        if a0==a1 and a2==a3:lv=levels['Two Pair'];return (lv['chips']+n0+n1+n2+n3)*lv['mult']
        if a0==a1:lv=levels['Pair'];return (lv['chips']+n0+n1)*lv['mult']
        if a1==a2:lv=levels['Pair'];return (lv['chips']+n1+n2)*lv['mult']
        if a2==a3:lv=levels['Pair'];return (lv['chips']+n2+n3)*lv['mult']
        lv=levels['High Card'];return (lv['chips']+n3)*lv['mult']
    i0,i1,i2,i3,i4=ix[0],ix[1],ix[2],ix[3],ix[4]
    s0=suits[i0];flush=suits[i1]==s0 and suits[i2]==s0 and suits[i3]==s0 and suits[i4]==s0
    (a0,n0),(a1,n1),(a2,n2),(a3,n3),(a4,n4)=sorted(((ranks[i0],nom[i0]),(ranks[i1],nom[i1]),(ranks[i2],nom[i2]),(ranks[i3],nom[i3]),(ranks[i4],nom[i4])))
    straight=(a0<a1<a2<a3<a4) and ((a4-a0==4) or (a4==14 and a3==5))
    if straight and flush:lv=levels['Straight Flush'];return (lv['chips']+n0+n1+n2+n3+n4)*lv['mult']
    if a0==a3:lv=levels['Four of a Kind'];return (lv['chips']+n0+n1+n2+n3)*lv['mult']
    if a1==a4:lv=levels['Four of a Kind'];return (lv['chips']+n1+n2+n3+n4)*lv['mult']
    if (a0==a2 and a3==a4) or (a0==a1 and a2==a4):lv=levels['Full House'];return (lv['chips']+n0+n1+n2+n3+n4)*lv['mult']
    if flush:lv=levels['Flush'];return (lv['chips']+n0+n1+n2+n3+n4)*lv['mult']
    if straight:lv=levels['Straight'];return (lv['chips']+n0+n1+n2+n3+n4)*lv['mult']
    if a0==a2:lv=levels['Three of a Kind'];return (lv['chips']+n0+n1+n2)*lv['mult']
    if a1==a3:lv=levels['Three of a Kind'];return (lv['chips']+n1+n2+n3)*lv['mult']
    if a2==a4:lv=levels['Three of a Kind'];return (lv['chips']+n2+n3+n4)*lv['mult']
    if a0==a1 and a2==a3:lv=levels['Two Pair'];return (lv['chips']+n0+n1+n2+n3)*lv['mult']
    if a0==a1 and a3==a4:lv=levels['Two Pair'];return (lv['chips']+n0+n1+n3+n4)*lv['mult']
    if a1==a2 and a3==a4:lv=levels['Two Pair'];return (lv['chips']+n1+n2+n3+n4)*lv['mult']
    if a0==a1:lv=levels['Pair'];return (lv['chips']+n0+n1)*lv['mult']
    if a1==a2:lv=levels['Pair'];return (lv['chips']+n1+n2)*lv['mult']
    if a2==a3:lv=levels['Pair'];return (lv['chips']+n2+n3)*lv['mult']
    if a3==a4:lv=levels['Pair'];return (lv['chips']+n3+n4)*lv['mult']
    lv=levels['High Card'];return (lv['chips']+n4)*lv['mult']


def basic_score(hand,levels,ix):
    """Only valid inside eligible(). No score prediction by trial plays or deck access."""
    ranks=[RANK[c['rank']] for c in hand]
    suits=[c['suit'] for c in hand]
    nom=[11 if r==14 else (r if r<10 else 10) for r in ranks]
    return _eval_selected(ranks,suits,nom,levels,tuple(ix))


def play_scores(v,actions):
    """Map play indices to immediate chips, without ranking equally scoring kickers."""
    if not eligible(v):return None
    # Don't guess secret hands not in the visible level panel (not normally
    # possible before editing the starting deck, except with the Erratic deck).
    hand=v['hand'];ranks=[RANK[c['rank']] for c in hand];suits=[c['suit'] for c in hand]
    seen=set();rcount=[0]*15
    for r,s in zip(ranks,suits):
        pair=(r,s)
        if pair in seen:return None
        seen.add(pair);rcount[r]+=1
        if rcount[r]>=5:return None
    nom=[11 if r==14 else (r if r<10 else 10) for r in ranks]
    levels=v['hands'];result={}
    for i,a in enumerate(actions):
        if a.op=='PlayHand':
            t=a.targets;k=len(t)
            ix=(t[0][1],) if k==1 else (t[0][1],t[1][1]) if k==2 else (t[0][1],t[1][1],t[2][1]) if k==3 else (t[0][1],t[1][1],t[2][1],t[3][1]) if k==4 else (t[0][1],t[1][1],t[2][1],t[3][1],t[4][1])
            result[i]=_eval_selected(ranks,suits,nom,levels,ix)
    return result or None
