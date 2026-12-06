"""Bounded observation-only traces. Never feed these back to the policy."""
from collections import deque

KEEP_TRAIN=8
KEEP_VALID=8
KEEP_STEPS=96
BLOCK=100


def append_point(rows,point):
    """Retain full time coverage; keep the newest 128 points at native resolution."""
    rows.append(point)
    if len(rows)<=256:return rows
    compact=[]
    for a,b in zip(rows[:128:2],rows[1:128:2]):
        if a.get('stage',0)!=b.get('stage',0):
            compact.extend((a,b));continue
        train='end' in a
        na=a['end']-a['start']+1 if train else a['n']
        nb=b['end']-b['start']+1 if train else b['n']
        r=dict(stage=a.get('stage',0),start=a.get('start',a.get('games')))
        if train:r['end']=b['end']
        else:r.update(games=b['games'],n=na+nb,wins=a['wins']+b['wins'],runs=a.get('runs',1)+b.get('runs',1))
        for k in ('reward','ante'):
            if k in a and k in b:r[k]=(a[k]*na+b[k]*nb)/(na+nb)
        compact.append(r)
    return (compact+rows[128:])[-256:]


def _mean(cp,b):
    cp['blocks']=append_point(cp.get('blocks',[]),dict(stage=cp.get('stage',0),start=b['start'],
        end=b['start']+b['n']-1,reward=b['reward']/b['n'],ante=b['ante']/b['n']))

def upgrade_blocks(cp):
    if cp.get('block_size')==BLOCK:return
    blocks=[]
    for row in cp.get('blocks',[]):
        last=blocks[-1] if blocks else None
        # Exact 50+50 migration only. Keep unsplittable compressed points.
        if (last and last['end']-last['start']==49 and row['end']-row['start']==49
                and last['end']+1==row['start'] and last.get('stage',0)==row.get('stage',0)):
            blocks[-1]=dict(last,end=row['end'],reward=(last['reward']+row['reward'])/2,
                            ante=(last['ante']+row['ante'])/2)
        else:blocks.append(row)
    if 'blocks' in cp:cp['blocks']=blocks
    b=cp.get('pending')
    last=blocks[-1] if blocks else None
    next_game=b['start'] if b else cp.get('games',last['end'] if last else 0)+1
    if (last and last['end']-last['start']==49 and last['end']+1==next_game
            and last.get('stage',0)==cp.get('stage',0) and (not b or b['n']<50)):
        blocks.pop()
        b=dict(start=last['start'],n=50+(b['n'] if b else 0),
               reward=50*last['reward']+(b['reward'] if b else 0.),
               ante=50*last['ante']+(b['ante'] if b else 0.))
        cp['pending']=b
    if b and b['n']>=BLOCK:
        _mean(cp,b);cp['pending']=None
    cp['block_size']=BLOCK

def append_block(cp,game,reward,ante):
    upgrade_blocks(cp)
    b=cp.get('pending') or dict(start=game,n=0,reward=0.,ante=0.)
    if b['start']+b['n']!=game:raise ValueError('训练轨迹局号不连续')
    b['n']+=1;b['reward']+=reward;b['ante']+=ante
    if b['n']==BLOCK:_mean(cp,b);b=None
    cp['pending']=b


class Tape:
    def __init__(self):self.frames=deque(maxlen=KEEP_STEPS);self.steps=0;self.last_input=None
    def __call__(self,v,method,args,n,reward):
        self.steps+=1;self.last_input=v  # pre-action view, bounded to one per kept episode
        cards=[]
        for i in args.get('cards',[]):
            if 0<=i<len(v['hand']):
                c=v['hand'][i];s=c.get('suit','');r=c.get('rank','?')
                face={'Spades':'♠','Hearts':'♥','Diamonds':'♦','Clubs':'♣','S':'♠','H':'♥','D':'♦','C':'♣'}.get(s,s)+{'Ace':'A','King':'K','Queen':'Q','Jack':'J'}.get(r,r)
                cards.append('暗牌' if c['hidden'] else '石头牌' if c.get('key')=='m_stone' else face)
        blind=next((b for b in v['blinds'].values() if b.get('status')=='CURRENT'),{})
        self.frames.append(dict(step=self.steps,ante=v['ante_num'],round=v['round_num'],method=method,args=args,cards=cards,blind=blind.get('type'),target=blind.get('score'),money=n['money'],chips=n['round']['chips'],gain=max(0,n['round']['chips']-v['round']['chips']) if method=='play' else 0,reward=reward,state=n['state']))
    def record(self,summary):
        from player_observation import tokens
        rows=tokens(self.last_input) if self.last_input and 'schema' in self.last_input else []
        return dict(**summary,steps=self.steps,tape=list(self.frames),last_input=rows)
