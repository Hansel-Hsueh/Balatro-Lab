"""Estimate hand scores using only information already visible in a vanilla native view.
This is a look at legal cards (not a peek at future draws). Random triggers are expected values."""
from collections import Counter
from itertools import combinations
import math
R='2 3 4 5 6 7 8 9 10 Jack Queen King Ace'.split()
def _rank(c):
 try:return R.index(str(c.get('rank')))+2
 except ValueError:return 0
def score(v,mask):
 hand=v.get('hand') or [];cs=[(i,c) for i,c in enumerate(hand) if mask>>i&1];jks=v.get('jokers') or [];js=[j.get('key','') if not j.get('debuff') and not j.get('hidden') else '' for j in jks]
 # Unknown cards cannot reveal their rank or suit through the estimate.
 rr=[_rank(c) for i,c in cs];r=Counter(k for k in rr if k);wild=sum(c.get('key')=='m_wild' and not c.get('debuff') for _,c in cs)
 def suit(c):
  s=c.get('suit')
  if 'j_smeared' in js and s:s='black' if s in ('Spades','Clubs') else 'red'
  return s
 su=Counter(suit(c) for _,c in cs if suit(c) and c.get('key')!='m_wild');need=4 if 'j_four_fingers' in js else 5
 flush=(max(su.values(),default=0)+wild>=need)
 sr=sorted(set(r)|({1} if 14 in r else set()));q=0;last=-10;st=set();run=[]
 for n in sr:
  if n-last<=(2 if 'j_shortcut' in js else 1):run.append(n)
  else:run=[n]
  last=n
  if len(run)>=need:st=set(14 if k==1 else k for k in run[-need:])
 straight=bool(st);groups=sorted(((ct,k) for k,ct in r.items()),reverse=True);(n1,r1),(n2,r2)=(groups+[(0,0)]*2)[:2];pair=n1>=2;two=n2>=2;three=n1>=3;four=n1>=4;full=three and two
 if n1>=5:typ='Flush Five' if flush else 'Five of a Kind';core={r1}
 elif full and flush:typ='Flush House';core={r1,r2}
 elif straight and flush:typ='Straight Flush';core=st
 elif four:typ='Four of a Kind';core={r1}
 elif full:typ='Full House';core={r1,r2}
 elif flush:typ='Flush';core=set(r)
 elif straight:typ='Straight';core=st
 elif three:typ='Three of a Kind';core={r1}
 elif two:typ='Two Pair';core={r1,r2}
 elif pair:typ='Pair';core={r1}
 else:typ='High Card';core={max(r,default=0)}
 levels=v.get('levels',{});base=levels.get(typ)
 if not base:base={'chips':{'Flush Five':160,'Flush House':140,'Five of a Kind':120}.get(typ,5),'mult':{'Flush Five':16,'Flush House':14,'Five of a Kind':12}.get(typ,1)}
 chips=float(base['chips']);mult=float(base['mult']);blind=None if v.get('disabled') else v.get('current');played=v.get('played_hands',{});held=[c for i,c in enumerate(hand) if not mask>>i&1];prior=[k for k,n in (played.items() if isinstance(played,dict) else []) if n]
 if blind=='bl_psychic' and len(cs)<5 or blind=='bl_eye' and typ in prior or blind=='bl_mouth' and prior and typ not in prior:return 0.,typ
 if blind=='bl_flint':chips=math.floor(chips/2+.5);mult=max(1,math.floor(mult/2+.5))
 if not isinstance(jks,list):jks=[]
 def effect(k,j,stack=0):
  if stack>1:return '',{}
  if k=='j_blueprint':
   try:ix=jks.index(j)+1;return effect(js[ix],jks[ix],stack+1)
   except (ValueError,IndexError):return '',{}
  if k=='j_brainstorm' and len(js):return effect(js[0],jks[0],stack+1)
  return k,j
 effects=[effect(k,j) for k,j in zip(js,jks)]
 cash=v['money'];dis=v['discards'];hands=v['hands'];prob=v.get('pchance',1);cnum=0
 for idx,c in cs:
  k=c.get('key');rank=_rank(c)
  if rank not in core and k!='m_stone' and 'j_splash' not in js:continue
  if c.get('debuff'):continue
  face=rank in (11,12,13) or 'j_pareidolia' in js
  retrig=1+int(c.get('seal')=='Red')
  for key,j in effects:
   if key=='j_hanging_chad' and cnum==0:retrig+=2
   if key=='j_dusk' and hands==1 or key=='j_hack' and 2<=rank<=5 or key=='j_sock_and_buskin' and face or key=='j_selzer':retrig+=1
  for _ in range(retrig):
   chip=(11 if rank==14 else min(rank,10)) if rank else (0 if k=='m_stone' else 6)
   chips+=chip+c.get('perma_bonus',0)+({'m_bonus':30,'m_stone':50}.get(k,0));mult+=({'m_mult':4,'m_lucky':4*prob}.get(k,0))
   if k=='m_glass':mult*=2
   ed=c.get('edition');chips+=50*(ed=='foil');mult+=10*(ed=='holo');mult*=1.5 if ed=='polychrome' else 1.
   for key,j in effects:
    if key=='j_scary_face' and face:chips+=30
    if key=='j_arrowhead' and (c.get('suit')=='Spades' or k=='m_wild'):chips+=50
    if key=='j_odd_todd' and rank in (3,5,7,9,14):chips+=31
    if key=='j_even_steven' and rank in (2,4,6,8,10):mult+=4
    if key=='j_fibonacci' and rank in (2,3,5,8,14):mult+=8
    if key=='j_scholar' and rank==14:chips+=20;mult+=4
    if key=='j_smiley' and face:mult+=5
    if key=='j_photograph' and face and not any((_rank(x) in (11,12,13) or 'j_pareidolia' in js) and (_rank(x) in core or 'j_splash'in js) for p,x in cs if p<idx):mult*=2
    if key=='j_triboulet' and rank in (12,13):mult*=2
    if key=='j_walkie_talkie' and rank in (4,10):chips+=10;mult+=4
    if key=='j_bloodstone' and (c.get('suit')=='Hearts' or k=='m_wild'):mult*=1+.25*prob
    if key=='j_onyx_agate' and (c.get('suit')=='Clubs' or k=='m_wild'):mult+=7
    if (key,c.get('suit')) in (('j_greedy_joker','Diamonds'),('j_lusty_joker','Hearts'),('j_wrathful_joker','Spades'),('j_gluttenous_joker','Clubs')):mult+=3
  cnum+=1
 for c in held:
  if c.get('debuff'):continue
  for _ in range(1+js.count('j_mime')+int(c.get('seal')=='Red')):
   if c.get('key')=='m_steel':mult*=1.5
   for key,j in effects:
    if key=='j_baron' and _rank(c)==13:mult*=1.5
    if key=='j_shoot_the_moon' and _rank(c)==12:mult+=13
 for (key,j),original in zip(effects,jks):
  ed=original.get('edition');chips+=50*(ed=='foil');mult+=10*(ed=='holo')
  if key=='j_joker':mult+=4
  for name,cond,x in [('jolly',pair,8),('zany',three,12),('mad',two,10),('crazy',straight,12),('droll',flush,10)]:
   if key=='j_'+name and cond:mult+=x
  for name,cond,x in [('sly',pair,50),('wily',three,100),('clever',two,80),('devious',straight,100),('crafty',flush,80)]:
   if key=='j_'+name and cond:chips+=x
  if key=='j_banner':chips+=30*dis
  if key=='j_blue_joker':chips+=2*v.get('draw_n',0)
  if key=='j_bull':chips+=2*max(0,cash)
  if key=='j_stuntman':chips+=250
  if key in ('j_wee','j_runner','j_castle','j_square'):chips+=j.get('bonus',0)
  if key=='j_ice_cream':chips+=j.get('bonus',max(0,100-5*v.get('hands_played',0)))
  if key=='j_stone':chips+=25*v.get('stone_count',1)
  if key=='j_half' and len(cs)<=3:mult+=20
  if key in ('j_trousers','j_green_joker','j_red_card','j_ride_the_bus','j_flash','j_popcorn'):mult+=j.get('mult',5)
  if key=='j_misprint':mult+=11.5
  if key=='j_supernova':mult+=base.get('played',0)+1
  if key=='j_abstract':mult+=3*len(jks)
  if key=='j_bootstraps':mult+=2*int(max(0,cash)//5)
  if key=='j_swashbuckler':mult+=sum(c.get('sell_cost',0) for c in jks if c is not j)
  if key=='j_mystic_summit' and dis==0:mult+=15
  if key=='j_raised_fist' and held:mult+=2*min((11 if _rank(c)==14 else min(_rank(c),10) for c in held if _rank(c)),default=0)
  if key=='j_gros_michel':mult+=15
  if key=='j_cavendish':mult*=3
  if key=='j_blackboard' and all(c.get('suit') in ('Clubs','Spades') for c in held):mult*=3
  if key=='j_card_sharp' and typ in prior:mult*=3
  if key in ('j_constellation','j_hologram','j_vampire','j_madness','j_yorick','j_campfire','j_ramen'):mult*=max(1.,j.get('x_mult',2 if key=='j_ramen' else 1))
  if key=='j_stencil':mult*=max(1,v.get('joker_limit',5)-len(jks)+js.count(key))
  if key=='j_acrobat' and hands==1:mult*=3
  for name,cond,x in [('duo',pair,2),('trio',three,3),('order',straight,3),('family',four,4),('tribe',flush,2)]:
   if key=='j_'+name and cond:mult*=x
  if key=='j_throwback':mult*=1+.25*v.get('skips',0)
  if ed=='polychrome':mult*=1.5
 points=math.floor((chips+mult)/2)**2 if v.get('deck','b_plasma')=='b_plasma' else math.floor(chips*mult)
 return float(points),typ
