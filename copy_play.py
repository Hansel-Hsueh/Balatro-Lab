"""Play the persistent private copy: frozen backbone, public native encoder and action sanity checks.
Approximate exposed build/hand previews, not a claim of exact simulator-policy parity."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
from collections import defaultdict
import numpy as np, torch,itertools,json,math,time,argparse
from copy_session import call,live,target,OUT,R,counter,store,read,write,pinned,check
from copy_score import score,R as RANKS
from native_visible import native_obs,_rows,AREAS
from ladder_finetune import deploy,Delta,Wrap
from az_campaign import Actor
DEF={'Flush Five':(160,16),'Flush House':(140,14),'Five of a Kind':(120,12)}
def arr(v,k):return v.get(k) or []
def goals(v):
 if all(b.get('target') for b in v['blinds']):return [b['target'] for b in v['blinds']]
 a=max(1,min(8,v['ante']));base=2*([300,900,2600,8000,20000,36000,60000,100000] if v['stake']<6 else [300,1000,3200,9000,25000,60000,110000,200000])[a-1]
 goals=[]
 for b in v['blinds']:
  k=b['key'];ratio={'bl_small':1,'bl_big':1.5,'bl_wall':4,'bl_final_vessel':6,'bl_needle':1}.get(k,2)
  goals.append(base*ratio)
 return goals
class One:
 num_envs=1
 def __init__(self,d):
  for k,x in d.items():
   if k!='partial':setattr(self,k,np.asarray(x)[None])
def template(v):
 # Made hands from independent public examples; no relationship to this run's actual deck shuffle.
 out=[]
 for ranks,suits,ids in [('A7K7J234','SHDCSHDC',[1,3]),('Q7Q9K722','HCSDHDSC',[0,2,1,5]),('6789T2Q4','SCDHCSHD',[0,1,2,3,4]),('KQ9538A4','HHHHHSDC',[0,1,2,3,4]),('T2T5T9JQ','HSDCHSDC',[0,2,4])]:
  cards=[dict(key='c_base',rank={'T':'10','A':'Ace','K':'King','Q':'Queen','J':'Jack'}.get(k,k),suit=dict(S='Spades',H='Hearts',D='Diamonds',C='Clubs')[s]) for k,s in zip(ranks,suits)]
  world=dict(v,hand=cards,hands=v.get('base_hands',4),discards=v.get('base_discards',3),current=v['blinds'][2]['key'],blind=goals(v)[2],played_hands={},disabled=False,draw_n=max(0,v.get('total_n',52)-8))
  out.append((world,sum(1<<i for i in ids)))
 return out
def buy_value(v,j,which,goal):
 from native_hand_preview import visible_scores
 pts=[]
 for w,b in template(dict(v,jokers=j)):
  observed=visible_scores(w,[b],4) if w.get('deck_catalog') else None
  pts.append(observed[0][1] if observed else score(w,b)[0])
 h=1 if which=='bl_needle' else v.get('base_hands',4)
 return max(.00001,np.mean(pts)*h/max(1,goal)),float(np.mean(np.array(pts)*h>=goal))
def augment(v,d):
 kinds=d['tok_i'][:int(d['n_tokens']),0];f=d['glob_f'];gl=goals(v);bl=v['blinds'];nt=d['n_tokens']
 for i,b in enumerate(bl):
  t=np.flatnonzero(kinds==9)[i];d['tok_f'][t,0]=math.log1p(gl[i]);d['tok_f'][t,1]=b.get('reward',[0,4,5][i])/5
 for t,k in zip(np.flatnonzero(kinds==10),__import__('native_visible').H):
  if not k in (v.get('levels') or {}):
   val=DEF.get(k)
   if val:d['tok_f'][t,:3]=[.1,math.log1p(val[0]),math.log1p(val[1])]
  q=v.get('played_hands') or {};d['tok_f'][t,4]=q.get(k,0)/3 if isinstance(q,dict) else 0
 f[16]=v.get('interest_cap',25)/25;f[30]=v.get('pchance',1)/2;f[31]=v.get('bank',0)/20;f[36]=1;f[37]=v.get('base_hands',4)/4;f[38]=v.get('base_discards',3)/3
 f[41]=1;f[150]=1;f[80:132]=v.get('draw_n',52)/52 # Public prior in lieu of exact draw pile composition.
 for i in range(5):f[141+i]=0
 from native_public_build import apply_counts
 if v.get('deck_catalog'):
  from native_market_preview import apply_market
  if apply_market(v,d):return apply_counts(v,d)
 if v['state'] in ('SHOP','BLIND_SELECT','BUFFOON_PACK','PLANET_PACK','TAROT_PACK','SPECTRAL_PACK','STANDARD_PACK'):
  j=arr(v,'jokers');b=bl[2]['key'];cur=next((i for i,x in enumerate(bl) if x.get('on_deck') or x.get('status')=='Select'),2)
  ratio,clear=buy_value(v,j,b,gl[2]);next_ratio=ratio*gl[2]/gl[cur]
  for offset,r,cl in [(155,ratio,clear),(158,next_ratio,min(1,max(0,(next_ratio-.35)*.8)))]:
   f[offset:offset+3]=(np.clip(math.log(max(.001,r)),-4,4),min(r,4),cl)
  f[33]=1
  for zone,label in enumerate(AREAS,1):
   for t,ca in zip(np.flatnonzero(kinds==zone),arr(v,label)):
    if ca.get('hidden') or not ca.get('key','').startswith('j_'):continue
    ix=int(d['tok_i'][t,7]);y=j[:ix]+j[ix+1:] if label=='jokers' else j+[ca]
    r,cc=buy_value(v,y,b,gl[2]);d['tok_f'][t,26:30]=(np.clip(math.log(r/ratio),-4,4),min(4,r),cc,1)
 return apply_counts(v,d)
class NativePlayer:
 def __init__(self,p):
  self.model,_=deploy(p);dn=Delta();dn.restore(p['delta']);dn.eval();self.wrap=Wrap(self.model,dn,p)
  self.shop_advisor=None
  self.rescue=None;self.kicker_budget=p.get('kicker_worlds');self.kicker_mark=None
  if 'option' in p:
   from ladder_options import NetOptions
   self.wrap.hk.remove();self.wrap=NetOptions(self.model,dn,p,[p['option']]);self.wrap.which=np.zeros(1,dtype=int)
  if p.get('build_table'):
   from copy_shop import ShopChoices
   self.shop_advisor=ShopChoices(p['build_table'],p['strength'])
  if p.get('market_delta'):
   from copy_market_rl import MarketModel
   self.wrap.hk.remove();head=Delta();head.restore(p['market_delta']);head.eval()
   self.wrap=MarketModel(self.model,dn,p,head)
  if p.get('synergy'):
   from copy_synergy import SynergyModel
   self.wrap.hk.remove();self.wrap=SynergyModel(self.model,dn,p,[p['synergy']])
   self.wrap.which=np.zeros(1,dtype=int);self.wrap.assignment=np.zeros(1,dtype=int)
  if p.get('rescue_worlds'):
   from native_public_build import NativeShopRescue
   self.rescue=NativeShopRescue(p['rescue_worlds'])
  self.actor=Actor(p['w'],self.wrap,False,np.random.default_rng(47),look=0);self.collection_done=(OUT/'achievement.json').is_file();self.stone=self.collection_done;self.commit=None
 def act(self,v):
  all_legal=arr(v,'legal')
  drags={x for x in all_legal if x.startswith('move_joker ')}
  if drags:
   jk=arr(v,'jokers');keys=[j.get('key') for j in jk]
   # Preserve other jokers' relative order; evaluate normal drags on visible public representative hands.
   if 'j_brainstorm' in keys or 'j_blueprint' in keys:
    def capacity(js):
     return sum(math.log1p(score(w,b)[0]) for w,b in template(dict(v,jokers=js)))
    first=capacity(jk);hi=first;win=None
    for cmd in sorted(drags):
     _,a,b=cmd.split();a,b=int(a),int(b);js=jk.copy();js.insert(b,js.pop(a));t=capacity(js)
     if t>hi+.08:hi=t;win=cmd
    if win and hi>first+.18:return win,'observable_joker_drag'
  # Direct manipulation is handled above; only normal game decision rows reach the network.
  v=dict(v,legal=[x for x in all_legal if x not in drags]);legal=arr(v,'legal');assert legal
  if len(legal)==1:return legal[0],'forced'
  d=augment(v,native_obs(v));maps=_rows(v)[1];before=int(d['n_ops']);entries=[];needed=max(1,v.get('blind',0)-v.get('chips',0));sc={}
  from native_hand_preview import visible_scores
  masks=[int(ac.split()[1]) for ac in legal if ac.startswith('play ')]
  precise=visible_scores(v,masks) if masks and v.get('deck_catalog') else None
  ranges={}
  if precise:
   for mask,pts,low,high,chance in precise:
    sc[mask]=pts;entries.append((pts,mask,None));ranges[mask]=(low,high,chance)
  else:
   for mask in masks:
    pts,ht=score(v,mask);sc[mask]=pts;entries.append((pts,mask,ht));ranges[mask]=(pts,pts,float(pts>=needed))
  entries.sort(key=lambda x:(-ranges[x[1]][2],-x[0],x[1].bit_count(),x[1]));entries=entries[:min(8,96-before)]
  strongest=entries[0] if entries else None
  if precise and entries:
   from native_candidates import training_shortlist
   shortlist=training_shortlist(v,sc,len(entries))
   if shortlist:
    entries=[(pts,mask,None) for mask,pts,_,_,_ in shortlist]
    for mask,pts,lo,hi,chance in shortlist:
     sc[mask]=pts;ranges[mask]=(lo,hi,chance)
  for i,(points,mask,_) in enumerate(entries):
   n=mask.bit_count();j=i+before;d['ops'][j]=[21,-1,n,n,mask,mask,0,0]
   low,high,chance=ranges[mask];lp=math.log1p(points);d['ops_f'][j]=[lp,min(4,points/needed),chance,math.log1p(low),math.log1p(high),n/5,0]
  # Prepend the scored candidates, as in the training encoder; leave the map stable.
  pre=len(entries)
  if pre:
   ds=[*range(before,before+pre),*range(before)];d['ops'][:len(ds)]=d['ops'][ds].copy();d['ops_f'][:len(ds)]=d['ops_f'][ds].copy()
  d['n_ops']=np.int32(before+pre)
  op,cm,dd,_=self.actor.act(One(d),np.array([True]));idx=int(op[0]);bit=int(cm[0])
  if idx<pre:ac='play '+str(entries[idx][1])
  else:
   row=d['ops'][idx];bit|=int(row[5])&0xffffffff
   ac=maps[idx-pre].get(bit);check(ac is not None,'cannot translate fixed/pointer selection')
  origin='neural+visible_previews'
  # Limited public tactical correction when the preview can finish now or the last hand would be thrown away.
  if strongest:
   best,bmask,_=strongest
   if ac.startswith('play ') and (v['hands']<=1 or best>=needed) and sc.get(int(ac.split()[1]),0)<min(needed,best)*.92:
    ac='play '+str(bmask);origin='visible_score_finish'
   if v['hands']==1 and v['discards']<1 and ac.startswith('play '):ac='play '+str(bmask);origin='last_hand'
  # Secondary achievement objective: make Stone available only by normal card purchases/uses; never fake discovery.
  goods=arr(v,'shop');packs=arr(v,'pack');cons=arr(v,'consumables')
  if any(c.get('key')=='m_stone' for c in arr(v,'hand')):self.stone=True
  def find(key,cards,word):
   for i,c in enumerate(cards):
    if c.get('key')==key:
     alt=[x for x in legal if x.split()[0]==word and int(x.split()[1])==i]
     if alt:return alt[0]
  desired=(find('public_unknown_joker',goods,'buy') or find('public_unknown_joker',packs,'pick') or find('j_stone',goods,'buy') or find('j_stone',packs,'pick') or find('m_stone',packs,'pick'))
  if self.collection_done:desired=None
  if not self.collection_done and not self.stone:
   desired=desired or find('c_tower',cons,'use') or find('c_tower',packs,'pick') or find('c_tower',goods,'buy_use') or find('c_tower',goods,'buy') or find('j_marble',packs,'pick') or (find('j_marble',goods,'buy') if v['money']>=9 else None)
  if desired:ac=desired;origin='stone_collection_goal'
  if not desired and v['state'] in ('SHOP','BUFFOON_PACK'):
   jok=arr(v,'jokers');keys=[j.get('key','') for j in jok];offer=goods if v['state']=='SHOP' else packs
   word='buy' if v['state']=='SHOP' else 'pick'
   premium={'j_bull','j_stuntman','j_blue_joker','j_blueprint','j_burglar','j_mr_bones','j_brainstorm','j_arrowhead'}
   for jj,card in enumerate(offer):
    key=card.get('key','')
    if key=='public_unknown_joker':key='j_stone' # Last missing collection item; if not it, buying an unknown still follows normal play.
    if not key.startswith('j_'):continue
    dead=next((i for i,k in enumerate(keys) if f'sell_joker {i}' in legal and ((k=='j_banner' and 'j_burglar' in keys) or k=='j_credit_card' and v['money']>=15)),None)
    if dead is None and key=='j_stone' and len(jok)>=v['joker_limit']:
     possible=[i for i in range(len(keys)) if f'sell_joker {i}' in legal and keys[i] not in premium]
     if possible:dead=possible[0]
    if dead is not None and len(jok)>=v['joker_limit'] and (key in premium or key in ('j_walkie_talkie','j_odd_todd','j_scary_face','j_stone','j_crafty','j_clever','j_sly') or card.get('edition')=='foil') and card.get('cost',0)<=v['money']+jok[dead].get('sell_cost',0):
     ac='sell_joker '+str(dead);origin='visible_dominated_swap';break
    if len(jok)<v['joker_limit'] and (key in premium or key=='j_walkie_talkie' and v['ante']>=4) and find(key,offer,word):
     ac=find(key,offer,word);origin='visible_scoring_purchase';break
  if not desired and v['state'] in ('SHOP','BUFFOON_PACK'):
   j=arr(v,'jokers');cards=goods if v['state']=='SHOP' else packs;word='buy' if v['state']=='SHOP' else 'pick'
   if self.commit:
    ph,r0,keys0,ix,ck=self.commit;self.commit=None
    if ph==v['state'] and v['round']==r0 and [z.get('key') for z in j]==keys0 and ix<len(cards) and cards[ix].get('key')==ck:
     cm=next((c for c in legal if c.split()[0]==word and int(c.split()[1])==ix),None)
     if cm:return cm,'confirmed_score_upgrade'
   if len(j)>=v['joker_limit'] and ac.startswith(('end_shop','reroll','skip_pack','open','buy','sell_')):
    big={'j_bull','j_stuntman','j_blue_joker','j_blueprint','j_brainstorm','j_cavendish','j_wee','j_arrowhead','j_onyx_agate','j_card_sharp','j_acrobat','j_hologram','j_baron','j_constellation','j_banner','j_photograph','j_hanging_chad'}
    goal=goals(v)[2];b=v['blinds'][2]['key'];base=buy_value(v,j,b,goal)[0];best=0;plan=None
    for ix,offer in enumerate(cards):
     k=offer.get('key');price=offer.get('cost',0)
     if k not in big and offer.get('edition')!='foil':continue
     for pos,old in enumerate(j):
      sale=f'sell_joker {pos}';cash=v['money']+old.get('sell_cost',0)-price
      if sale not in legal or cash<0 or old.get('key') in ('j_blueprint','j_brainstorm','j_burglar','j_stuntman','j_bull','j_mr_bones'):continue
      sr=buy_value(dict(v,money=cash),j[:pos]+j[pos+1:]+[offer],b,goal)[0]
      # Only trade when the marginal gain is large, not every time one sampled hand looks better.
      gain=math.log(sr/base) - (.22 if v['ante']<6 and old.get('key') in ('j_square','j_hologram','j_space','j_golden','j_trading','j_rocket','j_wee','j_cloud_9') else 0)
      if k=='j_bull' and v['money']>30:gain+=.25
      if k=='j_stuntman':gain+=.26
      if gain>best+.01 and gain>(.45 if v['ante']<5 else .28):
       best=gain;plan=(sale,(v['state'],v['round'],[z.get('key') for z in j[:pos]+j[pos+1:]],ix,k))
    if plan:ac,self.commit=plan;origin='high_margin_swap'
  if not desired and v['state']=='SHOP' and ac=='end_shop' and v['money']>=18 and not self.collection_done and not self.stone:
   for ii,bo in enumerate(arr(v,'boosters')):
    if bo.get('key','').startswith(('p_standard','p_arcana')) and f'open {ii}' in legal:ac=f'open {ii}';origin='collect_stone_candidate';break
  if not desired and v['state']=='SHOP' and ac=='end_shop' and v['ante']>=4 and v['money']>=max(17,2*v.get('reroll_cost',5)+6) and d['glob_f'][156]<.85 and 'reroll' in legal:
   ac='reroll';origin='visible_risk_budget'
  if ac and ac.startswith(('use ','pick ','buy_use ')):
   pool=cons if ac.startswith('use ') else packs if ac.startswith('pick ') else goods;c0=pool[int(ac.split()[1])]
   if c0.get('key') in ('c_tower','m_stone'):self.stone=True
  if self.shop_advisor and not pre and not desired and v['state'] in ('SHOP','BUFFOON_PACK'):
   old=next((i for i,choices in enumerate(maps) if ac in choices.values()),None)
   if old is not None:
    alt=self.shop_advisor.choose(0,d,old)
    if alt!=old:
     ac=maps[alt][0];origin='fitted_shop_choice'
  if self.rescue:
   alt=self.rescue.choose(v,ac,float(d['glob_f'][156]))
   if alt!=ac:ac,origin=alt,'paired_native_shop'
  if self.kicker_budget and ac.startswith('play ') and v['hands']>1 and v.get('deck_catalog'):
   from native_hand_preview import kicker_choice
   mask=int(ac.split()[1]);stamp=(v['ante'],v['round'])
   if mask.bit_count()<5 and stamp!=self.kicker_mark and ranges[mask][2]<.95:
    self.kicker_mark=stamp;new=kicker_choice(v,mask,masks,self.kicker_budget)
    if new!=mask:ac,origin=f'play {new}','paired_native_kickers'
  check(ac in legal,'not native legal');return ac,origin
def brief(v):
 return {k:v.get(k) for k in ('serial','state','terminal','ante','round','money','chips','blind','hands','discards') if k in v}
def main():
 q=argparse.ArgumentParser();q.add_argument('--actions',type=int,default=450);q.add_argument('--attempts',type=int,default=4);q.add_argument('--init',action='store_true');q.add_argument('--stop-at-blind',action='store_true')
 a=q.parse_args();m,d=target();_,st,h=pinned();check(h==m['candidate'] and counter()==m['source'],'hashes differ')
 actor=NativePlayer(read(st/'candidate'));v=call('continue' if a.init else 'state');runid=1;log=OUT/'actions.jsonl'
 if log.is_file():
  with log.open(encoding='utf8') as lf:
   for line in lf:
    ev=json.loads(line);runid=max(runid,ev['attempt'])
 def record(data):
  with log.open('a',encoding='utf8') as lf:lf.write(json.dumps(data,ensure_ascii=False,separators=(',',':'))+'\n')
 for t in range(a.actions+1):
  if v.get('terminal'):
   record(dict(attempt=runid,terminal=v['terminal'],state=brief(v)));print('TERMINAL',runid,brief(v),flush=True)
   if v['terminal']=='won' or runid>=a.attempts:break
   v=call('new_after_loss',75);runid+=1;actor.stone=actor.collection_done;actor.commit=None;record(dict(attempt=runid,new_after_loss=True,state=brief(v)));continue
  if t==a.actions or a.stop_at_blind and v['state']=='BLIND_SELECT':break
  ac,why=actor.act(v);pre=brief(v);new=call('act '+ac,54)
  record(dict(attempt=runid,action=ac,why=why,previous=pre,state=brief(new)))
  if t%20==0 or new['ante']!=v['ante']:print(t+1,'attempt',runid,ac,brief(new),flush=True)
  v=new
 print('at',brief(v),flush=True);check(counter()==m['source'],'source changed')
if __name__=='__main__':main()
