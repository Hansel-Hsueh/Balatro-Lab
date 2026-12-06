"""Full-run, CPU, masked candidate policy gradients. Runs only after the native probe."""
import argparse, hashlib, json, math, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from jackdaw.bridge import SimBackend
from jackdaw.bridge.backend import RPCError
from agent import visible, blind
from neutral_policy import DIM, candidates
from outcome import true_win

ROOT=Path(__file__).resolve().parent
class Reward:
    """Undiscounted. Auxiliary lifetime budgets: 7*.04 plus 24*.005 at most."""
    def __init__(self):self.bosses=set();self.best={};self.won=False
    def step(self,v,method,n):
        win=float(true_win(v,method,n) and not self.won);self.won|=bool(win)
        boss=chips=0.; active=blind(v);a=v['ante_num'];b=active.get('type');target=active.get('score')
        if method=='play' and v['state']=='SELECTING_HAND' and 1<=a<=8 and b in ('SMALL','BIG','BOSS') and target and target>0:
            key=(a,b);prev=min(1,max(0,v['round']['chips']/target));post=min(1,max(0,n['round']['chips']/target))
            old=max(self.best.get(key,0),prev)
            chips=.005*max(0,post-old);self.best[key]=max(old,post)
            if b=='BOSS' and a<=7 and a not in self.bosses and n['state'] in ('ROUND_EVAL','SHOP'):
                self.bosses.add(a);boss=.04
        return win,boss,chips

def seed_for(split,i):
    # Disjoint prefixes (also disjoint from the actual save); eight base-game characters.
    abc="123456789ABCDEFGHJKLMNPQRSTUVWXYZ";n=int.from_bytes(hashlib.blake2s(f'plasma-v1:{split}:{i}'.encode(),digest_size=8).digest(),'little')
    return split[0]+''.join(abc[(n//(len(abc)**j))%len(abc)] for j in range(7))

def episode(weights,seed,rng,train=False,aux=1.,chips_enabled=True,*,deck='PLASMA',stake='BLACK',reward_fn=None,observe=None):
    env=SimBackend();raw=env.handle('start',dict(deck=deck,stake=stake,seed=seed))
    if raw.get('deck')!=deck or raw.get('stake')!=stake:raise RuntimeError('模拟器开局牌组或注色不符')
    v=visible(raw)
    reward=Reward();trajectory=[];total=np.zeros(3);ante=1;reject=0
    for steps in range(1,1201):
        acts,X,base=candidates(env,v);avail=list(range(len(acts)))
        while avail:
            ix=np.asarray(avail);logits=base[ix]+np.einsum('ij,j->i',X[ix],weights);e=np.exp(logits-logits.max());p=e/e.sum()
            k=int(rng.choice(len(ix),p=p) if train else rng.choice(np.flatnonzero(logits==logits.max())))
            at=avail[k];m,args=acts[at]
            try:n=visible(env.handle(m,args))
            except RPCError as exc:
                if exc.data.get("name") not in ('BAD_REQUEST','INVALID_STATE','NOT_ALLOWED'):raise
                reject+=1;avail.pop(k);continue
            break
        else:raise RuntimeError('all candidates refused/unhandled state: '+str(v['state']))
        parts=reward.step(v,m,n);total+=parts
        value=reward_fn(v,m,n) if reward_fn else parts[0]+aux*(parts[1]+chips_enabled*parts[2])
        if observe is not None:observe(v,m,args,n,value)
        if train:trajectory.append((v['state'],X[at]-np.einsum('i,ij->j',p,X[ix]),value))
        ante=max(ante,min(8,int(n['ante_num'])))
        if reward.won or n['state']=='GAME_OVER':
            return dict(win=int(reward.won),ante=ante,boss=len(reward.bosses),steps=steps,reject=reject,
                        win_signal=total[0],boss_signal=total[1],score_signal=total[2]),trajectory
        v=n
    raise RuntimeError("safety step limit reached; no fabricated loss/gradient")

def summary(stats):
    return dict(n=len(stats),wins=sum(r['win'] for r in stats),mean_ante=round(np.mean([r['ante'] for r in stats]),3),
                max_ante=max(r['ante'] for r in stats),mean_boss_clears=round(np.mean([r['boss'] for r in stats]),3),
                steps=sum(r['steps'] for r in stats),rejected_proposals=sum(r['reject'] for r in stats))
def evaluate(w,seeds):
    rng=np.random.default_rng(0)
    return [episode(w,s,rng)[0] for s in seeds]
def main():
    par=argparse.ArgumentParser();par.add_argument('--episodes',type=int,default=384);par.add_argument('--eval',type=int,default=96);par.add_argument('--batch',type=int,default=12);par.add_argument('--name',default='pilot');par.add_argument('--reward',choices=['both','boss','terminal'],default='both')
    args=par.parse_args()
    assert args.episodes>0 and args.eval>0 and args.batch>0
    gate=json.loads((ROOT/'runs/verify.json').read_text())
    if not (gate.get('passed') and gate.get('cold_resume_match') and gate.get('original_files_unchanged')):raise RuntimeError("live verification required")
    out=ROOT/'runs'/args.name;out.mkdir(parents=True,exist_ok=True)
    w=np.zeros(DIM);old=w.copy();avg={};mom=np.zeros(DIM);var=np.zeros(DIM)
    rng=np.random.default_rng(67128);logs=[];it=0;allstats=[]
    ts=time.monotonic()
    for off in range(0,args.episodes,args.batch):
        # Fixed before looking at evaluation. Decay auxiliary rewards to zero in last quarter.
        aux=min(1.,max(0.,(.90-off/args.episodes)/.25)) if args.reward!='terminal' else 0.
        g=np.zeros(DIM);obs=defaultdict(list);stats=[]
        for j in range(off,min(off+args.batch,args.episodes)):
            s=seed_for('TRAIN',j);r,traj=episode(w,s,rng,True,aux,chips_enabled=args.reward=='both')
            stats.append(r);R=0
            for key,dlog,rew in reversed(traj):
                R+=rew;obs[key].append(R);g+=(R-avg.get(key,0.))*dlog
        for k,vs in obs.items():avg[k]=.7*avg.get(k,0.)+.3*np.mean(vs)
        g/=len(stats);norm=np.linalg.norm(g)
        if norm>1:g/=norm
        it+=1;mom=.9*mom+.1*g;var=.999*var+.001*g*g
        w+=.035*(mom/(1-.9**it))/(np.sqrt(var/(1-.999**it))+1e-8)
        w=np.clip(w,-4,4);allstats.extend(stats);rec=dict(batch=it,aux=round(aux,3),**summary(stats));logs.append(rec)
        np.savez(out/'policy.npz',w=w,updates=it,episodes=len(allstats))
        if it==1 or it%8==0:print(json.dumps(rec),flush=True)
    seeds=[seed_for('HOLDOUT',k) for k in range(args.eval)]
    assert not set(seeds)&{seed_for('TRAIN',k) for k in range(args.episodes)}
    pre=evaluate(old,seeds);post=evaluate(w,seeds)
    report=dict(config=vars(args),algorithm="REINFORCE, phase baseline, gamma=1, Adam; policy=zero-prior visible linear ranker",
                seconds=round(time.monotonic()-ts,1),training=summary(allstats),updates=it,
                before=summary(pre),after=summary(post),weight_change_l2=float(np.linalg.norm(w-old)),batches=logs,
                paired=[dict(seed=s,baseline=b,trained=t) for s,b,t in zip(seeds,pre,post)])
    (out/'results.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('paired','batches')},indent=2),flush=True)
if __name__=='__main__':main()
