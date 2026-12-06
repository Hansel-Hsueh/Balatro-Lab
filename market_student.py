"""Fit and transfer a shop-choice model on observations common to both Balatro engines."""
import argparse
from pathlib import Path
import time
import os

os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import torch
from torch import nn
from az_campaign import ROOT,read,sig,write
from teacher_markets import LAB,LIMIT,KINDS,compact_ids,common_state,item


class MarketNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.identity=nn.Embedding(350,36,padding_idx=0)
        self.kind=nn.Embedding(22,12,padding_idx=0)
        self.context=nn.Sequential(nn.Linear(21+36*3,112),nn.LayerNorm(112),nn.GELU(),nn.Linear(112,72))
        self.item=nn.Sequential(nn.Linear(36+12+8,80),nn.GELU(),nn.Linear(80,72))
        self.score=nn.Sequential(nn.Linear(3*72,96),nn.GELU(),nn.Linear(96,1))

    def pool(self,ids):
        return self.identity(ids).sum(1)/ids.ne(0).sum(1,keepdim=True).clamp_min(1).sqrt()

    def forward(self,ctx,held,cons,stock,items):
        kind=items[:,:,0].long();keys=items[:,:,1].long()
        state=self.context(torch.cat([ctx,self.pool(held.long()),self.pool(cons.long()),self.pool(stock.long())],-1))
        offer=self.item(torch.cat([self.identity(keys),self.kind(kind),items[:,:,2:].float()],-1))
        state=state[:,None,:].expand_as(offer)
        return self.score(torch.cat([state,offer,state*offer],-1)).squeeze(-1).masked_fill(kind==0,-1.e4)


FIELDS=("ctx","held","cons","stock","items")


def sample(env,i,back,stake,choice):
    if env.glob_i[i,0]!=2:return None
    n=int(env.n_tokens[i]);ids=env.tok_i[i,:n];vals=env.tok_f[i,:n];f=env.glob_f[i]
    ops=env.ops[i,:env.n_ops[i]]
    if int(ops[choice,0]) not in KINDS:return None
    held=compact_ids(ids[ids[:,0]==2,1],10)
    cons=compact_ids(ids[ids[:,0]==3,1],4)
    if np.any(held>=334) or np.any(cons>=334):return None
    stock=np.zeros(9,np.int16)
    for row in ids[np.isin(ids[:,0],(4,5,6))]:
        zone,key,slot=int(row[0]),int(row[1]),int(row[7])
        if key>=334:return None
        j=slot if zone==4 else (6 if slot==0 else 3+slot) if zone==5 else 7+slot
        if 0<=j<len(stock):stock[j]=key
    levels=np.zeros(12)
    for t in np.flatnonzero(ids[:,0]==10):levels[ids[t,7]]=round(float(vals[t,0])*10)
    ctx=common_state(round(float(f[0])*8),round(float(f[1])*24),round(float(f[7])*25),round(float(f[14])*5),
                     round(float(f[10])*5),round(float(f[13])*2),stake,back,levels)
    choices=[];features=[];seen=set()
    for j,op in enumerate(ops):
        k,t=int(op[0]),int(op[1])
        if k not in KINDS:continue
        composite=(k,t)
        if composite in seen:continue
        seen.add(composite)
        if t>=0:
            id_,ed=int(ids[t,1]),int(ids[t,5]);v=vals[t]
            if id_>=334:return None
            values=item(k,id_,round(float(v[3 if k==6 else 2])*10),ed,v[15],v[16],v[18])
        else:values=item(k,0,0,0,0,0,0)
        features.append(values);choices.append(j)
    if not 2<=len(choices)<=LIMIT or choice not in choices:return None
    matrix=np.zeros((LIMIT,10),np.float32);matrix[:len(choices)]=features
    return (ctx,held,cons,stock,matrix),choices


class Advisor:
    def __init__(self,path,gate):
        self.model=MarketNet()
        self.model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        self.model.eval()
        self.probability,self.margin,self.max_changes=gate
        self.used={}
        self.checked=self.changed=0

    @torch.inference_mode()
    def apply(self,e,active,op,cm,ds,back,stake):
        candidates=[];rows=[]
        for i in np.flatnonzero(active&(e.glob_i[:,0]==2)):
            mark=(round(float(e.glob_f[i,0])*8),round(float(e.glob_f[i,1])*24))
            last,uses=self.used.get(i,(None,0))
            if mark!=last:uses=0
            if uses>=self.max_changes:continue
            data=sample(e,i,back,stake,int(op[i]))
            if data is None:continue
            features,choices=data
            candidates.append((i,mark,uses,choices));rows.append(features)
        if not rows:return
        xs=[torch.from_numpy(np.stack(field)) for field in zip(*rows)]
        probabilities=self.model(*xs).softmax(-1).numpy()
        for probs,(i,mark,uses,choices) in zip(probabilities,candidates):
            self.checked+=1
            best=int(np.argmax(probs))
            before=choices.index(int(op[i]));j=choices[best]
            if best==before or probs[best]<self.probability or probs[best]-probs[before]<self.margin:continue
            # A tarot that needs card targets keeps its existing learned pointer.
            if e.ops[i,j,3] or e.ops[i,j,6]:continue
            op[i],cm[i],ds[i]=j,0,0
            self.used[i]=(mark,uses+1);self.changed+=1


def main():
    q=argparse.ArgumentParser();q.add_argument("--parts",type=int,default=16)
    args=q.parse_args();d=LAB/f"student-{args.parts}";d.mkdir(exist_ok=True)
    base=read(LAB/"plan.json")
    plan=dict(source=sig(__file__),demonstrator=base["source"],teacher=base["weight"],parts=args.parts,epochs=10,
              split="entire games, every seventh game held out")
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    if (d/"validation.json").exists():return
    while not (LAB/f"games{args.parts:03}.json").exists():time.sleep(5)
    groups={k:[] for k in (*FIELDS,"label","game")}
    for part in range(1,args.parts+1):
        with np.load(LAB/f"shops{part:03}.npz",allow_pickle=False) as data:
            for k in groups:groups[k].append(data[k].copy())
    arrays={k:torch.from_numpy(np.concatenate(v)) for k,v in groups.items()}
    train=np.where(arrays["game"].numpy()%7!=0)[0];hold=np.where(arrays["game"].numpy()%7==0)[0]
    assert set(arrays["game"][train].tolist()).isdisjoint(set(arrays["game"][hold].tolist()))
    torch.manual_seed(18047);torch.set_num_threads(4)
    net=MarketNet();opt=torch.optim.AdamW(net.parameters(),lr=.0013,weight_decay=.012)
    rng=np.random.default_rng(4851);history=[];best=float("inf")
    for epoch in range(plan["epochs"]):
        net.train()
        for batch in np.array_split(rng.permutation(train),max(1,int(np.ceil(len(train)/256)))):
            inputs=[arrays[k][batch] for k in FIELDS];labels=arrays["label"][batch].long()
            loss=nn.functional.cross_entropy(net(*inputs),labels)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        net.eval();matches=0;nll=0.;threshold_correct=threshold_count=0
        with torch.inference_mode():
            for batch in np.array_split(hold,max(1,int(np.ceil(len(hold)/256)))):
                inputs=[arrays[k][batch] for k in FIELDS];labels=arrays["label"][batch].long()
                logits=net(*inputs);nll+=float(nn.functional.cross_entropy(logits,labels,reduction="sum"))
                prob,idx=logits.softmax(-1).max(-1);matched=idx==labels
                matches+=int(matched.sum());high=prob>=.72;threshold_count+=int(high.sum());threshold_correct+=int((high&matched).sum())
        result=dict(epoch=epoch+1,nll=nll/len(hold),accuracy=matches/len(hold),confident_n=threshold_count,
                    confident_accuracy=threshold_correct/max(1,threshold_count))
        history.append(result)
        if nll<best:
            torch.save(net.state_dict(),d/"policy.tmp");(d/"policy.tmp").replace(d/"policy.pt");best=nll
        print("Shop imitation validation",result,flush=True)
    write(d/"validation.json",dict(history=history,training_rows=len(train),held_rows=len(hold),
          training_games=len(set(arrays["game"][train].tolist())),held_games=len(set(arrays["game"][hold].tolist())),
          policy=sig(d/"policy.pt")))


if __name__=="__main__":main()
