import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse,time
from ladder_e import ROOT,read,write,init,EG,Delta,seeds,summ,make
from ladder_checked import run
def main():
 q=argparse.ArgumentParser();q.add_argument('--p',required=True);q.add_argument('--out',required=True);q.add_argument('--tag',default='L4-DEV-FIXED-01');q.add_argument('--n',type=int,default=64)
 a=q.parse_args();d=ROOT/'runs/ladder'/a.out;d.mkdir(parents=True,exist_ok=False);p=read(a.p)
 write(d/'input.json',p);m,c=init();net=Delta();net.restore(p['delta']);net.eval()
 st=time.monotonic();rr,_=run(m,c,seeds(a.tag,a.n),p['w'],p['guard'],p['level'],48,False,0,p['look'],True,stake=p['stake'],actor_cls=EG,actor_kw=dict(net=net,config=p),skip=True)
 write(d/'games01.json',rr);write(d/'summary.json',summ(rr));print(summ(rr),'seconds',time.monotonic()-st,flush=True)
if __name__=='__main__':main()
