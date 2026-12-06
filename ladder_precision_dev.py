import os,sys,time,argparse
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BOOT=ROOT/'.runtime/ladder_precision/python'
sys.path.insert(0,str(BOOT))
from ladder_e import init,read,write,make,Delta,seeds,go,summ,az
def main():
 q=argparse.ArgumentParser();q.add_argument('--p',required=True);q.add_argument('--out',required=True);q.add_argument('--tag',default='L4-DEV-FIXED-01');q.add_argument('--lo',type=int,required=True);q.add_argument('--hi',type=int,required=True);q.add_argument('--market',type=int,default=2);q.add_argument('--worlds',type=int,default=3);q.add_argument('--guard',type=int,default=24);a=q.parse_args()
 assert Path(az.__file__).parent==BOOT
 d=ROOT/'runs/ladder'/a.out
 p=make(a.p,4,a.guard,a.worlds,a.market)
 if not d.exists():
  d.mkdir();write(d/'candidate.json',p);write(d/'plan.json',dict(tag=a.tag,panel_size=64,action='new observation/unchanged rule engine paired development comparison',chunk=16))
 else:assert read(d/'candidate.json')==p and read(d/'plan.json')['tag']==a.tag
 m,c=init();net=Delta();net.restore(p['delta']);net.eval()
 for i in range(a.lo,a.hi):
  assert 0<=i<4
  f=d/f'games{i+1:02}.json';assert not f.exists()
  st=time.monotonic();rs,_=go(m,c,p,net,seeds(a.tag,16,16*i),16)
  write(f,rs);print('block',i+1,summ(rs),round(time.monotonic()-st,1),flush=True)
 files=list(sorted(d.glob('games*.json')))
 if len(files)==4:
  allrows=sum([read(f) for f in files],[]);write(d/'summary.json',summ(allrows));print('ALL:',summ(allrows),flush=True)
if __name__=='__main__':main()
