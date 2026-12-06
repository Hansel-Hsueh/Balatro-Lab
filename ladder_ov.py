"""Local Intel Arc inference for the frozen attention stack. Same masked pre-LN math; no game data leaves process."""
import os
os.environ['OV_TELEMETRY_DISABLE']='1'
from pathlib import Path
import torch,numpy as np
import openvino as ov
from openvino import opset13 as op
CACHE=Path('.runtime/ov_cache'); CACHE.mkdir(exist_ok=True,parents=True)
def c(x,dt=None):return op.constant(np.asarray(x,dtype=dt))
def cc(v):return c(v.detach().numpy(),np.float32)
def lin(x,w):return op.add(op.matmul(x,cc(w.weight),False,True),cc(w.bias))
def norm(x,ln):
 return op.add(op.multiply(op.mvn(x,c([-1],np.int32),True,ln.eps,'inside_sqrt'),cc(ln.weight)),cc(ln.bias))
class OVEncoder(torch.nn.Module):
 def __init__(self,enc,key):
  super().__init__()
  xml=CACHE/(key+'.xml');core=ov.Core();core.set_property({'CACHE_DIR':str(CACHE/'blob')})
  if xml.exists():model=core.read_model(xml)
  else:
   d=len(enc.layers[0].norm1.weight);nhead=enc.layers[0].self_attn.num_heads;kd=d//nhead
   h=op.parameter([-1,-1,d],np.float32,name='h');mask=op.parameter([-1,-1],np.int32,name='pad')
   bias=op.unsqueeze(op.convert(op.multiply(mask,c(-10000,np.int32)),'f32'),c([1,2],np.int32))
   x=h
   for layer in enc.layers:
    y=norm(x,layer.norm1);sa=layer.self_attn
    qkv=op.add(op.matmul(y,cc(sa.in_proj_weight),False,True),cc(sa.in_proj_bias))
    pieces=op.split(qkv,c(-1,np.int64),3)
    q,k,v=[op.transpose(op.reshape(pieces.output(i),c([0,0,nhead,kd],np.int64),True),c([0,2,1,3],np.int64)) for i in range(3)]
    att=op.scaled_dot_product_attention(q,k,v,bias,causal=False)
    y=op.reshape(op.transpose(att,c([0,2,1,3],np.int64)),c([0,0,d],np.int64),True)
    x=op.add(x,lin(y,sa.out_proj));y=norm(x,layer.norm2)
    x=op.add(x,lin(op.gelu(lin(y,layer.linear1),'erf'),layer.linear2))
   model=ov.Model([x],[h,mask],'plasma_'+key);ov.save_model(model,xml,compress_to_fp16=True)
  self.comp=core.compile_model(model,'GPU',{'PERFORMANCE_HINT':'LATENCY','INFERENCE_PRECISION_HINT':'f16'})
  self.req=self.comp.create_infer_request()
  # Upstream Critic._cls queries layers[0].linear1.weight.dtype before dispatch.
  self.layers=enc.layers
 def forward(self,src,mask=None,src_key_padding_mask=None,**kw):
  x=src.contiguous().numpy(); p=src_key_padding_mask.to(torch.int32).contiguous().numpy()
  # Pad dynamic shapes to reduce kernel specializations; padded keys stay invisible.
  b,t,d=x.shape;B=int((b+7)//8*8);T=int((t+7)//8*8)
  xx=np.zeros((B,T,d),np.float32);xx[:b,:t]=x; mm=np.ones((B,T),np.int32);mm[:,0]=0;mm[:b,:t]=p
  ans=self.req.infer({'h':xx,'pad':mm},share_inputs=True,share_outputs=True)
  return torch.from_numpy(np.asarray(next(iter(ans.values())))[:b,:t].copy())
if __name__=='__main__':
 from az_campaign import init_model
 import time
 with torch.inference_mode():
  m,_=init_model(5);torch.manual_seed(71)
  enc=m.encoder;gpu=OVEncoder(enc,'a020p')
  for b,t in [(40,32),(80,40),(160,40),(20,32)]:
   x=torch.randn(b,t,256);mask=torch.rand(b,t)>.83;mask[:,0]=False
   ref=enc(x,src_key_padding_mask=mask);a=gpu(x,src_key_padding_mask=mask)
   start=time.monotonic()
   for _ in range(8):enc(x,src_key_padding_mask=mask)
   cpu=(time.monotonic()-start)/8
   start=time.monotonic()
   for _ in range(8):gpu(x,src_key_padding_mask=mask)
   gg=(time.monotonic()-start)/8
   print(b,t,float((ref-a).abs().mean()),cpu,gg,flush=True)
