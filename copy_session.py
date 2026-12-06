"""One persistent isolated, ordinary vanilla Balatro profile. No network endpoints or save edits.
Opening/closing never restores a game. All progression is written by the original game only."""
from pathlib import Path
import csv,ctypes,hashlib,json,os,re,shutil,subprocess,time,uuid,zipfile
import ladder_store as store
import ladder_native as orig
from az_campaign import ROOT,read,write,sig
R=ROOT/'.runtime/copy60'; APP=Path(os.environ['APPDATA']);SOURCE=APP/'Balatro'
GAME=Path('D:/Apps/Steam/steamapps/common/Balatro/Balatro.exe')
META=R/'session.json';OUT=ROOT/'runs/ladder-copy60'
def check(cond,txt):
 if not cond:raise RuntimeError(txt)
def target():
 m=read(META);id=m['identity']
 check(re.fullmatch(r'PiBalatroLadder-[a-f0-9]{12}',id),'identity guard')
 d=store.safe(APP/id);check(d!=SOURCE and d.parent==APP and d.is_dir(),'only our detached identity')
 return m,d
def counter():
 return store.capture(SOURCE)[1]
def pinned():
 s=store.Store(SOURCE,ROOT/'.runtime/ladder_private');st=s.stage(4);h=read(st/'protocol.json')['candidate_sha256'];s.authorize_native(4,h)
 return s,st,h
def create():
 check(not META.exists(),'already staged; no cloning a fresh copy for a retry')
 s,stage,h=pinned();files,man=store.capture(SOURCE)
 check(man==json.loads(store.read(stage/'before/manifest.json')),'source changed since pinned panel: no silent replacement')
 R.mkdir(exist_ok=True,parents=True);OUT.mkdir(exist_ok=True,parents=True);ident='PiBalatroLadder-'+uuid.uuid4().hex[:12];d=store.safe(APP/ident)
 d.mkdir();(d/'1').mkdir();(R/'bin').mkdir(exist_ok=True);(R/'logs').mkdir(exist_ok=True)
 for k,b in files.items():
  if b is not None:store.put(d/k,b)
 check(store.capture(d)[1]==man,'incomplete isolated copy')
 store.put(META,store.encode(dict(identity=ident,candidate=h,source=man,formal=s.gate_count(4,h))))
 store.put(R/'protocol60.json',store.encode(dict(previous_quota=28,minimum=24,n=40,gate_unchanged=True,ordinary_fresh_attempts_only=True,original_read_only=True)))
 print('new native copy:',d,'pinned',h[:16],flush=True)
def cmdrows():
 return list(csv.reader(subprocess.check_output([Path(os.environ['SystemRoot'])/'System32/tasklist.exe','/FO','CSV','/NH']).decode('mbcs',errors='replace').splitlines()))
def pidfile():return R/'pid.json'
def executable_of(pid):
 K=ctypes.windll.kernel32;K.OpenProcess.restype=ctypes.c_void_p
 h=K.OpenProcess(0x1000,False,int(pid))
 if not h:return None
 try:
  b=ctypes.create_unicode_buffer(32768);n=ctypes.c_uint(len(b))
  ok=K.QueryFullProcessImageNameW(ctypes.c_void_p(h),0,b,ctypes.byref(n))
  return Path(b.value).resolve() if ok else None
 finally:K.CloseHandle(ctypes.c_void_p(h))
def live():
 if not pidfile().exists():return False
 return executable_of(read(pidfile())['pid'])==(R/'bin/PiLadderNative.exe').resolve()
def build():
 check(not live(),'never rebuild a running executable')
 bdir=R/'bin';exe=bdir/'PiLadderNative.exe'
 for k in orig.DLLS:
  a=GAME.parent/k
  if a.is_file() and not (bdir/k).exists():shutil.copyfile(a,bdir/k)
 conf="""
do local old=love.conf;love.conf=function(t) old(t);local id=assert(os.getenv('COPY_ID'));assert(id:match('^PiBalatroLadder%-%x+$'));t.identity=id;t.console=false;t.window.title='Balatro - private ladder copy';t.window.width=760;t.window.height=480;t.window.fullscreen=false end end
"""
 guard="""assert(love.filesystem.getIdentity()==os.getenv('COPY_ID') and love.filesystem.getSaveDirectory():gsub('\\\\\\\\','/'):lower()==os.getenv('COPY_DIR'):lower(), 'wrong private identity')\n""".replace('\\\\\\\\','\\\\')
 # Use the game's own win, save, unlock and Steam code, unchanged. In particular never call a platform achievement writer.
 visible=(ROOT/'native_visible.lua').read_text(encoding='utf8')
 src=orig.hook();a=src.index('local fs=love.filesystem');src=src[:a]+(ROOT/'copy_hook.lua').read_text(encoding='utf8').replace('--[[PUBLIC_READER]]',visible)
 src=src.replace('--[[DECK_VIEW]]',(ROOT/'native_deck_view.lua').read_text(encoding='utf8'))
 with zipfile.ZipFile(GAME) as z,GAME.open('rb') as fp:
  check(z.read('globals.lua').startswith(b"VERSION = '1.0.1o'"),'version unsupported')
  prefix=fp.read(min(i.header_offset for i in z.infolist()));tmp=exe.with_suffix('.new')
  with tmp.open('wb') as f:
   f.write(prefix)
   with zipfile.ZipFile(f,'w') as dst:
    for entry in z.infolist():
     data=z.read(entry)
     if entry.filename=='conf.lua':data+=conf.encode()
     if entry.filename=='main.lua':data=guard.encode()+data+b'\n'+src.encode()
     dst.writestr(entry,data)
 os.replace(tmp,exe);return exe
def launch(stake=4,back='b_plasma',hand_drag=False):
 if not META.exists():create()
 s,st,h=pinned();m,d=target();check(m['candidate']==h,'candidate changed')
 if back!='b_plasma':
  from achievement_decks import stage_path
  if back=='b_checkered' and stake==8 and not (stage_path(back,stake)/'native-win.json').is_file():
   from specialist_exam import gold_certificate
   cert=gold_certificate()
   check(cert is not None and cert[0]>=24,'original Checkered Gold replay needs a passed formal gate')
  else:
   from achievement_gate import certified
   wins,_,_=certified(back,stake);check(wins>=24,'deck-specific formal gate not passed')
 elif stake!=4:
  check(5<=stake<=8,'unknown ladder stake')
  s=store.Store(d,R/'ladder');stage=s.stage(stake)
  s.authorize_native(stake,read(stage/'protocol.json')['candidate_sha256'])
 check(counter()==m['source'],'source changed: stop without touching it')
 check(not live(),'our instance is already at the current decision')
 others=cmdrows();check(not any(r and r[0].lower() in ('balatro.exe','piladdernative.exe','piladdermanual.exe','pibalatroprobe.exe') for r in others),'user or another game instance is running; not attaching')
 # Fail closed on ambiguous action. Resume an actual played run only from its latest native autosave.
 if (d/'request').exists() or (d/'ready').exists():raise RuntimeError('unacknowledged protocol; do not replay actions')
 exe=build()
 for nm in ('stop','fatal','startup','copydiag'):
  f=d/nm
  if f.exists():f.unlink()
 env={k:v for k,v in os.environ.items() if k in ('SystemRoot','WINDIR','APPDATA','LOCALAPPDATA','USERPROFILE','TEMP','TMP','PATH','ProgramFiles','ProgramFiles(x86)','ProgramW6432','SystemDrive')}
 if hand_drag:env['COPY_HAND_DRAG']='1'
 env.update(COPY_ID=m['identity'],COPY_DIR=d.as_posix(),COPY_BACK=back,COPY_STAKE=str(stake),LOVELY_MOD_DIR=str(R/'no-mods'),AZB_UNLOCK_ALL='0',AZB_ALLOW_EVAL='0')
 logfile=R/'logs'/('game-'+uuid.uuid4().hex[:8]+'.log')
 with logfile.open('wb') as log:
  proc=subprocess.Popen([exe],cwd=exe.parent,stdout=log,stderr=log,stdin=subprocess.DEVNULL,env=env)
 write(pidfile(),dict(pid=proc.pid,log=logfile.name,stake=stake,back=back));t=time.monotonic()+21
 while not (d/'startup').exists():
  if (d/'fatal').exists():raise ValueError(store.read(d/'fatal').decode('utf8','replace')[:640])
  check(proc.poll() is None and time.monotonic()<t,'startup failed: '+str(proc.poll()));time.sleep(.08)
 print('native started',store.read(d/'startup').decode()[:220],flush=True)
def call(cmd,timeout=42):
 m,d=target();check(live(),'private game not running')
 check(cmd in ('continue','start_stage','state','achievements','new_after_loss','close') or re.fullmatch(r'act [a-z_]+(?: [0-9]+){0,2}',cmd),'unsupported command')
 if (d/'fatal').is_file():raise RuntimeError('native fatal: '+store.read(d/'fatal').decode('utf8','replace')[:650])
 check(not (d/'request').exists() and not (d/'ready').exists(),'unacknowledged command')
 store.put(d/'next',cmd.encode('ascii'));(d/'next').rename(d/'request')
 return receive(timeout)
def receive(timeout=75):
 _,d=target();elapsed=0.;tick=time.monotonic()
 while not (d/'ready').exists():
  if (d/'fatal').is_file():raise RuntimeError('native fatal: '+store.read(d/'fatal').decode('utf8','replace')[:750])
  now=time.monotonic();elapsed+=min(.30,now-tick);tick=now
  if elapsed>timeout or not live():
   diag=(d/'copydiag').read_text(encoding='utf8') if (d/'copydiag').is_file() else ''
   raise RuntimeError('no stable reply, no replay; '+diag[:450])
  time.sleep(.013)
 ret=json.loads(store.read(d/'reply'))
 for f in (d/'ready',d/'reply'):
  for j in range(80):
   try:f.unlink();break
   except PermissionError:time.sleep(.014)
  else:raise RuntimeError('read reply, but mailbox cleanup failed (do not replay)')
 if isinstance(ret,dict) and 'error' in ret:raise RuntimeError(ret['error'])
 return ret
def stop():
 m,d=target()
 if not live():return
 (d/'stop').touch(exist_ok=True)
 for _ in range(100):
  if not live():return
  time.sleep(.09)
 # Only our attested private binary may be terminated in an unrecoverable vanilla error screen.
 if live():
  pid=read(pidfile())['pid'];subprocess.run([Path(os.environ['SystemRoot'])/'System32/taskkill.exe','/PID',str(pid),'/F'],check=True,stdout=subprocess.DEVNULL)
def safesummary():
 m,d=target();manifest=store.capture(d)[1];print('native:',manifest['inventory'],'original bytes unchanged:',counter()==m['source'])
if __name__=='__main__':
 import sys
 verb=sys.argv[1]
 if verb=='new':create()
 elif verb=='launch':launch()
 elif verb=='stop':stop()
 elif verb=='summary':safesummary()
 elif verb in ('state','continue','achievements','new_after_loss'):
  r=call(verb);print({k:r.get(k) for k in ('state','ante','round','deck','stake','money','chips','hands','discards','terminal','steam_ok','missing','error') if k in r},'legal',len(r.get('legal',[])))
 else:raise SystemExit('unknown')
