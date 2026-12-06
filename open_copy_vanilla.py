"""Open the earned private profile for manual play. Does not install a mod, inject a bot,
copy any save, or change the original Steam game. --prepare-only builds but does not start it.
"""
from pathlib import Path
import os,subprocess,zipfile,shutil,csv,sys
from copy_session import R,GAME,target,live,cmdrows,check
from ladder_native import DLLS
def build():
 m,d=target();bindir=R/'manual-game';bindir.mkdir(exist_ok=True)
 exe=bindir/'PiLadderManual.exe'
 for k in DLLS:
  src=GAME.parent/k
  if src.is_file() and not (bindir/k).exists():shutil.copyfile(src,bindir/k)
 ident=m['identity'];folder=d.as_posix()
 # Only personalize the LÖVE identity. No changes to actions, score, achievements, save/load or Steam.
 conf="""
do local prev=love.conf
love.conf=function(t)
  prev(t)
  t.identity='%s'
  t.window.title='Balatro - personal save COPY'
end end
""" % ident
 guard="assert(love.filesystem.getIdentity()=='%s' and love.filesystem.getSaveDirectory():gsub('\\\\','/'):lower()==[=[%s]=]:lower(), 'private profile required')\n" % (ident,folder)
 guard=guard.replace('==[=[','==([=[').replace(']=]:lower()',']=]):lower()')
 if exe.is_file():return exe
 tmp=exe.with_suffix('.partial')
 with zipfile.ZipFile(GAME) as src,GAME.open('rb') as inp,tmp.open('wb') as out:
  check(src.read('globals.lua').startswith(b"VERSION = '1.0.1o'"),'unverified game version')
  out.write(inp.read(min(i.header_offset for i in src.infolist())))
  with zipfile.ZipFile(out,'w') as dst:
   for entry in src.infolist():
    data=src.read(entry)
    if entry.filename=='conf.lua':data+=conf.encode()
    if entry.filename=='main.lua':data=guard.encode()+data
    dst.writestr(entry,data)
 os.replace(tmp,exe)
 # Check the manual copy has no programmatic input, no server and unchanged gameplay scripts.
 with zipfile.ZipFile(exe) as dst,zipfile.ZipFile(GAME) as src:
  check(dst.read('main.lua').endswith(src.read('main.lua')) and dst.read('conf.lua').startswith(src.read('conf.lua')),'wrong manual build')
  check(all(dst.getinfo(i.filename).CRC==i.CRC for i in src.infolist() if i.filename not in ('main.lua','conf.lua')),'unexpected rule change')
 return exe
if __name__=='__main__':
 check(not live() and not any(x and x[0].lower() in ('balatro.exe','piladdernative.exe','piladdermanual.exe','pibalatroprobe.exe') for x in cmdrows()),'close Balatro first')
 exe=build();print('Prepared:',exe,flush=True)
 if '--prepare-only' not in sys.argv:subprocess.run([exe],cwd=exe.parent,check=True)
