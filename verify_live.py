"""Windows: round trip the owned game and copied profile, never launch the installed exe.
All executable assets and copied user data are private/ignored. No Steam stats for probe actions.
"""
import argparse, concurrent.futures, hashlib, io, itertools, json, os, random
from pathlib import Path
import shutil, socket, subprocess, time, traceback, urllib.request, uuid, zipfile

ROOT = Path(__file__).resolve().parent
PRIVATE = ROOT / ".runtime" / "native"
REPORT = ROOT / "runs" / "verify.json"
MODS = {
    "smods": "https://codeload.github.com/Steamodded/smods/zip/refs/tags/1.0.0-beta-1503a",
    "balatrobot": "https://codeload.github.com/coder/balatrobot/zip/refs/tags/v1.5.2",
    "lovely": "https://github.com/ethangreen-dev/lovely-injector/releases/download/v0.9.0/lovely-x86_64-pc-windows-msvc.zip",
}
# Fails before game startup if the engine selected anything except the new private identity.
GUARD = r'''
do
   local dir = love.filesystem.getSaveDirectory():gsub('\\','/'):lower()
   local expected = assert(os.getenv('PI_PROBE_SAVE')):gsub('\\','/'):lower()
   assert(dir == expected and love.filesystem.getIdentity() == os.getenv('PI_PROBE_ID'),
      'ABORT: save directory is '..dir..', expected '..expected)
end
'''
HOOK = r'''
do
   local load0, update0 = love.load, love.update
   love.load = function(...)
      load0(...)
      -- Start through the normal licensed Steam initialization; disconnect this private
      -- process before any probe moves. Steam Cloud does not map its private identity.
      if G.STEAM then G.STEAM:shutdown(); G.STEAM = nil end
      love.filesystem.write('verify.ready', love.filesystem.getSaveDirectory())
   end
   love.update = function(dt)
      update0(dt)
      if love.filesystem.getInfo('verify.stop') then love.event.quit(0); return end
      if love.filesystem.getInfo('verify.continue') and G.STAGE == G.STAGES.MAIN_MENU and G.MAIN_MENU_UI then
         assert(tostring(G.SETTINGS.profile) == '1', 'unexpected profile')
         assert(G.FUNCS.can_continue({config={func=true}}) and G.SAVED_GAME, 'no native continue')
         love.filesystem.remove('verify.continue')
         -- Vanilla saves predate Steamodded's hand-limit fields. Migrate ONLY missing
         -- fields in the isolated in-memory copy, to the actual vanilla/SMODS defaults.
         local params = assert(G.SAVED_GAME.GAME.starting_params)
         if params.play_limit == nil then params.play_limit = 5 end
         if params.discard_limit == nil then params.discard_limit = 5 end
         if not G.SAVED_GAME.SCORING_CALC then
            assert(G.SAVED_GAME.GAME.round == 0 and G.SAVED_GAME.BACK.key == 'b_plasma', 'vanilla migration only verified for a fresh Plasma run')
            G.SAVED_GAME.SCORING_CALC = SMODS.Scoring_Calculations.multiply:new():save()
            local rr=G.SAVED_GAME.GAME.round_resets
            if rr.free_rerolls==nil then rr.free_rerolls=0 end
            params.boosters_in_shop=params.boosters_in_shop or 2
            params.vouchers_in_shop=params.vouchers_in_shop or 1
            local cr=G.SAVED_GAME.GAME.current_round
            if type(cr.voucher)=='string' then local k=cr.voucher; cr.voucher={k,spawn={[k]=true}} end
            for _,h in pairs(G.SAVED_GAME.GAME.hands) do if h.played_this_ante==nil then h.played_this_ante=0 end end
            for _, area in pairs(G.SAVED_GAME.cardAreas) do
               local cfg = area.config
               if not cfg.card_limits then
                  local n = assert(cfg.card_limit)
                  cfg.card_limits = {base=n,mod=0,total_slots=n,extra_slots=0,extra_slots_used=0,old_slots=n}
                  cfg.card_limit=nil
               end
               for _, card in pairs(area.cards) do
                  assert(not card.edition and not card.seal, 'non-base card outside migration scope')
                  card.ability.card_limit=card.ability.card_limit or 0
                  card.ability.extra_slots_used=card.ability.extra_slots_used or 0
                  for _,k in ipairs({'x_chips','mult','x_mult','h_chips','h_x_chips','h_mult','h_x_mult','h_dollars','p_dollars','repetitions'}) do
                     local key='perma_'..k
                     if card.ability[key]==nil then card.ability[key]=0 end
                  end
               end
            end
         end
         G.FUNCS.start_run(nil, {savetext=G.SAVED_GAME})
      end
   end
end
'''
CONF = r'''
do
   local orig = love.conf
   love.conf = function(t)
      orig(t)
      local name = assert(os.getenv('PI_PROBE_ID'))
      assert(name:match('^PiBalatroProbe%-%x+$'))
      t.identity = name
      t.window.title = 'Balatro isolated verification'
      t.window.width = 640; t.window.height = 400; t.window.fullscreen = false
      t.console = false
   end
end
'''

def get_vendor(item):
    k,url = item
    cache = PRIVATE / "vendor" / (k + "-" + hashlib.sha256(url.encode()).hexdigest()[:8] + ".zip")
    cache.parent.mkdir(exist_ok=True, parents=True)
    if not cache.is_file():
        with urllib.request.urlopen(url,timeout=35) as r: data = r.read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if z.testzip(): raise ValueError("bad archive: "+k)
        cache.write_bytes(data)
    return k,cache

def install(game, work):
    bindir, mods = work/"bin",work/"Mods"
    bindir.mkdir(parents=True);mods.mkdir()
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        archives = dict(pool.map(get_vendor,MODS.items()))
    for name,archive in archives.items():
        with zipfile.ZipFile(archive) as z:
            for i in z.infolist():
                if i.is_dir():continue
                pp=Path(i.filename)
                if pp.is_absolute() or ".." in pp.parts: raise ValueError("unsafe vendor path")
                if name=="lovely":
                    if pp.name.lower() not in ("version.dll","winmm.dll"):continue
                    dest=bindir/pp.name
                else:
                    dest=mods/name/Path(*pp.parts[1:])
                    if name=="balatrobot" and not (pp.name in ("balatrobot.lua","balatrobot.json") or "/src/lua/" in i.filename):continue
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(z.read(i))
    if not any((bindir/k).exists() for k in ("version.dll","winmm.dll")):raise ValueError("missing Lovely loader")
    for file in game.parent.iterdir():
        if file.name.lower() in ("love.dll","lua51.dll","sdl2.dll","openal32.dll","mpg123.dll","msvcp120.dll","msvcr120.dll","https.dll","luasteam.dll","steam_api64.dll","steam_appid.txt"):
            shutil.copyfile(file,bindir/file.name)
    exe=bindir/"PiBalatroProbe.exe"
    # Two tiny sandbox-only additions to the user's local LÖVE archive. No game rules changed.
    with zipfile.ZipFile(game) as src,game.open("rb") as fp,exe.open("wb") as out:
        out.write(fp.read(min(e.header_offset for e in src.infolist())))
        with zipfile.ZipFile(out,"w") as dst:
            for entry in src.infolist():
                data=src.read(entry)
                if entry.filename=="conf.lua":data+=("\n"+CONF).encode()
                if entry.filename=="main.lua":data=GUARD.encode()+b"\n"+data+b"\n"+HOOK.encode()
                dst.writestr(entry,data)
    return exe,mods

def hashes(base):
    return {p.relative_to(base).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [base/"settings.jkr",*(base/str(i)/f for i in (1,2) for f in ("save.jkr","meta.jkr","profile.jkr"))] if p.exists()}

def wait(fn,timeout=38):
    t=time.monotonic();why=None
    while time.monotonic()-t<timeout:
        try:
            v=fn()
            if v:return v
        except (ConnectionError,TimeoutError,OSError) as e:why=e
        time.sleep(.15)
    raise TimeoutError("condition not reached"+(": "+str(why) if why else ""))

def cards(s,area):return (s.get(area) or {}).get("cards") or []

def hand_score(hand,ix):
    # Visible vanilla ranks only, sufficient for a fresh profile's first small blind smoke test.
    from collections import Counter
    vals=[hand[i].get("value",{}) for i in ix]
    ranks=["23456789TJQKA".find(str(v.get("rank","?")))+2 for v in vals]
    counts=Counter(ranks); m=sorted(counts.values(),reverse=True)
    chips=lambda r: 11 if r==14 else min(10,r)
    flush=len(vals)==5 and len({v.get("suit") for v in vals})==1
    straight=len(counts)==5 and (max(ranks)-min(ranks)==4 or set(ranks)=={14,2,3,4,5})
    if straight and flush:c,b,sc=100,8,ranks
    elif m[0]==4:c,b,sc=60,7,[r for r in ranks if counts[r]==4]
    elif m==[3,2]:c,b,sc=40,4,ranks
    elif flush:c,b,sc=35,4,ranks
    elif straight:c,b,sc=30,4,ranks
    elif m[0]==3:c,b,sc=30,3,[r for r in ranks if counts[r]==3]
    elif m[:2]==[2,2]:c,b,sc=20,2,[r for r in ranks if counts[r]==2]
    elif m[0]==2:c,b,sc=10,2,[r for r in ranks if counts[r]==2]
    else:c,b,sc=5,1,[max(ranks)]
    return ((c+b+sum(map(chips,sc)))//2)**2

def shop_signature(s):
    return {a:[(c.get("key"),c.get("cost",{}).get("buy"),c.get("modifier")) for c in cards(s,a)]
            for a in ("shop","vouchers","packs")}

def run(game):
    source=Path(os.environ['APPDATA'])/'Balatro'
    token=uuid.uuid4().hex[:12]
    identity="PiBalatroProbe-"+token
    save=source.parent/identity
    work=PRIVATE/token
    assert save.parent.resolve()==source.parent.resolve() and save != source
    before=hashes(source);report={"passed":False,"token":token,"steps":[],"mod_versions":["Lovely 0.9.0","Steamodded beta-1503a","BalatroBot 1.5.2"]}
    proc=None; log=None
    try:
        live = subprocess.run(['tasklist','/FI','IMAGENAME eq Balatro.exe','/FO','CSV','/NH'],capture_output=True,check=True)
        if b'"balatro.exe"' in live.stdout.lower(): raise RuntimeError('close the original game before the private Steam verification; no launch attempted')
        work.mkdir(parents=True,exist_ok=False)
        save.mkdir(exist_ok=False);(save/"1").mkdir()
        for k in ("settings.jkr","1/profile.jkr","1/meta.jkr","1/save.jkr"):
            shutil.copyfile(source/k,save/k)
            assert hashlib.sha256((save/k).read_bytes()).hexdigest()==before[k]
        exe,mods=install(game,work)
        with socket.socket() as sock: sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
        env=dict(os.environ, PI_PROBE_SAVE=str(save),PI_PROBE_ID=identity,LOVELY_MOD_DIR=str(mods),BALATROBOT_PORT=str(port),BALATROBOT_HOST="127.0.0.1",BALATROBOT_HEADLESS="1",BALATROBOT_FAST="1",BALATROBOT_AUDIO="0",BALATROBOT_DEBUG="0",SDL_AUDIODRIVER="dummy")
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        def rpc(method,params=None,timeout=8):
            body=json.dumps({"jsonrpc":"2.0","id":1,"method":method,"params":params or {}}).encode()
            if proc and proc.poll() is not None: raise RuntimeError("isolated game exited; see "+str(work))
            if log and b"Oops! The game crashed" in Path(log.name).read_bytes()[-90000:]:raise RuntimeError("isolated game crashed; see "+str(work))
            req=urllib.request.Request(f"http://127.0.0.1:{port}/",body,{"Content-Type":"application/json"})
            with opener.open(req,timeout=timeout) as resp: data=json.load(resp)
            if 'error' in data:raise ValueError(f"{method}: "+str(data['error']))
            return data['result']
        def boot(n):
            nonlocal proc,log
            for x in ("verify.stop","verify.ready","verify.continue"):(save/x).unlink(missing_ok=True)
            log=(work/f"process{n}.log").open("wb")
            si=subprocess.STARTUPINFO();si.dwFlags|=subprocess.STARTF_USESHOWWINDOW;si.wShowWindow=0
            proc=subprocess.Popen([str(exe),"--disable-console"],cwd=exe.parent,env=env,stdout=log,stderr=log,startupinfo=si)
            def ready():
                if proc.poll() is not None:raise RuntimeError(f"private game exited with {proc.returncode}; see {work}")
                if b"Oops! The game crashed" in (work/f"process{n}.log").read_bytes():raise RuntimeError(f"private game reported a crash; see {work}/process{n}.log")
                return (save/"verify.ready").exists() and rpc("health",timeout=2).get("status")=="ok"
            wait(ready)
            assert Path((save/"verify.ready").read_text()).resolve()==save.resolve()
            wait(lambda:rpc("gamestate")['state']=='MENU')
            (save/"verify.continue").touch()
            return wait(lambda:(v if (v:=rpc("gamestate"))["state"]!="MENU" else None))
        def stop():
            nonlocal proc,log
            if proc and proc.poll() is None:
                (save/"verify.stop").touch()
                try:proc.wait(5)
                except subprocess.TimeoutExpired:proc.terminate();proc.wait(5)
            proc=None
            if log:log.close();log=None
        s=boot(1)
        assert (s['deck'],s['stake'],s['ante_num'],s['round_num'],s['state'])==('PLASMA','BLACK',1,0,'BLIND_SELECT')
        report['startup']={k:s[k] for k in ('state','deck','stake','ante_num','round_num','money')}
        s=rpc('select');hand=cards(s,'hand')
        assert len(hand)==8 and s['round']['hands_left']==4
        report['steps'].append({"method":"select","visible_cards":len(hand),"target":s["blinds"]["small"]["score"]})
        while s['state']=='SELECTING_HAND' and len(report['steps'])<6:
            hand=cards(s,'hand')
            ix=max(itertools.chain.from_iterable(itertools.combinations(range(len(hand)),i) for i in range(1,6)),key=lambda ix:hand_score(hand,ix))
            prev=s['round']['chips']; expected=hand_score(hand,ix)
            s=rpc('play',{'cards':list(ix)})
            assert s['round']['chips']-prev==expected, 'plasma score did not match the visible vanilla hand'
            report['steps'].append({"method":"play","played":len(ix),"chips":s["round"]["chips"],"state":s["state"]})
        assert s['state']=='ROUND_EVAL',s['state']
        time.sleep(.7)
        s=rpc('cash_out');wait(lambda:rpc('gamestate')['state']=='SHOP')
        time.sleep(1.1);s=rpc('gamestate')
        sig=shop_signature(s)
        assert sig['shop'] and all(isinstance(cost,(int,float)) and cost>=0 for _,cost,_ in sig['shop'])
        report['shop']={"prices":[x[1] for x in sig['shop']],"money":s['money'],"visible_eternal":sum(isinstance(m,dict) and bool(m.get('eternal')) for _,_,m in sig['shop'])}
        wait(lambda:hashlib.sha256((save/"1/save.jkr").read_bytes()).hexdigest()!=before["1/save.jkr"])
        stop()
        s2=boot(2);wait(lambda:rpc('gamestate')['state']=='SHOP');time.sleep(.8);s2=rpc('gamestate')
        assert s2['state']=='SHOP' and (s2['money'],s2['round_num'],s2['ante_num'])==(s['money'],s['round_num'],s['ante_num']) and shop_signature(s2)==sig, 'reloaded state differed'
        report['cold_resume_match']=True
        report['passed']=True
    except Exception as exc:
        report['error']=str(exc);traceback.print_exc()
    finally:
        if proc and proc.poll() is None:
            (save/"verify.stop").touch()
            try:proc.wait(4)
            except subprocess.TimeoutExpired:proc.terminate();proc.wait(5)
        if log:log.close()
        after=hashes(source)
        report['changed_original_files']=[k for k in sorted(before.keys() | after.keys()) if before.get(k)!=after.get(k)]
        report['original_files_unchanged']=not report['changed_original_files']
        report['passed']=bool(report['passed'] and report['original_files_unchanged'])
        REPORT.parent.mkdir(exist_ok=True);REPORT.write_text(json.dumps(report,indent=2),encoding='utf8')
        print(json.dumps(report,indent=2),flush=True)
    return report['passed']

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--game',type=Path,required=True)
    raise SystemExit(0 if run(p.parse_args().game.resolve()) else 1)
