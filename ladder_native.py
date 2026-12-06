"""Unverified Windows / vanilla 1.0.1o-FULL only. Trusted foreground caller,
exclusive workspace, untouched licensed Steam installation and trusted local
AnteZero 0.2.0 sources required. No CLI. Verified simulation gate and candidate hash
required BEFORE entering. No submission, network RPC or mod loader.
Uses an identity-local single-request mailbox instead of a listening port.
The original engine must accept the nested identity under Windows APPDATA;
refuse other workspace layouts. No fallback to a roaming save or patched game.
Only enters a fresh black Plasma continue. Never restart from a backup: retry
in the same process with retry_loss(). Evidence requires independent post-close
verification of the private profile. Do not expose native_dir to the policy.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import uuid
import zipfile

import ladder_store as store

ROOT = Path(__file__).resolve().parent / '.runtime'
AZ = ROOT / 'antezero/antezero-0.2.0/mod/src'
DLLS = ('love.dll', 'lua51.dll', 'SDL2.dll', 'OpenAL32.dll', 'mpg123.dll',
        'msvcp120.dll', 'msvcr120.dll', 'https.dll', 'luasteam.dll',
        'steam_api64.dll', 'steam_appid.txt')
OPS = frozenset('select skip reroll_boss play discard use sell_joker sell_consumable buy buy_use redeem open reroll end_shop cash_out pick skip_pack'.split())


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def path(p):
    p = Path(p)
    require(p.is_absolute() and not any(':' in x or x.endswith((' ', '.')) or
            x in ('.', '..') for x in p.parts[1:]), 'unsafe path')
    require(not str(p).startswith('\\\\'), 'local drive required')
    return store.safe(p).resolve()


def disjoint(a, b):
    require(not a.is_relative_to(b) and not b.is_relative_to(a), 'overlapping paths')


def part(s, a, b):
    require(s.count(a) == s.count(b) == 1, 'unsupported AnteZero branch')
    i, j = s.index(a), s.index(b)
    require(i < j, 'unsupported source order')
    return s[i:j]


# No full AZB core, server, state oracle, bot, injector or seeded starter loaded.
def hook():
    def src(k):
        return store.read(AZ / (k + '.lua')).decode('utf8')
    core, act = src('core'), src('act')
    return '\ndo\nlocal AZB = {}\nlocal json=(function()\n' + src('json') + '\nend)()\n' + ''.join((
        part(core, 'function AZB.is_pack_state', '-- Port of H.rebase'),
        part(core, 'function AZB.stable_state', 'function AZB.locks'),
        part(core, 'function AZB.quiet_now', 'function AZB.diagnostics'),
        'function AZB.rebase() end\nfunction AZB.mark_action() end\n',
        part(act, 'local function fail', 'function AZB.start'),
        part(act, 'local S\n', '-- Scenario injection'), src('legal'), LUA))


LUA = r'''
local fs=love.filesystem
local function name()
  for k,v in pairs(G.STATES) do if v==G.STATE then return k end end
end
AZB.vanilla_state_name=name
function AZB.opened_booster_kind()
  return ({PLANET_PACK='Celestial',BUFFOON_PACK='Buffoon',STANDARD_PACK='Standard',
           TAROT_PACK='Arcana',SPECTRAL_PACK='Spectral'})[name()]
end
local won_ui=false
local win0=assert(win_game)
win_game=function(...)
  local result=win0(...);won_ui=true;return result
end
local load0,update0=love.load,love.update
love.load=function(...)
  load0(...)
  if G.STEAM then G.STEAM:shutdown(); G.STEAM=nil end
  assert(VERSION=='1.0.1o-FULL' and _RELEASE_MODE and not SMODS and not BB_SETTINGS)
end
local pending,phase,quiet,started=nil,nil,0,false
local function check()
  local g=G.GAME
  assert(tostring(G.SETTINGS.profile)=='1' and not G.F_NO_SAVING and not G.STEAM)
  assert(not g.seeded and not g.challenge and g.stake==4 and g.selected_back.effect.center.key=='b_plasma')
end
local function area(a)
  local t={}
  for i,c in ipairs(a and a.cards or {}) do
    if c.facing~='front' or c.sprite_facing~='front' or c.ability.wheel_flipped then t[i]={hidden=true}
    else
      t[i]={key=c.config.center.key,cost=c.cost,debuff=c.debuff or false}
      if c.config.center.key~='m_stone' then t[i].rank=c.base.value;t[i].suit=c.base.suit end
    end
  end
  return t
end
local function view()
  check()
  local g=G.GAME
  local terminal=(G.STATE==G.STATES.GAME_OVER and 'lost') or (won_ui and g.won and 'won') or nil
  local codes=terminal and {} or AZB.legal_codes()
  local v={state=name(),terminal=terminal,ante=g.round_resets.ante,round=g.round,deck='b_plasma',stake=g.stake,
           chips=g.chips,money=g.dollars,blind=g.blind and g.blind.chips,
           hands=g.current_round.hands_left,discards=g.current_round.discards_left,legal=codes}
  if G.STATE==G.STATES.SHOP then v.shop=area(G.shop_jokers);v.vouchers=area(G.shop_vouchers);v.boosters=area(G.shop_booster) end
  if AZB.is_pack_state() then v.pack=area(G.pack_cards) end
  v.hand=(G.STATE==G.STATES.SELECTING_HAND or AZB.is_pack_state()) and area(G.hand) or {}; v.jokers=area(G.jokers); v.consumables=area(G.consumeables)
  -- Do not turn target-legality queries into a face-down card oracle.
  local hidden=false
  for _,t in ipairs({v.hand,v.jokers,v.consumables,v.shop or {},v.pack or {}}) do for _,c in ipairs(t) do hidden=hidden or c.hidden end end
  if hidden then
    local filtered={}; for _,code in ipairs(codes) do
      if not (code:match('^use ') or code:match('^pick ') or code:match('^buy_use ') or code:match('^sell_')) then filtered[#filtered+1]=code end
    end;v.legal=filtered
  end
  return v
end
local function answer(data)
  assert(fs.write('reply',json.encode(data)));assert(fs.write('ready','1'))
  pending=nil;phase=nil;quiet=0
end
local map={select='select_blind',skip='skip_blind',buy_use='buy_and_use'}
local function action(code)
  local legal=false
  for _,k in ipairs(AZB.legal_codes()) do if k==code then legal=true; break end end
  assert(legal and not G.GAME.won and G.STATE~=G.STATES.GAME_OVER)
  local op,x,y=code:match('^([a-z_]+)%s*(%d*)%s*(%d*)$')
  local a={type=map[op] or op}; local mask
  if op=='play' or op=='discard' then mask=tonumber(x)
  elseif x~='' then a.index=tonumber(x)+1;mask=tonumber(y) end
  if mask then a.cards={};for i=1,32 do if mask%2==1 then table.insert(a.cards,i) end; mask=math.floor(mask/2) end end
  return a
end
local nextact
love.update=function(dt)
  update0(dt)
  if fs.getInfo('stop') then love.event.quit(0);return end
  if not pending and fs.getInfo('request') then
    pending=assert(fs.read('request'));assert(fs.remove('request'));quiet=0
  end
  if not pending then return end
  if pending=='continue' and not started then
    if G.STAGE~=G.STAGES.MAIN_MENU or not G.MAIN_MENU_UI then return end
    assert(tostring(G.SETTINGS.profile)=='1' and G.FUNCS.can_continue({config={func=true}}))
    local s=G.SAVED_GAME
    assert(s.BACK.key=='b_plasma' and s.GAME.stake==4 and s.GAME.round==0 and s.GAME.round_resets.ante==1 and not s.GAME.seeded and not s.GAME.challenge and not s.GAME.won)
    started=true; phase='fresh'; G.FUNCS.start_run(nil,{savetext=s});return
  end
  assert(started)
  if phase=='setup' then
    if not G.OVERLAY_MENU or G.SETTINGS.current_setup~='New Run' then return end
    assert(G.SETTINGS.current_setup=='New Run' and not G.run_setup_seed and not G.forced_seed and not G.forced_stake and not G.challenge_tab)
    assert(G.PROFILES[G.SETTINGS.profile].MEMORY.stake==4 and G.GAME.viewed_back.effect.center.key=='b_plasma')
    G.FUNCS.start_setup_run({config={}});phase='fresh';return
  end
  if phase=='fresh' and G.STATE~=G.STATES.BLIND_SELECT then return end
  local terminal=G.GAME and (won_ui or G.STATE==G.STATES.GAME_OVER) and G.OVERLAY_MENU
  if G.GAME and G.GAME.won and not terminal then return end
  if not terminal and not AZB.quiet_now() then quiet=0;return end
  quiet=quiet+1;if quiet<3 then return end
  quiet=0;check()
  if phase=='fresh' then assert(G.GAME.round==0 and G.GAME.round_resets.ante==1);answer(view())
  elseif phase=='send' then AZB.act_main(nextact);phase='result'
  elseif phase=='result' or pending=='az_state' then answer(view())
  elseif pending=='new_after_loss' then
    assert(terminal and not won_ui and G.STATE==G.STATES.GAME_OVER)
    G.FUNCS.notify_then_setup_run({config={id='from_game_over'}});phase='setup'
  else
    assert(not terminal);nextact=action(assert(pending:match('^az_act (.+)$')))
    if AZB.act_prepare(nextact) then phase='send' else AZB.act_main(nextact);phase='result' end
  end
end
end
'''


def _build(game, dest):
    for k in DLLS:
        f = path(game.parent / k)
        if f.exists():
            shutil.copyfile(f, dest / k)
    exe = dest / 'PiLadderNative.exe'
    conf = r'''
local c0=love.conf
love.conf=function(t)
  c0(t)
  local app=love.filesystem.getAppdataDirectory():gsub('\\','/'):gsub('/$','')
  local id=assert(os.getenv('LADDER_ID'))
  assert((app..'/'..id):lower()==os.getenv('LADDER_SAVE'):lower(),'unsupported private identity layout')
  t.identity=id;t.console=false
end
'''
    guard = "assert(love.filesystem.getIdentity()==os.getenv('LADDER_ID') and love.filesystem.getSaveDirectory():gsub('\\\\','/'):lower()==os.getenv('LADDER_SAVE'):lower(),'private identity required')\n"
    with zipfile.ZipFile(game) as z, game.open('rb') as fp, exe.open('xb') as out:
        names = z.namelist()
        require(len(names) == len(set(names)) and {'main.lua','conf.lua','globals.lua'} <= set(names), 'unsupported exe')
        require(z.read('globals.lua').startswith(b"VERSION = '1.0.1o'"), 'wrong game version')
        main = z.read('main.lua')
        require(all(x not in main for x in (b'SMODS', b'PI_PROBE', b'LADDER_', b'BALATROBOT')), 'original exe required')
        prefix = fp.read(min(i.header_offset for i in z.infolist()))
        require(prefix.startswith(b'MZ'), 'expected fused Windows executable')
        out.write(prefix)
        with zipfile.ZipFile(out, 'w') as dst:
            for i in z.infolist():
                b = z.read(i)
                if i.filename == 'conf.lua': b += conf.encode()
                if i.filename == 'main.lua': b = guard.encode() + b + hook().encode()
                dst.writestr(i,b)
    return exe


class NativeSession:
    def __init__(self, stage_dir, expected_stake, *, candidate_sha256, game_exe=None):
        require(type(expected_stake) is int and expected_stake == 4, 'only black stake continue supported')
        require(type(candidate_sha256) is str and re.fullmatch(r'[a-f0-9]{64}',candidate_sha256),'pin a tested candidate')
        self.candidate_sha256=candidate_sha256
        self.stage = Path(stage_dir)
        self.game = game_exe
        self.proc = None
        self.used = False

    def __enter__(self):
        require(os.name == 'nt' and not self.used, 'requires unused Windows session')
        self.used = True
        root = path(ROOT)
        guard=store.Store(Path(os.environ['APPDATA'])/'Balatro',root/'ladder_private')
        guard.authorize_native(4,self.candidate_sha256)
        stage = self.stage
        require(stage.is_absolute() and stage.is_relative_to(root) and stage != root, 'stage outside runtime')
        stage = path(stage)
        require(stage.is_relative_to(root) and stage != root,'resolved stage outside runtime')
        game = path(self.game or os.environ['LADDER_OWNED_EXE'])
        require(game.name.lower() == 'balatro.exe', 'expected original licensed exe')
        disjoint(game.parent,stage)
        app = path(os.environ['APPDATA']); require(root.is_relative_to(app), 'workspace must be beneath APPDATA')
        disjoint(root, app/'Balatro')
        base = path(root/'native-ladder'); disjoint(base,stage); disjoint(base,game.parent); disjoint(stage,path(AZ))
        # Refuse any existing game/probe, do not terminate or attach to it.
        system = Path(os.environ['SystemRoot'])/'System32'
        rows = list(csv.reader(subprocess.check_output([system/'tasklist.exe','/FO','CSV','/NH']).decode('mbcs',errors='replace').splitlines()))
        require(any(len(r)>=5 for r in rows) and not any(r and r[0].casefold() in
                {'balatro.exe','pibalatroprobe.exe','piladdernative.exe'} for r in rows), 'process inventory unavailable or game running')
        for k in store.FILES:
            require(path(stage/k).stat().st_nlink == 1, 'expected detached copy')
        files, manifest = store.capture(stage)
        pinned=json.loads(store.read(guard.stage(4)/'before/manifest.json'))
        require(manifest==pinned,'stage must match the pinned backup, not a replacement run')
        inv = manifest['inventory']; saved = store._table(files['1/save.jkr'])['GAME']
        require(inv['profile']=='1' and inv['run']==dict(back='b_plasma',stake=4,ante=1) and saved['round']==0 and
                not any(saved.get(k) for k in ('seeded','challenge','won')), 'not fresh ordinary black Plasma save')
        self._before = inv['plasma_wins']
        self._won = self._closed_ok = False
        store._table(files['1/meta.jkr'])
        base.mkdir(exist_ok=True)
        work = base/uuid.uuid4().hex; work.mkdir(); bindir=work/'bin'; bindir.mkdir()
        self.native_dir = work/'identity'; self.native_dir.mkdir(); (self.native_dir/'1').mkdir()
        for k,v in files.items(): store.put(self.native_dir/k,v)
        exe = _build(game,bindir)
        for k in ('Mods','tmp','local'): (work/k).mkdir()
        env = {k:os.environ[k] for k in ('SystemRoot','WINDIR','APPDATA','USERPROFILE') if k in os.environ}
        env.update(PATH=str(system), TEMP=str(work/'tmp'), TMP=str(work/'tmp'), LOCALAPPDATA=str(work/'local'),
                   LADDER_ID=self.native_dir.relative_to(app).as_posix(), LADDER_SAVE=self.native_dir.as_posix(),
                   LOVELY_MOD_DIR=str(work/'Mods'), AZB_ALLOW_SAVES='1', AZB_UNLOCK_ALL='0', AZB_ALLOW_EVAL='0')
        # Same snapshot cannot launch again, even if caller duplicates its directory.
        # Exclusive receipt remains after startup failure; no automatic retry.
        store.put(base/('used-'+hashlib.sha256(files['1/save.jkr']).hexdigest()),work.name.encode())
        self.proc = subprocess.Popen([exe], cwd=bindir, env=env, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            self.startup = self._call('continue')
            require(self.startup['state']=='BLIND_SELECT' and self.startup['round']==0 and self.startup['ante']==1,'unexpected startup')
        except BaseException:
            self.close();raise
        return self

    def _call(self, cmd):
        require(cmd in ('continue', 'az_state', 'new_after_loss') or (cmd.startswith('az_act ') and
                re.fullmatch(r'[a-z_]+(?: [0-9]+){0,2}',cmd[7:]) and cmd[7:].split()[0] in OPS), 'unsupported request')
        require(self.proc is not None and self.proc.poll() is None, 'not running')
        d = self.native_dir
        try:
            store.put(d/'next',cmd.encode('ascii'));(d/'next').rename(d/'request')
            deadline = time.monotonic()+75
            while not (d/'ready').exists():
                require(time.monotonic()<deadline and self.proc.poll() is None, 'private game timed out or exited')
                time.sleep(.04)
            data = json.loads(store.read(d/'reply'));(d/'reply').unlink();(d/'ready').unlink()
            require(data['stake']==4 and data['deck']=='b_plasma' and isinstance(data['legal'],list), 'unexpected reply')
            if data.get('terminal') == 'won': self._won = True
            return data
        except BaseException:
            self.close();raise

    def inspect(self):
        return self._call('az_state')

    def act(self, code):
        require(type(code) is str and len(code)<=48 and re.fullmatch(r'[a-z_]+(?: [0-9]+){0,2}',code)
                and code.split()[0] in OPS, 'invalid public action')
        require(code in self.inspect()['legal'], 'action not currently legal')
        return self._call('az_act '+code)

    def retry_loss(self):
        require(self.inspect().get('terminal')=='lost', 'normal loss required')
        return self._call('new_after_loss')

    def close(self):
        if self.proc is not None:
            p,self.proc = self.proc,None
            if p.poll() is None:
                try:
                    store.put(self.native_dir/'stop',b'1');p.wait(timeout=12)
                finally:
                    if p.poll() is None: p.terminate();p.wait(timeout=10)
            require(p.returncode==0,'unclean isolated exit; do not accept evidence')
            self._closed_ok = True

    def win_evidence(self):
        """After clean close only. Corroborates callback with persisted Plasma counts."""
        require(self.proc is None and self._closed_ok and self._won,'no closed native win')
        _,m = store.capture(self.native_dir)
        after = m['inventory']['plasma_wins']; expected = dict(self._before); expected['4'] += 1
        require(m['inventory']['profile']=='1' and after==expected,'native win count not corroborated')
        return dict(deck='b_plasma',stake=4,before=self._before['4'],after=after['4'])

    def __exit__(self,*exc):
        self.close()
