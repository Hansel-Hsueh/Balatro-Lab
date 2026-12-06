local fs=love.filesystem
local wanted=assert(tonumber(os.getenv('COPY_STAKE') or '4'))
local wanted_back=os.getenv('COPY_BACK') or 'b_plasma'
assert(wanted>=1 and wanted<=8 and math.floor(wanted)==wanted and wanted_back:match('^b_[a-z_]+$'))
local show=(function()
--[[PUBLIC_READER]]
end)()
local add_deck_view=(function()
--[[DECK_VIEW]]
end)()
local function name() for k,v in pairs(G.STATES) do if v==G.STATE then return k end end end
AZB.vanilla_state_name=name
function AZB.opened_booster_kind() return ({PLANET_PACK='Celestial',BUFFOON_PACK='Buffoon',STANDARD_PACK='Standard',TAROT_PACK='Arcana',SPECTRAL_PACK='Spectral'})[name()] end
local won=false
local win0=assert(win_game)
win_game=function(...) local r=win0(...);won=true;return r end
local load0,update0=love.load,love.update
local function private() assert(fs.getIdentity()==os.getenv('COPY_ID') and fs.getSaveDirectory():gsub('\\','/'):lower()==os.getenv('COPY_DIR'):lower(),'private identity required') end
local function eligible()
 private()
 local g=G.GAME
 assert(tostring(G.SETTINGS.profile)=='1' and not G.F_NO_SAVING and not G.F_NO_ACHIEVEMENTS and
        not G.PROFILES[G.SETTINGS.profile].all_unlocked and not g.seeded and not g.challenge and g.stake==wanted and g.selected_back.effect.center.key==wanted_back,'wrong run or not eligible')
end
local function platform()
 local ids={};local missing={};local ok=true;local api=G.STEAM and G.STEAM.userStats
 for i=1,31 do
  local k=string.format('BAL_%02d',i)
  local good,val=false,false
  if api then local status,a,b=pcall(api.getAchievement,k);good=status and a;val=b end
  if good then ids[k]=val and true or false;if not val then missing[#missing+1]=k end else ok=false end
 end
 return {steam_ok=ok and true or false,query_only=true,missing=missing,earned=ids}
end
love.load=function(...)
 private();load0(...);private()
 assert(VERSION=='1.0.1o-FULL' and _RELEASE_MODE and not SMODS and not BB_SETTINGS)
 -- Ordinary UI game-speed option, private copy only. Normal Steam bindings left intact.
 G.SETTINGS.GAMESPEED=4
 fs.write('startup',json.encode({identity=fs.getIdentity(),version=VERSION,steam=G.STEAM~=nil}))
end
local cmd,stage,nextact,quiet,started,serial,xframes=nil,nil,nil,0,false,0,0
local function answer(data)
 data.serial=serial;assert(fs.write('reply',json.encode(data)));assert(fs.write('ready','1'));cmd=nil;stage=nil;quiet=0
end
local function term()
 if won and G.GAME and G.GAME.won and G.OVERLAY_MENU then return 'won' end
 if G.STATE==G.STATES.GAME_OVER and G.OVERLAY_MENU then return 'lost' end
end
local function view()
 eligible();local terminal=term();local codes=terminal and {} or AZB.legal_codes()
 local v=show(G,codes,terminal)
 add_deck_view(v,G)
 -- Ordinary mouse-drag equivalents, offered only when the corresponding jokers are visible.
 local drag=not terminal and (#v.jokers>1) and (v.state=='SHOP' or v.state=='SELECTING_HAND' or v.state=='BLIND_SELECT' or v.state=='BUFFOON_PACK')
 if drag then for _,j in ipairs(v.jokers) do if j.hidden then drag=false end end end
 if drag then for i=1,#v.jokers do for z=1,#v.jokers do if i~=z then v.legal[#v.legal+1]=string.format('move_joker %d %d',i-1,z-1) end end end end
 if os.getenv('COPY_HAND_DRAG')=='1' and not terminal and v.state=='SELECTING_HAND' then
  for i=1,#v.hand do for j=1,#v.hand do if i~=j then
   v.legal[#v.legal+1]=string.format('move_hand %d %d',i-1,j-1)
  end end end
 end
 -- Additional basic counters a player has in the deck/run info or a shop tooltip.
 local g=G.GAME
 for i,b in ipairs(v.blinds) do
  local definition=G.P_BLINDS[b.key]
  if definition then
   b.target=get_blind_amount(g.round_resets.blind_ante or g.round_resets.ante)*definition.mult*g.starting_params.ante_scaling
   b.reward=(i==1 and g.modifiers.no_blind_reward and g.modifiers.no_blind_reward.Small) and 0 or definition.dollars
  end
 end
 v.pchance=g.probabilities and g.probabilities.normal or 1;v.bank=g.bankrupt_at or 0;v.interest_cap=g.interest_cap or 25
 v.base_hands=g.round_resets.hands;v.base_discards=g.round_resets.discards;v.cashout=g.current_round.dollars
 v.cash_limit=g.interest_cap or 25;v.played_hands={};for k,h in pairs(g.hands) do if h.visible then v.played_hands[k]=h.played_this_round or 0 end end
 return v
end
local function realact(c)
 local ok=false;local v=view()
 for _,k in ipairs(v.legal) do if k==c then ok=true;break end end;assert(ok,'not a visible legal action')
 local op,x,y=c:match('^([a-z_]+)%s*(%d*)%s*(%d*)$')
 local a={type=({select='select_blind',skip='skip_blind',buy_use='buy_and_use'})[op] or op};local mask
 if op=='move_joker' or op=='move_hand' then a.from=tonumber(x)+1;a.to=tonumber(y)+1
 elseif op=='play' or op=='discard' then mask=tonumber(x)
 elseif x~='' then a.index=tonumber(x)+1;mask=tonumber(y) end
 if mask and mask>0 then a.cards={};for i=1,32 do if mask%2==1 then a.cards[#a.cards+1]=i end;mask=math.floor(mask/2) end end
 return a
end
local function tick()
 if fs.getInfo('stop') then love.event.quit();return end
 if not cmd and fs.getInfo('request') then
  local pending=fs.read('request')
  if not pending or not fs.remove('request') then return end
  cmd=pending;quiet=0;stage=nil
 end
 if not cmd then return end
 xframes=xframes+1
 if xframes%28==1 then fs.write('copydiag',tostring(cmd)..' '..tostring(stage)..' '..tostring(name() or 'TRANSITION')..' '..tostring(G.STAGE)..' '..tostring(G.STATE_COMPLETE)..' overlay='..tostring(G.OVERLAY_MENU~=nil)) end
 if cmd=='achievements' then answer(platform());return end
 if cmd=='start_stage' and not started then
  if G.STAGE~=G.STAGES.MAIN_MENU or not G.MAIN_MENU_UI then return end
  assert((wanted>4 or wanted_back~='b_plasma') and tostring(G.SETTINGS.profile)=='1' and not G.PROFILES[G.SETTINGS.profile].all_unlocked)
  local can=G.FUNCS.can_continue({config={func=true}})
  if can then
   local s=assert(G.SAVED_GAME)
   assert(not s.GAME.seeded and not s.GAME.challenge)
   if s.BACK.key==wanted_back and s.GAME.stake==wanted and not s.GAME.won then
    started=true;stage='continuing';G.FUNCS.start_run(nil,{savetext=s});return
   end
   assert(s.GAME.won,'existing unfinished game belongs to another deck or stake')
  end
  assert(G.P_CENTERS[wanted_back].unlocked and get_deck_win_stake(wanted_back)>=wanted-1,'stake unavailable in run setup')
  started=true;stage='menu_new';G.FUNCS.setup_run({config={}});return
 end
 if cmd=='continue' and not started then
  if G.STAGE~=G.STAGES.MAIN_MENU or not G.MAIN_MENU_UI then return end
  assert(tostring(G.SETTINGS.profile)=='1' and G.FUNCS.can_continue({config={func=true}}),'no normal native Continue')
  local s=assert(G.SAVED_GAME)
  assert(s.BACK.key==wanted_back and s.GAME.stake==wanted and not s.GAME.seeded and not s.GAME.challenge and not s.GAME.won,'wrong Continue')
  started=true;stage='continuing';G.FUNCS.start_run(nil,{savetext=s});return
 end
 assert(started,'continue before playing')
 if stage=='menu_new' then
  if not G.OVERLAY_MENU then return end
  if G.SETTINGS.current_setup~='New Run' then
   local b=G.OVERLAY_MENU:get_UIE_by_ID('tab_but_'..localize('b_new_run'))
   if not b then return end
   assert(b.config.ref_table.tab_definition_function_args=='New Run')
   G.FUNCS.change_tab(b)
  end
  stage='setup';return
 end
 if stage=='setup' then
  if not G.OVERLAY_MENU or G.SETTINGS.current_setup~='New Run' then return end
  assert(not G.run_setup_seed and not G.forced_seed and not G.forced_stake and not G.challenge_tab)
  if G.GAME.viewed_back.effect.center.key~=wanted_back then
   for i,back in ipairs(G.P_CENTER_POOLS.Back) do
    if back.key==wanted_back and back.unlocked then G.FUNCS.change_viewed_back({to_key=i,to_val=back.name});break end
   end
  end
  assert(G.GAME.viewed_back.effect.center.key==wanted_back and wanted<=math.min(8,get_deck_win_stake(wanted_back)+1),'requested stake unavailable')
  if wanted~=G.PROFILES[G.SETTINGS.profile].MEMORY.stake then G.FUNCS.change_stake({to_key=wanted}) end
  assert(G.PROFILES[G.SETTINGS.profile].MEMORY.stake==wanted)
  G.FUNCS.start_setup_run({config={}});stage='fresh';return
 end
 if stage=='fresh' and G.STATE~=G.STATES.BLIND_SELECT then return end
 if G.GAME and G.GAME.won and not term() then return end
 if not term() and not AZB.quiet_now() then quiet=0;return end
 quiet=quiet+1;if quiet<3 then return end;quiet=0
 if stage=='continuing' or stage=='result' or stage=='fresh' or cmd=='state' then answer(view());return end
 if stage=='send' then AZB.act_main(nextact);stage='result';return end
 if cmd=='new_after_loss' then
  assert(term()=='lost' and not won);G.FUNCS.notify_then_setup_run({config={id='from_game_over'}});stage='setup';return
 end
 assert(not term());nextact=realact(assert(cmd:match('^act (.+)$')));serial=serial+1
 if AZB.act_prepare(nextact) then stage='send'
 else if AZB.act_needs_unhighlight(nextact) then AZB.act_unhighlight() end;AZB.act_main(nextact);stage='result' end
end
love.update=function(dt)
 -- Render fewer animation frames while waiting for this one UI action to settle.
 -- Never act during these updates; no change to scoring, stock, resources, RNG, win/achievement checks or save logic.
 local frames=(cmd and started and stage and not G.OVERLAY_MENU) and 6 or 1
 for i=1,frames do update0(math.min(dt,1/20)) end
 if fs.getInfo('stop') then love.event.quit();return end
 local ok,err=xpcall(tick,debug.traceback)
 if not ok then fs.write('fatal',tostring(err));cmd=nil;stage=nil;love.update=function(dt2) update0(dt2);if fs.getInfo('stop') then love.event.quit() end end end
end
local eh=love.errorhandler or love.errhand
local function errout(er) pcall(function() private();fs.write('fatal',tostring(er)..'\n'..debug.traceback()) end);return eh(er) end
if love.errorhandler then love.errorhandler=errout else love.errhand=errout end
end
