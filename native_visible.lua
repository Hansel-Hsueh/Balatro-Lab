-- Vanilla 1.0.1o only. Returns a function; no hooks, callbacks or I/O.
-- Caller supplies G at a quiet decision, already enumerated local legal_codes,
-- and optional terminal ('won'/'lost') based on the visible terminal UI.
local packs={TAROT_PACK=true,PLANET_PACK=true,STANDARD_PACK=true,BUFFOON_PACK=true,SPECTRAL_PACK=true}
local function area(a,owned,priced,q)
  local out={}
  for i,c in ipairs(a and a.cards or {}) do
    local t={hidden=true}; out[i]=t
    if c.facing=='front' and c.sprite_facing=='front' and not c.ability.wheel_flipped then
      local p=c.config.center
      local playing=p.set=='Default' or p.set=='Enhanced'
      if not playing and p.set=='Joker' and not p.discovered then
        -- An undiscovered but face-up joker can be bought blind by its visible slot.
        t={unknown_face=true,key='public_unknown_joker',debuff=c.debuff or false};out[i]=t
        if priced then t.cost=c.cost end
      end
      if playing or ((p.discovered or (c.bypass_discovery_ui and (p.set~='Booster' or c.bypass_discovery_center))) and p.unlocked~=false) then
        local b=c.ability
        t={key=p.key,debuff=c.debuff or false};out[i]=t
        if priced then t.cost=c.cost end
        if owned and not b.eternal then t.sell_cost=c.sell_cost end
        if playing then
          if p.key~='m_stone' then t.rank=c.base.value;t.suit=c.base.suit end
          t.perma_bonus=b.perma_bonus;t.seal=c.seal;t.forced=b.forced_selection
        end
        for _,k in ipairs({'foil','holo','polychrome','negative'}) do
          if c.edition and c.edition[k] then t.edition=k;break end
        end
        t.eternal=b.eternal;t.perishable=b.perishable;t.rental=b.rental
        if b.perishable then t.tally=b.perish_tally end
        -- Only named tooltip counters, never generic ability tables or loc_vars.
        if not c.debuff then
          local k=p.key
          if k=='j_green_joker' or k=='j_red_card' or k=='j_ride_the_bus' or k=='j_trousers' or k=='j_flash' or k=='j_popcorn' then t.mult=b.mult end
          if k=='j_ice_cream' and type(b.extra)=='table' then t.bonus=b.extra.chips end
          if k=='j_ramen' then t.x_mult=b.x_mult end
          if k=='j_wee' or k=='j_square' or k=='j_runner' or k=='j_castle' then t.bonus=b.extra.chips end
          if k=='j_constellation' or k=='j_madness' or k=='j_vampire' or k=='j_hologram' or k=='j_yorick' then t.x_mult=b.x_mult end
          if q then
            if k=='j_idol' then t.rank=q.idol_card.rank;t.suit=q.idol_card.suit end
            if k=='j_mail' then t.rank=q.mail_card.rank end
            if k=='j_ancient' then t.suit=q.ancient_card.suit end
            if k=='j_castle' then t.suit=q.castle_card.suit end
          end
        end
      end
    end
  end
  return out
end
return function(G,codes,terminal)
  assert(type(codes)=='table');assert(not terminal or terminal=='won' or terminal=='lost')
  local s;for k,id in pairs(G.STATES) do if id==G.STATE then s=k;break end end
  assert(terminal or packs[s] or s=='GAME_OVER' or s=='BLIND_SELECT' or s=='ROUND_EVAL' or s=='SHOP' or s=='SELECTING_HAND','not a decision')
  local g=G.GAME;local r=g.round_resets;local q=g.current_round
  assert(not g.challenge and g.stake>=1 and g.stake<=8)
  local v={schema=1,state=s,terminal=terminal,deck=g.selected_back.effect.center.key,stake=g.stake,ante=r.ante,round=g.round,
    chips=g.chips,money=g.dollars,hands=q.hands_left,discards=q.discards_left,skips=g.skips,
    hand_limit=G.hand.config.card_limit,joker_limit=G.jokers.config.card_limit,cons_limit=G.consumeables.config.card_limit,
    draw_n=#G.deck.cards,total_n=#G.playing_cards,discards_used=q.discards_used,hands_played=q.hands_played,
    levels={},blinds={},used={},tags={},legal={}}
  if s=='SELECTING_HAND' or s=='ROUND_EVAL' then
    local b=g.blind;v.blind=b.chips;v.current=b.config.blind.key;v.disabled=b.disabled;v.boss=b.boss and true or false
  end
  for _,slot in ipairs({'Small','Big','Boss'}) do
    v.blinds[#v.blinds+1]={key=r.blind_choices[slot],status=r.blind_states[slot],on_deck=g.blind_on_deck==slot,
      tag=slot~='Boss' and r.blind_tags[slot] or nil}
  end
  for _,tag in ipairs(g.tags or {}) do v.tags[#v.tags+1]=tag.key end
  for k,used in pairs(g.used_vouchers) do if used then v.used[k]=true end end
  for name,h in pairs(g.hands) do if h.visible then
    v.levels[name]={level=h.level,chips=h.chips,mult=h.mult,played=h.played}
  end end
  v.hand=(s=='SELECTING_HAND' or packs[s]) and area(G.hand) or {}
  v.jokers=area(G.jokers,true,false,q);v.consumables=area(G.consumeables,true)
  if s=='SHOP' then v.shop=area(G.shop_jokers,false,true,q);v.vouchers=area(G.shop_vouchers,false,true)
    v.boosters=area(G.shop_booster,false,true);v.reroll_cost=q.reroll_cost end
  if packs[s] then v.pack=area(G.pack_cards,false,false,q);v.choices=g.pack_choices end
  local hidden=false
  for _,a in ipairs({v.hand,v.jokers,v.consumables,v.shop or {},v.vouchers or {},v.boosters or {},v.pack or {}}) do
    for _,c in ipairs(a) do if c.hidden then hidden=true end end
  end
  local safe={play=true,discard=true,select=true,skip=true,skip_pack=true,end_shop=true,cash_out=true}
  if not terminal and s~='GAME_OVER' then for _,code in ipairs(codes) do
    if not hidden or safe[code:match('^([a-z_]+)')] then v.legal[#v.legal+1]=code end
  end end
  return v
end
