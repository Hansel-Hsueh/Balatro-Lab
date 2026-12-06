-- Return the same card multiset that View Deck groups by suit and rank.
-- The remaining count uses the game's greyed-card rule and includes unseen
-- wheel-flipped cards. No card has an identifier or a position in this view.
return function(v,G)
  local aggregate={}
  for _,card in ipairs(G.playing_cards or {}) do
    local key=card.config.center.key
    local suit,rank=card.base.suit,card.base.value
    if key=='m_stone' then suit='';rank='' end
    local edition=''
    for _,e in ipairs({'foil','holo','polychrome','negative'}) do
      if card.edition and card.edition[e] then edition=e;break end
    end
    local seal=card.seal or ''
    local perma=card.ability.perma_bonus or 0
    local id=table.concat({key,suit,rank,edition,seal,tostring(perma)},'/')
    local group=aggregate[id]
    if not group then
      group={key=key,suit=suit,rank=rank,perma_bonus=perma,n=0,unplayed=0}
      if edition~='' then group.edition=edition end
      if seal~='' then group.seal=seal end
      aggregate[id]=group
    end
    group.n=group.n+1
    if card.area==G.deck or card.ability.wheel_flipped then group.unplayed=group.unplayed+1 end
  end
  local ids={}
  for k in pairs(aggregate) do ids[#ids+1]=k end
  table.sort(ids)
  v.deck_catalog={}
  for _,k in ipairs(ids) do v.deck_catalog[#v.deck_catalog+1]=aggregate[k] end
  local g=G.GAME
  v.tarot_usage=g.consumeable_usage_total and g.consumeable_usage_total.tarot or 0
  v.planet_usage=g.consumeable_usage_total and g.consumeable_usage_total.planet or 0
  v.spectral_usage=g.consumeable_usage_total and g.consumeable_usage_total.spectral or 0
  v.run_hands_played=g.hands_played
  v.run_unused_discards=g.unused_discards
  v.last_poker_hand=g.last_hand_played
  v.last_tarot_planet=g.last_tarot_planet
  v.discount_percent=g.discount_percent
  v.free_rerolls=g.current_round and g.current_round.free_rerolls
  v.current_reroll_price=g.current_round and g.current_round.reroll_cost
  v.ecto_hand_cost=g.ecto_minus
  v.banana_extinct=g.pool_flags and g.pool_flags.gros_michel_extinct==true
  if v.choices then v.visible_pack_size=g.pack_size end
  if g.round>0 and g.blind and g.blind.config and g.blind.config.blind then
    v.faced_blind=g.blind.config.blind.key
  end
  -- The voucher is known only after the current shop has shown it.
  if v.state=='SHOP' and v.vouchers and v.vouchers[1] then v.shown_voucher=v.vouchers[1].key end
  v.interest_amount=g.interest_amount or 1
  v.shop_slots=g.shop and g.shop.joker_max or 2
  for i,j in ipairs(v.jokers) do
    local card=G.jokers.cards[i]
    if j.key and not j.hidden and not j.unknown_face and not j.debuff then
      local a,k=card.ability,j.key
      if k=='j_lucky_cat' or k=='j_glass' or k=='j_campfire' or k=='j_obelisk' then j.x_mult=a.x_mult end
      if k=='j_caino' then j.caino_xmult=a.caino_xmult end
      if k=='j_loyalty_card' then j.loyalty_remaining=a.loyalty_remaining end
      if k=='j_steel_joker' then j.steel_tally=a.steel_tally end
      if k=='j_stone' then j.stone_tally=a.stone_tally end
      if k=='j_drivers_license' then j.driver_tally=a.driver_tally end
      if k=='j_selzer' and type(a.extra)=='number' then j.extra=a.extra end
      if k=='j_swashbuckler' then j.mult=a.mult end
      if k=='j_cloud_9' then j.nine_tally=a.nine_tally end
      if k=='j_todo_list' then j.named_hand=a.to_do_poker_hand end
    end
  end
end
