// Reconstruct a hypothetical shop strictly from the cards, prices and counters on display.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn public_shop(back: &str, stake: u8, boss: &str, public: Vec<f64>,
    jokers: Vec<(String, Vec<f64>)>, hands: Vec<Vec<f64>>, pool: Vec<Vec<f64>>,
    statuses: Vec<String>, labels: Vec<String>, redeemed: Vec<String>,
    items: Vec<(u8,String,Vec<f64>)>, settings: Vec<f64>, last: Vec<String>) -> PyResult<crate::game::Game> {
    use sim::{Booster,CardLike,HandType,TagKind};
    if pool.is_empty() || pool.len()>512 || statuses.len()!=3 || labels.len()!=2 || settings.len()!=16 ||
        last.len()!=3 || public.len()!=19 || items.len()>90 || settings.iter().any(|v| !v.is_finite()) {
        return Err(invalid("incomplete visible shop"));
    }
    let deck=Back::from_key(back).ok_or_else(||invalid("deck"))?;
    let difficulty=Stake::try_from(stake).map_err(|_|invalid("stake"))?;
    let first=&pool[0];
    if first.len()!=6 {return Err(invalid("public card dimensions"));}
    let initial=vec![first[0],first[1],first[2],first[3],first[4],0.,first[5],0.,0.];
    let mut scalars=public;scalars[11]=(pool.len()-1) as f64;scalars[12]=pool.len() as f64;
    let mut g=make_round(back,stake,boss,scalars.clone(),vec![initial],jokers,hands)?;
    for key in redeemed {
        let v=Voucher::from_key(&key).ok_or_else(||invalid("voucher"))?;
        if !g.history.used_vouchers.contains(v){g.inject(Inject::Voucher(v));}
    }
    // Redeemed vouchers already contributed to all displayed run and round counters.
    g.run.ante=scalars[0] as i32;g.run.round=scalars[1] as i32;g.run.dollars=scalars[2];
    g.run.probabilities=scalars[10];g.run.skips=scalars[13];
    g.areas.hand.cards.clear();g.areas.deck.clear();g.areas.discard.clear();
    for (i,row) in pool.iter().enumerate(){g.areas.deck.push(face(row,5000+i as u32)?);}
    g.flow.phase=Phase::Shop;g.flow.state=State::Shop;g.flow.state_complete=true;
    g.shop.open=true;g.shop.voucher_seen=true;g.shop.voucher=None;g.shop.first_buffoon=true;
    g.blind_select.boss=BlindKind::from_key(boss).ok_or_else(||invalid("boss"))?;
    let mut cleared=0;
    for (slot,s) in BlindSlot::ALL.into_iter().zip(&statuses){
        let status=match s.as_str(){
            "Select"=>BlindStatus::Select,"Current"=>BlindStatus::Current,"Upcoming"=>BlindStatus::Upcoming,
            "Defeated"=>BlindStatus::Defeated,"Skipped"=>BlindStatus::Skipped,_=>return Err(invalid("blind status")),
        };
        if matches!(status,BlindStatus::Defeated|BlindStatus::Skipped){cleared+=1;}
        g.blind_select.states[slot]=status;
    }
    g.blind_select.skip_tags.small=TagKind::from_key(&labels[0]);g.blind_select.skip_tags.big=TagKind::from_key(&labels[1]);
    if let Some(b)=BlindKind::from_key(&last[0]){g.blind.kind=Some(b);g.blind_select.selected=Some(b);}
    if let Some(h)=HandType::ALL.iter().find(|h|h.name()==last[1]){g.history.last_hand_played=Some(*h);}
    g.history.last_tarot_planet=Tarot::from_key(&last[2]).map(Kind::Tarot).or_else(||Planet::from_key(&last[2]).map(Kind::Planet));
    g.run.blinds_cleared=((g.run.ante-1).max(0)*3+cleared) as u32;
    g.run.bankrupt_at=settings[0];g.run.interest_amount=settings[1];g.run.interest_cap=settings[2];
    g.shop.joker_max=settings[3];g.shop.reroll_cost=settings[4];g.shop.free_rerolls=settings[5];
    g.shop.base_reroll_cost=(5.-(g.history.used_vouchers.contains(Voucher::RerollSurplus) as u8 as f64)
        -(g.history.used_vouchers.contains(Voucher::RerollGlut) as u8 as f64)).max(0.);
    g.shop.reroll_cost_increase=(settings[4]-g.shop.base_reroll_cost).max(0.);
    g.shop.discount_percent=settings[6];g.run.unused_discards=settings[7];g.run.hands_played=settings[8];
    g.run.ecto_minus=settings[9];g.history.gros_michel_extinct=settings[10]!=0.;
    g.history.consumable_usage_tarot=scalars[15];g.history.consumable_usage_planet=settings[11];
    g.history.consumable_usage_spectral=settings[12];g.areas.limits.consumables.limit=settings[13];
    g.round.base_hands=scalars[16];g.round.base_discards=scalars[17];g.areas.hand.limit.limit=scalars[18];
    g.round.hands_left=scalars[6];g.round.discards_left=scalars[7];
    g.areas.limits.jokers.limit=scalars[14];g.blind.chips=settings[14];g.round.chips=settings[15];
    g.areas.consumables.clear();g.areas.shop_jokers.clear();g.areas.shop_boosters.clear();g.areas.shop_vouchers.clear();g.areas.pack_cards.clear();
    for (i,(zone,key,v)) in items.iter().enumerate(){
        if v.len()<10{return Err(invalid("shop display columns"));}
        let id=7000+i as u32;
        if *zone==6 {
            let booster=Booster::from_key(key).ok_or_else(||invalid("booster"))?;
            let mut c=Card::new(id,Kind::Booster(booster));c.core.cost=v[0];c.booster_slot=Some(g.areas.shop_boosters.len() as u8);
            g.areas.shop_boosters.push(c);continue;
        }
        let mut card=item(key,v,id,deck,difficulty)?;
        card.core_mut().cost=v[0];
        match *zone {
            3=>if let AnyCard::Card(c)=card{g.areas.consumables.push(c)}else{return Err(invalid("consumable zone"));},
            4=>g.areas.shop_jokers.push(card),
            5=>if let AnyCard::Card(c)=card{
                if let Kind::Voucher(v)=c.kind{g.shop.voucher=Some(v);}
                g.areas.shop_vouchers.push(c)
            }else{return Err(invalid("voucher zone"));},
            _=>return Err(invalid("unknown shop zone")),
        }
    }
    g.areas.next_sort_id=10000;
    g.update_derived();
    Ok(crate::game::Game::from(g))
}
