// Appended to the standalone public-round constructor at build time.
fn visible_pile(data: Vec<Vec<f64>>, uid: u32) -> PyResult<Vec<PlayingCard>> {
    data.into_iter().enumerate().map(|(i,v)| {
        if v.len()!=6 { return Err(invalid("invalid public pile row")); }
        let suit=*Suit::ALL.get(v[0] as usize).ok_or_else(||invalid("pile suit"))?;
        let rank=*Rank::ALL.get(v[1] as usize).ok_or_else(||invalid("pile rank"))?;
        let mut card=PlayingCard::new(uid+i as u32,suit,rank);
        card.enhancement=*Enhancement::ALL.get(v[2] as usize).ok_or_else(||invalid("pile enhancement"))?;
        card.core.edition=optional(&Edition::ALL,v[3]);
        card.seal=optional(&Seal::ALL,v[4]);
        card.perma_bonus=v[5];
        Ok(card)
    }).collect()
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn public_round(back: &str, stake: u8, blind: &str, public: Vec<f64>, cards: Vec<Vec<f64>>,
    jokers: Vec<(String,Vec<f64>)>, hands: Vec<Vec<f64>>, deck: Vec<Vec<f64>>, discards: Vec<Vec<f64>>,
    boss: &str, consumable_slots: usize) -> PyResult<crate::game::Game> {
    let mut g=make_round(back,stake,blind,public,cards,jokers,hands)?;
    if deck.len()!=g.areas.deck.len() || discards.len()!=g.areas.discard.len() || consumable_slots>80 {
        return Err(invalid("the public piles must match both visible counters"));
    }
    g.areas.deck=visible_pile(deck,4000)?;
    g.areas.discard=visible_pile(discards,6000)?;
    g.areas.next_sort_id=8000;
    g.blind_select.boss=BlindKind::from_key(boss).ok_or_else(||invalid("unknown public boss"))?;
    g.areas.limits.consumables.limit=consumable_slots as f64;
    Ok(crate::game::Game::from(g))
}
