//! Score legal hand masks in a synthetic round reconstructed from visible data.
//! Neither the live game nor its random streams are accessible to this module.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sim::game::Scratch;
use sim::inject::Inject;
use sim::obs::{Scenarios, preview_score};
use sim::{Action, Back, BlindKind, CardMask, Edition, Enhancement, Game, HandType, Joker,
          PlayingCard, Rank, Seal, Stake, Suit};

fn invalid(s: &str) -> PyErr { PyValueError::new_err(s.to_owned()) }

fn optional<T: Copy>(all: &[T], id: f64) -> Option<T> {
    if id < 1.0 { None } else { all.get(id as usize - 1).copied() }
}

#[allow(clippy::too_many_arguments)]
fn make_round(
    back: &str, stake: u8, blind: &str, public: Vec<f64>,
    cards: Vec<Vec<f64>>, jokers: Vec<(String, Vec<f64>)>, hands: Vec<Vec<f64>>,
) -> PyResult<Game> {
    let deck = Back::from_key(back).ok_or_else(|| invalid("unknown deck"))?;
    let difficulty = Stake::try_from(stake).map_err(|_| invalid("unknown stake"))?;
    let boss = BlindKind::from_key(blind).ok_or_else(|| invalid("unknown blind"))?;
    if public.len()!=19 || cards.is_empty() || cards.len()>32 || jokers.len()>40 ||
        hands.len()!=12 {
        return Err(invalid("invalid public observation dimensions"));
    }
    if !public.iter().all(|x| x.is_finite()) || public[12] < cards.len() as f64 ||
        public[12]>512. || public[11]<0. || public[11]+cards.len() as f64>public[12] {
        return Err(invalid("invalid visible deck sizes"));
    }
    let mut g = Game::new_run("PUBLICV1", deck, difficulty);
    g.set_tracing(false);
    g.step(Action::SelectBlind).map_err(|_| invalid("could not open a scoring round"))?;
    g.run.ante=public[0] as i32;
    g.run.round=public[1] as i32;
    g.run.dollars=public[2];
    g.round.chips=public[3];
    g.blind.chips=public[4];
    g.blind.kind=Some(boss);
    g.blind_select.selected=Some(boss);
    g.blind.disabled=public[5]!=0.;
    g.round.hands_left=public[6];
    g.round.discards_left=public[7];
    g.round.hands_played=public[8];
    g.round.discards_used=public[9];
    g.run.probabilities=public[10];
    g.run.skips=public[13];
    g.areas.limits.jokers.limit=public[14];
    g.history.consumable_usage_tarot=public[15];
    g.round.base_hands=public[16];
    g.round.base_discards=public[17];
    g.areas.hand.cards.clear();
    g.areas.deck.clear();
    g.areas.discard.clear();
    g.areas.jokers.clear();
    let mut uid=1000;
    for card in cards {
        if card.len()!=9 || card[0]<0. || card[1]<0. || card[2]<0. { return Err(invalid("invalid face")); }
        let suit=*Suit::ALL.get(card[0] as usize).ok_or_else(|| invalid("suit"))?;
        let rank=*Rank::ALL.get(card[1] as usize).ok_or_else(|| invalid("rank"))?;
        let mut c=PlayingCard::new(uid,suit,rank);
        uid+=1;
        c.enhancement=*Enhancement::ALL.get(card[2] as usize).ok_or_else(|| invalid("enhancement"))?;
        c.core.edition=optional(&Edition::ALL,card[3]);
        c.seal=optional(&Seal::ALL,card[4]);
        c.core.debuff=card[5]!=0.;
        c.perma_bonus=card[6];
        c.forced_selection=card[7]!=0.;
        c.played_this_ante=card[8]!=0.;
        g.areas.hand.cards.push(c);
    }
    // Pile sizes are visible. The placeholder faces are never used to
    // predict a real draw; preview_score stops at the current hand's score.
    let remaining=public[11] as usize;
    let total=public[12] as usize-g.areas.hand.cards.len();
    for i in 0..total {
        let c=PlayingCard::new(uid,Suit::ALL[(i/13)%4],Rank::ALL[i%13]);
        uid+=1;
        if i<remaining {g.areas.deck.push(c);} else {g.areas.discard.push(c);}
    }
    g.areas.next_sort_id=uid+1;
    // A joker with a hand-size effect can deal a card immediately when
    // acquired mid-round. Restore all three visible areas after reconstructing
    // the passive effects of ownership.
    let original_hand=g.areas.hand.cards.clone();
    let original_deck=g.areas.deck.clone();
    let original_discard=g.areas.discard.clone();
    for (ht, data) in HandType::ALL.into_iter().zip(hands) {
        if data.len()!=6 {return Err(invalid("bad poker hand level"));}
        if data[5]==0. {continue;}
        let level=&mut g.hands[ht];
        level.level=data[0];level.chips=data[1];level.mult=data[2];
        level.played=data[3];level.played_this_round=data[4];level.visible=true;
        if data[4]>0. {
            g.blind.eye_hands.insert(ht);
            if boss==BlindKind::Mouth {g.blind.only_hand=Some(ht);}
        }
    }
    for (key,v) in jokers {
        if v.len()!=16 {return Err(invalid("bad joker counters"));}
        let j=Joker::from_key(&key).ok_or_else(|| invalid("unknown joker"))?;
        g.inject(Inject::Joker{joker:j,edition:optional(&Edition::ALL,v[0]),eternal:v[2]!=0.});
        let c=g.areas.jokers.last_mut().ok_or_else(|| invalid("joker reconstruction"))?;
        c.core.debuff=v[1]!=0.;
        c.core.sell_cost=v[3];
        if v[4].is_finite(){c.ab.mult=v[4];}
        if v[5].is_finite(){c.ab.chips=v[5];}
        if v[6].is_finite(){c.ab.x_mult=v[6];}
        if let Some(r)=optional(&Rank::ALL,v[7]) {
            if j==Joker::Idol {g.round.idol_card.rank=r;g.round.idol_card.id=Some(r);}
            if j==Joker::Mail {g.round.mail_rank.rank=r;g.round.mail_rank.id=Some(r);}
        }
        if let Some(s)=optional(&Suit::ALL,v[8]) {
            match j {Joker::Idol=>g.round.idol_card.suit=s,Joker::Ancient=>g.round.ancient_suit=s,
                     Joker::Castle=>g.round.castle_suit=s,_=>{}}
        }
        if v[9].is_finite(){c.ab.caino_xmult=v[9];}
        if v[10].is_finite(){c.ab.loyalty_remaining=v[10];}
        if v[11].is_finite(){c.ab.steel_tally=v[11];}
        if v[12].is_finite(){c.ab.stone_tally=v[12];}
        if v[13].is_finite(){c.ab.driver_tally=v[13];}
        if v[14].is_finite(){c.ab.extra=v[14];}
        c.ab.rental=v[15]!=0.;
    }
    // Owned joker construction applies passive effects. Use the visible
    // current limits and counters after that construction.
    g.areas.limits.jokers.limit=public[14];
    g.areas.hand.cards=original_hand;
    g.areas.deck=original_deck;
    g.areas.discard=original_discard;
    g.areas.hand.limit.limit=public[18];
    g.round.hands_left=public[6];g.round.discards_left=public[7];
    g.run.probabilities=public[10];g.round.base_hands=public[16];g.round.base_discards=public[17];
    Ok(g)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn score_masks(
    py: Python<'_>, back: &str, stake: u8, blind: &str, public: Vec<f64>,
    cards: Vec<Vec<f64>>, jokers: Vec<(String, Vec<f64>)>, hands: Vec<Vec<f64>>,
    masks: Vec<u32>, samples: usize,
) -> PyResult<Vec<(u32, f64, f64, f64, f64)>> {
    if masks.len()>12000 || !(1..=24).contains(&samples) {return Err(invalid("preview budget"));}
    let g=make_round(back,stake,blind,public,cards,jokers,hands)?;
    let goal=(g.blind.chips-g.round.chips).max(1.);
    py.detach(move || {
        let worlds=Scenarios::new(&g,samples);
        let mut scratch=Scratch::default();
        let mut results=Vec::with_capacity(masks.len());
        for bits in masks {
            let mask=CardMask::from_bits(bits);
            let first=preview_score(&mut scratch,worlds.view(0),mask,worlds.alt(0))
                .ok_or_else(||invalid("game rejected a listed hand mask"))?;
            let (mut sum,mut low,mut high)=(first.score,first.score,first.score);
            let mut clears=usize::from(first.score>=goal);
            let n=if first.chance {samples} else {1};
            for k in 1..n {
                let score=preview_score(&mut scratch,worlds.view(k),mask,worlds.alt(k))
                    .ok_or_else(||invalid("game rejected a sampled hand mask"))?.score;
                sum+=score;low=low.min(score);high=high.max(score);clears+=usize::from(score>=goal);
            }
            results.push((bits,sum/n as f64,low,high,clears as f64/n as f64));
        }
        Ok(results)
    })
}

mod kickers;
mod market;
mod finish;

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn policy_candidates(py: Python<'_>, back: &str, stake: u8, blind: &str, public: Vec<f64>,
    cards: Vec<Vec<f64>>, jokers: Vec<(String, Vec<f64>)>, hands: Vec<Vec<f64>>, count: usize,
) -> PyResult<Vec<(u32, f64, f64, f64, f64)>> {
    if count > 8 { return Err(invalid("candidate limit")); }
    let g = make_round(back, stake, blind, public, cards, jokers, hands)?;
    py.detach(move || Ok(sim::obs::top_plays(&g, count).into_iter()
        .map(|c| (c.mask.bits(), c.mean, c.min, c.max, c.p_clear)).collect()))
}

#[pymodule]
fn balatro_candidate_preview(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(policy_candidates, m)?)?;
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn clean_order(py: Python<'_>, back: &str, stake: u8, blind: &str, public: Vec<f64>,
    cards: Vec<Vec<f64>>, jokers: Vec<(String, Vec<f64>)>, hands: Vec<Vec<f64>>, mask: u32,
) -> PyResult<Vec<(usize, usize)>> {
    let g=make_round(back,stake,blind,public,cards,jokers,hands)?;
    py.detach(move || {
        let mut moves=Vec::new();
        if let Some(best)=sim::obs::order_label(&g,CardMask::from_bits(mask)) {
            for (from,&destinations) in best.iter().enumerate() {
                for to in 0..best.len() {
                    if destinations & (1<<to) != 0 {moves.push((from,to));}
                }
            }
        }
        Ok(moves)
    })
}

#[pymodule]
fn balatro_order_preview(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(clean_order, m)?)?;
    Ok(())
}

#[pymodule]
fn balatro_finish_preview(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(finish::choose_finish, m)?)?;
    Ok(())
}

#[pymodule]
fn balatro_round_preview(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(kickers::choose_tactic,m)?)?;
    Ok(())
}

#[pymodule]
fn balatro_market_preview(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(market::build_features,m)?)?;
    Ok(())
}

#[pymodule]
fn balatro_visible_preview(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(score_masks,m)?)?;
    m.add_function(wrap_pyfunction!(kickers::choose_kickers,m)?)?;
    Ok(())
}
