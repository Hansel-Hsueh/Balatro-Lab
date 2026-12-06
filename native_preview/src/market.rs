use super::{invalid,make_round,optional};
use pyo3::prelude::*;
use sim::game::{BlindSlot,BlindStatus,State};
use sim::inject::{Consumable,Inject};
use sim::obs::{build_preview,ItemZone};
use sim::{AnyCard,Back,BlindKind,Card,Edition,Enhancement,Game,Joker,Kind,Phase,Planet,
          PlayingCard,Rank,Seal,Spectral,Stake,Suit,Tarot,Voucher};

fn face(v:&[f64],id:u32)->PyResult<PlayingCard> {
    if v.len()<6{return Err(invalid("incomplete public card"));}
    let mut c=PlayingCard::new(id,*Suit::ALL.get(v[0] as usize).ok_or_else(||invalid("suit"))?,
                              *Rank::ALL.get(v[1] as usize).ok_or_else(||invalid("rank"))?);
    c.enhancement=*Enhancement::ALL.get(v[2] as usize).ok_or_else(||invalid("enhancement"))?;
    c.core.edition=optional(&Edition::ALL,v[3]);c.seal=optional(&Seal::ALL,v[4]);
    c.perma_bonus=v[5];
    Ok(c)
}

fn item(key:&str,v:&[f64],id:u32,back:Back,stake:Stake)->PyResult<AnyCard> {
    if v.len()<10{return Err(invalid("item features"));}
    if key=="c_base" || key.starts_with("m_") {
        return Ok(face(&v[4..10],id)?.into());
    }
    let mut c=if let Some(j)=Joker::from_key(key) {
        let mut factory=Game::new_run("DISPLAY",back,stake);
        factory.inject(Inject::Joker{joker:j,edition:optional(&Edition::ALL,v[1]),eternal:v[2]!=0.});
        factory.areas.jokers.pop().ok_or_else(||invalid("joker"))?
    } else if let Some(voucher)=Voucher::from_key(key) {
        Card::new(id,Kind::Voucher(voucher))
    } else {
        let kind=if let Some(k)=Tarot::from_key(key){Consumable::Tarot(k)}
                else if let Some(k)=Planet::from_key(key){Consumable::Planet(k)}
                else if let Some(k)=Spectral::from_key(key){Consumable::Spectral(k)}
                else{return Err(invalid("unknown displayed consumable"));};
        let mut factory=Game::new_run("DISPLAY",back,stake);
        factory.inject(Inject::Consumable{card:kind,edition:optional(&Edition::ALL,v[1])});
        factory.areas.consumables.pop().ok_or_else(||invalid("consumable"))?
    };
    c.core.id=id;c.core.cost=v[0];c.core.edition=optional(&Edition::ALL,v[1]);
    c.ab.rental=v[3]!=0.;
    Ok(AnyCard::Card(c))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn build_features(py:Python<'_>,back:&str,stake:u8,boss:&str,public:Vec<f64>,jokers:Vec<(String,Vec<f64>)>,
    hands:Vec<Vec<f64>>,pool:Vec<Vec<f64>>,state:u8,statuses:Vec<String>,redeemed:Vec<String>,
    items:Vec<(u8,String,Vec<f64>)>)->PyResult<(Vec<f32>,Vec<(u8,usize,[f32;4])>)>{
    if pool.is_empty()||pool.len()>512||statuses.len()!=3||items.len()>96{return Err(invalid("public shop dimensions"));}
    let deck=Back::from_key(back).ok_or_else(||invalid("deck"))?;
    let difficulty=Stake::try_from(stake).map_err(|_|invalid("stake"))?;
    let mut initial=pool[0].clone();initial.truncate(6);
    initial=vec![initial[0],initial[1],initial[2],initial[3],initial[4],0.,initial[5],0.,0.];
    let mut numbers=public;
    if numbers.len()!=19{return Err(invalid("scalar columns"));}
    numbers[11]=(pool.len()-1) as f64;numbers[12]=pool.len() as f64;
    let mut g=make_round(back,stake,boss,numbers,vec![initial],jokers,hands)?;
    g.areas.hand.cards.clear();g.areas.discard.clear();g.areas.deck.clear();
    for (i,v) in pool.iter().enumerate(){g.areas.deck.push(face(v,6000+i as u32)?);}
    g.areas.next_sort_id=8000;
    g.flow.phase=match state {0=>Phase::BlindSelect,2=>Phase::Shop,3=>Phase::Pack,_=>return Err(invalid("market phase"))};
    g.flow.state=match g.flow.phase {Phase::BlindSelect=>State::BlindSelect,Phase::Shop=>State::Shop,_=>g.flow.state};
    g.shop.open=state==2;
    g.blind_select.boss=BlindKind::from_key(boss).ok_or_else(||invalid("boss"))?;
    for (slot,status) in BlindSlot::ALL.into_iter().zip(statuses) {
        g.blind_select.states[slot]=match status.as_str() {
            "Defeated"=>BlindStatus::Defeated,"Skipped"=>BlindStatus::Skipped,"Current"=>BlindStatus::Current,
            "Select"=>BlindStatus::Select,_=>BlindStatus::Upcoming,
        };
    }
    for k in redeemed {if let Some(v)=Voucher::from_key(&k){g.history.used_vouchers.insert(v);}}
    g.areas.consumables.clear();g.areas.shop_jokers.clear();g.areas.shop_vouchers.clear();g.areas.pack_cards.clear();
    for (i,(zone,key,values)) in items.iter().enumerate() {
        let card=item(key,values,7000+i as u32,deck,difficulty)?;
        match *zone {
            3=>if let AnyCard::Card(c)=card {g.areas.consumables.push(c)}else{return Err(invalid("consumable zone"));},
            4=>g.areas.shop_jokers.push(card),
            5=>if let AnyCard::Card(c)=card {g.areas.shop_vouchers.push(c)}else{return Err(invalid("voucher zone"));},
            7=>g.areas.pack_cards.push(card),
            _=>return Err(invalid("shop zone")),
        }
    }
    g.update_derived();
    py.detach(move || {
        let mut cache=vec![];
        let p=build_preview(&g,&mut cache).ok_or_else(||invalid("no build preview"))?;
        let mut cap=Vec::new();
        for c in [p.cap_boss,p.cap_next] {cap.extend([c.log_ratio(),c.ratio_feat(),c.p_clear as f32]);}
        let mut changes=Vec::new();
        for (z,zone,n) in [(2,ItemZone::Joker,g.areas.jokers.len()),(3,ItemZone::Consumable,g.areas.consumables.len()),
                           (4,ItemZone::ShopCard,g.areas.shop_jokers.len()),(5,ItemZone::ShopVoucher,g.areas.shop_vouchers.len()),
                           (7,ItemZone::Pack,g.areas.pack_cards.len())] {
            for i in 0..n {if let Some(x)=p.item_feats(&g,zone,i){changes.push((z,i,x.to_columns()));}}
        }
        Ok((cap,changes))
    })
}
