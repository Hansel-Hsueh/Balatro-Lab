use super::{invalid, make_round, optional};
use pyo3::prelude::*;
use sim::obs::quick_mask_local;
use sim::{Action, CardMask, Edition, Enhancement, Game, Joker, Phase, PlayingCard, Rank, Seal, Suit};

// Outcomes on hypothetical continuations. A failed blind is always worse
// than a small cash or permanent chip gain.
#[derive(Clone, Copy)]
struct End { clear: bool, value: f64 }

fn growth(g: &Game)->f64 {
    g.areas.jokers.iter().map(|j| match j.joker() {
        Some(Joker::Square|Joker::Wee|Joker::Runner|Joker::Castle)=>j.ab.chips*0.026,
        Some(Joker::GreenJoker|Joker::RideTheBus|Joker::Trousers)=>j.ab.mult*0.085,
        _=>0.,
    }).sum()
}

fn play_out(mut w:Game, first:Action) -> End {
    if w.step(first).is_err() {return End{clear:false,value:-20.};}
    for _ in 0..15 {
        if w.flow.phase!=Phase::Round {break;}
        let Some((mask,pts))=quick_mask_local(&w) else{break;};
        let left=(w.blind.chips-w.round.chips).max(1.);
        let mut action=Action::Play(mask);
        if w.round.discards_left>0. && pts<left && pts*w.round.hands_left<1.13*left {
            let mut ranks=[0u32;13];let mut suits=[0u32;4];let mut forced=0u32;
            for (i,c) in w.areas.hand.cards.iter().take(24).enumerate() {
                if c.forced_selection {forced|=1<<i;}
                if !c.core.face_down {
                    ranks[c.rank.index()]|=1<<i;suits[c.suit as usize]|=1<<i;
                }
            }
            let mut best=(0usize,0u32);
            for m in suits { let weight=m.count_ones() as usize*3;
                if m.count_ones()<5 && weight>best.0 {best=(weight,m);} }
            for m in ranks {let weight=m.count_ones() as usize*3+2;
                if m.count_ones()>1 && weight>best.0 {best=(weight,m);} }
            for j in 0..9 {
                let mut keep=0;
                for x in &ranks[j..j+5] {keep|=x&x.wrapping_neg();}
                let weight=keep.count_ones() as usize*3+1;
                if keep.count_ones()<5 && weight>best.0 {best=(weight,keep);}
            }
            let mut indices:Vec<_>=(0..w.areas.hand.cards.len().min(24)).collect();
            indices.sort_by_key(|&i| {
                let c=&w.areas.hand.cards[i];
                (c.seal==Some(Seal::Blue),c.enhancement==Enhancement::Gold,c.rank.index())
            });
            let mut discard=forced;
            for i in indices {
                if discard.count_ones()<5 && best.1&(1<<i)==0 {discard|=1<<i;}
            }
            let a=Action::Discard(CardMask::from_bits(discard));
            if discard!=0 && w.check(a).is_ok(){action=a;}
        }
        if w.step(action).is_err(){break;}
    }
    let clear=w.flow.phase==Phase::RoundEval || w.run_won();
    let econ=w.run.dollars+w.round.hands_left.max(0.)+growth(&w)+1.8*w.areas.consumables.len() as f64;
    End{clear,value:if clear{econ}else{0.}}
}

fn alternatives(g:&Game, first:u32, legal:&[u32])->Vec<u32> {
    let square=g.areas.has_joker(Joker::Square);
    let mut scored=Vec::new();
    for &m in legal {
        if m==first || m&first!=first || m.count_ones()>5 {continue;}
        let mut priority=0.40*(m.count_ones()-first.count_ones()) as f64;
        if square && m.count_ones()==4 {priority+=1.0;}
        for (i,c) in g.areas.hand.cards.iter().enumerate() {
            if m&(1<<i)!=0 && first&(1<<i)==0 {
                priority+=if c.core.debuff {0.8} else {(0.6-c.rank.index() as f64*0.065).clamp(-0.6,0.6)};
                if c.seal==Some(Seal::Blue)||c.enhancement==Enhancement::Gold||c.enhancement==Enhancement::Steel {priority-=2.6;}
                if c.seal==Some(Seal::Purple) {priority-=1.3;}
                let copies=g.areas.hand.cards.iter().filter(|p|p.rank==c.rank).count();
                if copies>1 {priority-=0.42;}
            }
        }
        scored.push((priority,m));
    }
    scored.sort_by(|a,b|b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut out=vec![first];
    for size in (first.count_ones()+1)..=5 {
        if let Some(x)=scored.iter().find(|q|q.1.count_ones()==size){out.push(x.1);}
    }
    for (_,m) in scored {
        if out.len()>=8 {break;}
        if !out.contains(&m){out.push(m);}
    }
    out
}

fn sample(g:&Game, key:&str, n:usize, options:&[u32])->Vec<Vec<End>> {
    let opts:Vec<_>=options.iter().map(|&m|Action::Play(CardMask::from_bits(m))).collect();
    sample_actions(g,key,n,&opts)
}

fn sample_actions(g:&Game,key:&str,n:usize,options:&[Action])->Vec<Vec<End>> {
    let mut vals=vec![Vec::with_capacity(n);options.len()];
    for k in 0..n {
        let mut w=g.clone();
        w.resample_hidden(&format!("K-{key}-{}-{}-{}-{k}",g.run.round,g.round.hands_played,g.round.discards_used));
        for (j,&a) in options.iter().enumerate(){vals[j].push(play_out(w.clone(),a));}
    }
    vals
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn choose_tactic(py:Python<'_>,back:&str,stake:u8,blind:&str,public:Vec<f64>,
    cards:Vec<Vec<f64>>,jokers:Vec<(String,Vec<f64>)>,hands:Vec<Vec<f64>>,
    pool:Vec<Vec<f64>>,current:(bool,u32),plays:Vec<u32>,discards:Vec<u32>,
    screen:usize,confirm:usize)->PyResult<(bool,u32)> {
    if !(2..=16).contains(&screen)||!(4..=36).contains(&confirm)||plays.len()>12000||discards.len()>12000 {
        return Err(invalid("invalid round budget"));
    }
    let mut g=make_round(back,stake,blind,public,cards,jokers,hands)?;
    if pool.len()!=g.areas.deck.len()||g.areas.hand.cards.len()>16{return Ok(current);}
    for (i,r) in pool.iter().enumerate(){
        if r.len()!=6{return Err(invalid("bad pile face"));}
        let suit=*Suit::ALL.get(r[0] as usize).ok_or_else(||invalid("suit"))?;
        let rank=*Rank::ALL.get(r[1] as usize).ok_or_else(||invalid("rank"))?;
        let mut c=PlayingCard::new(3000+i as u32,suit,rank);
        c.enhancement=*Enhancement::ALL.get(r[2] as usize).ok_or_else(||invalid("enhancement"))?;
        c.core.edition=optional(&Edition::ALL,r[3]);c.seal=optional(&Seal::ALL,r[4]);c.perma_bonus=r[5];
        g.areas.deck[i]=c;
    }
    g.areas.next_sort_id=5000;
    let to_action=|(discard,mask):(bool,u32)| if discard {Action::Discard(CardMask::from_bits(mask))}
                                             else {Action::Play(CardMask::from_bits(mask))};
    if !(if current.0{&discards}else{&plays}).contains(&current.1){return Err(invalid("baseline outside visible actions"));}
    py.detach(move || {
        let mut opts=vec![current];
        let top=sim::obs::top_plays(&g,5);
        for q in &top {
            let a=(false,q.mask.bits());
            if plays.contains(&a.1)&&!opts.contains(&a){opts.push(a);}
        }
        let hand=&g.areas.hand.cards;
        let mut ranks=[0u32;13];let mut suits=[0u32;4];let mut req=0u32;let mut premium=0u32;
        for (i,c) in hand.iter().enumerate(){
            ranks[c.rank.index()]|=1<<i;suits[c.suit as usize]|=1<<i;
            if c.forced_selection{req|=1<<i;}
            if c.seal==Some(Seal::Blue)||c.enhancement==Enhancement::Steel||c.enhancement==Enhancement::Gold{premium|=1<<i;}
        }
        let mut holds=vec![(1.2,0u32),(2.0,premium)];
        for q in top.iter().take(2){holds.push((3.5,q.mask.bits()));}
        for mask in suits {
            if mask.count_ones()>=3 {holds.push((mask.count_ones() as f64+0.3,mask));}
        }
        let pairs:Vec<_>=ranks.iter().copied().filter(|m|m.count_ones()>=2).collect();
        for (i,&m) in pairs.iter().enumerate(){
            holds.push((m.count_ones() as f64+0.8,m));
            for &second in pairs.iter().skip(i+1){holds.push((4.0,m|second));}
        }
        for start in 0..10 {
            let mut mask=0;
            for step in 0..5 {
                let idx=if start==9{[12,0,1,2,3][step]}else{start+step};
                let m=ranks[idx];mask|=m&m.wrapping_neg();
            }
            if mask.count_ones()>=3{holds.push((mask.count_ones() as f64+0.15,mask));}
        }
        holds.sort_by(|a,b|b.0.total_cmp(&a.0));
        let mut low:Vec<_>=(0..hand.len()).collect();
        low.sort_by_key(|&i|((premium>>i)&1,!hand[i].core.debuff,hand[i].rank.index()));
        for (_,hold) in holds {
            let mut mask=req;
            for &j in &low {if mask.count_ones()<5 && hold&(1<<j)==0{mask|=1<<j;}}
            if discards.contains(&mask)&&!opts.contains(&(true,mask)){opts.push((true,mask));}
            if opts.len()>=14{break;}
        }
        if opts.len()==1{return Ok(current);}
        let ops:Vec<_>=opts.iter().copied().map(to_action).collect();
        let first=sample_actions(&g,"round-screen",screen,&ops);
        let mut rankings=Vec::new();
        for (j,values) in first.iter().enumerate().skip(1){
            let (plus,minus,dollars)=gain(&first[0],values);
            let diff=plus-minus;
            if diff>0 || (diff==0 && minus==0 && dollars>0.6){
                rankings.push((diff,dollars,j));
            }
        }
        rankings.sort_by(|a,b|b.0.cmp(&a.0).then(b.1.total_cmp(&a.1)));
        if rankings.is_empty(){return Ok(current);}
        let finalists:Vec<_>=std::iter::once(0).chain(rankings.iter().take(2).map(|x|x.2)).collect();
        let actions:Vec<_>=finalists.iter().map(|&j|ops[j]).collect();
        let second=sample_actions(&g,"round-confirm",confirm,&actions);
        let mut best=(0.,0usize);
        for (j,values) in second.iter().enumerate().skip(1){
            let (plus,minus,money)=gain(&second[0],values);
            let safer=plus-minus>=2 && plus>=2*minus+1;
            let richer=minus==0 && money>=0.60;
            let merit=4.*(plus-minus) as f64/confirm as f64+money.clamp(-0.3,1.4);
            if (safer||richer) && merit>best.0 {best=(merit,finalists[j]);}
        }
        Ok(opts[best.1])
    })
}
fn gain(base:&[End], other:&[End])->(i32,i32,f64) {
    let mut plus=0;let mut minus=0;let mut money=0.;
    for (a,b) in base.iter().zip(other) {
        if b.clear && !a.clear {plus+=1;}
        if a.clear && !b.clear {minus+=1;}
        if a.clear && b.clear {money+=(b.value-a.value).clamp(-8.,8.);}
    }
    (plus,minus,money/base.len() as f64)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn choose_kickers(py:Python<'_>, back:&str, stake:u8, blind:&str, public:Vec<f64>,
    cards:Vec<Vec<f64>>, jokers:Vec<(String,Vec<f64>)>, hands:Vec<Vec<f64>>,
    pool:Vec<Vec<f64>>, first:u32, legal:Vec<u32>, screen:usize, confirm:usize)->PyResult<u32> {
    if !legal.contains(&first)||legal.len()>12000||!(2..=12).contains(&screen)||!(4..=32).contains(&confirm) {return Err(invalid("invalid tactical budget"));}
    let mut g=make_round(back,stake,blind,public,cards,jokers,hands)?;
    if first.count_ones()>=5 || g.areas.hand.cards.iter().any(|c|c.core.face_down) {return Ok(first);}
    if pool.len()!=g.areas.deck.len() {return Err(invalid("incomplete public draw pool"));}
    for (i,row) in pool.iter().enumerate() {
        if row.len()!=6 {return Err(invalid("bad public pile card"));}
        let suit=*Suit::ALL.get(row[0] as usize).ok_or_else(||invalid("pile suit"))?;
        let rank=*Rank::ALL.get(row[1] as usize).ok_or_else(||invalid("pile rank"))?;
        let mut c=PlayingCard::new(3000+i as u32,suit,rank);
        c.enhancement=*Enhancement::ALL.get(row[2] as usize).ok_or_else(||invalid("pile enhancement"))?;
        c.core.edition=optional(&Edition::ALL,row[3]);c.seal=optional(&Seal::ALL,row[4]);c.perma_bonus=row[5];
        g.areas.deck[i]=c;
    }
    g.areas.next_sort_id=4000;
    py.detach(move || {
        let alternatives=alternatives(&g,first,&legal);
        if alternatives.len()<2{return Ok(first);}
        let a=sample(&g,"screen",screen,&alternatives);
        let mut best=(0.,0usize);
        for (j,values) in a.iter().enumerate().skip(1) {
            let (plus,minus,usd)=gain(&a[0],values);
            let merit=(plus-minus) as f64*4.0/screen as f64+usd;
            if plus>=minus && merit>best.0+0.10 {best=(merit,j);}
        }
        if best.1==0{return Ok(first);}
        let finalist=alternatives[best.1];
        let b=sample(&g,"confirm",confirm,&[first,finalist]);
        let (plus,minus,usd)=gain(&b[0],&b[1]);
        let safer=plus-minus>=2 && plus>=2*minus+1;
        let income=minus==0 && usd>=0.36;
        Ok(if safer||income {finalist} else {first})
    })
}
