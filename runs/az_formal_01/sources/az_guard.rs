// This file is included in the binding module, NOT the game rule engine.
// Every hypothetical step must occur on a resampled copy. No seed of the actual run
// and no true draw order feed the planning samples or discard candidate generation.
fn local_rescue(s: &Slot, op: i32, cards: u32, dest: i32, nworlds: usize, level: i32)
 -> (i32,u32,i32,i32) {
    use sim::obs::OpKind as K;
    let keep=(op,cards,dest,0);
    let g=&s.g;
    let Some(o)=s.ops.get(op as usize) else{return keep;};
    if nworlds==0 || g.flow.phase!=Phase::Round || !matches!(o.kind,K::Play|K::Discard|K::PlayTop)
        || g.run.ante<level {return keep;}
    let Some(raw)=obs::decode(g,o,CardMask::from_bits(cards),Some(dest as u8)) else{return keep;};
    let Some(top)=s.ops.iter().find(|x|x.kind==K::PlayTop) else{return keep;};
    let hands=g.round.hands_left; let disc=g.round.discards_left;
    let left=(g.blind.chips-g.round.chips).max(1.);
    let imminent=top.feats[2]>0.95;
    if imminent {
        // Respect the learned policy unless it would die through a bad play.
        if hands<=1. && (o.kind!=K::PlayTop || o.feats[2]+0.085<top.feats[2]) {
            return (s.ops.iter().position(|x|x==top).unwrap_or(0) as i32,0,0,1);
        }
        return keep;
    }
    if disc<1. && hands<=1. {
        // Only one play remains: use maximum chance of *clearing*, not the raw won bit.
        if o.kind!=K::PlayTop || o.feats[2]+0.04<top.feats[2] || o.feats[1]*1.3<top.feats[1] {
            return (s.ops.iter().position(|x|x==top).unwrap_or(0) as i32,0,0,1);
        }
        return keep;
    }
    if hands>2. && top.feats[1] as f64*hands>1.35 {return keep;}
    if hands>=3. && g.run.ante<4 {return keep;}
    let mut acts=vec![(raw,op,cards,dest)];
    for (i,q) in s.ops.iter().enumerate().filter(|(_,q)|q.kind==K::PlayTop).take(4){
        if let Some(a)=obs::decode(g,q,CardMask::EMPTY,Some(0)) {
            if !acts.iter().any(|x|x.0==a){acts.push((a,i as i32,0,0));}
        }
    }
    if let Some((oi,dop))=s.ops.iter().enumerate().find(|(_,q)|q.kind==K::Discard) {
        let hand=&g.areas.hand.cards; let n=hand.len().min(24);
        let req=dop.cards.map(|q|q.required.bits()).unwrap_or(0);
        let all=(1u32<<n)-1;
        let mut groups:Vec<(u32,f64)>=vec![];
        // Consider throwing kickers while keeping a made pair, four to a straight/flush,
        // or the scoring cards of the visible top hand; never read face-down ranks.
        for mask in [top.cards.map(|c|c.required.bits()).unwrap_or(0),0] {groups.push((mask,2.));}
        let mut ranks=[0u32;16];let mut suits=[0u32;4];
        for (i,c) in hand[..n].iter().enumerate(){
            if c.core.face_down {continue;}
            let rank_index=c.rank as usize;let suit_index=c.suit as usize;
            if rank_index<16 {ranks[rank_index]|=1<<i;}
            if suit_index<4 {suits[suit_index]|=1<<i;}
        }
        for m in ranks {
            if m.count_ones()>=2 {groups.push((m,4.+m.count_ones() as f64));}
        }
        for m in suits {
            if m.count_ones()>=3 {groups.push((m,3.+m.count_ones() as f64));}
        }
        for j in 0..=8 {
            let mut m=0;for bm in &ranks[j..j+5] {if *bm!=0{m|=bm & bm.wrapping_neg();}}
            if m.count_ones()>=3 {groups.push((m,2.+m.count_ones() as f64));}
        }
        groups.sort_by(|a,b|b.1.total_cmp(&a.1));
        let mut order:Vec<usize>=(0..n).collect();
        order.sort_by(|&i,&j|{let f=|k:usize|{let c=&hand[k];if c.core.face_down {0.} else{c.chip_bonus()+if c.seal==Some(sim::data::Seal::Blue){50.}else{0.}}};f(i).total_cmp(&f(j))});
        for (hold,_) in groups {
            let mut mask=req;
            for &i in &order {if mask.count_ones()<5 && (all & !hold)&(1<<i)!=0 {mask|=1<<i;}}
            if let Some(a)=obs::decode(g,dop,CardMask::from_bits(mask),Some(0)) {
                if !acts.iter().any(|x|x.0==a){acts.push((a,oi as i32,mask,0));}
            }
            if acts.len()>=10 {break;}
        }
    }
    if acts.len()<2{return keep;}
    let deep=nworlds>=10;
    let mut worlds=Vec::with_capacity(nworlds);
    for k in 0..nworlds {
        let mut w=g.clone();w.resample_hidden(&format!("TAC-B{}-{}-{}-{}",g.run.round,g.round.hands_played as i32,g.round.discards_used as i32,k));worlds.push(w);
    }
    let rate=|first:Action,w:&SimGame|{
        let mut sim=w.clone();if sim.step(first).is_err(){return -2.;}
        if deep {return local_run_to_blind(sim,g.blind.chips,g.round.chips);}
        if sim.flow.phase==Phase::GameOver {return -1.;}
        if sim.flow.phase!=Phase::Round {return 1.18+0.025*sim.round.hands_left.max(0.);}
        let gained=(sim.round.chips-g.round.chips).max(0.)/left;let nxt=obs::best_play(&sim)/left;
        let h=sim.round.hands_left.max(0.);let budget=gained+nxt+(h-1.).max(0.)*(top.feats[1] as f64*0.70+nxt.min(1.)*0.18);
        (1.12*budget.min(1.)+0.12*budget.min(1.6)+0.02*sim.round.discards_left.min(4.))-0.25
    };
    let base:Vec<f64>=worlds.iter().map(|w|rate(raw,w)).collect();
    if deep && base.iter().all(|x|*x>=1.){return keep;}
    let mut best=0;let mut gain=0.0;
    for j in 1..acts.len(){
        let mut delta=0.;for (w,b) in worlds.iter().zip(&base) {delta+=rate(acts[j].0,w)-b;}
        if delta>gain{gain=delta;best=j;}
    }
    if best==0 || gain < (if deep {0.065} else {0.075+0.015*hands}) * nworlds as f64{return keep;}
    let (_,oi,cm,di)=acts[best];(oi,cm,di,1)
}


// Cheap default policy in an independent imaginary game. Never called on a live RNG.
fn local_run_to_blind(mut w: SimGame, target:f64, previous:f64) -> f64 {
    use sim::{Action,CardMask};
    use sim::obs::quick_mask_local;
    let mut n=0;
    while w.flow.phase==Phase::Round && n<14 {
        n+=1;
        let Some((bm,pts))=quick_mask_local(&w) else{break;};
        let left=(w.blind.chips-w.round.chips).max(1.0);
        let mut act=Action::Play(bm);
        if w.round.discards_left>0.0 && pts<left && (pts*w.round.hands_left<1.48*left || w.round.hands_left<=1.) {
            let h=&w.areas.hand.cards; let hn=h.len().min(24);
            let mut best=0u32;let mut bestq=-1.;let mut ranks=[0u32;16];let mut suits=[0u32;4];let mut forced=0u32;
            for (i,c) in h[..hn].iter().enumerate(){
                if c.forced_selection {forced|=1<<i;}
                if c.core.face_down {continue;}
                if (c.rank as usize)<16{ranks[c.rank as usize]|=1<<i}
                if (c.suit as usize)<4{suits[c.suit as usize]|=1<<i}
            }
            let mut pick=|m:u32,f:f64|{if f>bestq{bestq=f;best=m;}};
            for m in suits {let k=m.count_ones();if k>=2 && k<5 {pick(m,k as f64 + if k==4 {0.7}else{0.});}}
            for m in ranks {let k=m.count_ones();if k>=2 {pick(m,k as f64+0.9);}}
            for i in 0..9 {let mut m=0;for &r in &ranks[i..i+5]{m|=r&r.wrapping_neg();} if m.count_ones()>=3 && m.count_ones()<5 {pick(m,m.count_ones() as f64+0.26);}}
            let mut mask=forced;
            let mut order:Vec<usize>=(0..hn).collect();
            order.sort_by(|&i,&j|{let v=|i:usize| if h[i].core.face_down{0.}else{h[i].chip_bonus()};v(i).total_cmp(&v(j))});
            for i in order {if best&(1<<i)==0 && mask.count_ones()<5 {mask|=1<<i;}}
            let d=Action::Discard(CardMask::from_bits(mask));if mask!=0 && w.check(d).is_ok(){act=d;}
        }
        if w.step(act).is_err(){break;}
    }
    if w.flow.phase==Phase::RoundEval || w.run_won() {return 1.0+0.014*w.round.hands_left.max(0.0)+0.002*w.round.discards_left.max(0.0);}
    0.10*((w.round.chips-previous)/(target-previous).max(1.0)).clamp(0.0,1.0)
}

