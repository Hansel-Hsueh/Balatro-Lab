// Extra search only in late, endangered hands. Called AFTER the trained policy and its base guard.
// Branch game states are ALWAYS resampled independently of the real world before stepping.
fn odds_guard(s: &Slot, op: i32, cards: u32, dest: i32, screens: usize, checks: usize, depth: i32)->(i32,u32,i32,i32) {
    use sim::obs::OpKind as K;
    let default=(op,cards,dest,0); let g=&s.g;
    if screens<2 || checks<4 || g.flow.phase!=Phase::Round || g.run.ante<2 ||
       g.round.hands_left>depth as f64 || g.round.discards_left<1. || g.areas.hand.cards.len()>12 { return default; }
    let Some(o)=s.ops.get(op as usize) else{return default;};
    if !matches!(o.kind,K::Play|K::PlayTop|K::Discard){return default;}
    let Some(first)=obs::decode(g,o,CardMask::from_bits(cards),Some(dest as u8)) else{return default;};
    let Some(top)=s.ops.iter().find(|p|p.kind==K::PlayTop) else{return default;};
    if top.feats[2]>0.92 || top.feats[1] as f64*g.round.hands_left>1.26 { return default; }
    let h=&g.areas.hand.cards;let nh=h.len();let all=(1u32<<nh)-1;
    let Some((di,discard))=s.ops.iter().enumerate().find(|(_,p)|p.kind==K::Discard) else{return default;};
    let req=discard.cards.unwrap().required.bits();let mut cands=vec![(op,cards,dest,first)];
    for (i,p) in s.ops.iter().enumerate().filter(|(_,p)|p.kind==K::PlayTop).take(5) {
        if let Some(x)=obs::decode(g,p,CardMask::EMPTY,Some(0)) { if x!=first {cands.push((i as i32,0,0,x));} }
    }
    // Deck composition is public as a multiset, never use its order; avoid reading any face-down card rank.
    let mut ranks=[0u32;16];let mut suits=[0u32;4];let mut rank_id=[0usize;16];
    let mut hot=0u32;let mut fac=0u32; let mut held_bonus=0u32;
    for (i,c) in h.iter().enumerate(){
        if c.core.face_down{continue;}
        let j=c.rank as usize;rank_id[i]=j+1;if j<16{ranks[j]|=1<<i;}suits[c.suit as usize]|=1<<i;
        if c.chip_bonus()+c.perma_bonus>11.{hot|=1<<i;} if j>=9 && j<=11{fac|=1<<i;}
        if c.seal==Some(sim::data::Seal::Blue) || c.enhancement==sim::data::Enhancement::Steel{held_bonus|=1<<i;}
    }
    let mut holds=vec![0u32,fac,hot,held_bonus];
    for q in &s.ops {if q.kind==K::PlayTop{holds.push(q.cards.unwrap().required.bits());}}
    for m in ranks {if m>0{holds.push(m);} }
    for m in suits {if m.count_ones()>1{holds.push(m);}}
    for j in 0..9{let mut m=0;for &v in &ranks[j..j+5]{m|=v&v.wrapping_neg();} if m.count_ones()>=3{holds.push(m);}}
    for i in 0..13{for j in (i+1)..13{if ranks[i].count_ones()>1 && ranks[j].count_ones()>1{holds.push(ranks[i]|ranks[j]);}}}
    let mut masks=Vec::new();
    for mask in 1..=all{
        if mask.count_ones()>5 || mask&req!=req {continue;}
        let keep=all^mask;
        let mut score=-8.0f64;
        for &hold in &holds{
            if hold&keep==hold {
                let fit=hold.count_ones().min(5) as f64;
                score=score.max(1.18*fit-0.12*((keep&!hold).count_ones() as f64));
            }
        }
        score+=0.80*mask.count_ones() as f64+0.22*(keep&hot).count_ones() as f64+0.17*(keep&held_bonus).count_ones() as f64;
        // Add alternatives to the network's discard, not just flushing kickers.
        if o.kind==K::Discard {score+=0.12*(5.0-(cards^mask).count_ones() as f64);}
        masks.push((score,mask));
    }
    masks.sort_by(|a,b|b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    // Last-hand discards are especially important on Blue Stake. Limit near-duplicate masks.
    let mut added:Vec<u32>=Vec::new();
    for (_score,mask) in masks {
        if added.len()>=18{break;}
        if added.iter().filter(|&&m|(m^mask).count_ones()<=2).count()>=5{continue;}
        if let Some(a)=obs::decode(g,discard,CardMask::from_bits(mask),Some(0)) {
            if a!=first{cands.push((di as i32,mask,0,a));added.push(mask);}
        }
    }
    if cands.len()<2{return default;}
    let worlds=|n,tag|->Vec<SimGame>{(0..n).map(|j|{
        let mut w=g.clone();w.resample_hidden(&format!("O{}{}{}{}{}",tag,g.run.round,g.round.hands_played as i32,g.round.discards_used as i32,j));w
    }).collect()};
    let eval=|w:&SimGame, a:Action| {
        let mut c=w.clone();if c.step(a).is_err(){return -1.;}
        local_run_to_blind(c,g.blind.chips,g.round.chips)
    };
    let scr=worlds(screens,0);let b:Vec<_>=scr.iter().map(|w|eval(w,first)).collect();
    let nb=b.iter().filter(|x|**x>=1.).count();if nb==screens{return default;}
    let mut choices:Vec<(f64,usize)>=Vec::new();
    for (i,act) in cands.iter().enumerate().skip(1) {
        let val:Vec<_>=scr.iter().map(|w|eval(w,act.3)).collect();
        if val.iter().filter(|x|**x>=1.).count()<=nb{continue;}
        choices.push((val.iter().sum::<f64>(),i));}
    choices.sort_by(|a,b|b.0.total_cmp(&a.0));choices.truncate(2);
    if choices.is_empty(){return default;}
    let fresh=worlds(checks,1);let base:Vec<_>=fresh.iter().map(|w|eval(w,first)).collect();
    let mut best=(0isize,0usize);
    for (_,j) in choices{
        let mut plus=0isize;let mut minus=0isize;
        for (w,&v) in fresh.iter().zip(&base){let passed=eval(w,cands[j].3)>=1.;
            if passed && v<1.{plus+=1;} if !passed && v>=1.{minus+=1;}}
        let net=plus-minus;
        if net>=2 && plus>=2*minus+1 && net>best.0 {best=(net,j);}
    }
    if best.1==0{return default;}let a=cands[best.1];(a.0,a.1,a.2,1)
}
