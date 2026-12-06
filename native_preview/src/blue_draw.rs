use super::{invalid, make_round, optional};
use pyo3::prelude::*;
use sim::obs::quick_mask_local;
use sim::{Action,CardMask,Edition,Enhancement,Game,Phase,PlayingCard,Rank,Seal,Suit};

#[derive(Copy,Clone)]
struct Outcome { won:i32, progress:f64 }

fn run(mut world:Game, first:Action, initial:f64, target:f64)->Outcome {
    if world.step(first).is_err(){return Outcome{won:0,progress:0.};}
    for _ in 0..12 {
        if world.flow.phase!=Phase::Round{break}
        let Some((mask,score))=quick_mask_local(&world) else{break};
        let left=(target-world.round.chips).max(1.);
        let mut choice=Action::Play(mask);
        if world.round.discards_left>0. && score*world.round.hands_left<left*0.95 {
            let h=&world.areas.hand.cards;
            let mut ranks=[0u32;13];let mut suits=[0u32;4];let mut req=0u32;
            for (i,c) in h.iter().enumerate().take(24){
                if !c.core.face_down{ranks[c.rank.index()]|=1<<i;suits[c.suit as usize]|=1<<i;}
                if c.forced_selection{req|=1<<i;}
            }
            let mut keep=0;let mut quality=0.;
            for (cards,bonus) in ranks.iter().map(|m|(*m,0.85)).chain(suits.iter().map(|m|(*m,0.20))){
                let strength=f64::from(cards.count_ones())+bonus;
                if cards.count_ones()>=2 && cards.count_ones()<5 && strength>quality{keep=cards;quality=strength;}
            }
            for start in 0..10{
                let mut cards=0;
                for s in 0..5{
                    let x=if start==9{[12,0,1,2,3][s]}else{start+s};
                    cards|=ranks[x]&ranks[x].wrapping_neg();
                }
                let strength=f64::from(cards.count_ones())+0.35;
                if cards.count_ones()>=3&&cards.count_ones()<5&&strength>quality{keep=cards;quality=strength;}
            }
            let mut order:Vec<_>=(0..h.len().min(24)).collect();
            order.sort_by_key(|&i|(h[i].enhancement==Enhancement::Steel||h[i].seal==Some(Seal::Blue),h[i].rank.index()));
            let mut take=req;
            for i in order{if take.count_ones()<5 && keep&(1<<i)==0{take|=1<<i;}}
            let discard=Action::Discard(CardMask::from_bits(take));
            if take!=0 && world.check(discard).is_ok(){choice=discard;}
        }
        if world.step(choice).is_err(){break}
    }
    let won=i32::from(world.flow.phase==Phase::RoundEval||world.run_won());
    Outcome{won,progress:((world.round.chips-initial)/(target-initial).max(1.)).clamp(0.,1.)}
}

fn worlds(g:&Game,n:usize,stage:&str)->Vec<Game>{
    (0..n).map(|i|{
        let mut w=g.clone();w.resample_hidden(&format!("BLUE-DRAW-{stage}-{}-{}-{}-{i}",g.run.round,g.round.hands_played,g.round.discards_used));w
    }).collect()
}

fn outcome(worlds:&[Game],act:Action,initial:f64,goal:f64)->Vec<Outcome>{
    worlds.iter().map(|w|run(w.clone(),act,initial,goal)).collect()
}

fn merit(row:&[Outcome])->f64{
    row.iter().map(|x|f64::from(x.won)+0.09*x.progress).sum::<f64>()/row.len() as f64
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn choose_draw(py:Python<'_>,back:&str,stake:u8,blind:&str,public:Vec<f64>,cards:Vec<Vec<f64>>,
 jokers:Vec<(String,Vec<f64>)>,hands:Vec<Vec<f64>>,pool:Vec<Vec<f64>>,
 baseline:(bool,u32),plays:Vec<u32>,discards:Vec<u32>,size:usize)->PyResult<(bool,u32)>{
    let mut g=make_round(back,stake,blind,public,cards,jokers,hands)?;
    if size<2 || size>8 || pool.len()!=g.areas.deck.len() || discards.len()>1600 || plays.len()>1600{return Err(invalid("draw equity budget"));}
    if discards.is_empty()||plays.is_empty()||g.areas.hand.cards.len()>11{return Ok(baseline);}
    if !(if baseline.0{&discards}else{&plays}).contains(&baseline.1){return Err(invalid("baseline is not legal"));}
    for (i,v) in pool.iter().enumerate(){
        if v.len()!=6{return Err(invalid("public pile item"))}
        let mut card=PlayingCard::new(3000+i as u32,*Suit::ALL.get(v[0] as usize).ok_or_else(||invalid("public suit"))?,
                                     *Rank::ALL.get(v[1] as usize).ok_or_else(||invalid("public rank"))?);
        card.enhancement=*Enhancement::ALL.get(v[2] as usize).ok_or_else(||invalid("public enhancement"))?;
        card.core.edition=optional(&Edition::ALL,v[3]);card.seal=optional(&Seal::ALL,v[4]);card.perma_bonus=v[5];
        g.areas.deck[i]=card;
    }
    g.areas.next_sort_id=7000;
    let initial=g.round.chips;let goal=g.blind.chips;
    py.detach(move || {
        let action=|(drop,mask):(bool,u32)| if drop{Action::Discard(CardMask::from_bits(mask))}else{Action::Play(CardMask::from_bits(mask))};
        let mut legal=vec![baseline];
        for q in sim::obs::top_plays(&g,4){
            let opt=(false,q.mask.bits());if plays.contains(&opt.1)&&!legal.contains(&opt){legal.push(opt);}
        }
        for m in discards{if (true,m)!=baseline{legal.push((true,m));}}
        let screen=worlds(&g,size,"screen");
        let mut ranking:Vec<_>=legal.iter().enumerate().skip(1).map(|(j,&opt)|
            (merit(&outcome(&screen,action(opt),initial,goal)),j)).collect();
        ranking.sort_by(|a,b|b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mid=worlds(&g,size*3,"middle");let baseline_row=outcome(&mid,action(baseline),initial,goal);
        let before=merit(&baseline_row);
        let mut final_options:Vec<_>=ranking.iter().take(14).filter_map(|&(_,j)|{
            let difference=merit(&outcome(&mid,action(legal[j]),initial,goal))-before;
            (difference>0.025).then_some((difference,j))
        }).collect();
        final_options.sort_by(|a,b|b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        if final_options.is_empty(){return Ok(baseline);}
        let last=worlds(&g,size*7,"confirm");let reference=outcome(&last,action(baseline),initial,goal);
        let mut best=baseline;let mut best_val=0.;
        for &(_,j) in final_options.iter().take(3){
            let r=outcome(&last,action(legal[j]),initial,goal);
            let plus=r.iter().zip(&reference).filter(|(x,y)|x.won>y.won).count();
            let minus=r.iter().zip(&reference).filter(|(x,y)|x.won<y.won).count();
            let value=merit(&r)-merit(&reference);
            if plus>=minus+2 && plus>=2*minus && value>best_val{best=legal[j];best_val=value;}
        }
        Ok(best)
    })
}
