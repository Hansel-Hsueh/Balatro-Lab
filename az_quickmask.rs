// Only used on determinized planning worlds; no change to rule transitions.
pub fn quick_mask_local(v:&Game)->Option<(CardMask,f64)>{
    let mut scratch=Scratch::default();
    rank_plays(v).into_iter().filter_map(|m|
        scratch.copy(v,&v.rng).preview_play(m).ok().map(|s|(m,s)))
        .max_by(|a,b|a.1.total_cmp(&b.1))
}
