use super::{invalid, make_round};
use pyo3::prelude::*;
use sim::{Action, CardMask, Game, Joker, Phase};

// All worlds are rebuilt from the current public hand and independent random
// streams. The caller supplies only plays that are legal in the real round.
fn resources(g: &Game, remaining: f64) -> f64 {
    let mut growth = 0.0;
    for card in &g.areas.jokers {
        growth += match card.joker() {
            Some(Joker::Wee | Joker::Runner | Joker::Square) => 0.055 * card.ab.chips,
            Some(Joker::RideTheBus | Joker::Trousers) => 0.26 * card.ab.mult,
            Some(Joker::LuckyCat | Joker::Vampire) => 2.0 * card.ab.x_mult,
            _ => 0.0,
        };
    }
    let cards = g.areas.deck.iter().chain(&g.areas.hand.cards).chain(&g.areas.play).chain(&g.areas.discard);
    growth += cards.map(|c| 0.025 * c.perma_bonus).sum::<f64>();
    g.run.dollars + g.round.cash_out + 3.0 * g.areas.consumables.len() as f64 + remaining * growth
}

fn outcome(world: &Game, mask: u32, remaining: f64) -> Option<f64> {
    let mut branch = world.clone();
    branch.step(Action::Play(CardMask::from_bits(mask))).ok()?;
    let cleared = branch.flow.phase == Phase::RoundEval || branch.run_won();
    (cleared && branch.round.chips >= world.blind.chips).then(|| resources(&branch, remaining))
}

fn streams(root: &Game, label: &str, n: usize) -> Vec<Game> {
    (0..n).map(|i| {
        let mut w = root.clone();
        let seed = format!("close-{label}-{}-{}-{}-{i}", root.run.round, root.round.hands_played, root.round.discards_used);
        w.resample_hidden(&seed);
        w
    }).collect()
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn choose_finish(py: Python<'_>, back: &str, stake: u8, blind: &str,
    public: Vec<f64>, cards: Vec<Vec<f64>>, jokers: Vec<(String, Vec<f64>)>,
    hands: Vec<Vec<f64>>, capacity: usize, incumbent: u32, legal: Vec<u32>,
) -> PyResult<u32> {
    if legal.len() > 12000 || !legal.contains(&incumbent) || capacity > 80 {
        return Err(invalid("invalid finisher input"));
    }
    let mut g = make_round(back, stake, blind, public, cards, jokers, hands)?;
    if g.areas.hand.cards.len() > 12 || g.run.ante >= 8 && g.blind.is_boss() {
        return Ok(incumbent);
    }
    g.areas.limits.consumables.limit = capacity as f64;
    let remaining = (9 - g.run.ante).clamp(1, 8) as f64;
    py.detach(move || {
        let screen = streams(&g, "rank", 3);
        let Some(reference) = screen.iter().map(|w| outcome(w, incumbent, remaining)).collect::<Option<Vec<_>>>()
            else { return Ok(incumbent); };
        let mut scores = Vec::new();
        for mask in legal {
            if mask == incumbent { continue; }
            let mut advantage = 0.0;
            let mut possible = true;
            for (world, base) in screen.iter().zip(&reference) {
                match outcome(world, mask, remaining) {
                    Some(v) => advantage += v - base,
                    None => { possible = false; break; }
                }
            }
            if possible && advantage > 1.8 { scores.push((advantage, mask)); }
        }
        if scores.is_empty() { return Ok(incumbent); }
        scores.sort_by(|a,b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let confirm = streams(&g, "independent", 16);
        let Some(base) = confirm.iter().map(|w| outcome(w, incumbent, remaining)).collect::<Option<Vec<_>>>()
            else { return Ok(incumbent); };
        let mut best = (0.85, incumbent);
        for &(_, mask) in scores.iter().take(5) {
            let Some(alternate) = confirm.iter().map(|w| outcome(w, mask, remaining)).collect::<Option<Vec<_>>>()
                else { continue; };
            let gains: Vec<_> = alternate.iter().zip(&base).map(|(b, a)| b-a).collect();
            let mean = gains.iter().sum::<f64>() / gains.len() as f64;
            let se = (gains.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 240.0).sqrt();
            if mean - se > best.0 { best = (mean - se, mask); }
        }
        Ok(best.1)
    })
}
