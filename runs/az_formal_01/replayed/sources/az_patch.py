"""Re-create the two binding-only extensions from the pinned upstream release.
No changes to game rules, transitions, legality, RNG or score. Adds an observer-only helper.
"""
from pathlib import Path
import zipfile
root=Path(__file__).resolve().parent
base=root/'.runtime/antezero/antezero-0.2.0'
# Add a read-only calculator helper to the original observer (no rule modifications).
with zipfile.ZipFile(base.parent/'src-v020.zip') as archive:
 for file,suffix in [('sim/src/obs.rs','\npub use preview::quick_mask_local;\n'),('sim/src/obs/preview.rs','\n'+(root/'az_quickmask.rs').read_text(encoding='utf8'))]:
  (base/file).write_text(archive.read('antezero-0.2.0/'+file).decode()+suffix,encoding='utf8')
f=base/'sim/py/src/vecenv.rs'
with zipfile.ZipFile(base.parent/'src-v020.zip') as z:s=z.read('antezero-0.2.0/sim/py/src/vecenv.rs').decode()
def replace(a,b):
 global s
 assert s.count(a)==1,a
 s=s.replace(a,b)
replace('struct Slot {\n\tg: SimGame,','struct Slot {\n    audit: [f64; 17],\n\tg: SimGame,')
replace('phi: reward.potential(&g),','audit: [0.;17],\n\t\t\tphi: reward.potential(&g),')
replace('let was_ante_start = ante_start(&self.g, cfg.endless);','''let was_ante_start = ante_start(&self.g, cfg.endless);
        let (ante0,phase0,boss0,target0,score0,slot0)=(self.g.run.ante,self.g.flow.phase,self.g.blind.is_boss(),self.g.blind.chips,self.g.round.chips,self.g.blind_select.on_deck);
        let bones0=self.g.areas.jokers.iter().filter(|j|j.kind==sim::card::Kind::Joker(sim::data::Joker::MrBones)).count();''')
replace('let terminal = g.is_terminal();','''let terminal = g.is_terminal();
        let bones1=g.areas.jokers.iter().filter(|j|j.kind==sim::card::Kind::Joker(sim::data::Joker::MrBones)).count();
        self.audit=[ante0 as f64,phase0 as i32 as f64, boss0 as u8 as f64,target0,score0,
          g.run.ante as f64,g.flow.phase as i32 as f64,g.round.chips,g.run.won as u8 as f64,
          g.run_won() as u8 as f64,(g.blind_select.states[BlindSlot::Boss]==BlindStatus::Defeated) as u8 as f64,
          (bones0>bones1) as u8 as f64,matches!(a,Some(Action::Play(_))) as u8 as f64,
          g.run.blinds_cleared as f64,blinds_before as f64,self.steps as f64,slot0.map_or(-1.,|v|v as i32 as f64)];''')
replace('fn game(&self, i: usize) -> PyResult<Game> {','''fn audit_last(&self) -> Vec<[f64;17]> {self.slots.iter().map(|s|s.audit).collect()}

    fn set_seeds(&mut self, py:Python<'_>, ids:Vec<usize>, seeds:Vec<String>) -> PyResult<()> {
        if ids.len()!=seeds.len(){return Err(PyValueError::new_err("length"));}
        for (i,seed) in ids.into_iter().zip(seeds) {
            if i>=self.slots.len(){return Err(PyValueError::new_err("slot"));}
            let mut g=SimGame::new_run(&seed,self.backs[0],self.stakes[0]);
            configure(&mut g,&self.cfg);
            self.slots[i].install(g,Origin::Fresh,&self.cfg.reward);
            self.slots[i].previews.clear();
        }
        self.observe(py)
    }
    fn guard_moves(&self,py:Python<'_>,ops:Vec<i32>,cards:Vec<u32>,dest:Vec<i32>,nworlds:usize,level:i32) -> Vec<(i32,u32,i32,i32)> {
        py.detach(|| self.pool.install(||self.slots.par_iter().enumerate().map(|(i,s)|local_rescue(s,ops[i],cards[i],dest[i],nworlds,level)).collect()))
    }
    fn game(&self, i: usize) -> PyResult<Game> {''')
s+='\n'+(root/'az_guard.rs').read_text(encoding='utf8')
f.write_text(s,encoding='utf8')
