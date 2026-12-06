"""Create a private binding build for fast training-only installation of a batch of independent hypothetical worlds."""
from pathlib import Path
import shutil
root=Path.cwd();src=root/'.runtime/antezero/antezero-0.2.0';d=root/'.runtime/copyfast'
assert not (d/'python/antezero_sim.pyd').exists()
d.mkdir(exist_ok=True);(d/'python').mkdir(exist_ok=True)
for name in ('Cargo.lock','Cargo.toml'):shutil.copyfile(src/name,d/name)
shutil.copytree(src/'sim',d/'sim',dirs_exist_ok=True,ignore=shutil.ignore_patterns('target','*.pyc','__pycache__'))
v=d/'sim/py/src/vecenv.rs';s=v.read_text()
i=s.index('\t/// Replaces env ')
s=s[:i]+'''    /// Training only. Install already independently resampled games; observe once.
    fn install_worlds(&mut self, py:Python<'_>, worlds:Vec<Py<Game>>)->PyResult<()> {
        if worlds.len()!=self.slots.len(){return Err(PyValueError::new_err("batch mismatch"));}
        for (i,w) in worlds.into_iter().enumerate() {
            let mut g=w.borrow(py).g.clone();
            if g.is_terminal(){return Err(PyValueError::new_err("terminal initial world"));}
            configure(&mut g,&self.cfg);
            self.slots[i].install(g,Origin::Fresh,&self.cfg.reward);
            self.slots[i].previews.clear();
        }
        self.observe(py)
    }
'''+s[i:];v.write_text(s)
