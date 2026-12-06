from pathlib import Path
d=Path('.runtime/copyfast');p=d/'sim/py/src/vecenv.rs';s=p.read_text()
assert 'fn danger_search(' not in s
key='    fn game(&self, i: usize)'
assert key in s
s=s.replace(key,'''    fn danger_search(&self,py:Python<'_>,ops:Vec<i32>,cards:Vec<u32>,dest:Vec<i32>,screen:usize,confirm:usize,depth:i32)->Vec<(i32,u32,i32,i32)> {
        py.detach(||self.pool.install(||self.slots.par_iter().enumerate().map(|(i,s)|odds_guard(s,ops[i],cards[i],dest[i],screen,confirm,depth)).collect()))
    }
'''+key)
p.write_text(s+Path('odds_guard.rs').read_text());