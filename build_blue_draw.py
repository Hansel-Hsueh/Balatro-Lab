"""Build the Blue Stake public draw calculator separately from certified modules."""
import os
from pathlib import Path
import shutil
import subprocess

root=Path(__file__).resolve().parent
runtime=root/".runtime";crate=runtime/"blue-draw-preview";src=crate/"src"
src.mkdir(parents=True,exist_ok=True)
original=root/"native_preview"
prefix=(original/"src/lib.rs").read_text(encoding="utf8").split("#[pyfunction]",1)[0]
module='''
mod blue_draw;
#[pymodule]
fn balatro_blue_draw(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(blue_draw::choose_draw, m)?)?;
    Ok(())
}
'''
(src/"lib.rs").write_text(prefix+module,encoding="utf8")
shutil.copyfile(original/"src/blue_draw.rs",src/"blue_draw.rs")
manifest=(original/"Cargo.toml").read_text().replace("balatro-visible-preview","balatro-blue-draw").replace("balatro_visible_preview","balatro_blue_draw").replace("../.runtime/copyfast/sim","../copyfast/sim")
(crate/"Cargo.toml").write_text(manifest,encoding="utf8")
rust=runtime/"rustup";cargo=runtime/"cargo";llvm=next(runtime.glob("llvm-mingw-*/bin"))
link=next((rust/"toolchains").rglob("x86_64-w64-mingw32-gcc.exe"));gcc=next((rust/"toolchains").rglob("libgcc_eh.a")).parent
target=runtime/"visible-preview-target"
env=dict(os.environ,RUSTUP_HOME=str(rust),CARGO_HOME=str(cargo),CARGO_TARGET_DIR=str(target),CARGO_BUILD_JOBS="4",
   CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=str(link),CC="x86_64-w64-mingw32-clang.exe",AR="llvm-ar.exe",
   PYO3_BUILD_EXTENSION_MODULE="1",PYO3_PYTHON=str(root/".venv/Scripts/python.exe"),RUSTFLAGS=f"-Clink-self-contained=yes -Lnative={gcc}")
env["PATH"]=os.pathsep.join((str(llvm),str(cargo/"bin"),env["PATH"]))
subprocess.run([str(cargo/"bin/cargo.exe"),"build","--offline","--manifest-path",str(crate/"Cargo.toml"),"--release"],env=env,check=True)
shutil.copyfile(target/"release/balatro_blue_draw.dll",runtime/"balatro_blue_draw.pyd")
