"""Build a separate offline numeric simulator that accepts public round observations."""
import os
from pathlib import Path
import shutil
import subprocess

root=Path(__file__).resolve().parent
runtime=root/".runtime"
source=runtime/"copyfast/sim/py"
out=runtime/"public-round-engine"
out.mkdir(exist_ok=True)
src=out/"src";src.mkdir(exist_ok=True)
for name in ["game.rs","vecenv.rs","rows.rs"]:
    shutil.copyfile(source/"src"/name,src/name)
manifest=(source/"Cargo.toml").read_text().replace('name = "antezero-sim"','name = "balatro-public-rounds"').replace(
    'name = "antezero_sim"','name = "balatro_public_rounds"').replace('path = ".."','path = "../copyfast/sim"')
manifest=manifest[:manifest.index("[lints]")]+"[workspace]\n"
(out/"Cargo.toml").write_text(manifest,encoding="utf8")
lib=(source/"src/lib.rs").read_text().replace("mod game;","mod game;\nmod public_view;").replace(
    "fn antezero_sim(","fn balatro_public_rounds(").replace("m.add_class::<game::Game>()?;",
    "m.add_class::<game::Game>()?;\n    m.add_function(wrap_pyfunction!(public_view::public_round,m)?)?;")
(src/"lib.rs").write_text(lib,encoding="utf8")
base=(root/"native_preview/src/lib.rs").read_text()
base=base[:base.index("#[pyfunction]")]+(root/"native_preview/src/public_world.rs").read_text()
(src/"public_view.rs").write_text(base,encoding="utf8")
cargo=runtime/"cargo";rust=runtime/"rustup"
linker=next((rust/"toolchains").rglob("x86_64-w64-mingw32-gcc.exe"))
gcc=next((rust/"toolchains").rglob("libgcc_eh.a")).parent
llvm=next(runtime.glob("llvm-mingw-*/bin"))
target=runtime/"copyfast/target"
env=dict(os.environ,RUSTUP_HOME=str(rust),CARGO_HOME=str(cargo),CARGO_BUILD_JOBS="4",CARGO_TARGET_DIR=str(target),
         CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=str(linker),CC="x86_64-w64-mingw32-clang.exe",AR="llvm-ar.exe",
         PYO3_BUILD_EXTENSION_MODULE="1",PYO3_PYTHON=str(root/".venv/Scripts/python.exe"),
         RUSTFLAGS=f"-Clink-self-contained=yes -Lnative={gcc}")
env["PATH"]=os.pathsep.join([str(llvm),str(cargo/"bin"),env["PATH"]])
subprocess.run([str(cargo/"bin/cargo.exe"),"build","--offline","--release","--manifest-path",str(out/"Cargo.toml")],
               check=True,env=env)
shutil.copyfile(target/"release/balatro_public_rounds.dll",runtime/"balatro_public_rounds.pyd")
