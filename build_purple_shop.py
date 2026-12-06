"""Build the isolated public shop simulator with the project's offline Rust toolchain."""
import os
from pathlib import Path
import shutil
import subprocess

ROOT=Path(__file__).resolve().parent
RUNTIME=ROOT/".runtime"


def build():
    binding=RUNTIME/"copyfast/sim/py";out=RUNTIME/"public-shop-engine";src=out/"src";src.mkdir(parents=True,exist_ok=True)
    for name in ("game.rs","vecenv.rs","rows.rs"):
        shutil.copyfile(binding/"src"/name,src/name)
    manifest=(binding/"Cargo.toml").read_text().replace('name = "antezero-sim"','name = "balatro-purple-shop"').replace(
        'name = "antezero_sim"','name = "balatro_purple_shop"').replace('path = ".."','path = "../copyfast/sim"')
    (out/"Cargo.toml").write_text(manifest.split("[lints]")[0]+"[workspace]\n",encoding="utf8")
    lib=(binding/"src/lib.rs").read_text().replace("mod game;","mod game;\nmod public_view;").replace(
        "fn antezero_sim(","fn balatro_purple_shop(").replace("m.add_class::<game::Game>()?;",
        "m.add_class::<game::Game>()?;\n    m.add_function(wrap_pyfunction!(public_view::shop::public_shop,m)?)?;")
    (src/"lib.rs").write_text(lib,encoding="utf8")
    views=ROOT/"native_preview/src"
    base=(views/"lib.rs").read_text().split("#[pyfunction]",1)[0]
    helpers=(views/"market.rs").read_text().split("#[pyfunction]",1)[0]
    (src/"public_view.rs").write_text(base+"\npub mod shop {\n"+helpers+(views/"purple_shop.rs").read_text()+"\n}\n",encoding="utf8")
    cargo=RUNTIME/"cargo";rust=RUNTIME/"rustup";target=RUNTIME/"copyfast/target"
    linker=next((rust/"toolchains").rglob("x86_64-w64-mingw32-gcc.exe"))
    gcc=next((rust/"toolchains").rglob("libgcc_eh.a")).parent;llvm=next(RUNTIME.glob("llvm-mingw-*/bin"))
    env=dict(os.environ,RUSTUP_HOME=str(rust),CARGO_HOME=str(cargo),CARGO_BUILD_JOBS="2",CARGO_TARGET_DIR=str(target),
             CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=str(linker),CC="x86_64-w64-mingw32-clang.exe",AR="llvm-ar.exe",
             PYO3_BUILD_EXTENSION_MODULE="1",PYO3_PYTHON=str(ROOT/".venv/Scripts/python.exe"),
             RUSTFLAGS=f"-Clink-self-contained=yes -Lnative={gcc}")
    env["PATH"]=os.pathsep.join((str(llvm),str(cargo/"bin"),env["PATH"]))
    subprocess.run([str(cargo/"bin/cargo.exe"),"build","--offline","--release","--manifest-path",str(out/"Cargo.toml")],env=env,check=True)
    shutil.copyfile(target/"release/balatro_purple_shop.dll",RUNTIME/"balatro_purple_shop.pyd")


if __name__=="__main__":build()
