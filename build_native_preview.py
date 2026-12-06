"""Offline Windows build for the workspace-local observation scorer."""
from pathlib import Path
import os
import shutil
import subprocess
import sys

root=Path(__file__).resolve().parent
runtime=root/".runtime"
rust=runtime/"rustup"
cargo=runtime/"cargo"
llvm=next(runtime.glob("llvm-mingw-*/bin"))
linker=next((rust/"toolchains").rglob("x86_64-w64-mingw32-gcc.exe"))
gcc=next((rust/"toolchains").rglob("libgcc_eh.a")).parent
out=runtime/"visible-preview-target"
env=dict(os.environ,RUSTUP_HOME=str(rust),CARGO_HOME=str(cargo),CARGO_BUILD_JOBS="4",
         CARGO_TARGET_DIR=str(out),CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=str(linker),
         CC="x86_64-w64-mingw32-clang.exe",AR="llvm-ar.exe",PYO3_BUILD_EXTENSION_MODULE="1",
         PYO3_PYTHON=str(root/".venv/Scripts/python.exe"),RUSTFLAGS=f"-Clink-self-contained=yes -Lnative={gcc}")
env["PATH"]=os.pathsep.join([str(llvm),str(cargo/"bin"),env["PATH"]])
subprocess.run([str(cargo/"bin/cargo.exe"),"build","--offline","--manifest-path",
                str(root/"native_preview/Cargo.toml"),"--release"],check=True,env=env)
filename=("balatro_market_preview.pyd" if "--market-only" in sys.argv[1:] else
          "balatro_order_preview.pyd" if "--order-only" in sys.argv[1:] else
          "balatro_candidate_preview.pyd" if "--candidates-only" in sys.argv[1:] else
          "balatro_finish_preview.pyd" if "--finish-only" in sys.argv[1:] else
          "balatro_round_preview.pyd" if "--round-only" in sys.argv[1:] else "balatro_visible_preview.pyd")
shutil.copyfile(out/"release/balatro_visible_preview.dll",runtime/filename)
