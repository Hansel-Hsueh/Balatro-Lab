"""Build the pinned public reference simulator as a separate local Python extension."""
from pathlib import Path
import os
import shutil
import subprocess
import sys

root=Path(__file__).resolve().parent
runtime=root/".runtime";source=runtime/"forkei-teacher/engine-py"
target=runtime/"teacher-target"
cargo=runtime/"cargo";rust=runtime/"rustup"
linker=next((rust/"toolchains").rglob("x86_64-w64-mingw32-gcc.exe"))
gcc=next((rust/"toolchains").rglob("libgcc_eh.a")).parent
llvm=next(runtime.glob("llvm-mingw-*/bin"))
env=dict(os.environ,RUSTUP_HOME=str(rust),CARGO_HOME=str(cargo),CARGO_BUILD_JOBS="4",CARGO_TARGET_DIR=str(target),
         CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=str(linker),CC="x86_64-w64-mingw32-clang.exe",AR="llvm-ar.exe",
         PYO3_BUILD_EXTENSION_MODULE="1",PYO3_PYTHON=str(root/".venv/Scripts/python.exe"),
         RUSTFLAGS=f"-Clink-self-contained=yes -Lnative={gcc}")
env["PATH"]=os.pathsep.join([str(llvm),str(cargo/"bin"),env["PATH"]])
manifest=["--manifest-path",str(source/"Cargo.toml"),"--locked"]
subprocess.run([str(cargo/"bin/cargo.exe"),"fetch",*manifest],cwd=root,env=env,check=True)
subprocess.run([str(cargo/"bin/cargo.exe"),"build","--release","--offline","--lib","--features","extension-module",
                *manifest],cwd=root,env=env,check=True)
dest=runtime/"forkei-python";dest.mkdir(exist_ok=True)
shutil.copyfile(target/"release/balatro_env.dll",dest/"balatro_env.pyd")
