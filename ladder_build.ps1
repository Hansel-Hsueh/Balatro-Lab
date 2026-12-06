$ErrorActionPreference='Stop'
$base=(Get-Location).Path
$az=Join-Path $base '.runtime/ladder_precision'
$env:RUSTUP_HOME="$base/.runtime/rustup"; $env:CARGO_HOME="$base/.runtime/cargo"
$llvm=(Get-ChildItem "$base/.runtime" -Directory -Filter 'llvm-mingw-*'|Select-Object -First 1).FullName
$env:Path="$llvm/bin;$env:CARGO_HOME/bin;$env:Path"
$env:CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=(Get-ChildItem "$env:RUSTUP_HOME/toolchains" -Recurse -Filter 'x86_64-w64-mingw32-gcc.exe'|Select-Object -First 1).FullName
$env:CC='x86_64-w64-mingw32-clang.exe'; $env:AR='llvm-ar.exe'
$env:PYO3_PYTHON="$base/.venv/Scripts/python.exe"
$gcc=(Get-ChildItem "$env:RUSTUP_HOME/toolchains" -Recurse -Filter 'libgcc_eh.a' | Select-Object -First 1).Directory.FullName
$env:RUSTFLAGS="-Clink-self-contained=yes -Lnative=$gcc"
$env:PYO3_BUILD_EXTENSION_MODULE='1'
$env:CARGO_PROFILE_RELEASE_LTO='thin';$env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS='8'
$env:CARGO_BUILD_JOBS='6'
cargo build --locked --manifest-path "$az/Cargo.toml" --release -p antezero-sim
if($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
Copy-Item "$az/target/release/antezero_sim.dll" "$az/python/antezero_sim.pyd" -Force
$env:PYTHONPATH="$az/python"
& $env:PYO3_PYTHON -c "import antezero_sim as a;print(a.__file__,a.MAX_OPS)"
