param([switch]$NoBrowser, [ValidateRange(1,16)][int]$TorchThreads)

if ($PSBoundParameters.ContainsKey('TorchThreads')) { $env:BALATRO_LAB_TORCH_THREADS = "$TorchThreads" }

$Host.UI.RawUI.WindowTitle = 'Balatro Lab - PowerShell'
Set-Location -LiteralPath $PSScriptRoot
Write-Host 'Balatro Lab - keep this PowerShell window open while using the workbench.'
Write-Host 'To stop the server, pause training in the browser first, then press Ctrl+C here.'
$serverArgs = @('-u', 'lab_server.py')
if ($NoBrowser) { $serverArgs += '--no-browser' }
& '.\.venv\Scripts\python.exe' @serverArgs
if ($LASTEXITCODE -ne 0) { Write-Host "Workbench exited with code $LASTEXITCODE." }
