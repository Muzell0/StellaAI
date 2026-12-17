# Builds dist\Stella-Setup.exe with Inno Setup 6.
# Run: powershell -ExecutionPolicy Bypass -File installer\build.ps1
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$iscc = @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe", "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
          "$env:ProgramFiles\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { throw "Inno Setup 6 isn't installed. Get it with: winget install JRSoftware.InnoSetup" }
$sha = (git -C (Split-Path $here) rev-parse --short HEAD).Trim()
$ver = (Get-Date -Format "yyyy.M.d") + "+" + $sha
& $iscc "/Qp" "/DAppVer=$ver" (Join-Path $here "stella.iss")
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed ($LASTEXITCODE)" }
Get-Item (Join-Path (Split-Path $here) "dist\Stella-Setup.exe") | Select-Object Name, Length, LastWriteTime
