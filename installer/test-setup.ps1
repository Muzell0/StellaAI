# Tries Stella-Setup.exe end to end in a throwaway folder, the way a person would use it:
#   1. install                  -> her files, her Python, shortcuts, an entry in Settings > Apps
#   2. run it again on top      -> repairs, and your data survives
#   3. uninstall, keeping data  -> folder, shortcuts and Settings entry gone, her memory left in %APPDATA%\Stella,
#                                  settings kept in %APPDATA%\Stella\kept
#   4. install again            -> the kept data comes back
#   5. uninstall with /DELETEDATA -> everything gone, %APPDATA%\Stella too
#   6. a folder with a copy of Stella the setup didn't make (like a dev copy) is refused and left alone
# Run: powershell -ExecutionPolicy Bypass -File installer\test-setup.ps1 [-Setup dist\Stella-Setup.exe] [-Dir <throwaway folder>]
# GitHub Actions runs it on every setup build. It won't run on a PC that already has Stella installed (it would
# replace that install's shortcuts and Settings entry) unless you pass -Force.
param(
    [string] $Setup = (Join-Path (Split-Path -Parent $PSScriptRoot) "dist\Stella-Setup.exe"),
    [string] $Dir = (Join-Path $env:TEMP "stella-setup-test\Stella"),
    [switch] $Force
)
$ErrorActionPreference = "Stop"
$Key = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\{6F3C2B7E-58A1-4C9D-9E2F-3A7B1D4C8E51}_is1"
$StartMenu = Join-Path ([Environment]::GetFolderPath("Programs")) "Stella.lnk"
$Desktop = Join-Path ([Environment]::GetFolderPath("Desktop")) "Stella.lnk"
$Startup = Join-Path ([Environment]::GetFolderPath("Startup")) "Stella.lnk"
$Data = Join-Path $env:APPDATA "Stella"
$Kept = Join-Path $Data "kept"
$Logs = Join-Path (Split-Path $Dir) "logs"
$script:failed = 0

function Check($what, [bool] $ok) {
    if ($ok) { Write-Host "  ok    $what" } else { Write-Host "  FAIL  $what" -ForegroundColor Red; $script:failed++ }
}
function Show-Log {
    $l = Join-Path $Data "setup.log"
    if (Test-Path $l) { Write-Host "---- setup.log (last 40 lines) ----"; Get-Content $l -Tail 40 }
}
function Install($name, $target = $Dir) {
    Write-Host "`n== $name =="
    $t = Get-Date
    $p = Start-Process -FilePath $Setup -PassThru -ArgumentList @(
        "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/DIR=`"$target`"", "/TASKS=desktopicon",
        "/LOG=`"$(Join-Path $Logs ($name -replace '\W', '-')).log`"")
    # A silent setup stuck on a box nobody can see would wait forever: give up after 30 minutes.
    if (-not $p.WaitForExit(30 * 60 * 1000)) {
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        Write-Host "  setup hung (killed after 30 minutes)"
        return -1
    }
    Write-Host ("  took {0:N0}s, exit code {1}" -f ((Get-Date) - $t).TotalSeconds, $p.ExitCode)
    return $p.ExitCode
}
function Uninstall($name, [string[]] $extra = @()) {
    Write-Host "`n== $name =="
    $u = Join-Path $Dir "unins000.exe"
    Check "uninstaller is there" (Test-Path $u)
    $p = Start-Process -FilePath $u -PassThru -ArgumentList (@("/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART") + $extra)
    if (-not $p.WaitForExit(5 * 60 * 1000)) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue; Write-Host "  uninstaller hung (killed)" }
    # The uninstaller hands off to a copy of itself in TEMP and returns at once: wait for that copy to finish.
    foreach ($i in 1..180) { if (-not (Test-Path $Key) -and -not (Test-Path $Dir)) { break }; Start-Sleep 1 }
}
function Check-Installed {
    Check "Stella.exe is there" (Test-Path (Join-Path $Dir "Stella.exe"))
    Check "her Python is set up" (Test-Path (Join-Path $Dir ".venv\Scripts\python.exe"))
    Check "her windowless Python for engine mode (module.json's start program)" (Test-Path (Join-Path $Dir ".venv\Scripts\pythonw.exe"))
    Check "module.json is there" (Test-Path (Join-Path $Dir "module.json"))
    Check "the folder is marked as made by the setup" (Test-Path (Join-Path $Dir ".stella-setup"))
    Check "Start menu shortcut" (Test-Path $StartMenu)
    Check "desktop shortcut (picked)" (Test-Path $Desktop)
    Check "no start-with-Windows shortcut (off by default)" (-not (Test-Path $Startup))
    Check "listed in Settings > Apps" (Test-Path $Key)
    $help = & (Join-Path $Dir ".venv\Scripts\python.exe") (Join-Path $Dir "main.py") --help
    Check "her packages load (main.py --help)" ($LASTEXITCODE -eq 0)
    Check "she knows engine mode (--engine, --no-update, --window)" ((($help -join " ") -match "--engine") -and
                                                                    (($help -join " ") -match "--no-update") -and
                                                                    (($help -join " ") -match "--window"))
    & (Join-Path $Dir ".venv\Scripts\python.exe") -c "import sys; sys.path.insert(0, r'$Dir'); from stella import paths, standard; assert standard.DEFAULT_PORT == 8766; assert str(paths.data_dir()).lower() == r'$Data'.lower(), paths.data_dir()" 2>$null
    Check "her page's port is 8766 and her data folder is %APPDATA%\Stella" ($LASTEXITCODE -eq 0)
    & (Join-Path $Dir ".venv\Scripts\python.exe") -c "import pystray, PIL" 2>$null
    Check "the tray icon's packages load (pystray, Pillow)" ($LASTEXITCODE -eq 0)
    & (Join-Path $Dir ".venv\Scripts\python.exe") (Join-Path $Dir "updater.py") | Out-Null
    Check "the updater runs" ($LASTEXITCODE -eq 0)
}
function Check-Removed {
    Check "install folder removed" (-not (Test-Path $Dir))
    Check "Start menu shortcut removed" (-not (Test-Path $StartMenu))
    Check "desktop shortcut removed" (-not (Test-Path $Desktop))
    Check "gone from Settings > Apps" (-not (Test-Path $Key))
}

if (-not (Test-Path $Setup)) { throw "No setup at $Setup. Build it first: installer\build.ps1" }
if ((Test-Path $Key) -and -not $Force) {
    throw "Stella is already installed on this PC. This test would replace its shortcuts and Settings entry, so it stops here (-Force to run anyway)."
}
if ((Test-Path $Kept) -and -not $Force) {
    throw "$Kept has data kept from an uninstall. This test would use it and then delete it, so it stops here (-Force to run anyway)."
}
if (Test-Path (Split-Path $Dir)) { Remove-Item -Recurse -Force (Split-Path $Dir) }
New-Item -ItemType Directory -Force $Logs | Out-Null

try {
    # 1. Install
    Check "setup finished" ((Install "install") -eq 0)
    Check-Installed
    New-Item -ItemType Directory -Force (Join-Path $Dir "data") | Out-Null
    Set-Content (Join-Path $Dir "data\facts.md") "- lifts on Mondays"
    Set-Content (Join-Path $Dir "config.local.yaml") "assistant:`n  user_name: Tester"
    New-Item -ItemType Directory -Force (Join-Path $Data "chats") | Out-Null
    Set-Content (Join-Path $Data "chats\test-chat.json") '{"title": "kept chat"}'

    # 2. Again, over the top
    Check "setup finished" ((Install "run again over the top") -eq 0)
    Check-Installed
    Check "her memory survived" ((Get-Content (Join-Path $Dir "data\facts.md") -Raw) -match "Mondays")
    Check "settings survived" (Test-Path (Join-Path $Dir "config.local.yaml"))

    # 3. Uninstall, keeping data (what a silent uninstall does; the normal one asks, No by default)
    Uninstall "uninstall, keep data"
    Check-Removed
    Check "her memory kept in %APPDATA%\Stella\kept" (Test-Path (Join-Path $Kept "data\facts.md"))
    Check "settings kept" (Test-Path (Join-Path $Kept "config.local.yaml"))
    Check "her chats left where they live (%APPDATA%\Stella)" (Test-Path (Join-Path $Data "chats\test-chat.json"))

    # 4. Install again: the kept data comes back
    Check "setup finished" ((Install "install again") -eq 0)
    Check-Installed
    Check "her memory came back" ((Get-Content (Join-Path $Dir "data\facts.md") -Raw) -match "Mondays")
    Check "settings came back" (Test-Path (Join-Path $Dir "config.local.yaml"))
    Check "kept folder cleared" (-not (Test-Path $Kept))
    Check "her chats are still there" (Test-Path (Join-Path $Data "chats\test-chat.json"))
    $dirty = git -C $Dir status --porcelain --untracked-files=no
    Check "the code is a clean copy, so updates still work" (-not $dirty)

    # 5. Uninstall and delete data
    Uninstall "uninstall, delete data" @("/DELETEDATA")
    Check-Removed
    Check "saved data deleted (%APPDATA%\Stella)" (-not (Test-Path $Data))

    # 6. A copy of Stella the setup didn't make is refused and left alone
    $dev = Join-Path (Split-Path $Dir) "DevCopy"
    New-Item -ItemType Directory -Force $dev | Out-Null
    Set-Content (Join-Path $dev "main.py") "# my work in progress"
    Check "setup refuses a folder it didn't make" ((Install "refuse a dev copy" $dev) -ne 0)
    Check "that folder is left as it was" (((Get-Content (Join-Path $dev "main.py") -Raw) -match "work in progress") -and
                                           @(Get-ChildItem -Force $dev).Count -eq 1)
    Check "nothing registered for it" (-not (Test-Path $Key))
} catch {
    Write-Host "  FAIL  $_" -ForegroundColor Red; $script:failed++
} finally {
    if ($script:failed) { Show-Log }
    if (Test-Path (Join-Path $Dir "unins000.exe")) { Uninstall "clean up" @("/DELETEDATA") }
    if (Test-Path $Data) { Remove-Item -Recurse -Force $Data }
}

Write-Host ""
if ($script:failed) { Write-Host "$($script:failed) check(s) failed" -ForegroundColor Red; exit 1 }
Write-Host "All setup checks passed" -ForegroundColor Green
