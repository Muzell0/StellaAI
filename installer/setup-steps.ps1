# Run by Stella-Setup.exe, one step at a time, with no window. Writes what it did to the log file.
# Exit codes: 0 done, 10 no Git, 11 couldn't download, 12 no Python, 13 packages failed, 14 bad folder,
#             15 no Ollama, 16 couldn't download the brain (15 and 16 are warnings: Stella still installs).
# Copied from Parallax's installer/setup-steps.ps1, plus Stella's extras: CUDA PyTorch, her hidden browser,
# Ollama and her brain, and putting back the data a "keep my data" uninstall saved.
param(
    [Parameter(Mandatory)] [ValidateSet("git", "code", "python", "packages", "brain")] [string] $Step,
    [Parameter(Mandatory)] [string] $Dest,
    [Parameter(Mandatory)] [string] $Log
)
$ErrorActionPreference = "Continue"
$Repo = "https://github.com/Muzell0/StellaAI.git"
# Only the setup's own test (GitHub Actions) changes this, to try a pull request's code. Normally main.
$Branch = if ($env:STELLA_SETUP_BRANCH) { $env:STELLA_SETUP_BRANCH } else { "main" }
$Marker = ".stella-setup"   # this setup made this folder (so it may update, repair and uninstall it)
$Kept = Join-Path $env:APPDATA "Stella\kept"   # where "keep my data" puts her memory and your settings

function Say($m) { Add-Content -Path $Log -Value ("{0}  [{1}] {2}" -f (Get-Date -Format "HH:mm:ss"), $Step, $m) -Encoding UTF8 }
function Run($exe, [string[]] $a) {
    Say ("> " + (Split-Path $exe -Leaf) + " " + ($a -join " "))
    $out = & $exe @a 2>&1
    $out | ForEach-Object { Say ("  " + $_) }
    return $LASTEXITCODE
}
function Find-Git {
    $g = Get-Command git -ErrorAction SilentlyContinue
    if ($g) { return $g.Source }
    foreach ($p in @("$env:ProgramFiles\Git\cmd\git.exe", "$env:LOCALAPPDATA\Programs\Git\cmd\git.exe")) { if (Test-Path $p) { return $p } }
    return $null
}
function Find-Ollama {
    $o = Get-Command ollama -ErrorAction SilentlyContinue
    if ($o) { return $o.Source }
    foreach ($p in @("$env:LOCALAPPDATA\Programs\Ollama\ollama.exe", "$env:ProgramFiles\Ollama\ollama.exe")) { if (Test-Path $p) { return $p } }
    return $null
}
function Find-Nvidia {
    # The setup is a 32-bit program, and Windows shows those a different System32, without nvidia-smi in it.
    # Sysnative is the real one.
    $n = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($n) { return $n.Source }
    foreach ($p in @("$env:windir\Sysnative\nvidia-smi.exe", "$env:windir\System32\nvidia-smi.exe")) { if (Test-Path $p) { return $p } }
    return $null
}

switch ($Step) {
    "git" {
        if (Find-Git) { Say "Git found"; exit 0 }
        Say "Git not found, installing it with winget"
        Run "winget" @("install", "--id", "Git.Git", "-e", "--source", "winget", "--accept-package-agreements",
                       "--accept-source-agreements", "--disable-interactivity") | Out-Null
        if (Find-Git) { exit 0 } else { exit 10 }
    }
    "code" {
        $git = Find-Git
        if (-not $git) { exit 10 }
        $env:GIT_TERMINAL_PROMPT = "0"
        if (Test-Path (Join-Path $Dest "main.py")) {
            if (-not (Test-Path (Join-Path $Dest $Marker))) { Say "Folder has a copy of Stella this setup didn't make"; exit 14 }
            # Already here: bring it up to date the same way Stella.exe does, only if it's a clean copy of the branch.
            $b = (& $git -C $Dest rev-parse --abbrev-ref HEAD 2>$null)
            $dirty = (& $git -C $Dest status --porcelain --untracked-files=no 2>$null)
            if ($b -eq $Branch -and -not $dirty) {
                $c = Run $git @("-C", $Dest, "fetch", "--quiet", "origin", $Branch)
                if ($c -eq 0) { Run $git @("-C", $Dest, "reset", "--hard", "--quiet", "origin/$Branch") | Out-Null }
            } else { Say "Left the code as it is (on $b, or it has changes)" }
        } else {
            if ((Test-Path $Dest) -and (Get-ChildItem -Force $Dest | Select-Object -First 1)) {
                Say "Folder isn't empty and isn't Stella"; exit 14
            }
            $c = Run $git @("clone", "--quiet", "--branch", $Branch, $Repo, $Dest)
            if ($c -ne 0 -or -not (Test-Path (Join-Path $Dest "main.py"))) { exit 11 }
            Set-Content -Path (Join-Path $Dest $Marker) -Value "Made by Stella-Setup.exe. Its uninstaller removes this folder." -Encoding UTF8
        }
        if (Test-Path $Kept) {
            # A "keep my data" uninstall saved these: put them back (they're all files git ignores).
            Say "Putting back the data kept from the last uninstall"
            robocopy $Kept $Dest /E /NFL /NDL /NJH /NJS /NP | Out-Null
            if ($LASTEXITCODE -lt 8) { Remove-Item -Recurse -Force $Kept } else { Say "Couldn't put it all back: it's still in $Kept" }
        }
        exit 0
    }
    "python" {
        $venv = Join-Path $Dest ".venv\Scripts\python.exe"
        if (Test-Path $venv) { Say "Stella's Python is already set up"; exit 0 }
        $py = $null
        # 3.11 first: what Stella is built on. Kokoro (her voice) doesn't support 3.13 yet.
        foreach ($v in @("3.11", "3.12", "3.10")) {
            if (-not $py -and (Get-Command py -ErrorAction SilentlyContinue)) {
                & py "-$v" -c "import sys" 2>$null; if ($LASTEXITCODE -eq 0) { $py = @("py", "-$v") }
            }
        }
        if (-not $py) {
            foreach ($v in @("311", "312", "310")) {
                $p = "$env:LOCALAPPDATA\Programs\Python\Python$v\python.exe"
                if (-not $py -and (Test-Path $p)) { $py = @($p) }
            }
        }
        if (-not $py) {
            # A python on PATH, if it's 3.10 to 3.12 (the Microsoft Store stub fails this check).
            $p = Get-Command python -ErrorAction SilentlyContinue
            if ($p) { & $p.Source -c "import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)" 2>$null
                      if ($LASTEXITCODE -eq 0) { $py = @($p.Source) } }
        }
        if (-not $py) {
            Say "No Python 3.10 to 3.12 found, installing 3.11 just for Stella (PATH is left alone)"
            Run "winget" @("install", "--id", "Python.Python.3.11", "-e", "--source", "winget", "--accept-package-agreements",
                           "--accept-source-agreements", "--disable-interactivity", "--override",
                           "/quiet InstallAllUsers=0 PrependPath=0 Include_launcher=0") | Out-Null
            $p = "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
            if (Test-Path $p) { $py = @($p) } else { exit 12 }
        }
        $exe = $py[0]; $rest = @(); if ($py.Count -gt 1) { $rest = $py[1..($py.Count - 1)] }
        $c = Run $exe ($rest + @("-m", "venv", (Join-Path $Dest ".venv")))
        if ($c -eq 0 -and (Test-Path $venv)) { exit 0 } else { exit 12 }
    }
    "packages" {
        $venv = Join-Path $Dest ".venv\Scripts\python.exe"
        Run $venv @("-m", "pip", "install", "--disable-pip-version-check", "--quiet", "--upgrade", "pip") | Out-Null
        # PyTorch before everything else (see the README): the CUDA build on an Nvidia PC, the normal one otherwise.
        $nvidia = Find-Nvidia
        & $venv -c "import torch" 2>$null
        $missing = $LASTEXITCODE -ne 0
        if (-not $missing -and $nvidia) {
            # Setups before this one could put the slow build on an Nvidia PC: running the setup again swaps it.
            & $venv -c "import sys, torch; sys.exit(0 if torch.version.cuda else 1)" 2>$null
            if ($LASTEXITCODE -ne 0) {
                Say "This PyTorch can't use the Nvidia GPU: swapping it"
                Run $venv @("-m", "pip", "uninstall", "--yes", "--quiet", "torch") | Out-Null
                $missing = $true
            }
        }
        if ($missing) {
            $torch = @("-m", "pip", "install", "--disable-pip-version-check", "--quiet", "torch")
            if ($nvidia) {
                Say "Nvidia GPU found: installing PyTorch with CUDA (about 3 GB)"
                $torch += @("--index-url", "https://download.pytorch.org/whl/cu128")
            } else { Say "No Nvidia GPU found: installing the normal PyTorch (Stella will be slower)" }
            if ((Run $venv $torch) -ne 0) { exit 13 }
        }
        $c = Run $venv @("-m", "pip", "install", "--disable-pip-version-check", "--quiet", "-r", (Join-Path $Dest "requirements.txt"))
        if ($c -ne 0) { exit 13 }
        # Her hidden browser, for reading web pages. Optional: without it she just can't browse.
        if ((Run $venv @("-m", "playwright", "install", "chromium")) -ne 0) { Say "Her browser didn't install (web browsing stays off)" }
        Run $venv @((Join-Path $Dest "updater.py"), "--mark-installed") | Out-Null
        exit 0
    }
    "brain" {
        $ollama = Find-Ollama
        if (-not $ollama) {
            Say "Ollama not found, installing it with winget"
            Run "winget" @("install", "--id", "Ollama.Ollama", "-e", "--source", "winget", "--accept-package-agreements",
                           "--accept-source-agreements", "--disable-interactivity") | Out-Null
            $ollama = Find-Ollama
            if (-not $ollama) { exit 15 }
        }
        $up = $false
        foreach ($i in 1..30) {
            try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 "http://127.0.0.1:11434/api/version" | Out-Null; $up = $true; break }
            catch { if ($i -eq 1) { Say "Starting Ollama"; Start-Process -WindowStyle Hidden $ollama "serve" }; Start-Sleep 1 }
        }
        if (-not $up) { Say "Ollama didn't start"; exit 16 }
        # Her brain is llm.model in config.yaml (the first "model:" line there).
        $model = (Select-String -Path (Join-Path $Dest "config.yaml") -Pattern '^\s+model:\s*([^\s#]+)' | Select-Object -First 1).Matches[0].Groups[1].Value
        if (-not $model) { $model = "qwen3:8b" }
        if ($model -eq "auto") {
            # Pick the Qwen3 that fits this graphics card (stella/gpucheck.py: 16 GB+ 14B, 10-12 GB 8B, less 4B)
            $venv = Join-Path $Dest ".venv\Scripts\python.exe"
            $picked = ""
            if (Test-Path $venv) {
                Push-Location $Dest
                try { $picked = (& $venv -m stella.gpucheck --pick-brain 2>$null | Select-Object -Last 1) } catch { }
                Pop-Location
            }
            if ($picked -and $picked -match '^[\w.:-]+$') { $model = $picked.Trim() } else { $model = "qwen3:8b" }
            Say "Picked her brain for this graphics card: $model"
        }
        $have = (& $ollama list 2>$null) -join "`n"
        if ($have -match [regex]::Escape($model)) { Say "Her brain ($model) is already downloaded"; exit 0 }
        Say "Downloading her brain ($model)"
        if ((Run $ollama @("pull", $model)) -ne 0) { exit 16 }
        exit 0
    }
}
