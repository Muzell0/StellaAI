; Stella-Setup.exe: a normal Windows installer for Stella. Copied from Parallax's installer/parallax.iss.
; Build it with installer\build.ps1 (needs Inno Setup 6). Output: dist\Stella-Setup.exe
;
; What it does: asks where to install (default %LOCALAPPDATA%\Programs\Stella, no admin needed),
; downloads Stella from GitHub, sets up her own Python and packages, optionally installs Ollama and
; downloads her brain, adds Start menu and (optional) desktop and start-with-Windows shortcuts, and
; registers an uninstaller in Settings > Apps. Stella still updates herself from GitHub each time she opens.
;
; Her memory (chats, facts, alarms, settings.json) lives in %APPDATA%\Stella, never in the install folder, so
; updates and uninstalling never touch it (stella/paths.py; her first start copies an old data\ folder there).
; Your settings files still live in the install folder (config.local.yaml, .env, about_me.md, voice clips).
; The uninstaller asks before deleting your data: if you keep it, %APPDATA%\Stella stays as it is and the
; settings files wait in %APPDATA%\Stella\kept, coming back on a reinstall.
; Scripted uninstall: unins000.exe /VERYSILENT keeps them, add /DELETEDATA to delete them too.

#ifndef AppVer
  #define AppVer "1.0"
#endif

[Setup]
AppId={{6F3C2B7E-58A1-4C9D-9E2F-3A7B1D4C8E51}
AppName=Stella
AppVersion={#AppVer}
AppVerName=Stella
AppPublisher=Muzell0
AppComments=Your local voice assistant
DefaultDirName={userpf}\Stella
UsePreviousAppDir=yes
DirExistsWarning=no
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=Stella-Setup
SetupIconFile=..\assets\icon\stella.ico
UninstallDisplayIcon={app}\Stella.exe
UninstallDisplayName=Stella
WizardStyle=modern
Compression=lzma2
SolidCompression=yes
CloseApplications=no

[Messages]
WelcomeLabel2=This sets up Stella, your local voice assistant.%n%nIt downloads Stella from GitHub, sets up a Python just for Stella and her packages, and can install Ollama and download her brain.%n%nThat's a big download (about 10 GB with the brain) and can take 20 minutes or more.%n%nWhen it's done you can delete this setup file.

[Tasks]
Name: "brain"; Description: "Install Ollama and download Stella's brain (Qwen3 sized to your graphics card, 3 to 9 GB)"; GroupDescription: "Her brain:"
Name: "desktopicon"; Description: "Put a shortcut on the desktop"; GroupDescription: "Shortcuts:"
Name: "startup"; Description: "Start Stella with Windows (minimized, listening)"; GroupDescription: "Shortcuts:"; Flags: unchecked

[Files]
Source: "setup-steps.ps1"; Flags: dontcopy

[Icons]
Name: "{userprograms}\Stella"; Filename: "{app}\Stella.exe"; WorkingDir: "{app}"; Comment: "Stella"
Name: "{userdesktop}\Stella"; Filename: "{app}\Stella.exe"; WorkingDir: "{app}"; Comment: "Stella"; Tasks: desktopicon
Name: "{userstartup}\Stella"; Filename: "{app}\Stella.exe"; Parameters: "--minimized"; WorkingDir: "{app}"; Comment: "Stella"; Tasks: startup

[Run]
Filename: "{app}\Stella.exe"; WorkingDir: "{app}"; Description: "Open Stella now"; Flags: postinstall nowait skipifsilent

[UninstallDelete]
; Only ever a folder this setup made (checked on the folder page). Your data was moved out first if you kept it.
Type: filesandordirs; Name: "{app}"
Type: files; Name: "{userstartup}\Stella.lnk"

[Code]
var
  DeleteData: Boolean;

function LogPath(): String;
begin
  Result := ExpandConstant('{userappdata}\Stella\setup.log');
end;

{ An empty folder, or one this setup made before. A folder with a copy of Stella the setup didn't make
  (like your dev copy) is never used: the setup would update it and its uninstaller would delete it. }
function IsOurFolderOrEmpty(Dir: String): Boolean;
var
  F: TFindRec;
begin
  Result := True;
  if not DirExists(Dir) then exit;
  if FileExists(AddBackslash(Dir) + '.stella-setup') then exit;
  if FindFirst(AddBackslash(Dir) + '*', F) then
  try
    repeat
      if (F.Name <> '.') and (F.Name <> '..') then begin
        Result := False;
        exit;
      end;
    until not FindNext(F);
  finally
    FindClose(F);
  end;
end;

function BadFolderText(): String;
begin
  Result := 'That folder already has other things in it (or a copy of Stella this setup didn''t make). ' +
    'Pick an empty folder, or the folder this setup installed Stella in before.';
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  { Only in the wizard: a silent install has nobody to click this box (PrepareToInstall stops it instead). }
  if (CurPageID = wpSelectDir) and not WizardSilent and not IsOurFolderOrEmpty(WizardDirValue) then begin
    MsgBox(BadFolderText(), mbError, MB_OK);
    Result := False;
  end;
end;

{ Stella keeps running in her console, so close the copy in this folder before changing it. Only her own
  programs in that folder are matched (Stella.exe, launch.py, main.py, her voice server, anything run by her
  own Python, like a hub's "pythonw launch.py --engine"), never this setup, plus her app window (Edge or
  Chrome with her own profile in %APPDATA%\Stella\app-window), which would otherwise hold files in her data
  folder open. }
procedure StopStella(Dir: String);
var
  Code: Integer;
begin
  Exec('powershell.exe', '-NoProfile -NonInteractive -Command "$d=''' + Dir + '''; ' +
    '$hits=@(($d+''\Stella.exe''),($d+''\launch.py''),($d+''\main.py''),($d+''\scripts\voice_server.py''),' +
    '($d+''\.venv\Scripts\''),(Join-Path $env:APPDATA ''Stella\app-window'')); ' +
    'Get-CimInstance Win32_Process | Where-Object { $c=$_.CommandLine; $c -and ($hits | Where-Object { $c.IndexOf($_, [StringComparison]::OrdinalIgnoreCase) -ge 0 }) } ' +
    '| ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"',
    '', SW_HIDE, ewWaitUntilTerminated, Code);
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  { Checked again here for silent installs (/DIR=...): they skip the folder page, and this stops them cleanly
    (exit code 7) before anything in the folder is touched. }
  if not IsOurFolderOrEmpty(ExpandConstant('{app}')) then begin
    Result := BadFolderText();
    exit;
  end;
  StopStella(ExpandConstant('{app}'));
end;

function StepCode(Step: String): Integer;
begin
  if not Exec('powershell.exe', '-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "' +
      ExpandConstant('{tmp}\setup-steps.ps1') + '" -Step ' + Step + ' -Dest "' + ExpandConstant('{app}') +
      '" -Log "' + LogPath() + '"', '', SW_HIDE, ewWaitUntilTerminated, Result) then
    Result := 99;
end;

procedure RunStep(Step, Status: String);
var
  Code: Integer;
  Why: String;
begin
  WizardForm.StatusLabel.Caption := Status;
  WizardForm.Refresh;
  Code := StepCode(Step);
  if Code = 0 then exit;
  case Code of
    10: Why := 'Git isn''t installed and couldn''t be installed. Get it from git-scm.com, then run this setup again.';
    11: Why := 'Couldn''t download Stella from GitHub. Check this PC is signed in to the Muzell0 account and online, then run this setup again.';
    12: Why := 'Couldn''t set up Python for Stella. Install Python 3.11 from python.org, then run this setup again.';
    13: Why := 'Installing Stella''s packages failed. Check the internet connection and run this setup again.';
    14: Why := 'The install folder has other things in it. Pick an empty folder.';
  else
    Why := 'Something went wrong (code ' + IntToStr(Code) + ').';
  end;
  RaiseException(Why + #13#10#13#10 + 'Details: ' + LogPath());
end;

{ Her brain is optional for the install itself: if it fails, Stella is still installed and says so when she starts. }
procedure RunBrainStep();
var
  Code: Integer;
  Why: String;
begin
  WizardForm.StatusLabel.Caption := 'Installing Ollama and downloading Stella''s brain (3 to 9 GB, this is the long part)...';
  WizardForm.Refresh;
  Code := StepCode('brain');
  if Code = 0 then exit;
  if Code = 15 then
    Why := 'Ollama couldn''t be installed. Get it from ollama.com, then run Stella again: she tells you which brain to download'
  else
    Why := 'Her brain didn''t finish downloading. Run this setup again to repair it, or open a terminal and run: ollama pull qwen3:8b';
  SuppressibleMsgBox('Stella is installed, but she needs her brain to answer.' + #13#10#13#10 + Why + #13#10#13#10 +
    'Details: ' + LogPath(), mbInformation, MB_OK, IDOK);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssInstall then begin
    ForceDirectories(ExpandConstant('{userappdata}\Stella'));
    ExtractTemporaryFile('setup-steps.ps1');
    RunStep('git', 'Checking for Git...');
    RunStep('code', 'Downloading Stella from GitHub...');
    RunStep('python', 'Setting up Stella''s own Python...');
    RunStep('packages', 'Installing Stella''s packages (PyTorch, her voice and ears: several minutes)...');
    if WizardIsTaskSelected('brain') then
      RunBrainStep();
  end;
end;

function InitializeUninstall(): Boolean;
var
  I: Integer;
begin
  StopStella(ExpandConstant('{app}'));
  DeleteData := False;
  for I := 1 to ParamCount do
    if CompareText(ParamStr(I), '/DELETEDATA') = 0 then
      DeleteData := True;
  if not UninstallSilent then
    DeleteData := MsgBox('Also delete Stella''s saved data?' + #13#10#13#10 +
      'That''s her memory of your chats, the facts she knows about you and your alarms (in ' +
      ExpandConstant('{userappdata}\Stella') + '), and your settings (config.local.yaml, about_me.md, .env, ' +
      'your voice clips).' + #13#10#13#10 +
      'Say No to keep them: her memory stays in ' + ExpandConstant('{userappdata}\Stella') +
      ' and your settings wait in ' + ExpandConstant('{userappdata}\Stella\kept') +
      '. They''re used again if you install Stella again.', mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES;
  Result := True;
end;

{ "Keep my data": her memory is already safe in %APPDATA%\Stella. This saves your settings files from the
  install folder before it's deleted, plus its old data\ folder if there is one (from before her memory
  moved; her first start copied it, and it stays as a backup). These are all files git ignores, so putting
  them back later never gets in the way of her updates. }
procedure KeepData(Dir: String);
var
  Code: Integer;
begin
  Exec('powershell.exe', '-NoProfile -NonInteractive -Command "$d=''' + Dir + '''; $k=''' +
    ExpandConstant('{userappdata}\Stella\kept') + '''; ' +
    'New-Item -ItemType Directory -Force $k | Out-Null; ' +
    '$dd=Join-Path $d ''data''; if (Test-Path $dd) { robocopy $dd (Join-Path $k ''data'') /E /NFL /NDL /NJH /NJS /NP | Out-Null }; ' +
    'foreach ($i in @(''config.local.yaml'',''.env'')) { $p=Join-Path $d $i; if (Test-Path $p) { Copy-Item -Force $p $k } }; ' +
    '$a=Join-Path $d ''prompts\about_me.md''; if (Test-Path $a) { New-Item -ItemType Directory -Force (Join-Path $k ''prompts'') | Out-Null; Copy-Item -Force $a (Join-Path $k ''prompts'') }; ' +
    '$v=@(Get-ChildItem -Path (Join-Path $d ''voices'') -Include *.wav,*.pt,*.flac -Recurse -ErrorAction SilentlyContinue); ' +
    'if ($v) { New-Item -ItemType Directory -Force (Join-Path $k ''voices'') | Out-Null; $v | Copy-Item -Force -Destination (Join-Path $k ''voices'') }; ' +
    'if (-not (Get-ChildItem -Force $k)) { Remove-Item -Force $k }"',
    '', SW_HIDE, ewWaitUntilTerminated, Code);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then begin
    if not DeleteData then
      KeepData(ExpandConstant('{app}'));
  end;
  if CurUninstallStep = usPostUninstall then begin
    if DeleteData then
      DelTree(ExpandConstant('{userappdata}\Stella'), True, True, True);
  end;
end;
