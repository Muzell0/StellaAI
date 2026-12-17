/* Stella.exe: opens Stella in her own console window, with her own Python (launch.py updates her first).
   It does nothing else, so it's tiny and never needs updating itself.
     Stella.exe               open Stella (console + her page in the browser)
     Stella.exe --minimized   start minimized without opening the browser (what "Start with Windows" uses)
   Build (from the repo root): python -m ziglang cc -target x86_64-windows-gnu -O2 -s -municode
         -Wl,--subsystem,windows launcher/launcher.c launcher/stella.rc -o Stella.exe
   (-municode because it starts at wWinMain; newer zig versions refuse to link without it.) */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wchar.h>

static int exists(const wchar_t *p) { return GetFileAttributesW(p) != INVALID_FILE_ATTRIBUTES; }

int WINAPI wWinMain(HINSTANCE h, HINSTANCE p, PWSTR args, int show) {
    wchar_t dir[MAX_PATH], py[MAX_PATH], script[MAX_PATH], cmd[4 * MAX_PATH], title[] = L"Stella";
    (void)h; (void)p; (void)show;
    DWORD n = GetModuleFileNameW(NULL, dir, MAX_PATH);
    if (!n || n >= MAX_PATH) return 1;
    wchar_t *slash = wcsrchr(dir, L'\\');
    if (slash) *slash = 0;

    swprintf(py, MAX_PATH, L"%ls\\.venv\\Scripts\\python.exe", dir);
    swprintf(script, MAX_PATH, L"%ls\\launch.py", dir);
    if (!exists(py) || !exists(script)) {  /* not set up yet on this PC */
        MessageBoxW(NULL, L"Stella isn't set up on this PC yet.\nRun Stella-Setup.exe (the Download link in the README) first.",
                    L"Stella", MB_ICONERROR);
        return 0;
    }
    int minimized = args && wcsstr(args, L"--minimized") != NULL;
    swprintf(cmd, 4 * MAX_PATH, L"\"%ls\" \"%ls\"%ls", py, script, minimized ? L" --no-browser" : L"");

    STARTUPINFOW si; PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof si); si.cb = sizeof si;
    si.lpTitle = title;
    if (minimized) { si.dwFlags = STARTF_USESHOWWINDOW; si.wShowWindow = SW_SHOWMINNOACTIVE; }
    ZeroMemory(&pi, sizeof pi);
    if (!CreateProcessW(py, cmd, NULL, NULL, FALSE, CREATE_NEW_CONSOLE, NULL, dir, &si, &pi)) {
        MessageBoxW(NULL, L"Couldn't start Stella's Python.\nRun Stella-Setup.exe again to repair her.", L"Stella", MB_ICONERROR);
        return 1;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return 0;
}
