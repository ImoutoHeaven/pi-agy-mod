#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "mod_loader.h"
#include "pclntab.h"

#define MAX_MOD_FILES 128u

typedef struct {
    WCHAR log_path[MAX_PATH];
    bool log_info;
} LogCtx;

static void append_log_line(const LogCtx *ctx, const char *line) {
    if (!ctx || !ctx->log_path[0] || !line) {
        return;
    }
    HANDLE h = CreateFileW(
        ctx->log_path,
        FILE_APPEND_DATA,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        NULL,
        OPEN_ALWAYS,
        FILE_ATTRIBUTE_NORMAL,
        NULL
    );
    if (h == INVALID_HANDLE_VALUE) {
        return;
    }
    char buf[600];
    int n = snprintf(buf, sizeof(buf), "[pid=%lu] %s\r\n", (unsigned long)GetCurrentProcessId(), line);
    if (n > 0) {
        DWORD written = 0;
        WriteFile(h, buf, (DWORD)((size_t)n < sizeof(buf) ? (size_t)n : sizeof(buf) - 1), &written, NULL);
    }
    CloseHandle(h);
}

static void doorstop_log(void *user, bool is_error, const char *msg) {
    const LogCtx *ctx = (const LogCtx *)user;
    if (is_error || (ctx && ctx->log_info)) {
        append_log_line(ctx, msg);
    }
}

static bool patch_memory(void *dst, const uint8_t *src, size_t len) {
    DWORD old_prot = 0;
    if (!VirtualProtect(dst, len, PAGE_EXECUTE_READWRITE, &old_prot)) {
        return false;
    }
    memcpy(dst, src, len);
    DWORD tmp = 0;
    VirtualProtect(dst, len, old_prot, &tmp);
    FlushInstructionCache(GetCurrentProcess(), dst, len);
    return true;
}

static bool env_is_one(const WCHAR *name) {
    WCHAR val[8];
    DWORD n = GetEnvironmentVariableW(name, val, (DWORD)(sizeof(val) / sizeof(val[0])));
    return n == 1 && val[0] == L'1';
}

static bool build_mods_dir(HMODULE hinst, WCHAR *out_dir, size_t out_cap) {
    DWORD n = GetModuleFileNameW(hinst, out_dir, (DWORD)out_cap);
    if (n == 0 || n >= out_cap) {
        return false;
    }
    WCHAR *slash = NULL;
    for (DWORD i = 0; i < n; ++i) {
        if (out_dir[i] == L'\\' || out_dir[i] == L'/') {
            slash = &out_dir[i];
        }
    }
    if (!slash) {
        return false;
    }
    size_t dir_len = (size_t)(slash - out_dir);
    const WCHAR suffix[] = L"\\agy-mods";
    size_t suffix_len = (sizeof(suffix) / sizeof(suffix[0])) - 1;
    if (dir_len + suffix_len + 1 >= out_cap) {
        return false;
    }
    memcpy(out_dir + dir_len, suffix, (suffix_len + 1) * sizeof(WCHAR));
    DWORD attr = GetFileAttributesW(out_dir);
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) != 0;
}

static int ascii_wcsicmp(const WCHAR *a, const WCHAR *b) {
    while (*a && *b) {
        WCHAR ca = (*a >= L'A' && *a <= L'Z') ? (WCHAR)(*a + (L'a' - L'A')) : *a;
        WCHAR cb = (*b >= L'A' && *b <= L'Z') ? (WCHAR)(*b + (L'a' - L'A')) : *b;
        if (ca != cb) return (int)ca - (int)cb;
        a++;
        b++;
    }
    return (int)*a - (int)*b;
}

static void sort_filenames(WCHAR names[][MAX_PATH], size_t count) {
    /* Insertion sort: small N, zero CRT qsort callback overhead. */
    for (size_t i = 1; i < count; ++i) {
        WCHAR key[MAX_PATH];
        memcpy(key, names[i], sizeof(key));
        size_t j = i;
        while (j > 0 && ascii_wcsicmp(names[j - 1], key) > 0) {
            memcpy(names[j], names[j - 1], sizeof(key));
            j--;
        }
        memcpy(names[j], key, sizeof(key));
    }
}

static bool join_wide_path(WCHAR *out, size_t cap, const WCHAR *dir, const WCHAR *leaf) {
    int n = _snwprintf(out, cap, L"%ls\\%ls", dir, leaf);
    if (n < 0 || (size_t)n >= cap) {
        if (cap > 0) out[0] = L'\0';
        return false;
    }
    return true;
}

static void run_doorstop(HMODULE hinst) {
    if (env_is_one(L"AGY_DOORSTOP_DISABLE")) {
        return;
    }

    WCHAR mods_dir[MAX_PATH];
    if (!build_mods_dir(hinst, mods_dir, MAX_PATH)) {
        return;
    }

    LogCtx log_ctx;
    memset(&log_ctx, 0, sizeof(log_ctx));
    log_ctx.log_info = env_is_one(L"AGY_DOORSTOP_LOG");
    join_wide_path(log_ctx.log_path, MAX_PATH, mods_dir, L"doorstop.log");

    const uint8_t *exe_base = (const uint8_t *)GetModuleHandleW(NULL);
    PclntabCtx pclntab;
    if (!pclntab_init_from_pe(&pclntab, exe_base)) {
        doorstop_log(&log_ctx, true, "[ERROR] doorstop: failed to locate Go 1.20+ pclntab in host image");
        return;
    }

    WCHAR search_pat[MAX_PATH];
    if (!join_wide_path(search_pat, MAX_PATH, mods_dir, L"*.json")) {
        doorstop_log(&log_ctx, true, "[ERROR] doorstop: mods directory path too long");
        return;
    }

    WIN32_FIND_DATAW fd;
    HANDLE hfind = FindFirstFileW(search_pat, &fd);
    if (hfind == INVALID_HANDLE_VALUE) {
        return;
    }

    HANDLE heap = GetProcessHeap();
    WCHAR (*names)[MAX_PATH] = (WCHAR (*)[MAX_PATH])HeapAlloc(heap, 0, MAX_MOD_FILES * MAX_PATH * sizeof(WCHAR));
    if (!names) {
        FindClose(hfind);
        return;
    }

    size_t file_count = 0;
    bool overflowed = false;
    do {
        if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0) {
            if (file_count < MAX_MOD_FILES) {
                wcsncpy(names[file_count], fd.cFileName, MAX_PATH - 1);
                names[file_count][MAX_PATH - 1] = L'\0';
                file_count++;
            } else {
                overflowed = true;
            }
        }
    } while (FindNextFileW(hfind, &fd));
    FindClose(hfind);
    if (overflowed) {
        doorstop_log(&log_ctx, true, "[ERROR] doorstop: more than 128 mod files found; extra files skipped");
    }

    sort_filenames(names, file_count);

    char *buf = (char *)HeapAlloc(heap, 0, MOD_MAX_FILE_BYTES + 1);
    ModSpec *spec = (ModSpec *)HeapAlloc(heap, 0, sizeof(ModSpec));
    if (buf && spec) {
        for (size_t i = 0; i < file_count; ++i) {
            WCHAR full_path[MAX_PATH];
            if (!join_wide_path(full_path, MAX_PATH, mods_dir, names[i])) {
                doorstop_log(&log_ctx, true, "[ERROR] doorstop: mod file path too long");
                continue;
            }

            HANDLE hf = CreateFileW(
                full_path,
                GENERIC_READ,
                FILE_SHARE_READ,
                NULL,
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                NULL
            );
            if (hf == INVALID_HANDLE_VALUE) {
                doorstop_log(&log_ctx, true, "[ERROR] doorstop: failed to open mod file");
                continue;
            }
            LARGE_INTEGER fsize;
            if (!GetFileSizeEx(hf, &fsize) || fsize.QuadPart <= 0 || fsize.QuadPart > (LONGLONG)MOD_MAX_FILE_BYTES) {
                CloseHandle(hf);
                doorstop_log(&log_ctx, true, "[ERROR] doorstop: mod file empty or exceeds 64 KiB");
                continue;
            }
            DWORD bytes_read = 0;
            BOOL ok = ReadFile(hf, buf, (DWORD)fsize.QuadPart, &bytes_read, NULL);
            CloseHandle(hf);
            if (!ok || bytes_read != (DWORD)fsize.QuadPart) {
                doorstop_log(&log_ctx, true, "[ERROR] doorstop: failed to read mod file");
                continue;
            }
            buf[bytes_read] = '\0';

            char err[192];
            if (!mod_parse_json(buf, (size_t)bytes_read, spec, err, sizeof(err))) {
                char msg[320];
                snprintf(msg, sizeof(msg), "[ERROR] doorstop: parse failed: %s", err);
                doorstop_log(&log_ctx, true, msg);
                continue;
            }

            mod_apply(&pclntab, spec, patch_memory, doorstop_log, &log_ctx);
        }
    }

    if (spec) HeapFree(heap, 0, spec);
    if (buf) HeapFree(heap, 0, buf);
    HeapFree(heap, 0, names);
}

BOOL WINAPI DllMain(HINSTANCE hinst, DWORD reason, LPVOID reserved) {
    (void)reserved;
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(hinst);
        run_doorstop(hinst);
    }
    return TRUE;
}
