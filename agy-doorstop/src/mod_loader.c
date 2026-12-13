#include "mod_loader.h"

#include <stdio.h>
#include <string.h>

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

bool mod_parse_hex(
    const char *hex,
    bool allow_wildcards,
    uint8_t *out_bytes,
    uint8_t *out_mask,
    size_t *out_len
) {
    if (!hex || !out_bytes || !out_len) {
        return false;
    }
    size_t count = 0;
    const char *p = hex;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') {
            p++;
        }
        if (!*p) {
            break;
        }
        if (count >= MOD_MAX_BYTES) {
            return false;
        }
        if (p[0] == '?' && p[1] == '?') {
            if (!allow_wildcards) {
                return false;
            }
            out_bytes[count] = 0;
            if (out_mask) out_mask[count] = 0;
            count++;
            p += 2;
        } else {
            int hi = hex_nibble(p[0]);
            int lo = p[1] ? hex_nibble(p[1]) : -1;
            if (hi < 0 || lo < 0) {
                return false;
            }
            out_bytes[count] = (uint8_t)((hi << 4) | lo);
            if (out_mask) out_mask[count] = 1;
            count++;
            p += 2;
        }
        if (*p && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') {
            return false;
        }
    }
    if (count == 0) {
        return false;
    }
    *out_len = count;
    return true;
}

static bool match_at(const uint8_t *buf, const BytePattern *pat) {
    for (size_t i = 0; i < pat->len; ++i) {
        if (pat->mask[i] && buf[i] != pat->bytes[i]) {
            return false;
        }
    }
    return true;
}

size_t mod_find_pattern(
    const uint8_t *buf,
    size_t buf_len,
    const BytePattern *pat,
    size_t *out_offset
) {
    if (!buf || !pat || pat->len == 0 || pat->len > MOD_MAX_BYTES || pat->len > buf_len) {
        return 0;
    }
    size_t matches = 0;
    size_t limit = buf_len - pat->len;
    for (size_t i = 0; i <= limit; ++i) {
        if (match_at(buf + i, pat)) {
            if (matches == 0 && out_offset) {
                *out_offset = i;
            }
            matches++;
            if (matches >= 2) {
                return matches;
            }
        }
    }
    return matches;
}

/* ---- Minimal strict JSON parser for mod specs ---- */

typedef struct {
    const char *src;
    size_t len;
    size_t pos;
    char *err;
    size_t err_len;
} JsonParser;

static void set_err(JsonParser *jp, const char *msg) {
    if (jp->err && jp->err_len > 0 && jp->err[0] == '\0') {
        snprintf(jp->err, jp->err_len, "%s", msg);
    }
}

static void skip_ws(JsonParser *jp) {
    while (jp->pos < jp->len) {
        char c = jp->src[jp->pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            jp->pos++;
        } else {
            break;
        }
    }
}

static bool consume_char(JsonParser *jp, char expected) {
    skip_ws(jp);
    if (jp->pos < jp->len && jp->src[jp->pos] == expected) {
        jp->pos++;
        return true;
    }
    return false;
}

static bool parse_string(JsonParser *jp, char *out, size_t out_cap) {
    skip_ws(jp);
    if (jp->pos >= jp->len || jp->src[jp->pos] != '"') {
        set_err(jp, "expected string");
        return false;
    }
    jp->pos++;
    size_t w = 0;
    while (jp->pos < jp->len) {
        char c = jp->src[jp->pos++];
        if (c == '"') {
            if (out && out_cap > 0) {
                out[w] = '\0';
            }
            return true;
        }
        if ((unsigned char)c < 0x20) {
            set_err(jp, "control character in string");
            return false;
        }
        if (c == '\\') {
            if (jp->pos >= jp->len) {
                set_err(jp, "unterminated escape");
                return false;
            }
            char esc = jp->src[jp->pos++];
            switch (esc) {
                case '"': c = '"'; break;
                case '\\': c = '\\'; break;
                case '/': c = '/'; break;
                case 'b': c = '\b'; break;
                case 'f': c = '\f'; break;
                case 'n': c = '\n'; break;
                case 'r': c = '\r'; break;
                case 't': c = '\t'; break;
                default:
                    set_err(jp, "unsupported string escape");
                    return false;
            }
        }
        if (out && out_cap > 0) {
            if (w + 1 >= out_cap) {
                set_err(jp, "string exceeds field limit");
                return false;
            }
            out[w++] = c;
        }
    }
    set_err(jp, "unterminated string");
    return false;
}

static bool parse_bool(JsonParser *jp, bool *out) {
    skip_ws(jp);
    if (jp->pos + 4 <= jp->len && memcmp(jp->src + jp->pos, "true", 4) == 0) {
        jp->pos += 4;
        *out = true;
        return true;
    }
    if (jp->pos + 5 <= jp->len && memcmp(jp->src + jp->pos, "false", 5) == 0) {
        jp->pos += 5;
        *out = false;
        return true;
    }
    set_err(jp, "expected boolean");
    return false;
}

static bool parse_int64(JsonParser *jp, int64_t *out) {
    skip_ws(jp);
    if (jp->pos >= jp->len) {
        set_err(jp, "expected integer");
        return false;
    }
    bool neg = false;
    if (jp->src[jp->pos] == '-') {
        neg = true;
        jp->pos++;
    }
    if (jp->pos >= jp->len || jp->src[jp->pos] < '0' || jp->src[jp->pos] > '9') {
        set_err(jp, "invalid integer");
        return false;
    }
    uint64_t val = 0;
    while (jp->pos < jp->len && jp->src[jp->pos] >= '0' && jp->src[jp->pos] <= '9') {
        uint64_t digit = (uint64_t)(jp->src[jp->pos++] - '0');
        if (val > (UINT64_MAX - digit) / 10ULL) {
            set_err(jp, "integer overflow");
            return false;
        }
        val = val * 10ULL + digit;
    }
    if (val > (uint64_t)INT64_MAX) {
        set_err(jp, "integer out of range");
        return false;
    }
    *out = neg ? -(int64_t)val : (int64_t)val;
    return true;
}

static bool skip_value(JsonParser *jp, int depth) {
    if (depth > 16) {
        set_err(jp, "nesting too deep");
        return false;
    }
    skip_ws(jp);
    if (jp->pos >= jp->len) {
        set_err(jp, "unexpected end of JSON");
        return false;
    }
    char c = jp->src[jp->pos];
    if (c == '"') {
        return parse_string(jp, NULL, 0);
    }
    if (c == '{') {
        jp->pos++;
        if (consume_char(jp, '}')) return true;
        for (;;) {
            if (!parse_string(jp, NULL, 0)) return false;
            if (!consume_char(jp, ':')) { set_err(jp, "expected ':'"); return false; }
            if (!skip_value(jp, depth + 1)) return false;
            if (consume_char(jp, '}')) return true;
            if (!consume_char(jp, ',')) { set_err(jp, "expected ',' or '}'"); return false; }
        }
    }
    if (c == '[') {
        jp->pos++;
        if (consume_char(jp, ']')) return true;
        for (;;) {
            if (!skip_value(jp, depth + 1)) return false;
            if (consume_char(jp, ']')) return true;
            if (!consume_char(jp, ',')) { set_err(jp, "expected ',' or ']'"); return false; }
        }
    }
    if (c == 't' || c == 'f') {
        bool dummy = false;
        return parse_bool(jp, &dummy);
    }
    if (c == 'n' && jp->pos + 4 <= jp->len && memcmp(jp->src + jp->pos, "null", 4) == 0) {
        jp->pos += 4;
        return true;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        if (c == '-') jp->pos++;
        if (jp->pos >= jp->len || jp->src[jp->pos] < '0' || jp->src[jp->pos] > '9') {
            set_err(jp, "invalid number");
            return false;
        }
        while (jp->pos < jp->len && jp->src[jp->pos] >= '0' && jp->src[jp->pos] <= '9') jp->pos++;
        if (jp->pos < jp->len && jp->src[jp->pos] == '.') {
            jp->pos++;
            if (jp->pos >= jp->len || jp->src[jp->pos] < '0' || jp->src[jp->pos] > '9') {
                set_err(jp, "invalid fractional number");
                return false;
            }
            while (jp->pos < jp->len && jp->src[jp->pos] >= '0' && jp->src[jp->pos] <= '9') jp->pos++;
        }
        if (jp->pos < jp->len && (jp->src[jp->pos] == 'e' || jp->src[jp->pos] == 'E')) {
            jp->pos++;
            if (jp->pos < jp->len && (jp->src[jp->pos] == '+' || jp->src[jp->pos] == '-')) jp->pos++;
            if (jp->pos >= jp->len || jp->src[jp->pos] < '0' || jp->src[jp->pos] > '9') {
                set_err(jp, "invalid exponent");
                return false;
            }
            while (jp->pos < jp->len && jp->src[jp->pos] >= '0' && jp->src[jp->pos] <= '9') jp->pos++;
        }
        return true;
    }
    set_err(jp, "unexpected token");
    return false;
}

typedef struct {
    bool has_symbol;
    bool has_offset;
    bool has_patch_offset;
    bool has_pattern;
    bool has_expected;
    bool has_patch;
} PatchSeen;

static bool parse_patch_field(
    JsonParser *jp,
    const char *key,
    ModPatchSpec *p,
    PatchSeen *seen
) {
    char tmp[1024];
    if (strcmp(key, "symbol") == 0) {
        if (!parse_string(jp, p->symbol, sizeof(p->symbol))) return false;
        seen->has_symbol = p->symbol[0] != '\0';
        return true;
    }
    if (strcmp(key, "match_mode") == 0) {
        if (!parse_string(jp, tmp, sizeof(tmp))) return false;
        if (strcmp(tmp, "offset") == 0) {
            p->match_mode = MATCH_MODE_OFFSET;
        } else if (strcmp(tmp, "pattern") == 0) {
            p->match_mode = MATCH_MODE_PATTERN;
        } else {
            set_err(jp, "invalid match_mode");
            return false;
        }
        return true;
    }
    if (strcmp(key, "offset") == 0) {
        if (!parse_int64(jp, &p->offset)) return false;
        seen->has_offset = true;
        return true;
    }
    if (strcmp(key, "patch_offset") == 0) {
        if (!parse_int64(jp, &p->offset)) return false;
        seen->has_patch_offset = true;
        return true;
    }
    if (strcmp(key, "pattern") == 0) {
        if (!parse_string(jp, tmp, sizeof(tmp))) return false;
        if (!mod_parse_hex(tmp, true, p->pattern.bytes, p->pattern.mask, &p->pattern.len)) {
            set_err(jp, "invalid pattern hex");
            return false;
        }
        seen->has_pattern = true;
        return true;
    }
    if (strcmp(key, "expected") == 0) {
        if (!parse_string(jp, tmp, sizeof(tmp))) return false;
        if (!mod_parse_hex(tmp, true, p->expected.bytes, p->expected.mask, &p->expected.len)) {
            set_err(jp, "invalid expected hex");
            return false;
        }
        seen->has_expected = true;
        return true;
    }
    if (strcmp(key, "patch") == 0) {
        if (!parse_string(jp, tmp, sizeof(tmp))) return false;
        if (!mod_parse_hex(tmp, false, p->patch, NULL, &p->patch_len)) {
            set_err(jp, "invalid patch hex");
            return false;
        }
        seen->has_patch = true;
        return true;
    }
    return skip_value(jp, 1);
}

static bool validate_patch(const ModPatchSpec *p, const PatchSeen *seen, JsonParser *jp) {
    if (!seen->has_symbol) {
        set_err(jp, "missing required field: symbol");
        return false;
    }
    if (!seen->has_patch || p->patch_len == 0) {
        set_err(jp, "missing required field: patch");
        return false;
    }
    if (seen->has_offset && seen->has_patch_offset) {
        set_err(jp, "cannot specify both offset and patch_offset");
        return false;
    }
    if (p->match_mode == MATCH_MODE_OFFSET) {
        if (seen->has_patch_offset || seen->has_pattern) {
            set_err(jp, "offset mode cannot specify pattern or patch_offset");
            return false;
        }
        if (!seen->has_expected) {
            set_err(jp, "offset mode requires expected bytes");
            return false;
        }
    } else if (p->match_mode == MATCH_MODE_PATTERN) {
        if (seen->has_offset) {
            set_err(jp, "pattern mode cannot specify offset");
            return false;
        }
        if (!seen->has_pattern) {
            set_err(jp, "pattern mode requires pattern bytes");
            return false;
        }
    }
    return true;
}

static bool parse_patch_object(JsonParser *jp, ModPatchSpec *out) {
    memset(out, 0, sizeof(*out));
    out->match_mode = MATCH_MODE_OFFSET;
    PatchSeen seen;
    memset(&seen, 0, sizeof(seen));

    if (!consume_char(jp, '{')) {
        set_err(jp, "expected patch object '{'");
        return false;
    }
    if (consume_char(jp, '}')) {
        return validate_patch(out, &seen, jp);
    }
    for (;;) {
        char key[64];
        if (!parse_string(jp, key, sizeof(key))) return false;
        if (!consume_char(jp, ':')) { set_err(jp, "expected ':'"); return false; }
        if (!parse_patch_field(jp, key, out, &seen)) return false;
        if (consume_char(jp, '}')) break;
        if (!consume_char(jp, ',')) { set_err(jp, "expected ',' or '}'"); return false; }
    }
    return validate_patch(out, &seen, jp);
}

bool mod_parse_json(
    const char *json,
    size_t json_len,
    ModSpec *out_spec,
    char *err_buf,
    size_t err_buf_len
) {
    if (err_buf && err_buf_len > 0) err_buf[0] = '\0';
    if (!json || !out_spec || json_len == 0 || json_len > MOD_MAX_FILE_BYTES) {
        if (err_buf && err_buf_len > 0) {
            snprintf(err_buf, err_buf_len, "invalid or oversized mod file");
        }
        return false;
    }

    memset(out_spec, 0, sizeof(*out_spec));
    out_spec->enabled = true;

    JsonParser jp = { json, json_len, 0, err_buf, err_buf_len };
    if (!consume_char(&jp, '{')) {
        set_err(&jp, "expected top-level JSON object");
        return false;
    }

    bool has_name = false;
    bool has_patches_array = false;
    bool has_inline_patch = false;
    ModPatchSpec inline_patch;
    memset(&inline_patch, 0, sizeof(inline_patch));
    inline_patch.match_mode = MATCH_MODE_OFFSET;
    PatchSeen inline_seen;
    memset(&inline_seen, 0, sizeof(inline_seen));

    if (!consume_char(&jp, '}')) {
        for (;;) {
            char key[64];
            if (!parse_string(&jp, key, sizeof(key))) return false;
            if (!consume_char(&jp, ':')) { set_err(&jp, "expected ':'"); return false; }

            if (strcmp(key, "name") == 0) {
                if (!parse_string(&jp, out_spec->name, sizeof(out_spec->name))) return false;
                has_name = out_spec->name[0] != '\0';
            } else if (strcmp(key, "enabled") == 0) {
                if (!parse_bool(&jp, &out_spec->enabled)) return false;
            } else if (strcmp(key, "patches") == 0) {
                if (has_patches_array) { set_err(&jp, "duplicate patches field"); return false; }
                if (!consume_char(&jp, '[')) { set_err(&jp, "expected '[' for patches"); return false; }
                has_patches_array = true;
                if (!consume_char(&jp, ']')) {
                    for (;;) {
                        if (out_spec->patch_count >= MOD_MAX_PATCHES) {
                            set_err(&jp, "too many patches in mod");
                            return false;
                        }
                        if (!parse_patch_object(&jp, &out_spec->patches[out_spec->patch_count])) {
                            return false;
                        }
                        out_spec->patch_count++;
                        if (consume_char(&jp, ']')) break;
                        if (!consume_char(&jp, ',')) { set_err(&jp, "expected ',' or ']'"); return false; }
                    }
                }
            } else if (
                strcmp(key, "symbol") == 0 ||
                strcmp(key, "match_mode") == 0 ||
                strcmp(key, "offset") == 0 ||
                strcmp(key, "patch_offset") == 0 ||
                strcmp(key, "pattern") == 0 ||
                strcmp(key, "expected") == 0 ||
                strcmp(key, "patch") == 0
            ) {
                has_inline_patch = true;
                if (!parse_patch_field(&jp, key, &inline_patch, &inline_seen)) return false;
            } else {
                if (!skip_value(&jp, 1)) return false;
            }

            if (consume_char(&jp, '}')) break;
            if (!consume_char(&jp, ',')) { set_err(&jp, "expected ',' or '}'"); return false; }
        }
    }

    skip_ws(&jp);
    if (jp.pos != jp.len) {
        set_err(&jp, "trailing data after JSON object");
        return false;
    }

    if (!has_name) {
        set_err(&jp, "missing required field: name");
        return false;
    }
    if (has_patches_array && has_inline_patch) {
        set_err(&jp, "cannot mix top-level patch fields with patches array");
        return false;
    }
    if (!has_patches_array) {
        if (!validate_patch(&inline_patch, &inline_seen, &jp)) return false;
        out_spec->patches[0] = inline_patch;
        out_spec->patch_count = 1;
    } else if (out_spec->patch_count == 0) {
        set_err(&jp, "patches array must not be empty");
        return false;
    }

    return true;
}

/* ---- Mod application ---- */

typedef struct {
    uint64_t patch_va;
    const uint8_t *patch_bytes;
    size_t patch_len;
} ResolvedPatch;

bool mod_apply(
    const PclntabCtx *pclntab,
    const ModSpec *spec,
    ModWriteMemFn write_mem,
    ModLogFn log_fn,
    void *log_user
) {
    char msg[512];
    if (!pclntab || !spec || !write_mem) {
        return false;
    }
    if (!spec->enabled) {
        if (log_fn) {
            snprintf(msg, sizeof(msg), "[SKIP] %s (disabled)", spec->name);
            log_fn(log_user, false, msg);
        }
        return true;
    }
    if (spec->patch_count == 0 || spec->patch_count > MOD_MAX_PATCHES) {
        if (log_fn) {
            snprintf(msg, sizeof(msg), "[ERROR] %s: invalid patch count: %zu", spec->name, spec->patch_count);
            log_fn(log_user, true, msg);
        }
        return false;
    }

    ResolvedPatch resolved[MOD_MAX_PATCHES];
    for (size_t i = 0; i < spec->patch_count; ++i) {
        const ModPatchSpec *p = &spec->patches[i];
        if (p->patch_len == 0 || p->patch_len > MOD_MAX_BYTES) {
            if (log_fn) {
                snprintf(msg, sizeof(msg), "[ERROR] %s: invalid patch length: %zu", spec->name, p->patch_len);
                log_fn(log_user, true, msg);
            }
            return false;
        }
        if (p->match_mode != MATCH_MODE_OFFSET && p->match_mode != MATCH_MODE_PATTERN) {
            if (log_fn) {
                snprintf(msg, sizeof(msg), "[ERROR] %s: invalid match_mode", spec->name);
                log_fn(log_user, true, msg);
            }
            return false;
        }
        if (p->expected.len > MOD_MAX_BYTES) {
            if (log_fn) {
                snprintf(msg, sizeof(msg), "[ERROR] %s: invalid expected length: %zu", spec->name, p->expected.len);
                log_fn(log_user, true, msg);
            }
            return false;
        }
        if (p->match_mode == MATCH_MODE_PATTERN && (p->pattern.len == 0 || p->pattern.len > MOD_MAX_BYTES)) {
            if (log_fn) {
                snprintf(msg, sizeof(msg), "[ERROR] %s: invalid pattern length: %zu", spec->name, p->pattern.len);
                log_fn(log_user, true, msg);
            }
            return false;
        }
        uint64_t func_va = 0;
        size_t func_size = 0;
        if (!pclntab_find(pclntab, p->symbol, &func_va, &func_size)) {
            if (log_fn) {
                snprintf(msg, sizeof(msg), "[ERROR] %s: symbol not found: %s", spec->name, p->symbol);
                log_fn(log_user, true, msg);
            }
            return false;
        }

        const uint8_t *func_ptr = (const uint8_t *)(uintptr_t)func_va;
        size_t uoff = 0;
        if (p->match_mode == MATCH_MODE_OFFSET) {
            if (p->offset < 0 || (uint64_t)p->offset >= (uint64_t)func_size) {
                if (log_fn) {
                    snprintf(msg, sizeof(msg), "[ERROR] %s: patch offset out of function bounds", spec->name);
                    log_fn(log_user, true, msg);
                }
                return false;
            }
            uoff = (size_t)p->offset;
        } else {
            size_t match_off = 0;
            size_t count = mod_find_pattern(func_ptr, func_size, &p->pattern, &match_off);
            if (count != 1) {
                if (log_fn) {
                    snprintf(
                        msg, sizeof(msg),
                        "[ERROR] %s: pattern match count=%zu (expected 1) in %s",
                        spec->name, count, p->symbol
                    );
                    log_fn(log_user, true, msg);
                }
                return false;
            }
            if (p->offset < 0) {
                uint64_t back = (uint64_t)(-(p->offset + 1)) + 1ULL;
                if (back > (uint64_t)match_off) {
                    if (log_fn) {
                        snprintf(msg, sizeof(msg), "[ERROR] %s: patch offset out of function bounds", spec->name);
                        log_fn(log_user, true, msg);
                    }
                    return false;
                }
                uoff = match_off - (size_t)back;
            } else {
                uint64_t fwd = (uint64_t)p->offset;
                if (fwd >= (uint64_t)(func_size - match_off)) {
                    if (log_fn) {
                        snprintf(msg, sizeof(msg), "[ERROR] %s: patch offset out of function bounds", spec->name);
                        log_fn(log_user, true, msg);
                    }
                    return false;
                }
                uoff = match_off + (size_t)fwd;
            }
        }

        if (p->patch_len > func_size - uoff) {
            if (log_fn) {
                snprintf(msg, sizeof(msg), "[ERROR] %s: patch length exceeds function bounds", spec->name);
                log_fn(log_user, true, msg);
            }
            return false;
        }
        if (p->expected.len > 0) {
            if (p->expected.len > func_size - uoff || !match_at(func_ptr + uoff, &p->expected)) {
                if (log_fn) {
                    snprintf(msg, sizeof(msg), "[ERROR] %s: expected bytes mismatch at %s+0x%zx", spec->name, p->symbol, uoff);
                    log_fn(log_user, true, msg);
                }
                return false;
            }
        }

        uint64_t patch_va = func_va + (uint64_t)uoff;
        if (patch_va < pclntab->text_va_start ||
            patch_va >= pclntab->text_va_end ||
            p->patch_len > pclntab->text_va_end - patch_va) {
            if (log_fn) {
                snprintf(msg, sizeof(msg), "[ERROR] %s: patch VA outside .text", spec->name);
                log_fn(log_user, true, msg);
            }
            return false;
        }

        resolved[i].patch_va = patch_va;
        resolved[i].patch_bytes = p->patch;
        resolved[i].patch_len = p->patch_len;
    }

    /* Snapshot original bytes so a mid-batch write failure can roll back cleanly. */
    uint8_t originals[MOD_MAX_PATCHES][MOD_MAX_BYTES];
    for (size_t i = 0; i < spec->patch_count; ++i) {
        memcpy(originals[i], (const void *)(uintptr_t)resolved[i].patch_va, resolved[i].patch_len);
    }

    /* All patches verified; commit writes. */
    for (size_t i = 0; i < spec->patch_count; ++i) {
        if (!write_mem(
                (void *)(uintptr_t)resolved[i].patch_va,
                resolved[i].patch_bytes,
                resolved[i].patch_len
            )) {
            for (size_t j = i; j > 0; --j) {
                write_mem(
                    (void *)(uintptr_t)resolved[j - 1].patch_va,
                    originals[j - 1],
                    resolved[j - 1].patch_len
                );
            }
            if (log_fn) {
                snprintf(msg, sizeof(msg), "[ERROR] %s: memory write failed at 0x%llx (rolled back %zu patch%s)",
                    spec->name, (unsigned long long)resolved[i].patch_va, i, i == 1 ? "" : "es");
                log_fn(log_user, true, msg);
            }
            return false;
        }
    }

    if (log_fn) {
        snprintf(
            msg, sizeof(msg),
            "[OK] %s (%zu patch%s applied, first=0x%llx)",
            spec->name,
            spec->patch_count,
            spec->patch_count == 1 ? "" : "es",
            (unsigned long long)resolved[0].patch_va
        );
        log_fn(log_user, false, msg);
    }
    return true;
}
