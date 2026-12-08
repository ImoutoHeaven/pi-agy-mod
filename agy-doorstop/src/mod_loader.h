#ifndef AGY_DOORSTOP_MOD_LOADER_H
#define AGY_DOORSTOP_MOD_LOADER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "pclntab.h"

#define MOD_MAX_FILE_BYTES  65536u
#define MOD_MAX_NAME_LEN    128u
#define MOD_MAX_SYMBOL_LEN  512u
#define MOD_MAX_BYTES       256u
#define MOD_MAX_PATCHES     8u

typedef enum {
    MATCH_MODE_OFFSET = 0,
    MATCH_MODE_PATTERN = 1
} ModMatchMode;

typedef struct {
    uint8_t bytes[MOD_MAX_BYTES];
    uint8_t mask[MOD_MAX_BYTES]; /* 1 = exact byte, 0 = wildcard ?? */
    size_t len;
} BytePattern;

typedef struct {
    char symbol[MOD_MAX_SYMBOL_LEN];
    ModMatchMode match_mode;
    int64_t offset;       /* offset (offset mode) or patch_offset (pattern mode) */
    BytePattern pattern;  /* required when match_mode == MATCH_MODE_PATTERN */
    BytePattern expected; /* required for offset mode, optional for pattern mode */
    uint8_t patch[MOD_MAX_BYTES];
    size_t patch_len;
} ModPatchSpec;

typedef struct {
    char name[MOD_MAX_NAME_LEN];
    bool enabled;
    ModPatchSpec patches[MOD_MAX_PATCHES];
    size_t patch_count;
} ModSpec;

typedef void (*ModLogFn)(void *user, bool is_error, const char *msg);
typedef bool (*ModWriteMemFn)(void *dst, const uint8_t *src, size_t len);

/* Parse a hex string with optional "??" wildcards (allow_wildcards=false rejects "??"). */
bool mod_parse_hex(
    const char *hex,
    bool allow_wildcards,
    uint8_t *out_bytes,
    uint8_t *out_mask,
    size_t *out_len
);

/* Search buf[0..buf_len) for pattern; returns match count (0, 1, or >=2). */
size_t mod_find_pattern(
    const uint8_t *buf,
    size_t buf_len,
    const BytePattern *pat,
    size_t *out_offset
);

/* Parse a single declarative mod JSON document into ModSpec. */
bool mod_parse_json(
    const char *json,
    size_t json_len,
    ModSpec *out_spec,
    char *err_buf,
    size_t err_buf_len
);

/* Apply a parsed ModSpec using pclntab and a memory writer callback. */
bool mod_apply(
    const PclntabCtx *pclntab,
    const ModSpec *spec,
    ModWriteMemFn write_mem,
    ModLogFn log_fn,
    void *log_user
);

#endif /* AGY_DOORSTOP_MOD_LOADER_H */
