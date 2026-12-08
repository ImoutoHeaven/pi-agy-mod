#include "pclntab.h"

#include <string.h>

#define GO120_PCLNTAB_MAGIC 0xFFFFFFF1u
#define PCLNTAB_HEADER_SIZE 72u
#define MAX_NFUNC           2000000u

static uint16_t rd_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static uint32_t rd_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static int32_t rd_i32(const uint8_t *p) {
    int32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static uint64_t rd_u64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

bool pclntab_init_from_buffer(
    PclntabCtx *ctx,
    const uint8_t *rdata,
    size_t rdata_len,
    uint64_t text_va_start,
    uint64_t text_va_end
) {
    if (!ctx || !rdata || rdata_len < PCLNTAB_HEADER_SIZE || text_va_end <= text_va_start) {
        return false;
    }

    for (size_t off = 0; off + PCLNTAB_HEADER_SIZE <= rdata_len; off += 8) {
        const uint8_t *p = rdata + off;
        if (rd_u32(p) != GO120_PCLNTAB_MAGIC) {
            continue;
        }
        /* pad1 == 0, pad2 == 0, minLC == 1, ptrSize == 8 */
        if (p[4] != 0 || p[5] != 0 || p[6] != 1 || p[7] != 8) {
            continue;
        }

        size_t rem = rdata_len - off;
        uint64_t nfunc = rd_u64(p + 8);
        uint64_t text_start = rd_u64(p + 24);
        uint64_t funcname_off = rd_u64(p + 32);
        uint64_t pcln_off = rd_u64(p + 64);

        if (nfunc == 0 || nfunc > MAX_NFUNC) {
            continue;
        }
        if (funcname_off >= rem || pcln_off >= rem) {
            continue;
        }
        /* functab has (nfunc + 1) entries of 8 bytes (entryOff, funcOff) */
        uint64_t functab_bytes = (nfunc + 1) * 8ULL;
        if (functab_bytes > rem - pcln_off) {
            continue;
        }

        if (text_start == 0) {
            /* Windows PE Go 1.20+ binaries leave pcHeader.textStart == 0 in .rdata. */
            text_start = text_va_start;
        } else if (text_start < text_va_start || text_start >= text_va_end) {
            continue;
        }

        ctx->base = p;
        ctx->max_len = rem;
        ctx->nfunc = nfunc;
        ctx->text_start = text_start;
        ctx->funcname_offset = funcname_off;
        ctx->pcln_offset = pcln_off;
        ctx->text_va_start = text_va_start;
        ctx->text_va_end = text_va_end;
        return true;
    }

    return false;
}

bool pclntab_init_from_pe(PclntabCtx *ctx, const uint8_t *module_base) {
    if (!ctx || !module_base) {
        return false;
    }
    if (module_base[0] != 'M' || module_base[1] != 'Z') {
        return false;
    }

    uint32_t e_lfanew = rd_u32(module_base + 0x3C);
    if (e_lfanew < 0x40 || e_lfanew > 0x10000) {
        return false;
    }
    const uint8_t *nt = module_base + e_lfanew;
    if (nt[0] != 'P' || nt[1] != 'E' || nt[2] != 0 || nt[3] != 0) {
        return false;
    }

    uint16_t num_sections = rd_u16(nt + 6);
    uint16_t opt_size = rd_u16(nt + 20);
    if (opt_size < 2 || rd_u16(nt + 24) != 0x20Bu) { /* PE32+ */
        return false;
    }

    const uint8_t *sec = nt + 24 + opt_size;
    const uint8_t *rdata_ptr = NULL;
    size_t rdata_len = 0;
    uint64_t text_va_start = 0;
    uint64_t text_va_end = 0;

    for (uint16_t i = 0; i < num_sections; ++i) {
        const uint8_t *s = sec + (size_t)i * 40;
        uint32_t vsize = rd_u32(s + 8);
        uint32_t vaddr = rd_u32(s + 12);
        uint32_t rsize = rd_u32(s + 16);
        size_t len = vsize > 0 ? vsize : rsize;

        if (memcmp(s, ".rdata\0\0", 8) == 0) {
            rdata_ptr = module_base + vaddr;
            rdata_len = len;
        } else if (memcmp(s, ".text\0\0\0", 8) == 0) {
            text_va_start = (uint64_t)(uintptr_t)(module_base + vaddr);
            text_va_end = text_va_start + len;
        }
    }

    if (!rdata_ptr || rdata_len == 0 || text_va_end <= text_va_start) {
        return false;
    }
    return pclntab_init_from_buffer(ctx, rdata_ptr, rdata_len, text_va_start, text_va_end);
}

bool pclntab_find(
    const PclntabCtx *ctx,
    const char *symbol_name,
    uint64_t *out_va,
    size_t *out_size
) {
    if (!ctx || !ctx->base || !symbol_name || !symbol_name[0] || !out_va || !out_size) {
        return false;
    }

    size_t target_len = strlen(symbol_name);
    const uint8_t *functab = ctx->base + ctx->pcln_offset;
    const uint8_t *funcnames = ctx->base + ctx->funcname_offset;
    size_t funcname_max = ctx->max_len - (size_t)ctx->funcname_offset;
    size_t pcln_max = ctx->max_len - (size_t)ctx->pcln_offset;

    for (uint64_t i = 0; i < ctx->nfunc; ++i) {
        uint32_t entry_off = rd_u32(functab + i * 8);
        uint32_t func_off = rd_u32(functab + i * 8 + 4);

        if ((uint64_t)func_off + 8ULL > pcln_max) {
            continue;
        }
        int32_t name_off = rd_i32(functab + func_off + 4);
        if (name_off < 0 || (size_t)name_off >= funcname_max) {
            continue;
        }

        size_t avail = funcname_max - (size_t)name_off;
        if (target_len >= avail) {
            continue;
        }
        const char *candidate = (const char *)(funcnames + name_off);
        if (memcmp(candidate, symbol_name, target_len) == 0 && candidate[target_len] == '\0') {
            uint64_t va = ctx->text_start + (uint64_t)entry_off;
            if (va < ctx->text_va_start || va >= ctx->text_va_end) {
                return false;
            }
            uint32_t next_entry_off = rd_u32(functab + (i + 1) * 8);
            uint64_t end_va = (next_entry_off > entry_off)
                ? (ctx->text_start + (uint64_t)next_entry_off)
                : ctx->text_va_end;
            if (end_va > ctx->text_va_end) {
                end_va = ctx->text_va_end;
            }
            if (end_va <= va) {
                return false;
            }
            *out_va = va;
            *out_size = (size_t)(end_va - va);
            return true;
        }
    }

    return false;
}
