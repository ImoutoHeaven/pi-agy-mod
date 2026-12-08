#ifndef AGY_DOORSTOP_PCLNTAB_H
#define AGY_DOORSTOP_PCLNTAB_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const uint8_t *base;      /* Start of Go 1.20+ pclntab header */
    size_t max_len;           /* Remaining readable bytes from base */
    uint64_t nfunc;
    uint64_t text_start;      /* Resolved VA of .text start */
    uint64_t funcname_offset;
    uint64_t pcln_offset;
    uint64_t text_va_start;   /* Executable section VA start */
    uint64_t text_va_end;     /* Executable section VA end (exclusive) */
} PclntabCtx;

/*
 * Parse a Go 1.20+ pclntab buffer given the executable .text VA range.
 * If header.textStart == 0 (Windows PE before Go runtime init), falls back to
 * text_va_start.
 */
bool pclntab_init_from_buffer(
    PclntabCtx *ctx,
    const uint8_t *rdata,
    size_t rdata_len,
    uint64_t text_va_start,
    uint64_t text_va_end
);

/*
 * Inspect an in-memory PE64 module (e.g. GetModuleHandleW(NULL)) to locate
 * .rdata and .text and initialize PclntabCtx.
 */
bool pclntab_init_from_pe(PclntabCtx *ctx, const uint8_t *module_base);

/*
 * Find an exact Go symbol name in gopclntab.
 * Outputs its runtime VA and function byte size (clamped to text_va_end).
 */
bool pclntab_find(
    const PclntabCtx *ctx,
    const char *symbol_name,
    uint64_t *out_va,
    size_t *out_size
);

#endif /* AGY_DOORSTOP_PCLNTAB_H */
