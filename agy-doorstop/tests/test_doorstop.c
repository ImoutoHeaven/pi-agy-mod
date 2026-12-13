#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "mod_loader.h"
#include "pclntab.h"

static void wr_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static void wr_u64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }

static bool test_write_mem(void *dst, const uint8_t *src, size_t len) {
    memcpy(dst, src, len);
    return true;
}

static size_t fail_second_calls = 0;
static bool test_fail_second_write(void *dst, const uint8_t *src, size_t len) {
    fail_second_calls++;
    if (fail_second_calls == 2) {
        return false;
    }
    memcpy(dst, src, len);
    return true;
}

typedef struct {
    int ok_count;
    int err_count;
    int skip_count;
    char last_msg[512];
} TestLog;

static void test_log_fn(void *user, bool is_error, const char *msg) {
    TestLog *tl = (TestLog *)user;
    snprintf(tl->last_msg, sizeof(tl->last_msg), "%s", msg);
    if (is_error) tl->err_count++;
    else if (strncmp(msg, "[OK]", 4) == 0) tl->ok_count++;
    else if (strncmp(msg, "[SKIP]", 6) == 0) tl->skip_count++;
}

static void build_synthetic_pclntab(
    uint8_t *buf,
    size_t buf_len,
    uint64_t header_text_start
) {
    memset(buf, 0, buf_len);
    /* Put pclntab at offset 16 (8-byte aligned) */
    uint8_t *base = buf + 16;
    wr_u32(base + 0, 0xFFFFFFF1u);
    base[4] = 0; base[5] = 0; base[6] = 1; base[7] = 8;
    wr_u64(base + 8, 2);                   /* nfunc = 2 */
    wr_u64(base + 16, 1);                  /* nfiles */
    wr_u64(base + 24, header_text_start);  /* textStart */
    wr_u64(base + 32, 72);                 /* funcnameOffset */
    wr_u64(base + 64, 256);                /* pclnOffset */

    /* funcnames at base + 72 */
    const char *fn0 = "pkg/mod.Alpha";
    const char *fn1 = "pkg/mod.Beta";
    memcpy(base + 72, fn0, strlen(fn0) + 1);
    size_t fn1_off = strlen(fn0) + 1;
    memcpy(base + 72 + fn1_off, fn1, strlen(fn1) + 1);

    /* functab at base + 256: 3 entries (2 funcs + sentinel) = 24 bytes */
    uint8_t *ft = base + 256;
    /* func 0: entryOff=0x00, funcOff=0x20 */
    wr_u32(ft + 0, 0x00);  wr_u32(ft + 4, 0x20);
    /* func 1: entryOff=0x40, funcOff=0x30 */
    wr_u32(ft + 8, 0x40);  wr_u32(ft + 12, 0x30);
    /* sentinel: entryOff=0x90 */
    wr_u32(ft + 16, 0x90); wr_u32(ft + 20, 0);

    /* funcInfo 0 at ft + 0x20 */
    wr_u32(ft + 0x20 + 0, 0x00);
    wr_u32(ft + 0x20 + 4, 0);
    /* funcInfo 1 at ft + 0x30 */
    wr_u32(ft + 0x30 + 0, 0x40);
    wr_u32(ft + 0x30 + 4, (uint32_t)fn1_off);
}

static void test_pclntab(void) {
    uint8_t rdata[512];
    uint8_t fake_text[256];
    uint64_t text_va = (uint64_t)(uintptr_t)fake_text;

    /* 1. Explicit textStart */
    build_synthetic_pclntab(rdata, sizeof(rdata), text_va);
    PclntabCtx ctx;
    assert(pclntab_init_from_buffer(&ctx, rdata, sizeof(rdata), text_va, text_va + sizeof(fake_text)));

    uint64_t va = 0;
    size_t sz = 0;
    assert(pclntab_find(&ctx, "pkg/mod.Alpha", &va, &sz));
    assert(va == text_va && sz == 0x40);

    assert(pclntab_find(&ctx, "pkg/mod.Beta", &va, &sz));
    assert(va == text_va + 0x40 && sz == 0x50);

    assert(!pclntab_find(&ctx, "pkg/mod.Missing", &va, &sz));

    /* 2. Windows PE textStart == 0 fallback */
    build_synthetic_pclntab(rdata, sizeof(rdata), 0);
    assert(pclntab_init_from_buffer(&ctx, rdata, sizeof(rdata), text_va, text_va + sizeof(fake_text)));
    assert(pclntab_find(&ctx, "pkg/mod.Beta", &va, &sz));
    assert(va == text_va + 0x40 && sz == 0x50);

    /* 3. Out-of-bounds textStart rejected */
    build_synthetic_pclntab(rdata, sizeof(rdata), text_va + 0x10000);
    assert(!pclntab_init_from_buffer(&ctx, rdata, sizeof(rdata), text_va, text_va + sizeof(fake_text)));

    printf("[PASS] test_pclntab\n");
}

static void test_pattern_matcher(void) {
    uint8_t code[] = { 0x55, 0xe8, 0x11, 0x22, 0x33, 0x44, 0x48, 0x89, 0xe5, 0xc3 };
    BytePattern pat;
    memset(&pat, 0, sizeof(pat));
    assert(mod_parse_hex("e8 ?? ?? ?? ?? 48 89", true, pat.bytes, pat.mask, &pat.len));
    assert(pat.len == 7);

    size_t off = 999;
    assert(mod_find_pattern(code, sizeof(code), &pat, &off) == 1);
    assert(off == 1);

    /* 0 matches */
    assert(mod_parse_hex("90 90 90", true, pat.bytes, pat.mask, &pat.len));
    assert(mod_find_pattern(code, sizeof(code), &pat, &off) == 0);

    /* >1 ambiguous matches */
    uint8_t dup[] = { 0xe8, 0x01, 0x02, 0xe8, 0x03, 0x04 };
    assert(mod_parse_hex("e8 ?? ??", true, pat.bytes, pat.mask, &pat.len));
    assert(mod_find_pattern(dup, sizeof(dup), &pat, &off) >= 2);

    /* Wildcards rejected when allow_wildcards=false */
    uint8_t tmp[16];
    size_t tlen = 0;
    assert(!mod_parse_hex("31 ?? c3", false, tmp, NULL, &tlen));

    /* Pattern length exceeding MOD_MAX_BYTES rejected even when buf_len is larger */
    uint8_t large_buf[MOD_MAX_BYTES + 16];
    memset(large_buf, 0, sizeof(large_buf));
    memset(&pat, 0, sizeof(pat));
    pat.len = MOD_MAX_BYTES + 1;
    assert(mod_find_pattern(large_buf, sizeof(large_buf), &pat, &off) == 0);

    printf("[PASS] test_pattern_matcher\n");
}

static void test_json_and_apply(void) {
    uint8_t rdata[512];
    uint8_t fake_text[256];
    memset(fake_text, 0x90, sizeof(fake_text));
    /* Alpha at +0x00 */
    uint8_t alpha_orig[] = { 0x49, 0x3b, 0x66, 0x10, 0x0f, 0x86, 0x10, 0x00 };
    memcpy(fake_text + 0x00, alpha_orig, sizeof(alpha_orig));
    /* Beta at +0x40 */
    uint8_t beta_orig[] = { 0x55, 0xe8, 0x79, 0xfb, 0xff, 0xff, 0x48, 0x89, 0x84, 0x24, 0x90, 0x00, 0x00, 0x00 };
    memcpy(fake_text + 0x40, beta_orig, sizeof(beta_orig));

    uint64_t text_va = (uint64_t)(uintptr_t)fake_text;
    build_synthetic_pclntab(rdata, sizeof(rdata), 0);
    PclntabCtx ctx;
    assert(pclntab_init_from_buffer(&ctx, rdata, sizeof(rdata), text_va, text_va + sizeof(fake_text)));

    ModSpec spec;
    char err[128];
    TestLog log;

    /* 1. Offset mod apply */
    const char *j1 =
        "{\"name\":\"alpha\",\"symbol\":\"pkg/mod.Alpha\",\"match_mode\":\"offset\","
        "\"offset\":0,\"expected\":\"49 3b 66 10 0f 86\",\"patch\":\"31 c0 c3\"}";
    assert(mod_parse_json(j1, strlen(j1), &spec, err, sizeof(err)));
    memset(&log, 0, sizeof(log));
    assert(mod_apply(&ctx, &spec, test_write_mem, test_log_fn, &log));
    assert(log.ok_count == 1 && log.err_count == 0);
    assert(fake_text[0] == 0x31 && fake_text[1] == 0xc0 && fake_text[2] == 0xc3);

    /* 2. Expected mismatch fails safely without modifying memory */
    memset(&log, 0, sizeof(log));
    assert(!mod_apply(&ctx, &spec, test_write_mem, test_log_fn, &log));
    assert(log.err_count == 1);

    /* 3. Pattern mod with patch_offset */
    const char *j2 =
        "{\"name\":\"beta\",\"symbol\":\"pkg/mod.Beta\",\"match_mode\":\"pattern\","
        "\"pattern\":\"e8 ?? ?? ?? ?? 48 89 84 24\",\"patch_offset\":5,\"patch\":\"31 ff c9 c3\"}";
    assert(mod_parse_json(j2, strlen(j2), &spec, err, sizeof(err)));
    memset(&log, 0, sizeof(log));
    assert(mod_apply(&ctx, &spec, test_write_mem, test_log_fn, &log));
    assert(log.ok_count == 1);
    assert(fake_text[0x40 + 6] == 0x31 && fake_text[0x40 + 7] == 0xff && fake_text[0x40 + 9] == 0xc3);

    /* 4. Disabled mod skipped */
    const char *j3 =
        "{\"name\":\"off\",\"enabled\":false,\"symbol\":\"pkg/mod.Missing\","
        "\"expected\":\"90\",\"patch\":\"c3\"}";
    assert(mod_parse_json(j3, strlen(j3), &spec, err, sizeof(err)));
    memset(&log, 0, sizeof(log));
    assert(mod_apply(&ctx, &spec, test_write_mem, test_log_fn, &log));
    assert(log.skip_count == 1 && log.err_count == 0);

    /* 5. Multi-patch array */
    const char *j4 =
        "{\"name\":\"multi\",\"patches\":["
        "{\"symbol\":\"pkg/mod.Alpha\",\"offset\":0,\"expected\":\"31 c0 c3\",\"patch\":\"90 90 90\"},"
        "{\"symbol\":\"pkg/mod.Beta\",\"offset\":0,\"expected\":\"55\",\"patch\":\"c3\"}"
        "]}";
    assert(mod_parse_json(j4, strlen(j4), &spec, err, sizeof(err)));
    assert(spec.patch_count == 2);
    memset(&log, 0, sizeof(log));
    assert(mod_apply(&ctx, &spec, test_write_mem, test_log_fn, &log));
    assert(fake_text[0] == 0x90 && fake_text[0x40] == 0xc3);

    /* 6. Malformed JSON, duplicate patches, & oversized rejected */
    assert(!mod_parse_json("{bad", 4, &spec, err, sizeof(err)));
    assert(!mod_parse_json(j1, MOD_MAX_FILE_BYTES + 1, &spec, err, sizeof(err)));
    const char *j_dup =
        "{\"name\":\"dup\",\"patches\":[{\"symbol\":\"pkg/mod.Alpha\",\"offset\":0,\"expected\":\"90\",\"patch\":\"90\"}],"
        "\"patches\":[{\"symbol\":\"pkg/mod.Beta\",\"offset\":0,\"expected\":\"c3\",\"patch\":\"c3\"}]}";
    assert(!mod_parse_json(j_dup, strlen(j_dup), &spec, err, sizeof(err)));

    /* 7. Pattern offset signed overflow rejected */
    const char *j_ovf =
        "{\"name\":\"ovf\",\"symbol\":\"pkg/mod.Alpha\",\"match_mode\":\"pattern\","
        "\"pattern\":\"90 90 90\",\"patch_offset\":9223372036854775807,\"patch\":\"c3\"}";
    assert(mod_parse_json(j_ovf, strlen(j_ovf), &spec, err, sizeof(err)));
    memset(&log, 0, sizeof(log));
    assert(!mod_apply(&ctx, &spec, test_write_mem, test_log_fn, &log));
    assert(log.err_count == 1);

    /* 8. Partial multi-patch write failure rolls back prior patches */
    fail_second_calls = 0;
    fake_text[0] = 0xAA;
    fake_text[0x40] = 0xBB;
    const char *j_rb =
        "{\"name\":\"rb\",\"patches\":["
        "{\"symbol\":\"pkg/mod.Alpha\",\"offset\":0,\"expected\":\"aa\",\"patch\":\"11\"},"
        "{\"symbol\":\"pkg/mod.Beta\",\"offset\":0,\"expected\":\"bb\",\"patch\":\"22\"}"
        "]}";
    assert(mod_parse_json(j_rb, strlen(j_rb), &spec, err, sizeof(err)));
    memset(&log, 0, sizeof(log));
    assert(!mod_apply(&ctx, &spec, test_fail_second_write, test_log_fn, &log));
    assert(log.err_count == 1);
    assert(fake_text[0] == 0xAA && fake_text[0x40] == 0xBB);

    /* 9. Cross-mode offset/patch_offset/pattern conflicts rejected */
    const char *j_both_offsets =
        "{\"name\":\"bad1\",\"symbol\":\"pkg/mod.Alpha\",\"match_mode\":\"offset\","
        "\"offset\":0,\"patch_offset\":0,\"expected\":\"aa\",\"patch\":\"11\"}";
    assert(!mod_parse_json(j_both_offsets, strlen(j_both_offsets), &spec, err, sizeof(err)));
    assert(strcmp(err, "cannot specify both offset and patch_offset") == 0);

    const char *j_off_with_pat =
        "{\"name\":\"bad2\",\"symbol\":\"pkg/mod.Alpha\",\"match_mode\":\"offset\","
        "\"offset\":0,\"pattern\":\"aa\",\"expected\":\"aa\",\"patch\":\"11\"}";
    assert(!mod_parse_json(j_off_with_pat, strlen(j_off_with_pat), &spec, err, sizeof(err)));
    assert(strcmp(err, "offset mode cannot specify pattern or patch_offset") == 0);

    const char *j_off_with_poff =
        "{\"name\":\"bad3\",\"symbol\":\"pkg/mod.Alpha\","
        "\"patch_offset\":0,\"expected\":\"aa\",\"patch\":\"11\"}";
    assert(!mod_parse_json(j_off_with_poff, strlen(j_off_with_poff), &spec, err, sizeof(err)));
    assert(strcmp(err, "offset mode cannot specify pattern or patch_offset") == 0);

    const char *j_pat_with_off =
        "{\"name\":\"bad4\",\"symbol\":\"pkg/mod.Alpha\",\"match_mode\":\"pattern\","
        "\"pattern\":\"aa\",\"offset\":0,\"patch\":\"11\"}";
    assert(!mod_parse_json(j_pat_with_off, strlen(j_pat_with_off), &spec, err, sizeof(err)));
    assert(strcmp(err, "pattern mode cannot specify offset") == 0);

    /* 10. Direct ModSpec bounds checks reject invalid patch_count and patch_len */
    uint8_t saved_text[sizeof(fake_text)];
    memcpy(saved_text, fake_text, sizeof(fake_text));

    ModSpec bad_spec;
    memset(&bad_spec, 0, sizeof(bad_spec));
    snprintf(bad_spec.name, sizeof(bad_spec.name), "bounds");
    bad_spec.enabled = true;
    snprintf(bad_spec.patches[0].symbol, sizeof(bad_spec.patches[0].symbol), "pkg/mod.Alpha");
    bad_spec.patches[0].match_mode = MATCH_MODE_OFFSET;
    bad_spec.patches[0].offset = 0;
    bad_spec.patches[0].patch[0] = 0x55;
    bad_spec.patches[0].patch_len = 1;

    bad_spec.patch_count = 0;
    memset(&log, 0, sizeof(log));
    assert(!mod_apply(&ctx, &bad_spec, test_write_mem, test_log_fn, &log));
    assert(log.err_count == 1 && strstr(log.last_msg, "invalid patch count") != NULL);
    assert(memcmp(fake_text, saved_text, sizeof(fake_text)) == 0);

    bad_spec.patch_count = MOD_MAX_PATCHES + 1;
    memset(&log, 0, sizeof(log));
    assert(!mod_apply(&ctx, &bad_spec, test_write_mem, test_log_fn, &log));
    assert(log.err_count == 1 && strstr(log.last_msg, "invalid patch count") != NULL);
    assert(memcmp(fake_text, saved_text, sizeof(fake_text)) == 0);

    bad_spec.patch_count = 1;
    bad_spec.patches[0].patch_len = 0;
    memset(&log, 0, sizeof(log));
    assert(!mod_apply(&ctx, &bad_spec, test_write_mem, test_log_fn, &log));
    assert(log.err_count == 1 && strstr(log.last_msg, "invalid patch length") != NULL);
    assert(memcmp(fake_text, saved_text, sizeof(fake_text)) == 0);

    bad_spec.patch_count = 1;
    bad_spec.patches[0].patch_len = MOD_MAX_BYTES + 1;
    memset(&log, 0, sizeof(log));
    assert(!mod_apply(&ctx, &bad_spec, test_write_mem, test_log_fn, &log));
    assert(log.err_count == 1 && strstr(log.last_msg, "invalid patch length") != NULL);
    assert(memcmp(fake_text, saved_text, sizeof(fake_text)) == 0);

    bad_spec.patches[0].patch_len = 1;
    bad_spec.patches[0].expected.len = MOD_MAX_BYTES + 1;
    memset(&log, 0, sizeof(log));
    assert(!mod_apply(&ctx, &bad_spec, test_write_mem, test_log_fn, &log));
    assert(log.err_count == 1 && strstr(log.last_msg, "invalid expected length") != NULL);
    assert(memcmp(fake_text, saved_text, sizeof(fake_text)) == 0);

    bad_spec.patches[0].expected.len = 0;
    bad_spec.patches[0].match_mode = MATCH_MODE_PATTERN;
    bad_spec.patches[0].pattern.len = 0;
    memset(&log, 0, sizeof(log));
    assert(!mod_apply(&ctx, &bad_spec, test_write_mem, test_log_fn, &log));
    assert(log.err_count == 1 && strstr(log.last_msg, "invalid pattern length") != NULL);
    assert(memcmp(fake_text, saved_text, sizeof(fake_text)) == 0);

    bad_spec.patches[0].pattern.len = MOD_MAX_BYTES + 1;
    memset(&log, 0, sizeof(log));
    assert(!mod_apply(&ctx, &bad_spec, test_write_mem, test_log_fn, &log));
    assert(log.err_count == 1 && strstr(log.last_msg, "invalid pattern length") != NULL);
    assert(memcmp(fake_text, saved_text, sizeof(fake_text)) == 0);

    bad_spec.patches[0].pattern.len = 1;
    bad_spec.patches[0].match_mode = (ModMatchMode)99;
    memset(&log, 0, sizeof(log));
    assert(!mod_apply(&ctx, &bad_spec, test_write_mem, test_log_fn, &log));
    assert(log.err_count == 1 && strstr(log.last_msg, "invalid match_mode") != NULL);
    assert(memcmp(fake_text, saved_text, sizeof(fake_text)) == 0);

    printf("[PASS] test_json_and_apply\n");
}

int main(void) {
    test_pclntab();
    test_pattern_matcher();
    test_json_and_apply();
    printf("All doorstop C unit tests passed.\n");
    return 0;
}
