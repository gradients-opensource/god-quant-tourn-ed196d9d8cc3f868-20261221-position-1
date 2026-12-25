#include <stddef.h>
#include <stdint.h>

#define SCALE_BITS 12
#define SCALE (1u << SCALE_BITS)
#define LOWER_BOUND (1u << 23)

/* Range asymmetric numeral coding with static 12-bit probability tables. */
static inline uint8_t *push(uint8_t *out, uint32_t *state, uint32_t frequency, uint32_t cumulative) {
    uint32_t x = *state;
    const uint32_t threshold = ((LOWER_BOUND >> SCALE_BITS) << 8) * frequency;
    while (x >= threshold) {
        *--out = (uint8_t)x;
        x >>= 8;
    }
    *state = ((x / frequency) << SCALE_BITS) + x % frequency + cumulative;
    return out;
}

static inline int pop(const uint8_t **input, const uint8_t *end, uint32_t *state,
                      const uint8_t *lookup, const uint16_t *frequency, const uint16_t *cumulative) {
    uint32_t x = *state;
    uint32_t slot = x & (SCALE - 1);
    const uint8_t symbol = lookup[slot];
    if (!frequency[symbol]) return -1;
    x = frequency[symbol] * (x >> SCALE_BITS) + slot - cumulative[symbol];
    while (x < LOWER_BOUND) {
        if (*input == end) return -1;
        x = (x << 8) | *(*input)++;
    }
    *state = x;
    return symbol;
}

size_t encode_bf16_ans(const uint8_t *exponent, const uint8_t *mantissa, const uint8_t *classes,
                         size_t count, const uint16_t *freq_e, const uint16_t *cdf_e,
                         const uint16_t *freq_m, const uint16_t *cdf_m, uint8_t *end) {
    uint32_t state = LOWER_BOUND;
    uint8_t *out = end;
    for (size_t i = count; i > 0; ) {
        --i;
        const unsigned e = exponent[i], m = mantissa[i];
        const unsigned key_m = e * 256 + m;
        const unsigned key_e = classes[i] * 256 + e;
        out = push(out, &state, freq_m[key_m], cdf_m[key_m]);
        out = push(out, &state, freq_e[key_e], cdf_e[key_e]);
    }
    out -= 4;
    for (unsigned byte = 0; byte < 4; ++byte) out[byte] = (uint8_t)(state >> (8 * byte));
    return (size_t)(end - out);
}

int decode_bf16_ans(const uint8_t *input, size_t bytes, uint8_t *exponent, uint8_t *mantissa,
                      const uint8_t *classes, size_t count, const uint16_t *freq_e,
                      const uint16_t *cdf_e, const uint8_t *table_e, const uint16_t *freq_m,
                      const uint16_t *cdf_m, const uint8_t *table_m) {
    if (bytes < 4) return -1;
    uint32_t state = 0;
    for (unsigned byte = 0; byte < 4; ++byte) state |= (uint32_t)input[byte] << (8 * byte);
    if (state < LOWER_BOUND) return -1;
    const uint8_t *end = input + bytes;
    input += 4;
    for (size_t i = 0; i < count; ++i) {
        size_t c = classes[i];
        int e = pop(&input, end, &state, table_e + c * SCALE, freq_e + c * 256, cdf_e + c * 256);
        if (e < 0) return -1;
        int m = pop(&input, end, &state, table_m + e * SCALE, freq_m + e * 256, cdf_m + e * 256);
        if (m < 0) return -1;
        exponent[i] = (uint8_t)e;
        mantissa[i] = (uint8_t)m;
    }
    return input == end && state == LOWER_BOUND ? 0 : -1;
}

size_t encode_affine_ans(const int8_t *codes, const int8_t *centers, const uint8_t *classes,
                         size_t groups, size_t group_size, unsigned bits,
                         const uint16_t *frequency, const uint16_t *cumulative, uint8_t *end) {
    const unsigned mask = (1u << bits) - 1;
    uint32_t state = LOWER_BOUND;
    uint8_t *out = end;
    for (size_t group = groups; group > 0; ) {
        --group;
        size_t table = (size_t)classes[group] * 256;
        const int8_t *row = codes + group * group_size;
        for (size_t column = group_size; column > 0; ) {
            --column;
            unsigned symbol = (unsigned)(row[column] - centers[group]) & mask;
            out = push(out, &state, frequency[table + symbol], cumulative[table + symbol]);
        }
    }
    out -= 4;
    for (unsigned byte = 0; byte < 4; ++byte) out[byte] = (uint8_t)(state >> (8 * byte));
    return (size_t)(end - out);
}

int decode_affine_ans(const uint8_t *input, size_t bytes, int8_t *codes,
                      const int8_t *centers, const uint8_t *classes, size_t groups,
                      size_t group_size, unsigned bits, const uint16_t *frequency,
                      const uint16_t *cumulative, const uint8_t *lookup) {
    if (bytes < 4) return -1;
    uint32_t state = 0;
    for (unsigned byte = 0; byte < 4; ++byte) state |= (uint32_t)input[byte] << (8 * byte);
    if (state < LOWER_BOUND) return -1;
    const uint8_t *end = input + bytes;
    input += 4;
    const int zero = 1 << (bits - 1);
    const unsigned mask = (1u << bits) - 1;
    for (size_t group = 0; group < groups; ++group) {
        size_t context = classes[group];
        const uint16_t *freq = frequency + context * 256;
        const uint16_t *cdf = cumulative + context * 256;
        const uint8_t *symbols = lookup + context * SCALE;
        int8_t *row = codes + group * group_size;
        for (size_t column = 0; column < group_size; ++column) {
            int symbol = pop(&input, end, &state, symbols, freq, cdf);
            if (symbol < 0 || (unsigned)symbol > mask) return -1;
            unsigned code = (unsigned)(symbol + centers[group] + zero) & mask;
            row[column] = (int8_t)((int)code - zero);
        }
    }
    return input == end && state == LOWER_BOUND ? 0 : -1;
}
