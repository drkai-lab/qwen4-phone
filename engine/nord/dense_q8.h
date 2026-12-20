// Dense Q4 -> Q8 repack at load (wave 2, docs/REVOLUTION.md, NORD_DENSE_Q8=1, default off).
// First-principles trade: at 11 tok/s the engine reads ~0.84 GB/token = ~9 GB/s, far under
// SD855 DRAM peak (~34 GB/s), while verify is unpack/compute-bound. Expanding 4-bit dense
// weights to int8 at load spends bandwidth (136 B vs 72 B per 4-row x 32 block, 1.89x) to
// delete the per-block tbl/shift unpack from the lane kernel (kernels.c LANE_KERNEL: Q4/IQ4
// pays 8 unpack ops per block, Q8 pays 8 plain loads). RAM cost is the real price: dense
// weights grow ~1.89x, which may force fewer hot experts -- sweep it, don't assume.
// Exactness: Q4_0 kernel math is w = s*d/16 (s = signed nibble -8..7); Q8 with q = 16*s and
// d8 = d/256 is the same product. IQ4_NL kernel math is w = kv[idx]*d/16; Q8 with q = kv[idx]
// and d8 = d/16 is the same product. d8 is stored fp16: dividing by 16/256 is an exponent
// shift, exact unless d8 goes subnormal (d < ~0.015 for Q4_0), so results are exact or
// within fp16 subnormal rounding of exact -- and it is off by default either way.
#pragma once
#include <stdint.h>
#include <string.h>

static const int8_t nord_iq4_kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

// fp16 divide by 2^k via exponent shift (exact unless subnormal/zero); returns fp16 bits.
static inline uint16_t nord_fp16_shr(uint16_t h, int k) {
    int sign = h & 0x8000, exp = (h >> 10) & 0x1f, frac = h & 0x3ff;
    if (exp == 0 || exp == 31) return h;                    // zero/subnormal/inf/nan: leave (d==0 blocks stay 0)
    exp -= k;
    if (exp <= 0) {                                         // subnormal result: shift mantissa
        if (exp < -10) return (uint16_t)sign;
        int m = 0x400 | frac;
        m >>= (1 - exp);
        return (uint16_t)(sign | m);
    }
    return (uint16_t)(sign | (exp << 10) | frac);
}

// Convert one 4-row x 32-k block. src[r] = gguf block of row r (18 B: fp16 d + 16 nibble
// bytes; low nibble = k 0..15, high = k 16..31). out = 136 B Q8X4 block (4 fp16 d, then
// 8 lane groups: group g holds rows 0..3 x k 4g..4g+3). is_iq4: nibbles are kv indices.
static inline void nord_dense_q8_block(const uint8_t *src[4], int is_iq4, uint8_t *out) {
    for (int r = 0; r < 4; r++) {
        uint16_t d; memcpy(&d, src[r], 2);
        d = nord_fp16_shr(d, is_iq4 ? 4 : 8);               // d/16 (IQ4) or d/256 (Q4_0)
        memcpy(out + 2 * r, &d, 2);
        for (int j = 0; j < 16; j++) {
            uint8_t byte = src[r][2 + j];
            int lo = byte & 15, hi = byte >> 4;
            int8_t qlo = is_iq4 ? nord_iq4_kv[lo] : (int8_t)((lo - 8) * 16);
            int8_t qhi = is_iq4 ? nord_iq4_kv[hi] : (int8_t)((hi - 8) * 16);
            out[8 + 16 * (j / 4) + 4 * r + (j % 4)] = (uint8_t)qlo;          // k = j
            out[8 + 16 * ((j + 16) / 4) + 4 * r + (j % 4)] = (uint8_t)qhi;   // k = j + 16
        }
    }
}
