/* Adaptive binary range coder (LZMA style) for integer levels. Contexts: column class, row class and two neighbours. */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
typedef uint32_t u32; typedef uint64_t u64; typedef uint8_t u8; typedef int8_t i8; typedef uint16_t u16;
#define T 16
typedef struct { u16 a, b; } P;
#define NC 4096
typedef struct { P z[NC], s[3], m[NC / 8][20]; } M;
static void init(M *m) { P *p = (P *)m; for (size_t i = 0; i < sizeof(M) / sizeof(P); i++) p[i].a = p[i].b = 32768; }
static inline u32 pr(P *p) { u32 x = ((u32)p->a + p->b) >> 5; return x < 32 ? 32 : x > 4064 ? 4064 : x; }
static inline void up(P *p, int bit) { if (bit) { p->a -= p->a >> 4; p->b -= p->b >> 7; } else { p->a += (65535 - p->a) >> 4; p->b += (65535 - p->b) >> 7; } }
typedef struct { u64 low; u32 range; u8 cache; u64 csz; u8 *o; size_t n; } E;
static void sl(E *e) { if ((u32)e->low < 0xFF000000u || (e->low >> 32)) { u8 t = e->cache; do { e->o[e->n++] = (u8)(t + (u8)(e->low >> 32)); t = 0xFF; } while (--e->csz); e->cache = (u8)((u32)e->low >> 24); } e->csz++; e->low = (u32)e->low << 8; }
static inline void eb(E *e, P *p, int bit) { u32 bd = (e->range >> 12) * pr(p); if (!bit) e->range = bd; else { e->low += bd; e->range -= bd; } up(p, bit); while (e->range < (1u << 24)) { e->range <<= 8; sl(e); } }
typedef struct { u32 range, code; const u8 *p, *end; } D;
static inline int db(D *d, P *p) { u32 bd = (d->range >> 12) * pr(p); int bit; if (d->code < bd) { d->range = bd; bit = 0; } else { d->code -= bd; d->range -= bd; bit = 1; } up(p, bit); while (d->range < (1u << 24)) { d->range <<= 8; d->code = (d->code << 8) | (d->p < d->end ? *d->p++ : 0); } return bit; }
static inline void rb(E *e, int bit) { e->range >>= 1; if (bit) e->low += e->range; while (e->range < (1u << 24)) { e->range <<= 8; sl(e); } }
static inline int rd(D *d) { d->range >>= 1; int bit = d->code >= d->range; if (bit) d->code -= d->range; while (d->range < (1u << 24)) { d->range <<= 8; d->code = (d->code << 8) | (d->p < d->end ? *d->p++ : 0); } return bit; }
static inline int ab(int x) { return x < 0 ? -x : x; }
/* context: rc row class 0..15, cc column class 0..15, n = |left| + |up| capped at 3 (0..3), and one more from |left2| */
static inline int cx(const i8 *r, const i8 *u, long j, int rc, int cc) {
  int a = j > 0 ? ab(r[j - 1]) : 0, b = u ? ab(u[j]) : 0; int n = a + b; if (n > 3) n = 3; return (rc * 16 + cc) * 4 + n; }
size_t q_enc(const i8 *l, long rows, long cols, const u8 *rcl, const u8 *ccl, u8 *out, void *mem) {
  M *m = (M *)mem; init(m); E e = {0, 0xFFFFFFFFu, 0, 1, out, 0};
  for (long i = 0; i < rows; i++) { const i8 *r = l + i * cols, *u = i ? r - cols : 0;
    for (long j = 0; j < cols; j++) { int c = cx(r, u, j, rcl[i], ccl[j]), v = r[j], a = ab(v);
      eb(&e, &m->z[c], a != 0); if (!a) continue; eb(&e, &m->s[j && r[j - 1] ? (r[j - 1] < 0 ? 1 : 2) : 0], v < 0);
      int k = 0; while (k < 19 && k < a - 1) { eb(&e, &m->m[c >> 3][k], 1); k++; } if (k < 19) eb(&e, &m->m[c >> 3][k], 0); else for (int q = 5; q >= 0; q--) rb(&e, ((a - 20) >> q) & 1); } }
  for (int i = 0; i < 5; i++) sl(&e); return e.n; }
void q_dec(const u8 *in, size_t n, i8 *l, long rows, long cols, const u8 *rcl, const u8 *ccl, void *mem) {
  M *m = (M *)mem; init(m); D d = {0xFFFFFFFFu, 0, in + 1, in + n}; for (int i = 0; i < 4; i++) d.code = (d.code << 8) | *d.p++;
  for (long i = 0; i < rows; i++) { i8 *r = l + i * cols; const i8 *u = i ? r - cols : 0;
    for (long j = 0; j < cols; j++) { int c = cx(r, u, j, rcl[i], ccl[j]);
      if (!db(&d, &m->z[c])) { r[j] = 0; continue; } int s = db(&d, &m->s[j && r[j - 1] ? (r[j - 1] < 0 ? 1 : 2) : 0]);
      int a = 1; while (a < 20 && db(&d, &m->m[c >> 3][a - 1])) a++; if (a == 20) { int x = 0; for (int q = 0; q < 6; q++) x = x * 2 + rd(&d); a += x; } r[j] = (i8)(s ? -a : a); } } }
size_t q_mem(void) { return sizeof(M); }

/* E8 matrices (quantkit.e8): D = 2 x P, int8 [rows, cols], rows a multiple of 8; every stripe of eight rows of a
   column is one E8 point: all D even (integer coset) or all odd (half coset), sum of D divisible by 4. Order: stripe by
   stripe, column by column, the stripe's half flag, then its eight coordinates top to bottom. Integer coset: zero flag,
   sign, magnitude |D|/2 (as q_enc). Half coset: no zero, sign always, magnitude (|D|-1)/2. The eighth coordinate's
   residue mod 4 is fixed by the other seven, so its magnitude is coded as half of what is left (models of its own). */
typedef struct { P h[64], z0[NC], s0[3], m0[NC / 8][20], z1[NC], s1[3], m1[NC / 8][20], ez[NC / 8], em0[64][20], em1[64][20]; } M8;
static void init8(M8 *m) { P *p = (P *)m; for (size_t i = 0; i < sizeof(M8) / sizeof(P); i++) p[i].a = p[i].b = 32768; }
static inline int cx8(const i8 *r, const i8 *u, long j, int rc, int cc) {
  int a = j > 0 ? ab(r[j - 1]) : 0, b = u ? ab(u[j]) : 0; int n = (a + b) >> 1; if (n > 3) n = 3; return (rc * 16 + cc) * 4 + n; }
static inline int sx(const i8 *r, long j) { return j && r[j - 1] ? (r[j - 1] < 0 ? 1 : 2) : 0; }
static void eu(E *e, P *mm, int a) { /* unary 0..18 with models mm[0..18], escape 19 + 6 raw bits */
  int k = 0; while (k < 19 && k < a) { eb(e, &mm[k], 1); k++; } if (k < 19) eb(e, &mm[k], 0); else for (int q = 5; q >= 0; q--) rb(e, ((a - 19) >> q) & 1); }
static int du(D *d, P *mm) { int a = 0; while (a < 19 && db(d, &mm[a])) a++; if (a == 19) { int x = 0; for (int q = 0; q < 6; q++) x = x * 2 + rd(d); a += x; } return a; }
static inline int hctx(const i8 *l, long s, long j, long cols, int cc) { /* column class, left and upper stripes' cosets */
  int left = j ? (l[(8 * s) * cols + j - 1] & 1) : 0, up = s ? (l[(8 * s - 8) * cols + j] & 1) : 0; return (cc & 15) * 4 + left * 2 + up; }
size_t q8_enc(const i8 *l, long rows, long cols, const u8 *rcl, const u8 *ccl, u8 *out, void *mem) {
  M8 *m = (M8 *)mem; init8(m); E e = {0, 0xFFFFFFFFu, 0, 1, out, 0};
  for (long s = 0; s < rows / 8; s++) for (long j = 0; j < cols; j++) {
    int h = l[(8 * s) * cols + j] & 1, sum = 0; eb(&e, &m->h[hctx(l, s, j, cols, ccl[j])], h);
    for (int k = 0; k < 8; k++) { long i = 8 * s + k; const i8 *r = l + i * cols, *u = i ? r - cols : 0; int v = r[j], a = ab(v), c = cx8(r, u, j, rcl[i], ccl[j]);
      if (k < 7) { sum += v;
        if (!h) { eb(&e, &m->z0[c], a != 0); if (!a) continue; eb(&e, &m->s0[sx(r, j)], v < 0); eu(&e, m->m0[c >> 3], a / 2 - 1); }
        else { eb(&e, &m->s1[sx(r, j)], v < 0); eu(&e, m->m1[c >> 3], (a - 1) / 2); }
      } else { int t = ((-sum) % 4 + 4) % 4; /* D8 mod 4 */
        if (!h) { int par = (t / 2) & 1; /* parity of D8/2 */ if (!par) { eb(&e, &m->ez[c >> 3], a != 0); if (!a) continue; }
          eb(&e, &m->s0[sx(r, j)], v < 0); int g = a / 2; eu(&e, m->em0[c >> 6], par ? (g - 1) / 2 : g / 2 - 1); }
        else { eb(&e, &m->s1[sx(r, j)], v < 0); int g = (a - 1) / 2; eu(&e, m->em1[c >> 6], g / 2); } } } }
  for (int i = 0; i < 5; i++) sl(&e); return e.n; }
void q8_dec(const u8 *in, size_t n, i8 *l, long rows, long cols, const u8 *rcl, const u8 *ccl, void *mem) {
  M8 *m = (M8 *)mem; init8(m); D d = {0xFFFFFFFFu, 0, in + 1, in + n}; for (int i = 0; i < 4; i++) d.code = (d.code << 8) | *d.p++;
  for (long s = 0; s < rows / 8; s++) for (long j = 0; j < cols; j++) {
    int h = db(&d, &m->h[hctx(l, s, j, cols, ccl[j])]), sum = 0;
    for (int k = 0; k < 8; k++) { long i = 8 * s + k; i8 *r = l + i * cols; const i8 *u = i ? r - cols : 0; int c = cx8(r, u, j, rcl[i], ccl[j]), v;
      if (k < 7) {
        if (!h) { if (!db(&d, &m->z0[c])) v = 0; else { int sg = db(&d, &m->s0[sx(r, j)]); int a = 2 * (du(&d, m->m0[c >> 3]) + 1); v = sg ? -a : a; } }
        else { int sg = db(&d, &m->s1[sx(r, j)]); int a = 2 * du(&d, m->m1[c >> 3]) + 1; v = sg ? -a : a; }
        sum += v;
      } else { int t = ((-sum) % 4 + 4) % 4;
        if (!h) { int par = (t / 2) & 1; if (!par && !db(&d, &m->ez[c >> 3])) v = 0;
          else { int sg = db(&d, &m->s0[sx(r, j)]); int x = du(&d, m->em0[c >> 6]); int g = par ? 2 * x + 1 : 2 * (x + 1); v = sg ? -2 * g : 2 * g; } }
        else { int sg = db(&d, &m->s1[sx(r, j)]); int x = du(&d, m->em1[c >> 6]);
          /* g = (|D8| - 1) / 2 with D8 = +-(2g + 1) = t (mod 4): + needs g = (t - 1) / 2 mod 2, - needs g = (3 - t) / 2 mod 2 */
          int q = sg ? ((3 - t) / 2) & 1 : ((t - 1) / 2) & 1; int g = 2 * x + q; v = sg ? -(2 * g + 1) : 2 * g + 1; } }
      r[j] = (i8)v; } } }
size_t q8_mem(void) { return sizeof(M8); }

/* Wide E8 matrices: as q8_enc / q8_dec, but D int16 (codes of any width the steps make) and magnitudes past the unary
   part escape to a length-prefixed raw value (4 bits: bit length of x + 1, then its bits below the leading one), so a
   magnitude of up to 19 + 2^16 - 2 is exact. Same contexts and coset / parity scheme. */
typedef int16_t i16;
static inline int cx8w(const i16 *r, const i16 *u, long j, int rc, int cc) {
  int a = j > 0 ? ab(r[j - 1]) : 0, b = u ? ab(u[j]) : 0; int n = (a + b) >> 1; if (n > 3) n = 3; return (rc * 16 + cc) * 4 + n; }
static inline int sxw(const i16 *r, long j) { return j && r[j - 1] ? (r[j - 1] < 0 ? 1 : 2) : 0; }
static void euw(E *e, P *mm, int a) {
  int k = 0; while (k < 19 && k < a) { eb(e, &mm[k], 1); k++; } if (k < 19) { eb(e, &mm[k], 0); return; }
  u32 x = (u32)(a - 19) + 1; int nb = 0; while ((x >> nb) > 1) nb++; /* x in [2^nb, 2^(nb+1)) */
  for (int q = 3; q >= 0; q--) rb(e, (nb >> q) & 1); for (int q = nb - 1; q >= 0; q--) rb(e, (x >> q) & 1); }
static int duw(D *d, P *mm) {
  int a = 0; while (a < 19 && db(d, &mm[a])) a++; if (a < 19) return a;
  int nb = 0; for (int q = 0; q < 4; q++) nb = nb * 2 + rd(d); u32 x = 1; for (int q = 0; q < nb; q++) x = x * 2 + rd(d); return 19 + (int)(x - 1); }
static inline int hctxw(const i16 *l, long s, long j, long cols, int cc) {
  int left = j ? (l[(8 * s) * cols + j - 1] & 1) : 0, up = s ? (l[(8 * s - 8) * cols + j] & 1) : 0; return (cc & 15) * 4 + left * 2 + up; }
size_t q8w_enc(const i16 *l, long rows, long cols, const u8 *rcl, const u8 *ccl, u8 *out, void *mem) {
  M8 *m = (M8 *)mem; init8(m); E e = {0, 0xFFFFFFFFu, 0, 1, out, 0};
  for (long s = 0; s < rows / 8; s++) for (long j = 0; j < cols; j++) {
    int h = l[(8 * s) * cols + j] & 1, sum = 0; eb(&e, &m->h[hctxw(l, s, j, cols, ccl[j])], h);
    for (int k = 0; k < 8; k++) { long i = 8 * s + k; const i16 *r = l + i * cols, *u = i ? r - cols : 0; int v = r[j], a = ab(v), c = cx8w(r, u, j, rcl[i], ccl[j]);
      if (k < 7) { sum += v;
        if (!h) { eb(&e, &m->z0[c], a != 0); if (!a) continue; eb(&e, &m->s0[sxw(r, j)], v < 0); euw(&e, m->m0[c >> 3], a / 2 - 1); }
        else { eb(&e, &m->s1[sxw(r, j)], v < 0); euw(&e, m->m1[c >> 3], (a - 1) / 2); }
      } else { int t = ((-sum) % 4 + 4) % 4;
        if (!h) { int par = (t / 2) & 1; if (!par) { eb(&e, &m->ez[c >> 3], a != 0); if (!a) continue; }
          eb(&e, &m->s0[sxw(r, j)], v < 0); int g = a / 2; euw(&e, m->em0[c >> 6], par ? (g - 1) / 2 : g / 2 - 1); }
        else { eb(&e, &m->s1[sxw(r, j)], v < 0); int g = (a - 1) / 2; euw(&e, m->em1[c >> 6], g / 2); } } } }
  for (int i = 0; i < 5; i++) sl(&e); return e.n; }
void q8w_dec(const u8 *in, size_t n, i16 *l, long rows, long cols, const u8 *rcl, const u8 *ccl, void *mem) {
  M8 *m = (M8 *)mem; init8(m); D d = {0xFFFFFFFFu, 0, in + 1, in + n}; for (int i = 0; i < 4; i++) d.code = (d.code << 8) | *d.p++;
  for (long s = 0; s < rows / 8; s++) for (long j = 0; j < cols; j++) {
    int h = db(&d, &m->h[hctxw(l, s, j, cols, ccl[j])]), sum = 0;
    for (int k = 0; k < 8; k++) { long i = 8 * s + k; i16 *r = l + i * cols; const i16 *u = i ? r - cols : 0; int c = cx8w(r, u, j, rcl[i], ccl[j]), v;
      if (k < 7) {
        if (!h) { if (!db(&d, &m->z0[c])) v = 0; else { int sg = db(&d, &m->s0[sxw(r, j)]); int a = 2 * (duw(&d, m->m0[c >> 3]) + 1); v = sg ? -a : a; } }
        else { int sg = db(&d, &m->s1[sxw(r, j)]); int a = 2 * duw(&d, m->m1[c >> 3]) + 1; v = sg ? -a : a; }
        sum += v;
      } else { int t = ((-sum) % 4 + 4) % 4;
        if (!h) { int par = (t / 2) & 1; if (!par && !db(&d, &m->ez[c >> 3])) v = 0;
          else { int sg = db(&d, &m->s0[sxw(r, j)]); int x = duw(&d, m->em0[c >> 6]); int g = par ? 2 * x + 1 : 2 * (x + 1); v = sg ? -2 * g : 2 * g; } }
        else { int sg = db(&d, &m->s1[sxw(r, j)]); int x = duw(&d, m->em1[c >> 6]);
          int q = sg ? ((3 - t) / 2) & 1 : ((t - 1) / 2) & 1; int g = 2 * x + q; v = sg ? -(2 * g + 1) : 2 * g + 1; } }
      r[j] = (i16)v; } } }

/* E8 mode x (kind "e8x"): the q8w scheme (coset flag, zero / sign / unary magnitude per coordinate, the eighth
   coordinate's residue mod 4 left out) with counting models instead of the two fixed-rate ones: every model keeps a
   16-bit probability and a hit count n, and moves by 1 / (n + 1.5) until n reaches XL (stationary weights: the fixed
   1/16 rate wasted ~1% on estimator noise). Magnitudes use the summed row + column class (31 contexts, a coarser
   context learns faster than q8w's 128), the unary part runs to 30 before the length-prefixed escape. D int16. */
#define XL 1000
#define XN 30
typedef struct { u16 p, n; } X;
typedef struct { X h[64], z0[NC / 4], s0[3], s1[3], m0[31][XN], m1[31][XN], ez[NC / 32], em0[31][XN], em1[31][XN]; } MX;
static void initx(MX *m) { X *p = (X *)m; for (size_t i = 0; i < sizeof(MX) / sizeof(X); i++) { p[i].p = 32768; p[i].n = 0; } }
static inline void upx(X *p, int bit) {
  u32 r = 131072u / (2u * XL + 3u);
  if (p->n < XL) {
    r = 131072u / (2u * p->n + 3u);
    p->n++;
  }
  u32 x = p->p;
  if (bit) x -= (x * r) >> 16; else x += ((65536u - x) * r) >> 16;
  p->p = (u16)(x < 32 ? 32 : x > 65504 ? 65504 : x);
}
static inline void ebx(E *e, X *p, int bit) { u32 bd = (e->range >> 16) * p->p; if (!bit) e->range = bd; else { e->low += bd; e->range -= bd; } upx(p, bit); while (e->range < (1u << 24)) { e->range <<= 8; sl(e); } }
static inline int dbx(D *d, X *p) { u32 bd = (d->range >> 16) * p->p; int bit; if (d->code < bd) { d->range = bd; bit = 0; } else { d->code -= bd; d->range -= bd; bit = 1; } upx(p, bit); while (d->range < (1u << 24)) { d->range <<= 8; d->code = (d->code << 8) | (d->p < d->end ? *d->p++ : 0); } return bit; }
static void eux(E *e, X *mm, int a) {
  int k = 0; while (k < XN && k < a) { ebx(e, &mm[k], 1); k++; } if (k < XN) { ebx(e, &mm[k], 0); return; }
  u32 x = (u32)(a - XN) + 1; int nb = 0; while ((x >> nb) > 1) nb++;
  for (int q = 3; q >= 0; q--) rb(e, (nb >> q) & 1); for (int q = nb - 1; q >= 0; q--) rb(e, (x >> q) & 1); }
static int dux(D *d, X *mm) {
  int a = 0; while (a < XN && dbx(d, &mm[a])) a++; if (a < XN) return a;
  int nb = 0; for (int q = 0; q < 4; q++) nb = nb * 2 + rd(d); u32 x = 1; for (int q = 0; q < nb; q++) x = x * 2 + rd(d); return XN + (int)(x - 1); }
/* zero-flag context (row class, column class, neighbour activity) as cx8w; magnitude context rc + cc */
static inline int zcx(const i16 *r, const i16 *u, long j, int rc, int cc) {
  int a = j > 0 ? ab(r[j - 1]) : 0, b = u ? ab(u[j]) : 0; int n = (a + b) >> 1; if (n > 3) n = 3; return ((rc & 15) * 16 + (cc & 15)) * 4 + n; }
static inline size_t q8x_encode(const i16 *l, long rows, long cols, const u8 *rcl, const u8 *ccl,
                               u8 *out, void *mem, int odd_abs) {
  MX *m = (MX *)mem; initx(m); E e = {0, 0xFFFFFFFFu, 0, 1, out, 0};
  for (long s = 0; s < rows / 8; s++) for (long j = 0; j < cols; j++) {
    int h = l[(8 * s) * cols + j] & 1, sum = 0; ebx(&e, &m->h[hctxw(l, s, j, cols, ccl[j])], h);
    for (int k = 0; k < 8; k++) { long i = 8 * s + k; const i16 *r = l + i * cols, *u = i ? r - cols : 0; int v = r[j], a = ab(v);
      int c = zcx(r, u, j, rcl[i], ccl[j]), mc = (rcl[i] & 15) + (ccl[j] & 15);
      if (k < 7) { sum += v;
        if (!h) { ebx(&e, &m->z0[c], a != 0); if (!a) continue; ebx(&e, &m->s0[sxw(r, j)], v < 0); eux(&e, m->m0[mc], a / 2 - 1); }
        else { ebx(&e, &m->s1[sxw(r, j)], v < 0); eux(&e, m->m1[mc], (a - 1) / 2); }
      } else { int t = ((-sum) % 4 + 4) % 4;
        if (!h) { int par = (t / 2) & 1; if (!par) { ebx(&e, &m->ez[c >> 3], a != 0); if (!a) continue; }
          ebx(&e, &m->s0[sxw(r, j)], v < 0); int g = a / 2; eux(&e, m->em0[mc], par ? (g - 1) / 2 : g / 2 - 1); }
        else if (odd_abs) { eux(&e, m->em1[mc], (a - 1) / 2); }
        else { ebx(&e, &m->s1[sxw(r, j)], v < 0); int g = (a - 1) / 2; eux(&e, m->em1[mc], g / 2); } } } }
  for (int i = 0; i < 5; i++) sl(&e); return e.n; }
static inline void q8x_decode(const u8 *in, size_t n, i16 *l, long rows, long cols, const u8 *rcl,
                              const u8 *ccl, void *mem, int odd_abs) {
  MX *m = (MX *)mem; initx(m); D d = {0xFFFFFFFFu, 0, in + 1, in + n}; for (int i = 0; i < 4; i++) d.code = (d.code << 8) | *d.p++;
  for (long s = 0; s < rows / 8; s++) for (long j = 0; j < cols; j++) {
    int h = dbx(&d, &m->h[hctxw(l, s, j, cols, ccl[j])]), sum = 0;
    for (int k = 0; k < 8; k++) { long i = 8 * s + k; i16 *r = l + i * cols; const i16 *u = i ? r - cols : 0; int v;
      int c = zcx(r, u, j, rcl[i], ccl[j]), mc = (rcl[i] & 15) + (ccl[j] & 15);
      if (k < 7) {
        if (!h) { if (!dbx(&d, &m->z0[c])) v = 0; else { int sg = dbx(&d, &m->s0[sxw(r, j)]); int a = 2 * (dux(&d, m->m0[mc]) + 1); v = sg ? -a : a; } }
        else { int sg = dbx(&d, &m->s1[sxw(r, j)]); int a = 2 * dux(&d, m->m1[mc]) + 1; v = sg ? -a : a; }
        sum += v;
      } else { int t = ((-sum) % 4 + 4) % 4;
        if (!h) { int par = (t / 2) & 1; if (!par && !dbx(&d, &m->ez[c >> 3])) v = 0;
          else { int sg = dbx(&d, &m->s0[sxw(r, j)]); int x = dux(&d, m->em0[mc]); int g = par ? 2 * x + 1 : 2 * (x + 1); v = sg ? -2 * g : 2 * g; } }
        else if (odd_abs) {
          /* For odd magnitudes the two possible signs have distinct residues modulo four. */
          int a = 2 * dux(&d, m->em1[mc]) + 1; v = (a & 3) == t ? a : -a; }
        else { int sg = dbx(&d, &m->s1[sxw(r, j)]); int x = dux(&d, m->em1[mc]);
          int q = sg ? ((3 - t) / 2) & 1 : ((t - 1) / 2) & 1; int g = 2 * x + q; v = sg ? -(2 * g + 1) : 2 * g + 1; } }
      r[j] = (i16)v; } } }
size_t q8x_enc(const i16 *l, long rows, long cols, const u8 *rcl, const u8 *ccl, u8 *out, void *mem) {
  return q8x_encode(l, rows, cols, rcl, ccl, out, mem, 0);
}
size_t q8x_abs_enc(const i16 *l, long rows, long cols, const u8 *rcl, const u8 *ccl, u8 *out, void *mem) {
  return q8x_encode(l, rows, cols, rcl, ccl, out, mem, 1);
}
void q8x_dec(const u8 *in, size_t n, i16 *l, long rows, long cols, const u8 *rcl, const u8 *ccl, void *mem) {
  q8x_decode(in, n, l, rows, cols, rcl, ccl, mem, 0);
}
void q8x_abs_dec(const u8 *in, size_t n, i16 *l, long rows, long cols, const u8 *rcl, const u8 *ccl, void *mem) {
  q8x_decode(in, n, l, rows, cols, rcl, ccl, mem, 1);
}
size_t q8x_mem(void) { return sizeof(MX); }

/* TCQ (kind "tcq"): D int16 [rows, cols], reconstructions of 8-state trellis-coded quantisation. Down every column a
   state machine (state 0 at every row that is a multiple of sg) picks the quantiser: states 0-3 Q0 = {2k}, 4-7
   Q1 = {2k - sgn k}; next state TN[2 state + (k & 1)]. Row by row, the level k is coded with the quantiser as context:
   zero flag (row class, column class, neighbour activity of D), sign (upper D's sign), magnitude |k| - 1 (rc + cc),
   counting models as q8x. qt_enc returns 0 on a D that is not a TCQ sequence. */
static const u8 TN[16] = {3, 1, 6, 7, 7, 6, 1, 3, 4, 0, 5, 2, 2, 4, 0, 5};
typedef struct { X z[2][NC], s[2][3], m[2][31][XN]; } MT;
static inline int sxu(const i16 *u, long j) { return u && u[j] ? (u[j] < 0 ? 1 : 2) : 0; }
size_t qt_enc(const i16 *l, long rows, long cols, const u8 *rcl, const u8 *ccl, long sg, u8 *out, void *mem) {
  MT *m = (MT *)mem; X *p = (X *)m; for (size_t i = 0; i < sizeof(MT) / sizeof(X); i++) { p[i].p = 32768; p[i].n = 0; }
  E e = {0, 0xFFFFFFFFu, 0, 1, out, 0}; u8 *st = calloc(cols, 1); if (!st) return 0;
  for (long i = 0; i < rows; i++) { const i16 *r = l + i * cols, *u = i ? r - cols : 0; if (sg > 0 && i % sg == 0) memset(st, 0, cols);
    for (long j = 0; j < cols; j++) { int v = r[j], q = st[j] >= 4, k;
      if (!q) { if (v & 1) { free(st); return 0; } k = v / 2; } else { if (v && !(v & 1)) { free(st); return 0; } k = v > 0 ? (v + 1) / 2 : v < 0 ? (v - 1) / 2 : 0; }
      int a = ab(k), c = zcx(r, u, j, rcl[i], ccl[j]), mc = (rcl[i] & 15) + (ccl[j] & 15);
      ebx(&e, &m->z[q][c], a != 0);
      if (a) { ebx(&e, &m->s[q][sxu(u, j)], k < 0); eux(&e, m->m[q][mc], a - 1); }
      st[j] = TN[2 * st[j] + (k & 1)]; } }
  free(st); for (int i = 0; i < 5; i++) sl(&e); return e.n; }
void qt_dec(const u8 *in, size_t n, i16 *l, long rows, long cols, const u8 *rcl, const u8 *ccl, long sg, void *mem) {
  MT *m = (MT *)mem; X *p = (X *)m; for (size_t i = 0; i < sizeof(MT) / sizeof(X); i++) { p[i].p = 32768; p[i].n = 0; }
  D d = {0xFFFFFFFFu, 0, in + 1, in + n}; for (int i = 0; i < 4; i++) d.code = (d.code << 8) | *d.p++; u8 *st = calloc(cols, 1);
  for (long i = 0; i < rows; i++) { i16 *r = l + i * cols; const i16 *u = i ? r - cols : 0; if (sg > 0 && i % sg == 0) memset(st, 0, cols);
    for (long j = 0; j < cols; j++) { int q = st[j] >= 4, c = zcx(r, u, j, rcl[i], ccl[j]), mc = (rcl[i] & 15) + (ccl[j] & 15), k = 0;
      if (dbx(&d, &m->z[q][c])) { int sn = dbx(&d, &m->s[q][sxu(u, j)]); k = dux(&d, m->m[q][mc]) + 1; if (sn) k = -k; }
      r[j] = (i16)(q ? (k > 0 ? 2 * k - 1 : k < 0 ? 2 * k + 1 : 0) : 2 * k); st[j] = TN[2 * st[j] + (k & 1)]; } }
  free(st); }
size_t qt_mem(void) { return sizeof(MT); }
