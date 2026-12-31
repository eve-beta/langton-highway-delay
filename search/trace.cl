// Repeats a known run square by square, slowly and exactly, and writes out the places and colours of the squares it reads and the exact beginning of the highway.
// row = (parent slot, lo, hi, slot to write, number of squares, given); given = 0: colours drawn from (lo, hi) as in search.cl, given = 1: colours are the bits of lo and hi
// Two bits per square: bit 0 = black, bit 1 = square of the window that has not been read yet. Boards are kept as tiles of 16 x 16 squares (one word for each row).
// Every work item holds the 2 x 2 tiles around its ant in local memory, so that many groups fit on a compute unit.
#define NTX (B/16)
#define NT  (NTX*NTX)
#define NONE 0xffffffffu
#define EDGE 40
#define PB(q) ((q) < NP0 ? pool + (size_t)(q) * NT * 16 : (q) < 2 * NP0 ? pool2 + (size_t)((q) - NP0) * NT * 16 : pool3 + (size_t)((q) - 2 * NP0) * NT * 16)
#define LL(a) L[((a) << LSH) + lid]
inline bool put(__local uint* L, uint lid, __global uint* ot, __global uint* tg, uint ser, int wx, int wy, uint dirty, uint* nt) {
    for (int k = 0; k < 4; k++) if (dirty >> k & 1) {
        uint T = (wy + (k >> 1)) * NTX + wx + (k & 1), e = tg[T];
        if ((e >> 12) != ser) { if (*nt >= MAXT) return false; e = (ser << 12) | (*nt)++; tg[T] = e; }
        int a = (k >> 1) * 32 + (k & 1);
        vstore16((uint16)(LL(a), LL(a + 2), LL(a + 4), LL(a + 6), LL(a + 8), LL(a + 10), LL(a + 12), LL(a + 14), LL(a + 16), LL(a + 18), LL(a + 20), LL(a + 22), LL(a + 24), LL(a + 26), LL(a + 28), LL(a + 30)), e & 4095, ot);
    }
    return true;
}
inline void get(__local uint* L, uint lid, __global const uint* ot, __global const uint* pb, __global const uint* tg, uint ser, int wx, int wy) {
    for (int k = 0; k < 4; k++) {
        uint T = (wy + (k >> 1)) * NTX + wx + (k & 1), e = tg[T]; uint16 v = (e >> 12) == ser ? vload16(e & 4095, ot) : vload16(T, pb); int a = (k >> 1) * 32 + (k & 1);
        LL(a) = v.s0; LL(a + 2) = v.s1; LL(a + 4) = v.s2; LL(a + 6) = v.s3; LL(a + 8) = v.s4; LL(a + 10) = v.s5; LL(a + 12) = v.s6; LL(a + 14) = v.s7;
        LL(a + 16) = v.s8; LL(a + 18) = v.s9; LL(a + 20) = v.sa; LL(a + 22) = v.sb; LL(a + 24) = v.sc; LL(a + 26) = v.sd; LL(a + 28) = v.se; LL(a + 30) = v.sf;
    }
}
inline uint mix(uint a) { a ^= a >> 16; a *= 0x85EBCA6Bu; a ^= a >> 13; a *= 0xC2B2AE35u; a ^= a >> 16; return a; }
inline uint word(uint lo, uint hi, uint k) { return mix((lo + k * 0x9E3779B9u) ^ hi); }
// Colour of a new square. White: the ant goes on to its right, black: to its left. uR, uL: is that square still unread? (ex, ey): direction of the right one.
// Four ways, one for each job: 0 turn back to squares already read, otherwise at random; 1 turn back, otherwise in the direction of the job;
// 2 direction of the job, otherwise turn back; 3 at random
inline uint colour(uint r, int ex, int ey, uint uR, uint uL, uint hi, uint ptab) {
    uint ty = (ptab >> ((hi & 15) << 1)) & 3; if (ty == 3) return r & 1;
    uint d = (hi >> 4) & 7, flip = r < ((0x4210u >> (((hi >> 7) & 3) << 2)) & 15) ? 1 : 0;
    int vx = d == 0 || d == 1 || d == 7 ? 1 : d >= 3 && d <= 5 ? -1 : 0, vy = d >= 1 && d <= 3 ? 1 : d >= 5 ? -1 : 0, dot = ex * vx + ey * vy;
    if (ty != 2 && uR != uL) return uR ^ flip;
    if (ty >= 1 && dot != 0) return (dot < 0 ? 1u : 0u) ^ flip;
    if (uR != uL) return uR ^ flip;
    return r & 1;
}
// meta (16 uints per state): x y h t | same bbox0 bbox1 unread | w (4) | -
// Highway in EVAL: the ant has moved by the same (+-2, +-2) during rep successive periods of 104 steps. In STORE: exact, same = number of turns that repeat the turn 104 steps earlier.
__kernel void run(__global uint* pool, __global uint* pool2, __global uint* pool3, __global uint* meta, __global uint* own, __global uint* tag, __global uint* S, __global volatile uint* ctr,
                  __global uint* out, __global uint* outT, __global const uint* jobs, __global const uint* thr, uint njobs, uint joff, uint iters, uint rseed, uint np, uint C, uint ptab, uint gmin, uint bestT, uint tmax, __local uint* L) {
    uint id = get_global_id(0), lid = get_local_id(0);
    __global uint* st = S + id * 32; __global uint* ot = own + (size_t)id * MAXT * 16; __global uint* tg = tag + (size_t)id * NT;
    uint8 s0 = vload8(0, st), s1 = vload8(1, st), s2 = vload8(2, st), s3 = vload8(3, st);
    uint job = s0.s0, h = s0.s3, t = s0.s4, lo = s0.s6, hi = s0.s7, t0 = s1.s0, slot = s1.s1, dst = s1.s2, bb0 = s1.s3, bb1 = s1.s4, ser = s1.s5, nt = s1.s6, nb = s1.s7, tl = s2.s0, U0 = s2.s1, seen = s2.s2, cm = s2.s3, mode = s2.s4; int x = s0.s1, y = s0.s2;
    uint same = s0.s5; uint4 w = s3.lo;
    int wx = 0, wy = 0; bool loaded = false; uint dirty = 0;
    for (uint it = 0; it < iters; it++) {
        if (job == NONE) {
            if (ctr[0] >= njobs) break;
            uint q = atomic_inc(ctr); if (q >= njobs) break;
            job = q; nt = 0; if (++ser >= (1u << 20)) { for (int i = 0; i < NT; i++) tg[i] = 0; ser = 1; }
            uint8 jj = vload8(q, jobs); slot = jj.s0; lo = jj.s1; hi = jj.s2; dst = jj.s3; cm = jj.s4; mode = jj.s5;
            nb = 0; uint8 m = vload8(slot * 2, meta); x = m.s0; y = m.s1; h = m.s2; t = t0 = tl = m.s3; bb0 = m.s5; bb1 = m.s6; U0 = m.s7; loaded = false; seen = 1;
            same = m.s4; w = vload4(slot * 4 + 2, meta);
        }
        bool full = nt == NONE; int lx = x - wx * 16, ly = y - wy * 16;
        if (!loaded || (uint)(lx - SAFE) >= 32 - 2 * SAFE || (uint)(ly - SAFE) >= 32 - 2 * SAFE) {
            if (loaded && !put(L, lid, ot, tg, ser, wx, wy, dirty, &nt)) full = true;
            dirty = 0; wx = ((x + 8) >> 4) - 1; wy = ((y + 8) >> 4) - 1; loaded = true;
            get(L, lid, ot, PB(slot), tg, ser, wx, wy); lx = x - wx * 16; ly = y - wy * 16;
            if (same < 208)
            { bb0 = min(bb0 & 0xffff, (uint)x) | (min(bb0 >> 16, (uint)y) << 16); bb1 = max(bb1 & 0xffff, (uint)x) | (max(bb1 >> 16, (uint)y) << 16); }
        }
        bool stop = false, wait = false; int xs = x, ys = y;
        for (int k = 0; k < NS; k++) {
            if ((uint)(lx - 1) < 30u && (uint)(ly - 1) < 30u && !stop) {
                uint a = (ly << 1) | (lx >> 4), sh = (lx & 15) << 1, v = LL(a), q = v >> sh, c = q & 1;
                if (q & 2) {
                    if (nb == cm) { stop = true; continue; }
                    if (mode) c = (nb < 32 ? lo >> nb : hi >> (nb - 32)) & 1;
                    else
                    {
                        int ex = h & 1 ? 0 : 1 - (int)h, ey = h & 1 ? 2 - (int)h : 0, rx = lx + ex, ry = ly + ey, qx = lx - ex, qy = ly - ey;
                        c = colour((word(lo, hi, nb >> 3) >> ((nb & 7) << 2)) & 15, ex, ey, (LL((ry << 1) | (rx >> 4)) >> (((rx & 15) << 1) + 1)) & 1, (LL((qy << 1) | (qx >> 4)) >> (((qx & 15) << 1) + 1)) & 1, hi, ptab);
                    }
                    LL(a) = (v & ~(3u << sh)) | ((c ^ 1) << sh);
                    out[job * C + nb] = ((uint)(wy * 16 + ly) * B + (uint)(wx * 16 + lx)) | (c << 31);
                    seen = 0; tl = t; nb++;
                } else LL(a) = v ^ (1u << sh);
                dirty |= 1u << (((ly >> 4) << 1) | (lx >> 4));
                h = (h + 1 + (c << 1)) & 3; t++;
                int o = h & 1; lx += o ? 2 - (int)h : 0; ly += o ? 0 : (int)h - 1;
                w.w = (w.w << 1) | (w.z >> 31); w.z = (w.z << 1) | (w.y >> 31); w.y = (w.y << 1) | (w.x >> 31); w.x = (w.x << 1) | c;
                same = (((w.w >> 8) ^ c) & 1) ? 0 : same + 1;
            }
        }
        x = wx * 16 + lx; y = wy * 16 + ly;
        bool hw = same >= 416; uint T = t - same - 104;
        // on a highway that has left the box of everything visited so far (and the window): nothing can stop it any more
        bool away = hw && ((x > (int)(bb1 & 0xffff) + 72 || x + 72 < (int)(bb0 & 0xffff) || y > (int)(bb1 >> 16) + 72 || y + 72 < (int)(bb0 >> 16)));
        bool edge = x < EDGE || y < EDGE || x >= B - EDGE || y >= B - EDGE;
        if (stop || away || edge || full || t - t0 > tmax) {
            uint kind = full ? 5 : stop ? 1 : (away || (edge && hw)) ? 2 : edge ? 3 : 4;
            if (kind == 1 && !put(L, lid, ot, tg, ser, wx, wy, dirty, &nt)) kind = 5;
            if (kind == 1) {
                __global const uint* pb = PB(slot); __global uint* e = PB(dst);
                for (int i = 0; i < NT; i++) { uint g = tg[i]; vstore16((g >> 12) == ser ? vload16(g & 4095, ot) : vload16(i, pb), i, e); }
                vstore8((uint8)(x, y, h, t, same, bb0, bb1, U0 - nb), dst * 2, meta); vstore4(w, dst * 4 + 2, meta);
            }
            vstore4((uint4)(t, kind, T, nb), job, outT);
            atomic_add(ctr + 12, (t - t0) >> 6); atomic_inc(ctr + 1); job = NONE; loaded = false;
        }
    }
    if (job != NONE && loaded && !put(L, lid, ot, tg, ser, wx, wy, dirty, &nt)) nt = NONE;
    s0 = (uint8)(job, x, y, h, t, same, lo, hi); s3.lo = w;
    vstore8(s0, 0, st); vstore8((uint8)(t0, slot, dst, bb0, bb1, ser, nt, nb), 1, st); vstore8((uint8)(tl, U0, seen, cm, mode, 0, 0, 0), 2, st); vstore8(s3, 3, st);
}
