// Event search for the delay of the highway. The colour of a square of the window is chosen when the ant reads it for the first time.
// Two kinds of jobs run side by side. The first nst jobs repeat a known run and leave the state in front of the next unread square in a board of their own:
// row (parent slot, lo, hi, slot, number of squares, given); the board has to hold a copy of the parent's board before (kernel copy). given = 0: colours
// drawn from (lo, hi) as in a trial, given = 1: colours are the bits of lo and hi (at most 64).
// The other jobs are trials: number i starts from the state plist[i % np], random numbers = hash of i. Each time the ant comes back to an unread square
// after an excursion of at least gmin steps (an event) with t > thr[unread squares], the event is written out. A trial goes on up to C squares.
// (The places of the squares and the exact beginning of the highway come from the slower kernel in trace.cl.)
// Two bits per square: bit 0 = black, bit 1 = square of the window that has not been read yet. Boards are kept as tiles of 16 x 16 squares (one word for each row).
// Every work item holds the 2 x 2 tiles around its ant in local memory; the place of a square in it is its position modulo 32.
// One turn of the outer loop: tiles are changed if the ant is not in the 16 x 16 squares in the middle, then ROUNDS times: 13 steps, less if the ant reaches
// an unread square or the edge, then this square is read. Eight full rounds are one period of the highway.
#define NTX (B/16)
#define NT  (NTX*NTX)
#define NONE 0xffffffffu
#define EDGE 40
#define PB(q) ((q) < NP0 ? pool + (size_t)(q) * NT * 16 : (q) < 2 * NP0 ? pool2 + (size_t)((q) - NP0) * NT * 16 : pool3 + (size_t)((q) - 2 * NP0) * NT * 16)
#define LL(a) L[((a) << LSH) + lid]
#define AT(x, y) LL((((y) & 31) << 1) | (((x) >> 4) & 1))
inline uint mix(uint a) { a ^= a >> 16; a *= 0x85EBCA6Bu; a ^= a >> 13; a *= 0xC2B2AE35u; a ^= a >> 16; return a; }
inline uint word(uint lo, uint hi, uint k) { return mix((lo + k * 0x9E3779B9u) ^ hi); }
inline uint colour(uint r, int ex, int ey, uint uR, uint uL, uint hi, uint ptab) {
    uint ty = (ptab >> ((hi & 15) << 1)) & 3; if (ty == 3) return r & 1;
    uint d = (hi >> 4) & 7, flip = r < ((0x4210u >> (((hi >> 7) & 3) << 2)) & 15) ? 1 : 0;
    int vx = d == 0 || d == 1 || d == 7 ? 1 : d >= 3 && d <= 5 ? -1 : 0, vy = d >= 1 && d <= 3 ? 1 : d >= 5 ? -1 : 0, dot = ex * vx + ey * vy;
    if (ty != 2 && uR != uL) return uR ^ flip;
    if (ty >= 1 && dot != 0) return (dot < 0 ? 1u : 0u) ^ flip;
    if (uR != uL) return uR ^ flip;
    return r & 1;
}
#define PUT(k) { __global uint* wb = mode ? PB(dst) : ot; if (oi[k] == NONE) { if (nt >= MAXT) full = true; else { oi[k] = nt++; tg[cur[k]] = (ser << 12) | oi[k]; } } \
    if (oi[k] != NONE) { int a = ((k) >> 1) * 32 + ((k) & 1); \
    vstore16((uint16)(LL(a), LL(a + 2), LL(a + 4), LL(a + 6), LL(a + 8), LL(a + 10), LL(a + 12), LL(a + 14), LL(a + 16), LL(a + 18), LL(a + 20), LL(a + 22), LL(a + 24), LL(a + 26), LL(a + 28), LL(a + 30)), oi[k], wb); } }
#define PLACE(k) ((wy + ((((k) >> 1) ^ wy) & 1)) * NTX + wx + (((k) ^ wx) & 1))
#define FROM(k, T, e) (!mode && (e >> 12) == ser ? (__global const uint*)(ot + (size_t)(e & 4095) * 16) : pb + (size_t)(T) * 16)
#define TAKE(k, T, e, v) if (cur[k] != T) { cur[k] = T; oi[k] = mode ? T : (e >> 12) == ser ? e & 4095 : NONE; int a = ((k) >> 1) * 32 + ((k) & 1); \
    LL(a) = v.s0; LL(a + 2) = v.s1; LL(a + 4) = v.s2; LL(a + 6) = v.s3; LL(a + 8) = v.s4; LL(a + 10) = v.s5; LL(a + 12) = v.s6; LL(a + 14) = v.s7; \
    LL(a + 16) = v.s8; LL(a + 18) = v.s9; LL(a + 20) = v.sa; LL(a + 22) = v.sb; LL(a + 24) = v.sc; LL(a + 26) = v.sd; LL(a + 28) = v.se; LL(a + 30) = v.sf; }
// meta (16 uints per state): x y h t | - bbox0 bbox1 unread | -
// Highway: the ant has moved by the same (+-2, +-2) during rep successive periods of 104 steps.
__kernel void run(__global uint* pool, __global uint* pool2, __global uint* pool3, __global uint* meta, __global uint* own, __global uint* tag, __global uint* S, __global volatile uint* ctr,
                  __global uint* out, __global uint* outT, __global uint* outS, __global const uint* jobs, __global const uint* plist, __global const uint* thr, uint nst, uint njobs, uint joff, uint iters, uint rseed, uint np, uint C, uint ptab, uint gmin, uint bestT, uint tmax, __local uint* L) {
    uint id = get_global_id(0), lid = get_local_id(0);
    __global uint* st = S + id * 32; __global uint* ot = own + (size_t)id * MAXT * 16; __global uint* tg = tag + (size_t)id * NT;
    uint8 s0 = vload8(0, st), s1 = vload8(1, st), s2 = vload8(2, st), s3 = vload8(3, st);
    uint job = s0.s0, h = s0.s3, t = s0.s4, kc = s0.s5, lo = s0.s6, hi = s0.s7, t0 = s1.s0, slot = s1.s1, dst = s1.s2, bb0 = s1.s3, bb1 = s1.s4, ser = s1.s5, nt = s1.s6, nb = s1.s7, tl = s2.s0, U0 = s2.s1, cm = s2.s3, mode = s2.s4, rep = s3.s0; int x = s0.s1, y = s0.s2, px = s3.s1, py = s3.s2, pd = s3.s3;
    int wx = -100, wy = -100; uint dirty = 0, cur[4] = {NONE, NONE, NONE, NONE}, oi[4] = {NONE, NONE, NONE, NONE}; bool full = nt == NONE;
    for (uint it = 0; it < iters; it++) {
        if (job == NONE) {
            if (ctr[0] >= njobs) break;
            uint q = atomic_inc(ctr); if (q >= njobs) break;
            nt = 0; full = false; if (++ser >= (1u << 20)) { for (int i = 0; i < NT; i++) tg[i] = 0; ser = 1; }
            if (q < nst) { uint8 jj = vload8(q, jobs); job = q; slot = jj.s0; lo = jj.s1; hi = jj.s2; dst = jj.s3; cm = jj.s4; mode = 1 + jj.s5; }
            else { job = q - nst + joff; slot = plist[job % np]; lo = mix(job * 0x9E3779B1u ^ rseed); hi = mix(lo + 0x9E3779B9u); cm = C; mode = 0; }
            uint8 m = vload8(slot * 2, meta); x = m.s0; y = m.s1; h = m.s2; t = t0 = tl = m.s3; bb0 = m.s5; bb1 = m.s6; U0 = m.s7; nb = 0; kc = 0; rep = 0; px = x; py = y; pd = 0;
            wx = -100; dirty = 0; cur[0] = cur[1] = cur[2] = cur[3] = NONE;
        }
        if ((uint)(x - wx * 16 - 8) >= 16u || (uint)(y - wy * 16 - 8) >= 16u) {
            wx = ((x + 8) >> 4) - 1; wy = ((y + 8) >> 4) - 1; uint T0 = PLACE(0), T1 = PLACE(1), T2 = PLACE(2), T3 = PLACE(3);
            if (cur[0] != T0 && (dirty & 1)) { PUT(0) dirty &= ~1u; } if (cur[1] != T1 && (dirty & 2)) { PUT(1) dirty &= ~2u; } if (cur[2] != T2 && (dirty & 4)) { PUT(2) dirty &= ~4u; } if (cur[3] != T3 && (dirty & 8)) { PUT(3) dirty &= ~8u; }
            __global const uint* pb = PB(mode ? dst : slot); uint e0 = tg[T0], e1 = tg[T1], e2 = tg[T2], e3 = tg[T3];
            uint16 v0 = vload16(0, FROM(0, T0, e0)), v1 = vload16(0, FROM(1, T1, e1)), v2 = vload16(0, FROM(2, T2, e2)), v3 = vload16(0, FROM(3, T3, e3)); TAKE(0, T0, e0, v0) TAKE(1, T1, e1, v1) TAKE(2, T2, e2, v2) TAKE(3, T3, e3, v3)
            if (rep < 2) { bb0 = min(bb0 & 0xffff, (uint)x) | (min(bb0 >> 16, (uint)y) << 16); bb1 = max(bb1 & 0xffff, (uint)x) | (max(bb1 >> 16, (uint)y) << 16); }
        }
        bool stop = false; const bool T_ok = rep >= 5; const int ox = wx * 16 + 1, oy = wy * 16 + 1;
        for (int r = 0; r < ROUNDS; r++) if (!stop && (rep < 5 || r == 0 || T_ok)) {
        uint n = 0; bool at = false;
        for (int k = 0; k < 13; k++) {
            if (!at && (uint)(x - ox) < 30u && (uint)(y - oy) < 30u) {
                uint sh = (x & 15) << 1, v = AT(x, y), q = v >> sh;
                if (q & 2) at = true;
                else {
                    AT(x, y) = v ^ (1u << sh); dirty |= 1u << (((y >> 3) & 2) | ((x >> 4) & 1)); h = (h + 1 + ((q & 1) << 1)) & 3; n++;
                    int o = h & 1; x += o ? 2 - (int)h : 0; y += o ? 0 : (int)h - 1;
                }
            }
        }
        t += n;
        if (at) {
            if (!mode && t - tl >= gmin && nb) { uint u = U0 - nb; if (t > thr[u]) { uint i = atomic_inc(ctr + 2); if (i < CAP) vstore8((uint8)(t, job, nb, t - tl, (uint)x | ((uint)y << 16), u, h, 0), i, out); } }
            if (nb == cm) stop = true;
            else {
                int ex = h & 1 ? 0 : 1 - (int)h, ey = h & 1 ? 2 - (int)h : 0, rx = x + ex, ry = y + ey, qx = x - ex, qy = y - ey;
                uint c = colour((word(lo, hi, nb >> 3) >> ((nb & 7) << 2)) & 15, ex, ey, (AT(rx, ry) >> (((rx & 15) << 1) + 1)) & 1, (AT(qx, qy) >> (((qx & 15) << 1) + 1)) & 1, hi, ptab);
                if (mode == 2) c = (nb < 32 ? lo >> nb : hi >> (nb - 32)) & 1;
                uint sh = (x & 15) << 1; AT(x, y) = (AT(x, y) & ~(3u << sh)) | ((c ^ 1) << sh); dirty |= 1u << (((y >> 3) & 2) | ((x >> 4) & 1));
                tl = t; nb++; t++; h = (h + 1 + (c << 1)) & 3; int o = h & 1; x += o ? 2 - (int)h : 0; y += o ? 0 : (int)h - 1; kc = 0; rep = 0; px = x; py = y;
            }
        } else if (n < 13) { kc = 0; rep = 0; px = x; py = y; }
        else if (++kc == 8) {
            int dx = x - px, dy = y - py, dd = dx * 4 + dy; kc = 0; px = x; py = y; rep = (dx == 2 || dx == -2) && (dy == 2 || dy == -2) ? (dd == pd ? rep + 1 : 1) : 0; pd = dd;
        }
        }
        bool hw = rep >= 5; uint T = t - kc * 13 - rep * 104;                                     // T: at most about 200 steps too late, the exact value comes from the slower kernel
        // on a highway that has left the box of everything visited so far (and the window): nothing can stop it any more
        bool away = hw && (x > (int)(bb1 & 0xffff) + 72 || x + 72 < (int)(bb0 & 0xffff) || y > (int)(bb1 >> 16) + 72 || y + 72 < (int)(bb0 >> 16));
        bool edge = x < EDGE || y < EDGE || x >= B - EDGE || y >= B - EDGE;
        if (!mode && hw && T <= bestT) away = true;                                               // a highway that cannot become the best one: the job is given up
        if (stop || away || edge || full || t - t0 > tmax) {
            uint kind = full ? 5 : stop ? 1 : (away || (edge && hw)) ? 2 : edge ? 3 : 4;
            if (mode) {
                if (kind == 1) { if (dirty & 1) PUT(0) if (dirty & 2) PUT(1) if (dirty & 4) PUT(2) if (dirty & 8) PUT(3) vstore8((uint8)(x, y, h, t, 0, bb0, bb1, U0 - nb), dst * 2, meta); }
                vstore4((uint4)(t, kind, T, nb), job, outS);
            } else {
                if (kind == 2 && T > bestT) { uint i = atomic_inc(ctr + 3); if (i < 4096) vstore4((uint4)(T, job, nb, 0), i, outT); }
                atomic_inc(ctr + 4 + kind);
            }
            atomic_add(ctr + 12, (t - t0) >> 6); atomic_inc(ctr + 1); job = NONE;
        }
    }
    if (job != NONE) { if (dirty & 1) PUT(0) if (dirty & 2) PUT(1) if (dirty & 4) PUT(2) if (dirty & 8) PUT(3) if (full) nt = NONE; }
    vstore8((uint8)(job, x, y, h, t, kc, lo, hi), 0, st); vstore8((uint8)(t0, slot, dst, bb0, bb1, ser, nt, nb), 1, st); vstore8((uint8)(tl, U0, 0, cm, mode, 0, 0, 0), 2, st); vstore8((uint8)(rep, px, py, pd, 0, 0, 0, 0), 3, st);
}

// copies boards: pair i of the list = (slot to read, slot to write), one work item copies 8 tiles
__kernel void copy(__global uint* pool, __global uint* pool2, __global uint* pool3, __global const uint* jobs, uint n) {
    uint id = get_global_id(0), q = id / (NT / 8), b = id % (NT / 8) * 8; if (q >= n) return;
    __global const uint* s = PB(jobs[q * 8]); __global uint* d = PB(jobs[q * 8 + 3]); for (int i = 0; i < 8; i++) vstore16(vload16(b + i, s), b + i, d);
}
