// Runs of the ant for the table "few black squares near the ant". Boards and tiles as in search.cl: two bits per square, bit 0 = black, bit 1 = square of the window that has not been read yet,
// kept as tiles of 16 x 16 squares; every work item holds the 2 x 2 tiles around its ant in local memory.
// job = (slot, cell, dst, cm): the run starts from the board in slot. KIND 0: the square cell is black when the ant reads it for the first time, result only.
// KIND 1 and 2: the squares cells[cell * NC ...] are black (list filled up with NONE). KIND 1: the last M first readings of squares of the window are recorded (place, time); instead of V
// the number of the last reading of one of the black squares, plus 1. KIND 2: the run stops in front of reading number cm; the board is left in dst, which has to hold a copy of the
// board of slot before (kernel copy).
// result = (T, V, how it ended, number of first readings). T: beginning of the highway, at most about 200 steps too late. V = tau log(sum over the first readings after cell of exp(time / tau)): how
// good the state is for adding one more black square, because a new square only acts from the time when it is read.
#define NTX (B/16)
#define NT  (NTX*NTX)
#define NONE 0xffffffffu
#define EDGE 40
#define PB(q) ((q) < NP0 ? pool + (size_t)(q) * NT * 16 : (q) < 2 * NP0 ? pool2 + (size_t)((q) - NP0) * NT * 16 : pool3 + (size_t)((q) - 2 * NP0) * NT * 16)
#define LL(a) L[((a) << LSH) + lid]
#define AT(x, y) LL((((y) & 31) << 1) | (((x) >> 4) & 1))
#define MODE (KIND == 2)
#define PUT(k) { __global uint* wb = MODE ? PB(dst) : ot; if (oi[k] == NONE) { if (nt >= MAXT) full = true; else { oi[k] = nt++; tg[cur[k]] = (ser << 12) | oi[k]; } } \
    if (oi[k] != NONE) { int a = ((k) >> 1) * 32 + ((k) & 1); \
    vstore16((uint16)(LL(a), LL(a + 2), LL(a + 4), LL(a + 6), LL(a + 8), LL(a + 10), LL(a + 12), LL(a + 14), LL(a + 16), LL(a + 18), LL(a + 20), LL(a + 22), LL(a + 24), LL(a + 26), LL(a + 28), LL(a + 30)), oi[k], wb); } }
#define PLACE(k) ((wy + ((((k) >> 1) ^ wy) & 1)) * NTX + wx + (((k) ^ wx) & 1))
#define FROM(k, T, e) (!MODE && (e >> 12) == ser ? (__global const uint*)(ot + (size_t)(e & 4095) * 16) : pb + (size_t)(T) * 16)
#define TAKE(k, T, e, v) if (cur[k] != T) { cur[k] = T; oi[k] = MODE ? T : (e >> 12) == ser ? e & 4095 : NONE; int a = ((k) >> 1) * 32 + ((k) & 1); \
    LL(a) = v.s0; LL(a + 2) = v.s1; LL(a + 4) = v.s2; LL(a + 6) = v.s3; LL(a + 8) = v.s4; LL(a + 10) = v.s5; LL(a + 12) = v.s6; LL(a + 14) = v.s7; \
    LL(a + 16) = v.s8; LL(a + 18) = v.s9; LL(a + 20) = v.sa; LL(a + 22) = v.sb; LL(a + 24) = v.sc; LL(a + 26) = v.sd; LL(a + 28) = v.se; LL(a + 30) = v.sf; }
// meta (16 uints per state): x y h t | - bbox0 bbox1 unread | -
__kernel void run(__global uint* pool, __global uint* pool2, __global uint* pool3, __global uint* meta, __global uint* own, __global uint* tag, __global uint* S, __global volatile uint* ctr,
                  __global uint* res, __global uint* ev, __global const uint* cells, __global const uint* jobs, uint njobs, uint iters, float tau, uint low, uint tmax, __local uint* L) {
    uint id = get_global_id(0), lid = get_local_id(0);
    __global uint* st = S + id * 32; __global uint* ot = own + (size_t)id * MAXT * 16; __global uint* tg = tag + (size_t)id * NT;
    uint8 s0 = vload8(0, st), s1 = vload8(1, st), s2 = vload8(2, st), s3 = vload8(3, st);
    uint job = s0.s0, h = s0.s3, t = s0.s4, kc = s0.s5, slot = s0.s6, cell = s0.s7, t0 = s1.s0, dst = s1.s1, cm = s1.s2, bb0 = s1.s3, bb1 = s1.s4, ser = s1.s5, nt = s1.s6, nb = s1.s7, tp = s2.s0, left = s2.s1, lastown = s2.s3, rep = s3.s0;
    float A = as_float(s2.s2); int x = s0.s1, y = s0.s2, px = s3.s1, py = s3.s2, pd = s3.s3;
    int wx = -100, wy = -100; uint dirty = 0, cur[4] = {NONE, NONE, NONE, NONE}, oi[4] = {NONE, NONE, NONE, NONE}; bool full = nt == NONE;
    for (uint it = 0; it < iters; it++) {
        if (job == NONE) {
            if (ctr[0] >= njobs) break;
            uint q = atomic_inc(ctr); if (q >= njobs) break;
            nt = 0; full = false; if (++ser >= (1u << 20)) { for (int i = 0; i < NT; i++) tg[i] = 0; ser = 1; }
            uint4 jj = vload4(q, jobs); job = q; slot = jj.x; cell = jj.y; dst = jj.z; cm = jj.w;
            uint8 m = vload8(slot * 2, meta); x = m.s0; y = m.s1; h = m.s2; t = t0 = tp = m.s3; bb0 = m.s5; bb1 = m.s6; left = m.s7; nb = 0; lastown = 0; A = 0; kc = 0; rep = 0; px = x; py = y; pd = 0;
            wx = -100; dirty = 0; cur[0] = cur[1] = cur[2] = cur[3] = NONE;
        }
        if ((uint)(x - wx * 16 - 8) >= 16u || (uint)(y - wy * 16 - 8) >= 16u) {
            wx = ((x + 8) >> 4) - 1; wy = ((y + 8) >> 4) - 1; uint T0 = PLACE(0), T1 = PLACE(1), T2 = PLACE(2), T3 = PLACE(3);
            if (cur[0] != T0 && (dirty & 1)) { PUT(0) dirty &= ~1u; } if (cur[1] != T1 && (dirty & 2)) { PUT(1) dirty &= ~2u; } if (cur[2] != T2 && (dirty & 4)) { PUT(2) dirty &= ~4u; } if (cur[3] != T3 && (dirty & 8)) { PUT(3) dirty &= ~8u; }
            __global const uint* pb = PB(MODE ? dst : slot); uint e0 = tg[T0], e1 = tg[T1], e2 = tg[T2], e3 = tg[T3];
            uint16 v0 = vload16(0, FROM(0, T0, e0)), v1 = vload16(0, FROM(1, T1, e1)), v2 = vload16(0, FROM(2, T2, e2)), v3 = vload16(0, FROM(3, T3, e3)); TAKE(0, T0, e0, v0) TAKE(1, T1, e1, v1) TAKE(2, T2, e2, v2) TAKE(3, T3, e3, v3)
            if (rep < 2) { bb0 = min(bb0 & 0xffff, (uint)x) | (min(bb0 >> 16, (uint)y) << 16); bb1 = max(bb1 & 0xffff, (uint)x) | (max(bb1 >> 16, (uint)y) << 16); }
        }
        bool stop = false; const bool T_ok = rep >= 5; const int ox = wx * 16 + 1, oy = wy * 16 + 1;
        for (int r = 0; r < ROUNDS; r++) if (!stop && (rep < 5 || r == 0 || T_ok)) {
        uint n = 0;
        for (int k = 0; k < 13; k++) {
            if (!stop && (uint)(x - ox) < 30u && (uint)(y - oy) < 30u) {
                uint sh = (x & 15) << 1, v = AT(x, y), q = v >> sh, c = q & 1;
                if (q & 2) {
                    if (MODE && nb == cm) stop = true;
                    else {
                        uint pos = (uint)y * B + (uint)x, now = t + n;
                        
#if KIND == 0
                        bool mine = pos == cell;
#else
                        bool mine = false; for (int i = 0; i < NC; i++) mine |= cells[cell * NC + i] == pos;
#endif
                        if (mine) { c = 1; A = 0; lastown = nb + 1; } else A = A * exp(-(float)(now - tp) / tau) + 1.0f;
                        tp = now;
#if KIND == 1
                        vstore2((uint2)(pos, now), job * M + nb % M, ev);
#endif
                        nb++; v &= ~(3u << sh); v |= c << sh;
                    }
                }
                if (!stop) {
                    AT(x, y) = v ^ (1u << sh); dirty |= 1u << (((y >> 3) & 2) | ((x >> 4) & 1)); h = (h + 1 + (c << 1)) & 3; n++;
                    int o = h & 1; x += o ? 2 - (int)h : 0; y += o ? 0 : (int)h - 1;
                }
            }
        }
        t += n;
        if (n < 13) { kc = 0; rep = 0; px = x; py = y; }
        else if (++kc == 8) {
            int dx = x - px, dy = y - py, dd = dx * 4 + dy; kc = 0; px = x; py = y; rep = (dx == 2 || dx == -2) && (dy == 2 || dy == -2) ? (dd == pd ? rep + 1 : 1) : 0; pd = dd;
        }
        }
        bool hw = rep >= 5; uint T = t - kc * 13 - rep * 104;
        // on a highway that has left the box of everything visited so far (and the window): nothing can stop it any more
        bool away = hw && (x > (int)(bb1 & 0xffff) + 72 || x + 72 < (int)(bb0 & 0xffff) || y > (int)(bb1 >> 16) + 72 || y + 72 < (int)(bb0 >> 16));
        bool edge = x < EDGE || y < EDGE || x >= B - EDGE || y >= B - EDGE;
        if (KIND == 0 && hw && T <= low) away = true;                                             // too early to be kept: the job is given up
        if (stop || away || edge || full || t - t0 > tmax) {
            uint kind = full ? 5 : stop ? 1 : (away || (edge && hw)) ? 2 : edge ? 3 : 4;
            if (MODE && kind == 1) { if (dirty & 1) PUT(0) if (dirty & 2) PUT(1) if (dirty & 4) PUT(2) if (dirty & 8) PUT(3) vstore8((uint8)(x, y, h, t, 0, bb0, bb1, left - nb), dst * 2, meta); }
            vstore4((uint4)(kind == 2 ? T : kind == 1 ? t : 0, KIND == 1 ? lastown : A > 0 ? (uint)((float)(tp - t0) + tau * log(A)) + t0 : 0, kind, nb), job, res);
            atomic_inc(ctr + 4 + kind); atomic_add(ctr + 12, (t - t0) >> 6); atomic_inc(ctr + 1); job = NONE;
        }
    }
    if (job != NONE) { if (dirty & 1) PUT(0) if (dirty & 2) PUT(1) if (dirty & 4) PUT(2) if (dirty & 8) PUT(3) if (full) nt = NONE; }
    vstore8((uint8)(job, x, y, h, t, kc, slot, cell), 0, st); vstore8((uint8)(t0, dst, cm, bb0, bb1, ser, nt, nb), 1, st); vstore8((uint8)(tp, left, as_uint(A), lastown, 0, 0, 0, 0), 2, st); vstore8((uint8)(rep, px, py, pd, 0, 0, 0, 0), 3, st);
}

// copies boards: job i = (slot to read, -, slot to write, -), one work item copies 8 tiles
__kernel void copy(__global uint* pool, __global uint* pool2, __global uint* pool3, __global const uint* jobs, uint n) {
    uint id = get_global_id(0), q = id / (NT / 8), b = id % (NT / 8) * 8; if (q >= n) return;
    __global const uint* s = PB(jobs[q * 4]); __global uint* d = PB(jobs[q * 4 + 2]); for (int i = 0; i < 8; i++) vstore16(vload16(b + i, s), b + i, d);
}
