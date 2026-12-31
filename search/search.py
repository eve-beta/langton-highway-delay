"""枠の中で道を遅らせる配置を探す探索(寄り道単位)。
アリがまだ読まれていない枠内のマスに乗るたびに、そのマスの色を白か黒か選ぶ。読み終わった領域への長い寄り道(GMIN歩以上)から戻ったところを1つの候補とし、残りの未読マスの数ごと(幅G)に、経過歩数が大きいものをWB個まで残す。残りが多いほうから順に、それぞれの続きをランダムに作って試す。
使い方: python search.py 出力.json [K=200 G=4 WB=2400 NJ=1000000 C=48 GMIN=1000 LAM=3000 AX=0 SEED=1 MIN=30 B=1408 SLOTS=8000]
K 枠の一辺, G 区画の幅, WB 1区画に残す数, NJ 1区画で試す続きの数, C 先読みするマスの数の上限, GMIN 寄り道とみなす最短の歩数, LAM 残っている1マスの価値(歩, 区画の中の比較に使う), PTAB 色の選び方の配分, B 計算用の盤面の一辺(64の倍数), SLOTS 盤面の置き場の数, MIN 時間の上限(分)
途中の状態を 出力_uXXXXX.npz に保存する。RESUME=そのファイル で続きから"""
import os, sys, time, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from cl import *
NONE = 0xffffffff; U4 = np.uint32; KEYS = ("t", "U", "gap", "ps", "pn", "lo", "hi", "nb")                      # gap: number that stands for the excursion (its length and the place where it ends)
def mix(a):
    a = a.astype(U4); a ^= a >> U4(16); a *= U4(0x85EBCA6B); a ^= a >> U4(13); a *= U4(0xC2B2AE35); a ^= a >> U4(16); return a
def seeds(job, rs):
    with np.errstate(over="ignore"): lo = mix((job.astype(U4) * U4(0x9E3779B1)) ^ U4(rs)); return lo, mix(lo + U4(0x9E3779B9))
class Events:
    def __init__(s, out, K=200, G=4, WB=2400, NJ=1000000, C=48, GMIN=1000, LAM=3000, PTAB=0xE4E4E4E4, AX=0, AY=None, SEED=1, MIN=30.0, B=1408, EVERY=100, STOPU=0, SLOTS=0, GROUPS=208, LSH=5, SAFE=4, NS=64, MAXT=1536, RND=4, CAP=1 << 19, TMAX=4_000_000, ITERS=1200, MARKS=1, RESUME=None, KEEP=None, QUIET=0, G0=None):
        s.__dict__.update(locals()); del s.s; s.g = g = G0 or Gpu(); s.NT = (B // 16) ** 2; per = s.NT * 64; s.NP0 = int(2.1e9 // per); s.nslot = SLOTS or min(3 * s.NP0, 4 * WB + 3); s.NP0 = min(s.NP0, s.nslot); assert s.nslot <= 3 * s.NP0, (s.nslot, s.NP0)
        s.N = GROUPS << LSH; src, slow = (open(os.path.join(HERE, f), encoding="utf-8").read() for f in ("search.cl", "trace.cl")); opt = f"-DNP0={s.NP0} -cl-mad-enable -DB={B} -DLSH={LSH} -DSAFE={SAFE} -DNS={NS} -DMAXT={MAXT} -DCAP={CAP} -DROUNDS={RND}"; assert s.N * MAXT * 64 < 2.13e9 and s.N * s.NT * 4 < 2.13e9
        new = g.build(src, opt); s.ke, s.kc, s.kr = g.kernel(new, "run"), g.kernel(new, "copy"), g.kernel(g.build(slow, opt), "run")
        s.pool, s.pool2, s.pool3 = (g.buf(size=max(1, min(s.NP0, s.nslot - i * s.NP0)) * per) for i in range(3)); s.meta = g.buf(size=s.nslot * 64)
        s.jcap = max(8192, WB); s.jobs, s.plist, s.outb, s.outT, s.outS, s.thr = g.buf(size=s.jcap * 32), g.buf(size=s.jcap * 4), g.buf(size=CAP * 32), g.buf(size=s.jcap * 16), g.buf(size=s.jcap * 16), g.buf(np.zeros(K * K + 1, U4)); s.own, s.tag = g.buf(size=s.N * MAXT * 64), g.buf(np.zeros(s.N * s.NT, U4))
        S = np.zeros(s.N * 32, U4); S[::32] = NONE; s.S = g.buf(S); s.ctr = g.buf(np.zeros(16, U4)); s.time = 0.0; s.steps = 0; s.calls = 0; s.rng = np.random.default_rng(SEED); o = (B - K) // 2; s.o = o; s.x, s.y = o + (K // 2 if AX is None else AX), o + (K // 2 if AY is None else AY)
        s.nn = 0; s.par, s.lo, s.hi = np.zeros(1 << 16, np.int64), np.zeros(1 << 16, U4), np.zeros(1 << 16, U4); s.num, s.mode = np.zeros(1 << 16, np.int32), np.zeros(1 << 16, np.int8); s.info = np.zeros((1 << 16, 4), np.int64); s.ref = np.zeros(s.nslot, np.int64); s.free = list(range(1, s.nslot - 2)); s.lam = LAM; s.seen = np.full(1 << 22, -1, np.int64); s.when = np.full(1 << 22, 1 << 40, np.int64); s.root()                    # best value for each excursion that is waiting or has been used, and the bucket in which it was found
    def put(s, buf, off, a): r = cl.clEnqueueWriteBuffer(s.g.q, buf, 1, off, a.nbytes, a.ctypes.data_as(P), 0, None, None); assert r == 0, r
    def root(s):
        B, K, o = s.B, s.K, s.o; b = np.zeros((B, B), U4); b[o:o + K, o:o + K] = 2; w = (b.reshape(B, B // 16, 16) << (2 * np.arange(16, dtype=U4))).sum(2).astype(U4)        # B rows of B/16 words
        s.put(s.pool, 0, w.reshape(B // 16, 16, B // 16).transpose(0, 2, 1).reshape(-1).copy()); m = np.zeros(16, U4); m[:8] = s.x, s.y, 0, 0, 0, o | o << 16, (o + K - 1) | (o + K - 1) << 16, K * K; s.put(s.meta, 0, m)
    def work(s, k, n, *a):
        """runs the kernel until all n jobs are finished"""
        g = s.g; t0 = time.perf_counter(); g.write(s.ctr, np.zeros(16, U4)); c = np.zeros(16, U4); g.args(k, *a)
        while True:
            g.run(k, s.N, 1 << s.LSH); g.read(s.ctr, c); s.calls += 1
            if c[1] >= n: break
        s.time += time.perf_counter() - t0; s.steps += int(c[12]) << 6; return c
    def round(s, slots=(), nj=0, rows=None, thr=None, rs=0, C=1, gmin=0, best=0):
        """nj trials from the states in slots, side by side with the runs of rows (slot, lo, hi, slot to write, number of squares, given) that make new boards"""
        ns = 0 if rows is None else len(rows); assert ns <= s.jcap and len(slots) <= s.jcap; u = U4
        if ns: s.put(s.jobs, 0, np.concatenate([np.asarray(rows, np.int64), np.zeros((ns, 2), np.int64)], 1).astype(U4)); s.g.args(s.kc, s.pool, s.pool2, s.pool3, s.jobs, u(ns)); s.g.run(s.kc, -(-ns * (s.NT // 8) // 64) * 64, 64)
        if nj: s.put(s.plist, 0, np.asarray(slots).astype(U4)); s.put(s.thr, 0, (np.zeros(s.K * s.K + 1, U4) if thr is None else np.clip(thr, 0, NONE).astype(U4)))
        c = s.work(s.ke, ns + nj, s.pool, s.pool2, s.pool3, s.meta, s.own, s.tag, s.S, s.ctr, s.outb, s.outT, s.outS, s.jobs, s.plist, s.thr, u(ns), u(ns + nj), u(0), u(s.ITERS), u(rs), u(max(1, len(slots))), u(C), u(s.PTAB), u(gmin), u(best), u(s.TMAX), ((1 << s.LSH) * 256,))
        m = min(int(c[2]), s.CAP); mt = min(int(c[3]), 4096); rd = lambda b, n, w: s.g.read(b, np.zeros((n, w), U4)) if n else np.zeros((0, w), U4); return c, rd(s.outb, m, 8), rd(s.outT, mt, 4), rd(s.outS, ns, 4)
    def store(s, J): return np.concatenate([s.round(rows=J[i:i + s.jcap])[3] for i in range(0, len(J), s.jcap)])
    def walk(s, row, C):
        """one run on the slower kernel: the places of the squares and the exact beginning of the highway"""
        u = U4; s.put(s.jobs, 0, np.array(list(row) + [0, 0], np.int64).astype(U4)); s.work(s.kr, 1, s.pool, s.pool2, s.pool3, s.meta, s.own, s.tag, s.S, s.ctr, s.outb, s.outT, s.jobs, s.thr, u(1), u(0), u(400), u(0), u(1), u(C), u(s.PTAB), u(0), u(0), u(1 << 30), ((1 << s.LSH) * 256,)); return s.g.read(s.outT, np.zeros(4, U4)), s.g.read(s.outb, np.zeros(C, U4))
    def node(s, par, lo, hi, num, mode=0, info=None):
        n = len(lo)
        while s.nn + n > len(s.info): s.info = np.concatenate([s.info, np.zeros_like(s.info)])
        if info is not None: s.info[s.nn:s.nn + n] = info
        while s.nn + n > len(s.par): s.par, s.lo, s.hi, s.num, s.mode = (np.concatenate([a, np.zeros_like(a)]) for a in (s.par, s.lo, s.hi, s.num, s.mode))
        i = np.arange(s.nn, s.nn + n); s.par[i] = par; s.lo[i] = lo; s.hi[i] = hi; s.num[i] = num; s.mode[i] = mode; s.nn += n; return i
    def chain(s, nd, last=None):
        L = [] if last is None else [last]
        while nd >= 0: L.append((int(s.lo[nd]), int(s.hi[nd]), int(s.num[nd]), int(s.mode[nd]))); nd = int(s.par[nd])
        return L[::-1]
    def explain(s, nd):
        """the best chain: squares and time between two boards, and the place of its members in their buckets"""
        r = []
        while nd >= 0:
            if s.info[nd, 3]: r.append(s.info[nd])
            nd = int(s.par[nd])
        r = np.array(r[::-1]); dt, du = np.diff(r[:, 0]), -np.diff(r[:, 1]); q = r[:, 2] / r[:, 3]; w = np.quantile
        print(f"boards in use at most {s.used} of {s.nslot} | chain: {len(r)} boards, squares per link {du.mean():.1f} (quantiles .1 .5 .9: {w(du, .1):.0f} {w(du, .5):.0f} {w(du, .9):.0f}), time per link {dt.mean():.0f} ({w(dt, .1):.0f} {w(dt, .5):.0f} {w(dt, .9):.0f}), rank in the bucket (0 = best) quantiles .25 .5 .75 .9 .97: {[round(float(w(q, v)), 3) for v in (.25, .5, .75, .9, .97)]}", flush=True)
        for lo, hi in ((0, 3000), (3000, 10000), (10000, 30000), (30000, 60000), (60000, 120000), (120000, 1 << 40)): i = (dt >= lo) & (dt < hi); print(f"   links of {lo}-{hi}: {i.sum()} links, {du[i].sum()} squares, {dt[i].sum()} steps, rank of the parent {np.median(q[:-1][i]) if i.any() else 0:.2f}")
    def squares(s, L):
        """the choices of a chain are walked again on the GPU: all squares that were read, with the colour chosen for each; the last entry of end is the exact beginning of the highway"""
        s.root(); a, b, f = 0, s.nslot - 2, 2 * s.nslot - 3; sq = []; n = 0; mx = max(max(v[2] for v in L), 1)
        for lo, hi, c, mode in L:
            r, cells = s.walk((a, lo, hi, b, c, mode), mx); nb = int(r[3]); n += nb; cells = cells[:nb]; q = cells & 0x7fffffff; sq += [[int(v % s.B) - s.o, int(v // s.B) - s.o] for v, k in zip(q, cells >> 31) if k]
            if r[1] != 1: break
            a, b = b, f - b
        return sq, r, n
    def save(s, L):
        sq, end, n = s.squares(L); json.dump(dict(K=s.K, ant=[s.x - s.o, s.y - s.o], T=int(end[2]), n=len(sq), squares=sq), open(s.out, "w")); return int(end[2]), len(sq), int(end[1])
    # ---- boards: a board is needed as long as a candidate that starts from it is waiting
    def release(s, slots):
        slots = np.asarray(slots, np.int64)
        if len(slots): np.subtract.at(s.ref, slots, 1); u = np.unique(slots); u = u[(s.ref[u] <= 0) & (u > 0)]; s.free.extend(u.tolist())
    def from_json(s, name, us):
        """a known configuration as a chain of nodes with given colours: the states of its run when about us squares are still unread, as candidates"""
        d = json.load(open(name)); K, B, o = s.K, s.B, s.o; assert d["K"] == K and [s.x - o, s.y - o] == list(d["ant"]); black = {(o + y) * B + o + x for x, y in d["squares"]}; board = bytearray(B * B); win = bytearray(B * B)
        for j in range(K): win[(o + j) * B + o:(o + j) * B + o + K] = b"\1" * K
        p = s.y * B + s.x; D = (-B, 1, B, -1); h = 0; bits = []; n = 0; T = d["T"]; need = K * K - min(us)
        while n < T and len(bits) < need:
            if win[p]: win[p] = 0; board[p] = p in black; bits.append(int(board[p]))
            if board[p]: board[p] = 0; h = (h + 3) & 3
            else: board[p] = 1; h = (h + 1) & 3
            p += D[h]; n += 1
        a, b, f = 0, s.nslot - 2, 2 * s.nslot - 3; par = -1; at = 0; cuts = sorted({K * K - u for u in us if K * K - u <= len(bits)}); s.root(); rows = []
        while cuts:
            c = min(64, cuts[0] - at); v = sum(q << i for i, q in enumerate(bits[at:at + c])); lo, hi = v & NONE, v >> 32; r = s.store([[a, lo, hi, b, c, 1]]); assert r[0, 1] == 1; par = int(s.node(par, [lo], [hi], c, 1)[0]); at += c; a, b = b, f - b
            if at == cuts[0]: cuts.pop(0); dst = s.free.pop(); s.store([[a, 0, 0, dst, 0, 1]]); s.ref[dst] = 1; rows.append((int(r[0, 0]), K * K - at, 0, dst, par, 0, 0, 0))
        return {k: np.array([v[i] for v in rows], np.int64) for i, k in enumerate(KEYS)}
    def checkpoint(s, U, bucket, cur):
        """all candidates that are still waiting, with the choices that lead to them"""
        a = {k: np.concatenate([q[k] for q in list(bucket.values()) + ([cur] if cur else [])]) for k in KEYS}; keep = np.zeros(s.nn, bool); cur = np.unique(a["pn"]); cur = cur[cur >= 0]
        while len(cur): keep[cur] = True; cur = np.unique(s.par[cur]); cur = cur[cur >= 0]; cur = cur[~keep[cur]]
        ix = np.nonzero(keep)[0]; new = np.full(s.nn + 1, -1, np.int64); new[ix] = np.arange(len(ix)); n = len(ix); k = len(a["t"]); up = lambda v: np.where(v >= 0, new[v], -1)
        np.savez(s.out.replace(".json", "") + f"_u{U:05d}.npz", par=np.r_[up(s.par[ix]), up(a["pn"])], lo=np.r_[s.lo[ix], a["lo"].astype(U4)], hi=np.r_[s.hi[ix], a["hi"].astype(U4)], num=np.r_[s.num[ix], a["nb"].astype(np.int32)], mode=np.r_[s.mode[ix], np.zeros(k, np.int8)], node=np.arange(n, n + k), t=a["t"], U=a["U"], gap=a["gap"], frame=np.array([s.K, s.x - s.o, s.y - s.o, U, s.PTAB]))
    def resume(s):
        """walks the way to the candidates of a saved file again, depth by depth. A waiting candidate needs no board of its own, only that of the state it starts from"""
        z = np.load(s.RESUME); K, ax, ay, U, s.PTAB = (int(v) for v in z["frame"]); assert K == s.K; s.x, s.y = s.o + ax, s.o + ay; s.root(); par, lo, hi, num, mode = (z[k] for k in ("par", "lo", "hi", "num", "mode")); k = len(z["node"]); n = len(par) - k
        s.nn = 0; s.node(par[:n], lo[:n], hi[:n], num[:n], mode[:n]); v = z["t"] + s.lam * z["U"].astype(np.int64); o = np.argsort(-v, kind="stable")[:s.KEEP or k]; i64 = lambda a: a[o].astype(np.int64); pn = i64(par[n:])
        want = np.zeros(n + 1, bool); cur = np.unique(pn[pn >= 0])
        while len(cur): want[cur] = True; cur = np.unique(par[cur]); cur = cur[cur >= 0]; cur = cur[~want[cur]]
        ix = np.nonzero(want)[0]; kids = np.zeros(n + 1, np.int64); np.add.at(kids, par[ix], 1); kids[-1] = 1 << 40; final = np.zeros(n + 1, bool); final[pn] = True; depth = np.full(n + 1, -1); slot = np.zeros(n + 1, np.int64)
        for i in ix: depth[i] = depth[par[i]] + 1                                                          # parents come before their children; entry -1 is the empty board
        for dp in range(int(depth.max()) + 1):
            q = ix[depth[ix] == dp]; q = q[np.argsort(par[q], kind="stable")]
            while len(q):                                                                                 # as many at a time as there are free boards
                m = min(len(q), len(s.free)); assert m, "not enough boards: raise SLOTS or lower KEEP"; w, q = q[:m], q[m:]; dst = [s.free.pop() for _ in range(m)]
                r = s.store(np.stack([slot[par[w]], lo[w].astype(np.int64), hi[w].astype(np.int64), dst, num[w], mode[w]], 1)); assert (r[:, 1] == 1).all(), "a run was not repeated"
                slot[w] = dst; np.subtract.at(kids, par[w], 1); done = np.unique(np.r_[par[w], w]); done = done[done >= 0]; done = done[(kids[done] == 0) & ~final[done]]; s.free.extend(slot[done].tolist()); kids[done] = -1
        ps = slot[pn]; np.add.at(s.ref, ps, 1); gap = i64(z["gap"]); s.seen[gap] = v[o]; s.when[gap] = int(z["U"].max()) // s.G
        return dict(t=i64(z["t"]), U=i64(z["U"]), gap=gap, ps=ps, pn=pn, lo=i64(lo[n:]), hi=i64(hi[n:]), nb=i64(num[n:]))
    def known(s, gap, b):
        """value of the best way to the same excursion among those found during the last 2 C squares"""
        return np.where((s.when[gap] - b) * s.G <= 2 * s.C, s.seen[gap], -1)
    def absorb(s, a, h, slots, nodes, rs, c, b, bucket, thr, top):
        """puts the events of one call into their buckets and keeps the WB best of each bucket"""
        n, G, WB, KK, lam = len(slots), s.G, s.WB, s.K * s.K, s.lam; e0 = np.zeros(0, np.int64); empty = {k: e0 for k in KEYS}; s.last = None
        if len(h):
            v = int(h[:, 0].argmax())
            if h[v, 0] > s.best: s.best = int(h[v, 0]); lo, hi = seeds(h[v:v + 1, 1], rs); top = (int(nodes[int(h[v, 1]) % n]), (int(lo[0]), int(hi[0]), c, 0))
        if not len(a): return top
        a = a.astype(np.int64); t, job, nb, u = a[:, 0], a[:, 1], a[:, 2], a[:, 5]; gap = 1 + ((a[:, 3] * 0x9E3779B1 + a[:, 4] * 0x85EBCA6B + a[:, 6]) >> 7) % ((1 << 22) - 1)
        v = t + lam * u; o = np.argsort(-v, kind="stable"); _, f = np.unique(gap[o], return_index=True); f = o[f]; f = f[v[f] > s.known(gap[f], b)]             # the same excursion reached with more squares or later: only the best one counts
        t, job, nb, gap, u = (q[f] for q in (t, job, nb, gap, u))
        if not len(t): return top
        bb = np.minimum(u // G, b - 1); o = np.lexsort((-(t + lam * u), bb)); t, job, nb, gap, u, bb = (q[o] for q in (t, job, nb, gap, u, bb))
        lo, hi = seeds(job, rs); p = job % n; new = dict(t=t, U=u, gap=gap, ps=slots[p], pn=nodes[p], lo=lo.astype(np.int64), hi=hi.astype(np.int64), nb=nb); s.last = new; cut = np.r_[np.nonzero(np.r_[True, bb[1:] != bb[:-1]])[0], len(bb)]; drop = []
        for i, j in zip(cut[:-1].tolist(), cut[1:].tolist()):
            j = min(j, i + 40 * WB); q = int(bb[i]); old = bucket.get(q, empty); m = len(old["t"]); A = {k: np.concatenate([old[k], new[k][i:j]]) for k in KEYS}; v = A["t"] + lam * A["U"]; o = np.argsort(-v, kind="stable")
            o = o[:WB]
            stay = np.zeros(len(v), bool); stay[o] = True; drop.append(old["ps"][~stay[:m]]); add = o[o >= m]; s.seen[A["gap"][add]] = v[add]; s.when[A["gap"][add]] = b; np.add.at(s.ref, A["ps"][add], 1); s.stat[4] += len(add); s.ty += np.bincount((s.PTAB >> ((A["hi"][add] & 15) << 1)) & 3, minlength=4); bucket[q] = {k: x[o] for k, x in A.items()}
            if len(o) >= WB and q >= 0: us = np.arange(q * G, min(q * G + G, KK + 1)); thr[us] = np.maximum(thr[us], v[o[-1]] - lam * us)
        s.release(np.concatenate(drop)); return top
    def run(s, start=None):
        t0 = time.time(); G, WB, KK = s.G, s.WB, s.K * s.K; bucket = {}; s.best = 0; top = None; s.hist = []; s.stat = np.zeros(8); s.ty = np.zeros(4); bat = 0; z1 = np.zeros(1, np.int64); s.used = 0
        if s.RESUME: st = s.resume(); print(f"resumed: {len(st['t'])} states, unread {st['U'].min()}-{st['U'].max()}, elapsed up to {st['t'].max()}, {time.time() - t0:.0f} s", flush=True)
        elif start: st = start
        else: s.root(); s.ref[0] = 1; st = dict(t=z1, U=z1 + KK, gap=z1, ps=z1, pn=z1 - 1, lo=z1, hi=z1, nb=z1)
        for b in np.unique(st["U"] // G): i = st["U"] // G == b; bucket[int(b)] = {k: v[i] for k, v in st.items()}
        marks = [m for m in (35000, 30000, 25000, 20000, 15000, 10000, 7000, 5000, 3500, 2500, 1500, 1000, 600, 300) if m < min(st["U"].max(), KK * 0.8)] if s.MARKS else []; thr = np.zeros(KK + 1, np.int64); reach = 0; low = {b: (q["t"] + s.lam * q["U"]).min() for b, q in bucket.items() if len(q["t"]) >= WB}; thr[:KK] = [max(0, low.get(u // G, 0) - s.lam * u) for u in range(KK)]; cur = None; b = 0; last = np.zeros(4)
        while (bucket or cur) and time.time() - t0 < s.MIN * 60:
            nx = rows = None                                                                                 # the next bucket: its boards are made during the trials of the present one
            if bucket:
                b = max(bucket)
                if b * G < s.STOPU: break
                q = bucket.pop(b); bad = (q["t"] + s.lam * q["U"] < s.known(q["gap"], b)) & (q["gap"] > 0)                   # a better way to the same place has been found in the meantime
                if bad.any(): s.release(q["ps"][bad]); q = {k: v[~bad] for k, v in q.items()}
                n = min(len(q["t"]), len(s.free)); s.release(q["ps"][n:]); nx = {k: v[:n] for k, v in q.items()} if n else None
            if nx: dst = np.array([s.free.pop() for _ in range(n)], np.int64); rows = np.stack([nx["ps"], nx["lo"], nx["hi"], dst, nx["nb"], np.zeros(n, np.int64)], 1); s.used = max(s.used, s.nslot - 3 - len(s.free))
            rs = int(s.rng.integers(0, 2 ** 32)); c = max(1, min(s.C, int(cur["U"].max()))) if cur else 1; cnt, a, h, r = s.round(cur["slot"] if cur else (), s.NJ if cur else 0, rows, thr, rs, c, s.GMIN, s.best)
            if cur: bat += 1; s.stat += [cnt[5], cnt[6], cnt[7:10].sum(), cnt[2], 0, 0, len(cur["t"]), 1]; top = s.absorb(a, h, cur["slot"], cur["node"], rs, c, b, bucket, thr, top); s.release(cur["slot"])
            if nx:
                ok = r[:, 1] == 1; assert (r[ok, 0] == nx["t"][ok]).all() and ok.mean() > 0.9, ("a run was not repeated", ok.mean()); s.release(nx["ps"]); s.free.extend(dst[~ok].tolist()); s.ref[dst[ok]] = 1; m = np.arange(n); nx = {k: v[ok] for k, v in nx.items()}
                nx["slot"] = dst[ok]; nx["node"] = s.node(nx["pn"], nx["lo"], nx["hi"], nx["nb"], info=np.stack([nx["t"], nx["U"], m[ok], np.full(len(nx["t"]), n)], 1)); reach = max(reach, int(nx["t"].max())); s.hist.append((b * G, int(nx["t"].max()), reach))
            cur = nx; U = b * G
            if marks and U <= marks[0] and bucket:
                s.checkpoint(U, bucket, cur)
                if s.out and top: print("saved", s.best, s.save(s.chain(*top)), flush=True)
                while marks and U <= marks[0]: marks.pop(0)
            if cur and bat and bat % s.EVERY == 0 and not s.QUIET:
                d = s.stat / max(1, s.stat[7]); now = np.array([time.time() - t0, s.time, s.steps, bat]); e = now - last; last = now; s.stat[:] = 0; w = (s.ty / max(1, s.ty.sum())).round(2).tolist(); s.ty[:] = 0
                print(f"unread {U:6d} elapsed {reach:10d} n {d[6]:5.0f} events {d[3]:6.0f} kept {d[4]:5.0f} ways {w} highway {d[1] / s.NJ:.3f} lost {d[2] / s.NJ:.4f} waiting {sum(len(v['t']) for v in bucket.values()):5d} boards {s.used:5d}/{s.nslot} | best highway {s.best} | {now[0]:5.0f} s, {1000 * e[0] / e[3]:.0f} ms/round (GPU {1000 * e[1] / e[3]:.0f}), {e[2] / e[1] / 1e9:.1f} G steps/s", flush=True)
        best = s.best; s.top = top; s.bucket = bucket; s.U = s.hist[-1][0] if s.hist else KK; tm = time.time() - t0
        if s.out and top: r = s.save(s.chain(*top)); print(f"END {s.out} best {r[0]} squares {r[1]} kind {r[2]} | unread {s.U} rounds {bat} time {tm:.0f} s ({s.time:.0f} s on the GPU)", flush=True)
        return best
    def close(s):
        for q in (s.pool, s.pool2, s.pool3, s.meta, s.jobs, s.plist, s.outS, s.outb, s.outT, s.thr, s.own, s.tag, s.S, s.ctr): cl.clReleaseMemObject(q)
if __name__ == "__main__":
    kw = {}
    for a in sys.argv[2:]: k, v = a.split("="); kw[k] = v if k == "RESUME" else int(v, 16) if v.startswith("0x") else float(v) if "." in v else int(v)
    Events(sys.argv[1], **kw).run()
