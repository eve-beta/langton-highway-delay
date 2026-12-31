"""黒マスがn個以下で、どれもアリから縦横Rマス以内にある配置で、道を遅らせるものを探す(表 J(n, R) の下からの記録)。
黒マスは、アリが初めて読む順に1つずつ足す。足した黒の効果は、アリがそのマスを読んだ時刻より後にしか出ない。そこで各段では、残した配置(W個まで)すべてを通して、読まれる時刻が遅いマスから順にNEV通りほど試す。
次の段に残す配置は、道ができる歩数Tではなく「これから足せるマスがどれだけ遅い時刻に残っているか」(V, 未読のマスを読む時刻をtauで重みづけした和)で選ぶ。
使い方: python table.py 出力.json R=100 [NMAX=9 W=200000 NEV=64000000 SEG=100000 TAU=40000 KNOWN=1 SEEDS=配置のjson]
KNOWN=1 なら、3マスの段で証明済みの最長の3マス(Qunxing, To-marigi)も出発点に加える(その場合は出発点の発見者の名前も挙げる)
Tは最大で200歩ほどずれる概算なので、正確な値は ../check.py で数え直す"""
import os, sys, time, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from cl import *
NONE = 0xffffffff; U4 = np.uint32
TRIPLES = {4: [(-1, 4), (2, -3), (3, -4)], 5: [(4, -3), (5, 2), (-5, 5)], 6: [(1, -1), (6, 6), (6, -5)], 10: [(0, 8), (-5, 8), (-10, 9)], 20: [(16, 8), (-13, 4), (-7, -20)], 50: [(-29, -9), (-38, 14), (-40, 21)], 100: [(-61, -42), (-46, -36), (-85, -14)], 200: [(-149, -130), (-151, -141), (-178, -119)]}
class Tab:
    def __init__(s, out, R=100, NMAX=9, W=200000, NEV=64_000_000, SEG=100000, TAU=40000, KNOWN=1, SEEDS=None, B=0, M=0, POOL=5.0e9, GROUPS=208, LSH=5, MAXT=1024, RND=4, ITERS=1200, TMAX=6_000_000, TOP=20, SEED=1, G0=None):
        s.__dict__.update(locals()); del s.s; s.g = g = G0 or Gpu(); s.K = K = 2 * R + 1; s.B = B = B or max(512, (K + 500 + 63) // 64 * 64); s.NT = (B // 16) ** 2; per = s.NT * 64; s.M = M = M or min(4096, (K * K + 63) // 64 * 64); s.NP0 = int(2.1e9 // per); s.nslot = min(int(POOL // per), 3 * s.NP0)
        s.N = GROUPS << LSH; src = open(os.path.join(HERE, "table.cl"), encoding="utf-8").read(); opt = f"-DNP0={s.NP0} -cl-mad-enable -DB={B} -DLSH={LSH} -DMAXT={MAXT} -DROUNDS={RND} -DM={M} -DNC={NMAX}"; s.kr = []
        for kind in range(3): p = g.build(src, opt + f" -DKIND={kind}"); s.kr.append(g.kernel(p, "run")); s.kc = g.kernel(p, "copy")
        s.pool, s.pool2, s.pool3 = (g.buf(size=max(1, min(s.NP0, s.nslot - i * s.NP0)) * per) for i in range(3)); s.meta = g.buf(size=s.nslot * 64); s.JM, s.MX = 1 << 20, min(65536, int(5e8 // (M * 8)))
        s.jobs, s.res, s.ev, s.cells = g.buf(size=s.JM * 16), g.buf(size=s.JM * 16), g.buf(size=s.MX * M * 8), g.buf(size=max(s.MX, s.nslot) * NMAX * 4); s.own, s.tag = g.buf(size=s.N * MAXT * 64), g.buf(np.zeros(s.N * s.NT, U4)); S = np.zeros(s.N * 32, U4); S[::32] = NONE; s.S = g.buf(S); s.ctr = g.buf(np.zeros(16, U4)); s.time = 0.0; s.steps = 0; s.lost = 0; s.o = (B - K) // 2; s.x = s.y = s.o + R; s.best = {}; s.rng = np.random.default_rng(SEED)
    def put(s, buf, off, a): r = cl.clEnqueueWriteBuffer(s.g.q, buf, 1, off, a.nbytes, a.ctypes.data_as(P), 0, None, None); assert r == 0, r
    def board(s):
        """slot 0: the empty board"""
        B, K, o = s.B, s.K, s.o; b = np.zeros((B, B), U4); b[o:o + K, o:o + K] = 2; w = (b.reshape(B, B // 16, 16) << (2 * np.arange(16, dtype=U4))).sum(2).astype(U4); s.put(s.pool, 0, w.reshape(B // 16, 16, B // 16).transpose(0, 2, 1).reshape(-1).copy()); m = np.zeros(16, U4); m[:8] = s.x, s.y, 0, 0, 0, o | o << 16, (o + K - 1) | (o + K - 1) << 16, K * K; s.put(s.meta, 0, m)
    def go(s, kind, J, cells=None, low=0):
        n = len(J); g = s.g; u = U4; assert n <= (s.MX if kind == 1 else s.JM); t0 = time.perf_counter(); s.put(s.jobs, 0, J.astype(U4))
        if cells is not None: s.put(s.cells, 0, np.concatenate([cells.astype(U4), np.full((len(cells), s.NMAX - cells.shape[1]), NONE, U4)], 1))
        if kind == 2: g.args(s.kc, s.pool, s.pool2, s.pool3, s.jobs, u(n)); g.run(s.kc, -(-n * (s.NT // 8) // 64) * 64, 64)
        g.write(s.ctr, np.zeros(16, U4)); c = np.zeros(16, U4); k = s.kr[kind]; g.args(k, s.pool, s.pool2, s.pool3, s.meta, s.own, s.tag, s.S, s.ctr, s.res, s.ev, s.cells, s.jobs, u(n), u(s.ITERS), np.float32(s.TAU), u(low), u(s.TMAX), ((1 << s.LSH) * 256,))
        while True:
            g.run(k, s.N, 1 << s.LSH); g.read(s.ctr, c)
            if c[1] >= n: break
        r = g.read(s.res, np.zeros((n, 4), U4)); s.time += time.perf_counter() - t0; s.steps += int(c[12]) << 6; s.lost += int(c[7:10].sum()); return r
    def reads(s, a, sq):
        """first readings of squares of the window after the last black square of the state: state, place, time, number in the run"""
        n = len(sq); z = np.zeros(n, np.int64); r = s.go(1, np.stack([z, np.arange(n), z, z], 1), sq); ev = s.g.read(s.ev, np.empty((n, s.M, 2), U4)); nb = r[:, 3].astype(np.int32); own = r[:, 1].astype(np.int32); cnt = np.minimum(nb - own, s.M); cnt[r[:, 2] != 2] = 0
        row = np.repeat(np.arange(n, dtype=np.int32), cnt); first = np.r_[0, np.cumsum(cnt)[:-1]]; idx = np.repeat(nb - cnt, cnt) + (np.arange(len(row)) - np.repeat(first, cnt)).astype(np.int32); q = ev[row, idx % s.M]; return a + row, q[:, 0], q[:, 1], idx
    def save(s): json.dump({str(n): [dict(T=int(t), black=q) for t, q in v] for n, v in s.best.items()}, open(s.out, "w"))
    def rel(s, c): return [[int(q) % s.B - s.x, s.y - int(q) // s.B] for q in c]
    def run(s):
        s.board(); sq = np.zeros((1, 0), np.int32); extra = {3: [TRIPLES[r] for r in TRIPLES if r <= s.R]} if s.KNOWN else {}; room = s.nslot - 1
        if s.SEEDS:
            for f in s.SEEDS.split(","):
                for d in json.load(open(f, encoding="utf-8"))["starts"]:
                    if max(max(map(abs, c)) for c in d["black"]) <= s.R: extra.setdefault(len(d["black"]), []).append(d["black"])
        for k in range(1, s.NMAX + 1):
            tk = time.time(); W = s.W; nb = min(s.MX, s.nslot - 1); th = 0; order = s.rng.permutation(len(sq)) if len(sq) > 2 * nb else np.arange(len(sq)); kept = []; size = 0; vmin = 0; tops = []; nr = ng = ns = 0; gain = np.zeros(4)
            if len(sq) > 2 * nb: t = s.reads(0, sq[order[:nb]])[2]; want = int(s.NEV * nb / len(sq)); th = int(np.partition(t, len(t) - want)[len(t) - want]) if len(t) > want else 0     # reading time from which on squares are tried, from a sample of the states
            def cut():
                q = [np.concatenate(v) for v in zip(*kept)]; o = np.argpartition(q[0], len(q[0]) - W)[len(q[0]) - W:] if len(q[0]) > W else np.arange(len(q[0])); return [tuple(v[o] for v in q)], int(q[0][o].min()) if len(q[0]) > W else 0
            for a0 in range(0, len(sq), nb):
                me = sq[order[a0:a0 + nb]]; row, pos, tt, idx = s.reads(0, me)
                if a0 == 0 and len(sq) <= 2 * nb and len(tt) > s.NEV: th = int(np.partition(tt, len(tt) - s.NEV)[len(tt) - s.NEV])
                q = tt >= th; row, pos, tt, idx = row[q], pos[q], tt[q], idx[q]
                if not len(row): continue
                key = row.astype(np.int64) * 100000 + (tt - th) // s.SEG; first = np.nonzero(np.r_[True, key[1:] != key[:-1]])[0]; ns += len(np.unique(row)); room = s.nslot - 1
                for g0 in range(0, len(first), room):                                                     # boards in front of the first new square of every segment, then all runs from them
                    f = first[g0:g0 + room]; end = first[g0 + room] if g0 + room < len(first) else len(row); n = len(f)
                    for a in range(0, n, 16384):
                        q = slice(a, min(n, a + 16384)); us, iv = np.unique(row[f[q]], return_inverse=True); m = len(iv); r = s.go(2, np.stack([np.zeros(m, np.int64), iv, 1 + np.arange(a, a + m), idx[f[q]]], 1), me[us]); assert (r[:, 2] == 1).all() and (r[:, 0] == tt[f[q]]).all(), "a run was not repeated"
                    gid = np.zeros(end - f[0], np.int64); gid[f[1:] - f[0]] = 1; gid = np.cumsum(gid)
                    for a in range(f[0], end, s.JM):
                        e = min(end, a + s.JM); m = e - a; z = np.zeros(m, np.int64); r = s.go(0, np.stack([1 + gid[a - f[0]:e - f[0]], pos[a:e], z, z], 1)); T, V = r[:, 0], r[:, 1]; x = T.astype(np.int64) - tt[a:e]; gain += [(x > v).sum() for v in (1e5, 2e5, 3e5, 4e5)]
                        m = min(len(T), s.TOP); o = np.argpartition(T, len(T) - m)[len(T) - m:]; tops += [(int(T[i]), s.rel(np.r_[me[row[a + i]], pos[a + i]])) for i in o]; tops = sorted(tops, key=lambda v: -v[0])[:s.TOP]
                        if k < s.NMAX: rank = V; o = np.nonzero(rank > vmin)[0]; kept.append((rank[o], order[a0 + row[a + o]].astype(np.int32), pos[a + o])); size += len(o)
                        if size > max(4 * W, 20_000_000): kept, vmin = cut(); size = len(kept[0][0])
                nr += len(row); ng += len(first)
            s.best[k] = tops; par = "-"
            if k < s.NMAX: kept, _ = cut(); rank, row, pos = kept[0]; o = np.argsort(-rank.astype(np.int64), kind="stable"); o = o[rank[o] > 0]; hi, lo = int(rank[o[0]]), int(rank[o[-1]]); sq = np.concatenate([sq[row[o]], pos[o].astype(np.int32)[:, None]], 1)
            else: hi = lo = 0; sq = sq[:0]
            if k in extra:
                c = np.array([[(s.y - dy) * s.B + s.x + dx for dx, dy in q] for q in extra[k]], np.int32); r = s.go(1, np.stack([np.zeros(len(c), np.int64), np.arange(len(c)), np.zeros(len(c), np.int64), np.zeros(len(c), np.int64)], 1), c); s.best[k] = sorted(s.best[k] + [(t, [list(v) for v in q]) for t, q in zip(r[:, 0], extra[k])], key=lambda v: -int(v[0]))[:s.TOP]
                if k < s.NMAX: sq = np.concatenate([c, sq]); _, u = np.unique(np.sort(sq, 1), axis=0, return_index=True); sq = sq[np.sort(u)]
            s.save(); print(f"R {s.R} n {k}: best {s.best[k][0][0]} next {[int(v[0]) for v in s.best[k][1:4]]} | kept {len(sq)} V {hi}..{lo} | read after {th} of {ns} states, {nr} runs, boards {ng}, mean {s.steps / max(1, nr) / 1000:.0f}k steps | gain above 100k 200k 300k 400k {' '.join(f'{v / max(1, nr):.1e}' for v in gain)} | lost {s.lost} | {time.time() - tk:.0f} s (GPU {s.time:.0f} s, {s.steps / max(1e-9, s.time) / 1e9:.1f} G/s)", flush=True); s.time = 0; s.steps = 0; s.lost = 0
    def close(s):
        for q in (s.pool, s.pool2, s.pool3, s.meta, s.jobs, s.res, s.ev, s.cells, s.own, s.tag, s.S, s.ctr): cl.clReleaseMemObject(q)
if __name__ == "__main__":
    kw = {}
    for a in sys.argv[2:]: k, v = a.split("=", 1); kw[k] = v if k == "SEEDS" else float(v) if "." in v or "e" in v else int(v)
    for k in ("NEV", "W", "SEG", "TAU"): kw.update({k: int(kw[k])} if k in kw else {})
    Tab(sys.argv[1], **kw).run()
