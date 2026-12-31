"""Checks the starts of Langton's ant in the folder certificates (Python 3, standard library only).

    python check.py                                  all certificates
    python check.py certificates/window-200x200.json one of them

The files use the shared format of https://github.com/oliverboersma/langtons-ant-4x4/blob/main/certificates/FORMAT.md :
x grows to the east, y to the north, heading 0 = north, white = turn right, black = turn left, then flip the square and step forward.
T is the number of moves before the highway begins, shift is how far the ant moves in 104 moves from then on.

For each start the program walks T - 1 moves and then applies the test of the format:
  1. after 104 more moves the heading is the same and the ant has moved by shift;
  2. the board before and the board after these 104 moves, moved back by shift, agree on every square that the ant
     will read from then on (the squares of the 104 moves, moved by 0, 1, 2, ... times shift).
If both hold, the same 104 moves repeat forever. The test has to fail after T - 1 moves and to pass after T moves,
so the highway begins exactly at T.
"""
import glob
import json
import os
import sys
import time

N = 4096                      # the board is N x N squares with the ant in the middle
STEP = (N, 1, -N, -1)         # north, east, south, west


def walk(board, p, h, moves, read=None):
    """makes the moves on the board and returns the new place and heading; read collects the squares that are read"""
    while moves:
        n = min(moves, 1000)
        x, y = p % N, p // N
        if not (1100 < x < N - 1100 and 1100 < y < N - 1100):
            raise OverflowError("the ant leaves the board of the program")
        for _ in range(n):
            if read is not None:
                read.append(p)
            c = board[p]
            board[p] = c ^ 1
            h = (h + 1 + 2 * c) & 3
            p += STEP[h]
        moves -= n
    return p, h


def on_highway(board, p, h, shift):
    """the test of the format for the board, which is not changed"""
    after = bytearray(board)
    read = []
    q, k = walk(after, p, h, 104, read)
    dx, dy = shift
    if k != h or (abs(dx), abs(dy)) != (2, 2) or q != p + dx + dy * N:
        return False
    for s in set(read):
        x, y = s % N, s // N
        while 2 <= x < N - 2 and 2 <= y < N - 2:
            if board[y * N + x] != after[(y + dy) * N + x + dx]:
                return False
            x += dx
            y += dy
    return True


def check(name):
    with open(name, encoding="utf-8") as f:
        d = json.load(f)
    black = {tuple(b) for b in d["black"]}
    mid = N // 2
    board = bytearray(N * N)
    for x, y in black:
        board[(mid + y) * N + mid + x] = 1
    ax, ay = d["ant"]
    p, h, T = (mid + ay) * N + mid + ax, d["heading"], d["T"]
    t0 = time.time()
    early = False
    if T:
        p, h = walk(board, p, h, T - 1)
        early = on_highway(board, p, h, d["shift"])
        p, h = walk(board, p, h, 1)
    good = on_highway(board, p, h, d["shift"]) and not early and len(black) == len(d["black"])
    xs, ys = [b[0] for b in black] + [ax], [b[1] for b in black] + [ay]
    far = max([max(abs(x - ax), abs(y - ay)) for x, y in black] or [0])
    print(f"{'ok   ' if good else 'WRONG'} {os.path.basename(name):24} T = {T:>11,}  black squares {len(black):>6,}  "
          f"box with the ant {max(xs) - min(xs) + 1} x {max(ys) - min(ys) + 1}, farthest {far}  ({time.time() - t0:.0f} s)", flush=True)
    return good


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    names = sys.argv[1:] or sorted(glob.glob(os.path.join(here, "certificates", "*.json")), key=os.path.getsize)
    results = []
    for n in names:
        try:
            results.append(check(n))
        except OverflowError as e:
            print(f"WRONG {os.path.basename(n):24} {e}", flush=True)
            results.append(False)
    print(f"{sum(results)} of {len(results)} starts are correct")
    sys.exit(not all(results))
