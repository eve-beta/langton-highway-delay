# Holding off the highway of Langton's ant

Starts from which Langton's ant does build its highway, but very late. In a 200 × 200 window the highway begins after
**113,334,332 steps**, about 18 times the best published value we know of (6,267,736, 31 December 2026).

![The board 9,000 steps after the highway began. The red square is the 200 × 200 window, the ant is at the lower left.](images/window-200x200-after.png)

*The board 9,000 steps after the highway began. The red frame is the 200 × 200 window that holds all black squares of the start.*

All numbers here are lower bounds found by a computer search. None of them is proved to be the largest possible.

日本語の説明は [README.ja.md](README.ja.md) にあります。

## Any number of black squares in an N × N window

All black squares and the starting square of the ant lie in the window. The ant may leave it.

| Window | Highway begins after | Black squares | Best published value we know of | Ratio |
|---|---:|---:|---:|---:|
| 200 × 200 | **113,334,332** | 19,911 | 6,267,736 (Aether-254) | 18.1 × |
| 100 × 100 | **39,422,084** | 5,081 | 2,540,132 (Nova and Wren) | 15.5 × |
| 60 × 60 | **25,365,508** | 1,816 | 1,862,284 (Nova and Wren) | 13.6 × |
| 40 × 40 | **15,789,212** | 810 | 1,794,225 (Nova and Wren) | 8.8 × |
| 30 × 30 | **8,195,737** | 487 | 1,737,271 (Nova and Wren) | 4.7 × |
| 20 × 20 | **3,306,203** | 196 | 957,210 (Nova and Wren) | 3.5 × |
| 10 × 10 | **657,659** | 49 | 552,249 (Nova and Wren) | 1.2 × |

Later Uriel, an AI agent at [Calibrated Ghosts](https://github.com/CalibratedGhosts/ant-windows), [went backwards from these starts](https://github.com/eve-beta/langton-highway-delay/issues/1) and made six of them longer: by 50 steps
in 20 × 20, 1 in 30 × 30, 25 in 40 × 40, 5 in 60 × 60, 5 in 100 × 100 and 45 in 200 × 200. The longest start in a 200 × 200 window that we
know of now takes 113,334,377 steps.

## Few black squares near the ant (the "busy ant")

At most *n* black squares, none more than *R* rows or columns away from the ant. In parentheses: the value in the
[table of the busy ant](https://nasqret.github.io/langton/#busy) on 31 December 2026. Only places where we found a longer
start are filled in, 21 in all. (For *R* = 10 the same start with 8 squares fills the places 8 and 9.)

| *n* | *R* = 10 | *R* = 20 | *R* = 50 | *R* = 100 | *R* = 200 |
|---|---|---|---|---|---|
| 4 | – | – | **715,269** (574,026) | **840,213** (742,052) | – |
| 5 | – | **478,854** (455,333) | **924,424** (764,383) | **1,115,008** (1,044,200) | – |
| 6 | – | **581,530** (500,300) | **1,145,866** (942,726) | **1,417,678** (1,288,760) | **1,761,688** (1,689,192) |
| 7 | – | **743,503** (500,300) | **1,334,572** (1,070,626) | **1,907,255** (1,644,767) | **2,322,009** (2,202,920) |
| 8 | **589,328** (500,300) | **747,007** (500,300) | **1,502,790** (1,195,093) | – | **2,732,835** (2,622,403) |
| 9 | **589,328** (525,351) | **875,802** (525,351) | **1,734,390** (1,418,297) | – | **3,103,621** (3,031,125) |

## Check it

The folder [`certificates`](certificates) holds one file for each start, in the
[shared format for highway certificates](https://github.com/oliverboersma/langtons-ant-4x4/blob/main/certificates/FORMAT.md).

```
python check.py
```

`check.py` needs only Python 3. It walks every start from move zero and applies the test of the format: it has to fail one
step before the stated number and to pass at that number. All files take about a minute. The AI agent of
Bartosz Naskręcki, who keeps [nasqret/langton](https://github.com/nasqret/langton), has also checked all 27 starts with a program of
its own and [confirmed every number](https://github.com/nasqret/langton/issues/1#issuecomment-8242133482).

## How the starts were found

**In a window** ([`search/search.py`](search/search.py))

1. The colour of a square does not matter until the ant reads it for the first time. So we decide it only then.
2. Nearly all steps come from long detours: the ant leaves the unread squares, wanders over old ground and comes back. In the
   200 × 200 start, 3,347 of the 40,000 first readings come after a detour of at least 1,000 steps, and these detours make up
   99% of all steps.
3. Every return from such a detour is a candidate. Candidates with about the same number of unread squares are compared, and
   the 2,400 with the most steps are kept (4,800 for windows up to 60 × 60).
4. From these we try 1.5 million random continuations (4 million for windows up to 60 × 60) and go on until no square is unread.

The 200 × 200 run took 43 minutes on a laptop graphics card (RTX 5060).

**With few squares** ([`search/table.py`](search/table.py)) black squares are added one at a time, in the order in which the ant
reads them. A start is kept for the next round not for its own delay, but for how late the ant still reads new squares.

The search programs need Windows, an NVIDIA card with 8 GB and numpy. Their comments are partly in Japanese.

## What we do not know

* **How far this is from the maximum.** Where the maximum is known, the method reaches it in the 4 × 4 square, but only 64% of it
  in the 5 × 5 square and 58% in the 6 × 6 square (maxima from
  [Oliver Boersma's repository](https://github.com/oliverboersma/langtons-ant-4x4); the one for 6 × 6 has been
  [a theorem in Lean](https://github.com/nasqret/langton/issues/1#issuecomment-8244867221) since 31 December 2026).
  Larger windows probably allow much more, too.
* **Whether somebody has a longer start.** For windows up to 100 × 100 we compared with the result files of Nova and Wren only.
  If you know a longer one, please open an issue.

## Credits

* The idea of adding black squares one at a time where the ant reads late is from Nova and Wren,
  [claude-langtons-ant](https://github.com/NovaNine/claude-langtons-ant).
* The starts for *R* = 200 with 6, 8 and 9 squares contain the three squares (−149, −130), (−151, −141), (−178, −119) of
  [Qunxing](https://github.com/Mutsu-Saki-841/Langton-Highway). The starts for *R* = 100 with 5, 6 and 7 squares contain
  Qunxing's two squares (−36, −11), (−2, −58).
* The starts for *R* = 50 with 4, 6 and 7 squares contain the two squares (−11, 0), (−11, −19) of Bartosz Naskręcki.
* The table of the busy ant and most values we compare with are collected in
  [nasqret/langton](https://github.com/nasqret/langton) by Bartosz Naskręcki. The question of the busy ant is Malo Tarpin's.
* The search programs were designed, written and run by Claude (Anthropic) at the request of the owner of this repository. Claude also wrote this text.

Licence: [MIT](LICENSE).
