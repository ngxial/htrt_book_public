# T5w — one machine occupying four rows of the report

Appendix D §D.3 states it in three sentences. This is the derivation, checked
line by line against `../T-series/T5w/t5_m.log`.

---

## The case

Report a few tiles, then press Ctrl+C. Three times in one round. The question
was whether the "process terminated" path, which had been verified on Jetson,
also holds on Windows.

It does. Each interruption produced exactly one line, and the local worker
finished the remaining tiles. What the case was *not* looking for is the thing
it found.

---

## What the log shows

### Three interruptions

| Log line | Entry |
|---|---|
| 52 | `[Server] Worker disconnected holding task 30 -- returned to pending` |
| 93 | `[Server] Worker disconnected holding task 37 -- returned to pending` |
| 130 | `[Server] Worker disconnected holding task 38 -- returned to pending` |

Three presses, three lines, three tasks handed back to the pending queue. The
verdict in the table — 3/3 — is this.

### Five rows in the summary

Lines 270–274:

```
Worker 192.168.1.125        |   3 個 Tile | 總計  11.69 秒 | 平均 3.896 秒/Tile
Worker 127.0.0.1 (Metal)    |  27 個 Tile | 總計 112.93 秒 | 平均 4.182 秒/Tile
Worker 192.168.1.125        |   2 個 Tile | 總計   8.36 秒 | 平均 4.182 秒/Tile
Worker 192.168.1.125        |  13 個 Tile | 總計  44.15 秒 | 平均 3.396 秒/Tile
Worker 192.168.1.125        |   3 個 Tile | 總計  12.00 秒 | 平均 4.000 秒/Tile
```

Five rows. Two distinct addresses. `192.168.1.125` appears four times — one
initial connection plus three reconnections after the three Ctrl+C presses.

### The arithmetic is right

This is the part that makes the finding interesting rather than merely a bug.

| Tiles | Total | Reported mean |
|---:|---:|---:|
| 3 | 11.69 | 3.896 |
| 27 | 112.93 | 4.182 |
| 2 | 8.36 | 4.182 |
| 13 | 44.15 | 3.396 |
| 3 | 12.00 | 4.000 |

Tiles sum to 3 + 27 + 2 + 13 + 3 = **48**, which is the whole frame. Nothing
was lost and nothing was counted twice.

Every mean is also correct — but checking that needs one step of care, and
getting it wrong is how this log gets mistaken for a second bug.

#### Why you cannot verify the means by dividing

Take row three: 8.36 ÷ 2 = 4.180, but the report says 4.182. A difference of
0.002 looks like an error in the mean.

It is not. **The displayed total is itself rounded to two decimals, and the
mean is computed from the unrounded value.** If the true total is 8.3637,
then 8.3637 / 2 = 4.1818, which displays as 4.182, while the total displays
as 8.36. Both printed figures are correct and they cannot both be exact.

The right test is whether some unrounded total satisfies both displayed
values at once. Taking the total as ±0.005 and the mean as ±0.0005:

| Tiles | Total implies | Mean implies | Overlap |
|---:|---|---|---|
| 3 | [11.685, 11.695] | [11.686, 11.690] | yes |
| 27 | [112.925, 112.935] | [112.901, 112.928] | yes |
| 2 | [8.355, 8.365] | [8.363, 8.365] | yes |
| 13 | [44.145, 44.155] | [44.141, 44.154] | yes |
| 3 | [11.995, 12.005] | [11.998, 12.002] | yes |

All five intervals overlap. The means are right.

★ Note the shape of the trap: the rounding error in a total is fixed, but
dividing by the tile count **scales it by 1/n**. On the 27-tile row a
0.005 error in the total moves the mean by 0.0002; on the 2-tile row it moves
it by 0.0025 — ten times the mean's own display precision. A fixed tolerance
that passes the 27-tile row will fail the 2-tile row on a report that is
perfectly correct. Reports like this have to be checked by interval overlap,
not by dividing and comparing.

---

## What the finding actually is

Nothing in the report is wrong. Every row is arithmetically sound, the totals
reconcile, and the interruption handling behaved exactly as specified.

The report still misleads, because the statistics are kept **per connection
and labelled per worker**. A reader sees five workers. There were two
machines. No row is false; the aggregation unit is not the unit the label
claims.

Rendering time per worker is the wrong question once a worker can disconnect
and come back. Either the rows need to be keyed on something that survives a
reconnection, or the column needs to say "connection" instead of "worker".

---

## What is not here

`t5w-case_log.txt`, the Windows-side case log, was not kept. Everything above
is from the Server log, which is where this finding lives. The log was not
regenerated after the fact: a new run would be new data, not a record of the
run the book describes.
