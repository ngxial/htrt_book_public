# Index — material by case code

Every case code below appears in the book, Appendix D. The codes, the purpose
column and the verdicts are printed there; this directory holds the raw
evidence behind them. Nothing here restates a conclusion — look it up in the
book and come here for the log.

Book reference: Appendix D, §D.1 (T series) and §D.2 (P series).

---

## T series — worker failure and scene download

All seven cases ran in Mode 4 (`horse.obj`, 96,966 triangles) with
`SCENE_MODE_SLEEP = 3`. Mac mini M4 as Server, GTX 1060 (Windows) as the
remote Worker, Jetson offline. The same cases had already passed on Jetson
on 2026-12-09; this set is the Windows re-verification.

| Code | What it tested | Files under `T-series/` |
|---|---|---|
| **T0w** | Whether the six fixes disturbed the normal path | `T0w/t0w-case_log.txt`, `t0_m.log` |
| **T1w** | How long before giving up on an unreachable host | `T1w/t1w-case_log.txt`, `t1_m.log` |
| **T2w** | The connection-refused path | `T2w/t2w-case_log.txt`, `t2_m_8090port.log` |
| **T3w** | What the message says when `wget` is missing | `T3w/t3w-case_log.txt`, `t3_m.log`, `d7_t3_log.txt` |
| **T5w** | Whether "process terminated" holds on Windows | `T5w/t5_m.log`, `README.md` — ⚠ see below |
| **T6w** | Whether a too-small file is stopped | `T6w/t6w-case_log.txt`, `t6w_m.log` |
| **T7w** | Right size, wrong content | `T7w/t7w-case_log.txt`, `t7w_m.log` |

`d7_t3_log.txt` is the same failure after the D7 fix, which is why T3w has
three files rather than two.

### There is no T4w

The book's T series is T0w, T1w, T2w, T3w, **T5w**, T6w, T7w — seven cases
with a gap in the numbering. T4w does not exist; it is not a missing file.

### ⚠ T5w has no client-side case log

`t5w-case_log.txt` was not kept. The case was "Ctrl+C during rendering", and
what it set out to show is a property of the **server's** report, so the
evidence is in `t5_m.log`. `T-series/T5w/README.md` has the detail, and every
claim the book makes about T5w has been checked against that log line by
line — see `findings/T5w_four_rows_one_machine.md`.

The log was not re-created after the fact. A fresh run would produce new
data, not a record of the run the book describes.

---

## P series — the three defences, on and off

Eight cases, ten runs. All Metal-only except P3, P4b and P7: the last two
defences are composited on the Server, so adding a Worker only introduces
non-reproducible dispatch as a variable.

Each run directory holds the render, its `_denoised` counterpart, and the
Server log for that run. Where a case has two arms — two runs, two modes, two
settings of one switch — they sit in sibling directories named for the arm,
so comparing them is a diff of two directories.

| Code | What it tested | Files under `P-series/` |
|---|---|---|
| **P0** | That the demo build itself is sound | `p0/p0.png`, `p0_denoised.png`, `p0_m.log` |
| **P1** | That the fixed seed really takes effect | `p1/run_a/p1_a.png`, `p1_a_denoised.png`, `p1_run_a_m.log`<br>`p1/run_b/` — same three for run b |
| **P2** | How large "a different seed" is by itself | `p2/run_a/p2_a.png`, `p2_a_denoised.png`, `p2_run_a_m.log`<br>`p2/run_b/` — same three for run b |
| **P3** | Whether two platforms share one arithmetic | `p3/mode_1/p3_mode1.png`, `p3_mode1_denoised.png`, `p3_mode1_m.log`, `p3_mode1_mixed_win_log.txt`<br>`p3/mode_4/` — same four for Mode 4 |
| **P4** | Whether a seam appears when the two sides of a boundary are computed by different machines | `p4/metal/p4_metal.png`, `p4_metal_denoised.png`, `p4_metal_only.log`<br>`p4/mixed/p4_mixed.png`, `p4_mixed_denoised.png`, `p4_mixed.log` |
| **P5** | What the second defence does to the image | `p5/overlap_blend_0/p5_overlap_blend_0.png`, `…_denoised.png`, `p5_overlap_0.log`<br>`p5/overlap_blend_1/` — same three with the switch on |
| **P6** | Whether smoothing reaches the PNG | `p6/edge_smoothing_0/p6_edge_smoothing_0.png`, `…_denoised.png`, `p6_edge_smoothing_0.log`<br>`p6/edge_smoothing_1/` — same three with the switch on<br>⚠ see `findings/P6_mean_vs_median.md` |
| **P7** | The three-platform agreement claimed in §8.x | `p7/p7_mixed.png`, `p7_mixed_denoised.png`, `p7_mode4_mixed_m.log`, `p7_mode4_mixed_win_log.txt`, `p7_mode4_mixed_jetson.log` |

P7 is the only case with three logs, one per platform: Server, Windows
worker, Jetson worker.

---

## findings/ — the three things the testing itself turned up

Appendix D §D.3 prints a summary of each. These files carry the derivation,
with every figure checked against the logs and measurements named in them.

| File | Case |
|---|---|
| `findings/T3w_misleading_message.md` | The only message that appears on download failure points at something that is not the problem |
| `findings/T5w_four_rows_one_machine.md` | One machine occupying four rows of the report |
| `findings/P6_mean_vs_median.md` | Measuring a linear HDR gradient with a mean, and inverting the conclusion |

---

## tools/

| File | What it is |
|---|---|
| `tools/D7_apply.py` | The D7 fix — the one `findings/T3w_misleading_message.md` quotes |
| `tools/D8_apply.py` | The D8 fix |

---

## About the image files

The renders are 800×600 PNGs. The raw renders are 8-bit RGB; the `_denoised`
images are 16-bit RGB, because the denoiser's output carries more precision
than 8 bits and P6 is specifically about what gets lost when a linear value
is written to a limited range.

The PNGs have been losslessly recompressed — pixel data is unchanged and was
verified identical file by file. No image has been converted to a lower bit
depth, and no alpha channel carrying information was removed; the one that
was dropped was a constant 255 across every pixel.

## Not included

`.pfm` files — the renderer's linear HDR output before tone mapping — are
intermediate data that the renderer reproduces, at roughly 5–9 MB each.
`environment.md` records how to regenerate them and why a PNG cannot
substitute.

`horse.obj` is not redistributed — see the repository's
`THIRD_PARTY_NOTICES.md`.
