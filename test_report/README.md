# Test report — raw material for Appendix D

[繁體中文](README_TC.md)

This directory is what the book points at when Appendix D says the full
material is published with it. It holds the logs, the renders and the
derivations behind the cases printed there.

**It does not restate the conclusions.** Those are in the book, Appendix D:
§D.1 for the T series, §D.2 for the P series, §D.3 for the three things the
testing itself turned up. Read the verdict there; come here for the evidence.

Start with [`INDEX.md`](INDEX.md) — it maps every case code to its files.

---

## Layout

```
test_report/
├── INDEX.md          case code → files
├── environment.md    which machine played which role, scene config, seeds
├── T-series/         T0w T1w T2w T3w T5w T6w T7w
├── P-series/         p0 … p7
├── findings/         the three derivations from §D.3
└── tools/            D7_apply.py, D8_apply.py
```

Two things that look like mistakes and are not:

- **There is no T4w.** The book's T series has seven cases with a gap in the
  numbering.
- **T5w has no client-side log.** What that case shows is a property of the
  Server's report, so the evidence is in the Server log.
  [`T-series/T5w/README.md`](T-series/T5w/README.md) explains.

---

## What the logs are

| Name | Side | What it carries |
|---|---|---|
| `*-case_log.txt`, `*_win_log.txt` | Windows worker | What the worker saw and printed |
| `*_m.log` | Mac mini Server | Dispatch, reconnection, the per-worker summary |
| `*_jetson.log` | Jetson worker | P7 only — the third platform |

Every T-series case has the worker log and the Server log. T3w has a third,
`d7_t3_log.txt`: the same failure after the D7 fix, which is what makes the
before-and-after in `findings/T3w_misleading_message.md` possible.

Every P-series run directory has the render, its `_denoised` counterpart and
the Server log for that run.

---

## Reproducing a case

`environment.md` has the machine roles, scene configuration and seeds. Two
things are easy to get wrong:

1. **The scene file is served over HTTP on port 8090.** Several T-series
   cases work by breaking that path deliberately — pointing at a
   non-existent address, blocking the port, truncating the file. Reproducing
   them means reproducing the break, not just running the renderer.
2. **`horse.obj` is not in this repository.** Mode 4 needs it. See
   `THIRD_PARTY_NOTICES.md` in the repository root for where to obtain it and
   why it is not redistributed here.

## Regenerating the `.pfm` intermediates

They are not included: uncompressed 32-bit float, roughly 5–9 MB each, and
the renderer reproduces them. `environment.md` explains how, and why the PNG
cannot substitute for them — a linear value of 8.0 clips to the top of the
PNG's range, which is the whole point of the P6 finding.

---

## A note on reading the numbers

Two of the three findings here are about measurement rather than about the
renderer: a correct report that misleads, and a correct statistic that
inverts a conclusion. If you are checking the arithmetic in these logs, read
[`findings/T5w_four_rows_one_machine.md`](findings/T5w_four_rows_one_machine.md)
first — it shows why dividing a displayed total by a displayed count does not
verify a displayed mean, and why a fixed tolerance gives a false failure on
the small rows.
