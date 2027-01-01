# Environment

The numbers in Appendix D came from these machines. Anyone reproducing a case
needs to know which role each one played, because several of the findings are
about what the *Server* recorded, not about rendering speed.

---

## Machines

| Role | Machine | Notes |
|---|---|---|
| Server, and local Metal worker | **Mac mini M4** | Also composites the image; the three defences in the P series are all Server-side |
| Remote CUDA worker | **Windows 10, GTX 1060** | The T series is the Windows re-verification |
| Remote CUDA worker | **Jetson Orin Nano** | Offline for the whole T series; online only for P7 |

A note on the T series: the same seven cases had already passed on the Jetson
worker on 2026-12-09. The table in Appendix D §D.1 is the Windows repeat of
that set, which is why every code carries a `w`.

---

## Scene configuration

| | Value |
|---|---|
| Scene mode | **Mode 4** — `horse.obj`, 96,966 triangles, 48,485 vertices |
| `SCENE_MODE_SLEEP` | **3** |
| Tiles | 48 |
| Scene file served over HTTP | port **8090**, `horse_scene.bin` |

The P series runs in Mode 1 except where the table says otherwise (P3 covers
both Mode 1 and Mode 4).

---

## Seeds

P1 and everything downstream of it use a fixed seed of **12345**. P2 is the
one case that deliberately does not fix the seed — its whole purpose is to
measure how large "a different seed" is, so that later cases have a threshold
to compare against.

The per-tile seed table for a fixed-seed run (48 tiles) is the end-to-end
evidence for the seed-rewrite path. It is in the T-series material rather
than derived here.

---

## Reproducing the `.pfm` intermediates

The `.pfm` files are not in this archive (see `INDEX.md`). They are the
renderer's linear HDR output, before tone mapping and before the denoiser.
To regenerate one, run the case with the same configuration and keep the
float output rather than only the PNG; the P6 finding explains why the
distinction matters — a value of 8.0 in linear space is clipped to 255 in the
PNG, so the PNG cannot be used to recover it.

---

## What is not pinned down here

Compiler and driver versions were not recorded per run. For the T series this
does not affect what the cases show — they are about timeouts, refused
connections, missing executables and truncated files, none of which turn on a
toolchain version. For the P series, P3 is the one case where it could
matter, and P3's finding is precisely that the two platforms do **not** agree
bit-for-bit, so a reader reproducing it on different hardware should expect
to see a difference there too.
