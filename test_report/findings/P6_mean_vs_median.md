# P6 — measuring a linear HDR gradient with a mean, and inverting the conclusion

Appendix D §D.3 states it in six sentences. This is the derivation. Every
figure below was re-checked against the source measurements; the arithmetic
is reproduced inline so it can be checked again.

Material: `../P-series/P6/edge_smoothing_0/`, `edge_smoothing_1/`.

---

## The case

P6 turns on the third defence — `EDGE_SMOOTHING`, a 5×5 blur across tile
boundaries — and asks whether the smoothing reaches the PNG. Everything else
is held fixed.

Two measurements were taken. They disagreed, and **both were correct**.

| | EDGE=0 | EDGE=1 | |
|---|---:|---:|---|
| Seam detector, on the linear canvas | 0.02186 | 0.05072 | ratio 0.858 → **2.125** |
| Boundary gradient, measured on the PNG | 0.01875 | 0.00309 | **down 84%** |

One says the boundary got **2.1× worse**. The other says it got **84%
better**.

---

## Why the linear measurement blew up

The seam detector reports the **mean** of `|gradient|` over boundary samples,
on the un-clamped linear canvas.

Where the two PNGs differ most, every differing pixel sits at canvas
y = 499/500, x ≈ 350–450, with differences up to 154/255. The saturated
region — already clamped to 255 in the PNG — spans x 296–623, canvas
y 49–522. **It crosses y = 500, which is a tile boundary.**

That boundary runs through a light source. In the linear canvas the light
reaches 8.03 against 4.09 on the other side, a gradient of 3.95 where the
typical value is about 0.01 — a factor of 400. The 5×5 blur smears that edge,
and the mean of the boundary samples is then decided by those few pixels.

### The concentration figure says it outright

Of the 8,200 boundary samples, the largest 82 — exactly **1%**
(82 / 8200 = 1.00%) — account for:

| | share of the boundary mean |
|---|---:|
| EDGE=0 | 7.6% |
| EDGE=1 | **77.9%** |

At EDGE=0 the mean describes the population. At EDGE=1 it describes
eighty-two pixels. **The same statistic is meaningful in one case and not in
the other** — and nothing about the statistic announces which case you are
in. That is what the concentration number was added for.

### The median

| | EDGE=0 | EDGE=1 |
|---|---:|---:|
| Boundary median | 0.01311 | 0.00155 |
| Elsewhere median | 0.01170 | 0.01008 |
| **ratio** | **1.120** | **0.154** |

- 0.01311 / 0.01170 = 1.1205 → **1.120**
- 0.00155 / 0.01008 = 0.1538 → **0.154**
- 1 / 0.154 = 6.49 → the boundary was smoothed by about **6.5×**

The median agrees with the PNG. The smoothing worked; the mean said the
opposite.

## Why the PNG could not see it

The PNG clamps. A linear value of 8.03 and one of 4.09 both become 255, so
the gradient that dominated the linear mean is **exactly zero** in the PNG.
The PNG measurement was never wrong — it was blind to the thing that broke
the other one.

On the PNG, within the 5 px band:

| | EDGE=0 | EDGE=1 | |
|---|---:|---:|---|
| In-band gradient | 0.01875 | 0.00309 | −83.5% |
| Out-of-band gradient | 0.02183 | 0.02103 | −3.7% |

At EDGE=1 the band sits at 0.00309 / 0.02103 = 14.7% of its surroundings — a
noise step of 1 / 0.147 = **6.8×**, over 9.8% of the frame.

> ⚠ **6.5 and 6.8 are two different quantities.** 6.5× is the median seam
> ratio on the linear canvas (1 / 0.154); 6.8× is the PNG in-band versus
> out-of-band step (0.02103 / 0.00309). Appendix D §D.3 quotes 6.5. They
> agree in magnitude because they measure the same effect two ways, but they
> are not the same number and should not be used interchangeably.

---

## A correction this forced, and one it did not

### It did: the shared baseline's true ratio is 1.120, not 0.858

P6a is the shared baseline — the same run as P4a and P5a. Its mean-based
ratio of 0.858 reads as "the boundary is 14% **smoother** than elsewhere".
Its median-based ratio of 1.120 says the boundary is 12% **rougher**.

The mean misled in both directions at once. The conclusion is unchanged —
1.12× is still nothing a reader would see — but the number that was being
quoted was not measuring what it appeared to measure.

### It did not: the P4 row's 0.858 → 0.859 is still sound

Appendix D's P4 row reports mean-based ratios, and a reader who reaches §D.3
may wonder whether that row needs the same correction. It does not, and the
reason is worth stating.

P4 compares **Metal-only against mixed** with the defence unchanged. Both
arms share whatever bias the mean carries, because neither arm alters the
population of saturated pixels — so the *difference* between them is
meaningful even when the absolute value is not. 0.858 versus 0.859 means no
seam appeared, and that holds.

P6 is the case where the treatment **is** a change to that population: the
blur is applied to a saturated edge, which creates the outliers that then
capture the mean. The bias is no longer shared between the arms, and the
comparison breaks.

★ So the rule is not "never use the mean". It is: **a mean is safe for
comparing two arms only while the treatment leaves the tail alone.** P6 is
what it looks like when that stops being true, and the concentration figure
is how to notice without being told.

---

## What was changed in the measurement tools

Three defects, all in the instrumentation rather than the renderer:

| | Defect | Fix |
|---|---|---|
| **C7** | The seam detector used a mean on linear HDR gradients | Report mean **and** median, plus a concentration figure |
| **C8** | The audit did not say what share of samples were identical | Report `identical %` per group |
| **C9** | A group lying entirely in background read a spurious 0 | Report `lit %` per group |

The fixed build was verified against the offline C kernel fed with the two
`.pfm` inputs: boundary mean/median 0.02186 / 0.01311, elsewhere
0.02548 / 0.01170, ratios 0.858 / 1.120, concentration 82 samples at 7.6% —
identical to the digit in both paths. The same run also reproduced the shared
baseline bit-for-bit for the fifth time, confirming C7–C9 changed no results.
