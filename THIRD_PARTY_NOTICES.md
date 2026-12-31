# Third-party notices

The root `LICENSE` (MIT, Copyright © 2026 Ray Chang) covers the code written
for this project. The following files are **not** covered by it; each is
redistributed under its own terms, reproduced or referenced below.

---

## Code

### nlohmann/json 3.11.2
`Windows/raytracing2/json.hpp`

```
SPDX-FileCopyrightText: 2013-2022 Niels Lohmann <https://nlohmann.me>
SPDX-License-Identifier: MIT
```

Upstream: https://github.com/nlohmann/json

### stb_image v2.30, stb_image_write
`cuda worker/raytrace2/stb_image.h`, `cuda worker/raytrace2/stb_image_write.h`

Public domain (Unlicense) or MIT, at your option — both alternatives are stated
at the bottom of each header. By Sean Barrett and contributors.

Upstream: https://github.com/nothings/stb

### tinygltf
`cuda worker/raytrace2/tiny_gltf.h`

```
The MIT License (MIT)
Copyright (c) 2015 - Present Syoyo Fujita, Aurélien Chatelain and many contributors
```

Upstream: https://github.com/syoyo/tinygltf

### CUDA-book Makefile template
`cuda worker/raytrace2/Makefile`

Derived from the generic example Makefile that accompanies *Programming in
Parallel with CUDA* (Richard Ansorge, Cambridge University Press). The changes
made to it, and the reason for each, are listed in a comment block at the
bottom of that file.

---

## Data and assets

### NASA Blue Marble
`world.topo.bathy.200402.3x5400x2700.jpg`, and `earth_map.raw` which is derived
from it (2048 × 1024, RGB, 8 bits per channel).

NASA Earth Observatory — Blue Marble Next Generation, February 2004.
Imagery by Reto Stöckli, NASA Earth Observatory, using data from the MODIS
instrument aboard the Terra and Aqua satellites.

NASA imagery is generally free to use; NASA asks that the imagery be credited
as above and that the credit not imply NASA endorsement.

Source: https://visibleearth.nasa.gov/collection/1484/blue-marble

### Horse mesh — NOT redistributed here

`horse.obj` is referenced by scene mode 4 but is **deliberately not included**
in this repository.

The mesh — 96,966 triangles, 48,485 vertices — comes from the Large Geometric
Models Archive at the Georgia Institute of Technology, maintained by Greg Turk
and Brendan Mullins. It was assembled from multiple range images by
Cyberware, Inc.

Source: https://sites.cc.gatech.edu/projects/large_models/horse.html

The archive's own pages state no terms of use. Princeton's Suggestive Contour
gallery, which mirrors the same models and credits this archive as its source,
describes them as "believed redistributable for research and noncommercial use,
but they remain copyrighted by their creators"
(https://gfx.cs.princeton.edu/proj/sugcon/models/). Shipping the mesh with the
companion code of a commercial book is not something that covers, so it is left
out and readers fetch it themselves.

See the README for where to get it and how to place it — and note that the
archive's own download links are currently broken. Scene modes 1–3 do not
need the mesh at all.

### Cornell Box
Geometry and reflectance data originate with the Cornell University Program of
Computer Graphics.

Source: https://www.graphics.cornell.edu/online/box/data.html

### Cover image
`Heterogeneous_Distributed_Ray_Tracing.png` is the book's cover.
Copyright © 2026 Ray Chang. It is **not** covered by the MIT licence above and
is included here only to identify the book this repository accompanies.

---

## Not bundled, but required at run time

| Component | Licence | Why it is not here |
|-----------|---------|--------------------|
| Intel Open Image Denoise (OIDN) | Apache-2.0 | installed separately; used as a post-process |
| CUDA Toolkit | NVIDIA EULA | platform SDK |
| *Programming in Parallel with CUDA* include directory | see that project | referenced by the Windows project's `ExternalIncludePath` |

---

## Trademarks

Apple, Mac, Metal and Xcode are trademarks of Apple Inc. NVIDIA, CUDA and
Jetson are trademarks of NVIDIA Corporation. Windows and Visual Studio are
trademarks of Microsoft Corporation. Use of these names is for identification
only and does not imply endorsement.
