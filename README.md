<p align="center">
  <img src="Heterogeneous_Distributed_Ray_Tracing.png"
       alt="異質分散式 Ray Tracing — Heterogeneous Distributed Ray Tracing, book cover"
       width="320">
</p>

<p align="center"><b>English</b> · <a href="README_TC.md">繁體中文</a></p>

# 異質分散式 Ray Tracing — Heterogeneous Distributed Ray Tracing

A distributed Monte Carlo path tracer that spans Apple Metal, NVIDIA CUDA and
a Jetson Orin Nano — three different GPU architectures rendering one image
together. This is the companion source code for the book:

> **異質分散式 Ray Tracing — Using Cornell Box as Example**
> *Heterogeneous Distributed Ray Tracing — Using Cornell Box as Example*
> Ray Chang, 2026 (Traditional Chinese)

Keywords: ray tracing, path tracing, distributed rendering, heterogeneous
computing, render farm, multi-GPU, Cornell Box, BVH, Metal, CUDA, Jetson.

---

## Which kind of "distributed" this is

> **Note on terminology.** "Distributed ray tracing" and "distribution ray
> tracing" normally refer to Cook, Porter and Carpenter's 1984 technique for
> soft shadows, depth of field and motion blur — now usually called
> **stochastic ray tracing** precisely to avoid the ambiguity. **This project
> is the other meaning**: distributed *computing* applied to ray tracing, with
> the work split across several machines with different GPU architectures.
> Closer terms for what is here: distributed rendering, render farm,
> heterogeneous multi-GPU path tracing.

---

## Overview

Three GPU platforms, one renderer:

| Node | Platform | Role |
|------|----------|------|
| Mac mini M4 | Apple Metal (MSL) | Master + local Metal worker |
| Windows PC / GTX 1060 | NVIDIA CUDA | Remote CUDA worker |
| NVIDIA Jetson Orin Nano | NVIDIA CUDA (embedded) | Remote CUDA worker |

The system renders a Cornell Box with Monte Carlo path tracing, dispatching
48 tiles (100×100 px, rendered at 116×116 with an 8-pixel overlap border)
on demand across whichever workers are connected, over a custom TLV binary
protocol on TCP.

---

## Repository structure

```
├── DistributedRayTracingCS660.xcodeproj/   Xcode project (macOS)
│
├── RayTracingCS660/              macOS master + Metal worker
│   ├── aabb.metal                GPU kernel: BVH traversal + path tracing
│   ├── ray_intersection.metal    ray/sphere, ray/AABB, ray/triangle
│   ├── MetalViewController.m/h   Metal host controller
│   ├── NetworkServer.m/h         TCP server + TLV packet handler
│   ├── TaskManager.m/h           tile task queue dispatcher
│   ├── WorkerConnection.m/h      worker connection management
│   ├── JsonMessage.m/h           scene binary serialisation
│   ├── Uniforms.m/h              scene structures, OBJ loader, BVH builder
│   ├── Task.m/h, TileInfo.m/h    tile task definition and metadata
│   └── earth_map.raw             2048×1024 RGB earth texture
│
├── Windows/raytracing2/          Windows CUDA worker (Visual Studio 2019)
│   ├── cornell_win.cu            CUDA kernel + TCP client
│   ├── raytracing_vs2019.sln     solution
│   ├── raytracing_vs2019.vcxproj project
│   ├── json.hpp                  nlohmann/json 3.11.2 (vendored)
│   └── earth_map.raw             same texture, read from the working directory
│
├── cuda worker/raytrace2/        Jetson Orin Nano CUDA worker
│   ├── cornell_jetson.cu         CUDA kernel + TCP client
│   ├── Makefile                  make SCENE_MODE=n, make modes, make asserts
│   ├── stb_image.h               stb (vendored)
│   ├── stb_image_write.h         stb (vendored)
│   ├── tiny_gltf.h               tinygltf (vendored)
│   └── earth_map.raw             same texture, copied to /tmp at run time
│
└── appendix_demo/                fault-injection harness used in Appendix D
    ├── demo_gen.py               generates the demo build from the shipping file
    ├── D8_apply.py               applies the D-8 per-worker subtotal fix
    ├── MetalViewController_cur.m  the shipping file the demo is derived from
    └── MetalViewController_Claude.m  the generated demo build
```

The listing above covers the files the book discusses. The target also compiles
the SwiftUI app shell (`RayTracingCS660App.swift`, `ContentView.swift`), a
display shader (`Shader.metal`) and three small helper classes (`Renderer`,
`Ray`, `Sphere`); none of them carry algorithm the book explains.

`RayTracingCS660Tests/` and `RayTracingCS660UITests/` are the stubs Xcode
generates with a new project — the test bodies are empty, so they pass without
testing anything. The real test material for this renderer is the T-series and
P-series cases in Appendix D of the book, which were run by hand against the
three physical machines; they are not expressible as XCTest unit tests.

> `CS660` throughout the file and target names is simply what this Xcode
> project has been called since it was started. It carries no meaning for a
> reader of the book.

The three copies of `earth_map.raw` are byte-identical and deliberate: each
platform reads the texture from its own tree, so a reader can build any one
node without fetching the others. Git stores identical blobs once, so the
three copies cost one copy in the repository.

---

## Build requirements

### macOS master + Metal worker

- macOS 15+, Xcode 16+
- Apple Silicon recommended (developed on an M4)

Open `DistributedRayTracingCS660.xcodeproj` and build.

The project uses an Xcode synchronized folder group, so every file in
`RayTracingCS660/` is picked up automatically — there is no file list to
maintain in the project. One file is deliberately excluded through
`membershipExceptions`: `ray_intersection.metal`, because `aabb.metal`
`#include`s it. Compiling it as a second translation unit would duplicate
every symbol in it.

### Windows CUDA worker

- Windows 10/11, Visual Studio 2019 (toolset v142) or later
- CUDA Toolkit 12.x, an NVIDIA GPU (tested on a GTX 1060 6 GB)

Open `Windows/raytracing2/raytracing_vs2019.sln`. The output binary is
`hdraytracing.exe` — the project pins `<ProjectName>`, so it does not follow
the `.vcxproj` file name.

**Before building**, check `<ExternalIncludePath>` in the Debug configuration:
it points at a local checkout of the *Programming in Parallel with CUDA*
include directory. Either set it to your own path or delete the line.

### Jetson Orin Nano worker

- Jetson Orin Nano, JetPack 6.x, CUDA 12.x, GCC 11

```bash
cd "cuda worker/raytrace2"
make                    # release build, SCENE_MODE=1
make SCENE_MODE=4       # pick the scene
make modes              # compile all four scene modes, no link
make asserts            # debug build with assertions
cp earth_map.raw /tmp/  # the worker reads /tmp/earth_map.raw
./cornell_jetson
```

To run several workers on one board, start the binary more than once — each
process is an independent TCP client and the master hands out tiles on demand,
so N processes simply take N shares of the queue:

```bash
for i in 1 2 3 4; do ./cornell_jetson > worker_$i.log 2>&1 & done
```

Two to four is the useful range on an Orin Nano; beyond that the processes
contend for the same SMs and the tile rate stops improving.

> **Note.** The Makefile copies the built binary to `$(DEPLOY_DIR)`, which is
> `../../Linux` — *outside* this repository. That is a leftover of the template
> it was derived from. If you would rather it stayed inside the tree, set
> `DEPLOY_DIR := ./bin` at the top of the Makefile.

The Makefile is derived from the generic template used for the CUDA-book
examples; the changes and the reason for each are listed at the bottom of the
file.

---

## Before you run

### 1. Set the master's address

Both workers have the server address **compiled in**. `main()` takes no
arguments, so this cannot be passed on the command line:

| File | What to edit |
|------|--------------|
| `Windows/raytracing2/cornell_win.cu` | `#define SERVER_IP` |
| `cuda worker/raytrace2/cornell_jetson.cu` | `#define SERVER_IP` |

Set both to the address of the machine running the macOS master, then rebuild.

### 2. Put the earth texture where each platform looks for it

| Platform | Path used | What you do |
|----------|-----------|-------------|
| macOS | app bundle resource | nothing — Xcode bundles it |
| Windows | `earth_map.raw` in the working directory | run from the project directory |
| Jetson | `/tmp/earth_map.raw` | `cp earth_map.raw /tmp/` |

### 3. For scene mode 4 only — fetch the horse mesh

`horse.obj` is **not included** in this repository. It is a third-party scan,
redistributable for noncommercial use only and still copyrighted by its
creators, so it is not ours to ship alongside a book. Scene modes 1–3 do not
need it.

**Where it comes from.** The Large Geometric Models Archive at the Georgia
Institute of Technology (Greg Turk and Brendan Mullins); the mesh was
assembled from multiple range images by Cyberware, Inc. The model's page is:

> https://sites.cc.gatech.edu/projects/large_models/horse.html

⚠️ As of December 2026 the archive's own download links are broken — they
still point at `www-static.cc.gatech.edu`, a host that no longer resolves.
The page itself has moved to `sites.cc.gatech.edu`.

**A working mirror.** Princeton's Suggestive Contour gallery hosts the same
model and credits the Georgia Tech archive as its source:

> https://gfx.cs.princeton.edu/proj/sugcon/models/horse.ply

Note it reports **96,964** polygons against the archive's 96,966 — two
degenerate faces dropped somewhere in the re-export. It renders identically;
only the number differs from the one quoted in the book.

**What to do with it.** Convert the `.ply` to Wavefront OBJ (MeshLab,
`assimp export`, or Open3D all do it), name the result `horse.obj`, and drop
it into `RayTracingCS660/`. Because the Xcode project uses a synchronized
folder group, that is the whole procedure — there is no "Add Files to project"
step; Xcode picks it up and bundles it on the next build.

> ⚠️ **The failure is silent.** If `horse.obj` is absent, the loader reads a
> nil string, iterates zero lines, and adds zero triangles. Mode 4 then renders
> a correct but horseless Cornell Box without printing any warning. If you see
> mode 4 working but no horse, this is why.

The loader expects the Georgia Tech mesh specifically: 96,966 triangles,
48,485 vertices. The placement in `Uniforms.m` (90° rotation, `scale = 1500`,
and the translation that follows) is tuned to that model's coordinate range, so
a different horse mesh will land in the wrong place or the wrong size.

---

## Scene modes

`SCENE_MODE` selects the scene. On the Jetson it is a make variable; elsewhere
it is a `#define` that must be kept in step across the kernels on every node —
the master and the workers have to agree on the scene or the tiles will not
composite.

| Mode | Scene content | Chapter | Needs `horse.obj` |
|------|---------------|---------|-------------------|
| 1 | Empty Cornell Box | Ch. 3 | no |
| 2 | + Earth globe (dielectric) + metal ball | Ch. 4 | no |
| 3 | + short box + tall box | Ch. 5 | no |
| 4 | + 96,966-triangle horse mesh, BVH accelerated | Ch. 6 | **yes** |

---

## Key technical points

- **Dynamic tile queue** — 48 tiles handed out on demand, not pre-partitioned,
  so a slower worker simply takes fewer tiles
- **TLV binary protocol** — fixed 12-byte header (magic, type, length),
  big-endian, raw float payload
- **Unified PCG32 seeding** — the same seed strategy on all three platforms,
  which is what removes the tile seams
- **116×116 overlap padding** — 8-pixel border per tile for seamless compositing
- **BVH** — O(log n) traversal for the 96,966-triangle mesh
- **OIDN** — Intel Open Image Denoise as a post-process (not bundled here)

---

## Assets

| Asset | Origin | Bundled |
|-------|--------|---------|
| `earth_map.raw` | derived from NASA Blue Marble (`world.topo.bathy.200402.3x5400x2700.jpg`), NASA Earth Observatory | yes |
| `horse.obj` | Large Geometric Models Archive, Georgia Institute of Technology (Greg Turk, Brendan Mullins); assembled from range images by Cyberware, Inc. Noncommercial use; copyright retained by its creators | **no — fetch it yourself** |
| Cornell Box geometry and reflectance | Cornell University Program of Computer Graphics | geometry in source |

---

## Licence

The code in this repository is MIT licensed — Copyright (c) 2026 Ray Chang.
See [LICENSE](LICENSE).

Third-party code and data carry their own terms. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

When citing this work:

```
Ray Chang, "異質分散式 Ray Tracing — Using Cornell Box as Example", 2026.
https://github.com/ngxial/htrt_book_public
```

---

## Related

- **This book** — 《異質分散式 Ray Tracing — Using Cornell Box as Example》,
  Ray Chang, 2026 (Traditional Chinese)
- **Previous book** — 《像素背後》— 電腦圖學用得上的微積分
  (*A Working Calculus for Computer Graphics*), on the mathematics behind
  computer graphics and ray tracing
- **English edition** — in preparation
- **繁體中文版 README** — [README_TC.md](README_TC.md)
