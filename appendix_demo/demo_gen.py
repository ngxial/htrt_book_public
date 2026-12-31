# -*- coding: utf-8 -*-
"""
Appendix demo generator (2026-12-14).

Reads   MetalViewController.m        (your current file, unmodified)
Writes  MetalViewController_Claude.m (the appendix demo build)

The demo differs from the shipping file in SEVEN places, listed below. Six of
them are one to three lines at a call site; all the real code lives in new
-demo... methods appended before @end, so the existing methods stay readable
and the diff stays reviewable.

With the default switch values the demo reproduces the shipping renderer
bit for bit and only ADDS two read-only measurements.

Anchored, all-or-nothing, idempotent. Nothing is written unless every anchor
is found exactly once.

Usage:
    cd <directory that holds MetalViewController.m>
    python3 -I demo_gen.py              # generate
    python3 -I demo_gen.py --check      # has MetalViewController.m moved on?

The generated file is a snapshot, not a view. Run --check after any change to
MetalViewController.m: if it says OUT OF SYNC, regenerate, or the appendix's
claim that this is "the same renderer with the defences wired up" stops being
true without anyone noticing.
"""
import io, os, sys

SRC = "MetalViewController.m"
DST = "MetalViewController_Claude.m"
MARKER = "APPENDIX DEMO (2026-12-14)"

EDITS = []


def edit(name, old, new):
    EDITS.append((name, old, new))


# ---------------------------------------------------------------- 1. switches
edit("1. switch block",
"""#define RENDER_PACKET_SIZE (RENDER_SIZE * RENDER_SIZE * 3 * 4) // 161472 bytes""",
"""#define RENDER_PACKET_SIZE (RENDER_SIZE * RENDER_SIZE * 3 * 4) // 161472 bytes

// =====================================================================
// APPENDIX DEMO (2026-12-14) -- the three lines of defence, wired up
// =====================================================================
// Chapter 8 describes three defences against the patchwork problem and then
// reports that only the first one is actually running. This build connects
// the other two so the claim can be checked rather than taken on trust.
//
// WITH THE DEFAULTS BELOW THIS FILE PRODUCES THE SAME IMAGE AS THE SHIPPING
// ONE, bit for bit. The two read-only switches add measurements; they do not
// touch a pixel. Turn a defence on only when you want to see what it does.
//
// DEMO_SEED_SCOPE      1 = one random_seed per tile (what the shipping code
//                          does; JsonMessage.m:47 calls arc4random per task)
//                      0 = ONE seed for the whole job. Then state =
//                          seed + (gy * WIDTH + gx) is the same for a given
//                          global pixel no matter which tile rendered it, so
//                          the two copies in an overlap must agree -- as far
//                          as the arithmetic agrees. Same-platform pairs
//                          should come out at exactly 0. Across platforms
//                          this stops being a question about Monte Carlo
//                          noise and becomes one about float arithmetic:
//                          contraction, intrinsics, fast-math. The audit
//                          prints the two groups separately.
//                      NOTE this interacts with DEMO_OVERLAP_BLEND: when the
//                          two copies are identical, averaging them changes
//                          nothing, so defence 2 becomes a no-op. To see
//                          defence 2 do something, leave this at 1.
//
// DEMO_FIXED_SEED      0     = draw the seed(s) with arc4random, which is what
//                              the shipping code does -- EVERY RUN DIFFERS.
//                      non-0 = derive every seed from this constant instead.
//                              Two runs then produce the same image bit for
//                              bit, so switch-on vs switch-off can be
//                              compared without the noise moving underneath.
//                              With DEMO_SEED_SCOPE 1 the per-tile seeds are
//                              hashed from the task id, so they stay as far
//                              apart as arc4random's while being repeatable.
//                              This is a measurement aid; it does not belong
//                              in a shipping build.
//
// DEMO_OVERLAP_AUDIT   Read-only. Keeps each tile's full 116x116 and, at the
//                      end, compares every pair of tiles over the region they
//                      both rendered -- 82 adjacent pairs, ~390k channel
//                      samples -- split by which machines produced the two
//                      sides. This is defence 1 measured instead of asserted:
//                      if the three platforms agree, the difference is
//                      zero-mean noise; if a PRNG disagreed, it would be a
//                      bias that does not shrink with SPP.
//                      Costs 7.4 MB.
//
// DEMO_OVERLAP_BLEND   Defence 2. The shipping composite reads the centre
//                      100x100 out of the 116x116 and never touches the 8 px
//                      ring (see the loop this generator rewrites). Every run
//                      therefore computes 48 * 116 * 116 = 645,888 pixels for
//                      a 480,000 pixel canvas -- 34.6% more than it keeps --
//                      and discards the surplus.
//                      With this on, every pixel becomes the MEAN of all the
//                      tiles that rendered it: weight 1 in a tile interior,
//                      2 in a 16 px band along each tile boundary, 4 in a
//                      16x16 corner. That is the correct implementation, and
//                      its effect is predictable: the standard deviation of
//                      the noise falls to 1/sqrt(2) in the bands and 1/2 in
//                      the corners, over 25% of the canvas.
//                      It does not close a seam. It makes a noise map.
//                      Costs 5.9 MB.
//
// DEMO_EDGE_SMOOTHING  Defence 3. -applyGlobalSmoothingToCanvas is defined in
//                      the shipping file and never called. Switching it on
//                      here ALSO rebuilds finalTexture from the canvas, which
//                      the version that did call it never did: the smoothing
//                      wrote fullResPhysicalCanvas while the PNG came from
//                      finalTexture, updated tile by tile. So the picture
//                      anyone judged "not worth keeping" was an unsmoothed
//                      one. This is the first build in which the effect
//                      reaches render_output.png at all.
//
// DEMO_SEAM_STATS      Read-only. Mean |gradient| across tile boundaries
//                      versus everywhere else. This is the seam detector: if
//                      the two are equal there is no seam to fix.
// =====================================================================
#define DEMO_SEED_SCOPE      1
#define DEMO_FIXED_SEED      0
#define DEMO_OVERLAP_AUDIT   1
#define DEMO_OVERLAP_BLEND   0
#define DEMO_EDGE_SMOOTHING  0
#define DEMO_SEAM_STATS      1

#define DEMO_MAX_TILES       64
#define DEMO_TILES_X         (WIDTH  / TILE_SIZE)
#define DEMO_TILES_Y         (HEIGHT / TILE_SIZE)""")

# ------------------------------------------------------------- 2. file statics
edit("2. file-scope buffers",
"""float *fullResPhysicalCanvas;""",
"""float *fullResPhysicalCanvas;

// APPENDIX DEMO (2026-12-14) buffers. Allocated lazily in -demoResetState and
// only for the switches that are on, so a default build pays nothing.
static float   *demoAccum     = NULL;   // running sum, DEMO_OVERLAP_BLEND
static uint8_t *demoWeight    = NULL;   // contributions per pixel, same
static float   *demoTileStore = NULL;   // 48 x 116 x 116 x 3, DEMO_OVERLAP_AUDIT
static int      demoTileX[DEMO_MAX_TILES];
static int      demoTileY[DEMO_MAX_TILES];
static uint8_t  demoTileSeen[DEMO_MAX_TILES];
static int      demoTileWho[DEMO_MAX_TILES];   // index into demoWhoNames

// Always compiled, unlike demoTileSeen, which only the audit maintains: the
// blend needs the same once-per-tile guarantee with DEMO_OVERLAP_AUDIT off.
static uint8_t  demoTileRecorded[DEMO_MAX_TILES];

// C10 (2026-12-14). Every finding this week has had the same shape: a report
// that was wrong by an ABSENCE. A 48-tile render printing 49 rows. A two-machine
// run printing five worker rows. And twice -- 12-09 tile 29, 12-14 P7 tiles 32
// and 41 -- a speculatively re-dispatched tile whose loser finished, according
// to its own log, and left no "duplicate result discarded" line behind. Each
// time it took someone noticing that a line was MISSING.
//
// So count both sides and let the program say it. The two are not required to
// match: a loser can disconnect, or never finish. The difference is the number
// worth printing.
static uint8_t  demoTileDispatched[DEMO_MAX_TILES];
static long     demoRedispatchN;
static long     demoDiscardN;""")

# ---------------------------------------------------------------- 3. property
edit("3. class extension",
"""@interface MetalViewController ()
@property (nonatomic, assign) BOOL renderFinished;
@end""",
"""@interface MetalViewController ()
@property (nonatomic, assign) BOOL renderFinished;
// APPENDIX DEMO (2026-12-14)
@property (nonatomic, assign) uint64_t demoJobSeed;
@property (nonatomic, strong) NSMutableArray<NSString *> *demoWhoNames;
@end""")

# -------------------------------------------------- 4. render start (two sites)
edit("4a. render start (setup)",
"""    fullResPhysicalCanvas = (float *)calloc(WIDTH * HEIGHT * 3, sizeof(float));

    // Start button
    self.renderStartTime  = [NSDate date];""",
"""    fullResPhysicalCanvas = (float *)calloc(WIDTH * HEIGHT * 3, sizeof(float));

    [self demoResetState];   // APPENDIX DEMO (2026-12-14)

    // Start button
    self.renderStartTime  = [NSDate date];""")

edit("4b. render start (startDistributedRendering)",
"""    // --- [ ] Start button ---
    self.renderStartTime  = [NSDate date];""",
"""    [self demoResetState];   // APPENDIX DEMO (2026-12-14)

    // --- [ ] Start button ---
    self.renderStartTime  = [NSDate date];""")

# ------------------------------------------------------------- 5. seed rewrite
edit("5. seed scope",
"""- (void)taskManager:(TaskManager *)manager didAssignTask:(JsonMessage *)taskMessage toWorker:(WorkerConnection *)worker {
    [self.networkServer sendMessage:taskMessage toWorker:worker];
}""",
"""- (void)taskManager:(TaskManager *)manager didAssignTask:(JsonMessage *)taskMessage toWorker:(WorkerConnection *)worker {
    // APPENDIX DEMO (2026-12-14) every task message -- local worker included,
    // because the local Metal worker connects over loopback TCP like any other
    // -- passes through this one line, which is why DEMO_SEED_SCOPE can live in
    // this file even though JsonMessage.m is where the seed is generated.
    //
    // C10 (2026-12-14) it is also why the re-dispatch counter can live here:
    // TaskManager logs "dispatched again" and then calls straight into this
    // method, so a second arrival for a task id we have already dispatched IS
    // the speculative re-dispatch.
    if (taskMessage.body) {
        NSInteger tid = [taskMessage.body[@"task_id"] integerValue];
        if (tid >= 0 && tid < DEMO_MAX_TILES) {
            if (demoTileDispatched[tid]) demoRedispatchN++;
            demoTileDispatched[tid] = 1;
        }
    }
    taskMessage = [self demoRewriteSeed:taskMessage];
    [self.networkServer sendMessage:taskMessage toWorker:worker];
}""")

# ---------------------------------------------------------- 6. composite loop
edit("6. composite loop",
"""    for (int y = 0; y < TILE_SIZE; y++) {
        for (int x = 0; x < TILE_SIZE; x++) {
            int srcIdx = ((y + PADDING) * RENDER_SIZE + (x + PADDING)) * 3;
            int globalX = tx + x;
            int globalY = ty + y;
            if (globalX < WIDTH && globalY < HEIGHT) {
                int canvasIdx = (globalY * WIDTH + globalX) * 3;
                fullResPhysicalCanvas[canvasIdx]     = tileData[srcIdx];
                fullResPhysicalCanvas[canvasIdx + 1] = tileData[srcIdx + 1];
                fullResPhysicalCanvas[canvasIdx + 2] = tileData[srcIdx + 2];
            }
        }
    }""",
"""    // APPENDIX DEMO (2026-12-14) record each tile EXACTLY ONCE.
    //
    // The fast guard above has its own `return`, so a duplicate caught THERE
    // never reaches this line -- and that is the common case, where the loser
    // finishes seconds later. The main-queue guard further down is the one that
    // does not come first: when both copies land within milliseconds they both
    // pass the fast guard and both arrive here. Without this check the audit
    // would relabel the tile (harmless: both copies are valid estimates) and the
    // blend accumulator would count it TWICE -- weight 2 across a whole tile
    // interior, i.e. a patch of 1/sqrt(2) noise sitting in the middle of the
    // picture. Empty tiles are the likeliest to race, both sides finishing in
    // milliseconds, and an empty tile is where such a patch is hardest to spot.
    //
    // First copy wins, which is also the Server's own policy for the canvas.
    BOOL demoFirstCopy = NO;
    if (task.taskId >= 0 && task.taskId < DEMO_MAX_TILES) {
        demoFirstCopy = !demoTileRecorded[task.taskId];
        demoTileRecorded[task.taskId] = 1;
    }
    if (!demoFirstCopy) {
        NSLog(@"[Demo] Tile %ld arrived twice past the fast guard; the second "
              @"copy is NOT recorded (audit and blend both skip it).",
              (long)task.taskId);
    }

    // Keep this tile's full 116x116 for the audit. Read-only with respect to
    // the canvas; see -demoOverlapAudit.
    if (demoFirstCopy) {
        [self demoStoreTile:tileData taskId:task.taskId x:tx y:ty worker:worker];
    }

#if !DEMO_OVERLAP_BLEND
    // Shipping behaviour: read the centre 100x100 and never look at the ring.
    // The 8 px halo that the worker computed and transmitted dies on this line.
    for (int y = 0; y < TILE_SIZE; y++) {
        for (int x = 0; x < TILE_SIZE; x++) {
            int srcIdx = ((y + PADDING) * RENDER_SIZE + (x + PADDING)) * 3;
            int globalX = tx + x;
            int globalY = ty + y;
            if (globalX < WIDTH && globalY < HEIGHT) {
                int canvasIdx = (globalY * WIDTH + globalX) * 3;
                fullResPhysicalCanvas[canvasIdx]     = tileData[srcIdx];
                fullResPhysicalCanvas[canvasIdx + 1] = tileData[srcIdx + 1];
                fullResPhysicalCanvas[canvasIdx + 2] = tileData[srcIdx + 2];
            }
        }
    }
#else
    // Defence 2 wired up: accumulate the WHOLE 116x116 with a per-pixel weight
    // and keep the canvas at the running mean. A pixel only one tile rendered
    // gets weight 1 and is therefore bit-identical to the line above; a pixel
    // two tiles rendered becomes the mean of two independent estimates.
    if (demoFirstCopy) {
        [self demoAccumulateTile:tileData x:tx y:ty];
    }
#endif""")

# ------------------------------------------------------------- 7. finish hook
edit("7. finish hook",
"""            self.statusLabel.stringValue = [NSString stringWithFormat:@"Done! %.2fs", totalTime];
            [self saveFinalTextureAsPNG];""",
"""            self.statusLabel.stringValue = [NSString stringWithFormat:@"Done! %.2fs", totalTime];
            // APPENDIX DEMO (2026-12-14) runs BEFORE the PNG and PFM are
            // written, so whatever a defence does reaches both of them.
            [self demoFinishPass];
            [self saveFinalTextureAsPNG];""")

# ------------------------------------------------- 7b/7c. C10 discard counters
# Both duplicate guards are counted. They are deliberately separate messages in
# the shipping file -- the fast one means the loser finished seconds later, the
# main-queue one means both copies landed within milliseconds -- and the tally
# has to include both or it would under-count the millisecond case.
edit("7b. fast-path discard counter",
"""        NSLog(@"[Server] Tile %ld: duplicate result discarded, already completed "
              @"by the worker that reported first", (long)task.taskId);""",
"""        demoDiscardN++;   // C10 (2026-12-14)
        NSLog(@"[Server] Tile %ld: duplicate result discarded, already completed "
              @"by the worker that reported first", (long)task.taskId);
        NSLog(@"[Demo] duplicate accounted for: %ld of %ld speculative "
              @"re-dispatches so far.", demoDiscardN, demoRedispatchN);""")

edit("7c. main-queue discard counter",
"""            NSLog(@"[Server] Tile %ld: duplicate result discarded on the main queue "
                  @"-- both copies arrived before either was marked complete",
                  (long)task.taskId);""",
"""            demoDiscardN++;   // C10 (2026-12-14)
            NSLog(@"[Server] Tile %ld: duplicate result discarded on the main queue "
                  @"-- both copies arrived before either was marked complete",
                  (long)task.taskId);
            NSLog(@"[Demo] duplicate accounted for: %ld of %ld speculative "
                  @"re-dispatches so far.", demoDiscardN, demoRedispatchN);""")

# -------------------------------------------------------------- 8. new methods
edit("8. demo methods",
"""    return hit_anything;
}

@end""",
"""    return hit_anything;
}

#pragma mark - APPENDIX DEMO (2026-12-14)

// ---------------------------------------------------------------------------
// DEMO_FIXED_SEED: a repeatable stand-in for arc4random_uniform(1000000) + 1.
//
// The shader computes state = random_seed + (gy * WIDTH + gx), and gy * WIDTH
// + gx runs up to 479,999. Two tiles whose seeds are closer together than that
// therefore share part of one stream. arc4random spreads the seeds over
// 1..1,000,000, so that already happens in the shipping build; what matters
// here is only not making it WORSE. A plain seed + taskId * k would put every
// pair of tiles a fixed k apart, so this mixes instead (splitmix64's finaliser)
// and lands in the same 1..1,000,000 range.
// ---------------------------------------------------------------------------
#if DEMO_FIXED_SEED && DEMO_SEED_SCOPE
static uint32_t demoSeedForTask(uint32_t fixed, uint32_t taskId) {
    uint64_t z = (uint64_t)fixed * 0x9E3779B97F4A7C15ULL
               + (uint64_t)(taskId + 1u) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z =  z ^ (z >> 31);
    return (uint32_t)(z % 1000000ULL) + 1u;
}
#endif

// ---------------------------------------------------------------------------
// Per-run state. Buffers are allocated only for the switches that are on.
// ---------------------------------------------------------------------------
- (void)demoResetState {
#if DEMO_FIXED_SEED
    self.demoJobSeed  = (uint64_t)DEMO_FIXED_SEED;
#else
    self.demoJobSeed  = (uint64_t)(arc4random_uniform(1000000) + 1);
#endif
    self.demoWhoNames = [NSMutableArray array];

    memset(demoTileSeen,       0, sizeof(demoTileSeen));
    memset(demoTileWho,        0, sizeof(demoTileWho));
    memset(demoTileRecorded,   0, sizeof(demoTileRecorded));
    memset(demoTileDispatched, 0, sizeof(demoTileDispatched));   // C10
    demoRedispatchN = 0;
    demoDiscardN    = 0;
    for (int i = 0; i < DEMO_MAX_TILES; i++) { demoTileX[i] = 0; demoTileY[i] = 0; }

    size_t px = (size_t)WIDTH * (size_t)HEIGHT;

#if DEMO_OVERLAP_BLEND
    if (!demoAccum)  demoAccum  = (float *)calloc(px * 3, sizeof(float));
    if (!demoWeight) demoWeight = (uint8_t *)calloc(px, sizeof(uint8_t));
    if (demoAccum)  memset(demoAccum,  0, px * 3 * sizeof(float));
    if (demoWeight) memset(demoWeight, 0, px * sizeof(uint8_t));
#endif

#if DEMO_OVERLAP_AUDIT
    size_t tileFloats = (size_t)DEMO_MAX_TILES * RENDER_SIZE * RENDER_SIZE * 3;
    if (!demoTileStore) demoTileStore = (float *)calloc(tileFloats, sizeof(float));
#endif

    NSLog(@"[Demo] ---- appendix demo build ----");
    NSLog(@"[Demo] SEED_SCOPE=%d  FIXED_SEED=%d  OVERLAP_AUDIT=%d  "
          @"OVERLAP_BLEND=%d  EDGE_SMOOTHING=%d  SEAM_STATS=%d",
          DEMO_SEED_SCOPE, DEMO_FIXED_SEED, DEMO_OVERLAP_AUDIT,
          DEMO_OVERLAP_BLEND, DEMO_EDGE_SMOOTHING, DEMO_SEAM_STATS);
#if DEMO_SEED_SCOPE
    NSLog(@"[Demo] defence 1: one seed PER TILE (shipping behaviour). The two "
          @"copies of an overlap pixel are independent estimates.");
#else
    NSLog(@"[Demo] defence 1: ONE seed for the whole job (%llu). The two copies "
          @"of an overlap pixel should now agree exactly on one platform; "
          @"across platforms what is left is float arithmetic, not noise.",
          (unsigned long long)self.demoJobSeed);
#endif
#if DEMO_FIXED_SEED
    NSLog(@"[Demo] seeds are DERIVED FROM %d, not drawn. This run is "
          @"repeatable: the same switches give the same image bit for bit. "
          @"That is what makes an on/off comparison mean anything.",
          DEMO_FIXED_SEED);
#else
    NSLog(@"[Demo] seeds come from arc4random: THIS RUN WILL NOT REPEAT. Two "
          @"runs of the same build differ by one noise realisation, which "
          @"sets a floor under anything you try to detect by comparing them.");
#endif
#if DEMO_OVERLAP_BLEND && !DEMO_SEED_SCOPE
    NSLog(@"[Demo] WARNING: OVERLAP_BLEND is on while SEED_SCOPE is 0. The two "
          @"copies of an overlap pixel are then identical, and averaging a "
          @"value with itself changes nothing -- defence 2 is a no-op in this "
          @"combination. Set SEED_SCOPE back to 1 to see it work.");
#endif
}

// ---------------------------------------------------------------------------
// DEMO_SEED_SCOPE and DEMO_FIXED_SEED both act here, because every task
// message -- the local worker's included -- goes through this one call. The
// four combinations:
//
//   SCOPE 1, FIXED 0   leave it alone: arc4random per task, per run (shipping)
//   SCOPE 0, FIXED 0   one seed for the job, drawn once per run
//   SCOPE 1, FIXED F   one seed per task, hashed from the task id (repeatable)
//   SCOPE 0, FIXED F   F for the whole job
//
// JsonMessage's body is readonly and copied on init, so the message is rebuilt
// through the public initialiser rather than mutated.
// ---------------------------------------------------------------------------
- (JsonMessage *)demoRewriteSeed:(JsonMessage *)taskMessage {
#if DEMO_SEED_SCOPE && !DEMO_FIXED_SEED
    return taskMessage;
#else
    if (!taskMessage || !taskMessage.body) return taskMessage;
    // Guard, not policy: if this ever gets called on something that is not a
    // task, leave it alone rather than inventing a seed for it.
    if (!taskMessage.body[@"random_seed"]) return taskMessage;

    uint64_t seed;
#if DEMO_SEED_SCOPE
    uint32_t taskId = (uint32_t)[taskMessage.body[@"task_id"] intValue];
    seed = (uint64_t)demoSeedForTask((uint32_t)DEMO_FIXED_SEED, taskId);
#else
    seed = self.demoJobSeed;
#endif

    NSMutableDictionary *b = [taskMessage.body mutableCopy];
    b[@"random_seed"] = @(seed);
    return [[JsonMessage alloc] initWithType:taskMessage.type
                                      header:taskMessage.header
                                        body:b];
#endif
}

// ---------------------------------------------------------------------------
// Index a worker name, so the audit can report Metal-vs-Metal separately from
// Metal-vs-Windows. Small linear scan: there are two or three machines.
//
// The name comes from workerIPMap, which this class already fills in
// -networkServer:didAcceptWorker: and in the local worker's connect path --
// including the "127.0.0.1 (Metal)" spelling. Do not re-derive it from the
// socket here; one table, one answer.
// ---------------------------------------------------------------------------
- (int)demoWhoIndexFor:(WorkerConnection *)worker {
    NSString *name = @"unknown";
    if (worker) {
        NSString *mapped = self.workerIPMap[@(worker.nativeSocket)];
        if (mapped.length) name = mapped;
    }
    NSUInteger at = [self.demoWhoNames indexOfObject:name];
    if (at == NSNotFound) {
        [self.demoWhoNames addObject:name];
        at = self.demoWhoNames.count - 1;
    }
    return (int)at;
}

// ---------------------------------------------------------------------------
// DEMO_OVERLAP_AUDIT: keep the full 116x116 exactly as it arrived.
// ---------------------------------------------------------------------------
- (void)demoStoreTile:(const float *)tileData
               taskId:(NSInteger)taskId
                    x:(int)tx
                    y:(int)ty
               worker:(WorkerConnection *)worker {
#if DEMO_OVERLAP_AUDIT
    if (!demoTileStore || !tileData) return;
    if (taskId < 0 || taskId >= DEMO_MAX_TILES) return;
    size_t stride = (size_t)RENDER_SIZE * RENDER_SIZE * 3;
    memcpy(demoTileStore + (size_t)taskId * stride, tileData, stride * sizeof(float));
    demoTileX[taskId]    = tx;
    demoTileY[taskId]    = ty;
    demoTileWho[taskId]  = [self demoWhoIndexFor:worker];
    demoTileSeen[taskId] = 1;
#else
    (void)tileData; (void)taskId; (void)tx; (void)ty; (void)worker;
#endif
}

// ---------------------------------------------------------------------------
// DEMO_OVERLAP_BLEND: accumulate the whole 116x116; canvas = running mean.
// ---------------------------------------------------------------------------
- (void)demoAccumulateTile:(const float *)tileData x:(int)tx y:(int)ty {
#if DEMO_OVERLAP_BLEND
    if (!demoAccum || !demoWeight || !tileData) return;
    for (int y = 0; y < RENDER_SIZE; y++) {
        int gy = ty + y - PADDING;
        if (gy < 0 || gy >= HEIGHT) continue;
        for (int x = 0; x < RENDER_SIZE; x++) {
            int gx = tx + x - PADDING;
            if (gx < 0 || gx >= WIDTH) continue;
            size_t src = ((size_t)y * RENDER_SIZE + x) * 3;
            size_t pix = (size_t)gy * WIDTH + gx;
            size_t dst = pix * 3;
            if (demoWeight[pix] == 255) continue;        // cannot happen; be safe
            demoAccum[dst + 0] += tileData[src + 0];
            demoAccum[dst + 1] += tileData[src + 1];
            demoAccum[dst + 2] += tileData[src + 2];
            demoWeight[pix]    += 1;
            float inv = 1.0f / (float)demoWeight[pix];
            fullResPhysicalCanvas[dst + 0] = demoAccum[dst + 0] * inv;
            fullResPhysicalCanvas[dst + 1] = demoAccum[dst + 1] * inv;
            fullResPhysicalCanvas[dst + 2] = demoAccum[dst + 2] * inv;
        }
    }
#else
    (void)tileData; (void)tx; (void)ty;
#endif
}

// ---------------------------------------------------------------------------
// Runs once, after 48/48 and before the PNG/PFM are written.
// ---------------------------------------------------------------------------
- (void)demoFinishPass {
    // C10 (2026-12-14). Printed here, which is BEFORE the PNG, the PFM and the
    // denoise -- and a late duplicate can arrive after all three. On 12-14 tile
    // 41's loser landed while OIDN was at "Denoising 7%", because the result
    // handler runs on the background queue while OIDN holds the main one. So
    // this tally is "so far", and each later arrival prints its own line.
    if (demoRedispatchN != demoDiscardN) {
        NSLog(@"[Demo] speculative re-dispatches: %ld   duplicates accounted "
              @"for: %ld (so far). The %ld-%ld difference is either still in "
              @"flight -- watch for a later 'duplicate accounted for' line, "
              @"possibly during the denoise -- or the loser never finished, or "
              @"its result never arrived at all. The third case is the one "
              @"worth chasing: on 12-09 (tile 29) and 12-14 P7 (tiles 32, 41) "
              @"the losers finished according to their own logs and left no "
              @"line here.",
              demoRedispatchN, demoDiscardN, demoRedispatchN, demoDiscardN);
    } else if (demoRedispatchN > 0) {
        NSLog(@"[Demo] speculative re-dispatches: %ld   duplicates accounted "
              @"for: %ld -- every re-dispatched tile's loser is accounted for.",
              demoRedispatchN, demoDiscardN);
    }
#if DEMO_OVERLAP_BLEND
    [self demoReportBlendWeights];
#endif
#if DEMO_OVERLAP_AUDIT
    [self demoOverlapAudit];
#endif
#if DEMO_EDGE_SMOOTHING
    NSLog(@"[Demo] defence 3: calling -applyGlobalSmoothingToCanvas, then "
          @"rebuilding finalTexture from the canvas. The shipping file does "
          @"neither; the version that did the first did not do the second, "
          @"which is why its PNG was never actually smoothed.");
    [self applyGlobalSmoothingToCanvas];
    [self demoRebuildFinalTextureFromCanvas];
#endif
#if DEMO_SEAM_STATS
    [self demoSeamStats];
#endif
}

// ---------------------------------------------------------------------------
// Defence 1, measured. For every pair of tiles, audit the region BOTH of them
// rendered. Adjacent tiles share a 16 px band; diagonal neighbours share a
// 16x16 corner; everything else intersects in nothing and is skipped.
// ---------------------------------------------------------------------------
- (void)demoOverlapAudit {
#if DEMO_OVERLAP_AUDIT
    if (!demoTileStore) return;

    int K = (int)self.demoWhoNames.count;
    if (K <= 0) return;
    if (K > 8) K = 8;

    // C8/C9 (2026-12-14, added after the first full P0-P7 run).
    //
    // C8 -- "mean|A-B| is small" does not say WHICH of two very different things
    // happened: every sample differing a little, or a handful differing a lot. In
    // the 12-14 data mean|A-B| was 7e-04 while max|A-B| was 1.3e-01, which is the
    // second shape -- one float comparison tips the other way and the whole path
    // diverges from there. eqN answers that in one number.
    //
    // C9 -- a pair group whose overlap happens to sit entirely on background reads
    // EXACTLY 0 no matter whether the platforms agree, because a ray that escapes
    // on its first bounce returns a deterministic value. That is what the 12-14
    // P7 "Win vs Metal: 0.000e+00" line was, and it is not evidence of anything.
    // nzN says how much of the group had any light in it at all.
    double n[8][8], sumD[8][8], sumAbs[8][8], maxAbs[8][8], eqN[8][8], nzN[8][8];
    memset(n, 0, sizeof(n)); memset(sumD, 0, sizeof(sumD));
    memset(sumAbs, 0, sizeof(sumAbs)); memset(maxAbs, 0, sizeof(maxAbs));
    memset(eqN, 0, sizeof(eqN));       memset(nzN, 0, sizeof(nzN));

    size_t stride = (size_t)RENDER_SIZE * RENDER_SIZE * 3;
    int pairs = 0;

    for (int a = 0; a < DEMO_MAX_TILES; a++) {
        if (!demoTileSeen[a]) continue;
        for (int b = a + 1; b < DEMO_MAX_TILES; b++) {
            if (!demoTileSeen[b]) continue;

            int ax0 = demoTileX[a] - PADDING, ax1 = demoTileX[a] + TILE_SIZE + PADDING - 1;
            int ay0 = demoTileY[a] - PADDING, ay1 = demoTileY[a] + TILE_SIZE + PADDING - 1;
            int bx0 = demoTileX[b] - PADDING, bx1 = demoTileX[b] + TILE_SIZE + PADDING - 1;
            int by0 = demoTileY[b] - PADDING, by1 = demoTileY[b] + TILE_SIZE + PADDING - 1;

            int x0 = MAX(ax0, bx0), x1 = MIN(ax1, bx1);
            int y0 = MAX(ay0, by0), y1 = MIN(ay1, by1);
            x0 = MAX(x0, 0); y0 = MAX(y0, 0);
            x1 = MIN(x1, WIDTH - 1); y1 = MIN(y1, HEIGHT - 1);
            if (x0 > x1 || y0 > y1) continue;

            int ia = demoTileWho[a], ib = demoTileWho[b];
            if (ia > ib) { int t = ia; ia = ib; ib = t; }
            if (ia >= K || ib >= K) continue;
            pairs++;

            const float *pa = demoTileStore + (size_t)a * stride;
            const float *pb = demoTileStore + (size_t)b * stride;

            for (int gy = y0; gy <= y1; gy++) {
                for (int gx = x0; gx <= x1; gx++) {
                    size_t ja = (((size_t)(gy - demoTileY[a] + PADDING)) * RENDER_SIZE
                                 + (size_t)(gx - demoTileX[a] + PADDING)) * 3;
                    size_t jb = (((size_t)(gy - demoTileY[b] + PADDING)) * RENDER_SIZE
                                 + (size_t)(gx - demoTileX[b] + PADDING)) * 3;
                    for (int c = 0; c < 3; c++) {
                        double d  = (double)pa[ja + c] - (double)pb[jb + c];
                        double ad = fabs(d);
                        n[ia][ib]      += 1.0;
                        sumD[ia][ib]   += d;
                        sumAbs[ia][ib] += ad;
                        if (ad == 0.0) eqN[ia][ib] += 1.0;                 // C8
                        if (pa[ja + c] != 0.0f || pb[jb + c] != 0.0f)      // C9
                            nzN[ia][ib] += 1.0;
                        if (ad > maxAbs[ia][ib]) maxAbs[ia][ib] = ad;
                    }
                }
            }
        }
    }

    NSLog(@"[Demo] ===== defence 1: overlap audit =====");
    NSLog(@"[Demo] %d tile pairs share a rendered region. For each pair the two "
          @"workers computed the SAME global pixels independently.", pairs);
    for (int i = 0; i < K; i++) {
        for (int j = i; j < K; j++) {
            if (n[i][j] <= 0.0) continue;
            NSLog(@"[Demo]   %@  vs  %@",
                  self.demoWhoNames[i], self.demoWhoNames[j]);
            NSLog(@"[Demo]     samples %.0f   mean(A-B) %+.3e   mean|A-B| %.3e   "
                  @"max|A-B| %.3e",
                  n[i][j], sumD[i][j] / n[i][j], sumAbs[i][j] / n[i][j], maxAbs[i][j]);
            NSLog(@"[Demo]     identical %.2f%%   lit %.2f%%   "
                  @"(identical: samples where the two sides agree bit for bit. "
                  @"lit: samples where either side is non-zero -- a group at 0%% "
                  @"lit is all background and its numbers mean nothing.)",
                  eqN[i][j] / n[i][j] * 100.0, nzN[i][j] / n[i][j] * 100.0);
        }
    }
#if DEMO_SEED_SCOPE
    NSLog(@"[Demo]   Read it like this: mean(A-B) near zero and max|A-B| of the "
          @"same order as the per-pixel noise means the two sides disagree only "
          @"by Monte Carlo noise -- which is what defence 1 promises. A BIAS in "
          @"mean(A-B), or a max that does not shrink when SPP rises, would mean "
          @"the platforms do not agree.");
#else
    NSLog(@"[Demo]   With one seed for the whole job, max|A-B| above should be "
          @"EXACTLY 0.000e+00 for every pair. Anything else means two platforms "
          @"produced different bits for the same (gx, gy, seed, scene).");
#endif
#endif
}

// ---------------------------------------------------------------------------
// Defence 2, accounted for. How much of the canvas ended up averaged.
// ---------------------------------------------------------------------------
- (void)demoReportBlendWeights {
#if DEMO_OVERLAP_BLEND
    if (!demoWeight) return;
    size_t px = (size_t)WIDTH * (size_t)HEIGHT;
    long hist[9] = {0};
    for (size_t i = 0; i < px; i++) {
        int w = demoWeight[i];
        if (w > 8) w = 8;
        hist[w]++;
    }
    NSLog(@"[Demo] ===== defence 2: overlap blending =====");
    NSLog(@"[Demo] Pixels computed this run: %ld (48 x 116 x 116). Canvas: %ld.",
          (long)(DEMO_TILES_X * DEMO_TILES_Y * RENDER_SIZE * RENDER_SIZE), (long)px);
    for (int w = 0; w <= 8; w++) {
        if (!hist[w]) continue;
        NSLog(@"[Demo]   weight %d: %7ld px (%5.1f%%)   noise sigma x %.3f",
              w, hist[w], 100.0 * hist[w] / (double)px,
              w > 0 ? 1.0 / sqrt((double)w) : 0.0);
    }
    NSLog(@"[Demo]   Averaging does not remove a seam -- there was none to "
          @"remove. It leaves bands whose noise level differs from the tile "
          @"interiors, which is a new non-uniformity, not a repair.");
#endif
}

// ---------------------------------------------------------------------------
// Defence 3 needs this: the shipping PNG comes from finalTexture, which is
// filled tile by tile, so anything written to the canvas afterwards never
// reaches it. Same gamma expression as the per-tile path, deliberately.
// ---------------------------------------------------------------------------
- (void)demoRebuildFinalTextureFromCanvas {
    if (!self.finalTexture || !fullResPhysicalCanvas) return;
    size_t px = (size_t)WIDTH * (size_t)HEIGHT;
    uint8_t *rgba = (uint8_t *)malloc(px * 4);
    if (!rgba) return;
    for (size_t i = 0; i < px; i++) {
        float r = fullResPhysicalCanvas[i * 3 + 0];
        float g = fullResPhysicalCanvas[i * 3 + 1];
        float b = fullResPhysicalCanvas[i * 3 + 2];
        r = powf(fmaxf(0.0f, r), 0.4545f);
        g = powf(fmaxf(0.0f, g), 0.4545f);
        b = powf(fmaxf(0.0f, b), 0.4545f);
        rgba[i * 4 + 0] = (uint8_t)(fminf(r, 1.0f) * 255.0f);
        rgba[i * 4 + 1] = (uint8_t)(fminf(g, 1.0f) * 255.0f);
        rgba[i * 4 + 2] = (uint8_t)(fminf(b, 1.0f) * 255.0f);
        rgba[i * 4 + 3] = 255;
    }
    [self.finalTexture replaceRegion:MTLRegionMake2D(0, 0, WIDTH, HEIGHT)
                         mipmapLevel:0
                           withBytes:rgba
                         bytesPerRow:WIDTH * 4];
    free(rgba);
    self.metalView.needsDisplay = YES;
    NSLog(@"[Demo] finalTexture rebuilt from the canvas (%ld px).", (long)px);
}

// ---------------------------------------------------------------------------
// C7 (2026-12-14). Comparator for the median below.
// ---------------------------------------------------------------------------
#if DEMO_SEAM_STATS
static int demoCmpDouble(const void *p, const void *q) {
    double a = *(const double *)p, b = *(const double *)q;
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
}
#endif

// ---------------------------------------------------------------------------
// The seam detector. |gradient| across tile boundaries versus elsewhere.
// If the two are equal, the thing the other two defences exist to fix is not
// there. Measured on the canvas, so it reflects whatever is switched on.
//
// C7 (2026-12-14, after the first full P0-P7 run). The first version reported
// the MEAN only, and the mean is the wrong statistic here. The canvas is
// LINEAR and UNCLAMPED: in this scene the light reaches 20.0 while a typical
// pixel sits near 0.1. A 5x5 blur that smears the lit edge where it crosses a
// tile boundary therefore produces gradients around 4.0 -- hundreds of times
// the typical value. In the 12-14 P6 data fewer than 100 of the 8,200 boundary
// samples carried 91% of the whole sum, and the two statistics disagreed about
// the DIRECTION of the effect:
//
//     mean   ratio 0.858 -> 2.125   "the smoothing created a seam"
//     median ratio 1.119 -> 0.154   "the smoothing removed one"
//
// The PNG, where every one of those bright pixels clamps to 255, agreed with
// the median. So both are printed, and the median is the one to read.
// ---------------------------------------------------------------------------
- (void)demoSeamStats {
#if DEMO_SEAM_STATS
    if (!fullResPhysicalCanvas) return;

    const long onCap  = (long)(WIDTH / TILE_SIZE) * HEIGHT
                      + (long)(HEIGHT / TILE_SIZE) * WIDTH;        // >= 8200
    const long offCap = (long)HEIGHT * (WIDTH - 1) + (long)WIDTH * (HEIGHT - 1);
    double *onV  = (double *)malloc(sizeof(double) * (size_t)onCap);
    double *offV = (double *)malloc(sizeof(double) * (size_t)offCap);
    if (!onV || !offV) {
        free(onV); free(offV);
        NSLog(@"[Demo] seam detector skipped: could not allocate %.1f MB.",
              (double)(sizeof(double) * (size_t)(onCap + offCap)) / 1048576.0);
        return;
    }

    double onB = 0.0, offB = 0.0; long onN = 0, offN = 0;

    for (int y = 0; y < HEIGHT; y++) {
        for (int x = 1; x < WIDTH; x++) {
            size_t i = ((size_t)y * WIDTH + x) * 3;
            size_t j = ((size_t)y * WIDTH + (x - 1)) * 3;
            double d = (fabs(fullResPhysicalCanvas[i + 0] - fullResPhysicalCanvas[j + 0])
                      + fabs(fullResPhysicalCanvas[i + 1] - fullResPhysicalCanvas[j + 1])
                      + fabs(fullResPhysicalCanvas[i + 2] - fullResPhysicalCanvas[j + 2])) / 3.0;
            if (x % TILE_SIZE == 0) { onB += d; onV[onN++] = d; }
            else                    { offB += d; offV[offN++] = d; }
        }
    }
    for (int y = 1; y < HEIGHT; y++) {
        for (int x = 0; x < WIDTH; x++) {
            size_t i = ((size_t)y * WIDTH + x) * 3;
            size_t j = ((size_t)(y - 1) * WIDTH + x) * 3;
            double d = (fabs(fullResPhysicalCanvas[i + 0] - fullResPhysicalCanvas[j + 0])
                      + fabs(fullResPhysicalCanvas[i + 1] - fullResPhysicalCanvas[j + 1])
                      + fabs(fullResPhysicalCanvas[i + 2] - fullResPhysicalCanvas[j + 2])) / 3.0;
            if (y % TILE_SIZE == 0) { onB += d; onV[onN++] = d; }
            else                    { offB += d; offV[offN++] = d; }
        }
    }

    qsort(onV,  (size_t)onN,  sizeof(double), demoCmpDouble);
    qsort(offV, (size_t)offN, sizeof(double), demoCmpDouble);
    double onMed  = onN  ? onV[onN  / 2] : 0.0;
    double offMed = offN ? offV[offN / 2] : 0.0;

    // How concentrated is the mean? If a handful of samples carry most of the
    // sum, the mean is describing those samples and not the boundary.
    double top = 0.0; long topK = onN / 100 > 0 ? onN / 100 : 1;   // top 1%
    for (long k = 0; k < topK; k++) top += onV[onN - 1 - k];

    double a = onN  ? onB  / (double)onN  : 0.0;
    double b = offN ? offB / (double)offN : 0.0;

    NSLog(@"[Demo] ===== seam detector =====");
    NSLog(@"[Demo]                            %10s %10s", "mean", "median");
    NSLog(@"[Demo]   across tile boundaries : %10.5f %10.5f  (%ld samples)",
          a, onMed, onN);
    NSLog(@"[Demo]   everywhere else        : %10.5f %10.5f  (%ld samples)",
          b, offMed, offN);
    NSLog(@"[Demo]   ratio                  : %10.3f %10.3f",
          b > 0.0 ? a / b : 0.0, offMed > 0.0 ? onMed / offMed : 0.0);
    NSLog(@"[Demo]   1.000 means the tile boundaries are indistinguishable from "
          @"any other line in the picture. READ THE MEDIAN: this canvas is "
          @"linear and unclamped, so a few pixels on a lit edge can carry the "
          @"mean on their own.");
    NSLog(@"[Demo]   concentration: the largest %ld boundary samples (%.2f%%) "
          @"carry %.1f%% of the boundary mean. Above ~50%% the mean is "
          @"describing those samples, not the boundary.",
          topK, (double)topK / (double)onN * 100.0, top / onB * 100.0);

    free(onV); free(offV);
#endif
}

@end""")


def build(src, quiet=False):
    """Apply every edit, or none. Returns the generated text."""
    bad = []
    for name, old, new in EDITS:
        c = src.count(old)
        if not quiet:
            print("  anchor %-42s %d" % (name, c))
        if c != 1:
            bad.append((name, c))
    if bad:
        sys.exit("\nANCHOR MISS -- nothing written:\n" +
                 "\n".join("  %s found %d times (need 1)" % (n, c) for n, c in bad))

    out = src
    for name, old, new in EDITS:
        out = out.replace(old, new, 1)
    return out


def check():
    """Is the generated file still what this script would produce right now?

    The demo file is a snapshot. Nothing in it follows %s when that changes,
    so the appendix's claim -- "the same renderer, with the defences wired
    up" -- goes quietly stale. This turns remembering into checking.
    """ % SRC
    for p in (SRC, DST):
        if not os.path.exists(p):
            sys.exit("NOT FOUND: %s" % p)
    src = io.open(SRC, encoding="utf-8", errors="surrogateescape").read()
    if MARKER in src:
        sys.exit("REFUSING: %s contains the demo marker -- that is the demo\n"
                 "file, not the shipping one. Did a swap not get put back?" % SRC)

    want = build(src, quiet=True).split("\n")
    have = io.open(DST, encoding="utf-8", errors="surrogateescape").read().split("\n")

    if want == have:
        print("  IN SYNC   %s matches what %s produces from the current %s."
              % (DST, os.path.basename(__file__), SRC))
        return 0

    print("  OUT OF SYNC  %s is not what this script produces from the current"
          % DST)
    print("               %s. Either %s changed since it was generated, or the" % (SRC, SRC))
    print("               demo file was edited by hand. Regenerate it.\n")
    print("  want %d lines, have %d lines" % (len(want), len(have)))
    import difflib
    n = 0
    for line in difflib.unified_diff(have, want, DST, "regenerated",
                                     lineterm="", n=1):
        print("  " + line)
        n += 1
        if n > 60:
            print("  ... (truncated)")
            break
    return 1


def main():
    if "--check" in sys.argv[1:]:
        sys.exit(check())

    if not os.path.exists(SRC):
        sys.exit("NOT FOUND: %s -- run this from the directory that holds it." % SRC)
    src = io.open(SRC, encoding="utf-8", errors="surrogateescape").read()

    if MARKER in src:
        sys.exit("REFUSING: %s already contains the demo marker. Run this on the\n"
                 "SHIPPING file, not on a generated one." % SRC)

    out = build(src)

    io.open(DST, "w", encoding="utf-8", errors="surrogateescape").write(out)
    print("\n  OK  wrote %s  (%d lines, was %d)"
          % (DST, out.count("\n") + 1, src.count("\n") + 1))
    print("""
  HOW TO USE IT -- do NOT add this file to the Xcode target.

  Under Xcode 16 a .m dropped into a synchronized source folder is added to
  the target automatically, and two @implementation MetalViewController in
  one target will not link. Keep this file OUTSIDE the source folder and
  swap the contents instead, so the target always sees one filename:

      cd <the folder holding %s>
      cp %s %s.bak        # keep the real one
      cp <this file> %s
      ...                 # run the demo
      cp %s.bak %s        # put it back

  The ONE rule for the backup name: it must NOT end in .m, or Xcode compiles
  it too and the duplicate @implementation will not link. ".m.bak" is safe
  and is already in .gitignore; ".m.bak.m" is what broke the project once.

  This file is GENERATED. Do not edit it by hand: edit this script and run
  it again. Run it with --check after any change to %s to find out whether
  the two have drifted apart.""" % (SRC, SRC, SRC, SRC, SRC, SRC, SRC))


if __name__ == "__main__":
    main()
