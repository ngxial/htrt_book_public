# Copyright (c) 2026 Ray Chang. Licensed under the MIT License.
# Companion code for "Heterogeneous Distributed Ray Tracing"
#
################################################################################
# cornell_jetson.cu -- Jetson Orin Nano worker
#
# Derived from the generic template used for the CUDA-book examples. The
# changes from that template are listed at the bottom of this file, with the
# reason for each one.
#
#   make                      release build (NO -G), SCENE_MODE=1
#   make BUILD=debug          device-debug build (-G) -- SEE THE WARNING BELOW
#   make SCENE_MODE=4         pick the scene
#   make NEE=1                turn on the NEE double-counting fix
#   make asserts              compile only, no link -- checks the A-10 contract
#   make modes                compile all four scene modes, no link
#   make clean
################################################################################

NAME        := cornell_jetson
CUDA_PATH   := /usr/local/cuda
HOST_CXX    := aarch64-linux-gnu-g++

# Jetson Orin Nano is Ampere, SM 8.7
TARGET_ARCH := compute_87
SM_CODE     := sm_87

# ---- knobs -------------------------------------------------------------
BUILD      ?= release
SCENE_MODE ?= 1
NEE        ?= 0
STD        := c++14
DEPLOY_DIR := ../../Linux

# ############################################################################
# ## WARNING -- WHY THE DEFAULT IS NOT -G
# ##
# ## -G is device debug. It switches off essentially every GPU optimisation:
# ## register allocation, instruction scheduling, loop unrolling, inlining.
# ##
# ## This is not "debug is a bit slower". Measured on the Windows worker,
# ## same tile, same scene, same SPP:
# ##
# ##     Debug (-G)   786.663 s
# ##     Release        3.743 s      -> 210x
# ##
# ## The project's published per-tile numbers were wrong for about a year
# ## because of exactly this, and the thing that gave it away was not a
# ## performance analysis -- it was a path in a log that read
# ## x64\Debug\hdraytracing.exe.
# ##
# ## So: -G belongs in a cuda-gdb session and nowhere near a measurement.
# ## The old template had -g -G hard-coded in BOTH the compile and the link
# ## rule with no way to turn them off.
# ############################################################################
ifeq ($(BUILD),debug)
  OPT_FLAGS := -g -G -O0 -DJETSON_DEBUG_BUILD=1
  BUILD_TAG := DEBUG (-G, device debug -- NOT usable for timing)
else
  # -lineinfo keeps source line mapping for nsys/ncu profiling. Unlike -G it
  # does not disable optimisation, so timings stay valid.
  OPT_FLAGS := -O3 -lineinfo
  BUILD_TAG := RELEASE
endif

# NOTE: --use_fast_math is deliberately NOT here. It would change the
# numerics on this end only, so the tiles this worker returns would no longer
# match the ones from aabb.metal and cornell_win.cu -- which shows up as a
# visible seam in the composited frame, not as an error.

DEFINES  := -DSCENE_MODE=$(SCENE_MODE) -DNEE_DOUBLE_COUNT_FIX=$(NEE)
NVCCGEN  := -gencode arch=$(TARGET_ARCH),code=$(SM_CODE)
NVCC     := $(CUDA_PATH)/bin/nvcc -ccbin $(HOST_CXX) -std=$(STD)

# Host-compiler warnings. The source is warning-clean under -Wall -Wextra;
# keeping them on is how it stays that way.
XFLAGS   := -Xcompiler -Wall,-Wextra

# cornell_jetson.cu includes <jsoncpp/json/json.h> and nothing else that needs
# a -I. The template's -I for the CUDA samples Common/ and for CUDA-Programs
# include/ are not used by this file.
INCLUDES := -I /usr/include
LIBS     := -L /usr/lib/aarch64-linux-gnu -ljsoncpp
# The template also linked opencv_core / imgproc / videoio / highgui. This
# file uses OpenCV ZERO times, and those -L paths pointed into a personal
# workspace -- if that directory moves, the link breaks for no reason.

# ---- rules -------------------------------------------------------------
.PHONY: all build run clean echo asserts modes

all: build

build: $(NAME)
	@echo "---- built $(NAME): $(BUILD_TAG), SCENE_MODE=$(SCENE_MODE), NEE_DOUBLE_COUNT_FIX=$(NEE)"

$(NAME).o: $(NAME).cu
	$(NVCC) $(OPT_FLAGS) $(XFLAGS) $(DEFINES) $(INCLUDES) $(NVCCGEN) -c $< -o $@

$(NAME): $(NAME).o
	$(NVCC) $(OPT_FLAGS) $(NVCCGEN) -o $@ $< $(LIBS)
	@mkdir -p $(DEPLOY_DIR)
	@cp $@ $(DEPLOY_DIR)/ && echo "---- copied to $(DEPLOY_DIR)/"

# A-10: compile only. The 38 static_asserts either pass or they stop the build
# and name the struct member that disagrees. No GPU and no linking needed.
asserts:
	@echo "---- checking the wire-format contract (38 static_asserts)"
	$(NVCC) $(OPT_FLAGS) $(XFLAGS) $(DEFINES) $(INCLUDES) $(NVCCGEN) \
	        -c $(NAME).cu -o /dev/null
	@echo "---- OK: all static_asserts pass for SCENE_MODE=$(SCENE_MODE)"

modes:
	@for m in 1 2 3 4; do \
	  printf '---- SCENE_MODE=%s ' $$m; \
	  $(NVCC) $(OPT_FLAGS) $(XFLAGS) -DSCENE_MODE=$$m -DNEE_DOUBLE_COUNT_FIX=$(NEE) \
	          $(INCLUDES) $(NVCCGEN) -c $(NAME).cu -o /dev/null \
	    && echo "OK" || echo "FAILED"; \
	done

run: build
	./$(NAME)

clean:
	rm -f $(NAME) $(NAME).o
	rm -f $(DEPLOY_DIR)/$(NAME)

echo:
	$(info NAME       = $(NAME))
	$(info BUILD      = $(BUILD)  -> $(BUILD_TAG))
	$(info OPT_FLAGS  = $(OPT_FLAGS))
	$(info DEFINES    = $(DEFINES))
	@true

################################################################################
# Changes from the CUDA-book template, and why
#
# 1. -g -G no longer unconditional.  It was hard-coded in both the compile and
#    the link rule. -G costs 210x on this project's own measurements, and the
#    numbers it produces look plausible, which is what makes it dangerous.
#    Now: release by default, BUILD=debug to opt in.
#
# 2. -O3 added.  The template had no optimisation flag at all, so even the host
#    code was built unoptimised.
#
# 3. -lineinfo instead of -G for profiling.  Keeps source-line mapping for
#    nsys / ncu without switching optimisation off.
#
# 4. OpenCV removed.  Four -l flags and several -L paths into
#    /home/parallels/work/opencv_aach64/lib, for a file that uses OpenCV zero
#    times.
#
# 5. CUDA-samples and CUDA-Programs include paths removed.  Not used by this
#    file (no helper_cuda.h, no cx::).
#
# 6. -std=c++14 pinned.  nvcc's default changes with the CUDA version (11.x is
#    c++14, 12.x is c++17); the source targets c++14.
#
# 7. -m64 dropped.  It is an x86 option; on aarch64 it is meaningless.
#
# 8. mkdir -p before the deploy copy.  The template ran
#    cp $(NAME) ../../Linux/ inside the link rule, so a missing directory
#    failed the build after a successful link.
#
# 9. SCENE_MODE / NEE passed in from the command line instead of edited in the
#    source. The three kernels (aabb.metal, cornell_win.cu, cornell_jetson.cu)
#    must agree on NEE_DOUBLE_COUNT_FIX, and a command-line switch makes that
#    easier to keep straight than three source edits.
#
# 10. --use_fast_math left off deliberately -- see the note above.
#
# 11. -Xcompiler -Wall,-Wextra added. The source is warning-clean under those;
#     turning them on is how it stays that way.
################################################################################
