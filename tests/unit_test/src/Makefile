#
# SPDX-FileCopyrightText: Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information
#

include ./makefiles/common.mk

##### dirs
PCCL_HOME ?= ../../../build
HGFLAGS += -I$(PCCL_HOME)/include/
COMMON_LDFLAGS += -L$(PCCL_HOME)/lib

BUILDDIR ?= ../build

.PHONY : build clean

##### target files
HGFLAGS += -I../include
CXXFLAGS += -I../include
HGFLAGS += -x hg \
              --maxrregcount=${MAX_VREGS} \
              $(shell echo "$(PPU_OPTION)" | sed "s/;/ /g")
ifneq ($(USE_SIMT), 1)
  HGFLAGS += --no-simt
endif

ifeq ($(MPI), 1)
  MPI_INCDIRS := $(shell mpicc --showme:incdirs)
  MPI_LIBDIRS := $(shell mpicc --showme:libdirs)
  HGFLAGS += -DMPI_SUPPORT -DOMPI_SKIP_MPICXX $(addprefix -I,$(MPI_INCDIRS))
  COMMON_LDFLAGS += $(addprefix -L,$(MPI_LIBDIRS)) -lmpi
endif

define build_func
  @printf "Compiling  %-35s > %s\n" $(2).cu $(1)
  mkdir -p ${BUILDDIR}
  $(HGCC) $(HGFLAGS) -c -o $(1).o $(2).cu
  $(HGCC) -o $(1) $(1).o $(HGLDFLAGS)
  @if [ $(KEEP) -eq 0 ]; then \
    rm $(1).o; \
  fi
endef

# Compile the same source twice; only its OKI kernel section uses RDC.
# hgcc final linking leaves RDC kernels unregistered, so use $(CXX).
define build_func_rdc
  @printf "Compiling  %-35s > %s (rdc)\n" $(2).cu $(1)
  mkdir -p ${BUILDDIR}
  $(HGCC) $(HGFLAGS) -c -o $(1).o $(2).cu
  $(HGCC) $(HGFLAGS) $(RDC_OPTION) -DP2P_OKI_KERNELS_ONLY -c -o $(1).oki.o $(2).cu
  $(HGCC) -dlink $(DEVLINK_FLAGS) $(1).oki.o $(OKI_DEV_LIB) -o $(1).devlink.o
  $(HOST_CXX) -o $(1) $(1).o $(1).oki.o $(1).devlink.o $(OKI_DEV_LIB) $(OKI_HOST_LDFLAGS)
  @if [ $(KEEP) -eq 0 ]; then \
    rm $(1).o $(1).oki.o $(1).devlink.o; \
  fi
endef

BIN_FILES_LIST := collPcclUnit sendRecvPcclUnit hggcGraphUnit pcclCommAbort pcclGroupSimulateEnd pcclCommMemManager
ifeq ($(MPI), 1)
BIN_FILES_LIST += pcclCommShrink pcclCommGrow pcclCommRevoke
endif
BIN_FILES := $(BIN_FILES_LIST:%=${BUILDDIR}/%Test)
# bench_oki uses one SIMT warp per QP, independently of USE_SIMT for other tests.
ifeq ($(USE_OKI), 1)
BIN_FILES += ${BUILDDIR}/bench_oki
endif


info:
	@printf '%s\n' \
		'=================================================' \
		'  PPU_ARCHS      : $(PPU_ARCHS)'                   \
		'  HGCC           : $(HGCC)'                        \
		'=================================================' \

build: info ${BIN_FILES}

clean:
	rm -rf ${BUILDDIR}
	rm -f *.o *.s *.hgfb* *.hggci *.lk *.bc a.out* *host-* *hggc-* *splitter*

${BUILDDIR}/sendRecvPcclUnitTest: sendRecvPcclUnitTest.cu
	$(call build_func, $@, sendRecvPcclUnitTest)

${BUILDDIR}/collPcclUnitTest: collPcclUnitTest.cu
	$(call build_func, $@, collPcclUnitTest)

${BUILDDIR}/hggcGraphUnitTest: hggcGraphUnitTest.cu
	$(call build_func, $@, hggcGraphUnitTest)

ifeq ($(MPI), 1)
${BUILDDIR}/pcclCommShrinkTest: pcclCommShrinkTest.cu
	$(call build_func, $@, pcclCommShrinkTest)

${BUILDDIR}/pcclCommGrowTest: pcclCommGrowTest.cu
	$(call build_func, $@, pcclCommGrowTest)

${BUILDDIR}/pcclCommRevokeTest: pcclCommRevokeTest.cu
	$(call build_func, $@, pcclCommRevokeTest)
endif

${BUILDDIR}/pcclCommAbortTest: pcclCommAbortTest.cu
	$(call build_func, $@, pcclCommAbortTest)

${BUILDDIR}/pcclCommMemManagerTest: pcclCommMemManagerTest.cu
	$(call build_func, $@, pcclCommMemManagerTest)

${BUILDDIR}/pcclGroupSimulateEndTest: pcclGroupSimulateEndTest.cu
	$(call build_func, $@, pcclGroupSimulateEndTest)

# All of bench_oki is one RDC translation unit. Keep SIMT on compile and dlink.
ifeq ($(USE_OKI), 1)
${BUILDDIR}/bench_oki: bench_oki.cu Makefile makefiles/common.mk
	@printf "Compiling  %-35s > %s (SIMT RDC)\n" bench_oki.cu $@
	mkdir -p ${BUILDDIR}
	$(HGCC) $(filter-out --no-simt,$(HGFLAGS)) $(RDC_OPTION) -c $< -o $@.o
	$(HGCC) -dlink $(filter-out --no-simt,$(DEVLINK_FLAGS)) $@.o $(OKI_DEV_LIB) -o $@.devlink.o
	$(HOST_CXX) -o $@ $@.o $@.devlink.o $(OKI_DEV_LIB) $(OKI_HOST_LDFLAGS)
else
${BUILDDIR}/bench_oki:
	@echo "bench_oki requires an ltOki-enabled SDK (USE_OKI=1)." >&2
	@false
endif

.PHONY: ce_oki_mixed
ce_oki_mixed: ${BUILDDIR}/ce_oki_mixed_test

${BUILDDIR}/ce_oki_mixed_test: ce_oki_mixed_test.cc Makefile makefiles/common.mk $(PCCL_HOME)/lib/libpccl.so
	@printf "Compiling  %-35s > %s\n" $< $@
	mkdir -p ${BUILDDIR}
	$(HGCC) $(HGFLAGS) -DPCCL_OS_LINUX \
	  -DPCCL_HGGC_VERSION=$(HGGC_VERSION_CODE) -DSWITCH_TO_HGGCRT -I../../../src \
	  -I../../../src/include -I../../../src/include/drv_eit -I../../../src/include/plugin \
	  -O2 $< -L$(PCCL_HOME)/lib $(filter-out -lmpi,$(HGLDFLAGS)) \
	  -ldl -lrt -lpthread -Xlinker --export-dynamic -o $@

# Compile the production host helper without pulling in device dispatch or libpccl.
EXT_KERNEL_DIR := $(abspath ../../../ext-kernel)
EXT_KERNEL_HEADERS := $(wildcard $(EXT_KERNEL_DIR)/src/*.h $(EXT_KERNEL_DIR)/pccl/*.h)

.PHONY: check-oneshot-host check-oneshot-guard
check-oneshot-host: $(BUILDDIR)/kernelLaunchConfigTest
	$<

$(BUILDDIR)/kernelLaunchConfigTest: kernelLaunchConfigTest.cc $(EXT_KERNEL_DIR)/src/customDeviceUtils.cu \
                                  $(EXT_KERNEL_HEADERS) Makefile makefiles/common.mk
	mkdir -p $(BUILDDIR)
	$(HOST_CXX) $(CXXSTD) -O2 -ffunction-sections -fdata-sections -I$(PPU_INC) -include hggc_runtime.h \
	  -I$(EXT_KERNEL_DIR) -I$(EXT_KERNEL_DIR)/src -x c++ $< $(EXT_KERNEL_DIR)/src/customDeviceUtils.cu \
	  -Wl,--gc-sections -o $@

# FP32 AllReduce counts elements per rank. collPcclUnitTest takes the total for AllGather.
# Each case lists the base size in KiB, the offset in 16-byte packs per rank,
# the expected block count, and the expected KiB per block.
check-oneshot-guard: $(BUILDDIR)/collPcclUnitTest
	@set -eu; log=$$(mktemp); trap 'rm -f "$$log"' EXIT; \
	unset NCCL_ALGO PCCL_ALGO NCCL_PROTO PCCL_PROTO; \
	export PCCL_ENABLE_EXT_KERNEL=1 PCCL_DEBUG=INFO PCCL_DEBUG_SUBSYS=EXT; \
	export PCCL_DEBUG_FILE= PCCL_PER_COMM_HASH_DEBUG_FILE= PCCL_DEBUG_DEV=-1 PCCL_DEBUG_TIMESTAMP_LEVELS=; \
	lib="$(abspath $(PCCL_HOME))/lib"; \
	for so in libpccl.so libpccl-ext-kernel.so; do \
	  test -r "$$lib/$$so" || { echo "Missing or unreadable $$lib/$$so" >&2; exit 1; }; \
	done; \
	export PCCL_EXT_KERNEL_PLUGIN="$$lib/libpccl-ext-kernel.so"; \
	export LD_LIBRARY_PATH="$$lib$${LD_LIBRARY_PATH:+:$$LD_LIBRARY_PATH}"; \
	export PCCL_CUSTOM_ALLREDUCE_STRATEGY=0 PCCL_CUSTOM_ALLREDUCE_BLOCK_NUM=32 PCCL_CUSTOM_ALLREDUCE_THREAD_NUM=1024; \
	for op in AllReduce AllGather; do \
	  width=4; dtype=7; parts=1; \
	  if [ "$$op" = AllGather ]; then width=1; dtype=0; parts=2; fi; \
	  for spec in '512 1 17 32' '768 0 24 32' '768 -1 24 32' '768 1 25 32' '960 0 30 32' '1280 0 27 48'; do \
	    set -- $$spec; kib=$$1; delta=$$2; blocks=$$3; slice_kib=$$4; \
	    bytes=$$((kib * 1024 + delta * 16 * parts)); \
	    elems=$$((bytes / 4)); total=$$((bytes / width)); count=$$((total / parts)); \
	    slice=$$((slice_kib * 1024 / width)); \
	    echo "$$op: $$bytes bytes (expect $$blocks blocks)"; \
	    timeout -k 10 120 "$<" --coll_type="$$op" --num_elems="$$elems" --num_gpus=2 --num_iterations=1 \
	      --dtype=float --check_guards >"$$log" 2>&1 || { status=$$?; cat "$$log"; exit "$$status"; }; \
	    route="Coll $$op, count $$count, datatype $$dtype, ext kernel, strategy:0"; \
	    grid="blocksPerGrid:$$blocks threadsPerBlock:1024, eltsPerBlock:$$slice, eltsTotal:$$total"; \
	    awk -v expected_route="$$route" -v expected_grid="$$grid" ' \
	      BEGIN { grid_pattern = "^" expected_grid ", bufEltsPerBlock: [0-9]+$$" } \
	      $$0 == "BUFFER_GUARDS_OK" { completed = 1; next } \
	      match($$0, /^\[[^]]+\]\[[0-9]+:[0-9]+\]\[[0-9]+\]\[[^]]+\] PCCL INFO (\[[^]]+\] )?EXT: /) { \
	        message = substr($$0, RLENGTH + 1); \
	        if (message !~ /^(Coll |blocksPerGrid:)/) next; \
	        split($$0, header, /\]\[/); dev = header[3]; \
	        if (dev !~ /^[01]$$/) { print "Unexpected device " dev; bad = 1; next } \
	        if (message ~ /^Coll /) { \
	          saw_route[dev] = 1; \
	          if (message == expected_route) next; \
	        } else { \
	          saw_grid[dev] = 1; \
	          if (message ~ grid_pattern && (!first_grid || message == first_grid)) { \
	            first_grid = message; next; \
	          } \
	        } \
	        print "Device " dev ": unexpected or conflicting record: " message; bad = 1; \
	      } \
	      END { \
	        if (!completed) { print "Missing guard completion marker"; bad = 1 } \
	        for (dev = 0; dev < 2; ++dev) { \
	          if (!saw_route[dev]) { print "Device " dev ": missing " expected_route; bad = 1 } \
	          if (!saw_grid[dev]) { print "Device " dev ": missing " expected_grid; bad = 1 } \
	        } \
	        exit (bad ? 1 : 0); \
	      }' "$$log" >&2 || { cat "$$log"; exit 1; }; \
	  done; \
	done
