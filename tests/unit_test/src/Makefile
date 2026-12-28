#
# SPDX-FileCopyrightText: Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information
#

include ../../../makefiles/common.mk

##### dirs
PCCL_HOME ?= $(PCCL_ROOT)/build
BUILDDIR ?= ../build

##### link & ltOki flags
# Override root common.mk's device-link HGLDFLAGS with unit-test executable
# link flags. Library flags are shared by hgcc and the OKI host-compiler final link.
HGGCRT_LDFLAG = -lhggc_wrapper -lhg_wrapper
COMMON_LDFLAGS = $(PPU_LIB:%=-L%) $(HGGCRT_LDFLAG) -lpccl -lhgml -L$(PCCL_HOME)/lib
# Required coverage flags must survive command-line LDFLAGS overrides.
# Keep user flags intact and avoid duplicating coverage from LDFLAGS below.
HOST_LDFLAGS = $(LDFLAGS) $(filter-out $(LDFLAGS),$(GCOV_FLAGS))
HGLDFLAGS = $(COMMON_LDFLAGS) $(HOST_LDFLAGS:%=-Xcompiler %) $(HGCC_CCBIN)

# ltOki requires RDC, explicit device linking, and a host-compiler final link.
ifeq ($(HGGC_HAS_OKI), 1)
  # Override root common.mk's USE_SIMT-based default: the LTO module has SIMT
  # e_flags even for --no-simt builds.
  OKI_DEV_LIB = $(PPU_LIB)/liblt_oki_device_simt.a
  RDC_OPTION := -rdc=true -dlto
  DEVLINK_FLAGS := -Xcompiler -fPIC -dlto $(PPU_LIB:%=-L%) $(PPU_ARCH_FLAGS) $(HGCC_CCBIN)
  ifneq ($(USE_SIMT), 1)
    DEVLINK_FLAGS += --no-simt
  endif
  OKI_HOST_LDFLAGS = $(COMMON_LDFLAGS) $(HOST_LDFLAGS) -llt_oki -lrt
  HGFLAGS += -DOKI_SUPPORT
endif

ifneq ($(DEBUG), 0)
  HGFLAGS += -lineinfo -DTRACE
endif

.PHONY : build clean

##### target files
HGFLAGS += -I$(PCCL_HOME)/include/ -I../include -x hg --maxrregcount=${MAX_VREGS}
ifneq ($(USE_SIMT), 1)
  HGFLAGS += --no-simt
endif

ifeq ($(MPI), 1)
  MPI_INCDIRS := $(shell mpicc --showme:incdirs)
  MPI_LIBDIRS := $(shell mpicc --showme:libdirs)
  HGFLAGS += -DMPI_SUPPORT -DOMPI_SKIP_MPICXX $(addprefix -I,$(MPI_INCDIRS))
  COMMON_LDFLAGS += $(addprefix -L,$(MPI_LIBDIRS)) -lmpi
endif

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
BIN_FILES_LIST += pcclLaunchOrder
ifeq ($(MPI), 1)
BIN_FILES_LIST += pcclCommShrink pcclCommGrow pcclCommRevoke pcclSymkGroup
BIN_FILES_LIST += pcclGinWindow
$(BUILDDIR)/pcclSymkGroupTest: HGFLAGS += -I$(PCCL_ROOT)/src/include/drv_eit
endif
TEST_BINS := $(BIN_FILES_LIST:%=${BUILDDIR}/%Test)
BIN_FILES := $(TEST_BINS)
# bench_oki uses one SIMT warp per QP, independently of USE_SIMT for other tests.
ifeq ($(HGGC_HAS_OKI), 1)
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
	rm -f *.o *.s *.hgfb* *.hggci *.lk *.bc *.gcno *.gcda a.out* *host-* *hggc-* *splitter*

$(TEST_BINS): ${BUILDDIR}/%Test: %Test.cu
	@printf "Compiling  %-35s > %s\n" $< $@
	mkdir -p ${BUILDDIR}
	$(HGCC) $(HGFLAGS) -c -o $@.o $<
	$(HGCC) -o $@ $@.o $(HGLDFLAGS)
	@if [ $(KEEP) -eq 0 ]; then \
	  rm $@.o; \
	fi

# All of bench_oki is one RDC translation unit. Keep SIMT on compile and dlink.
ifeq ($(HGGC_HAS_OKI), 1)
${BUILDDIR}/bench_oki: bench_oki.cu Makefile $(COMMON_MK)
	@printf "Compiling  %-35s > %s (SIMT RDC)\n" bench_oki.cu $@
	mkdir -p ${BUILDDIR}
	$(HGCC) $(filter-out --no-simt,$(HGFLAGS)) $(RDC_OPTION) -c $< -o $@.o
	$(HGCC) -dlink $(filter-out --no-simt,$(DEVLINK_FLAGS)) $@.o $(OKI_DEV_LIB) -o $@.devlink.o
	$(HOST_CXX) -o $@ $@.o $@.devlink.o $(OKI_DEV_LIB) $(OKI_HOST_LDFLAGS)
else
${BUILDDIR}/bench_oki:
	@echo "bench_oki requires an ltOki-enabled SDK (HGGC_HAS_OKI=1)." >&2
	@false
endif

.PHONY: ce_oki_mixed
ce_oki_mixed: ${BUILDDIR}/ce_oki_mixed_test

${BUILDDIR}/ce_oki_mixed_test: ce_oki_mixed_test.cc Makefile $(COMMON_MK) $(PCCL_HOME)/lib/libpccl.so
	@printf "Compiling  %-35s > %s\n" $< $@
	mkdir -p ${BUILDDIR}
	$(HGCC) $(HGFLAGS) \
	  $(addprefix -I$(PCCL_ROOT)/,src src/include src/include/drv_eit src/include/plugin) \
	  -O2 $< -L$(PCCL_HOME)/lib $(filter-out -lmpi,$(HGLDFLAGS)) \
	  -ldl -lrt -lpthread -Xlinker --export-dynamic -o $@

GTEST_DIR ?= $(abspath ../../3rd_party/gtest)
GTEST_LIB := $(GTEST_DIR)/lib/libgtest.a
GTEST_BIN := $(BUILDDIR)/pcclUnitTest

$(GTEST_LIB):
	@bash ../../3rd_party/setup_gtest.sh $(GTEST_DIR)

GTEST_CXXFLAGS := $(CXXFLAGS) $(if $(filter 1,$(MPI)),-DMPI_SUPPORT) -I$(GTEST_DIR)/include -Igtest
# Rebuild pcclUnitTest when its compiler or flags (e.g. MPI=0/1) change.
GTEST_FLAGS_STAMP := $(BUILDDIR)/.pcclUnitTest.flags
.PHONY: FORCE
$(GTEST_FLAGS_STAMP): FORCE
	@mkdir -p $(BUILDDIR)
	@printf '%s\n' "$(HOST_CXX) $(GTEST_CXXFLAGS) $(HOST_LDFLAGS)" | cmp -s - $@ || \
	  printf '%s\n' "$(HOST_CXX) $(GTEST_CXXFLAGS) $(HOST_LDFLAGS)" > $@

$(GTEST_BIN): $(wildcard gtest/*.cc gtest/*.h) $(GTEST_LIB) $(GTEST_FLAGS_STAMP) Makefile $(COMMON_MK)
	@printf "Compiling  %-35s > %s\n" "pcclUnitTest" $@
	@mkdir -p $(BUILDDIR)
	$(HOST_CXX) $(GTEST_CXXFLAGS) $(wildcard gtest/*.cc) -o $@ $(GTEST_LIB) $(HOST_LDFLAGS) -lpthread

# Extract the production helpers at build time. The host matrix only needs
# Python and its sibling worker at run time, including in a relocated build.
LAUNCH_RACE_INPUTS := $(addprefix $(PCCL_ROOT)/src/,group.cc enqueue.cc init.cc misc/param.cc misc/strongstream.cc \
                      include/comm.h include/group.h include/param.h include/strongstream.h include/utils.h)
$(BUILDDIR)/pcclLaunchRaceTest: ../../launch_race_test.py ../../launch_race_test.cc $(LAUNCH_RACE_INPUTS) \
                               $(GTEST_FLAGS_STAMP) Makefile
	@mkdir -p $(BUILDDIR)
	CXX="$(HOST_CXX)" python3 $< --build-only $@

$(BUILDDIR)/launch_race_test.py: ../../launch_race_test.py
	@mkdir -p $(BUILDDIR)
	install -m 755 $< $@

build: $(GTEST_BIN) $(BUILDDIR)/pcclLaunchRaceTest $(BUILDDIR)/launch_race_test.py
