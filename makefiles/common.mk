#
# SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Modifications Copyright (c) 2020-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# See LICENSE.txt for more license information
#

COMMON_MK := $(abspath $(lastword $(MAKEFILE_LIST)))
PCCL_ROOT := $(abspath $(dir $(COMMON_MK))..)

# Build against the installed PPU SDK.
PPU_SDK ?= /usr/local/PPU_SDK

HGCC ?= $(PPU_SDK)/bin/hgcc
ifeq ($(wildcard $(HGCC)),)
  HGCC = hgcc
endif

ifeq (, $(shell which $(HGCC) 2>/dev/null))
  $(error "$(HGCC) Not Found. Please set PPU_SDK to a path with PPU SDK >= 2.1 installed.")
endif

HGGC_VERSION := $(shell $(HGCC) --version 2>/dev/null | sed -n 's/^Release version \([^ ,]*\).*/\1/p')
ifeq ($(HGGC_VERSION),)
  # Older hgcc versions do not report the SDK release.
  HGGC_VERSION := $(shell echo $(PPU_SDK) | sed -n 's|.*/PPU_SDK_v*\([0-9][0-9.]*\).*|\1|p')
endif
ifeq ($(HGGC_VERSION),)
  HGGC_VERSION := 0.0.0
endif

HGGC_MAJOR = $(shell echo $(HGGC_VERSION) | cut -d "." -f 1)
HGGC_MINOR = $(shell echo $(HGGC_VERSION) | cut -d "." -f 2)
HGGC_PATCH = $(shell echo $(HGGC_VERSION) | cut -d "." -f 3 | sed 's/[^0-9].*//')
HGGC_PATCH := $(if $(HGGC_PATCH),$(HGGC_PATCH),0)
$(info HGGC_VERSION ${HGGC_MAJOR}.${HGGC_MINOR}.${HGGC_PATCH})

# expr prints 0 but exits with status 1 for the unknown-version fallback.
PCCL_HGGC_VERSION := $(or $(shell expr $(HGGC_MAJOR) \* 10000 + $(HGGC_MINOR) \* 100 + $(HGGC_PATCH) 2>/dev/null),0)
HGGC_HAS_OKI := $(shell test "$(PCCL_HGGC_VERSION)" -ge 20200 2>/dev/null && echo 1 || echo 0)

PPU_LIB ?= $(PPU_SDK)/lib
PPU_INC ?= $(PPU_SDK)/include
ifeq ($(HGGC_HAS_OKI), 1)
  ifeq ($(USE_SIMT), 1)
    OKI_DEV_LIB ?= $(PPU_SDK)/lib/liblt_oki_device_simt.a
  else
    OKI_DEV_LIB ?= $(PPU_SDK)/lib/liblt_oki_device_simd.a
  endif
endif

PREFIX ?= /usr/local
VERBOSE ?= 0
KEEP ?= 0
DEBUG ?= 0
TRACE ?= 0
PROFAPI ?= 0
NET_PROFILER ?= 0
HGTX ?= 1
KERNEL_LOOPBACK ?= 0
MAX_VREGS ?= 96
DISABLE_TESTS ?= 1
NO_DLTO ?= 1

HGGCRT_MAJOR := $(shell $(HGCC) --version 2>/dev/null | sed -n 's/^Runtime API version v\([0-9][0-9]*\)$$/\1/p')
ifeq ($(HGGCRT_MAJOR),)
  # Older SDKs record the runtime version in VERSION.txt next to bin/.
  HGCC_BINDIR := $(dir $(shell command -v $(HGCC) 2>/dev/null))
  HGGCRT_MAJOR := $(shell sed -n 's/^hggcrt_version:v\([0-9][0-9]*\)$$/\1/p' "$(HGCC_BINDIR)../VERSION.txt" 2>/dev/null)
endif
ifeq ($(shell test "$(HGGCRT_MAJOR)" -ge 3 2>/dev/null && echo 1),1)
  CXXSTD ?= -std=c++17
else
  CXXSTD ?= -std=c++14
endif

# Fatbin compression. -compress-all compresses every device image.
# --compress-mode=size selects the highest-ratio setting, which shrinks the
# fatbin by about 45% without changing the generated code.
HGCC_COMPRESS := -Xhgfatbin -compress-all --compress-mode=size

# Maxrregcount needs to be set accordingly to NCCL_MAX_NTHREADS (otherwise it will cause kernel launch errors)
# 512 : 120, 640 : 96, 768 : 80, 1024 : 60
#
# We would not have to set this if we used __launch_bounds__, but this only works on kernels, not on functions.

CXXFLAGS   := -DHGGC_MAJOR=$(HGGC_MAJOR) -DHGGC_MINOR=$(HGGC_MINOR) \
              -DPCCL_HGGC_VERSION=$(PCCL_HGGC_VERSION) -fPIC \
              -Wall -Wno-unused-function -Wno-sign-compare -Wno-deprecated-declarations \
              $(CXXSTD) -Wvla \
              $(PPU_INC:%=-I%) \
              -DPCCL_OS_LINUX \
              $(CXXFLAGS)

HGFLAGS    := $(CXXSTD) -Xcompiler -fPIC \
              -DPCCL_OS_LINUX -DPCCL_HGGC_VERSION=$(PCCL_HGGC_VERSION) $(PPU_INC:%=-I%) \
              $(HGCC_COMPRESS)

HGCC_THREADS ?= 1
HGFLAGS += --threads $(HGCC_THREADS)
HGLDFLAGS += --threads $(HGCC_THREADS)

ifneq ($(PCCL_SRC_ROOT),)
  CXXFLAGS += $(FILE_PREFIX_MAP)=$(PCCL_SRC_ROOT)=.
  HGFLAGS += -Xcompiler $(FILE_PREFIX_MAP)=$(PCCL_SRC_ROOT)=.
endif

HGFLAGS += $(shell echo "$(PPU_OPTION)" | sed "s/;/ /g")
HGLDFLAGS  := $(PPU_LIB:%=-L%) $(HGCC_COMPRESS)

ifeq ($(NO_DLTO), 1)
  RDC_OPTION := -rdc=true
else
  RDC_OPTION := -rdc=true -dlto
  HGFLAGS += -O3
  HGLDFLAGS += -dlto
endif

HOST_CXX ?= $(CXX)
ifeq ($(strip $(HOST_CXX)),)
  HOST_CXX := g++
endif
ifneq ($(PPU_HOST_ARCH),$(PPU_TARGET_ARCH))
  HOST_CXX := $(PPU_TARGET_ARCH)-linux-gnu-g++
  HGCC_CCBIN := -ccbin $(HOST_CXX)
  HGFLAGS += $(HGCC_CCBIN)
  HGLDFLAGS += $(HGCC_CCBIN)
endif

ifeq ($(CC), 1)
  CXXFLAGS += -fprofile-arcs -ftest-coverage
  LDFLAGS +=  -fprofile-arcs
endif

# Device bitcode contains target-specific intrinsics and is single-architecture.
BITCODE_LIB_ARCH ?= ppu_15
# Multi-LLVM SDKs select the device frontend by architecture. The unversioned
# LLVM tools can point to a different major (e.g. LLVM 18 vs 13 for ppu_15).
# Expand only when building or consuming bitcode. Older SDKs use plain clang.
PCCL_IR_TOOL_SUFFIX = $(shell $(HGCC) --dryrun --bc -x hg -arch=$(BITCODE_LIB_ARCH) /dev/null -o /dev/null 2>&1 | \
  sed -nE 's@.*/clang(-[0-9]+) -cc1 -triple ppu .*@\1@p')
PPU_ARCHS := all-ppu
PPU_ARCH_FLAGS := $(addprefix -arch=,$(shell echo "$(PPU_ARCHS)" | tr ',' ' '))
HGFLAGS += $(PPU_ARCH_FLAGS)
HGLDFLAGS += $(PPU_ARCH_FLAGS)

########## GCOV ##########
GCOV ?= 0 # disable by default.
GCOV_FLAGS := $(if $(filter 0,${GCOV} ${DEBUG}),,--coverage) # only gcov=1 and debug =1
CXXFLAGS += ${GCOV_FLAGS}
HGFLAGS += ${GCOV_FLAGS:%=-Xcompiler %}
LDFLAGS += ${GCOV_FLAGS}
HGLDFLAGS += ${GCOV_FLAGS:%=-Xcompiler %}
########## GCOV ##########

ifeq ($(DEBUG), 0)
  CXXFLAGS += -O3 -g
  HGFLAGS  += -dopt 3
else
  CXXFLAGS += -O0 -g -ggdb3
  HGFLAGS  += -dopt 0 -G -g
endif

ifneq ($(VERBOSE), 0)
  HGFLAGS += -Xcompiler -Wall,-Wextra,-Wno-unused-parameter -res-usage
  CXXFLAGS  += -Wall -Wextra -fpermissive
else
  CXXFLAGS  += -Werror
.SILENT:
endif

ifneq ($(TRACE), 0)
  CXXFLAGS += -DENABLE_TRACE
endif

ifneq ($(KERNEL_LOOPBACK), 0)
  HGFLAGS += -DKERNEL_LOOPBACK
  CXXFLAGS  += -DKERNEL_LOOPBACK
endif

ifeq ($(NO_TSM), 1)
  CXXFLAGS  += -DNO_TSM
  HGFLAGS += -DNO_TSM
endif

ifeq ($(NET_BYPASS), 1)
  CXXFLAGS  += -DNET_BYPASS
endif

ifeq ($(LOAD_BYPASS), 1)
  CXXFLAGS  += -DLOAD_BYPASS
  HGFLAGS += -DLOAD_BYPASS
endif

ifeq ($(STORE_BYPASS), 1)
  CXXFLAGS  += -DSTORE_BYPASS
  HGFLAGS += -DSTORE_BYPASS
endif

ifeq ($(HGTX), 0)
  CXXFLAGS  += -DHGTX_DISABLE
else
  alios = $(shell cat /etc/os-release | grep -i alios)
  ifneq ($(alios),)    #  add -DHGTX3_USE_CHECKED_OVERLOADS_FOR_GET=0 for alios, compile issue
    CXXFLAGS += -DHGTX3_USE_CHECKED_OVERLOADS_FOR_GET=0
  endif
endif

ifeq ($(KEEP), 1)
  HGFLAGS += -keep -lineinfo
endif

ifeq ($(DOCA_DEBUG), 1)
  HGFLAGS += -DPCCL_DEVICE_GIN_GDAKI_ENABLE_DEBUG
endif

ifneq ($(PROFAPI), 0)
  CXXFLAGS += -DPROFAPI
endif

ifneq ($(NET_PROFILER), 0)
  CXXFLAGS += -DNCCL_ENABLE_NET_PROFILING=1
endif
