#*************************************************************************
# SPDX-FileCopyrightText: Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information
#*************************************************************************

.DEFAULT_GOAL := build

include ../../makefiles/common.mk

INC := src/ ./
HGGCRT_LDFLAG = -lhggc_wrapper -lhg_wrapper

LIB_NAME = libpccl-ext-kernel.so
BUILDDIR ?= $(PCCL_ROOT)/build/lib
PLUGIN_SO := $(BUILDDIR)/$(LIB_NAME)
OBJDIR := $(abspath $(BUILDDIR)/../obj)/plugins/kernel

CXXFLAGS += -Wno-address-of-temporary

# hgcc is only used to compile objects; the final .so is linked by gcc
# (cross ${PPU_TARGET_ARCH}-linux-gnu-g++ when cross compiling), the same
# way src/Makefile links libpccl.so.
HGCC_CFLAGS := $(HGFLAGS) -x hg --no-simt $(INC:%=-I%) $(CXXFLAGS:%=-Xcompiler %)

SRCS := src/plugin.c src/customAllReduceKernels.cu src/customAllGatherKernels.cu \
        src/customReduceScatterKernels.cu src/customKernels.cu src/customDeviceUtils.cu \
        src/ext_kernel_dispatch.cc src/ext_topo.c
HDRS := $(wildcard pccl/*.h src/*.h src/*.cuh)
OBJS := $(patsubst src/%.c,$(OBJDIR)/%.o,$(filter %.c,$(SRCS))) \
        $(patsubst src/%.cu,$(OBJDIR)/%.o,$(filter %.cu,$(SRCS))) \
        $(patsubst src/%.cc,$(OBJDIR)/%.o,$(filter %.cc,$(SRCS)))

build: $(PLUGIN_SO)

HOST_TEST := $(OBJDIR)/tests/kernelLaunchConfigTest

.PHONY: check-host
check-host: $(HOST_TEST)
	LD_LIBRARY_PATH=$(PPU_LIB):$$LD_LIBRARY_PATH $<

$(OBJDIR)/tests/%.o: tests/%.cc $(HDRS)
	@printf "Compiling  %-35s > %s\n" $< $@
	mkdir -p $(@D)
	$(HGCC) $(HGCC_CFLAGS) -c $< -o $@

# customDeviceUtils.o also references setDispatchStrategy from ext_kernel_dispatch.o.
$(HOST_TEST): $(HOST_TEST).o $(OBJDIR)/customDeviceUtils.o $(OBJDIR)/ext_kernel_dispatch.o
	$(HOST_CXX) -o $@ $^ -L$(PPU_LIB) $(HGGCRT_LDFLAG) $(LDFLAGS)

$(OBJDIR)/%.o: src/%.c $(HDRS)
	@printf "Compiling  %-35s > %s\n" $< $@
	mkdir -p $(OBJDIR)
	$(HGCC) $(HGCC_CFLAGS) -c $< -o $@

$(OBJDIR)/%.o: src/%.cu $(HDRS)
	@printf "Compiling  %-35s > %s\n" $< $@
	mkdir -p $(OBJDIR)
	$(HGCC) $(HGCC_CFLAGS) -c $< -o $@

$(OBJDIR)/%.o: src/%.cc $(HDRS)
	@printf "Compiling  %-35s > %s\n" $< $@
	mkdir -p $(OBJDIR)
	$(HGCC) $(HGCC_CFLAGS) -c $< -o $@

$(PLUGIN_SO): $(OBJS)
	@printf "Linking    %-35s > %s\n" $(LIB_NAME) $@
	mkdir -p $(BUILDDIR)
	$(HOST_CXX) -shared -fPIC -Wl,-soname=$(LIB_NAME) -o $@ $(OBJS) -L$(PPU_LIB) $(HGGCRT_LDFLAG) $(LDFLAGS)

clean:
	rm -rf $(OBJDIR)
	rm -f $(PLUGIN_SO)
