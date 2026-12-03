#
# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information
#

.DEFAULT_GOAL := build
include ../../../makefiles/common.mk

BUILDDIR ?= $(abspath ../../../build)
PCCL_SOURCE_HOME := $(abspath ../../..)
OBJDIR := $(BUILDDIR)/obj/plugins/gin/eic
PLUGIN_SO := $(BUILDDIR)/lib/libpccl-gin-eic.so
INCDIRS := $(PCCL_SOURCE_HOME)/src/include $(PCCL_SOURCE_HOME)/src/include/plugin \
           $(PCCL_SOURCE_HOME)/src $(BUILDDIR)/include
SOURCES := gin_eic.cc gin_host_eic.cc
OBJECTS := $(SOURCES:%.cc=$(OBJDIR)/%.o)

.PHONY: build clean check-headers check-host
build: $(PLUGIN_SO)

EIC_ONLY := -DPCCL_GIN_GDAKI_ENABLE=0 -DPCCL_GIN_PROXY_ENABLE=0 -DPCCLX_GIN_TROCE_ENABLE=0
HEADER_FLAGS := -std=c++17 -O2 -hgbin -DPCCL_OS_LINUX -DPCCL_HGGC_VERSION=$(PCCL_HGGC_VERSION) -I$(BUILDDIR)/include

# Compile against the exported include tree, just as a device API consumer does.
check-headers:
	@mkdir -p $(OBJDIR)/tests
	$(HGCC) $(HEADER_FLAGS) $(EIC_ONLY) tests/backend.hg -o $(OBJDIR)/tests/backend.hgbin
	$(HGCC) $(HEADER_FLAGS) tests/public.hg -o $(OBJDIR)/tests/public.hgbin
	$(HGCC) $(HEADER_FLAGS) $(EIC_ONLY) -DEIC_ONLY tests/public.hg -o $(OBJDIR)/tests/public-eic.hgbin

check-host: $(PLUGIN_SO)
	@mkdir -p $(OBJDIR)/tests
	$(CXX) $(CXXFLAGS) $(INCDIRS:%=-I%) -UNDEBUG tests/host.cc -o $(OBJDIR)/tests/host \
	  -L$(BUILDDIR)/lib -lpccl $(PPU_LIB:%=-L%) -lhggc_wrapper -lhg_wrapper -pthread -ldl
	LD_LIBRARY_PATH=$(BUILDDIR)/lib:$(PPU_LIB):$$LD_LIBRARY_PATH $(OBJDIR)/tests/host

$(OBJDIR)/%.o: %.cc
	@mkdir -p $(OBJDIR)
	$(CXX) $(CXXFLAGS) $(INCDIRS:%=-I%) -MMD -MP -c $< -o $@

$(PLUGIN_SO): $(OBJECTS) exports.map $(BUILDDIR)/lib/libpccl.so
	$(CXX) -shared -Wl,-z,defs -Wl,--version-script=exports.map \
	  -Wl,-soname,libpccl-gin-eic.so -Wl,-rpath,'$$ORIGIN' \
	  -o $@ $(OBJECTS) -L$(BUILDDIR)/lib -lpccl $(PPU_LIB:%=-L%) \
	  -lhggc_wrapper -lhg_wrapper -lpthread -ldl $(LDFLAGS)

clean:
	rm -rf $(OBJDIR)
	rm -f $(PLUGIN_SO)

-include $(OBJECTS:%.o=%.d)
