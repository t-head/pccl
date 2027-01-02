#
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

BUILDDIR ?= $(abspath ../../build)
OBJDIR := $(BUILDDIR)/obj/llvm_ir
LIBDIR := $(BUILDDIR)/lib
INCDIR := $(BUILDDIR)/include
RAW := $(OBJDIR)/libpccl_device.bc.unoptimized
OPTIMIZED := $(OBJDIR)/libpccl_device.bc.optimized
IR := $(OBJDIR)/libpccl_device.ll
EXPORTS := $(OBJDIR)/exports.txt
# LLVM 13 treats the public API list literally. Pass exact names on all SDKs.
PUBLIC_NAMES = sed -nE '/^define (internal|private) /d; s/^define .*@(pccl[A-Z][[:alnum:]_]*)[(].*/\1/p'

.PHONY: build clean
.DELETE_ON_ERROR:
build: $(LIBDIR)/libpccl_device.bc $(LIBDIR)/libnccl_device.bc \
       $(INCDIR)/pccl_device_wrapper.h $(INCDIR)/nccl_device_wrapper.h

ifneq ($(MAKECMDGOALS),clean)
include ../../makefiles/common.mk
comma := ,
ifneq ($(words $(subst $(comma), ,$(BITCODE_LIB_ARCH))),1)
$(error BITCODE_LIB_ARCH must name one PPU architecture)
endif
ifeq ($(filter ppu_%,$(BITCODE_LIB_ARCH)),)
$(error BITCODE_LIB_ARCH must name one PPU architecture)
endif
LLVM_SUFFIX := $(PCCL_IR_TOOL_SUFFIX)
OPT ?= $(PPU_SDK)/bin/opt$(LLVM_SUFFIX)
LLVM_DIS ?= $(PPU_SDK)/bin/llvm-dis$(LLVM_SUFFIX)
LLVM_AS ?= $(PPU_SDK)/bin/llvm-as$(LLVM_SUFFIX)
endif

# Regenerate on explicit builds, including changes of architecture, SDK and
# installed device headers. No LLVM tools are needed by the default build.
.PHONY: FORCE
$(RAW): pccl_device_wrapper__impl.h pccl_device_wrapper.h FORCE
	mkdir -p $(OBJDIR) $(LIBDIR)
	$(HGCC) -x hg --opt-bc -dopt 1 -std=c++17 -arch=$(BITCODE_LIB_ARCH) \
	  -DPCCL_OS_LINUX -DPCCL_HGGC_VERSION=$(PCCL_HGGC_VERSION) -D__clang_llvm_bitcode_lib__ \
	  -I$(INCDIR) $(PPU_INC:%=-I%) $< -o $@

$(OPTIMIZED): $(RAW)
	$(LLVM_DIS) $< -o - | $(PUBLIC_NAMES) | LC_ALL=C sort -u > $(EXPORTS)
	grep -qx pcclGinBarrierSessionInitAllContexts $(EXPORTS)
	grep -qx pcclGinPut $(EXPORTS)
	grep -qx pcclTeamLsa $(EXPORTS)
	$(OPT) --passes='internalize,inline,globaldce' -internalize-public-api-file=$(EXPORTS) $< -o $@

$(IR): $(OPTIMIZED)
	$(LLVM_DIS) $< -o $@
	$(PUBLIC_NAMES) $@ | LC_ALL=C sort -u | diff -u $(EXPORTS) -

$(LIBDIR)/libpccl_device.bc: $(IR)
	$(LLVM_AS) $< -o $@

# The CUDA compatibility frontend calls nccl* C symbols by name. Translate
# definitions AND references, preserving PPU lowering, attributes and types.
$(LIBDIR)/libnccl_device.bc: $(IR)
	sed -E 's/@pccl([A-Z])/@nccl\1/g' $< > $(OBJDIR)/libnccl_device.ll
	$(LLVM_AS) $(OBJDIR)/libnccl_device.ll -o $@

$(INCDIR)/pccl_device_wrapper.h: pccl_device_wrapper.h
	install -m 644 $< $@

$(INCDIR)/nccl_device_wrapper.h: pccl_device_wrapper.h Makefile
	sed -e 's/pccl/nccl/g' -e 's/PCCL/NCCL/g' -e 's/hggc::/cuda::/g' $< > $@

clean:
	$(RM) -r $(OBJDIR)
	$(RM) $(LIBDIR)/libpccl_device.bc $(LIBDIR)/libnccl_device.bc
	$(RM) $(INCDIR)/pccl_device_wrapper.h $(INCDIR)/nccl_device_wrapper.h
