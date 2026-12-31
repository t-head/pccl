#
# SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Modifications Copyright (c) 2023-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# See LICENSE.txt for more license information
#

include ../../../makefiles/common.mk

PCCL_BUILD_INCLUDE ?= $(PCCL_ROOT)/build/include
INC := ./pccl $(PCCL_BUILD_INCLUDE) $(PCCL_ROOT)/src/include

LIB_NAME = libpccl-tuner.so
BUILDDIR ?= $(PCCL_ROOT)/build/lib
PLUGIN_SO:=$(BUILDDIR)/$(LIB_NAME)

build: $(PLUGIN_SO)

$(PLUGIN_SO): plugin.c
	mkdir -p $(BUILDDIR)
	$(CXX) $(INC:%=-I%) $(PPU_INC:%=-I%) $(if $(PCCL_SRC_ROOT),$(FILE_PREFIX_MAP)=$(PCCL_SRC_ROOT)=.) $(CXXSTD) -fPIC -shared -o $@ -Wl,-soname,$(LIB_NAME) $^

clean:
	rm -f $(PLUGIN_SO)
