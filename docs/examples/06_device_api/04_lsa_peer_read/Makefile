# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include ../../../../makefiles/common.mk
include ../../../../makefiles/examples.mk

TARGET := lsa_peer_read
COMMON := ../../common
INCLUDES := -I$(COMMON)/include $(INCLUDES)
LLVM_LINK ?= $(PPU_SDK)/bin/llvm-link$(PCCL_IR_TOOL_SUFFIX)
IR_LIB := $(PCCL_HOME)/lib/libpccl_device.bc
HEADERS := $(COMMON)/include/utils.h $(COMMON)/include/pccl_utils.h

ifeq ($(MPI),1)
HOST_CXX_CMD := $(MPICXX)
RUN := $(MPIRUN) -np 2
else
HOST_CXX_CMD := $(CXX) -pthread
RUN := NTHREADS=2
endif

all: $(TARGET)

main.o: main.cu $(HEADERS)
	$(HGCC) $(HGFLAGS) $(INCLUDES) -c $< -o $@

# Recompile the small host launcher when switching between MPI and pthread.
$(TARGET): main.o FORCE
	$(HOST_CXX_CMD) $(CXXFLAGS) $(INCLUDES) $< $(COMMON)/src/utils.cc $(LIBRARIES) $(LDFLAGS) -o $@

test: $(TARGET)
	$(RUN) ./$(TARGET)

# Keep IR tool dependencies out of the default C++ example.
ir: $(TARGET)_ir peer.hgbin

$(TARGET)_ir: main.cu FORCE
	$(HOST_CXX_CMD) $(CXXFLAGS) $(INCLUDES) -DPCCL_EXAMPLE_IR -x c++ $< $(COMMON)/src/utils.cc \
	  $(LIBRARIES) $(LDFLAGS) -o $@

peer.bc: peer_ir.cu FORCE
	$(HGCC) -std=c++17 -x hg --bc -arch=$(BITCODE_LIB_ARCH) $(INCLUDES) -DPCCL_OS_LINUX \
	  -DPCCL_HGGC_VERSION=$(PCCL_HGGC_VERSION) -D__clang_llvm_bitcode_lib__ $< -o $@

linked.bc: peer.bc $(IR_LIB)
	$(LLVM_LINK) --only-needed $^ -o $@

peer.hgbin: linked.bc
	$(HGCC) -arch=$(BITCODE_LIB_ARCH) --hgbin $< -o $@

test-ir: ir
	$(RUN) ./$(TARGET)_ir ./peer.hgbin

clean:
	$(RM) main.o $(TARGET) $(TARGET)_ir peer.bc linked.bc peer.hgbin

.PHONY: all test ir test-ir clean FORCE
