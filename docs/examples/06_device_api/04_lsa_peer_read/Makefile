# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include ../../../../makefiles/common.mk
include ../../../../makefiles/examples.mk

TARGET := lsa_peer_read
COMMON := ../../common
INCLUDES := -I$(COMMON)/include $(INCLUDES)

all: $(TARGET)

main.o: main.cu $(COMMON)/include/utils.h $(COMMON)/include/pccl_utils.h
	$(HGCC) $(HGFLAGS) $(INCLUDES) -c $< -o $@

$(TARGET): main.o $(COMMON)/src/utils.cc $(COMMON)/include/mpi_utils.h
ifeq ($(MPI),1)
	$(MPICXX) $(CXXFLAGS) $(INCLUDES) main.o $(COMMON)/src/utils.cc $(LIBRARIES) $(LDFLAGS) -o $@
else
	$(CXX) $(CXXFLAGS) $(INCLUDES) main.o $(COMMON)/src/utils.cc $(LIBRARIES) $(LDFLAGS) -pthread -o $@
endif

test: $(TARGET)
ifeq ($(MPI),1)
	$(MPIRUN) -np 2 ./$(TARGET)
else
	NTHREADS=2 ./$(TARGET)
endif

clean:
	$(RM) main.o $(TARGET)

.PHONY: all test clean
