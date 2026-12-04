#*************************************************************************
# SPDX-FileCopyrightText: Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information
#*************************************************************************

# Build with make, then run mpirun -np 2 build/ce_broadcast_stress_test [rounds].
MPI = 1
PCCL_HOME ?= $(abspath ../../build)
PPU_ARCHS ?= ppu_15
include ../../makefiles/common.mk
include ../../makefiles/examples.mk

build/ce_broadcast_stress_test: build/ce_broadcast_stress_test.o
	$(MPICXX) $< $(LIBRARIES) $(LDFLAGS) -o $@

build/ce_broadcast_stress_test.o: ce_broadcast_stress_test.cu
	mkdir -p build
	$(HGCC) $(HGCUFLAGS) $(INCLUDES) -DOMPI_SKIP_MPICXX $(addprefix -I,$(shell $(MPICXX) --showme:incdirs)) -c $< -o $@
