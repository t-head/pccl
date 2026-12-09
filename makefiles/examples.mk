#
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information
#
#
# PCCL example build fragment
#
# Companion to makefiles/common.mk. common.mk wires up the toolchain
# (HGCC, PPU_INC, PPU_LIB, CXXFLAGS, HGFLAGS); this fragment adds the
# bits each example needs to find libpccl and the public headers.
#

# Default to the source tree build directory.
PCCL_HOME ?= $(PCCL_ROOT)/build

# Build configuration
INCLUDES = -I$(PCCL_HOME)/include $(PPU_INC:%=-I%)
LIBRARIES = -L$(PCCL_HOME)/lib -L$(PPU_LIB)
LDFLAGS += -lpccl -Wl,-rpath,$(PCCL_HOME)/lib -Wl,-rpath,$(PPU_LIB) -lhggc_wrapper -lhg_wrapper

# MPI configuration.
ifeq ($(MPI), 1)

ifdef MPI_HOME
MPICXX ?= $(MPI_HOME)/bin/mpicxx
MPIRUN ?= $(MPI_HOME)/bin/mpirun
else
MPICXX ?= mpicxx
MPIRUN ?= mpirun
endif

CXXFLAGS += -DMPI_SUPPORT
endif
