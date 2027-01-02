#
# SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Modifications Copyright (c) 2020-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# See LICENSE.txt for more license information
#

.PHONY : all clean ir.build ir.clean

EMIT_LLVM_IR ?= 0

ifeq ($(NO_EXT_KERNEL), 1)
default : src.build plugins.gin.build
else
default : src.build plugins.gin.build plugins.kernel.build plugins.tuner.build plugins.profiler.build
endif
ifneq ($(EMIT_LLVM_IR),0)
default src.install: ir.build
endif
install : src.install
src.install : plugins.gin.build
ROORDIR ?= $(abspath .)
BUILDDIR ?= $(abspath ./build)
ABSROOTDIR := $(abspath $(ROORDIR))
ABSBUILDDIR := $(abspath $(BUILDDIR))
TARGETS := src pkg
clean: ir.clean ${TARGETS:%=%.clean} plugins.gin.clean plugins.kernel.clean plugins.tuner.clean plugins.profiler.clean
test.build: src.build
LICENSE_FILES := LICENSE.txt
LICENSE_TARGETS := $(LICENSE_FILES:%=$(BUILDDIR)/%)
lic: $(LICENSE_TARGETS)

FILE_PREFIX_MAP := $(shell \
  $(CXX) -ffile-prefix-map=/tmp=. -x c /dev/null -c -o /dev/null 2>/dev/null \
  && echo "-ffile-prefix-map" || echo "-fdebug-prefix-map")

export PCCL_BUILD_INCLUDE := $(ABSBUILDDIR)/include
export PCCL_SRC_ROOT := $(abspath .)
export FILE_PREFIX_MAP := $(FILE_PREFIX_MAP)

${BUILDDIR}/%.txt: %.txt
	@printf "Copying    %-35s > %s\n" $< $@
	mkdir -p ${BUILDDIR}
	cp $< $@

src.%:
	${MAKE} -C src $* BUILDDIR=${ABSBUILDDIR}

ir.build: src.build
	$(MAKE) -C bindings/ir build BUILDDIR=$(ABSBUILDDIR)

ir.clean:
	$(MAKE) -C bindings/ir clean BUILDDIR=$(ABSBUILDDIR)

plugins.kernel.build: | src.build
	${MAKE} -C plugins/kernel build BUILDDIR=${ABSBUILDDIR}/lib/

plugins.kernel.clean:
	${MAKE} -C plugins/kernel clean BUILDDIR=${ABSBUILDDIR}/lib/

plugins.tuner.build: | src.build
	${MAKE} -C plugins/tuner/example build BUILDDIR=${ABSBUILDDIR}/lib/

plugins.tuner.clean:
	${MAKE} -C plugins/tuner/example clean BUILDDIR=${ABSBUILDDIR}/lib/

plugins.profiler.build: | src.build
	${MAKE} -C plugins/profiler/example build BUILDDIR=${ABSBUILDDIR}/lib/
	${MAKE} -C plugins/profiler/inspector build BUILDDIR=${ABSBUILDDIR}/lib/

plugins.profiler.clean:
	${MAKE} -C plugins/profiler/example clean BUILDDIR=${ABSBUILDDIR}/lib/
	${MAKE} -C plugins/profiler/inspector clean BUILDDIR=${ABSBUILDDIR}/lib/

plugins.gin.build: | src.build
	${MAKE} -C plugins/gin build BUILDDIR=${ABSBUILDDIR}

plugins.gin.clean:
	${MAKE} -C plugins/gin clean BUILDDIR=${ABSBUILDDIR}

pkg.%:
	${MAKE} -C pkg $* BUILDDIR=${ABSBUILDDIR}

pkg.debian.prep: lic
pkg.txz.prep: lic
