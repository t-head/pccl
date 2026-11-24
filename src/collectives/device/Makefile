# SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Modifications Copyright (c) 2020-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# See LICENSE.txt for more license information

include ../../../makefiles/common.mk
include $(PCCL_ROOT)/makefiles/version.mk

SRCDIR ?= $(PCCL_ROOT)/src
BUILDDIR ?= $(PCCL_ROOT)/build
OBJDIR := $(BUILDDIR)/obj/collectives/device

# Every device source is generated: generate.py emits one translation unit per
# instantiated (collective, reduction op, data type), the two dispatch tables,
# and $(DEVICE_RULES_FILE), which compiles them and defines GENOBJS,
# GENTABLEOBJS and GENDEPFILES.
STATICLIB  := $(OBJDIR)/colldevice.a
DEVOBJ     := $(OBJDIR)/devlink.o

DEVICE_GENSRC_DIR := $(OBJDIR)/gensrc/device
DEVICE_RULES_FILE := $(DEVICE_GENSRC_DIR)/rules.mk
KERNEL_ENABLE_HEADER := $(BUILDDIR)/obj/include/kernel_enable_generated.h

SYMMETRIC_GENSRC_DIR := $(OBJDIR)/gensrc/symmetric
SYMMETRIC_GENOBJ_DIR := $(OBJDIR)/genobj/symmetric
SYMMETRIC_RULES_FILE := $(SYMMETRIC_GENSRC_DIR)/rules.mk

HGFLAGS  += -I. -I.. -I./symmetric -I$(BUILDDIR)/obj/include -I$(BUILDDIR)/include \
            -I$(SRCDIR)/include -Xcompiler -fPIC -x hg -c $(RDC_OPTION)
DEVLINK_FLAGS := $(shell echo "$(PPU_OPTION)" | sed "s/;/ /g")
ifneq ($(MAX_VREGS), 0) # disable max vregs set
  HGFLAGS  += -maxrregcount=$(MAX_VREGS) -Xllvm -ppu-patch-tsm-atm-cas=false
endif
ifneq ($(USE_SIMT), 1)
  HGFLAGS += --no-simt
endif
HGFLAGS += -Xllvm -ppu-patch-fence-ppu=false
# for ppu 1.0 memory model cumulativity side effect fix
HGFLAGS += -Xllvm -ppu-disable-complexsync-cum=true

ifeq ($(KEEP), 1)
  HGFLAGS += -keep -keep-dir=$(OBJDIR)/
  HGLDFLAGS += -keep -keep-dir=$(OBJDIR)/
endif

all: $(STATICLIB)

# Also support invoking the device build without the parent src Makefile.
$(KERNEL_ENABLE_HEADER): generate.py
	@printf "Generating %-35s > %s\n" kernel-capabilities "$@"
	python3 $< --kernel-enable-header "$@"

ifneq ($(MAKECMDGOALS),clean)
ifneq ($(shell test -s "$(KERNEL_ENABLE_HEADER)" && printf yes),yes)
.PHONY: FORCE_KERNEL_ENABLE_HEADER
$(KERNEL_ENABLE_HEADER): FORCE_KERNEL_ENABLE_HEADER
endif
endif

$(SYMMETRIC_GENSRC_DIR): symmetric/generate.py
	@printf "Generating %-35s > %s\n" symmetric-sources $@
	@mkdir -p $@
	(which python3 >/dev/null || \
	  (bar='!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!'; \
	   printf "\n$${bar}\nERROR: Building PCCL requires a Python 3 installation invocable as 'python3'.\n$${bar}\n\n" 1>&2; \
	   exit 1)) \
	&& ./symmetric/generate.py $@

$(SYMMETRIC_RULES_FILE): $(SYMMETRIC_GENSRC_DIR) ;

# Auto-generating the rules per op/reduction/datatype/algorithm
ifdef TEST_DT
  DATA_TYPES = $(TEST_DT)
else
  DATA_TYPES = none
endif
ifdef TEST_OP
  COLL_OPs = $(TEST_OP)
else
  COLL_OPs = none
endif
REDUCT_OPS := sum prod minmax premulsum sumpostdiv
ifeq ($(MAKECMDGOALS),clean)
-include $(wildcard $(DEVICE_RULES_FILE))
else
$(DEVICE_RULES_FILE): generate.py $(KERNEL_ENABLE_HEADER)
	@printf "Generating %-35s > %s\n" device-sources "$(@D)"
	@mkdir -p "$(@D)"
	(which python3 >/dev/null || \
	  (bar='!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!'; \
	   printf "\n$${bar}\nERROR: Building PCCL requires a Python 3 installation invokable as 'python3'.\n$${bar}\n\n" 1>&2; \
	   exit 1)) \
	&& ./generate.py "$(@D)" --obj_dir "$(OBJDIR)" \
	  --coll_ops "$(strip $(COLL_OPs))" --reduct_ops "$(strip $(REDUCT_OPS))" \
	  --data_types "$(strip $(DATA_TYPES))" --keep "$(strip $(KEEP))"

include $(DEVICE_RULES_FILE)

# Compare the included generation inputs on every invocation. A conditional
# force is removed on the include restart, so matching configurations stay idle.
DEVICE_RULES_STALE :=
ifneq ($(DEVICE_GENERATED_COLL_OPS),$(strip $(COLL_OPs))|)
DEVICE_RULES_STALE := yes
endif
ifneq ($(DEVICE_GENERATED_DATA_TYPES),$(strip $(DATA_TYPES))|)
DEVICE_RULES_STALE := yes
endif
ifneq ($(DEVICE_GENERATED_REDUCT_OPS),$(strip $(REDUCT_OPS))|)
DEVICE_RULES_STALE := yes
endif
ifneq ($(DEVICE_GENERATED_KEEP),$(strip $(KEEP))|)
DEVICE_RULES_STALE := yes
endif
ifneq ($(DEVICE_GENERATED_OBJDIR),$(OBJDIR)|)
DEVICE_RULES_STALE := yes
endif
# Also recover an empty file left by an interrupted generation.
ifneq ($(shell test -s "$(DEVICE_RULES_FILE)" && printf yes),yes)
DEVICE_RULES_STALE := yes
endif
ifeq ($(DEVICE_RULES_STALE),yes)
.PHONY: FORCE_DEVICE_RULES
$(DEVICE_RULES_FILE): FORCE_DEVICE_RULES
endif
endif

# "SYMMETRIC_RULES_FILE" populates $(LIB_OBJS_SYM_GEN)
-include $(SYMMETRIC_RULES_FILE)

# Dummy rule so that the extra dependency (%.dep) files are preserved by make
GENDEPFILES += $(OBJDIR)/onerank.dep
all_deps: $(GENDEPFILES)

LIBOBJ     := $(GENOBJS) $(GENTABLEOBJS) $(LIB_OBJS_SYM_GEN) $(OBJDIR)/onerank.o $(OBJDIR)/ce_kernel.o

# Dependency scanning also includes the generated capability tables.
$(GENOBJS) $(GENTABLEOBJS) $(GENDEPFILES): $(KERNEL_ENABLE_HEADER)

# After regenerating an included makefile, rebuild selected objects and links
# even if an older Make sees equal, second-resolution source/object timestamps.
ifneq ($(MAKE_RESTARTS),)
.PHONY: DEVICE_GENERATION_RESTART
$(GENOBJS) $(GENTABLEOBJS) $(DEVOBJ) $(STATICLIB): DEVICE_GENERATION_RESTART
endif

-include $(GENDEPFILES:.dep=.d)

-include $(wildcard $(OBJDIR)/genobj/symmetric/*.d)

-include $(OBJDIR)/symmetric/ce_kernel.d

$(STATICLIB): $(LIBOBJ) $(DEVOBJ) $(DEVICE_RULES_FILE)
	@printf "Archiving  %-35s > %s\n" objects $@
	@rm -f "$@.tmp"
	ar cr "$@.tmp" $(LIBOBJ) $(DEVOBJ) && mv -f "$@.tmp" "$@"

# We do not want make to build *.d when running make clean.
# So we only provide targets for .dep which will produce .dep and .d,
# with only .d being included, and .dep keeping track of what needs to
# be regenerated.
$(OBJDIR)/%.dep : $(DEVICE_GENSRC_DIR)/%
	@mkdir -p $(OBJDIR)
	$(HGCC) $(HGFLAGS) -M $< -o $@.tmp
	@sed "0,/^.*:/s//$(subst /,\/,$@):/" $@.tmp > $@
	@sed -e 's/.*://' -e 's/\\$$//' < $@.tmp | fmt -1 | \
                sed -e 's/^ *//' -e 's/$$/:/' >> $@
	@rm -f $@.tmp
	@cp $@ $(@:.dep=.d)

$(SYMMETRIC_GENOBJ_DIR)/%.dep: $(SYMMETRIC_GENSRC_DIR)/%
	@mkdir -p $(SYMMETRIC_GENOBJ_DIR)
	@$(HGCC) $(HGFLAGS) -M $< -o $@.tmp || $(CXX) $(CXXFLAGS) -M $< -o $@.tmp
	@sed "0,/^.*:/s//$(subst /,\/,$@):/" $@.tmp > $@
	@sed -e 's/.*://' -e 's/\\$$//' < $@.tmp | fmt -1 | \
                sed -e 's/^ *//' -e 's/$$/:/' >> $@
	@rm -f $@.tmp
	@cp $@ $(@:.dep=.d)

$(SYMMETRIC_GENOBJ_DIR)/%.cc.o : $(SYMMETRIC_GENSRC_DIR)/%.cc $(SYMMETRIC_GENOBJ_DIR)/%.cc.dep
	@printf "Compiling  %-35s > %s\n" $(notdir $<) $@
	@mkdir -p $(dir $@)
	$(HGCC) $(HGFLAGS) -c $< -o $@

$(OBJDIR)/onerank.o : onerank.cu $(OBJDIR)/onerank.dep
	@printf "Compiling  %-35s > %s\n" $< $@
	mkdir -p `dirname $@`
	$(HGCC) $(HGFLAGS) -c $< -o ${OBJDIR}/onerank.o

$(OBJDIR)/onerank.dep : onerank.cu
	@mkdir -p $(OBJDIR)
	$(HGCC) $(HGFLAGS) -M $< -o $@.tmp
	@sed "0,/^.*:/s//$(subst /,\/,$@):/" $@.tmp > $@
	@sed -e 's/.*://' -e 's/\\$$//' < $@.tmp | fmt -1 | \
		sed -e 's/^ *//' -e 's/$$/:/' >> $@
	@rm -f $@.tmp
	@cp $@ $(@:.dep=.d)

# ce_kernel.cu is handwritten and lives in symmetric/, not in the generated
# device directory, so it needs its own dependency-file rule.
$(OBJDIR)/symmetric/%.dep : symmetric/%.cu
	@mkdir -p $(dir $@)
	$(HGCC) $(HGFLAGS) -M $< -o $@.tmp
	@sed "0,/^.*:/s//$(subst /,\/,$@):/" $@.tmp > $@
	@sed -e 's/.*://' -e 's/\\$$//' < $@.tmp | fmt -1 | \
		sed -e 's/^ *//' -e 's/$$/:/' >> $@
	@rm -f $@.tmp
	@cp $@ $(@:.dep=.d)

# ce_kernel.o picks up header changes through an auto-generated .dep, the same
# way the generated collectives do, so edits to ce_kernel_oki.cuh,
# p2p_dma_kernel.cuh or p2p_dma_oki.cuh trigger a rebuild without listing
# headers here by hand.
$(OBJDIR)/ce_kernel.o : symmetric/ce_kernel.cu $(OBJDIR)/symmetric/ce_kernel.dep
	@printf "Compiling  %-35s > %s\n" $< $@
	mkdir -p `dirname $@`
	$(HGCC) $(HGFLAGS) -c $< -o ${OBJDIR}/ce_kernel.o

# ... and create the device-side linked object with all those.
$(DEVOBJ) : $(LIBOBJ) $(DEVICE_RULES_FILE)
	@printf "Compiling devlink.o\n"
	mkdir -p `dirname $@`
	$(HGCC) -dlink -Xcompiler -fPIC $(HGLDFLAGS) $(DEVLINK_FLAGS) $(OKI_DEV_LIB) $(LIBOBJ) -o $@

clean:
	rm -f $(LIBOBJ) $(DEVOBJ) $(GENDEPFILES) $(GENDEPFILES:.dep=.d) $(STATICLIB) $(STATICLIB).tmp \
	      $(KERNEL_ENABLE_HEADER)
	rm -f *.o *.s *.hgfb *.hggci *.lk *.bc a.out*
	rm -rf $(DEVICE_GENSRC_DIR) $(SYMMETRIC_GENSRC_DIR) $(SYMMETRIC_GENOBJ_DIR)

