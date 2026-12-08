#
# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information
#

.DEFAULT_GOAL := build
include ../../../makefiles/common.mk

BUILDDIR ?= .
PCCL_SOURCE_HOME ?= ../../..
DST_DIR := $(BUILDDIR)

COMMA_REPO ?= https://github.com/google/CoMMA.git
COMMA_REF ?= 64a16c33208e5872e67fcd03b8575542e6136574
COMMA_DIR ?= CoMMA
CARGO ?= cargo
CARGO_FLAGS ?=

ifeq ($(DEBUG), 0)
  COMMA_CARGO_PROFILE_FLAG := --release
  COMMA_TARGET_SUBDIR := release
else
  COMMA_CARGO_PROFILE_FLAG :=
  COMMA_TARGET_SUBDIR := debug
endif

COMMA_SO := libnccl_profiler.so
COMMA_BUILT_SO := $(COMMA_DIR)/target/$(COMMA_TARGET_SUBDIR)/$(COMMA_SO)
PLUGIN_SO := libpccl-profiler-comma.so

INCDIR := . $(PCCL_SOURCE_HOME)/build/include $(PCCL_SOURCE_HOME)/src/include \
          $(PCCL_SOURCE_HOME)/src/include/plugin $(PCCL_SOURCE_HOME)/src/include/plugin/profiler

.PHONY: all build clone-CoMMA build-CoMMA clean delete

all: build

build: $(DST_DIR)/$(PLUGIN_SO)

clone-CoMMA:
	@if [ ! -d "$(COMMA_DIR)" ]; then \
		git clone "$(COMMA_REPO)" "$(COMMA_DIR)"; \
		if [ -n "$(COMMA_REF)" ]; then \
			git -C "$(COMMA_DIR)" checkout --detach "$(COMMA_REF)"; \
		fi; \
	fi
	@if [ ! -f "$(COMMA_DIR)/third_party/nccl/plugins/profiler/example/nccl/profiler.h" ] && \
	    [ ! -f "$(COMMA_DIR)/third_party/nccl/ext-profiler/example/nccl/profiler.h" ]; then \
		git -C "$(COMMA_DIR)" submodule update --init --depth 1 third_party/nccl; \
	fi

build-CoMMA: clone-CoMMA
	@command -v $(CARGO) >/dev/null 2>&1 || { \
		echo "ERROR: '$(CARGO)' not found. Install Rust (rustc/cargo) to build Google CoMMA." >&2; \
		exit 1; \
	}
	@printf "Building   %-35s > %s\n" "$(COMMA_DIR)" "$(COMMA_BUILT_SO)"
	cd "$(COMMA_DIR)" && $(CARGO) build $(COMMA_CARGO_PROFILE_FLAG) $(CARGO_FLAGS)

$(DST_DIR)/$(COMMA_SO): build-CoMMA
	@printf "Installing %-35s > %s\n" "$(COMMA_BUILT_SO)" "$@"
	@mkdir -p "$(DST_DIR)"
	install -m 755 "$(COMMA_BUILT_SO)" "$@"

# Use -Wl,-z,nodelete because libnccl_profiler.so is a Rust cdylib with global
# OnceLock/logger state and thread-local destructors that are unsafe to unmap
# via dlclose() between communicator lifecycles.
$(DST_DIR)/$(PLUGIN_SO): plugin.cc pccl/profiler_v4.h $(DST_DIR)/$(COMMA_SO)
	@printf "Compiling  %-35s > %s\n" "plugin.cc" "$@"
	@mkdir -p "$(DST_DIR)"
	$(CXX) $(INCDIR:%=-I%) $(CXXFLAGS) -fPIC -shared \
		-Wl,-soname,$(PLUGIN_SO) -Wl,-rpath,'$$ORIGIN' -Wl,-z,nodelete \
		-o $@ plugin.cc -L$(DST_DIR) -l:$(COMMA_SO)

clean:
	rm -f "$(DST_DIR)/$(PLUGIN_SO)" "$(DST_DIR)/$(COMMA_SO)"
	@if [ -d "$(COMMA_DIR)" ] && command -v $(CARGO) >/dev/null 2>&1; then \
		cd "$(COMMA_DIR)" && $(CARGO) clean; \
	fi

delete:
	@if [ -n "$(COMMA_DIR)" ] && [ -d "$(COMMA_DIR)" ]; then \
		rm -rf "$(COMMA_DIR)"; \
	fi
