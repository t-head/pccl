# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

PCCL_HOME ?= ../../../build
PPU_SDK ?= /usr/local/PPU_SDK

.PHONY: all clean
all: libpccl-env-example.so

libpccl-env-example.so: plugin.c $(PCCL_HOME)/include/pccl_env.h $(PCCL_HOME)/include/pccl_plugin_log.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(PCCL_HOME)/include -I$(PPU_SDK)/include -fPIC -shared $(LDFLAGS) -o $@ $<

clean:
	rm -f libpccl-env-example.so
