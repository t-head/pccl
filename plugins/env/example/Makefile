# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

BUILDDIR ?= .
TARGET := $(BUILDDIR)/libpccl-env-example.so

.PHONY: build clean
build: $(TARGET)

$(TARGET): plugin.c $(wildcard pccl/*.h)
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -fPIC -shared $(LDFLAGS) -o $@ $<

clean:
	rm -f $(TARGET)
