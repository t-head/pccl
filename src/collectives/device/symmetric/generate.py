#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Modifications Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# See LICENSE.txt for more license information

import os
import sys

################################################################################
# The first command line argument is the path to the directory to generate and
# populate.

gensrc = sys.argv[1]

if os.path.exists(gensrc):
  for name in os.listdir(gensrc):
    os.remove(os.path.join(gensrc, name))
    #os.truncate(os.path.join(gensrc, name), 0)
else:
  os.mkdir(gensrc)

def paste(sep, *args):
  return sep.join(args)

indents = 0
def emitln(f, lines):
  global indents
  for ln in ((lines,) if isinstance(lines, str) else lines):
    f.write('  '*indents + ln + '\n')

def indent(s):
  return '\n'.join('  '+l for l in s.splitlines())

class Rec(object):
  def __init__(me, **kw):
    me.__dict__.update(kw)
  def __eq__(x, y):
    return x.__dict__ == y.__dict__
  def __hash__(me):
    h = 0
    for k in me.__dict__:
      h += hash((k, me.__dict__[k]))
    return h

################################################################################
# Edit this region for introducing new algos etc

reductions = ["AllReduce","ReduceScatter"]
all_reds = ["sum"]
all_tys = ["f32","f16","bf16","f8e4m3","f8e5m2"]

coll_to_lower = {
  "AllGather": "all_gather",
  "AllReduce": "all_reduce",
  "ReduceScatter": "reduce_scatter"
}

red_to_ncclDevRedOp = {
  "sum": "ncclDevSum"
}
red_to_Func = {
  "sum": "FuncSum"
}

ty_to_ncclDataType = {
  "f32": "pcclFloat32",
  "f16": "pcclFloat16",
  "bf16": "pcclBfloat16",
  "f8e4m3": "pcclFloat8e4m3",
  "f8e5m2": "pcclFloat8e5m2"
}
ty_to_cxxtype = {
  "f32": "float",
  "f16": "half",
  "bf16": "__ppu_bfloat16",
  "f8e4m3": "__hg_fp8_e4m3",
  "f8e5m2": "__hg_fp8_e5m2"
}

def enumerate_kernels():
  for algo in ["LL","ST","ST_Ring","ST_2D"]:
    yield Rec(coll="AllGather", algo=algo)
  for red in all_reds:
    for ty in all_tys:
      for algo in ["AGxLL_R","RSxLD_AGxST"]:
        yield Rec(coll="AllReduce", algo=algo, red=red, ty=ty)
      for algo in ["LL","LD"]:
        yield Rec(coll="ReduceScatter", algo=algo, red=red, ty=ty)

def required_hggc(k):
  arch = 0
  if k.coll in reductions:
    if k.ty.startswith("f8"):
      arch = 150
  return arch

################################################################################

def kernel_fdep(k):
  return coll_to_lower[k.coll] + '.cu'

def kernel_fname(k):
  if k.coll in reductions:
    return paste('_', coll_to_lower[k.coll], k.red, k.ty) + '.cu'
  else:
    return coll_to_lower[k.coll] + '.cu'

def kernel_cname(k):
  if k.coll in reductions:
    return paste("_", "pccl_symDevKernel", k.coll, k.algo, k.red, k.ty)
  else:
    return paste("_", "pccl_symDevKernel", k.coll, k.algo)

def kernel_conds(k):
  arch = required_hggc(k)
  if arch == 0: return None
  return "(defined __HGGC_ARCH__) && (__HGGC_ARCH__ >= %d)"%arch

def is_ll(k):
  return k.algo in ("LL", "AGxLL_R")

def entry_modes(k):
  return (True,) if is_ll(k) else (False, True)

def entry_name(k, fixed):
  return kernel_cname(k) + ("_fixed" if fixed else "")

def entry_type(fixed):
  return "pcclSymkFixedArgs" if fixed else "pcclSymkDevWorkArgs4K"

def instantiate(k, fixed):
  run = "pccl_symRun_" + k.coll + '_' + k.algo
  if k.coll in reductions:
    run += "<{}, {}>".format(red_to_Func[k.red], ty_to_cxxtype[k.ty])
  call = "  {}(&params.args);".format(run)
  cond = kernel_conds(k)
  if cond:
    call = "  #if {}\n{}\n  #endif".format(cond, call)
  return (
      "__global__ void __launch_bounds__(ncclSymkMaxThreads, ncclSymMinBlocksPerCU)\n"
      "{}({} __grid_constant__ const params) {{\n"
      "{}\n"
      "}}"
  ).format(entry_name(k, fixed), entry_type(fixed), call)

################################################################################

def partition(vals, keyfn):
  ans = {}
  for x in vals:
    k = keyfn(x)
    if k not in ans:
      ans[k] = []
    ans[k].append(x)
  return ans


kernels_by_file = partition(enumerate_kernels(), lambda k: (kernel_fname(k), k.coll))

# Add dependency only files (e.g. allreduce.cu)
for coll in set(k.coll for k in enumerate_kernels()):
  fname = coll_to_lower[coll]+'.cu'
  if (fname, coll) not in kernels_by_file:
    kernels_by_file[fname, coll] = []

# Generate each kernel instantiation file
for (fname, coll), ks in kernels_by_file.items():
  with open(os.path.join(gensrc, fname), "w") as f:
    emitln(f, '#include "symmetric.h"')
    emitln(f, '#include "sym_kernels.h"')
    emitln(f, '#include "pccl_device/core.h"')
    emitln(f, '#include "symmetric/kernel.cuh"')
    emitln(f, '#include "symmetric/{coll}.cuh"'.format(coll=coll_to_lower[coll]))
    for k in ks:
      for fixed in entry_modes(k):
        emitln(f, instantiate(k, fixed))

# Generate <gensrc>/symmetric_kernels.cc
kernel_list = list(enumerate_kernels())
with open(os.path.join(gensrc, "symmetric_kernels.cc"), "w") as f:
  emitln(f, '#include "sym_kernels.h"')
  emitln(f, '#include "symmetric.h"')
  emitln(f, '#include "devcomm.h"')
  emitln(f, '#include "debug.h"')
  emitln(f, '')

  emitln(f, 'extern int const ncclSymkKernelCount = %d;' % len(kernel_list))
  # LL has one by-value entry on both driver paths, including during kernel attribute setup.
  for k in kernel_list:
    for fixed in entry_modes(k):
      emitln(f, '__global__ void {}({} const);'.format(entry_name(k, fixed), entry_type(fixed)))
  for fixed, table in ((False, "ncclSymkKernelList"), (True, "ncclSymkFixedKernelList")):
    emitln(f, 'void* ' + table + '[] = {')
    for k in kernel_list:
      emitln(f, '  (void*){},'.format(entry_name(k, fixed or is_ll(k))))
    emitln(f, '  nullptr};')
    emitln(f, '')

  # symk kernels are unconditional (no runtime/arch gating).
  emitln(f, 'int ncclSymkKernelRequirements[] = {')
  for index, k in enumerate(kernel_list):
    emitln(f, '  0, /*%4d %s*/' % (index, kernel_cname(k)))
  emitln(f, '};')
  emitln(f, '')

  emitln(f, 'int ncclSymkGetKernelIndex(ncclSymkKernelId id, int red, ncclDataType_t ty) {')
  indents += 1
  emitln(f, 'switch (id) {')
  emitln(f, 'default: WARN("pcclSymkGetKernelIndex: unknown kernel id %d", (int)id); return -1;')
  for (coll, algo), coll_algo_ks in partition(kernel_list, lambda k: (k.coll, k.algo)).items():
    emitln(f, 'case ncclSymkKernelId_'+coll+'_'+algo+':')
    indents += 1
    if len(coll_algo_ks) == 1:
      emitln(f, 'return %d;' % kernel_list.index(coll_algo_ks[0]))
    else:
      emitln(f, 'switch ((ncclDevRedOp_t)red) {')
      emitln(f, 'default: WARN("pcclSymkGetKernelIndex: unknown red op %d for id %d", red, (int)id); return -1;')
      for red, coll_algo_red_ks in partition(coll_algo_ks, lambda k: k.red).items():
        emitln(f, 'case '+red_to_ncclDevRedOp[red]+':')
        indents += 1
        emitln(f, 'switch (ty) {')
        emitln(f, 'default: WARN("pcclSymkGetKernelIndex: unknown type %d for id %d red %d", (int)ty, (int)id, red); return -1;')
        for k in coll_algo_red_ks:
          emitln(f, 'case '+ty_to_ncclDataType[k.ty]+': return %d;' % kernel_list.index(k))
        emitln(f, '}')
        indents -= 1
      emitln(f, '}')
    indents -= 1
  emitln(f, '}')
  indents -= 1
  emitln(f, '}')

# Generate <gensrc>/rules.mk
with open(os.path.join(gensrc, "rules.mk"), "w") as f:
  inst_names = sorted(set(kernel_fname(k) for k in enumerate_kernels()))
  names = inst_names + ["symmetric_kernels.cc"]
  f.write("LIB_OBJS_SYM_GEN = $(patsubst %,$(OBJDIR)/genobj/symmetric/%.o,{names})\n"
          .format(names=" ".join(names)))
  f.write("\n")

  inst_names = sorted(set((k.coll, kernel_fname(k)) for k in enumerate_kernels()))
  for coll, name in inst_names:
    f.write(
      "$(OBJDIR)/genobj/symmetric/{name}.o: $(OBJDIR)/gensrc/symmetric $(OBJDIR)/genobj/symmetric/{coll}.cu.dep\n"

      "$(OBJDIR)/genobj/symmetric/{name}.o: SRC_FILE = $(patsubst $(OBJDIR)/genobj/symmetric/%.o,$(SYMMETRIC_GENSRC_DIR)/%,$@)\n"

      "$(OBJDIR)/genobj/symmetric/{name}.o:\n"

      "\t" "@printf \"Compiling  %-35s > %s\\n\" $(notdir $(SRC_FILE)) $@\n"
      "\t" "@mkdir -p $(dir $@)\n"
      "\t" "$(HGCC) $(HGFLAGS) -c $(SRC_FILE) -o $@\n"

      "\n"
      .format(name=name, coll=coll_to_lower[coll])
    )
