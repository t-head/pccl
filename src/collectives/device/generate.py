#!/usr/bin/env python3

# /*************************************************************************
#  * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  * SPDX-FileCopyrightText: Modifications Copyright (c) 2020-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
#  * SPDX-License-Identifier: BSD-3-Clause
#  *
#  * See LICENSE.txt for more license information
#  *************************************************************************/

import os
import re
import sys
import time
from tempfile import TemporaryDirectory

################################################################################
# Command line - the device Makefile passes the selective-build options through.

def usage():
  sys.stderr.write(
    "Usage:\n"
    "  generate.py <gensrc_dir> --obj_dir <obj_dir>\n"
    "              [--coll_ops sendrecv/all_reduce/all_gather/broadcast/reduce/reduce_scatter]\n"
    "              [--reduct_ops sum/prod/minmax/premulsum/sumpostdiv]\n"
    "              [--data_types i8/u8/i32/u32/i64/u64/f16/f32/f64/bf16/f8e4m3/f8e5m2]\n"
    "              [--keep 0|1]\n"
    "  generate.py --kernel-enable-header <header_path>\n"
    "\n"
    "  gensrc_dir:  directory to (re)populate with the generated sources.\n"
    "  obj_dir:     object directory baked into the generated rules.mk.\n"
    "  coll_ops / reduct_ops / data_types:\n"
    "               space-separated selection; empty or 'none' means everything.\n"
    "               Unselected ordinary calls are rejected by the host.\n"
    "               Byte-copy collectives ignore type/redop filters.\n")


def argument_error(message):
  sys.stderr.write("%s\n" % message)
  usage()
  sys.exit(1)


gensrc = None
obj_dir = None
kernel_enable_header = None
sel_colls = "none"
sel_reds = "sum prod minmax premulsum sumpostdiv"
sel_tys = "none"
keep = 0

argv = sys.argv[1:]
while argv:
  key = argv.pop(0)
  if key in ("--obj_dir", "--kernel-enable-header", "--coll_ops", "--reduct_ops", "--data_types", "--keep"):
    if not argv or argv[0].startswith("--"):
      argument_error("Missing value for %s" % key)
    value = argv.pop(0)
    if key == "--obj_dir":       obj_dir = value
    elif key == "--kernel-enable-header": kernel_enable_header = value
    elif key == "--coll_ops":    sel_colls = value
    elif key == "--reduct_ops":  sel_reds = value
    elif key == "--data_types":  sel_tys = value
    elif key == "--keep":
      if value not in ("0", "1"):
        argument_error("--keep must be 0 or 1")
      keep = int(value)
  elif key in ("--help", "-h"):
    usage()
    sys.exit(0)
  elif key.startswith("-") or gensrc is not None:
    argument_error("Unknown option: %s" % key)
  else:
    gensrc = key

if kernel_enable_header is not None:
  if gensrc is not None or obj_dir is not None or len(sys.argv) != 3:
    argument_error("--kernel-enable-header must be used on its own")
elif gensrc is None:
  argument_error("Missing gensrc_dir")
if obj_dir is None:
  obj_dir = gensrc
sel_colls = " ".join(sel_colls.split())
sel_reds = " ".join(sel_reds.split())
sel_tys = " ".join(sel_tys.split())

################################################################################
# Order of redops, types, algorithms and protocols must match the device enums.

class Rec(object):
  def __init__(me, **kw):
    me.__dict__.update(kw)

# kind: R = reductions, C = byte copies, P = SendRecv.
# C/P use Sum/int8_t; P has a separate RING kernel per protocol.
# Collective order determines the order of generated rules.
all_colls = [
  Rec(lower="sendrecv",       name="SendRecv",      kind="P"),
  Rec(lower="all_reduce",     name="AllReduce",     kind="R"),
  Rec(lower="all_gather",     name="AllGather",     kind="C"),
  Rec(lower="broadcast",      name="Broadcast",     kind="C"),
  Rec(lower="reduce",         name="Reduce",        kind="R"),
  Rec(lower="reduce_scatter", name="ReduceScatter", kind="R"),
]

# Order matches ncclDevRedOp_t.
all_reds = [
  Rec(lower="sum",        op="Sum"),
  Rec(lower="prod",       op="Prod"),
  Rec(lower="minmax",     op="MinMax"),
  Rec(lower="premulsum",  op="PreMulSum"),
  Rec(lower="sumpostdiv", op="SumPostDiv"),
]

# Order matches ncclDataType_t.
all_tys = [
  Rec(lower="i8",     ctype="int8_t",         nccl="ncclInt8",       flt=False),
  Rec(lower="u8",     ctype="uint8_t",        nccl="ncclUint8",      flt=False),
  Rec(lower="i32",    ctype="int32_t",        nccl="ncclInt32",      flt=False),
  Rec(lower="u32",    ctype="uint32_t",       nccl="ncclUint32",     flt=False),
  Rec(lower="i64",    ctype="int64_t",        nccl="ncclInt64",      flt=False),
  Rec(lower="u64",    ctype="uint64_t",       nccl="ncclUint64",     flt=False),
  Rec(lower="f16",    ctype="half",           nccl="ncclFloat16",    flt=True),
  Rec(lower="f32",    ctype="float",          nccl="ncclFloat32",    flt=True),
  Rec(lower="f64",    ctype="double",         nccl="ncclFloat64",    flt=True),
  Rec(lower="bf16",   ctype="__ppu_bfloat16", nccl="ncclBfloat16",   flt=True),
  Rec(lower="f8e4m3", ctype="__hg_fp8_e4m3",  nccl="ncclFloat8e4m3", flt=True),
  Rec(lower="f8e5m2", ctype="__hg_fp8_e5m2",  nccl="ncclFloat8e5m2", flt=True),
]

# Order matches NCCL_ALGO_* / NCCL_PROTO_*.
all_algos = ["TREE", "RING", "COLLNET", "FC", "PAT"]
all_protos = ["LL", "LL128", "SIMPLE", "SIGNAL", "SIMPLE_BULK", "SIGNAL_BULK", "SIMPLE_BULK_AR"]

# Order must match FUNC_INDEX_P2P_*; each protocol has its own function ID.
p2p_protos = ["SIMPLE", "SIMPLE_BULK", "SIGNAL", "SIGNAL_BULK", "SIMPLE_BULK_AR"]

# Order matches ncclFunc_t. SendRecv's five rows precede this grid.
table_colls = ["Broadcast", "Reduce", "AllGather", "ReduceScatter", "AllReduce"]

coll_by_name = dict((c.name, c) for c in all_colls)

def selection(value, records, option):
  full = {record.lower for record in records}
  if value in ("", "none"):
    return full
  selected = set(value.split())
  unknown = selected - full
  if unknown:
    argument_error("%s: unknown selection: %s" % (option, " ".join(sorted(unknown))))
  return selected

# Validate every selection before touching existing output files.
requested_colls = selection(sel_colls, all_colls, "--coll_ops")
requested_reds = selection(sel_reds, all_reds, "--reduct_ops")
requested_tys = selection(sel_tys, all_tys, "--data_types")

# Byte-copy collectives ignore type and reduction-op filters.
def requested(coll, red, ty):
  return (coll.lower in requested_colls and
          (coll.kind != "R" or (red.lower in requested_reds and ty.lower in requested_tys)))

################################################################################
# PPU capability rules drive both device instantiation and the host tuning tables.
# Zero means unavailable; nonzero values are minimum compute capabilities.
def required_ppu(coll, algo, proto):
  if coll == "SendRecv":
    if proto in ("LL", "LL128"):
      return 0
    return 89 if proto == "SIMPLE_BULK_AR" else 80
  if algo == "RING":
    return 89 if proto == "SIMPLE_BULK_AR" else 80
  if algo == "TREE" and coll == "AllReduce" and proto != "SIMPLE_BULK_AR":
    return 80
  if algo == "FC" and proto in ("LL", "SIMPLE", "SIMPLE_BULK"):
    return 80
  if algo == "PAT" and coll in ("AllGather", "ReduceScatter") and proto == "SIMPLE":
    return 80
  return 0

enabled_by_coll = {coll: {algo: [required_ppu(coll, algo, proto) for proto in all_protos]
                          for algo in all_algos} for coll in table_colls}
p2p_kernel_enabled = [required_ppu("SendRecv", None, proto) for proto in all_protos]

# This entry point is independent of device build filters and requires no SDK.
def write_kernel_enable_header(path):
  lines = [
    "// SPDX-FileCopyrightText: Copyright (c) 2020-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.",
    "// SPDX-License-Identifier: Apache-2.0",
    "// GENERATED FILE - do not edit. Produced by collectives/device/generate.py.",
    "",
    "#ifndef PCCL_KERNEL_ENABLE_GENERATED_H_",
    "#define PCCL_KERNEL_ENABLE_GENERATED_H_",
    "",
  ]
  for count, names, prefix in (("NCCL_NUM_FUNCTIONS", table_colls, "ncclFunc"),
                              ("NCCL_NUM_ALGORITHMS", all_algos, "NCCL_ALGO_"),
                              ("NCCL_NUM_PROTOCOLS", all_protos, "NCCL_PROTO_")):
    lines.append('static_assert(%s == %d, "generate.py capability table dimensions changed");'
                 % (count, len(names)))
    for index, name in enumerate(names):
      lines.append('static_assert(%s%s == %d, "generate.py capability table enum order changed");'
                   % (prefix, name, index))
  lines.extend(["", "// Columns: %s." % ", ".join(all_protos),
                "static constexpr int kernelEnabled[NCCL_NUM_FUNCTIONS]"
                "[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS] = {"])
  for coll in table_colls:
    lines.append("  { // %s" % coll)
    for algo in all_algos:
      lines.append("    {%s}, // %s" % (", ".join(map(str, enabled_by_coll[coll][algo])), algo))
    lines.append("  },")
  lines.extend(["};", "", "static constexpr int p2pKernelEnabled[NCCL_NUM_PROTOCOLS] = {",
                "  %s" % ", ".join(map(str, p2p_kernel_enabled)), "};", "", "#endif", ""])
  out_dir = os.path.dirname(os.path.abspath(path))
  os.makedirs(out_dir, exist_ok=True)
  previous_mtime = os.path.getmtime(path) if os.path.isfile(path) else None
  with TemporaryDirectory(prefix=".kernel-enable-", dir=out_dir) as tmp_dir:
    tmp_header = os.path.join(tmp_dir, "kernel_enable_generated.h")
    with open(tmp_header, "w", encoding="utf-8") as out:
      out.write("\n".join(lines))
    # Older Make compares whole seconds. Make changed tables newer than their
    # source and the previous header, so dependent objects cannot stay stale.
    if previous_mtime is not None:
      newest_input = max(previous_mtime, os.path.getmtime(__file__))
      if int(newest_input) > int(time.time()):
        raise OSError("Kernel capability input has a future timestamp: "
                      "correct generate.py/header timestamps or the system clock and retry")
      while int(time.time()) <= int(newest_input):
        time.sleep(0.01)
      os.utime(tmp_header, None)
    os.replace(tmp_header, path)

# Returns whether the capability table enables this algorithm/protocol.
def reachable(coll, algo, proto):
  if coll.kind == "P":
    return p2p_kernel_enabled[all_protos.index(proto)] != 0
  return enabled_by_coll[coll.name][algo][all_protos.index(proto)] != 0

# Fixed P2P IDs and the capability table must enable the same protocols.
if set(p2p_protos) != {p for p, cap in zip(all_protos, p2p_kernel_enabled) if cap != 0}:
  sys.exit("PPU capability rules must match the fixed SendRecv dispatch protocols")

if kernel_enable_header is not None:
  try:
    write_kernel_enable_header(kernel_enable_header)
  except OSError as error:
    sys.exit(str(error))
  sys.exit(0)

# Name the shared launch after the first enabled protocol, usually LL.
# PAT uses SIMPLE.
def stub_proto(coll, algo):
  protos = [p for p in all_protos if reachable(coll, algo, p)]
  return protos[0] if protos else None

################################################################################
# Map signed integer reductions to same-width unsigned implementations.
# MinMax uses the caller's xor mask; SumPostDiv encodes caller signedness
# in the op argument.

signed_to_unsigned = {"i8": "u8", "i32": "u32", "i64": "u64"}
merged_reds = ("Sum", "Prod", "MinMax", "PreMulSum", "SumPostDiv")
ty_by_lower = dict((t.lower, t) for t in all_tys)

# Maps a reduction (redop, type) to its primary implementation.
def equivalent_primary(coll, red, ty):
  if coll.kind == "R" and red.op in merged_reds and ty.lower in signed_to_unsigned:
    return (red, ty_by_lower[signed_to_unsigned[ty.lower]])
  return (red, ty)

def is_primary(coll, red, ty):
  return equivalent_primary(coll, red, ty) == (red, ty)

# SendRecv occupies the first five function rows.
NUM_P2P_FUNC = 5

# Row numbering must match FUNC_ROW() in collectives.h.
def func_row(coll_name, red, ty, algo, proto):
  row = table_colls.index(coll_name)
  row = row*len(all_reds) + all_reds.index(red)
  row = row*len(all_tys) + all_tys.index(ty)
  row = row*len(all_algos) + all_algos.index(algo)
  row = row*len(all_protos) + all_protos.index(proto)
  return NUM_P2P_FUNC + row

num_func_rows = NUM_P2P_FUNC + (len(table_colls)*len(all_reds)*len(all_tys)
                               *len(all_algos)*len(all_protos))

################################################################################
# Translation unit definitions.

# Returns IMPL_COLL_* directives in emission order; an empty list means no TU.
def directives(coll, red, ty):
  if coll.kind == "P":
    if red.op != "Sum" or ty.lower != "i8":
      return []
    out = []
    for proto in p2p_protos:
      if not reachable(coll, "RING", proto):
        continue
      out.append(Rec(kern=False, algo="RING", proto=proto))
      # Each P2P kernel uses its fixed FUNC_INDEX_P2P_* as FINDEX.
      out.append(Rec(kern=True, algo="RING", proto=proto,
                     findex="%d" % p2p_protos.index(proto),
                     findex_note="SendRecv/RING/%s" % proto))
    return out

  if coll.kind == "C" and (red.op != "Sum" or ty.lower != "i8"):
    return []
  if not is_primary(coll, red, ty):
    # Merged signed functions use the unsigned implementation.
    return []
  if coll.kind == "R" and red.op == "SumPostDiv" and ty.flt:
    # Floating-point Avg is lowered to PreMulSum by the host.
    return []

  out = []
  for algo in all_algos:
    protos = [p for p in all_protos if reachable(coll, algo, p)]
    for proto in protos:
      out.append(Rec(kern=False, algo=algo, proto=proto))
    if protos and red.op == "Sum":
      # Share one Sum launch per (coll, type, algo).
      # Other functions dispatch through pcclFuncs[].
      out.append(Rec(kern=True, algo=algo, proto=stub_proto(coll, algo),
                     findex="%d" % kernel_findex(coll, red, ty, algo),
                     findex_note="%s/%s/%s/%s/%s" % (coll.name, algo, stub_proto(coll, algo), red.op, ty.ctype)))
  return out

# Returns whether a full-build cell has no implementation.
def cell_nullified(coll, red, ty, algo, proto):
  if not reachable(coll, algo, proto):
    return True
  return coll.kind == "R" and red.op == "SumPostDiv" and ty.flt

def tu_name(coll, red, ty):
  return "%s_%s_%s" % (coll.lower, red.lower, ty.lower)

################################################################################
# Assign full-build IDs in row order after merging equivalent functions.
# Selective builds keep these IDs; SendRecv uses fixed IDs 0..4.

# Returns the primary function for this cell, or None if unsupported.
def primary_cell(coll, red, ty, algo, proto):
  if cell_nullified(coll, red, ty, algo, proto):
    return None
  src_red, src_ty = ((all_reds[0], all_tys[0]) if coll.kind == "C"
                     else equivalent_primary(coll, red, ty))
  return (coll.name, src_red, src_ty, algo, proto)

# Maps a function to its row, including the fixed SendRecv rows.
def cell_row(cell):
  if cell[0] == "SendRecv":
    return p2p_protos.index(cell[4])
  return func_row(*cell)

def cell_label(cell):
  coll_name, red, ty, algo, proto = cell
  return "%s/%s/%s/%s/%s" % (coll_name, algo, proto, red.op, ty.ctype)

def assign_ids():
  row_to_id = [-1]*num_func_rows
  id_to_cell = []
  id_of = {}

  # The five SendRecv rows are its five ids, in FUNC_INDEX_P2P_* order.
  for proto in p2p_protos:
    cell = ("SendRecv", all_reds[0], all_tys[0], "RING", proto)
    id_of[cell] = len(id_to_cell)
    row_to_id[cell_row(cell)] = id_of[cell]
    id_to_cell.append(cell)

  for coll_name in table_colls:
    coll = coll_by_name[coll_name]
    for red in all_reds:
      for ty in all_tys:
        for algo in all_algos:
          for proto in all_protos:
            cell = primary_cell(coll, red, ty, algo, proto)
            if cell is None:
              continue
            if cell not in id_of:
              id_of[cell] = len(id_to_cell)
              id_to_cell.append(cell)
            row_to_id[func_row(coll_name, red, ty, algo, proto)] = id_of[cell]
  return row_to_id, id_to_cell, id_of

func_row_to_id, func_id_to_cell, func_id_of = assign_ids()
func_id_count = len(func_id_to_cell)

# Maps each full-build ID to its primary row for diagnostics.
func_id_to_row = [cell_row(cell) for cell in func_id_to_cell]

# Full-build row/ID mappings must be inverse on primary rows.
for _id, _row in enumerate(func_id_to_row):
  assert func_row_to_id[_row] == _id, \
    "id %d maps to row %d, which maps back to id %d" % (_id, _row, func_row_to_id[_row])
assert func_row_to_id[:NUM_P2P_FUNC] == list(range(NUM_P2P_FUNC)), \
  "the SendRecv rows no longer are the SendRecv ids"
assert func_id_count == len(set(func_id_of.values())), "an id was handed out twice"

# Returns the full-build ID baked into a Sum launch specialization.
def kernel_findex(coll, red, ty, algo):
  proto = stub_proto(coll, algo)
  fid = func_row_to_id[func_row(coll.name, red, ty, algo, proto)]
  assert fid == func_id_of[(coll.name, red, ty, algo, proto)], \
    "%s/%s: the kernel's FINDEX is not its own id" % (coll.name, algo)
  return fid

# Select caller rows independently of internal unsigned and Sum dependencies.
requested_row_to_id = [-1]*num_func_rows
for row in range(NUM_P2P_FUNC):
  if "sendrecv" in requested_colls:
    requested_row_to_id[row] = func_row_to_id[row]
for coll_name in table_colls:
  coll = coll_by_name[coll_name]
  for red in all_reds:
    for ty in all_tys:
      if requested(coll, red, ty):
        for algo in all_algos:
          for proto in all_protos:
            row = func_row(coll_name, red, ty, algo, proto)
            requested_row_to_id[row] = func_row_to_id[row]
requested_rows = {row for row, fid in enumerate(requested_row_to_id) if fid >= 0}
built_tus = set()
for row in requested_rows:
  coll_name, red, ty, algo, proto = func_id_to_cell[requested_row_to_id[row]]
  built_tus.add((coll_name, red, ty))
  # Build the shared Sum launch even when Sum calls are not selected.
  if coll_by_name[coll_name].kind == "R":
    built_tus.add((coll_name, all_reds[0], ty))

# Enumerates built translation units, including shared launch dependencies.
def enumerate_tus():
  for coll in all_colls:
    for red in all_reds:
      for ty in all_tys:
        if (coll.name, red, ty) in built_tus:
          assert directives(coll, red, ty), "built TU has no definitions"
          yield Rec(coll=coll, red=red, ty=ty)

built_cells = {cell for cell in func_id_to_cell if cell[:3] in built_tus}
for row in requested_rows:
  assert func_id_to_cell[requested_row_to_id[row]] in built_cells

# Collects device functions and kernels in definition order, without duplicates.
def generated_symbols():
  funcs, kerns = [], []
  for tu in enumerate_tus():
    for d in directives(tu.coll, tu.red, tu.ty):
      name = (kern_name if d.kern else func_name)(
        tu.coll.name, d.algo, d.proto, tu.red.op, tu.ty.ctype)
      into = kerns if d.kern else funcs
      if name not in into:
        into.append(name)
  return funcs, kerns

################################################################################
# Emission helpers.

BANNER = [
  "/*************************************************************************",
  " * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
  " * SPDX-FileCopyrightText: Modifications Copyright (c) 2020-2026 T-HEAD (SHANGHAI) SEMICONDUCTOR CO., Ltd. All Rights Reserved.",
  " * SPDX-License-Identifier: BSD-3-Clause",
  " *",
  " * See LICENSE.txt for more license information",
  " *",
  " * GENERATED FILE - do not edit.  Produced by collectives/device/generate.py.",
  " *************************************************************************/",
  "",
]

def emitln(f, lines):
  for ln in ((lines,) if isinstance(lines, str) else lines):
    f.write(ln + "\n")

def wrap_comment(text, width=76):
  out, line = [], "//"
  for word in text.split():
    if len(line) + 1 + len(word) > width:
      out.append(line)
      line = "//"
    line += " " + word
  out.append(line)
  return out

def func_name(coll, algo, proto, red, ctype):
  return "pcclFunction_%s_%s_%s_%s_%s" % (coll, algo, proto, red, ctype)

def kern_name(coll, algo, proto, red, ctype):
  return "pcclKernel_%s_%s_%s_%s_%s" % (coll, algo, proto, red, ctype)

previous_rules = os.path.join(gensrc, "rules.mk")
previous_rules_mtime = os.path.getmtime(previous_rules) if os.path.isfile(previous_rules) else None
if os.path.exists(gensrc):
  for name in os.listdir(gensrc):
    path = os.path.join(gensrc, name)
    if os.path.isfile(path):
      os.remove(path)
else:
  os.makedirs(gensrc)

################################################################################
# Generate each <gensrc>/<coll>_<redop>_<type>.cu.

for tu in enumerate_tus():
  coll, red, ty = tu.coll, tu.red, tu.ty
  with open(os.path.join(gensrc, tu_name(coll, red, ty) + ".cu"), "w") as f:
    emitln(f, BANNER)
    emitln(f, ['#include "%s.h"' % coll.lower,
               '#include "common.h"',
               '#include "collectives.h"',
               ''])
    emitln(f, "// %s / %s / %s" % (coll.name, red.op, ty.ctype))
    for d in directives(coll, red, ty):
      if d.kern:
        # Annotate the full-build ID used by the launch specialization.
        emitln(f, "IMPL_COLL_KERN(%s, %s, %s, %s, %s, %s) // fIndex: %s"
                  % (coll.name, d.algo, d.proto, red.op, ty.ctype, d.findex,
                     d.findex_note))
      else:
        emitln(f, "IMPL_COLL_FUNC(%s, %s, %s, %s, %s)"
                  % (coll.name, d.algo, d.proto, red.op, ty.ctype))

################################################################################
# Generate <gensrc>/device_table.cu.

GUARDS = [
  "// Check dimension counts and enum order used by the generator.",
  'static_assert(NCCL_NUM_ALGORITHMS == 5, "generate.py enumerates TREE/RING/COLLNET/FC/PAT");',
  'static_assert(NCCL_NUM_PROTOCOLS == 7, "generate.py enumerates LL/LL128/SIMPLE/SIGNAL/SIMPLE_BULK/SIGNAL_BULK/SIMPLE_BULK_AR");',
  'static_assert(NCCL_NUM_FUNCTIONS == 5, "generate.py enumerates Broadcast/Reduce/AllGather/ReduceScatter/AllReduce");',
  'static_assert(ncclNumDevRedOps == 5 && ncclNumTypes == 12, "generate.py enumerates 5 reduction ops and 12 data types");',
  "static_assert(NCCL_ALGO_TREE == 0 && NCCL_ALGO_RING == 1 &&",
  "              NCCL_ALGO_COLLNET == 2 && NCCL_ALGO_FC == 3 &&",
  "              NCCL_ALGO_PAT == 4,",
  '  "generate.py emits algorithms in TREE,RING,COLLNET,FC,PAT order");',
  "static_assert(NCCL_PROTO_LL == 0 && NCCL_PROTO_LL128 == 1 && NCCL_PROTO_SIMPLE == 2 &&",
  "              NCCL_PROTO_SIGNAL == 3 && NCCL_PROTO_SIMPLE_BULK == 4 &&",
  "              NCCL_PROTO_SIGNAL_BULK == 5 && NCCL_PROTO_SIMPLE_BULK_AR == 6,",
  '  "generate.py emits protocols in NCCL_PROTO_* order");',
  "static_assert(ncclFuncBroadcast == 0 && ncclFuncReduce == 1 && ncclFuncAllGather == 2 &&",
  "              ncclFuncReduceScatter == 3 && ncclFuncAllReduce == 4,",
  '  "generate.py emits collectives in ncclFunc_t order");',
]

# Enumerates disabled hardware combinations; SendRecv uses algo=None.
def unreachable_cells():
  out = []
  for coll_name in table_colls:
    coll = coll_by_name[coll_name]
    for algo in all_algos:
      for proto in all_protos:
        if not reachable(coll, algo, proto):
          out.append((coll_name, algo, proto))
  for proto in all_protos:
    if p2p_kernel_enabled[all_protos.index(proto)] == 0:
      out.append(("SendRecv", None, proto))
  return out

# Maps a primary function to its device symbol.
def device_entry(cell):
  coll_name, red, ty, algo, proto = cell
  return func_name(coll_name, algo, proto, red.op, ty.ctype)

# Maps a primary function to its launch kernel.
# Reductions share Sum launches; byte copies use int8_t.
def host_entry(cell):
  coll_name, red, ty, algo, proto = cell
  coll = coll_by_name[coll_name]
  if coll.kind == "P":
    # SendRecv keeps a separate kernel per protocol.
    return kern_name("SendRecv", "RING", proto, "Sum", "int8_t")
  ctype = "int8_t" if coll.kind == "C" else ty.ctype
  return kern_name(coll_name, algo, stub_proto(coll, algo), "Sum", ctype)

gen_funcs, gen_kerns = generated_symbols()
for cell in built_cells:
  assert device_entry(cell) in gen_funcs, "built slot has no device definition"
  assert host_entry(cell) in gen_kerns, "built slot has no launch definition"

with open(os.path.join(gensrc, "device_table.cu"), "w") as f:
  emitln(f, BANNER)
  emitln(f, ['#include "devcomm.h"',
             '#include "collectives.h"',
             '#include "common.h"',
             '#include "kernel_enable.h"',
             ''])
  emitln(f, GUARDS)
  emitln(f, '')
  emitln(f, wrap_comment(
    "Check disabled hardware capabilities independently of build filters."))
  for coll_name, algo, proto in unreachable_cells():
    if algo is None:
      emitln(f, ['static_assert(p2pKernelEnabled[NCCL_PROTO_%s] == 0,' % proto,
                 '  "SendRecv/%s is enabled in kernel_enable.h but was not instantiated");' % proto])
    else:
      emitln(f, ['static_assert(kernelEnabled[ncclFunc%s][NCCL_ALGO_%s][NCCL_PROTO_%s] == 0,'
                 % (coll_name, algo, proto),
                 '  "%s/%s/%s is enabled in kernel_enable.h but was not instantiated");'
                 % (coll_name, algo, proto)])
  emitln(f, '')
  emitln(f, wrap_comment(
    "Forward declarations of built device functions."))
  for name in gen_funcs:
    emitln(f, "extern __device__ void %s(void* args);" % name)
  emitln(f, '')
  emitln(f, wrap_comment(
    "Full-build function IDs; unbuilt entries are nullptr. "
    "The trailing nullptr keeps the array non-empty during host compilation."))
  emitln(f, "__device__ ncclKern_t pcclFuncs[] = {")
  emitln(f, ["// Device function pointers cannot initialize the host shadow copy.",
             "#if defined(__HGGC_ARCH__)"])
  for fid, cell in enumerate(func_id_to_cell):
    emitln(f, "/*%4d*/ %s," % (fid, device_entry(cell) if cell in built_cells else "nullptr"))
  emitln(f, ["#endif",
             "nullptr};",
             "",
             "// Workaround for https://reviews.llvm.org/D55580",
             "__device__ void pcclWorkaroundClangD55580() {}"])

################################################################################
# Generate <gensrc>/host_table.cc.
# devcomm.h supplies the kernel argument type without plugin include paths.

with open(os.path.join(gensrc, "host_table.cc"), "w") as f:
  emitln(f, BANNER)
  emitln(f, ['#include "devcomm.h"',
             '#include "collectives.h"',
             ''])
  # Forward declarations of kernels.
  for name in gen_kerns:
    # __global__ below gets removed by the host compiler, which results in
    # Coverity diagnosing a specifiers inconsistency.
    emitln(f, "// coverity[declaration]")
    emitln(f, "extern __global__ void %s(ncclDevKernelArgs4K const args4K);" % name)
  emitln(f, '')
  emitln(f, wrap_comment(
    "Full-build function count, unchanged by build filters."))
  emitln(f, "extern int const pcclFuncIdCount = %d;" % func_id_count)
  emitln(f, '')
  emitln(f, wrap_comment(
    "Maps full-build function IDs to launch kernels; unbuilt entries are nullptr."))
  emitln(f, "extern void* const ncclKerns[] = {")
  for fid, cell in enumerate(func_id_to_cell):
    entry = "(void*)" + host_entry(cell) if cell in built_cells else "nullptr"
    emitln(f, "/*%4d*/ %s, // %s" % (fid, entry, cell_label(cell)))
  emitln(f, "nullptr};")

  emitln(f, '')
  emitln(f, wrap_comment(
    "Check row numbering against FUNC_ROW()."))
  for cell in [(table_colls[0], all_reds[0], all_tys[0], all_algos[0], all_protos[0]),
               (table_colls[-1], all_reds[-1], all_tys[-1], all_algos[-1], all_protos[-1])]:
    coll_name, red, ty, algo, proto = cell
    emitln(f, ['static_assert(FUNC_ROW(ncclFunc%s, ncclDev%s, %s, NCCL_ALGO_%s, NCCL_PROTO_%s)'
               % (coll_name, red.op, ty.nccl, algo, proto),
               '              == %d, "generate.py replicates FUNC_ROW() and disagrees with it");'
               % func_row(coll_name, red, ty, algo, proto)])
  emitln(f, 'static_assert(NUM_FUNC_ROWS == %d, "generate.py mapped a row space of a different size");'
            % num_func_rows)
  emitln(f, '')
  emitln(f, wrap_comment(
    "Maps requested caller rows to full-build primary IDs. "
    "Unreachable or unselected rows are -1; internal dependencies do not enable calls."))
  emitln(f, "extern int const pcclFuncRowToId[NUM_FUNC_ROWS] = {")
  emitln(f, "  // SendRecv - the five rows in front of the grid (NUM_P2P_FUNC).")
  for proto in p2p_protos:
    emitln(f, "  %d, // FUNC_INDEX_P2P_%s" % (requested_row_to_id[p2p_protos.index(proto)], proto))
  emitted = len(p2p_protos)
  for coll_name in table_colls:
    coll = coll_by_name[coll_name]
    for red in all_reds:
      for ty in all_tys:
        src_red, src_ty = equivalent_primary(coll, red, ty)
        # Annotate shared byte-copy and unsigned primary implementations.
        note = ""
        if coll.kind == "C":
          if (red, ty) != (all_reds[0], all_tys[0]):
            note = " -> %s / %s" % (all_reds[0].op, all_tys[0].ctype)
        elif (src_red, src_ty) != (red, ty):
          note = " -> %s" % src_ty.ctype
        emitln(f, "  // %s / %s / %s%s" % (coll_name, red.op, ty.ctype, note))
        for algo in all_algos:
          for proto in all_protos:
            emitln(f, "  %d," % requested_row_to_id[func_row(coll_name, red, ty, algo, proto)])
            emitted += 1
  assert emitted == num_func_rows, "row-to-id map is %d rows, not %d" % (emitted, num_func_rows)
  emitln(f, "};")

  emitln(f, '')
  emitln(f, wrap_comment(
    "Maps full-build primary IDs to rows for diagnostics."))
  emitln(f, "extern int const pcclFuncIdToRow[] = {")
  for fid, cell in enumerate(func_id_to_cell):
    emitln(f, "/*%4d*/ %d, // %s" % (fid, func_id_to_row[fid], cell_label(cell)))
  emitln(f, "-1};")

################################################################################
# Generate <gensrc>/rules.mk.

def make_value(value):
  # Immediate Make assignments must preserve literal dollars and comment marks.
  # The terminator also prevents a final backslash from continuing the line.
  value = str(value).replace("$", "$$")
  return re.sub(r"(\\*)#", lambda m: "\\"*(2*len(m[1]) + 1) + "#", value) + "|"

# Use the first built TU of each collective for dependency generation.
dep_rep = {}
for tu in enumerate_tus():
  dep_rep.setdefault(tu.coll.lower, tu_name(tu.coll, tu.red, tu.ty) + ".cu")

def write_rules(f):
  for key, value in (("COLL_OPS", sel_colls), ("REDUCT_OPS", sel_reds),
                     ("DATA_TYPES", sel_tys), ("KEEP", keep), ("OBJDIR", obj_dir)):
    f.write("DEVICE_GENERATED_%s := %s\n" % (key, make_value(value)))
  f.write("\n")
  f.write("GENOBJS := \\\n")
  for tu in enumerate_tus():
    f.write("\t%s/%s.o \\\n" % (obj_dir, tu_name(tu.coll, tu.red, tu.ty)))
  f.write("\n")
  f.write("GENTABLEOBJS := %s/device_table.o %s/host_table.o\n\n" % (obj_dir, obj_dir))
  f.write("GENDEPFILES := \\\n")
  for src in list(dep_rep.values()) + ["device_table.cu", "host_table.cc"]:
    f.write("\t%s/%s.dep \\\n" % (obj_dir, src))
  f.write("\n")

  for tu in enumerate_tus():
    name = tu_name(tu.coll, tu.red, tu.ty)
    src = "%s/%s.cu" % (gensrc, name)
    obj = "%s/%s.o" % (obj_dir, name)
    save_temps = ""
    f.write("%s : %s %s/%s.dep\n" % (obj, src, obj_dir, dep_rep[tu.coll.lower]))
    f.write("\t@printf \"Compiling  %%-35s > %%s\\\\n\" %s.cu %s\n" % (name, obj))
    f.write("\tmkdir -p %s\n" % obj_dir)
    if keep == 1:
      save_temps = "--keep-dir %s/%s" % (obj_dir, name)
      f.write("\tmkdir -p %s/%s\n" % (obj_dir, name))
    f.write("\t${HGCC} ${HGFLAGS} %s %s -o %s\n" % (save_temps, src, obj))
    f.write("\n")

  for what, ext in (("device_table", "cu"), ("host_table", "cc")):
    src = "%s/%s.%s" % (gensrc, what, ext)
    obj = "%s/%s.o" % (obj_dir, what)
    f.write("%s : %s %s/%s.%s.dep\n" % (obj, src, obj_dir, what, ext))
    f.write("\t@printf \"Compiling  %%-35s > %%s\\\\n\" %s.%s %s\n" % (what, ext, obj))
    f.write("\tmkdir -p %s\n" % obj_dir)
    f.write("\t${HGCC} ${HGFLAGS} %s -o %s\n" % (src, obj))
    f.write("\n")

# Atomically publish rules.mk after all sources and rules are complete.
rules_file = os.path.join(gensrc, "rules.mk")
with TemporaryDirectory(prefix=".rules-", dir=gensrc) as tmp_dir:
  tmp_rules = os.path.join(tmp_dir, "rules.mk")
  with open(tmp_rules, "w") as f:
    write_rules(f)
  # Change the whole-second timestamp so older Make restarts with the new rules.
  if previous_rules_mtime is not None:
    while int(time.time()) == int(previous_rules_mtime):
      time.sleep(0.01)
    os.utime(tmp_rules, None)
  os.replace(tmp_rules, rules_file)
