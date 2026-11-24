/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2020-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifdef PCCL_SYM_REDUCE_KERNEL_H_
#error "collectives/device/reduce_kernel.h and symmetric/sym_reduce_kernel.h define the same names with incompatible functor contracts; include at most one per translation unit"
#endif

#ifndef NCCL_REDUCE_KERNEL_H_
#define NCCL_REDUCE_KERNEL_H_

#include "op128.h"
#include <limits>
#include <type_traits>

template<typename T>
struct IsFloatingPoint: std::false_type {};
template<>
struct IsFloatingPoint<half>: std::true_type {};
template<>
struct IsFloatingPoint<__hg_fp8_e4m3>: std::true_type {};
template<>
struct IsFloatingPoint<__hg_fp8_e5m2>: std::true_type {};
template<>
struct IsFloatingPoint<__ppu_bfloat16>: std::true_type {};
template<>
struct IsFloatingPoint<float>: std::true_type {};
template<>
struct IsFloatingPoint<double>: std::true_type {};

template<typename T>
struct FuncSum {
  __device__ FuncSum(uint64_t opArg=0) {}
};

template<typename T>
struct FuncProd {
  __device__ FuncProd(uint64_t opArg=0) {}
};

template<typename T>
struct FuncMinMax {
  using EltType = T;
  BytePack<sizeof(T)> xormask; // only used by integers
  bool isMinNotMax;            // only used by floats
  __device__ __forceinline__ FuncMinMax(uint64_t opArg = 0) {
    xormask.native = opArg;
    isMinNotMax = (opArg & 1) == 0;
  }
};

////////////////////////////////////////////////////////////////////////////////
// Trait class for handling the reduction argument.

template<typename Fn>
struct RedOpArg { // default case: no argument
  static constexpr bool ArgUsed = false;
  __device__ __forceinline__ static uint64_t loadArg(void *ptr) { return 0; }
};

template<typename T>
struct RedOpArg<FuncMinMax<T>> {
  static constexpr bool ArgUsed = true;
  __device__ __forceinline__ static uint64_t loadArg(void *ptr) {
    union { uint64_t u64; T val; };
    u64 = 0;
    val = *(T*)ptr;
    return u64;
  }
};

template<typename T>
struct FuncPreMulSum: FuncSum<T> { // integral T since all floats are specialized below
  T scale;
  __device__ FuncPreMulSum(uint64_t opArg) { scale = *(T*)&opArg; }
};

template<>
struct FuncPreMulSum<double>: FuncSum<double> {
  double scale;
  __device__ FuncPreMulSum(uint64_t opArg) {
    scale = *(double*)&opArg;
  }
};

template<>
struct FuncPreMulSum<float>: FuncSum<float> {
  float scale;
  __device__ FuncPreMulSum(uint64_t opArg) {
    scale = *(float*)&opArg;
  }
};

template<>
struct FuncPreMulSum<half>: FuncSum<half> {
  half2 scale;
  __device__ FuncPreMulSum(uint64_t opArg) {
    scale.x = *(half*)&opArg;
    scale.y = scale.x;
  }
};

template<>
struct FuncPreMulSum<__ppu_bfloat16>: FuncSum<__ppu_bfloat16> {
  __ppu_bfloat162 scale;
  __device__ FuncPreMulSum(uint64_t opArg) {
    scale.x = *(__ppu_bfloat16*)&opArg;
    scale.y = scale.x;
  }
};

template<>
struct FuncPreMulSum<__hg_fp8_e4m3>: FuncSum<__hg_fp8_e4m3> {
  __half2 scale;
  __device__ FuncPreMulSum(uint64_t opArg) {
      union { uint64_t u64; __hg_fp8_storage_t val; };
      u64 = opArg;
      scale.x = __half(__hg_cvt_fp8_to_halfraw(val, __HG_E4M3));
      scale.y = scale.x;
  }
};

template<>
struct FuncPreMulSum<__hg_fp8_e5m2>: FuncSum<__hg_fp8_e5m2> {
  __half2 scale;
  __device__ FuncPreMulSum(uint64_t opArg) {
      union { uint64_t u64; __hg_fp8_storage_t val; };
      u64 = opArg;
      scale.x = __half(__hg_cvt_fp8_to_halfraw(val, __HG_E5M2));
      scale.y = scale.x;
  }
};

template<typename T>
struct RedOpArg<FuncPreMulSum<T>> {
  static constexpr bool ArgUsed = true;
  __device__ __forceinline__ static uint64_t loadArg(void *ptr) {
    union { uint64_t u64; T val; };
    u64 = 0;
    val = *(T*)ptr;
    return u64;
  }
};

////////////////////////////////////////////////////////////////////////////////
// Trait classes for reduction functions. Given a function (FuncSum, etc.)
// and a number of elements in a pack, will reduce, preOp, or postOp a pack
// of elements. These classes are intended to be specialized for specific
// combinations of reduction function and pack size.

template<typename Fn>
struct FuncEltType { using type = typename Fn::EltType; };
template<typename T> struct FuncEltType<FuncSum<T>> { using type = T; };
template<typename T> struct FuncEltType<FuncProd<T>> { using type = T; };
template<typename T> struct FuncEltType<FuncPreMulSum<T>> { using type = T; };

template<typename A, typename B, int EltPerPackA>
struct Apply_Cast;
template<typename Fn, int EltPerPack> struct Apply_Reduce;
template<typename Fn, int EltPerPack> struct Apply_PreOp;
template<typename Fn, int EltPerPack> struct Apply_PostOp;

template<typename Fn>
struct LoadMultimem_BigPackSize {
  static constexpr int BigPackSize = 0;
};

template<typename A, typename B, int EltPerPack>
struct Apply_Cast_MaybeEmpty: Apply_Cast<A, B, EltPerPack> {};
template<typename A, typename B>
struct Apply_Cast_MaybeEmpty<A, B, /*EltPerPack=*/0> {
  __device__ constexpr static BytePack<0> cast(BytePack<0> a) { return {}; }
};

template<typename Fn, int EltPerPack>
struct Apply_Reduce_MaybeEmpty: Apply_Reduce<Fn, EltPerPack> {};
template<typename Fn>
struct Apply_Reduce_MaybeEmpty<Fn, /*EltPerPack=*/0> {
  __device__ constexpr static BytePack<0> reduce(Fn fn, BytePack<0> a, BytePack<0> b) { return {}; }
};

template<typename Fn, int EltPerPack>
struct Apply_PreOp_MaybeEmpty: Apply_PreOp<Fn, EltPerPack> {};
template<typename Fn>
struct Apply_PreOp_MaybeEmpty<Fn, /*EltPerPack=*/0> {
  static constexpr bool IsIdentity = true;
  __device__ constexpr static BytePack<0> preOp(Fn fn, BytePack<0> a) { return {}; }
};

template<typename Fn, int EltPerPack>
struct Apply_PostOp_MaybeEmpty: Apply_PostOp<Fn, EltPerPack> {};
template<typename Fn>
struct Apply_PostOp_MaybeEmpty<Fn, /*EltPerPack=*/0> {
  static constexpr bool IsIdentity = true;
  __device__ constexpr static BytePack<0> postOp(Fn fn, BytePack<0> a) { return {}; }
};

////////////////////////////////////////////////////////////////////////////////
// Public API for calling the trait classes. These take the data elements as a
// pack of any type, which could be a BytePack<?> or any integral type (uint64_t,
// uint32_t, etc.), and will return a new pack where each element has been
// transformed appropriately.

template<typename A, typename B, typename PackA>
__device__ __forceinline__ BytePack<BytePackOf<PackA>::Size*sizeof(B)/sizeof(A)> applyCast(PackA a) {
  return Apply_Cast_MaybeEmpty<A, B, BytePackOf<PackA>::Size/sizeof(A)>::cast(toPack(a));
}

template<typename Fn, typename Pack>
__device__ __forceinline__ Pack applyReduce(Fn fn, Pack a, Pack b) {
  return fromPack<Pack>(
    Apply_Reduce_MaybeEmpty<Fn, BytePackOf<Pack>::Size/sizeof(typename FuncEltType<Fn>::type)>
      ::reduce(fn, toPack(a), toPack(b)));
}

template<typename Fn, typename Pack>
__device__ __forceinline__ Pack applyPreOp(Fn fn, Pack a) {
  return fromPack<Pack>(
    Apply_PreOp_MaybeEmpty<Fn, BytePackOf<Pack>::Size/sizeof(typename FuncEltType<Fn>::type)>
      ::preOp(fn, toPack(a)));
}

template<typename Fn, typename Pack>
__device__ __forceinline__ Pack applyPostOp(Fn fn, Pack a) {
  return fromPack<Pack>(
    Apply_PostOp_MaybeEmpty<Fn, BytePackOf<Pack>::Size/sizeof(typename FuncEltType<Fn>::type)>
      ::postOp(fn, toPack(a)));
}

////////////////////////////////////////////////////////////////////////////////
// Apply_Cast

template<typename A, typename B, int EltPerPack>
struct Apply_Cast {
  __device__ __forceinline__ static BytePack<EltPerPack*sizeof(B)> cast(BytePack<EltPerPack*sizeof(A)> a) {
    BytePack<EltPerPack*sizeof(B)> b;
    b.half[0] = Apply_Cast<A, B, EltPerPack/2>::cast(a.half[0]);
    b.half[1] = Apply_Cast<A, B, EltPerPack/2>::cast(a.half[1]);
    return b;
  }
};

template<typename A, typename B>
struct Apply_Cast<A, B, /*EltPerPack=*/1> {
  __device__ __forceinline__ static BytePack<sizeof(B)> cast(BytePack<sizeof(A)> a) {
    return toPack(B(fromPack<A>(a)));
  }
};

template<>
struct Apply_Cast<half, float, /*EltPerPack=*/1> {
  __device__ __forceinline__ static BytePack<sizeof(float)> cast(BytePack<sizeof(half)> a) {
    return toPack(__half2float(fromPack<half>(a)));
  }
};
template<>
struct Apply_Cast<float, half, /*EltPerPack=*/1> {
  __device__ __forceinline__ static BytePack<sizeof(half)> cast(BytePack<sizeof(float)> a) {
    return toPack(__float2half_rn(fromPack<float>(a)));
  }
};

template<>
struct Apply_Cast<half, float, /*EltPerPack=*/2> {
  __device__ __forceinline__ static BytePack<4*2> cast(BytePack<2*2> a) {
    return toPack(__half22float2(fromPack<half2>(a)));
  }
};
template<>
struct Apply_Cast<float, half, /*EltPerPack=*/2> {
  __device__ __forceinline__ static BytePack<2*2> cast(BytePack<4*2> a) {
    return toPack(__float22half2_rn(fromPack<float2>(a)));
  }
};

template<>
struct Apply_Cast<__ppu_bfloat16, float, /*EltPerPack=*/1> {
  __device__ __forceinline__ static BytePack<sizeof(float)> cast(BytePack<sizeof(__ppu_bfloat16)> a) {
#if defined(PCCL_HAS_SDK_HEADER_REFACTOR)
    return toPack(__hg_bfloat162float(fromPack<__ppu_bfloat16>(a)));
#else
    return toPack(__bfloat162float(fromPack<__ppu_bfloat16>(a)));
#endif
  }
};
template<>
struct Apply_Cast<float, __ppu_bfloat16, /*EltPerPack=*/1> {
  __device__ __forceinline__ static BytePack<sizeof(__ppu_bfloat16)> cast(BytePack<sizeof(float)> a) {
#if defined(PCCL_HAS_SDK_HEADER_REFACTOR)
    return toPack(__hg_float2bfloat16(fromPack<float>(a)));
#else
    return toPack(__float2bfloat16(fromPack<float>(a)));
#endif
  }
};

template<>
struct Apply_Cast<__ppu_bfloat16, float, /*EltPerPack=*/2> {
  __device__ __forceinline__ static BytePack<4*2> cast(BytePack<2*2> a) {
#if defined(PCCL_HAS_SDK_HEADER_REFACTOR)
    return toPack(__hg_bfloat1622float2(fromPack<__ppu_bfloat162>(a)));
#else
    return toPack(__bfloat1622float2(fromPack<__ppu_bfloat162>(a)));
#endif
  }
};
template<>
struct Apply_Cast<float, __ppu_bfloat16, /*EltPerPack=*/2> {
  __device__ __forceinline__ static BytePack<2*2> cast(BytePack<4*2> a) {
#if defined(PCCL_HAS_SDK_HEADER_REFACTOR)
    return toPack(__hg_float22bfloat162_rn(fromPack<float2>(a)));
#else
    return toPack(__float22bfloat162_rn(fromPack<float2>(a)));
#endif
  }
};

#define EASY_CAST(A, B, EltPerPack, VecA, VecB) \
  template<> \
  struct Apply_Cast<A, B, EltPerPack> { \
    __device__ __forceinline__ static BytePack<sizeof(B)*EltPerPack> cast(BytePack<sizeof(A)*EltPerPack> a) { \
      return toPack(VecB(fromPack<VecA>(a))); \
    } \
  }; \
  template<> \
  struct Apply_Cast<B, A, EltPerPack> { \
    __device__ __forceinline__ static BytePack<sizeof(A)*EltPerPack> cast(BytePack<sizeof(B)*EltPerPack> b) { \
      return toPack(VecA(fromPack<VecB>(b))); \
    } \
  };

#if (defined __HGGC_ARCH__) && (__HGGC_ARCH__ >= 150) && defined(__HGGC_FP8_TYPES_EXIST__)
EASY_CAST(__hg_fp8_e5m2, float, 2, __hg_fp8x2_e5m2, float2)
EASY_CAST(__hg_fp8_e5m2, float, 4, __hg_fp8x4_e5m2, float4)

EASY_CAST(__hg_fp8_e4m3, float, 2, __hg_fp8x2_e4m3, float2)
EASY_CAST(__hg_fp8_e4m3, float, 4, __hg_fp8x4_e4m3, float4)
#endif
#undef EASY_CAST

////////////////////////////////////////////////////////////////////////////////
// Apply_Reduce

// Nonsensical base case.
template<typename Fn>
struct Apply_Reduce<Fn, /*EltPerPack=*/0> {
  __device__ __forceinline__ static BytePack<0> reduce(Fn fn, BytePack<0> a, BytePack<0> b) { return {}; }
};

// General recursive definition (EltPerPack > 1). This is how we iterate over
// all elements in a pack of any size, by breaking it into halves. Eventually
// we'll hit a base case (a more specific template specialization which takes
// precedence).
template<typename Fn, int EltPerPack>
struct Apply_Reduce {
  template<int Size>
  __device__ __forceinline__ static BytePack<Size> reduce(Fn fn, BytePack<Size> a, BytePack<Size> b) {
    a.half[0] = Apply_Reduce<Fn, EltPerPack/2>::reduce(fn, a.half[0], b.half[0]);
    a.half[1] = Apply_Reduce<Fn, EltPerPack/2>::reduce(fn, a.half[1], b.half[1]);
    return a;
  }
};

// Base case definitions (EltPerPack == 1)
template<typename T>
struct Apply_Reduce<FuncSum<T>, /*EltPerPack=*/1> {
  __device__ __forceinline__ static BytePack<sizeof(T)> reduce(FuncSum<T> fn, BytePack<sizeof(T)> a, BytePack<sizeof(T)> b) {
    return toPack<T>(fromPack<T>(a) + fromPack<T>(b));
  }
};
template<typename T>
struct Apply_Reduce<FuncProd<T>, /*EltPerPack=*/1> {
  __device__ __forceinline__ static BytePack<sizeof(T)> reduce(FuncProd<T> fn, BytePack<sizeof(T)> a, BytePack<sizeof(T)> b) {
    return toPack<T>(fromPack<T>(a) * fromPack<T>(b));
  }
};
template<typename T>
struct Apply_Reduce<FuncMinMax<T>, /*EltPerPack=*/1> {
  __device__ __forceinline__ static BytePack<sizeof(T)> reduce(
      FuncMinMax<T> fn, BytePack<sizeof(T)> a, BytePack<sizeof(T)> b) {
    return (a.native ^ fn.xormask.native) < (b.native ^ fn.xormask.native) ? a : b;
  }
};

template<typename T, int EltPerPack>
struct Apply_Reduce<FuncPreMulSum<T>, EltPerPack> {
  __device__ __forceinline__ static BytePack<EltPerPack * sizeof(T)> reduce(
      FuncPreMulSum<T> fn, BytePack<EltPerPack * sizeof(T)> a, BytePack<EltPerPack * sizeof(T)> b) {
    return Apply_Reduce<FuncSum<T>, EltPerPack>::reduce(FuncSum<T>(), a, b);
  }
};

// Optimizations for specific types and element count combinations:
template<>
struct Apply_Reduce<FuncSum<uint8_t>, /*EltPerPack=*/4> {
  __device__ __forceinline__ static BytePack<4> reduce(FuncSum<uint8_t> fn, BytePack<4> a, BytePack<4> b) {
    constexpr uint32_t even = 0x00ff00ffu;
    uint32_t x = (a.native & even) + (b.native & even);
    uint32_t y = (a.native & ~even) + (b.native & ~even);
    // a.native = (x & even) | (y & ~even);
    a.native = __byte_perm(x, y, 0x7250);
    return a;
  }
};

template<>
struct Apply_Reduce<FuncMinMax<uint8_t>, /*EltPerPack=*/4> {
  __device__ static BytePack<4> reduce(FuncMinMax<uint8_t> fn, BytePack<4> a, BytePack<4> b) {
    constexpr uint32_t ones = 0x01010101u;
    constexpr uint32_t even = 0x00ff00ffu; // even byte mask
    // Replicate xormask to all bytes
    uint32_t x = fn.xormask.native * ones;
    // Transform inputs by xormask
    uint32_t ax = a.native ^ x;
    uint32_t bx = b.native ^ x;
    // Use 9-bit arithmetic to compute d=a-b
    uint32_t d0 = (ax & even) + (~bx & even) + ones;
    uint32_t d1 = (ax >> 8 & even) + (~(bx >> 8) & even) + ones;
    // Move sign bit of each 9-bit delta into the least bit of origin byte
    uint32_t s = __byte_perm(d0, d1, 0x7351) & ones;
    // Broadcast least bit across whole byte
    s *= 0xffu;
    // Compose result by selecting bytes via: signbit(a-b)==1 ? a : b
    a.native = (a.native & s) | (b.native & ~s);
    return a;
  }
};

template<>
struct Apply_Reduce<FuncProd<uint8_t>, /*EltPerPack=*/4> {
  __device__ __forceinline__ static BytePack<4> reduce(FuncProd<uint8_t> fn, BytePack<4> apack, BytePack<4> bpack) {
    uint32_t a = apack.native;
    uint32_t b = bpack.native;
    uint32_t ab0 = (a * b) & 0xffu;
    asm volatile("ppu.mad.lo.u32 %0, %1, %2, %0;" : "+r"(ab0) : "r"(a & 0xff00u), "r"(b & 0xff00u));
    uint32_t ab1;
    asm volatile("ppu.mul.hi.u32 %0, %1, %2;" : "=r"(ab1) : "r"(a & 0xff0000), "r"(b & 0xff0000));
    asm volatile("ppu.mad.hi.u32 %0, %1, %2, %0;" : "+r"(ab1) : "r"(a & 0xff000000u), "r"(b & 0xff000000u));
    apack.native = __byte_perm(ab0, ab1, 0x6420);
    return apack;
  }
};

#define SPECIALIZE_REDUCE(Fn, T, EltPerPack, Vec, expr_of_fn_x_y) \
  template<> \
  struct Apply_Reduce<Fn<T>, EltPerPack> { \
    __device__ __forceinline__ static BytePack<sizeof(Vec)> reduce( \
        Fn<T> fn, BytePack<sizeof(Vec)> a, BytePack<sizeof(Vec)> b) { \
      Vec x = fromPack<Vec>(a); \
      Vec y = fromPack<Vec>(b); \
      return toPack<Vec>(expr_of_fn_x_y); \
    } \
  };

SPECIALIZE_REDUCE(FuncMinMax, float, 1, float, fn.isMinNotMax ? fminf(x, y) : fmaxf(x, y))
SPECIALIZE_REDUCE(FuncMinMax, double, 1, double, fn.isMinNotMax ? fmin(x, y) : fmax(x, y))

SPECIALIZE_REDUCE(FuncSum, float, 2, float2, make_float2(x.x + y.x, x.y + y.y))
SPECIALIZE_REDUCE(FuncProd, float, 2, float2, make_float2(x.x * y.x, x.y * y.y))

SPECIALIZE_REDUCE(FuncSum, half, 1, half, __hadd(x, y))
SPECIALIZE_REDUCE(FuncSum, half, 2, half2, __hadd2(x, y))
SPECIALIZE_REDUCE(FuncProd, half, 1, half, __hmul(x, y))
SPECIALIZE_REDUCE(FuncProd, half, 2, half2, __hmul2(x, y))
SPECIALIZE_REDUCE(FuncMinMax, half, 1, half, fn.isMinNotMax ? __hmin(x, y) : __hmax(x, y))
SPECIALIZE_REDUCE(FuncMinMax, half, 2, half2, fn.isMinNotMax ? __hmin2(x, y) : __hmax2(x, y))

SPECIALIZE_REDUCE(FuncSum, __ppu_bfloat16, 1, __ppu_bfloat16, __hadd(x, y))
SPECIALIZE_REDUCE(FuncSum, __ppu_bfloat16, 2, __ppu_bfloat162, __hadd2(x, y))
SPECIALIZE_REDUCE(FuncProd, __ppu_bfloat16, 1, __ppu_bfloat16, __hmul(x, y))
SPECIALIZE_REDUCE(FuncProd, __ppu_bfloat16, 2, __ppu_bfloat162, __hmul2(x, y))
SPECIALIZE_REDUCE(FuncMinMax, __ppu_bfloat16, 1, __ppu_bfloat16, fn.isMinNotMax ? __hmin(x, y) : __hmax(x, y))
SPECIALIZE_REDUCE(FuncMinMax, __ppu_bfloat16, 2, __ppu_bfloat162, fn.isMinNotMax ? __hmin2(x, y) : __hmax2(x, y))

#if (defined __HGGC_ARCH__) && (__HGGC_ARCH__ >= 150)
SPECIALIZE_REDUCE(FuncSum, __hg_fp8_e4m3, 1, __hg_fp8_e4m3, __hg_fp8_e4m3(__hadd(__half(x), __half(y))))
SPECIALIZE_REDUCE(FuncSum, __hg_fp8_e4m3, 2, __hg_fp8x2_e4m3, __hg_fp8x2_e4m3(__hadd2(__half2(x), __half2(y))))
SPECIALIZE_REDUCE(FuncProd, __hg_fp8_e4m3, 1, __hg_fp8_e4m3, __hg_fp8_e4m3(__hmul(__half(x), __half(y))))
SPECIALIZE_REDUCE(FuncProd, __hg_fp8_e4m3, 2, __hg_fp8x2_e4m3, __hg_fp8x2_e4m3(__hmul2(__half2(x), __half2(y))))
SPECIALIZE_REDUCE(FuncMinMax, __hg_fp8_e4m3, 1, __hg_fp8_e4m3, __hg_fp8_e4m3(fn.isMinNotMax ? __hmin(__half(x), __half(y)) : __hmax(__half(x), __half(y))))
SPECIALIZE_REDUCE(FuncMinMax, __hg_fp8_e4m3, 2, __hg_fp8x2_e4m3, __hg_fp8x2_e4m3(fn.isMinNotMax ? __hmin2(__half2(x), __half2(y)) : __hmax2(__half2(x), __half2(y))))

SPECIALIZE_REDUCE(FuncSum, __hg_fp8_e5m2, 1, __hg_fp8_e5m2, __hg_fp8_e5m2(__hadd(__half(x), __half(y))))
SPECIALIZE_REDUCE(FuncSum, __hg_fp8_e5m2, 2, __hg_fp8x2_e5m2, __hg_fp8x2_e5m2(__hadd2(__half2(x), __half2(y))))
SPECIALIZE_REDUCE(FuncProd, __hg_fp8_e5m2, 1, __hg_fp8_e5m2, __hg_fp8_e5m2(__hmul(__half(x), __half(y))))
SPECIALIZE_REDUCE(FuncProd, __hg_fp8_e5m2, 2, __hg_fp8x2_e5m2, __hg_fp8x2_e5m2(__hmul2(__half2(x), __half2(y))))
SPECIALIZE_REDUCE(FuncMinMax, __hg_fp8_e5m2, 1, __hg_fp8_e5m2, __hg_fp8_e5m2(fn.isMinNotMax ? __hmin(__half(x), __half(y)) : __hmax(__half(x), __half(y))))
SPECIALIZE_REDUCE(FuncMinMax, __hg_fp8_e5m2, 2, __hg_fp8x2_e5m2, __hg_fp8x2_e5m2(fn.isMinNotMax ? __hmin2(__half2(x), __half2(y)) : __hmax2(__half2(x), __half2(y))))
#else
SPECIALIZE_REDUCE(FuncSum, __hg_fp8_e4m3, 1, __hg_fp8_e4m3, __hg_fp8_e4m3(0))
SPECIALIZE_REDUCE(FuncSum, __hg_fp8_e4m3, 2, __hg_fp8x2_e4m3, __hg_fp8x2_e4m3(make_double2(0.0, 0.0)))
SPECIALIZE_REDUCE(FuncProd, __hg_fp8_e4m3, 1, __hg_fp8_e4m3, __hg_fp8_e4m3(0))
SPECIALIZE_REDUCE(FuncProd, __hg_fp8_e4m3, 2, __hg_fp8x2_e4m3, __hg_fp8x2_e4m3(make_double2(0.0, 0.0)))
SPECIALIZE_REDUCE(FuncMinMax, __hg_fp8_e4m3, 1, __hg_fp8_e4m3, __hg_fp8_e4m3(0))
SPECIALIZE_REDUCE(FuncMinMax, __hg_fp8_e4m3, 2, __hg_fp8x2_e4m3, __hg_fp8x2_e4m3(make_double2(0.0, 0.0)))

SPECIALIZE_REDUCE(FuncSum, __hg_fp8_e5m2, 1, __hg_fp8_e5m2, __hg_fp8_e5m2(0))
SPECIALIZE_REDUCE(FuncSum, __hg_fp8_e5m2, 2, __hg_fp8x2_e5m2, __hg_fp8x2_e5m2(make_double2(0.0, 0.0)))
SPECIALIZE_REDUCE(FuncProd, __hg_fp8_e5m2, 1, __hg_fp8_e5m2, __hg_fp8_e5m2(0))
SPECIALIZE_REDUCE(FuncProd, __hg_fp8_e5m2, 2, __hg_fp8x2_e5m2, __hg_fp8x2_e5m2(make_double2(0.0, 0.0)))
SPECIALIZE_REDUCE(FuncMinMax, __hg_fp8_e5m2, 1, __hg_fp8_e5m2, __hg_fp8_e5m2(0))
SPECIALIZE_REDUCE(FuncMinMax, __hg_fp8_e5m2, 2, __hg_fp8x2_e5m2, __hg_fp8x2_e5m2(make_double2(0.0, 0.0)))
#endif

#undef SPECIALIZE_REDUCE

////////////////////////////////////////////////////////////////////////////////
// Apply_PreOp

// General recursive definition (EltPerPack > 1).
template<typename Fn, int EltPerPack>
struct Apply_PreOp {
  static constexpr bool IsIdentity = Apply_PreOp<Fn, EltPerPack/2>::IsIdentity;
  template<int Size>
  __device__ __forceinline__ static BytePack<Size> preOp(Fn fn, BytePack<Size> a) {
    #if __cpp_if_constexpr
    if constexpr(!IsIdentity) {
    #else
    if (!IsIdentity) {
    #endif
      // The `if (!IsIdentity)` condition is not strictly necessary, but it may help
      // compiler in that it won't have to tear a register apart for no reason
      // just to put it back together again.
      a.half[0] = Apply_PreOp<Fn, EltPerPack/2>::preOp(fn, a.half[0]);
      a.half[1] = Apply_PreOp<Fn, EltPerPack/2>::preOp(fn, a.half[1]);
    }
    return a;
  }
};
// Base case definition (EltPerPack == 1), by default is identity function.
template<typename Fn>
struct Apply_PreOp<Fn, /*EltPerPack=*/1> {
  static constexpr bool IsIdentity = true;
  template<int Size>
  __device__ __forceinline__ static BytePack<Size> preOp(Fn fn, BytePack<Size> a) {
    return a;
  }
};
// Base case definition (EltPerPack == 0), is nonsense!
template<typename Fn>
struct Apply_PreOp<Fn, /*EltPerPack=*/0> {
  static constexpr bool IsIdentity = true;
  __device__ __forceinline__ static BytePack<0> preOp(Fn fn, BytePack<0> a) { return {}; }
};

////////////////////////////////////////////////////////////////////////////////
// Apply_PostOp

// General recursive definition (EltPerPack > 1).
template<typename Fn, int EltPerPack>
struct Apply_PostOp {
  static constexpr bool IsIdentity = Apply_PostOp<Fn, EltPerPack/2>::IsIdentity;
  template<int Size>
  __device__ __forceinline__ static BytePack<Size> postOp(Fn fn, BytePack<Size> a) {
    #if __cpp_if_constexpr
    if constexpr(!IsIdentity) {
    #else
    if (!IsIdentity) {
    #endif
      // The `if (!IsIdentity)` condition is not strictly necessary, but it may help
      // compiler in that it won't have to tear a register apart for no reason
      // just to put it back together again.
      a.half[0] = Apply_PostOp<Fn, EltPerPack/2>::postOp(fn, a.half[0]);
      a.half[1] = Apply_PostOp<Fn, EltPerPack/2>::postOp(fn, a.half[1]);
    }
    return a;
  }
};
// Base case definition (EltPerPack == 1), by default is identity function.
template<typename Fn>
struct Apply_PostOp<Fn, /*EltPerPack=*/1> {
  static constexpr bool IsIdentity = true;
  template<int Size>
  __device__ __forceinline__ static BytePack<Size> postOp(Fn fn, BytePack<Size> a) {
    return a;
  }
};
// Base case definition (EltPerPack == 0), is nonsense!
template<typename Fn>
struct Apply_PostOp<Fn, /*EltPerPack=*/0> {
  static constexpr bool IsIdentity = true;
  __device__ __forceinline__ static BytePack<0> postOp(Fn fn, BytePack<0> a) { return {}; }
};

////////////////////////////////////////////////////////////////////////////////
// FuncPreMulSum

// PreOp of FuncPreMulSum for integral types, float, and double.
template<typename T>
struct Apply_PreOp<FuncPreMulSum<T>, /*EltPerPack=*/1> {
  static constexpr bool IsIdentity = false;
  __device__ __forceinline__ static BytePack<sizeof(T)> preOp(FuncPreMulSum<T> fn, BytePack<sizeof(T)> a) {
    return toPack<T>(fromPack<T>(a) * fn.scale);
  }
};

////////////////////////////////////////////////////////////////////////////////
// Apply_PreOp of FuncPreMulSum for half.

template<>
struct Apply_PreOp<FuncPreMulSum<half>, /*EltPerPack=*/1> {
  static constexpr bool IsIdentity = false;
  __device__ __forceinline__ static BytePack<sizeof(half)> preOp(FuncPreMulSum<half> fn, BytePack<sizeof(half)> a) {
    return toPack<half>(__hmul(fromPack<half>(a), fn.scale.x));
  }
};
template<>
struct Apply_PreOp<FuncPreMulSum<half>, /*EltPerPack=*/2> {
  static constexpr bool IsIdentity = false;
  __device__ __forceinline__ static BytePack<sizeof(half2)> preOp(FuncPreMulSum<half> fn, BytePack<sizeof(half2)> a) {
    return toPack<half2>(__hmul2(fromPack<half2>(a), fn.scale));
  }
};

////////////////////////////////////////////////////////////////////////////////
// Apply_PreOp of FuncPreMulSum for bfloat16.

template<>
struct Apply_PreOp<FuncPreMulSum<__ppu_bfloat16>, /*EltPerPack=*/1> {
  static constexpr bool IsIdentity = false;
  __device__ __forceinline__ static BytePack<sizeof(__ppu_bfloat16)> preOp(FuncPreMulSum<__ppu_bfloat16> fn, BytePack<sizeof(__ppu_bfloat16)> a) {
    return toPack<__ppu_bfloat16>(__hmul(fromPack<__ppu_bfloat16>(a), fn.scale.x));
  }
};
template<>
struct Apply_PreOp<FuncPreMulSum<__ppu_bfloat16>, /*EltPerPack=*/2> {
  static constexpr bool IsIdentity = false;
  __device__ __forceinline__ static BytePack<sizeof(__ppu_bfloat162)> preOp(FuncPreMulSum<__ppu_bfloat16> fn, BytePack<sizeof(__ppu_bfloat162)> a) {
    return toPack<__ppu_bfloat162>(__hmul2(fromPack<__ppu_bfloat162>(a), fn.scale));
  }
};

////////////////////////////////////////////////////////////////////////////////
// Apply_PreOp of FuncPreMulSum for fp8.

#if (defined __HGGC_ARCH__) && (__HGGC_ARCH__ >= 150)
template<>
struct Apply_PreOp<FuncPreMulSum<__hg_fp8_e4m3>, /*EltPerPack=*/1> {
  static constexpr bool IsIdentity = false;
  __device__ __forceinline__ static BytePack<sizeof(__hg_fp8_e4m3)> preOp(FuncPreMulSum<__hg_fp8_e4m3> fn, BytePack<sizeof(__hg_fp8_e4m3)> a) {
    return toPack<__hg_fp8_e4m3>(__hg_fp8_e4m3(__hmul(__half(fromPack<__hg_fp8_e4m3>(a)), fn.scale.x)));
  }
};
template<>
struct Apply_PreOp<FuncPreMulSum<__hg_fp8_e4m3>, /*EltPerPack=*/2> {
  static constexpr bool IsIdentity = false;
  __device__ __forceinline__ static BytePack<sizeof(__hg_fp8x2_e4m3)> preOp(FuncPreMulSum<__hg_fp8_e4m3> fn, BytePack<sizeof(__hg_fp8x2_e4m3)> a) {
    return toPack<__hg_fp8x2_e4m3>(__hg_fp8x2_e4m3(__hmul2(__half2(fromPack<__hg_fp8x2_e4m3>(a)), fn.scale)));
  }
};

template<>
struct Apply_PreOp<FuncPreMulSum<__hg_fp8_e5m2>, /*EltPerPack=*/1> {
  static constexpr bool IsIdentity = false;
  __device__ __forceinline__ static BytePack<sizeof(__hg_fp8_e5m2)> preOp(FuncPreMulSum<__hg_fp8_e5m2> fn, BytePack<sizeof(__hg_fp8_e5m2)> a) {
    return toPack<__hg_fp8_e5m2>(__hg_fp8_e5m2(__hmul(__half(fromPack<__hg_fp8_e5m2>(a)), fn.scale.x)));
  }
};
template<>
struct Apply_PreOp<FuncPreMulSum<__hg_fp8_e5m2>, /*EltPerPack=*/2> {
  static constexpr bool IsIdentity = false;
  __device__ __forceinline__ static BytePack<sizeof(__hg_fp8x2_e5m2)> preOp(FuncPreMulSum<__hg_fp8_e5m2> fn, BytePack<sizeof(__hg_fp8x2_e5m2)> a) {
    return toPack<__hg_fp8x2_e5m2>(__hg_fp8x2_e5m2(__hmul2(__half2(fromPack<__hg_fp8x2_e5m2>(a)), fn.scale)));
  }
};
#else
template<>
struct Apply_PreOp<FuncPreMulSum<__hg_fp8_e4m3>, /*EltPerPack=*/1> {
  static constexpr bool IsIdentity = false;
  __device__ __forceinline__ static BytePack<sizeof(__hg_fp8_e4m3)> preOp(FuncPreMulSum<__hg_fp8_e4m3> fn, BytePack<sizeof(__hg_fp8_e4m3)> a) {
    return toPack<__hg_fp8_e4m3>(__hg_fp8_e4m3(0));
  }
};
template<>
struct Apply_PreOp<FuncPreMulSum<__hg_fp8_e4m3>, /*EltPerPack=*/2> {
  static constexpr bool IsIdentity = false;
  __device__ __forceinline__ static BytePack<sizeof(__hg_fp8x2_e4m3)> preOp(FuncPreMulSum<__hg_fp8_e4m3> fn, BytePack<sizeof(__hg_fp8x2_e4m3)> a) {
    return toPack<__hg_fp8x2_e4m3>(__hg_fp8x2_e4m3(make_double2(0.0, 0.0)));
  }
};

template<>
struct Apply_PreOp<FuncPreMulSum<__hg_fp8_e5m2>, /*EltPerPack=*/1> {
  static constexpr bool IsIdentity = false;
  __device__ __forceinline__ static BytePack<sizeof(__hg_fp8_e5m2)> preOp(FuncPreMulSum<__hg_fp8_e5m2> fn, BytePack<sizeof(__hg_fp8_e5m2)> a) {
    return toPack<__hg_fp8_e5m2>(__hg_fp8_e5m2(0));
  }
};
template<>
struct Apply_PreOp<FuncPreMulSum<__hg_fp8_e5m2>, /*EltPerPack=*/2> {
  static constexpr bool IsIdentity = false;
  __device__ __forceinline__ static BytePack<sizeof(__hg_fp8x2_e5m2)> preOp(FuncPreMulSum<__hg_fp8_e5m2> fn, BytePack<sizeof(__hg_fp8x2_e5m2)> a) {
    return toPack<__hg_fp8x2_e5m2>(__hg_fp8x2_e5m2(make_double2(0.0, 0.0)));
  }
};
#endif

////////////////////////////////////////////////////////////////////////////////
// FuncSumPostDiv

template<typename T, bool IsFloating=IsFloatingPoint<T>::value>
struct FuncSumPostDiv;

template<typename T>
struct RedOpArg<FuncSumPostDiv<T>> {
  static constexpr bool ArgUsed = true;
  __device__ __forceinline__ static uint64_t loadArg(void *ptr) {
    return *(uint64_t*)ptr;
  }
};

template<typename T>
struct FuncSumPostDiv<T, /*IsFloating=*/false>: FuncSum<T> {
  static_assert(T(0) < T(-1), "FuncSumPostDiv is only for implementing ncclAvg on uint types.");
  using UintType = typename std::conditional<sizeof(T) == 8, uint64_t, uint32_t>::type;
  uint32_t divisor:31, isSigned:1;
  UintType recip;
  __device__ __forceinline__ FuncSumPostDiv(uint64_t opArg) {
    isSigned = opArg & 1;
    divisor = opArg >> 1;
    recip = divisor ? UintType(-1) / divisor : 0;
  }
  __device__ __forceinline__ T divide(T x) const {
    // x is negative iff we are in signed mode and the top bit is set.
    bool xneg = isSigned && (x & ~(T(-1)>>1));
    // Compute abs(x):
    // T(-x), not -T(x): the latter negates after the implicit promotion to int,
    // so for T=uint8_t and x=0xff (i.e. -1) it yields 0xffffff01 instead of the
    // 0x1 we want.
    UintType xabs = xneg ? T(-x) : x;
    // Compute quotient by multiplying by reciprocal.
    UintType q = sizeof(T) == 8 ? __umul64hi(xabs, recip) : __umulhi(xabs, recip);
    // Quotient may be off by one so do a fixup.
    if (xabs - q * divisor >= divisor) q += 1;
    // If original x was negative then we have to negate it back since we were
    // working with its abs val.
    return xneg ? -T(q) : T(q);
  }
};

template<typename T>
struct FuncSumPostDiv<T, /*IsFloating=*/true> {
  static_assert(sizeof(T)!=sizeof(T), "FuncSumPostDiv is only for implementing ncclAvg on integral types.");
};

template<typename T, bool IsFloating>
struct FuncEltType<FuncSumPostDiv<T, IsFloating>> { using type = T; };

template<typename T, int EltPerPack>
struct Apply_Reduce<FuncSumPostDiv<T, /*IsFloating=*/false>, EltPerPack> {
  __device__ __forceinline__ static BytePack<EltPerPack * sizeof(T)> reduce(
      FuncSumPostDiv<T, false> fn, BytePack<EltPerPack * sizeof(T)> a, BytePack<EltPerPack * sizeof(T)> b) {
    // FuncSumPostDiv reduce dispatches to FuncSum; the division is a postOp.
    return Apply_Reduce<FuncSum<T>, EltPerPack>::reduce(FuncSum<T>(), a, b);
  }
};

template<typename T>
struct Apply_PostOp<FuncSumPostDiv<T, /*IsFloating=*/false>, /*EltPerPack=*/1> {
  static constexpr bool IsIdentity = false;
  __device__ __forceinline__ static BytePack<sizeof(T)> postOp(FuncSumPostDiv<T, false> fn, BytePack<sizeof(T)> a) {
    return toPack<T>(fn.divide(fromPack<T>(a)));
  }
};

#endif // REDUCE_KERNEL_H_
