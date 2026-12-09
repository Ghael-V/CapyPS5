// stdafx.h : includefile for standard system include files,
// or project specific include files that are used frequently, but
// are changed infrequently
//

#pragma once

#if defined(_MSC_VER)

#include "targetver.h"

#define _CRT_SECURE_NO_WARNINGS 1

#include <stdio.h>
#include <tchar.h>
#include <stdlib.h>
#include <string.h>
#include <intrin.h>
#include <assert.h>
#include <Windows.h>

#pragma warning (disable: 4244)

// TODO: reference additional headers your program requires here
typedef unsigned char byte;
typedef unsigned char uint8;
typedef unsigned int uint32;
typedef unsigned __int64 uint64;
typedef signed __int64 int64;
typedef signed int int32;
typedef unsigned short uint16;
typedef signed short int16;
typedef unsigned int uint;

#else

// CapyPS5: GCC/Clang build (Android arm64, Linux x86-64). The MSVC intrinsics
// ooz relies on are given their GCC equivalents; SSE2 maps to NEON through
// sse2neon on ARM.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <stdint.h>

#if defined(__aarch64__) || defined(__arm__)
#include "sse2neon.h"
#else
#include <immintrin.h>
#endif

#define __forceinline inline __attribute__((always_inline))

typedef unsigned char byte;
typedef uint8_t uint8;
typedef uint32_t uint32;
typedef uint64_t uint64;
typedef int64_t int64;
typedef int32_t int32;
typedef uint16_t uint16;
typedef int16_t int16;
typedef unsigned int uint;

static inline unsigned char _BitScanReverse(unsigned long *index, unsigned long mask) {
  if ((uint32)mask == 0) {
    *index = 0;
    return 0;
  }
  *index = 31 - __builtin_clz((uint32)mask);
  return 1;
}

static inline unsigned char _BitScanForward(unsigned long *index, unsigned long mask) {
  if ((uint32)mask == 0) {
    *index = 0;
    return 0;
  }
  *index = __builtin_ctz((uint32)mask);
  return 1;
}

static inline uint32 _rotl(uint32 value, int shift) {
  shift &= 31;
  return shift == 0 ? value : (value << shift) | (value >> (32 - shift));
}

#define _byteswap_ushort(x) __builtin_bswap16(x)
#define _byteswap_ulong(x) __builtin_bswap32(x)
#define _byteswap_uint64(x) __builtin_bswap64(x)

#endif
