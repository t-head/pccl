// SPDX-License-Identifier: Apache-2.0
// Host-only, SDK-linked control to distinguish device/runtime failures from ctypes failures.
#include <hggc_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

static void check(hggcError_t rc, const char* op) {
  if (rc != hggcSuccess) {
    std::fprintf(stderr, "%s: %d (%s)\n", op, static_cast<int>(rc), hggcGetErrorString(rc));
    std::exit(1);
  }
}
#define CHECK(expr) check((expr), #expr)

static bool same_pci(const char* a, const char* b) {
  unsigned lhs[4], rhs[4];
  return std::sscanf(a, "%x:%x:%x.%x", lhs, lhs+1, lhs+2, lhs+3) == 4 &&
         std::sscanf(b, "%x:%x:%x.%x", rhs, rhs+1, rhs+2, rhs+3) == 4 &&
         std::memcmp(lhs, rhs, sizeof(lhs)) == 0;
}

int main(int argc, char** argv) {
  if (argc != 4 || (std::strcmp(argv[1], "probe") && std::strcmp(argv[1], "hold"))) return 2;
  int count = -1;
  CHECK(hggcGetDeviceCount(&count));
  if (count != 2) { std::fprintf(stderr,"runtime reports %d devices; expected two\n",count); return 1; }
  char bus[2][64] = {};
  void* memory[2] = {};
  // Verify both identities before performing any allocation.
  for (int i=0;i<2;++i) {
    CHECK(hggcDeviceGetPCIBusId(bus[i],sizeof(bus[i]),i));
    if (!same_pci(bus[i],argv[i+2])) { std::fprintf(stderr,"ordinal %d: %s, expected %s\n",i,bus[i],argv[i+2]); return 1; }
  }
  for (int i=0;i<2;++i) {
    CHECK(hggcSetDevice(i));
    CHECK(hggcMalloc(&memory[i],65536));
    CHECK(hggcMemset(memory[i],7,65536));
    CHECK(hggcDeviceSynchronize());
  }
  std::printf("PROBE_READY %s %s\n",bus[0],bus[1]); std::fflush(stdout);
  if (std::strcmp(argv[1],"hold") == 0) std::this_thread::sleep_for(std::chrono::seconds(230));
  for (int i=0;i<2;++i) { CHECK(hggcSetDevice(i)); CHECK(hggcFree(memory[i])); }
  return 0;
}
