#ifndef NVARCHSIM_SUPPORT_TOOLCHAIN_H
#define NVARCHSIM_SUPPORT_TOOLCHAIN_H

// Public headers require C++17 or newer. The project build itself selects ISO
// C++17; consumers using a newer language mode do not need a negative probe.

#if defined(__cplusplus)
#if __cplusplus < 201703L
#error "nvarchsim requires ISO C++17 or newer"
#endif
#else
#error "nvarchsim requires a C++ compiler"
#endif

#endif  // NVARCHSIM_SUPPORT_TOOLCHAIN_H
