// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik
/* Pure C11 compile-time smoke check for cpp/include/phala/runtime/abi.h */

#include "phala/runtime/abi.h"

#include <stddef.h>

_Static_assert(PHALA_BACKEND_ABI_VERSION == 1u, "Expected ABI v1");
_Static_assert(sizeof(phala_u8) == 1u, "phala_u8 must be 1 byte");
_Static_assert(sizeof(phala_u32) == 4u, "phala_u32 must be 4 bytes");
_Static_assert(sizeof(phala_u64) == 8u, "phala_u64 must be 8 bytes");
_Static_assert(sizeof(phala_i64) == 8u, "phala_i64 must be 8 bytes");
_Static_assert(sizeof(phala_f32) == 4u, "phala_f32 must be 4 bytes");
_Static_assert(sizeof(phala_f64) == 8u, "phala_f64 must be 8 bytes");
_Static_assert(sizeof(phala_scalar) == sizeof(phala_f64),
               "CPU scalar must stay f64");

int main(void) {
  PhalaDeviceInfoC info = {0};
  info.struct_size = (phala_u32)sizeof(info);
  info.vendor = PHALA_VENDOR_INTEL;
  info.capabilities.fp32 = PHALA_SUPPORT_SUPPORTED;
  info.capabilities.fp64 = PHALA_SUPPORT_SUPPORTED;
  return info.struct_size > 0 ? 0 : 1;
}
