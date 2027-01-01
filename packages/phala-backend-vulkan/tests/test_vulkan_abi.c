// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik
#include "phala/runtime/abi.h"

#include <stddef.h>
#include <stdio.h>

extern phala_u32 phala_backend_get_abi_version(void);
extern int phala_backend_probe(PhalaDeviceInfoC *out_info, char *err_buf,
                               size_t err_cap);
extern int phala_backend_init(char *err_buf, size_t err_cap);
extern void phala_backend_shutdown(void);
extern int phala_backend_run_self_test(phala_f32 *out_max_err, char *err_buf,
                                       size_t err_cap);

int main(void) {
  phala_u32 abi = phala_backend_get_abi_version();
  if (abi != PHALA_BACKEND_ABI_VERSION) {
    fprintf(stderr, "ABI mismatch: got %u expected %u\n", abi,
            PHALA_BACKEND_ABI_VERSION);
    return 1;
  }

  PhalaDeviceInfoC info = {0};
  char err[256] = {0};
  if (phala_backend_probe(&info, err, sizeof(err)) != 0) {
    fprintf(stderr, "probe failed: %s\n", err);
    return 1;
  }
  printf("ABI v%u probe OK (vendor=%u integrated=%u fp32=%u)\n", abi,
         info.vendor, info.integrated, info.capabilities.fp32);

  if (phala_backend_init(err, sizeof(err)) != 0) {
    fprintf(stderr, "init failed: %s\n", err);
    return 1;
  }

  phala_f32 max_err = -1.0f;
  if (phala_backend_run_self_test(&max_err, err, sizeof(err)) != 0) {
    fprintf(stderr, "self_test failed: %s\n", err);
    phala_backend_shutdown();
    return 1;
  }

  phala_backend_shutdown();
  printf("PASS: embedded SPIR-V FP32 vec_add max_abs_err = %g\n", max_err);
  return 0;
}
