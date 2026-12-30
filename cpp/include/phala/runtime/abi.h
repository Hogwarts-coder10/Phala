// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#ifndef PHALA_RUNTIME_ABI_H
#define PHALA_RUNTIME_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include "phala/core/types.hpp"
#include <type_traits>
extern "C" {
#endif

#define PHALA_BACKEND_ABI_VERSION 1u

/* C-compatible aliases mirroring phala::core (cpp/include/phala/core/types.hpp)
 */
typedef uint8_t phala_u8;
typedef int8_t phala_i8;
typedef uint16_t phala_u16;
typedef uint32_t phala_u32;
typedef uint64_t phala_u64;
typedef int32_t phala_i32;
typedef int64_t phala_i64;
typedef float phala_f32;
typedef double phala_f64;
typedef size_t phala_usize;

/* Domain-specific RL aliases mirroring phala::core */
typedef phala_f64 phala_scalar; /* CPU Scalar is f64 */
typedef phala_i64 phala_state_id;
typedef phala_i64 phala_action_id;
typedef phala_u64 phala_seed;

#ifdef __cplusplus
static_assert(std::is_same_v<phala_u8, phala::core::u8>);
static_assert(std::is_same_v<phala_u16, phala::core::u16>);
static_assert(std::is_same_v<phala_u32, phala::core::u32>);
static_assert(std::is_same_v<phala_u64, phala::core::u64>);
static_assert(std::is_same_v<phala_i32, phala::core::i32>);
static_assert(std::is_same_v<phala_i64, phala::core::i64>);
static_assert(std::is_same_v<phala_f32, phala::core::f32>);
static_assert(std::is_same_v<phala_f64, phala::core::f64>);
static_assert(std::is_same_v<phala_usize, phala::core::usize>);
static_assert(std::is_same_v<phala_scalar, phala::core::Scalar>);
static_assert(std::is_same_v<phala_state_id, phala::core::StateId>);
static_assert(std::is_same_v<phala_action_id, phala::core::ActionId>);
static_assert(std::is_same_v<phala_seed, phala::core::Seed>);
#endif

typedef enum PhalaStatus {
  PHALA_STATUS_OK = 0,
  PHALA_STATUS_INVALID_ARGUMENT = 1,
  PHALA_STATUS_ABI_MISMATCH = 2,
  PHALA_STATUS_NO_DEVICE = 3,
  PHALA_STATUS_DRIVER_UNAVAILABLE = 4,
  PHALA_STATUS_UNSUPPORTED_DTYPE = 5,
  PHALA_STATUS_OUT_OF_MEMORY = 6,
  PHALA_STATUS_RUNTIME_ERROR = 7,
  PHALA_STATUS_NOT_IMPLEMENTED = 8
} PhalaStatus;

typedef enum PhalaSupport {
  PHALA_SUPPORT_UNKNOWN = 0,
  PHALA_SUPPORT_UNSUPPORTED = 1,
  PHALA_SUPPORT_SUPPORTED = 2
} PhalaSupport;

typedef enum PhalaDtype {
  PHALA_DTYPE_FP32 = 0,
  PHALA_DTYPE_FP64 = 1,
  PHALA_DTYPE_FP16 = 2,
  PHALA_DTYPE_BF16 = 3
} PhalaDtype;

typedef enum PhalaVendor {
  PHALA_VENDOR_UNKNOWN = 0,
  PHALA_VENDOR_INTEL = 1,
  PHALA_VENDOR_NVIDIA = 2,
  PHALA_VENDOR_AMD = 3
} PhalaVendor;

typedef struct PhalaBackendContext PhalaBackendContext;
typedef struct PhalaBufferHandle PhalaBufferHandle;

typedef struct PhalaDeviceCapabilitiesC {
  PhalaSupport fp32;
  PhalaSupport fp64;
  PhalaSupport fp16;
  PhalaSupport bf16;
} PhalaDeviceCapabilitiesC;

typedef struct PhalaDeviceInfoC {
  phala_u32 struct_size;
  char runtime_id[128];
  char name[256];
  char pci_bdf[32]; /* empty if unknown */
  phala_u8 has_uuid;
  phala_u8 uuid[16];
  phala_u8 has_luid;
  phala_u8 luid[8];
  PhalaVendor vendor;
  phala_i8 integrated;    /* -1 unknown, 0 discrete, 1 integrated */
  phala_i8 shared_memory; /* -1 unknown, 0 dedicated, 1 shared */
  phala_u8 has_memory_bytes;
  phala_u64 memory_bytes;
  PhalaDeviceCapabilitiesC capabilities;
} PhalaDeviceInfoC;

typedef struct PhalaErrorInfo {
  PhalaStatus status;
  char message[256];
} PhalaErrorInfo;

typedef struct PhalaBackendVTable {
  phala_u32 struct_size;
  phala_u32 abi_version;
  const char *backend_id; /* static lifetime string owned by backend */

  /* Context lifecycle: backend owns allocator; destroy matches create. */
  PhalaStatus (*create_context)(phala_u32 device_index,
                                PhalaBackendContext **out_ctx,
                                PhalaErrorInfo *err);
  void (*destroy_context)(PhalaBackendContext *ctx);

  /* Read-only discovery */
  PhalaStatus (*enumerate_devices)(PhalaDeviceInfoC *out_devices,
                                   phala_usize capacity, phala_usize *out_count,
                                   PhalaErrorInfo *err);

  /* Buffer lifecycle & host transfers (sync in ABI v1) */
  PhalaStatus (*alloc_buffer)(PhalaBackendContext *ctx, phala_usize bytes,
                              PhalaBufferHandle **out_buf, PhalaErrorInfo *err);
  void (*free_buffer)(PhalaBackendContext *ctx, PhalaBufferHandle *buf);
  PhalaStatus (*copy_to_device)(PhalaBackendContext *ctx,
                                PhalaBufferHandle *dst, const void *src_host,
                                phala_usize bytes, PhalaErrorInfo *err);
  PhalaStatus (*copy_to_host)(PhalaBackendContext *ctx, void *dst_host,
                              const PhalaBufferHandle *src, phala_usize bytes,
                              PhalaErrorInfo *err);
  PhalaStatus (*synchronize)(PhalaBackendContext *ctx, PhalaErrorInfo *err);
} PhalaBackendVTable;

/* Required exported symbol from every native backend shared library */
typedef PhalaStatus (*PhalaGetBackendVTableFn)(phala_u32 requested_abi_version,
                                               const PhalaBackendVTable **out);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* PHALA_RUNTIME_ABI_H */
