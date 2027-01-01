// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik
//
#include "phala/runtime/abi.h"
#include "vulkan_context.hpp"

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

#define PHALA_VK_EXPORT __attribute__((visibility("default")))

namespace {

std::mutex g_ctx_mutex;
phala::vk::VulkanContext *g_ctx = nullptr;

void write_err(char *buf, size_t cap, const std::string &msg) {
  if (buf == nullptr || cap == 0)
    return;
  const size_t n = msg.size() < (cap - 1) ? msg.size() : (cap - 1);
  std::memcpy(buf, msg.data(), n);
  buf[n] = '\0';
}

auto map_vendor(uint32_t pci_vendor_id) {
  switch (pci_vendor_id) {
  case 0x8086u:
    return PHALA_VENDOR_INTEL;
  case 0x10DEu:
    return PHALA_VENDOR_NVIDIA;
  case 0x1002u:
    return PHALA_VENDOR_AMD;
  default:
    return PHALA_VENDOR_UNKNOWN;
  }
}

} // namespace

extern "C" {

PHALA_VK_EXPORT phala_u32 phala_backend_get_abi_version(void) {
  return PHALA_BACKEND_ABI_VERSION;
}

PHALA_VK_EXPORT int phala_backend_probe(PhalaDeviceInfoC *out_info,
                                        char *err_buf, size_t err_cap) {
  auto summary = phala::vk::VulkanContext::probe();
  if (!summary.ok) {
    write_err(err_buf, err_cap, summary.error);
    return 1;
  }
  if (out_info != nullptr) {
    std::memset(out_info, 0, sizeof(*out_info));
    out_info->struct_size = static_cast<phala_u32>(sizeof(*out_info));
    out_info->vendor = map_vendor(summary.vendor_id);
    out_info->integrated = summary.integrated ? 1u : 0u;
    out_info->capabilities.fp32 = PHALA_SUPPORT_SUPPORTED;
  }
  return 0;
}

PHALA_VK_EXPORT int phala_backend_init(char *err_buf, size_t err_cap) {
  std::lock_guard<std::mutex> lock(g_ctx_mutex);
  if (g_ctx != nullptr && g_ctx->is_initialized()) {
    return 0;
  }
  auto *ctx = new (std::nothrow) phala::vk::VulkanContext();
  if (ctx == nullptr) {
    write_err(err_buf, err_cap, "Out of memory allocating VulkanContext");
    return 1;
  }
  std::string err;
  if (!ctx->init(&err)) {
    delete ctx;
    write_err(err_buf, err_cap, err);
    return 1;
  }
  g_ctx = ctx;
  return 0;
}

PHALA_VK_EXPORT void phala_backend_shutdown(void) {
  std::lock_guard<std::mutex> lock(g_ctx_mutex);
  delete g_ctx;
  g_ctx = nullptr;
}

PHALA_VK_EXPORT int phala_backend_run_self_test(phala_f32 *out_max_err,
                                                char *err_buf, size_t err_cap) {
  std::lock_guard<std::mutex> lock(g_ctx_mutex);
  if (g_ctx == nullptr || !g_ctx->is_initialized()) {
    write_err(err_buf, err_cap, "Backend not initialized");
    return 1;
  }
  std::string err;
  float max_err = 0.0f;
  if (!g_ctx->run_fp32_vec_add_self_test(&max_err, 4096, &err)) {
    write_err(err_buf, err_cap, err);
    return 1;
  }
  if (out_max_err != nullptr) {
    *out_max_err = max_err;
  }
  return 0;
}

} // extern "C"
