// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik
#pragma once

#include "vulkan_loader.hpp"

#include <cstdint>
#include <string>

namespace phala::vk {

struct ProbeSummary {
  bool ok{false};
  std::string device_name;
  uint32_t vendor_id{0};
  bool integrated{false};
  bool has_compute_queue{false};
  std::string error;
};

class VulkanContext {
public:
  VulkanContext() = default;
  ~VulkanContext();

  VulkanContext(const VulkanContext &) = delete;
  VulkanContext &operator=(const VulkanContext &) = delete;

  bool init(std::string *err = nullptr);
  void shutdown() noexcept;
  bool is_initialized() const noexcept { return device_ != VK_NULL_HANDLE; }

  const std::string &device_name() const noexcept { return device_name_; }
  uint32_t vendor_id() const noexcept { return vendor_id_; }
  bool integrated() const noexcept { return integrated_; }

  bool run_fp32_vec_add_self_test(float *out_max_abs_err, uint32_t count = 4096,
                                  std::string *err = nullptr);

  static ProbeSummary probe();

private:
  uint32_t find_memory_type(uint32_t type_bits,
                            VkMemoryPropertyFlags required) const;

  VulkanLibrary lib_;
  DeviceFns dfn_;
  VkInstance instance_{VK_NULL_HANDLE};
  VkPhysicalDevice phys_{VK_NULL_HANDLE};
  VkDevice device_{VK_NULL_HANDLE};
  VkQueue queue_{VK_NULL_HANDLE};
  uint32_t compute_qf_{UINT32_MAX};
  std::string device_name_;
  uint32_t vendor_id_{0};
  bool integrated_{false};
};

} // namespace phala::vk
