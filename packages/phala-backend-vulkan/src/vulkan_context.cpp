// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik
#include "vec_add_spv.hpp"
#include "vulkan_context.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace phala::vk {

namespace {

bool set_err(std::string *err, const std::string &msg) {
  if (err != nullptr) {
    *err = msg;
  }
  return false;
}

} // namespace

VulkanContext::~VulkanContext() { shutdown(); }

void VulkanContext::shutdown() noexcept {
  if (device_ != VK_NULL_HANDLE && dfn_.destroy_device != nullptr) {
    dfn_.destroy_device(device_, nullptr);
    device_ = VK_NULL_HANDLE;
  }
  if (instance_ != VK_NULL_HANDLE && lib_.destroy_instance != nullptr) {
    lib_.destroy_instance(instance_, nullptr);
    instance_ = VK_NULL_HANDLE;
  }
  phys_ = VK_NULL_HANDLE;
  queue_ = VK_NULL_HANDLE;
  compute_qf_ = UINT32_MAX;
}

ProbeSummary VulkanContext::probe() {
  ProbeSummary out{};
  VulkanLibrary lib;
  if (!lib.load(&out.error)) {
    return out;
  }

  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "phala-backend-vulkan-probe";
  app.apiVersion = VK_API_VERSION_1_0;

  VkInstanceCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;

  VkInstance inst{VK_NULL_HANDLE};
  if (lib.create_instance(&ici, nullptr, &inst) != VK_SUCCESS) {
    out.error = "vkCreateInstance failed";
    return out;
  }
  if (!lib.load_instance_fns(inst, &out.error)) {
    if (lib.destroy_instance)
      lib.destroy_instance(inst, nullptr);
    return out;
  }

  uint32_t dev_count = 0;
  if (lib.enumerate_physical_devices(inst, &dev_count, nullptr) != VK_SUCCESS ||
      dev_count == 0) {
    out.error = "No Vulkan physical devices found";
    lib.destroy_instance(inst, nullptr);
    return out;
  }
  std::vector<VkPhysicalDevice> devs(dev_count);
  if (lib.enumerate_physical_devices(inst, &dev_count, devs.data()) !=
      VK_SUCCESS) {
    out.error = "vkEnumeratePhysicalDevices failed";
    lib.destroy_instance(inst, nullptr);
    return out;
  }

  VkPhysicalDevice phys = devs[0];
  VkPhysicalDeviceProperties props{};
  lib.get_physical_device_properties(phys, &props);
  out.device_name = props.deviceName;
  out.vendor_id = props.vendorID;
  out.integrated = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);

  uint32_t qf_count = 0;
  lib.get_queue_family_properties(phys, &qf_count, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(qf_count);
  lib.get_queue_family_properties(phys, &qf_count, qfs.data());
  for (const auto &qf : qfs) {
    if (qf.queueFlags & VK_QUEUE_COMPUTE_BIT) {
      out.has_compute_queue = true;
      break;
    }
  }

  lib.destroy_instance(inst, nullptr);
  out.ok = out.has_compute_queue;
  if (!out.ok) {
    out.error = "No compute queue family available";
  }
  return out;
}

bool VulkanContext::init(std::string *err) {
  if (is_initialized()) {
    return true;
  }
  if (!lib_.load(err)) {
    return false;
  }

  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "phala-backend-vulkan";
  app.apiVersion = VK_API_VERSION_1_0;

  VkInstanceCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;

  if (lib_.create_instance(&ici, nullptr, &instance_) != VK_SUCCESS) {
    return set_err(err, "vkCreateInstance failed");
  }
  if (!lib_.load_instance_fns(instance_, err)) {
    shutdown();
    return false;
  }

  uint32_t dev_count = 0;
  if (lib_.enumerate_physical_devices(instance_, &dev_count, nullptr) !=
          VK_SUCCESS ||
      dev_count == 0) {
    shutdown();
    return set_err(err, "No Vulkan physical devices found");
  }
  std::vector<VkPhysicalDevice> devs(dev_count);
  if (lib_.enumerate_physical_devices(instance_, &dev_count, devs.data()) !=
      VK_SUCCESS) {
    shutdown();
    return set_err(err, "vkEnumeratePhysicalDevices failed");
  }
  phys_ = devs[0];

  VkPhysicalDeviceProperties props{};
  lib_.get_physical_device_properties(phys_, &props);
  device_name_ = props.deviceName;
  vendor_id_ = props.vendorID;
  integrated_ = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);

  uint32_t qf_count = 0;
  lib_.get_queue_family_properties(phys_, &qf_count, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(qf_count);
  lib_.get_queue_family_properties(phys_, &qf_count, qfs.data());
  for (uint32_t i = 0; i < qf_count; ++i) {
    if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
      compute_qf_ = i;
      break;
    }
  }
  if (compute_qf_ == UINT32_MAX) {
    shutdown();
    return set_err(err, "No compute queue family available");
  }

  float priority = 1.0f;
  VkDeviceQueueCreateInfo qci{};
  qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  qci.queueFamilyIndex = compute_qf_;
  qci.queueCount = 1;
  qci.pQueuePriorities = &priority;

  VkDeviceCreateInfo dci{};
  dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;

  if (lib_.create_device(phys_, &dci, nullptr, &device_) != VK_SUCCESS) {
    shutdown();
    return set_err(err, "vkCreateDevice failed");
  }
  if (!dfn_.load(lib_.get_device_proc_addr, device_, err)) {
    shutdown();
    return false;
  }
  dfn_.get_device_queue(device_, compute_qf_, 0, &queue_);
  return true;
}

uint32_t VulkanContext::find_memory_type(uint32_t type_bits,
                                         VkMemoryPropertyFlags required) const {
  VkPhysicalDeviceMemoryProperties props{};
  lib_.get_memory_properties(phys_, &props);
  for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
    if ((type_bits & (1u << i)) &&
        (props.memoryTypes[i].propertyFlags & required) == required) {
      return i;
    }
  }
  return UINT32_MAX;
}

bool VulkanContext::run_fp32_vec_add_self_test(float *out_max_abs_err,
                                               uint32_t count,
                                               std::string *err) {
  if (!is_initialized()) {
    return set_err(err, "VulkanContext not initialized");
  }
  const VkDeviceSize bytes = static_cast<VkDeviceSize>(count) * sizeof(float);

  struct Buffer {
    VkBuffer buf{VK_NULL_HANDLE};
    VkDeviceMemory mem{VK_NULL_HANDLE};
  };
  auto destroy_buf = [&](Buffer &b) {
    if (b.buf != VK_NULL_HANDLE)
      dfn_.destroy_buffer(device_, b.buf, nullptr);
    if (b.mem != VK_NULL_HANDLE)
      dfn_.free_memory(device_, b.mem, nullptr);
    b = {};
  };
  auto create_buf = [&](Buffer &out) -> bool {
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = bytes;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (dfn_.create_buffer(device_, &info, nullptr, &out.buf) != VK_SUCCESS) {
      return set_err(err, "vkCreateBuffer failed");
    }
    VkMemoryRequirements req{};
    dfn_.get_buffer_memory_requirements(device_, out.buf, &req);
    const uint32_t idx = find_memory_type(
        req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (idx == UINT32_MAX) {
      return set_err(err, "No host-visible coherent memory type found");
    }
    VkMemoryAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = idx;
    if (dfn_.allocate_memory(device_, &alloc, nullptr, &out.mem) !=
        VK_SUCCESS) {
      return set_err(err, "vkAllocateMemory failed");
    }
    if (dfn_.bind_buffer_memory(device_, out.buf, out.mem, 0) != VK_SUCCESS) {
      return set_err(err, "vkBindBufferMemory failed");
    }
    return true;
  };

  Buffer buf_a{}, buf_b{}, buf_c{};
  VkDescriptorSetLayout dsl{VK_NULL_HANDLE};
  VkPipelineLayout pl{VK_NULL_HANDLE};
  VkShaderModule sm{VK_NULL_HANDLE};
  VkPipeline pipeline{VK_NULL_HANDLE};
  VkDescriptorPool pool{VK_NULL_HANDLE};
  VkCommandPool cmd_pool{VK_NULL_HANDLE};

  auto cleanup = [&]() {
    if (cmd_pool)
      dfn_.destroy_command_pool(device_, cmd_pool, nullptr);
    if (pool)
      dfn_.destroy_descriptor_pool(device_, pool, nullptr);
    if (pipeline)
      dfn_.destroy_pipeline(device_, pipeline, nullptr);
    if (sm)
      dfn_.destroy_shader_module(device_, sm, nullptr);
    if (pl)
      dfn_.destroy_pipeline_layout(device_, pl, nullptr);
    if (dsl)
      dfn_.destroy_descriptor_set_layout(device_, dsl, nullptr);
    destroy_buf(buf_a);
    destroy_buf(buf_b);
    destroy_buf(buf_c);
  };

  if (!create_buf(buf_a) || !create_buf(buf_b) || !create_buf(buf_c)) {
    cleanup();
    return false;
  }

  std::vector<float> h_a(count), h_b(count), h_c(count, 0.0f);
  for (uint32_t i = 0; i < count; ++i) {
    h_a[i] = static_cast<float>(i) * 0.25f;
    h_b[i] = static_cast<float>(count - i) * 0.5f;
  }

  auto upload = [&](Buffer &b, const void *src) -> bool {
    void *ptr = nullptr;
    if (dfn_.map_memory(device_, b.mem, 0, bytes, 0, &ptr) != VK_SUCCESS) {
      return set_err(err, "vkMapMemory upload failed");
    }
    std::memcpy(ptr, src, bytes);
    dfn_.unmap_memory(device_, b.mem);
    return true;
  };
  if (!upload(buf_a, h_a.data()) || !upload(buf_b, h_b.data())) {
    cleanup();
    return false;
  }

  VkDescriptorSetLayoutBinding bindings[3]{};
  for (uint32_t i = 0; i < 3; ++i) {
    bindings[i].binding = i;
    bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[i].descriptorCount = 1;
    bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo dsl_info{};
  dsl_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  dsl_info.bindingCount = 3;
  dsl_info.pBindings = bindings;
  if (dfn_.create_descriptor_set_layout(device_, &dsl_info, nullptr, &dsl) !=
      VK_SUCCESS) {
    cleanup();
    return set_err(err, "vkCreateDescriptorSetLayout failed");
  }

  VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t)};
  VkPipelineLayoutCreateInfo pl_info{};
  pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pl_info.setLayoutCount = 1;
  pl_info.pSetLayouts = &dsl;
  pl_info.pushConstantRangeCount = 1;
  pl_info.pPushConstantRanges = &pcr;
  if (dfn_.create_pipeline_layout(device_, &pl_info, nullptr, &pl) !=
      VK_SUCCESS) {
    cleanup();
    return set_err(err, "vkCreatePipelineLayout failed");
  }

  VkShaderModuleCreateInfo sm_info{};
  sm_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  sm_info.codeSize = sizeof(kVecAddSpv);
  sm_info.pCode = kVecAddSpv;
  if (dfn_.create_shader_module(device_, &sm_info, nullptr, &sm) !=
      VK_SUCCESS) {
    cleanup();
    return set_err(err, "vkCreateShaderModule failed");
  }

  VkComputePipelineCreateInfo cp_info{};
  cp_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  cp_info.layout = pl;
  cp_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cp_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cp_info.stage.module = sm;
  cp_info.stage.pName = "main";
  if (dfn_.create_compute_pipelines(device_, VK_NULL_HANDLE, 1, &cp_info,
                                    nullptr, &pipeline) != VK_SUCCESS) {
    cleanup();
    return set_err(err, "vkCreateComputePipelines failed");
  }

  VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
  VkDescriptorPoolCreateInfo dp_info{};
  dp_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dp_info.maxSets = 1;
  dp_info.poolSizeCount = 1;
  dp_info.pPoolSizes = &pool_size;
  if (dfn_.create_descriptor_pool(device_, &dp_info, nullptr, &pool) !=
      VK_SUCCESS) {
    cleanup();
    return set_err(err, "vkCreateDescriptorPool failed");
  }

  VkDescriptorSetAllocateInfo ds_alloc{};
  ds_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  ds_alloc.descriptorPool = pool;
  ds_alloc.descriptorSetCount = 1;
  ds_alloc.pSetLayouts = &dsl;
  VkDescriptorSet ds{VK_NULL_HANDLE};
  if (dfn_.allocate_descriptor_sets(device_, &ds_alloc, &ds) != VK_SUCCESS) {
    cleanup();
    return set_err(err, "vkAllocateDescriptorSets failed");
  }

  VkDescriptorBufferInfo dbis[3]{
      {buf_a.buf, 0, bytes},
      {buf_b.buf, 0, bytes},
      {buf_c.buf, 0, bytes},
  };
  VkWriteDescriptorSet writes[3]{};
  for (uint32_t i = 0; i < 3; ++i) {
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = ds;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &dbis[i];
  }
  dfn_.update_descriptor_sets(device_, 3, writes, 0, nullptr);

  VkCommandPoolCreateInfo cmdp_info{};
  cmdp_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  cmdp_info.queueFamilyIndex = compute_qf_;
  if (dfn_.create_command_pool(device_, &cmdp_info, nullptr, &cmd_pool) !=
      VK_SUCCESS) {
    cleanup();
    return set_err(err, "vkCreateCommandPool failed");
  }

  VkCommandBufferAllocateInfo cba{};
  cba.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cba.commandPool = cmd_pool;
  cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cba.commandBufferCount = 1;
  VkCommandBuffer cmd{VK_NULL_HANDLE};
  if (dfn_.allocate_command_buffers(device_, &cba, &cmd) != VK_SUCCESS) {
    cleanup();
    return set_err(err, "vkAllocateCommandBuffers failed");
  }

  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  if (dfn_.begin_command_buffer(cmd, &bi) != VK_SUCCESS) {
    cleanup();
    return set_err(err, "vkBeginCommandBuffer failed");
  }
  dfn_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
  dfn_.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1,
                                &ds, 0, nullptr);
  dfn_.cmd_push_constants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                          sizeof(count), &count);
  dfn_.cmd_dispatch(cmd, (count + 63) / 64, 1, 1);
  if (dfn_.end_command_buffer(cmd) != VK_SUCCESS) {
    cleanup();
    return set_err(err, "vkEndCommandBuffer failed");
  }

  VkSubmitInfo submit{};
  submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;
  if (dfn_.queue_submit(queue_, 1, &submit, VK_NULL_HANDLE) != VK_SUCCESS ||
      dfn_.queue_wait_idle(queue_) != VK_SUCCESS) {
    cleanup();
    return set_err(err, "Vulkan queue submit/wait failed");
  }

  void *ptr = nullptr;
  if (dfn_.map_memory(device_, buf_c.mem, 0, bytes, 0, &ptr) != VK_SUCCESS) {
    cleanup();
    return set_err(err, "vkMapMemory readback failed");
  }
  std::memcpy(h_c.data(), ptr, bytes);
  dfn_.unmap_memory(device_, buf_c.mem);

  float max_err = 0.0f;
  for (uint32_t i = 0; i < count; ++i) {
    max_err = std::max(max_err, std::fabs(h_c[i] - (h_a[i] + h_b[i])));
  }
  cleanup();

  if (out_max_abs_err != nullptr) {
    *out_max_abs_err = max_err;
  }
  if (max_err > 1e-5f) {
    return set_err(err, "FP32 vec_add error exceeded tolerance");
  }
  return true;
}

} // namespace phala::vk
