// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <dlfcn.h>
#include <string>

namespace phala::vk {

struct VulkanLibrary {
  void *handle{nullptr};
  PFN_vkGetInstanceProcAddr get_instance_proc_addr{nullptr};
  PFN_vkCreateInstance create_instance{nullptr};
  PFN_vkDestroyInstance destroy_instance{nullptr};
  PFN_vkEnumeratePhysicalDevices enumerate_physical_devices{nullptr};
  PFN_vkGetPhysicalDeviceProperties get_physical_device_properties{nullptr};
  PFN_vkGetPhysicalDeviceQueueFamilyProperties get_queue_family_properties{
      nullptr};
  PFN_vkGetPhysicalDeviceMemoryProperties get_memory_properties{nullptr};
  PFN_vkCreateDevice create_device{nullptr};
  PFN_vkGetDeviceProcAddr get_device_proc_addr{nullptr};

  ~VulkanLibrary() {
    if (handle != nullptr) {
      dlclose(handle);
      handle = nullptr;
    }
  }

  VulkanLibrary() = default;
  VulkanLibrary(const VulkanLibrary &) = delete;
  VulkanLibrary &operator=(const VulkanLibrary &) = delete;

  bool load(std::string *err = nullptr) {
    if (handle != nullptr) {
      return true;
    }
    handle = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
      if (err) {
        const char *msg = dlerror();
        *err = msg ? msg : "dlopen(libvulkan.so.1) failed";
      }
      return false;
    }
    get_instance_proc_addr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        dlsym(handle, "vkGetInstanceProcAddr"));
    if (get_instance_proc_addr == nullptr) {
      if (err)
        *err = "Missing symbol vkGetInstanceProcAddr in libvulkan.so.1";
      dlclose(handle);
      handle = nullptr;
      return false;
    }
    create_instance = reinterpret_cast<PFN_vkCreateInstance>(
        get_instance_proc_addr(nullptr, "vkCreateInstance"));
    if (create_instance == nullptr) {
      if (err)
        *err = "Failed to resolve vkCreateInstance";
      dlclose(handle);
      handle = nullptr;
      return false;
    }
    return true;
  }

  bool load_instance_fns(VkInstance instance, std::string *err = nullptr) {
    auto load_fn = [&](const char *name, auto &out) -> bool {
      out = reinterpret_cast<std::remove_reference_t<decltype(out)>>(
          get_instance_proc_addr(instance, name));
      if (out == nullptr) {
        if (err)
          *err = std::string("Missing Vulkan instance fn: ") + name;
        return false;
      }
      return true;
    };
    return load_fn("vkDestroyInstance", destroy_instance) &&
           load_fn("vkEnumeratePhysicalDevices", enumerate_physical_devices) &&
           load_fn("vkGetPhysicalDeviceProperties",
                   get_physical_device_properties) &&
           load_fn("vkGetPhysicalDeviceQueueFamilyProperties",
                   get_queue_family_properties) &&
           load_fn("vkGetPhysicalDeviceMemoryProperties",
                   get_memory_properties) &&
           load_fn("vkCreateDevice", create_device) &&
           load_fn("vkGetDeviceProcAddr", get_device_proc_addr);
  }
};

struct DeviceFns {
  PFN_vkDestroyDevice destroy_device{nullptr};
  PFN_vkGetDeviceQueue get_device_queue{nullptr};
  PFN_vkCreateBuffer create_buffer{nullptr};
  PFN_vkDestroyBuffer destroy_buffer{nullptr};
  PFN_vkGetBufferMemoryRequirements get_buffer_memory_requirements{nullptr};
  PFN_vkAllocateMemory allocate_memory{nullptr};
  PFN_vkFreeMemory free_memory{nullptr};
  PFN_vkBindBufferMemory bind_buffer_memory{nullptr};
  PFN_vkMapMemory map_memory{nullptr};
  PFN_vkUnmapMemory unmap_memory{nullptr};
  PFN_vkCreateDescriptorSetLayout create_descriptor_set_layout{nullptr};
  PFN_vkDestroyDescriptorSetLayout destroy_descriptor_set_layout{nullptr};
  PFN_vkCreatePipelineLayout create_pipeline_layout{nullptr};
  PFN_vkDestroyPipelineLayout destroy_pipeline_layout{nullptr};
  PFN_vkCreateShaderModule create_shader_module{nullptr};
  PFN_vkDestroyShaderModule destroy_shader_module{nullptr};
  PFN_vkCreateComputePipelines create_compute_pipelines{nullptr};
  PFN_vkDestroyPipeline destroy_pipeline{nullptr};
  PFN_vkCreateDescriptorPool create_descriptor_pool{nullptr};
  PFN_vkDestroyDescriptorPool destroy_descriptor_pool{nullptr};
  PFN_vkAllocateDescriptorSets allocate_descriptor_sets{nullptr};
  PFN_vkUpdateDescriptorSets update_descriptor_sets{nullptr};
  PFN_vkCreateCommandPool create_command_pool{nullptr};
  PFN_vkDestroyCommandPool destroy_command_pool{nullptr};
  PFN_vkAllocateCommandBuffers allocate_command_buffers{nullptr};
  PFN_vkBeginCommandBuffer begin_command_buffer{nullptr};
  PFN_vkEndCommandBuffer end_command_buffer{nullptr};
  PFN_vkCmdBindPipeline cmd_bind_pipeline{nullptr};
  PFN_vkCmdBindDescriptorSets cmd_bind_descriptor_sets{nullptr};
  PFN_vkCmdPushConstants cmd_push_constants{nullptr};
  PFN_vkCmdDispatch cmd_dispatch{nullptr};
  PFN_vkQueueSubmit queue_submit{nullptr};
  PFN_vkQueueWaitIdle queue_wait_idle{nullptr};

  bool load(PFN_vkGetDeviceProcAddr gda, VkDevice dev,
            std::string *err = nullptr) {
    auto load_fn = [&](const char *name, auto &out) -> bool {
      out = reinterpret_cast<std::remove_reference_t<decltype(out)>>(
          gda(dev, name));
      if (out == nullptr) {
        if (err)
          *err = std::string("Missing Vulkan device fn: ") + name;
        return false;
      }
      return true;
    };
    return load_fn("vkDestroyDevice", destroy_device) &&
           load_fn("vkGetDeviceQueue", get_device_queue) &&
           load_fn("vkCreateBuffer", create_buffer) &&
           load_fn("vkDestroyBuffer", destroy_buffer) &&
           load_fn("vkGetBufferMemoryRequirements",
                   get_buffer_memory_requirements) &&
           load_fn("vkAllocateMemory", allocate_memory) &&
           load_fn("vkFreeMemory", free_memory) &&
           load_fn("vkBindBufferMemory", bind_buffer_memory) &&
           load_fn("vkMapMemory", map_memory) &&
           load_fn("vkUnmapMemory", unmap_memory) &&
           load_fn("vkCreateDescriptorSetLayout",
                   create_descriptor_set_layout) &&
           load_fn("vkDestroyDescriptorSetLayout",
                   destroy_descriptor_set_layout) &&
           load_fn("vkCreatePipelineLayout", create_pipeline_layout) &&
           load_fn("vkDestroyPipelineLayout", destroy_pipeline_layout) &&
           load_fn("vkCreateShaderModule", create_shader_module) &&
           load_fn("vkDestroyShaderModule", destroy_shader_module) &&
           load_fn("vkCreateComputePipelines", create_compute_pipelines) &&
           load_fn("vkDestroyPipeline", destroy_pipeline) &&
           load_fn("vkCreateDescriptorPool", create_descriptor_pool) &&
           load_fn("vkDestroyDescriptorPool", destroy_descriptor_pool) &&
           load_fn("vkAllocateDescriptorSets", allocate_descriptor_sets) &&
           load_fn("vkUpdateDescriptorSets", update_descriptor_sets) &&
           load_fn("vkCreateCommandPool", create_command_pool) &&
           load_fn("vkDestroyCommandPool", destroy_command_pool) &&
           load_fn("vkAllocateCommandBuffers", allocate_command_buffers) &&
           load_fn("vkBeginCommandBuffer", begin_command_buffer) &&
           load_fn("vkEndCommandBuffer", end_command_buffer) &&
           load_fn("vkCmdBindPipeline", cmd_bind_pipeline) &&
           load_fn("vkCmdBindDescriptorSets", cmd_bind_descriptor_sets) &&
           load_fn("vkCmdPushConstants", cmd_push_constants) &&
           load_fn("vkCmdDispatch", cmd_dispatch) &&
           load_fn("vkQueueSubmit", queue_submit) &&
           load_fn("vkQueueWaitIdle", queue_wait_idle);
  }
};

} // namespace phala::vk
