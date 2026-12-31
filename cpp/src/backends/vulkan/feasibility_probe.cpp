// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik
// M33 Vulkan FP32 compute feasibility gate (alloc + vec_add + CPU reference
// check).

#include <vulkan/vulkan.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check_vk(VkResult res, const char *what) {
  if (res != VK_SUCCESS) {
    throw std::runtime_error(std::string(what) +
                             " failed (VkResult=" + std::to_string(res) + ")");
  }
}

std::vector<uint32_t> load_spv(const std::string &path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    throw std::runtime_error("Cannot open SPIR-V file: " + path);
  }
  const std::streamsize size = in.tellg();
  if (size <= 0 || (size % 4) != 0) {
    throw std::runtime_error("Invalid SPIR-V size: " + path);
  }
  in.seekg(0, std::ios::beg);
  std::vector<uint32_t> words(static_cast<size_t>(size) / 4);
  in.read(reinterpret_cast<char *>(words.data()), size);
  return words;
}

uint32_t find_memory_type(VkPhysicalDevice phys, uint32_t type_bits,
                          VkMemoryPropertyFlags required) {
  VkPhysicalDeviceMemoryProperties props{};
  vkGetPhysicalDeviceMemoryProperties(phys, &props);
  for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
    if ((type_bits & (1u << i)) &&
        (props.memoryTypes[i].propertyFlags & required) == required) {
      return i;
    }
  }
  throw std::runtime_error("No suitable Vulkan memory type found.");
}

struct Buffer {
  VkBuffer buf{VK_NULL_HANDLE};
  VkDeviceMemory mem{VK_NULL_HANDLE};
};

Buffer create_buffer(VkDevice dev, VkPhysicalDevice phys, VkDeviceSize bytes) {
  Buffer out{};
  VkBufferCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.size = bytes;
  info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  check_vk(vkCreateBuffer(dev, &info, nullptr, &out.buf), "vkCreateBuffer");

  VkMemoryRequirements req{};
  vkGetBufferMemoryRequirements(dev, out.buf, &req);

  VkMemoryAllocateInfo alloc{};
  alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  alloc.allocationSize = req.size;
  alloc.memoryTypeIndex =
      find_memory_type(phys, req.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  check_vk(vkAllocateMemory(dev, &alloc, nullptr, &out.mem),
           "vkAllocateMemory");
  check_vk(vkBindBufferMemory(dev, out.buf, out.mem, 0), "vkBindBufferMemory");
  return out;
}

} // namespace

int main(int argc, char **argv) {
  const std::string spv_path = (argc > 1) ? argv[1] : "vec_add.spv";
  constexpr uint32_t kCount = 4096;
  constexpr VkDeviceSize kBytes = kCount * sizeof(float);

  try {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "phala-vulkan-probe";
    app.apiVersion = VK_API_VERSION_1_0;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    VkInstance instance{VK_NULL_HANDLE};
    check_vk(vkCreateInstance(&ici, nullptr, &instance), "vkCreateInstance");

    uint32_t dev_count = 0;
    check_vk(vkEnumeratePhysicalDevices(instance, &dev_count, nullptr),
             "vkEnumeratePhysicalDevices(count)");
    if (dev_count == 0) {
      vkDestroyInstance(instance, nullptr);
      std::cerr << "No Vulkan physical devices found.\n";
      return 1;
    }
    std::vector<VkPhysicalDevice> phys_devs(dev_count);
    check_vk(vkEnumeratePhysicalDevices(instance, &dev_count, phys_devs.data()),
             "vkEnumeratePhysicalDevices");
    VkPhysicalDevice phys = phys_devs[0];

    VkPhysicalDeviceProperties dev_props{};
    vkGetPhysicalDeviceProperties(phys, &dev_props);
    std::cout << "Device: " << dev_props.deviceName << "\n";

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs.data());
    uint32_t compute_qf = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; ++i) {
      if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
        compute_qf = i;
        break;
      }
    }
    if (compute_qf == UINT32_MAX) {
      throw std::runtime_error("No compute queue family available.");
    }

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = compute_qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;

    VkDevice device{VK_NULL_HANDLE};
    check_vk(vkCreateDevice(phys, &dci, nullptr, &device), "vkCreateDevice");

    VkQueue queue{VK_NULL_HANDLE};
    vkGetDeviceQueue(device, compute_qf, 0, &queue);

    // Prepare host inputs
    std::vector<float> h_a(kCount), h_b(kCount), h_c(kCount, 0.0f);
    for (uint32_t i = 0; i < kCount; ++i) {
      h_a[i] = static_cast<float>(i) * 0.25f;
      h_b[i] = static_cast<float>(kCount - i) * 0.5f;
    }

    Buffer buf_a = create_buffer(device, phys, kBytes);
    Buffer buf_b = create_buffer(device, phys, kBytes);
    Buffer buf_c = create_buffer(device, phys, kBytes);

    auto upload = [&](Buffer &b, const void *src) {
      void *ptr = nullptr;
      check_vk(vkMapMemory(device, b.mem, 0, kBytes, 0, &ptr), "vkMapMemory");
      std::memcpy(ptr, src, kBytes);
      vkUnmapMemory(device, b.mem);
    };
    upload(buf_a, h_a.data());
    upload(buf_b, h_b.data());

    // Descriptor set layout & pipeline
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
    VkDescriptorSetLayout dsl{VK_NULL_HANDLE};
    check_vk(vkCreateDescriptorSetLayout(device, &dsl_info, nullptr, &dsl),
             "vkCreateDescriptorSetLayout");

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(uint32_t);

    VkPipelineLayoutCreateInfo pl_info{};
    pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_info.setLayoutCount = 1;
    pl_info.pSetLayouts = &dsl;
    pl_info.pushConstantRangeCount = 1;
    pl_info.pPushConstantRanges = &pcr;
    VkPipelineLayout pl{VK_NULL_HANDLE};
    check_vk(vkCreatePipelineLayout(device, &pl_info, nullptr, &pl),
             "vkCreatePipelineLayout");

    auto spv = load_spv(spv_path);
    VkShaderModuleCreateInfo sm_info{};
    sm_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sm_info.codeSize = spv.size() * sizeof(uint32_t);
    sm_info.pCode = spv.data();
    VkShaderModule sm{VK_NULL_HANDLE};
    check_vk(vkCreateShaderModule(device, &sm_info, nullptr, &sm),
             "vkCreateShaderModule");

    VkComputePipelineCreateInfo cp_info{};
    cp_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp_info.layout = pl;
    cp_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_info.stage.module = sm;
    cp_info.stage.pName = "main";
    VkPipeline pipeline{VK_NULL_HANDLE};
    check_vk(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cp_info,
                                      nullptr, &pipeline),
             "vkCreateComputePipelines");

    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    VkDescriptorPoolCreateInfo dp_info{};
    dp_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_info.maxSets = 1;
    dp_info.poolSizeCount = 1;
    dp_info.pPoolSizes = &pool_size;
    VkDescriptorPool pool{VK_NULL_HANDLE};
    check_vk(vkCreateDescriptorPool(device, &dp_info, nullptr, &pool),
             "vkCreateDescriptorPool");

    VkDescriptorSetAllocateInfo ds_alloc{};
    ds_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ds_alloc.descriptorPool = pool;
    ds_alloc.descriptorSetCount = 1;
    ds_alloc.pSetLayouts = &dsl;
    VkDescriptorSet ds{VK_NULL_HANDLE};
    check_vk(vkAllocateDescriptorSets(device, &ds_alloc, &ds),
             "vkAllocateDescriptorSets");

    VkDescriptorBufferInfo dbis[3]{
        {buf_a.buf, 0, kBytes},
        {buf_b.buf, 0, kBytes},
        {buf_c.buf, 0, kBytes},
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
    vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);

    VkCommandPoolCreateInfo cmdp_info{};
    cmdp_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cmdp_info.queueFamilyIndex = compute_qf;
    VkCommandPool cmd_pool{VK_NULL_HANDLE};
    check_vk(vkCreateCommandPool(device, &cmdp_info, nullptr, &cmd_pool),
             "vkCreateCommandPool");

    VkCommandBufferAllocateInfo cba{};
    cba.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cba.commandPool = cmd_pool;
    cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cba.commandBufferCount = 1;
    VkCommandBuffer cmd{VK_NULL_HANDLE};
    check_vk(vkAllocateCommandBuffers(device, &cba, &cmd),
             "vkAllocateCommandBuffers");

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    check_vk(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds,
                            0, nullptr);
    uint32_t count = kCount;
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(count),
                       &count);
    vkCmdDispatch(cmd, (kCount + 63) / 64, 1, 1);
    check_vk(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");

    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    check_vk(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "vkQueueSubmit");
    check_vk(vkQueueWaitIdle(queue), "vkQueueWaitIdle");

    void *ptr = nullptr;
    check_vk(vkMapMemory(device, buf_c.mem, 0, kBytes, 0, &ptr), "vkMapMemory");
    std::memcpy(h_c.data(), ptr, kBytes);
    vkUnmapMemory(device, buf_c.mem);

    float max_err = 0.0f;
    for (uint32_t i = 0; i < kCount; ++i) {
      float ref = h_a[i] + h_b[i];
      max_err = std::max(max_err, std::fabs(h_c[i] - ref));
    }

    // Cleanup
    vkDestroyCommandPool(device, cmd_pool, nullptr);
    vkDestroyDescriptorPool(device, pool, nullptr);
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyShaderModule(device, sm, nullptr);
    vkDestroyPipelineLayout(device, pl, nullptr);
    vkDestroyDescriptorSetLayout(device, dsl, nullptr);
    for (Buffer *b : {&buf_a, &buf_b, &buf_c}) {
      vkDestroyBuffer(device, b->buf, nullptr);
      vkFreeMemory(device, b->mem, nullptr);
    }
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);

    std::cout << "FP32 vec_add max_abs_err = " << max_err << "\n";
    if (max_err > 1e-5f) {
      std::cerr << "FAIL: numerical error exceeded tolerance.\n";
      return 1;
    }
    std::cout << "PASS: Vulkan FP32 allocation and compute verified.\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Vulkan probe error: " << e.what() << "\n";
    return 1;
  }
}
