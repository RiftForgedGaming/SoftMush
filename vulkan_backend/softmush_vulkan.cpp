#define SOFTMUSH_VULKAN_EXPORTS
#include "softmush_vulkan.h"
#include "shaders_spv.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

enum ShaderId : uint32_t {
    SHADER_GEMM = 0,
    SHADER_SOFTMAX,
    SHADER_NORM,
    SHADER_ACTIVATIONS,
    SHADER_COUNT
};

struct PipelineSlot {
    VkShaderModule        shader_module = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout    = VK_NULL_HANDLE;
    VkPipelineLayout      pipe_layout   = VK_NULL_HANDLE;
    VkPipeline            pipeline      = VK_NULL_HANDLE;
    uint32_t              binding_count = 0;
    uint32_t              push_size     = 0;
};

struct VkBuf {
    VkBuffer       buffer       = VK_NULL_HANDLE;
    VkDeviceMemory memory       = VK_NULL_HANDLE;
    VkDeviceSize   size         = 0;
    bool           host_visible = false;
};

/* Push-constant layouts (must match GLSL shaders byte-for-byte) */
struct GemmPush {
    uint32_t M, K, N, trans_a, trans_b, off_a, off_b, off_c;
    float    alpha, beta;
};

struct SoftmaxPush {
    uint32_t rows, cols, mode, _pad;
};

struct NormPush {
    uint32_t rows, cols, mode, has_weight, has_bias;
    float    eps;
};

struct ActPush {
    uint32_t n, op_family, kind;
    float    param;
};

static inline uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

static inline VkDeviceSize align4(VkDeviceSize n) {
    if (n == 0) {
        return 4;
    }
    return (n + 3u) & ~static_cast<VkDeviceSize>(3u);
}

/* Create a Vulkan 1.1 instance with optional portability enumeration (macOS MoltenVK). */
static VkResult create_vk_instance(VkInstance* out_instance) {
    uint32_t ext_count = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> avail_exts(ext_count);
    if (ext_count > 0) {
        vkEnumerateInstanceExtensionProperties(nullptr, &ext_count, avail_exts.data());
    }

    std::vector<const char*> enabled_exts;
    VkInstanceCreateFlags flags = 0;

#ifdef VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME
    for (const auto& ep : avail_exts) {
        if (std::strcmp(ep.extensionName, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) == 0) {
            enabled_exts.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
            flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
            break;
        }
    }
#endif

    VkApplicationInfo app_info{};
    app_info.sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName   = "SoftMush";
    app_info.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app_info.pEngineName        = "SoftMushVulkan";
    app_info.engineVersion      = VK_MAKE_VERSION(1, 0, 0);
    app_info.apiVersion         = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ci{};
    ci.sType                   = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.flags                   = flags;
    ci.pApplicationInfo        = &app_info;
    ci.enabledExtensionCount   = static_cast<uint32_t>(enabled_exts.size());
    ci.ppEnabledExtensionNames = enabled_exts.empty() ? nullptr : enabled_exts.data();

    return vkCreateInstance(&ci, nullptr, out_instance);
}

static void fill_device_info(
    VkPhysicalDevice phys_dev,
    int32_t device_index,
    int32_t device_count,
    SmVkDeviceInfo* out_info
) {
    VkPhysicalDeviceSubgroupProperties subgroup_props{};
    subgroup_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;

    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &subgroup_props;
    vkGetPhysicalDeviceProperties2(phys_dev, &props2);

    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(phys_dev, &mem_props);

    uint64_t vram = 0;
    for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i) {
        if ((mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
            vram += static_cast<uint64_t>(mem_props.memoryHeaps[i].size);
        }
    }

    out_info->device_index  = device_index;
    out_info->device_count  = device_count;
    out_info->api_version   = props2.properties.apiVersion;
    out_info->vendor_id     = props2.properties.vendorID;
    out_info->device_id     = props2.properties.deviceID;
    out_info->vram_bytes    = vram;
    out_info->subgroup_size = subgroup_props.subgroupSize;

    const size_t name_len = std::min(
        std::strlen(props2.properties.deviceName),
        sizeof(out_info->name) - 1
    );
    std::memcpy(out_info->name, props2.properties.deviceName, name_len);
    out_info->name[name_len] = '\0';
}

struct VulkanContext {
    bool                 initialized       = false;
    int32_t              device_index      = -1;
    VkInstance           instance          = VK_NULL_HANDLE;
    VkPhysicalDevice     physical_device   = VK_NULL_HANDLE;
    VkDevice             device            = VK_NULL_HANDLE;
    uint32_t             compute_qfam      = 0;
    VkQueue              compute_queue     = VK_NULL_HANDLE;
    VkCommandPool        cmd_pool          = VK_NULL_HANDLE;
    VkCommandBuffer      cmd_buf           = VK_NULL_HANDLE;
    VkFence              fence             = VK_NULL_HANDLE;
    VkPipelineCache      pipe_cache        = VK_NULL_HANDLE;
    VkDescriptorPool     desc_pool         = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props{};
    PipelineSlot         pipelines[SHADER_COUNT]{};
    VkBuf                dummy_buf{};

    int32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags required) const {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if (((type_bits & (1u << i)) != 0u) &&
                ((mem_props.memoryTypes[i].propertyFlags & required) == required)) {
                return static_cast<int32_t>(i);
            }
        }
        return -1;
    }

    bool create_buffer(
        VkDeviceSize size_bytes,
        VkBufferUsageFlags usage,
        bool prefer_host_visible,
        VkBuf* out_buf
    ) {
        *out_buf = VkBuf{};
        const VkDeviceSize alloc_size = align4(size_bytes);

        VkBufferCreateInfo bci{};
        bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size        = alloc_size;
        bci.usage       = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        if (vkCreateBuffer(device, &bci, nullptr, &out_buf->buffer) != VK_SUCCESS) {
            return false;
        }

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, out_buf->buffer, &req);

        int32_t mem_idx = -1;
        bool is_host = false;

        if (prefer_host_visible) {
            mem_idx = find_memory_type(
                req.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            );
            is_host = (mem_idx >= 0);
        } else {
            /* Prefer unified/ReBAR DEVICE_LOCAL + HOST_VISIBLE if available, else pure DEVICE_LOCAL. */
            mem_idx = find_memory_type(
                req.memoryTypeBits,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            );
            if (mem_idx >= 0) {
                is_host = true;
            } else {
                mem_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                if (mem_idx < 0) {
                    mem_idx = find_memory_type(
                        req.memoryTypeBits,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                    );
                    is_host = (mem_idx >= 0);
                }
            }
        }

        if (mem_idx < 0) {
            vkDestroyBuffer(device, out_buf->buffer, nullptr);
            out_buf->buffer = VK_NULL_HANDLE;
            return false;
        }

        VkMemoryAllocateInfo mai{};
        mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize  = req.size;
        mai.memoryTypeIndex = static_cast<uint32_t>(mem_idx);

        if (vkAllocateMemory(device, &mai, nullptr, &out_buf->memory) != VK_SUCCESS) {
            vkDestroyBuffer(device, out_buf->buffer, nullptr);
            out_buf->buffer = VK_NULL_HANDLE;
            return false;
        }

        if (vkBindBufferMemory(device, out_buf->buffer, out_buf->memory, 0) != VK_SUCCESS) {
            vkFreeMemory(device, out_buf->memory, nullptr);
            vkDestroyBuffer(device, out_buf->buffer, nullptr);
            *out_buf = VkBuf{};
            return false;
        }

        out_buf->size         = alloc_size;
        out_buf->host_visible = is_host;
        return true;
    }

    void destroy_buffer(VkBuf* buf) {
        if (buf->buffer != VK_NULL_HANDLE) {
            vkDestroyBuffer(device, buf->buffer, nullptr);
            buf->buffer = VK_NULL_HANDLE;
        }
        if (buf->memory != VK_NULL_HANDLE) {
            vkFreeMemory(device, buf->memory, nullptr);
            buf->memory = VK_NULL_HANDLE;
        }
        buf->size = 0;
        buf->host_visible = false;
    }

    bool create_storage_buffer(VkDeviceSize size_bytes, VkBuf* out_buf) {
        return create_buffer(
            size_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            false,
            out_buf
        );
    }

    bool begin_cmd() {
        if (vkResetCommandBuffer(cmd_buf, 0) != VK_SUCCESS) {
            return false;
        }
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        return vkBeginCommandBuffer(cmd_buf, &bi) == VK_SUCCESS;
    }

    bool end_and_submit() {
        if (vkEndCommandBuffer(cmd_buf) != VK_SUCCESS) {
            return false;
        }
        if (vkResetFences(device, 1, &fence) != VK_SUCCESS) {
            return false;
        }
        VkSubmitInfo si{};
        si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers    = &cmd_buf;
        if (vkQueueSubmit(compute_queue, 1, &si, fence) != VK_SUCCESS) {
            return false;
        }
        return vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
    }

    bool upload(const void* src, VkDeviceSize bytes, VkBuf& dst) {
        if (bytes == 0) {
            return true;
        }
        const VkDeviceSize padded = align4(bytes);
        if (dst.host_visible) {
            void* mapped = nullptr;
            if (vkMapMemory(device, dst.memory, 0, padded, 0, &mapped) != VK_SUCCESS) {
                return false;
            }
            std::memcpy(mapped, src, static_cast<size_t>(bytes));
            if (padded > bytes) {
                std::memset(static_cast<uint8_t*>(mapped) + bytes, 0, static_cast<size_t>(padded - bytes));
            }
            vkUnmapMemory(device, dst.memory);
            return true;
        }

        VkBuf staging{};
        if (!create_buffer(padded, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, &staging)) {
            return false;
        }
        void* mapped = nullptr;
        if (vkMapMemory(device, staging.memory, 0, padded, 0, &mapped) != VK_SUCCESS) {
            destroy_buffer(&staging);
            return false;
        }
        std::memcpy(mapped, src, static_cast<size_t>(bytes));
        if (padded > bytes) {
            std::memset(static_cast<uint8_t*>(mapped) + bytes, 0, static_cast<size_t>(padded - bytes));
        }
        vkUnmapMemory(device, staging.memory);

        bool ok = begin_cmd();
        if (ok) {
            VkBufferCopy copy{};
            copy.srcOffset = 0;
            copy.dstOffset = 0;
            copy.size      = padded;
            vkCmdCopyBuffer(cmd_buf, staging.buffer, dst.buffer, 1, &copy);
            ok = end_and_submit();
        }
        destroy_buffer(&staging);
        return ok;
    }

    bool download(const VkBuf& src, void* dst, VkDeviceSize bytes) {
        if (bytes == 0) {
            return true;
        }
        const VkDeviceSize padded = align4(bytes);
        if (src.host_visible) {
            void* mapped = nullptr;
            if (vkMapMemory(device, src.memory, 0, padded, 0, &mapped) != VK_SUCCESS) {
                return false;
            }
            std::memcpy(dst, mapped, static_cast<size_t>(bytes));
            vkUnmapMemory(device, src.memory);
            return true;
        }

        VkBuf staging{};
        if (!create_buffer(padded, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &staging)) {
            return false;
        }
        bool ok = begin_cmd();
        if (ok) {
            VkBufferCopy copy{};
            copy.srcOffset = 0;
            copy.dstOffset = 0;
            copy.size      = padded;
            vkCmdCopyBuffer(cmd_buf, src.buffer, staging.buffer, 1, &copy);
            ok = end_and_submit();
        }
        if (ok) {
            void* mapped = nullptr;
            if (vkMapMemory(device, staging.memory, 0, padded, 0, &mapped) == VK_SUCCESS) {
                std::memcpy(dst, mapped, static_cast<size_t>(bytes));
                vkUnmapMemory(device, staging.memory);
            } else {
                ok = false;
            }
        }
        destroy_buffer(&staging);
        return ok;
    }

    VkDescriptorSet alloc_and_bind(ShaderId sid, const VkBuf* const* bufs, uint32_t count) {
        const PipelineSlot& slot = pipelines[sid];
        VkDescriptorSetAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool     = desc_pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts        = &slot.set_layout;

        VkDescriptorSet ds = VK_NULL_HANDLE;
        if (vkAllocateDescriptorSets(device, &ai, &ds) != VK_SUCCESS) {
            return VK_NULL_HANDLE;
        }

        std::vector<VkDescriptorBufferInfo> infos(count);
        std::vector<VkWriteDescriptorSet> writes(count);
        for (uint32_t i = 0; i < count; ++i) {
            const VkBuf* b = (bufs[i] != nullptr) ? bufs[i] : &dummy_buf;
            infos[i].buffer = b->buffer;
            infos[i].offset = 0;
            infos[i].range  = VK_WHOLE_SIZE;

            writes[i]                 = VkWriteDescriptorSet{};
            writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet          = ds;
            writes[i].dstBinding      = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo     = &infos[i];
        }
        vkUpdateDescriptorSets(device, count, writes.data(), 0, nullptr);
        return ds;
    }

    void cmd_compute_barrier() {
        VkMemoryBarrier mb{};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(
            cmd_buf,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            0,
            1, &mb,
            0, nullptr,
            0, nullptr
        );
    }

    void cmd_dispatch(
        ShaderId sid,
        VkDescriptorSet ds,
        const void* push_data,
        uint32_t push_size,
        uint32_t gx,
        uint32_t gy,
        uint32_t gz
    ) {
        const PipelineSlot& slot = pipelines[sid];
        vkCmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, slot.pipeline);
        vkCmdBindDescriptorSets(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, slot.pipe_layout, 0, 1, &ds, 0, nullptr);
        if (push_data != nullptr && push_size > 0) {
            vkCmdPushConstants(cmd_buf, slot.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push_data);
        }
        vkCmdDispatch(cmd_buf, gx, gy, gz);
    }

    bool build_pipeline(
        ShaderId sid,
        const uint32_t* spv_words,
        size_t spv_word_count,
        uint32_t binding_count,
        uint32_t push_size
    ) {
        PipelineSlot& slot = pipelines[sid];
        slot.binding_count = binding_count;
        slot.push_size     = push_size;

        VkShaderModuleCreateInfo smci{};
        smci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = spv_word_count * sizeof(uint32_t);
        smci.pCode    = spv_words;
        if (vkCreateShaderModule(device, &smci, nullptr, &slot.shader_module) != VK_SUCCESS) {
            return false;
        }

        std::vector<VkDescriptorSetLayoutBinding> bindings(binding_count);
        for (uint32_t i = 0; i < binding_count; ++i) {
            bindings[i]                 = VkDescriptorSetLayoutBinding{};
            bindings[i].binding         = i;
            bindings[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
        }

        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = binding_count;
        dslci.pBindings    = bindings.data();
        if (vkCreateDescriptorSetLayout(device, &dslci, nullptr, &slot.set_layout) != VK_SUCCESS) {
            return false;
        }

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset     = 0;
        pcr.size       = push_size;

        VkPipelineLayoutCreateInfo plci{};
        plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount         = 1;
        plci.pSetLayouts            = &slot.set_layout;
        plci.pushConstantRangeCount = (push_size > 0) ? 1u : 0u;
        plci.pPushConstantRanges    = (push_size > 0) ? &pcr : nullptr;
        if (vkCreatePipelineLayout(device, &plci, nullptr, &slot.pipe_layout) != VK_SUCCESS) {
            return false;
        }

        VkComputePipelineCreateInfo cpci{};
        cpci.sType        = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = slot.shader_module;
        cpci.stage.pName  = "main";
        cpci.layout       = slot.pipe_layout;

        return vkCreateComputePipelines(device, pipe_cache, 1, &cpci, nullptr, &slot.pipeline) == VK_SUCCESS;
    }

    void teardown() {
        if (device != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device);
            destroy_buffer(&dummy_buf);

            for (uint32_t i = 0; i < SHADER_COUNT; ++i) {
                if (pipelines[i].pipeline != VK_NULL_HANDLE) {
                    vkDestroyPipeline(device, pipelines[i].pipeline, nullptr);
                }
                if (pipelines[i].pipe_layout != VK_NULL_HANDLE) {
                    vkDestroyPipelineLayout(device, pipelines[i].pipe_layout, nullptr);
                }
                if (pipelines[i].set_layout != VK_NULL_HANDLE) {
                    vkDestroyDescriptorSetLayout(device, pipelines[i].set_layout, nullptr);
                }
                if (pipelines[i].shader_module != VK_NULL_HANDLE) {
                    vkDestroyShaderModule(device, pipelines[i].shader_module, nullptr);
                }
                pipelines[i] = PipelineSlot{};
            }

            if (desc_pool != VK_NULL_HANDLE) {
                vkDestroyDescriptorPool(device, desc_pool, nullptr);
                desc_pool = VK_NULL_HANDLE;
            }
            if (pipe_cache != VK_NULL_HANDLE) {
                vkDestroyPipelineCache(device, pipe_cache, nullptr);
                pipe_cache = VK_NULL_HANDLE;
            }
            if (fence != VK_NULL_HANDLE) {
                vkDestroyFence(device, fence, nullptr);
                fence = VK_NULL_HANDLE;
            }
            if (cmd_pool != VK_NULL_HANDLE) {
                vkDestroyCommandPool(device, cmd_pool, nullptr);
                cmd_pool = VK_NULL_HANDLE;
                cmd_buf  = VK_NULL_HANDLE;
            }
            vkDestroyDevice(device, nullptr);
            device = VK_NULL_HANDLE;
        }
        if (instance != VK_NULL_HANDLE) {
            vkDestroyInstance(instance, nullptr);
            instance = VK_NULL_HANDLE;
        }
        physical_device = VK_NULL_HANDLE;
        compute_queue   = VK_NULL_HANDLE;
        compute_qfam    = 0;
        device_index    = -1;
        initialized     = false;
    }

    int32_t init(int32_t req_device_index) {
        if (initialized && device_index == req_device_index) {
            return SM_VK_OK;
        }
        teardown();

        if (create_vk_instance(&instance) != VK_SUCCESS) {
            return SM_VK_ERR_NO_DEVICE;
        }

        uint32_t dev_count = 0;
        if (vkEnumeratePhysicalDevices(instance, &dev_count, nullptr) != VK_SUCCESS || dev_count == 0) {
            teardown();
            return SM_VK_ERR_NO_DEVICE;
        }
        if (req_device_index < 0 || static_cast<uint32_t>(req_device_index) >= dev_count) {
            teardown();
            return SM_VK_ERR_INVALID_ARG;
        }

        std::vector<VkPhysicalDevice> devs(dev_count);
        if (vkEnumeratePhysicalDevices(instance, &dev_count, devs.data()) != VK_SUCCESS) {
            teardown();
            return SM_VK_ERR_RUNTIME;
        }
        physical_device = devs[static_cast<size_t>(req_device_index)];
        vkGetPhysicalDeviceMemoryProperties(physical_device, &mem_props);

        /* Select compute queue family (prefer dedicated compute-only queue). */
        uint32_t qf_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &qf_count, nullptr);
        std::vector<VkQueueFamilyProperties> qf_props(qf_count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &qf_count, qf_props.data());

        int32_t best_qf = -1;
        for (uint32_t i = 0; i < qf_count; ++i) {
            const VkQueueFlags f = qf_props[i].queueFlags;
            if ((f & VK_QUEUE_COMPUTE_BIT) != 0) {
                if ((f & VK_QUEUE_GRAPHICS_BIT) == 0) {
                    best_qf = static_cast<int32_t>(i);
                    break;
                }
                if (best_qf < 0) {
                    best_qf = static_cast<int32_t>(i);
                }
            }
        }
        if (best_qf < 0) {
            teardown();
            return SM_VK_ERR_NO_DEVICE;
        }
        compute_qfam = static_cast<uint32_t>(best_qf);

        /* Enable VK_KHR_portability_subset if exposed (required by MoltenVK). */
        uint32_t dev_ext_count = 0;
        vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &dev_ext_count, nullptr);
        std::vector<VkExtensionProperties> dev_exts(dev_ext_count);
        if (dev_ext_count > 0) {
            vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &dev_ext_count, dev_exts.data());
        }
        std::vector<const char*> enabled_dev_exts;
        for (const auto& ep : dev_exts) {
            if (std::strcmp(ep.extensionName, "VK_KHR_portability_subset") == 0) {
                enabled_dev_exts.push_back("VK_KHR_portability_subset");
                break;
            }
        }

        const float queue_prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = compute_qfam;
        qci.queueCount       = 1;
        qci.pQueuePriorities = &queue_prio;

        VkDeviceCreateInfo dci{};
        dci.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount    = 1;
        dci.pQueueCreateInfos       = &qci;
        dci.enabledExtensionCount   = static_cast<uint32_t>(enabled_dev_exts.size());
        dci.ppEnabledExtensionNames = enabled_dev_exts.empty() ? nullptr : enabled_dev_exts.data();

        if (vkCreateDevice(physical_device, &dci, nullptr, &device) != VK_SUCCESS) {
            teardown();
            return SM_VK_ERR_RUNTIME;
        }
        vkGetDeviceQueue(device, compute_qfam, 0, &compute_queue);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = compute_qfam;
        if (vkCreateCommandPool(device, &cpci, nullptr, &cmd_pool) != VK_SUCCESS) {
            teardown();
            return SM_VK_ERR_RUNTIME;
        }

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool        = cmd_pool;
        cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(device, &cbai, &cmd_buf) != VK_SUCCESS) {
            teardown();
            return SM_VK_ERR_RUNTIME;
        }

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence(device, &fci, nullptr, &fence) != VK_SUCCESS) {
            teardown();
            return SM_VK_ERR_RUNTIME;
        }

        VkPipelineCacheCreateInfo pcci{};
        pcci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        if (vkCreatePipelineCache(device, &pcci, nullptr, &pipe_cache) != VK_SUCCESS) {
            teardown();
            return SM_VK_ERR_RUNTIME;
        }

        VkDescriptorPoolSize pool_size{};
        pool_size.type            = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pool_size.descriptorCount = 128;

        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets       = 32;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes    = &pool_size;
        if (vkCreateDescriptorPool(device, &dpci, nullptr, &desc_pool) != VK_SUCCESS) {
            teardown();
            return SM_VK_ERR_RUNTIME;
        }

        if (!create_storage_buffer(4, &dummy_buf)) {
            teardown();
            return SM_VK_ERR_RUNTIME;
        }

        /* Build all 4 embedded SPIR-V compute pipelines (zero runtime compilation). */
        const bool ok =
            build_pipeline(SHADER_GEMM, SPV_GEMM, SPV_GEMM_WORDS, 3, sizeof(GemmPush)) &&
            build_pipeline(SHADER_SOFTMAX, SPV_SOFTMAX, SPV_SOFTMAX_WORDS, 2, sizeof(SoftmaxPush)) &&
            build_pipeline(SHADER_NORM, SPV_NORM, SPV_NORM_WORDS, 4, sizeof(NormPush)) &&
            build_pipeline(SHADER_ACTIVATIONS, SPV_ACTIVATIONS, SPV_ACTIVATIONS_WORDS, 3, sizeof(ActPush));

        if (!ok) {
            teardown();
            return SM_VK_ERR_RUNTIME;
        }

        device_index = req_device_index;
        initialized  = true;
        return SM_VK_OK;
    }

    int32_t ensure_init() {
        if (initialized) {
            return SM_VK_OK;
        }
        return init(0);
    }
};

static std::mutex    g_vk_mutex;
static VulkanContext g_vk_ctx;

} /* anonymous namespace */

/* ------------------------------------------------------------------ Public C ABI */

extern "C" {

SM_VK_API int32_t sm_vk_device_info(int32_t device_index, SmVkDeviceInfo* out_info) {
    if (out_info == nullptr) {
        return SM_VK_ERR_INVALID_ARG;
    }
    std::memset(out_info, 0, sizeof(SmVkDeviceInfo));

    std::lock_guard<std::mutex> lock(g_vk_mutex);

    VkInstance inst = g_vk_ctx.instance;
    bool temp_inst  = false;
    if (inst == VK_NULL_HANDLE) {
        if (create_vk_instance(&inst) != VK_SUCCESS) {
            return SM_VK_ERR_NO_DEVICE;
        }
        temp_inst = true;
    }

    uint32_t count = 0;
    VkResult res = vkEnumeratePhysicalDevices(inst, &count, nullptr);
    if (res != VK_SUCCESS || count == 0) {
        if (temp_inst) {
            vkDestroyInstance(inst, nullptr);
        }
        return SM_VK_ERR_NO_DEVICE;
    }

    if (device_index < 0 || static_cast<uint32_t>(device_index) >= count) {
        if (temp_inst) {
            vkDestroyInstance(inst, nullptr);
        }
        return SM_VK_ERR_INVALID_ARG;
    }

    std::vector<VkPhysicalDevice> devs(count);
    res = vkEnumeratePhysicalDevices(inst, &count, devs.data());
    if (res != VK_SUCCESS) {
        if (temp_inst) {
            vkDestroyInstance(inst, nullptr);
        }
        return SM_VK_ERR_RUNTIME;
    }

    fill_device_info(devs[static_cast<size_t>(device_index)], device_index, static_cast<int32_t>(count), out_info);

    if (temp_inst) {
        vkDestroyInstance(inst, nullptr);
    }
    return SM_VK_OK;
}

SM_VK_API int32_t sm_vk_init(int32_t device_index) {
    std::lock_guard<std::mutex> lock(g_vk_mutex);
    return g_vk_ctx.init(device_index);
}

SM_VK_API void sm_vk_shutdown(void) {
    std::lock_guard<std::mutex> lock(g_vk_mutex);
    g_vk_ctx.teardown();
}

SM_VK_API int32_t sm_vk_gemm_f32(
    const float* a,
    const float* b,
    float* c,
    int32_t m,
    int32_t k,
    int32_t n,
    int32_t trans_a,
    int32_t trans_b,
    float alpha,
    float beta
) {
    if (a == nullptr || b == nullptr || c == nullptr || m <= 0 || k <= 0 || n <= 0) {
        return SM_VK_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lock(g_vk_mutex);
    int32_t rc = g_vk_ctx.ensure_init();
    if (rc != SM_VK_OK) {
        return rc;
    }

    const VkDeviceSize a_bytes = static_cast<VkDeviceSize>(m) * static_cast<VkDeviceSize>(k) * sizeof(float);
    const VkDeviceSize b_bytes = static_cast<VkDeviceSize>(k) * static_cast<VkDeviceSize>(n) * sizeof(float);
    const VkDeviceSize c_bytes = static_cast<VkDeviceSize>(m) * static_cast<VkDeviceSize>(n) * sizeof(float);

    VkBuf d_a{}, d_b{}, d_c{};
    bool ok = g_vk_ctx.create_storage_buffer(a_bytes, &d_a) &&
              g_vk_ctx.create_storage_buffer(b_bytes, &d_b) &&
              g_vk_ctx.create_storage_buffer(c_bytes, &d_c);
    if (ok) {
        ok = g_vk_ctx.upload(a, a_bytes, d_a) && g_vk_ctx.upload(b, b_bytes, d_b);
        if (ok && beta != 0.0f) {
            ok = g_vk_ctx.upload(c, c_bytes, d_c);
        }
    }

    if (ok) {
        vkResetDescriptorPool(g_vk_ctx.device, g_vk_ctx.desc_pool, 0);
        const VkBuf* bufs[3] = { &d_a, &d_b, &d_c };
        VkDescriptorSet ds = g_vk_ctx.alloc_and_bind(SHADER_GEMM, bufs, 3);
        ok = (ds != VK_NULL_HANDLE) && g_vk_ctx.begin_cmd();
        if (ok) {
            GemmPush pc{};
            pc.M       = static_cast<uint32_t>(m);
            pc.K       = static_cast<uint32_t>(k);
            pc.N       = static_cast<uint32_t>(n);
            pc.trans_a = (trans_a != 0) ? 1u : 0u;
            pc.trans_b = (trans_b != 0) ? 1u : 0u;
            pc.off_a   = 0u;
            pc.off_b   = 0u;
            pc.off_c   = 0u;
            pc.alpha   = alpha;
            pc.beta    = beta;
            g_vk_ctx.cmd_dispatch(
                SHADER_GEMM, ds, &pc, sizeof(pc),
                div_ceil_u32(static_cast<uint32_t>(n), 16u),
                div_ceil_u32(static_cast<uint32_t>(m), 16u),
                1u
            );
            ok = g_vk_ctx.end_and_submit();
        }
    }

    if (ok) {
        ok = g_vk_ctx.download(d_c, c, c_bytes);
    }

    g_vk_ctx.destroy_buffer(&d_c);
    g_vk_ctx.destroy_buffer(&d_b);
    g_vk_ctx.destroy_buffer(&d_a);
    return ok ? SM_VK_OK : SM_VK_ERR_RUNTIME;
}

static int32_t run_softmax_common(const float* x, float* out, int32_t rows, int32_t cols, uint32_t mode) {
    if (x == nullptr || out == nullptr || rows <= 0 || cols <= 0) {
        return SM_VK_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lock(g_vk_mutex);
    int32_t rc = g_vk_ctx.ensure_init();
    if (rc != SM_VK_OK) {
        return rc;
    }

    const VkDeviceSize bytes = static_cast<VkDeviceSize>(rows) * static_cast<VkDeviceSize>(cols) * sizeof(float);
    VkBuf d_x{}, d_y{};
    bool ok = g_vk_ctx.create_storage_buffer(bytes, &d_x) &&
              g_vk_ctx.create_storage_buffer(bytes, &d_y) &&
              g_vk_ctx.upload(x, bytes, d_x);

    if (ok) {
        vkResetDescriptorPool(g_vk_ctx.device, g_vk_ctx.desc_pool, 0);
        const VkBuf* bufs[2] = { &d_x, &d_y };
        VkDescriptorSet ds = g_vk_ctx.alloc_and_bind(SHADER_SOFTMAX, bufs, 2);
        ok = (ds != VK_NULL_HANDLE) && g_vk_ctx.begin_cmd();
        if (ok) {
            SoftmaxPush pc{ static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), mode, 0u };
            g_vk_ctx.cmd_dispatch(SHADER_SOFTMAX, ds, &pc, sizeof(pc), static_cast<uint32_t>(rows), 1u, 1u);
            ok = g_vk_ctx.end_and_submit();
        }
    }

    if (ok) {
        ok = g_vk_ctx.download(d_y, out, bytes);
    }

    g_vk_ctx.destroy_buffer(&d_y);
    g_vk_ctx.destroy_buffer(&d_x);
    return ok ? SM_VK_OK : SM_VK_ERR_RUNTIME;
}

SM_VK_API int32_t sm_vk_softmax_f32(const float* x, float* out, int32_t rows, int32_t cols) {
    return run_softmax_common(x, out, rows, cols, 0u);
}

SM_VK_API int32_t sm_vk_log_softmax_f32(const float* x, float* out, int32_t rows, int32_t cols) {
    return run_softmax_common(x, out, rows, cols, 1u);
}

static int32_t run_norm_common(
    const float* x,
    const float* w,
    const float* b,
    float* out,
    int32_t rows,
    int32_t d,
    float eps,
    uint32_t mode
) {
    if (x == nullptr || out == nullptr || rows <= 0 || d <= 0) {
        return SM_VK_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lock(g_vk_mutex);
    int32_t rc = g_vk_ctx.ensure_init();
    if (rc != SM_VK_OK) {
        return rc;
    }

    const VkDeviceSize x_bytes = static_cast<VkDeviceSize>(rows) * static_cast<VkDeviceSize>(d) * sizeof(float);
    const VkDeviceSize d_bytes = static_cast<VkDeviceSize>(d) * sizeof(float);

    VkBuf d_x{}, d_w{}, d_b{}, d_y{};
    bool ok = g_vk_ctx.create_storage_buffer(x_bytes, &d_x) &&
              g_vk_ctx.create_storage_buffer(x_bytes, &d_y) &&
              g_vk_ctx.upload(x, x_bytes, d_x);

    if (ok && w != nullptr) {
        ok = g_vk_ctx.create_storage_buffer(d_bytes, &d_w) && g_vk_ctx.upload(w, d_bytes, d_w);
    }
    if (ok && b != nullptr && mode == 0u) {
        ok = g_vk_ctx.create_storage_buffer(d_bytes, &d_b) && g_vk_ctx.upload(b, d_bytes, d_b);
    }

    if (ok) {
        vkResetDescriptorPool(g_vk_ctx.device, g_vk_ctx.desc_pool, 0);
        const VkBuf* bufs[4] = {
            &d_x,
            (w != nullptr) ? &d_w : nullptr,
            (b != nullptr && mode == 0u) ? &d_b : nullptr,
            &d_y
        };
        VkDescriptorSet ds = g_vk_ctx.alloc_and_bind(SHADER_NORM, bufs, 4);
        ok = (ds != VK_NULL_HANDLE) && g_vk_ctx.begin_cmd();
        if (ok) {
            NormPush pc{};
            pc.rows       = static_cast<uint32_t>(rows);
            pc.cols       = static_cast<uint32_t>(d);
            pc.mode       = mode;
            pc.has_weight = (w != nullptr) ? 1u : 0u;
            pc.has_bias   = (b != nullptr && mode == 0u) ? 1u : 0u;
            pc.eps        = eps;
            g_vk_ctx.cmd_dispatch(SHADER_NORM, ds, &pc, sizeof(pc), static_cast<uint32_t>(rows), 1u, 1u);
            ok = g_vk_ctx.end_and_submit();
        }
    }

    if (ok) {
        ok = g_vk_ctx.download(d_y, out, x_bytes);
    }

    g_vk_ctx.destroy_buffer(&d_y);
    g_vk_ctx.destroy_buffer(&d_b);
    g_vk_ctx.destroy_buffer(&d_w);
    g_vk_ctx.destroy_buffer(&d_x);
    return ok ? SM_VK_OK : SM_VK_ERR_RUNTIME;
}

SM_VK_API int32_t sm_vk_layernorm_f32(
    const float* x,
    const float* w,
    const float* b,
    float* out,
    int32_t rows,
    int32_t d,
    float eps
) {
    return run_norm_common(x, w, b, out, rows, d, eps, 0u);
}

SM_VK_API int32_t sm_vk_rmsnorm_f32(
    const float* x,
    const float* w,
    float* out,
    int32_t rows,
    int32_t d,
    float eps
) {
    return run_norm_common(x, w, nullptr, out, rows, d, eps, 1u);
}

static int32_t run_elem_common(
    const float* a,
    const float* b,
    float* out,
    int32_t n,
    uint32_t op_family,
    uint32_t kind,
    float param
) {
    if (a == nullptr || out == nullptr || n <= 0) {
        return SM_VK_ERR_INVALID_ARG;
    }
    if (op_family == 1u && b == nullptr) {
        return SM_VK_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lock(g_vk_mutex);
    int32_t rc = g_vk_ctx.ensure_init();
    if (rc != SM_VK_OK) {
        return rc;
    }

    const VkDeviceSize bytes = static_cast<VkDeviceSize>(n) * sizeof(float);
    VkBuf d_a{}, d_b{}, d_out{};
    bool ok = g_vk_ctx.create_storage_buffer(bytes, &d_a) &&
              g_vk_ctx.create_storage_buffer(bytes, &d_out) &&
              g_vk_ctx.upload(a, bytes, d_a);
    if (ok && op_family == 1u) {
        ok = g_vk_ctx.create_storage_buffer(bytes, &d_b) && g_vk_ctx.upload(b, bytes, d_b);
    }

    if (ok) {
        vkResetDescriptorPool(g_vk_ctx.device, g_vk_ctx.desc_pool, 0);
        const VkBuf* bufs[3] = { &d_a, (op_family == 1u) ? &d_b : nullptr, &d_out };
        VkDescriptorSet ds = g_vk_ctx.alloc_and_bind(SHADER_ACTIVATIONS, bufs, 3);
        ok = (ds != VK_NULL_HANDLE) && g_vk_ctx.begin_cmd();
        if (ok) {
            ActPush pc{ static_cast<uint32_t>(n), op_family, kind, param };
            g_vk_ctx.cmd_dispatch(
                SHADER_ACTIVATIONS, ds, &pc, sizeof(pc),
                div_ceil_u32(static_cast<uint32_t>(n), 256u), 1u, 1u
            );
            ok = g_vk_ctx.end_and_submit();
        }
    }

    if (ok) {
        ok = g_vk_ctx.download(d_out, out, bytes);
    }

    g_vk_ctx.destroy_buffer(&d_out);
    g_vk_ctx.destroy_buffer(&d_b);
    g_vk_ctx.destroy_buffer(&d_a);
    return ok ? SM_VK_OK : SM_VK_ERR_RUNTIME;
}

SM_VK_API int32_t sm_vk_activation_f32(const float* x, float* out, int32_t n, int32_t kind) {
    if (kind < SM_VK_ACT_RELU || kind > SM_VK_ACT_TANH) {
        return SM_VK_ERR_INVALID_ARG;
    }
    return run_elem_common(x, nullptr, out, n, 0u, static_cast<uint32_t>(kind), 0.0f);
}

SM_VK_API int32_t sm_vk_binary_op_f32(const float* a, const float* b, float* out, int32_t n, int32_t kind) {
    if (kind < SM_VK_BIN_ADD || kind > SM_VK_BIN_DIV) {
        return SM_VK_ERR_INVALID_ARG;
    }
    return run_elem_common(a, b, out, n, 1u, static_cast<uint32_t>(kind), 0.0f);
}

SM_VK_API int32_t sm_vk_fp8_quant_dequant_f32(const float* x, float* out, int32_t n, float scale) {
    return run_elem_common(x, nullptr, out, n, 2u, 0u, scale);
}

} /* extern "C" */
