//go:build linux && cgo && lightllama_vulkan

package gpu

// Vulkan host binding (linux, cgo, -tags lightllama_vulkan).
//
// No Vulkan/shaderc headers or link-time deps: libvulkan.so.1 and
// libshaderc_shared.so are dlopen'ed, minimal Vulkan ABI structs are
// declared below (layouts per the Vulkan spec), and the embedded
// GLSL is compiled to SPIR-V at runtime by shaderc. Without a loader,
// an ICD/device with a compute queue, or shaderc, probe reports
// unavailable with the reason and Select falls back to CPU. This
// compiles and probes honestly on a GPU-less VM (loader present, no
// device); actual kernel execution is UNTESTED until run on Vulkan
// hardware (see docs/gpu-design.md validation gates).

/*
#cgo LDFLAGS: -ldl
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>

typedef int32_t VkResult;
typedef void *VkInstance, *VkPhysicalDevice, *VkDevice, *VkQueue;
typedef void *VkCommandBuffer;
typedef uint64_t VkBuffer, VkDeviceMemory, VkDescriptorSetLayout;
typedef uint64_t VkPipelineLayout, VkShaderModule, VkPipeline;
typedef uint64_t VkDescriptorPool, VkDescriptorSet, VkCommandPool, VkFence;

typedef struct { int32_t sType; const void *pNext; const char *pApplicationName;
  uint32_t applicationVersion; const char *pEngineName; uint32_t engineVersion;
  uint32_t apiVersion; } VkApplicationInfo;
typedef struct { int32_t sType; const void *pNext; uint32_t flags;
  const VkApplicationInfo *pApplicationInfo; uint32_t enabledLayerCount;
  const char *const *ppEnabledLayerNames; uint32_t enabledExtensionCount;
  const char *const *ppEnabledExtensionNames; } VkInstanceCreateInfo;
typedef struct { uint32_t queueFlags, queueCount, timestampValidBits;
  struct { uint32_t width, height, depth; } minImageTransferGranularity;
} VkQueueFamilyProperties;
typedef struct { int32_t sType; const void *pNext; uint32_t flags;
  uint32_t queueFamilyIndex, queueCount; const float *pQueuePriorities;
} VkDeviceQueueCreateInfo;
typedef struct { int32_t sType; const void *pNext; uint32_t flags;
  uint32_t queueCreateInfoCount; const VkDeviceQueueCreateInfo *pQueueCreateInfos;
  uint32_t enabledLayerCount; const char *const *ppEnabledLayerNames;
  uint32_t enabledExtensionCount; const char *const *ppEnabledExtensionNames;
  const void *pEnabledFeatures; } VkDeviceCreateInfo;
typedef struct { uint64_t size, alignment; uint32_t memoryTypeBits; }
  VkMemoryRequirements;
typedef struct { uint32_t propertyFlags, heapIndex; } VkMemoryType;
typedef struct { uint64_t size; uint32_t flags; } VkMemoryHeap;
typedef struct { uint32_t memoryTypeCount; VkMemoryType memoryTypes[32];
  uint32_t memoryHeapCount; VkMemoryHeap memoryHeaps[16];
} VkPhysicalDeviceMemoryProperties;
typedef struct { int32_t sType; const void *pNext; uint32_t flags;
  uint64_t size; uint32_t usage, sharingMode, queueFamilyIndexCount;
  const uint32_t *pQueueFamilyIndices; } VkBufferCreateInfo;
typedef struct { int32_t sType; const void *pNext; uint64_t allocationSize;
  uint32_t memoryTypeIndex; } VkMemoryAllocateInfo;
typedef struct { uint32_t binding, descriptorType, descriptorCount, stageFlags;
  const void *pImmutableSamplers; } VkDescriptorSetLayoutBinding;
typedef struct { int32_t sType; const void *pNext; uint32_t flags;
  uint32_t bindingCount; const VkDescriptorSetLayoutBinding *pBindings;
} VkDescriptorSetLayoutCreateInfo;
typedef struct { uint32_t stageFlags, offset, size; } VkPushConstantRange;
typedef struct { int32_t sType; const void *pNext; uint32_t flags;
  uint32_t setLayoutCount; const VkDescriptorSetLayout *pSetLayouts;
  uint32_t pushConstantRangeCount; const VkPushConstantRange *pPushConstantRanges;
} VkPipelineLayoutCreateInfo;
typedef struct { int32_t sType; const void *pNext; uint32_t flags;
  size_t codeSize; const uint32_t *pCode; } VkShaderModuleCreateInfo;
typedef struct { int32_t sType; const void *pNext; uint32_t flags;
  uint32_t stage; VkShaderModule module; const char *pName;
  const void *pSpecializationInfo; } VkPipelineShaderStageCreateInfo;
typedef struct { int32_t sType; const void *pNext; uint32_t flags;
  VkPipelineShaderStageCreateInfo stage; VkPipelineLayout layout;
  VkPipeline basePipelineHandle; int32_t basePipelineIndex;
} VkComputePipelineCreateInfo;
typedef struct { uint32_t type, descriptorCount; } VkDescriptorPoolSize;
typedef struct { int32_t sType; const void *pNext; uint32_t flags;
  uint32_t maxSets, poolSizeCount; const VkDescriptorPoolSize *pPoolSizes;
} VkDescriptorPoolCreateInfo;
typedef struct { int32_t sType; const void *pNext; VkDescriptorPool descriptorPool;
  uint32_t descriptorSetCount; const VkDescriptorSetLayout *pSetLayouts;
} VkDescriptorSetAllocateInfo;
typedef struct { VkBuffer buffer; uint64_t offset, range; } VkDescriptorBufferInfo;
typedef struct { int32_t sType; const void *pNext; VkDescriptorSet dstSet;
  uint32_t dstBinding, dstArrayElement, descriptorCount, descriptorType;
  const void *pImageInfo; const VkDescriptorBufferInfo *pBufferInfo;
  const void *pTexelBufferView; } VkWriteDescriptorSet;
typedef struct { int32_t sType; const void *pNext; uint32_t flags;
  uint32_t queueFamilyIndex; } VkCommandPoolCreateInfo;
typedef struct { int32_t sType; const void *pNext; VkCommandPool commandPool;
  uint32_t level, commandBufferCount; } VkCommandBufferAllocateInfo;
typedef struct { int32_t sType; const void *pNext; uint32_t flags;
  const void *pInheritanceInfo; } VkCommandBufferBeginInfo;
typedef struct { int32_t sType; const void *pNext; uint32_t waitSemaphoreCount;
  const void *pWaitSemaphores; const uint32_t *pWaitDstStageMask;
  uint32_t commandBufferCount; const VkCommandBuffer *pCommandBuffers;
  uint32_t signalSemaphoreCount; const void *pSignalSemaphores; } VkSubmitInfo;
typedef struct { int32_t sType; const void *pNext; uint32_t flags; }
  VkFenceCreateInfo;

enum {
  ST_APPLICATION_INFO = 0, ST_INSTANCE_CREATE = 1, ST_DEVICE_QUEUE_CREATE = 2,
  ST_DEVICE_CREATE = 3, ST_SUBMIT = 4, ST_MEMORY_ALLOCATE = 5,
  ST_FENCE_CREATE = 8, ST_BUFFER_CREATE = 12, ST_SHADER_MODULE_CREATE = 16,
  ST_PIPELINE_SHADER_STAGE_CREATE = 18, ST_COMPUTE_PIPELINE_CREATE = 29,
  ST_PIPELINE_LAYOUT_CREATE = 30, ST_DESCRIPTOR_SET_LAYOUT_CREATE = 32,
  ST_DESCRIPTOR_POOL_CREATE = 33, ST_DESCRIPTOR_SET_ALLOCATE = 34,
  ST_WRITE_DESCRIPTOR_SET = 35, ST_COMMAND_POOL_CREATE = 39,
  ST_COMMAND_BUFFER_ALLOCATE = 40, ST_COMMAND_BUFFER_BEGIN = 42,
  VK_QUEUE_COMPUTE = 0x2, VK_BUFFER_USAGE_STORAGE = 0x20,
  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7, VK_SHADER_STAGE_COMPUTE = 0x20,
  VK_MEMORY_HOST_VISIBLE = 0x2, VK_MEMORY_HOST_COHERENT = 0x4,
  VK_PIPELINE_BIND_POINT_COMPUTE = 1
};

static void *ll_libvk, *ll_libshaderc;
static char ll_vk_load_err[256];
static void *p_vkCreateInstance, *p_vkDestroyInstance,
  *p_vkEnumeratePhysicalDevices, *p_vkGetPhysicalDeviceQueueFamilyProperties,
  *p_vkGetPhysicalDeviceMemoryProperties, *p_vkCreateDevice,
  *p_vkDestroyDevice, *p_vkGetDeviceQueue, *p_vkCreateBuffer,
  *p_vkDestroyBuffer, *p_vkGetBufferMemoryRequirements, *p_vkAllocateMemory,
  *p_vkFreeMemory, *p_vkBindBufferMemory, *p_vkMapMemory, *p_vkUnmapMemory,
  *p_vkCreateDescriptorSetLayout, *p_vkDestroyDescriptorSetLayout,
  *p_vkCreatePipelineLayout, *p_vkDestroyPipelineLayout,
  *p_vkCreateShaderModule, *p_vkDestroyShaderModule,
  *p_vkCreateComputePipelines, *p_vkDestroyPipeline,
  *p_vkCreateDescriptorPool, *p_vkDestroyDescriptorPool,
  *p_vkResetDescriptorPool, *p_vkAllocateDescriptorSets,
  *p_vkUpdateDescriptorSets, *p_vkCreateCommandPool, *p_vkDestroyCommandPool,
  *p_vkAllocateCommandBuffers, *p_vkFreeCommandBuffers,
  *p_vkBeginCommandBuffer, *p_vkEndCommandBuffer, *p_vkCmdBindPipeline,
  *p_vkCmdBindDescriptorSets, *p_vkCmdPushConstants, *p_vkCmdDispatch,
  *p_vkCreateFence, *p_vkDestroyFence, *p_vkQueueSubmit, *p_vkWaitForFences,
  *p_vkDeviceWaitIdle;
static void *p_shaderc_compiler_initialize, *p_shaderc_compiler_release,
  *p_shaderc_compile_options_initialize, *p_shaderc_compile_options_release,
  *p_shaderc_compile_options_set_target_env, *p_shaderc_compile_into_spv,
  *p_shaderc_result_get_compilation_status, *p_shaderc_result_get_length,
  *p_shaderc_result_get_bytes, *p_shaderc_result_get_error_message,
  *p_shaderc_result_release;

static void ll_vk_set_err(char *err, int cap, const char *msg) {
    if (err && cap > 0) snprintf(err, cap, "%s", msg);
}

static void ll_vk_load_once(void) {
    ll_libvk = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!ll_libvk) ll_libvk = dlopen("libvulkan.so", RTLD_NOW | RTLD_GLOBAL);
    if (!ll_libvk) {
        snprintf(ll_vk_load_err, sizeof ll_vk_load_err,
                 "libvulkan.so.1 not found (no Vulkan loader installed)");
        return;
    }
    const char *sc_names[] = {"libshaderc_shared.so", "libshaderc_shared.so.1", NULL};
    for (int i = 0; sc_names[i] && !ll_libshaderc; i++)
        ll_libshaderc = dlopen(sc_names[i], RTLD_NOW | RTLD_GLOBAL);
    if (!ll_libshaderc) {
        snprintf(ll_vk_load_err, sizeof ll_vk_load_err,
                 "libshaderc_shared not found (install shaderc; GLSL is "
                 "compiled to SPIR-V at runtime)");
        return;
    }
#define LL_VK_RESOLVE(name) do { p_##name = dlsym(ll_libvk, #name); \
    if (!p_##name) { snprintf(ll_vk_load_err, sizeof ll_vk_load_err, \
        "missing symbol " #name); return; } } while (0)
    LL_VK_RESOLVE(vkCreateInstance); LL_VK_RESOLVE(vkDestroyInstance);
    LL_VK_RESOLVE(vkEnumeratePhysicalDevices);
    LL_VK_RESOLVE(vkGetPhysicalDeviceQueueFamilyProperties);
    LL_VK_RESOLVE(vkGetPhysicalDeviceMemoryProperties);
    LL_VK_RESOLVE(vkCreateDevice); LL_VK_RESOLVE(vkDestroyDevice);
    LL_VK_RESOLVE(vkGetDeviceQueue); LL_VK_RESOLVE(vkCreateBuffer);
    LL_VK_RESOLVE(vkDestroyBuffer); LL_VK_RESOLVE(vkGetBufferMemoryRequirements);
    LL_VK_RESOLVE(vkAllocateMemory); LL_VK_RESOLVE(vkFreeMemory);
    LL_VK_RESOLVE(vkBindBufferMemory); LL_VK_RESOLVE(vkMapMemory);
    LL_VK_RESOLVE(vkUnmapMemory); LL_VK_RESOLVE(vkCreateDescriptorSetLayout);
    LL_VK_RESOLVE(vkDestroyDescriptorSetLayout);
    LL_VK_RESOLVE(vkCreatePipelineLayout); LL_VK_RESOLVE(vkDestroyPipelineLayout);
    LL_VK_RESOLVE(vkCreateShaderModule); LL_VK_RESOLVE(vkDestroyShaderModule);
    LL_VK_RESOLVE(vkCreateComputePipelines); LL_VK_RESOLVE(vkDestroyPipeline);
    LL_VK_RESOLVE(vkCreateDescriptorPool); LL_VK_RESOLVE(vkDestroyDescriptorPool);
    LL_VK_RESOLVE(vkResetDescriptorPool); LL_VK_RESOLVE(vkAllocateDescriptorSets);
    LL_VK_RESOLVE(vkUpdateDescriptorSets); LL_VK_RESOLVE(vkCreateCommandPool);
    LL_VK_RESOLVE(vkDestroyCommandPool); LL_VK_RESOLVE(vkAllocateCommandBuffers);
    LL_VK_RESOLVE(vkFreeCommandBuffers); LL_VK_RESOLVE(vkBeginCommandBuffer);
    LL_VK_RESOLVE(vkEndCommandBuffer); LL_VK_RESOLVE(vkCmdBindPipeline);
    LL_VK_RESOLVE(vkCmdBindDescriptorSets); LL_VK_RESOLVE(vkCmdPushConstants);
    LL_VK_RESOLVE(vkCmdDispatch); LL_VK_RESOLVE(vkCreateFence);
    LL_VK_RESOLVE(vkDestroyFence); LL_VK_RESOLVE(vkQueueSubmit);
    LL_VK_RESOLVE(vkWaitForFences); LL_VK_RESOLVE(vkDeviceWaitIdle);
#undef LL_VK_RESOLVE
#define LL_SC_RESOLVE(name) do { p_##name = dlsym(ll_libshaderc, #name); \
    if (!p_##name) { snprintf(ll_vk_load_err, sizeof ll_vk_load_err, \
        "missing symbol " #name); return; } } while (0)
    LL_SC_RESOLVE(shaderc_compiler_initialize);
    LL_SC_RESOLVE(shaderc_compiler_release);
    LL_SC_RESOLVE(shaderc_compile_options_initialize);
    LL_SC_RESOLVE(shaderc_compile_options_release);
    LL_SC_RESOLVE(shaderc_compile_options_set_target_env);
    LL_SC_RESOLVE(shaderc_compile_into_spv);
    LL_SC_RESOLVE(shaderc_result_get_compilation_status);
    LL_SC_RESOLVE(shaderc_result_get_length);
    LL_SC_RESOLVE(shaderc_result_get_bytes);
    LL_SC_RESOLVE(shaderc_result_get_error_message);
    LL_SC_RESOLVE(shaderc_result_release);
#undef LL_SC_RESOLVE
}

static int ll_vk_loaded(char *err, int cap) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, ll_vk_load_once);
    if (ll_vk_load_err[0]) { ll_vk_set_err(err, cap, ll_vk_load_err); return 0; }
    return 1;
}

#define LL_VK(name, ...) ((VkResult (*)())p_##name)(__VA_ARGS__)
#define LL_VKV(name, ...) ((void (*)())p_##name)(__VA_ARGS__)

static int ll_vk_check(VkResult r, const char *what, char *err, int cap) {
    if (r == 0) return 1;
    if (err && cap > 0) snprintf(err, cap, "%s failed: VkResult %d", what, r);
    return 0;
}

// Finds a physical device with a compute queue. Instance stays alive
// in *instance_out on success (caller destroys or keeps).
static int ll_vk_find_device(VkInstance *instance_out, VkPhysicalDevice *phys_out,
                             uint32_t *queue_family_out, char *err, int cap) {
    VkApplicationInfo app = {ST_APPLICATION_INFO, NULL, "lightllama", 1,
                             "lightllama", 1, (1u << 22)}; // Vulkan 1.0
    VkInstanceCreateInfo ici = {ST_INSTANCE_CREATE, NULL, 0, &app, 0, NULL, 0, NULL};
    VkInstance inst = NULL;
    if (!ll_vk_check(LL_VK(vkCreateInstance, &ici, NULL, &inst),
                     "vkCreateInstance", err, cap)) return 0;
    uint32_t count = 0;
    LL_VK(vkEnumeratePhysicalDevices, inst, &count, NULL);
    if (count == 0) {
        ll_vk_set_err(err, cap, "Vulkan loader present but no physical devices (no ICD/GPU)");
        LL_VKV(vkDestroyInstance, inst, NULL);
        return 0;
    }
    VkPhysicalDevice *devs = malloc(count * sizeof *devs);
    LL_VK(vkEnumeratePhysicalDevices, inst, &count, devs);
    for (uint32_t d = 0; d < count; d++) {
        uint32_t qcount = 0;
        LL_VKV(vkGetPhysicalDeviceQueueFamilyProperties, devs[d], &qcount, NULL);
        VkQueueFamilyProperties *props = malloc(qcount * sizeof *props);
        LL_VKV(vkGetPhysicalDeviceQueueFamilyProperties, devs[d], &qcount, props);
        for (uint32_t q = 0; q < qcount; q++) {
            if (props[q].queueFlags & VK_QUEUE_COMPUTE) {
                *instance_out = inst; *phys_out = devs[d]; *queue_family_out = q;
                free(props); free(devs);
                return 1;
            }
        }
        free(props);
    }
    free(devs);
    ll_vk_set_err(err, cap, "no Vulkan device with a compute queue");
    LL_VKV(vkDestroyInstance, inst, NULL);
    return 0;
}

static int ll_vulkan_probe(char *detail, int detail_cap, char *err, int cap) {
    if (!ll_vk_loaded(err, cap)) return 0;
    VkInstance inst; VkPhysicalDevice phys; uint32_t qf;
    if (!ll_vk_find_device(&inst, &phys, &qf, err, cap)) return 0;
    if (detail && detail_cap > 0)
        snprintf(detail, detail_cap,
                 "Vulkan compute device present (loader+shaderc; execution untested until hardware run)");
    LL_VKV(vkDestroyInstance, inst, NULL);
    return 1;
}

typedef struct {
    VkInstance instance; VkPhysicalDevice phys; VkDevice device; VkQueue queue;
    uint32_t queue_family;
    VkPhysicalDeviceMemoryProperties mem_props;
    VkDescriptorSetLayout set_layout; VkPipelineLayout pipe_layout;
    VkShaderModule shader; VkPipeline pipeline;
    VkDescriptorPool desc_pool; VkCommandPool cmd_pool;
} ll_vk_handle;

static void ll_vulkan_destroy(void *vh);

static void *ll_vulkan_create(const char *glsl, char *err, int cap) {
    if (!ll_vk_loaded(err, cap)) return NULL;
    ll_vk_handle *h = calloc(1, sizeof *h);
    if (!h) { ll_vk_set_err(err, cap, "out of memory"); return NULL; }
    if (!ll_vk_find_device(&h->instance, &h->phys, &h->queue_family, err, cap)) {
        free(h); return NULL;
    }
    LL_VKV(vkGetPhysicalDeviceMemoryProperties, h->phys, &h->mem_props);
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {ST_DEVICE_QUEUE_CREATE, NULL, 0,
                                   h->queue_family, 1, &prio};
    VkDeviceCreateInfo dci = {ST_DEVICE_CREATE, NULL, 0, 1, &qci,
                              0, NULL, 0, NULL, NULL};
    if (!ll_vk_check(LL_VK(vkCreateDevice, h->phys, &dci, NULL, &h->device),
                     "vkCreateDevice", err, cap)) goto fail;
    LL_VKV(vkGetDeviceQueue, h->device, h->queue_family, 0, &h->queue);

    // GLSL -> SPIR-V via shaderc (compute kind = 2, Vulkan 1.0 target).
    {
        void *compiler = ((void *(*)(void))p_shaderc_compiler_initialize)();
        void *options = ((void *(*)(void))p_shaderc_compile_options_initialize)();
        ((void (*)(void *, int, uint32_t))p_shaderc_compile_options_set_target_env)(
            options, 0, (1u << 22));
        void *result = ((void *(*)(void *, const char *, size_t, int,
                                   const char *, const char *, void *))
                        p_shaderc_compile_into_spv)(
            compiler, glsl, strlen(glsl), 2, "kernels.comp", "main", options);
        int status = ((int (*)(void *))p_shaderc_result_get_compilation_status)(result);
        if (status != 0) {
            const char *msg = ((const char *(*)(void *))
                               p_shaderc_result_get_error_message)(result);
            if (err && cap > 0)
                snprintf(err, cap, "shaderc GLSL compile failed: %.400s",
                         msg ? msg : "unknown");
            ((void (*)(void *))p_shaderc_result_release)(result);
            ((void (*)(void *))p_shaderc_compile_options_release)(options);
            ((void (*)(void *))p_shaderc_compiler_release)(compiler);
            goto fail;
        }
        size_t spirv_len = ((size_t (*)(void *))p_shaderc_result_get_length)(result);
        const char *spirv = ((const char *(*)(void *))p_shaderc_result_get_bytes)(result);
        VkShaderModuleCreateInfo smci = {ST_SHADER_MODULE_CREATE, NULL, 0,
                                         spirv_len, (const uint32_t *)spirv};
        VkResult r = LL_VK(vkCreateShaderModule, h->device, &smci, NULL, &h->shader);
        ((void (*)(void *))p_shaderc_result_release)(result);
        ((void (*)(void *))p_shaderc_compile_options_release)(options);
        ((void (*)(void *))p_shaderc_compiler_release)(compiler);
        if (!ll_vk_check(r, "vkCreateShaderModule", err, cap)) goto fail;
    }

    VkDescriptorSetLayoutBinding bindings[3];
    for (int i = 0; i < 3; i++) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE;
        bindings[i].pImmutableSamplers = NULL;
    }
    VkDescriptorSetLayoutCreateInfo dslci = {
        ST_DESCRIPTOR_SET_LAYOUT_CREATE, NULL, 0, 3, bindings};
    if (!ll_vk_check(LL_VK(vkCreateDescriptorSetLayout, h->device, &dslci, NULL,
                           &h->set_layout),
                     "vkCreateDescriptorSetLayout", err, cap)) goto fail;
    VkPushConstantRange push = {VK_SHADER_STAGE_COMPUTE, 0, 48};
    VkPipelineLayoutCreateInfo plci = {ST_PIPELINE_LAYOUT_CREATE, NULL, 0, 1,
                                       &h->set_layout, 1, &push};
    if (!ll_vk_check(LL_VK(vkCreatePipelineLayout, h->device, &plci, NULL,
                           &h->pipe_layout),
                     "vkCreatePipelineLayout", err, cap)) goto fail;
    VkComputePipelineCreateInfo cpci;
    memset(&cpci, 0, sizeof cpci);
    cpci.sType = ST_COMPUTE_PIPELINE_CREATE;
    cpci.stage.sType = ST_PIPELINE_SHADER_STAGE_CREATE;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE;
    cpci.stage.module = h->shader;
    cpci.stage.pName = "main";
    cpci.layout = h->pipe_layout;
    if (!ll_vk_check(LL_VK(vkCreateComputePipelines, h->device, (uint64_t)0, 1, &cpci, NULL,
                           &h->pipeline),
                     "vkCreateComputePipelines", err, cap)) goto fail;
    VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    VkDescriptorPoolCreateInfo dpci = {ST_DESCRIPTOR_POOL_CREATE, NULL, 0, 1, 1,
                                       &pool_size};
    if (!ll_vk_check(LL_VK(vkCreateDescriptorPool, h->device, &dpci, NULL,
                           &h->desc_pool),
                     "vkCreateDescriptorPool", err, cap)) goto fail;
    VkCommandPoolCreateInfo cpoci = {ST_COMMAND_POOL_CREATE, NULL, 0,
                                     h->queue_family};
    if (!ll_vk_check(LL_VK(vkCreateCommandPool, h->device, &cpoci, NULL,
                           &h->cmd_pool),
                     "vkCreateCommandPool", err, cap)) goto fail;
    return h;
fail:
    ll_vulkan_destroy(h);
    return NULL;
}

static int ll_vk_make_buffer(ll_vk_handle *h, uint64_t size,
                             VkBuffer *buf_out, VkDeviceMemory *mem_out,
                             char *err, int cap) {
    VkBufferCreateInfo bci = {ST_BUFFER_CREATE, NULL, 0, size,
                              VK_BUFFER_USAGE_STORAGE, 0, 0, NULL};
    if (!ll_vk_check(LL_VK(vkCreateBuffer, h->device, &bci, NULL, buf_out),
                     "vkCreateBuffer", err, cap)) return 0;
    VkMemoryRequirements req;
    LL_VKV(vkGetBufferMemoryRequirements, h->device, *buf_out, &req);
    uint32_t type_idx = UINT32_MAX;
    for (uint32_t i = 0; i < h->mem_props.memoryTypeCount; i++) {
        if ((req.memoryTypeBits & (1u << i)) &&
            (h->mem_props.memoryTypes[i].propertyFlags &
             (VK_MEMORY_HOST_VISIBLE | VK_MEMORY_HOST_COHERENT)) ==
                (VK_MEMORY_HOST_VISIBLE | VK_MEMORY_HOST_COHERENT)) {
            type_idx = i; break;
        }
    }
    if (type_idx == UINT32_MAX) {
        ll_vk_set_err(err, cap, "no host-visible coherent Vulkan memory type");
        return 0;
    }
    VkMemoryAllocateInfo mai = {ST_MEMORY_ALLOCATE, NULL, req.size, type_idx};
    if (!ll_vk_check(LL_VK(vkAllocateMemory, h->device, &mai, NULL, mem_out),
                     "vkAllocateMemory", err, cap)) return 0;
    if (!ll_vk_check(LL_VK(vkBindBufferMemory, h->device, *buf_out, *mem_out, (uint64_t)0),
                     "vkBindBufferMemory", err, cap)) return 0;
    return 1;
}

static int ll_vk_write_buffer(ll_vk_handle *h, VkDeviceMemory mem,
                              const void *data, size_t bytes,
                              char *err, int cap) {
    void *mapped = NULL;
    if (!ll_vk_check(LL_VK(vkMapMemory, h->device, mem, (uint64_t)0, (uint64_t)bytes, 0, &mapped),
                     "vkMapMemory", err, cap)) return 0;
    memcpy(mapped, data, bytes);
    LL_VKV(vkUnmapMemory, h->device, mem);
    return 1;
}

// kernel name is ignored: the single "main" entry dispatches on
// Params.op/flags, already packed by the Go side.
static int ll_vulkan_run(void *vh, const char *kernel,
                         const unsigned char *a, size_t a_bytes,
                         const float *b, size_t b_count,
                         float *out, size_t out_count,
                         const unsigned char *params,
                         unsigned int grid_x, unsigned int grid_y,
                         char *err, int cap) {
    (void)kernel;
    ll_vk_handle *h = vh;
    VkBuffer bufs[3] = {0, 0, 0};
    VkDeviceMemory mems[3] = {0, 0, 0};
    VkCommandBuffer cmd = NULL;
    VkFence fence = 0;
    int ok = 0;
    uint64_t sizes[3] = {a_bytes ? a_bytes : 4, b_count * 4, out_count * 4};
    for (int i = 0; i < 3; i++)
        if (!ll_vk_make_buffer(h, sizes[i], &bufs[i], &mems[i], err, cap)) goto done;
    if (a_bytes && !ll_vk_write_buffer(h, mems[0], a, a_bytes, err, cap)) goto done;
    if (!ll_vk_write_buffer(h, mems[1], b, b_count * 4, err, cap)) goto done;

    LL_VK(vkResetDescriptorPool, h->device, h->desc_pool, 0);
    VkDescriptorSetAllocateInfo dsai = {ST_DESCRIPTOR_SET_ALLOCATE, NULL,
                                        h->desc_pool, 1, &h->set_layout};
    VkDescriptorSet set = 0;
    if (!ll_vk_check(LL_VK(vkAllocateDescriptorSets, h->device, &dsai, &set),
                     "vkAllocateDescriptorSets", err, cap)) goto done;
    VkDescriptorBufferInfo infos[3];
    VkWriteDescriptorSet writes[3];
    for (int i = 0; i < 3; i++) {
        infos[i].buffer = bufs[i]; infos[i].offset = 0; infos[i].range = sizes[i];
        memset(&writes[i], 0, sizeof writes[i]);
        writes[i].sType = ST_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    LL_VKV(vkUpdateDescriptorSets, h->device, 3, writes, 0, NULL);

    VkCommandBufferAllocateInfo cbai = {ST_COMMAND_BUFFER_ALLOCATE, NULL,
                                        h->cmd_pool, 0, 1};
    if (!ll_vk_check(LL_VK(vkAllocateCommandBuffers, h->device, &cbai, &cmd),
                     "vkAllocateCommandBuffers", err, cap)) goto done;
    VkCommandBufferBeginInfo cbbi = {ST_COMMAND_BUFFER_BEGIN, NULL, 0, NULL};
    if (!ll_vk_check(LL_VK(vkBeginCommandBuffer, cmd, &cbbi),
                     "vkBeginCommandBuffer", err, cap)) goto done;
    LL_VKV(vkCmdBindPipeline, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, h->pipeline);
    LL_VKV(vkCmdBindDescriptorSets, cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
           h->pipe_layout, 0, 1, &set, 0, NULL);
    LL_VKV(vkCmdPushConstants, cmd, h->pipe_layout, VK_SHADER_STAGE_COMPUTE,
           0, 48, params);
    LL_VKV(vkCmdDispatch, cmd, grid_x, grid_y, 1);
    if (!ll_vk_check(LL_VK(vkEndCommandBuffer, cmd), "vkEndCommandBuffer",
                     err, cap)) goto done;
    VkFenceCreateInfo fci = {ST_FENCE_CREATE, NULL, 0};
    if (!ll_vk_check(LL_VK(vkCreateFence, h->device, &fci, NULL, &fence),
                     "vkCreateFence", err, cap)) goto done;
    VkSubmitInfo submit = {ST_SUBMIT, NULL, 0, NULL, NULL, 1, &cmd, 0, NULL};
    if (!ll_vk_check(LL_VK(vkQueueSubmit, h->queue, 1, &submit, fence),
                     "vkQueueSubmit", err, cap)) goto done;
    if (!ll_vk_check(LL_VK(vkWaitForFences, h->device, 1, &fence, 1,
                           UINT64_MAX),
                     "vkWaitForFences", err, cap)) goto done;
    {
        void *mapped = NULL;
        if (!ll_vk_check(LL_VK(vkMapMemory, h->device, mems[2], (uint64_t)0,
                               (uint64_t)(out_count * 4), 0, &mapped),
                         "vkMapMemory out", err, cap)) goto done;
        memcpy(out, mapped, out_count * 4);
        LL_VKV(vkUnmapMemory, h->device, mems[2]);
    }
    ok = 1;
done:
    if (fence) LL_VKV(vkDestroyFence, h->device, fence, NULL);
    if (cmd) LL_VKV(vkFreeCommandBuffers, h->device, h->cmd_pool, 1, &cmd);
    for (int i = 0; i < 3; i++) {
        if (bufs[i]) LL_VKV(vkDestroyBuffer, h->device, bufs[i], NULL);
        if (mems[i]) LL_VKV(vkFreeMemory, h->device, mems[i], NULL);
    }
    return ok;
}

static void ll_vulkan_destroy(void *vh) {
    ll_vk_handle *h = vh;
    if (!h) return;
    if (h->device) {
        LL_VK(vkDeviceWaitIdle, h->device);
        if (h->cmd_pool) LL_VKV(vkDestroyCommandPool, h->device, h->cmd_pool, NULL);
        if (h->desc_pool) LL_VKV(vkDestroyDescriptorPool, h->device, h->desc_pool, NULL);
        if (h->pipeline) LL_VKV(vkDestroyPipeline, h->device, h->pipeline, NULL);
        if (h->shader) LL_VKV(vkDestroyShaderModule, h->device, h->shader, NULL);
        if (h->pipe_layout) LL_VKV(vkDestroyPipelineLayout, h->device, h->pipe_layout, NULL);
        if (h->set_layout) LL_VKV(vkDestroyDescriptorSetLayout, h->device, h->set_layout, NULL);
        LL_VKV(vkDestroyDevice, h->device, NULL);
    }
    if (h->instance) LL_VKV(vkDestroyInstance, h->instance, NULL);
    free(h);
}
*/
import "C"

import (
	"fmt"
	"unsafe"
)

func init() {
	registerCompiled(KindVulkan, nativeFactory{
		probe: func() (bool, string) {
			detail := make([]byte, 256)
			errBuf := make([]byte, 512)
			ok := C.ll_vulkan_probe((*C.char)(unsafe.Pointer(&detail[0])), C.int(len(detail)),
				(*C.char)(unsafe.Pointer(&errBuf[0])), C.int(len(errBuf)))
			if ok == 0 {
				return false, cstrVK(errBuf)
			}
			return true, cstrVK(detail)
		},
		create: func() (runner, error) {
			src, _ := Source(KindVulkan)
			csrc := C.CString(src)
			defer C.free(unsafe.Pointer(csrc))
			errBuf := make([]byte, 1024)
			h := C.ll_vulkan_create(csrc, (*C.char)(unsafe.Pointer(&errBuf[0])), C.int(len(errBuf)))
			if h == nil {
				return nil, fmt.Errorf("%w: vulkan: %s", ErrNotAvailable, cstrVK(errBuf))
			}
			return &vulkanRunner{h: h}, nil
		},
	})
}

type vulkanRunner struct{ h unsafe.Pointer }

func (r *vulkanRunner) run(kernel string, a []byte, b, out []float32, p Params, gridX, gridY uint32) error {
	ck := C.CString(kernel)
	defer C.free(unsafe.Pointer(ck))
	params := p.MarshalBinary()
	errBuf := make([]byte, 512)
	var aPtr *C.uchar
	if len(a) > 0 {
		aPtr = (*C.uchar)(unsafe.Pointer(&a[0]))
	}
	ok := C.ll_vulkan_run(r.h, ck, aPtr, C.size_t(len(a)),
		(*C.float)(unsafe.Pointer(&b[0])), C.size_t(len(b)),
		(*C.float)(unsafe.Pointer(&out[0])), C.size_t(len(out)),
		(*C.uchar)(unsafe.Pointer(&params[0])),
		C.uint(gridX), C.uint(gridY),
		(*C.char)(unsafe.Pointer(&errBuf[0])), C.int(len(errBuf)))
	if ok == 0 {
		return fmt.Errorf("gpu: vulkan %s: %s", kernel, cstrVK(errBuf))
	}
	return nil
}

func (r *vulkanRunner) close() error {
	C.ll_vulkan_destroy(r.h)
	r.h = nil
	return nil
}

func cstrVK(buf []byte) string {
	for i, c := range buf {
		if c == 0 {
			return string(buf[:i])
		}
	}
	return string(buf)
}
