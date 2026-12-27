/*
 * SPDX-FileCopyrightText: The Yasvara Project
 * SPDX-License-Identifier: Apache-2.0
 */

#define ATRACE_TAG ATRACE_TAG_GRAPHICS

#include "VkKawaseBlur.h"

#include <common/trace.h>
#include <include/gpu/ganesh/GrBackendSurface.h>
#include <include/gpu/ganesh/GrDirectContext.h>
#include <include/gpu/ganesh/SkImageGanesh.h>
#include <include/gpu/ganesh/SkSurfaceGanesh.h>
#include <include/gpu/ganesh/vk/GrVkBackendSurface.h>
#include <include/gpu/ganesh/vk/GrVkDirectContext.h>
#include <include/gpu/ganesh/vk/GrVkTypes.h>
#include <log/log.h>
#include <sys/system_properties.h>

#include <algorithm>
#include <atomic>

#include "../SkiaVkRenderEngine.h"
#include "../VulkanDevice.h"
#include "VkKawaseBlurSpv.h"

namespace android {
namespace renderengine {
namespace skia {

namespace {
constexpr const char* kPropVkBlur = "persist.yasvara.re.vk_blur";

inline bool readVkBlurEnabledProp() {
    thread_local const prop_info* tlPropInfo = nullptr;
    thread_local uint32_t tlPropSerial = UINT32_MAX;
    thread_local uint32_t tlAreaSerial = UINT32_MAX;
    thread_local bool tlEnabled = true;

    if (tlPropInfo == nullptr) {
        const uint32_t curArea = __system_property_area_serial();
        if (curArea == tlAreaSerial) {
            return tlEnabled;
        }
        tlAreaSerial = curArea;
        tlPropInfo = __system_property_find(kPropVkBlur);
        if (tlPropInfo == nullptr) {
            return tlEnabled;
        }
    }
    const uint32_t curSerial = __system_property_serial(tlPropInfo);
    if (curSerial == tlPropSerial) {
        return tlEnabled;
    }
    char buf[PROP_VALUE_MAX] = {};
    bool enabled = true;
    if (__system_property_get(kPropVkBlur, buf) > 0) {
        enabled = (buf[0] != '0' && buf[0] != 'f' && buf[0] != 'F');
    }
    tlEnabled = enabled;
    tlPropSerial = curSerial;
    return enabled;
}

// Self-contained teardown payload attached to Skia's command buffer finishedProc; does not
// reference `VkKawaseBlur*`, so it stays safe even across teardown ordering.
struct DeferredFrameResources {
    VkDevice device;
    PFN_vkDestroyImageView destroyImageView;
    PFN_vkDestroyFramebuffer destroyFramebuffer;
    VkImageView inputView;
    std::vector<VkFramebuffer> retiredFramebuffers;
    std::vector<VkImageView> retiredViews;
};

void destroyDeferredFrameResources(void* ctx) {
    auto* d = static_cast<DeferredFrameResources*>(ctx);
    if (d) {
        if (d->device != VK_NULL_HANDLE) {
            if (d->destroyFramebuffer) {
                for (VkFramebuffer fb : d->retiredFramebuffers) {
                    if (fb != VK_NULL_HANDLE) {
                        d->destroyFramebuffer(d->device, fb, nullptr);
                    }
                }
            }
            if (d->destroyImageView) {
                for (VkImageView v : d->retiredViews) {
                    if (v != VK_NULL_HANDLE) {
                        d->destroyImageView(d->device, v, nullptr);
                    }
                }
                if (d->inputView != VK_NULL_HANDLE) {
                    d->destroyImageView(d->device, d->inputView, nullptr);
                }
            }
        }
        delete d;
    }
}
} // namespace

bool VkKawaseBlur::isEnabled() {
    return readVkBlurEnabledProp();
}

VkKawaseBlur::~VkKawaseBlur() {
    teardown();
}

void VkKawaseBlur::teardown() {
    std::lock_guard<std::mutex> lock(mMutex);
    teardownLocked();
}

void VkKawaseBlur::invalidateSlotCache() {
    std::lock_guard<std::mutex> lock(mMutex);
    if (!mInitialized || mDevice == VK_NULL_HANDLE || !mVkDevice ||
        !mVkDevice->isInitialized() || mVkDevice->device() != mDevice) {
        return;
    }
    // Drain GPU work before KawaseBlurDualFilterV2 synchronously destroys the underlying
    // AHB-backed VkImages (surfaces[1..3] are not tracked by Skia's command buffer).
    if (mFn.deviceWaitIdle) {
        mFn.deviceWaitIdle(mDevice);
    }
    clearSlotCacheLocked();
}

void VkKawaseBlur::clearSlotCacheLocked() {
    if (mDevice == VK_NULL_HANDLE) return;
    for (const RetiredSlot& retired : mPendingRetire) {
        if (retired.framebuffer != VK_NULL_HANDLE && mFn.destroyFramebuffer) {
            mFn.destroyFramebuffer(mDevice, retired.framebuffer, nullptr);
        }
        if (retired.view != VK_NULL_HANDLE && mFn.destroyImageView) {
            mFn.destroyImageView(mDevice, retired.view, nullptr);
        }
    }
    mPendingRetire.clear();
    for (uint32_t i = 0; i < kMaxCachedSlots; ++i) {
        if (mSlotCache[i].framebuffer != VK_NULL_HANDLE && mFn.destroyFramebuffer) {
            mFn.destroyFramebuffer(mDevice, mSlotCache[i].framebuffer, nullptr);
            mSlotCache[i].framebuffer = VK_NULL_HANDLE;
        }
        if (mSlotCache[i].view != VK_NULL_HANDLE && mFn.destroyImageView) {
            mFn.destroyImageView(mDevice, mSlotCache[i].view, nullptr);
            mSlotCache[i].view = VK_NULL_HANDLE;
        }
        mSlotCache[i].image = VK_NULL_HANDLE;
        mSlotCache[i].descSet = VK_NULL_HANDLE;
        mSlotCache[i].width = 0;
        mSlotCache[i].height = 0;
    }
    mSlotEvictCursor = 0;
}

void VkKawaseBlur::teardownLocked() {
    if (mDevice == VK_NULL_HANDLE) return;
    const bool deviceAlive = (mVkDevice && mVkDevice->isInitialized() &&
                              mVkDevice->device() == mDevice);
    if (deviceAlive) {
        if (mFn.deviceWaitIdle) {
            mFn.deviceWaitIdle(mDevice);
        }
        clearSlotCacheLocked();
        for (uint32_t i = 0; i < kNumShaders; ++i) {
            if (mPipelinesSrc[i] != VK_NULL_HANDLE && mFn.destroyPipeline) {
                mFn.destroyPipeline(mDevice, mPipelinesSrc[i], nullptr);
                mPipelinesSrc[i] = VK_NULL_HANDLE;
            }
            if (mPipelinesOver[i] != VK_NULL_HANDLE && mFn.destroyPipeline) {
                mFn.destroyPipeline(mDevice, mPipelinesOver[i], nullptr);
                mPipelinesOver[i] = VK_NULL_HANDLE;
            }
        }
        if (mPipelineCache != VK_NULL_HANDLE && mFn.destroyPipelineCache) {
            mFn.destroyPipelineCache(mDevice, mPipelineCache, nullptr);
            mPipelineCache = VK_NULL_HANDLE;
        }
        if (mRenderPassLoad != VK_NULL_HANDLE && mFn.destroyRenderPass) {
            mFn.destroyRenderPass(mDevice, mRenderPassLoad, nullptr);
            mRenderPassLoad = VK_NULL_HANDLE;
        }
        if (mRenderPassDiscard != VK_NULL_HANDLE && mFn.destroyRenderPass) {
            mFn.destroyRenderPass(mDevice, mRenderPassDiscard, nullptr);
            mRenderPassDiscard = VK_NULL_HANDLE;
        }
        if (mPipelineLayout != VK_NULL_HANDLE && mFn.destroyPipelineLayout) {
            mFn.destroyPipelineLayout(mDevice, mPipelineLayout, nullptr);
            mPipelineLayout = VK_NULL_HANDLE;
        }
        if (mDescPool != VK_NULL_HANDLE && mFn.destroyDescriptorPool) {
            mFn.destroyDescriptorPool(mDevice, mDescPool, nullptr);
            mDescPool = VK_NULL_HANDLE;
        }
        if (mDescSetLayout != VK_NULL_HANDLE && mFn.destroyDescriptorSetLayout) {
            mFn.destroyDescriptorSetLayout(mDevice, mDescSetLayout, nullptr);
            mDescSetLayout = VK_NULL_HANDLE;
        }
        if (mSampler != VK_NULL_HANDLE && mFn.destroySampler) {
            mFn.destroySampler(mDevice, mSampler, nullptr);
            mSampler = VK_NULL_HANDLE;
        }
    }
    mPendingRetire.clear();
    for (uint32_t i = 0; i < kInputSetRingSize; ++i) {
        mInputDescSets[i] = VK_NULL_HANDLE;
    }
    for (uint32_t i = 0; i < kSlotDescSetRingSize; ++i) {
        mSlotDescSets[i] = VK_NULL_HANDLE;
    }
    for (uint32_t i = 0; i < kMaxCachedSlots; ++i) {
        mSlotCache[i] = {};
    }
    mSlotDescSetCursor = 0;
    mSlotEvictCursor = 0;
    mDevice = VK_NULL_HANDLE;
    mVkDevice = nullptr;
    mInitialized = false;
}

bool VkKawaseBlur::ensureInitializedLocked(VulkanDevice* vd) {
    if (mInitialized) {
        return mVkDevice == vd && vd->isInitialized() && vd->device() == mDevice;
    }
    if (mInitFailed || !vd || !vd->isInitialized() || !vd->getProc()) {
        return false;
    }

    mVkDevice = vd;
    mDevice = vd->device();
    mQueueFamilyIndex = vd->queueFamilyIndex();
    const auto getProc = vd->getProc();

#define LOAD_VK(field, name)                                                                  \
    do {                                                                                      \
        mFn.field = reinterpret_cast<decltype(mFn.field)>(getProc(#name, VK_NULL_HANDLE,      \
                                                                  mDevice));                  \
        if (!mFn.field) {                                                                     \
            ALOGW("VkKawaseBlur: missing Vulkan proc %s", #name);                             \
            mInitFailed = true;                                                               \
            teardownLocked();                                                                 \
            return false;                                                                     \
        }                                                                                     \
    } while (0)

    LOAD_VK(deviceWaitIdle, vkDeviceWaitIdle);
    LOAD_VK(createSampler, vkCreateSampler);
    LOAD_VK(destroySampler, vkDestroySampler);
    LOAD_VK(createDescriptorSetLayout, vkCreateDescriptorSetLayout);
    LOAD_VK(destroyDescriptorSetLayout, vkDestroyDescriptorSetLayout);
    LOAD_VK(createDescriptorPool, vkCreateDescriptorPool);
    LOAD_VK(destroyDescriptorPool, vkDestroyDescriptorPool);
    LOAD_VK(allocateDescriptorSets, vkAllocateDescriptorSets);
    LOAD_VK(updateDescriptorSets, vkUpdateDescriptorSets);
    LOAD_VK(createPipelineLayout, vkCreatePipelineLayout);
    LOAD_VK(destroyPipelineLayout, vkDestroyPipelineLayout);
    LOAD_VK(createRenderPass, vkCreateRenderPass);
    LOAD_VK(destroyRenderPass, vkDestroyRenderPass);
    LOAD_VK(createShaderModule, vkCreateShaderModule);
    LOAD_VK(destroyShaderModule, vkDestroyShaderModule);
    LOAD_VK(createPipelineCache, vkCreatePipelineCache);
    LOAD_VK(destroyPipelineCache, vkDestroyPipelineCache);
    LOAD_VK(createGraphicsPipelines, vkCreateGraphicsPipelines);
    LOAD_VK(destroyPipeline, vkDestroyPipeline);
    LOAD_VK(createImageView, vkCreateImageView);
    LOAD_VK(destroyImageView, vkDestroyImageView);
    LOAD_VK(createFramebuffer, vkCreateFramebuffer);
    LOAD_VK(destroyFramebuffer, vkDestroyFramebuffer);
    LOAD_VK(cmdPipelineBarrier, vkCmdPipelineBarrier);
    LOAD_VK(cmdBeginRenderPass, vkCmdBeginRenderPass);
    LOAD_VK(cmdEndRenderPass, vkCmdEndRenderPass);
    LOAD_VK(cmdBindPipeline, vkCmdBindPipeline);
    LOAD_VK(cmdSetViewport, vkCmdSetViewport);
    LOAD_VK(cmdSetScissor, vkCmdSetScissor);
    LOAD_VK(cmdBindDescriptorSets, vkCmdBindDescriptorSets);
    LOAD_VK(cmdPushConstants, vkCmdPushConstants);
    LOAD_VK(cmdDraw, vkCmdDraw);
#undef LOAD_VK

    auto fail = [this](const char* step, VkResult res) {
        ALOGW("VkKawaseBlur init failed at %s (VkResult=%d) — falling back to Skia", step, res);
        mInitFailed = true;
        teardownLocked();
        return false;
    };

    // 1. Hardware bilinear clamp-to-edge sampler
    VkSamplerCreateInfo samplerCi = {};
    samplerCi.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerCi.magFilter = VK_FILTER_LINEAR;
    samplerCi.minFilter = VK_FILTER_LINEAR;
    samplerCi.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    samplerCi.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerCi.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerCi.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerCi.maxLod = 0.0f;
    VkResult res = mFn.createSampler(mDevice, &samplerCi, nullptr, &mSampler);
    if (res != VK_SUCCESS) return fail("createSampler", res);

    // 2. Descriptor set layout: set 0 binding 0 = combined image sampler
    VkDescriptorSetLayoutBinding binding = {};
    binding.binding = 0;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo dslCi = {};
    dslCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslCi.bindingCount = 1;
    dslCi.pBindings = &binding;
    res = mFn.createDescriptorSetLayout(mDevice, &dslCi, nullptr, &mDescSetLayout);
    if (res != VK_SUCCESS) return fail("createDescriptorSetLayout", res);

    // 3. Descriptor pool + preallocated rotating rings for slots + input (0 allocs/frame)
    constexpr uint32_t kTotalSets = kSlotDescSetRingSize + kInputSetRingSize;
    VkDescriptorPoolSize poolSize = {};
    poolSize.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    poolSize.descriptorCount = kTotalSets;

    VkDescriptorPoolCreateInfo poolCi = {};
    poolCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolCi.maxSets = kTotalSets;
    poolCi.poolSizeCount = 1;
    poolCi.pPoolSizes = &poolSize;
    res = mFn.createDescriptorPool(mDevice, &poolCi, nullptr, &mDescPool);
    if (res != VK_SUCCESS) return fail("createDescriptorPool", res);

    VkDescriptorSetLayout layouts[kTotalSets];
    VkDescriptorSet sets[kTotalSets] = {};
    for (uint32_t i = 0; i < kTotalSets; ++i) layouts[i] = mDescSetLayout;

    VkDescriptorSetAllocateInfo dsAi = {};
    dsAi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsAi.descriptorPool = mDescPool;
    dsAi.descriptorSetCount = kTotalSets;
    dsAi.pSetLayouts = layouts;
    res = mFn.allocateDescriptorSets(mDevice, &dsAi, sets);
    if (res != VK_SUCCESS) return fail("allocateDescriptorSets", res);

    for (uint32_t i = 0; i < kSlotDescSetRingSize; ++i) {
        mSlotDescSets[i] = sets[i];
    }
    for (uint32_t i = 0; i < kInputSetRingSize; ++i) {
        mInputDescSets[i] = sets[kSlotDescSetRingSize + i];
    }

    // 4. Pipeline layout with 64-byte fragment push constants
    VkPushConstantRange pcRange = {};
    pcRange.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    pcRange.offset = 0;
    pcRange.size = sizeof(PushConstants);

    VkPipelineLayoutCreateInfo plCi = {};
    plCi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plCi.setLayoutCount = 1;
    plCi.pSetLayouts = &mDescSetLayout;
    plCi.pushConstantRangeCount = 1;
    plCi.pPushConstantRanges = &pcRange;
    res = mFn.createPipelineLayout(mDevice, &plCi, nullptr, &mPipelineLayout);
    if (res != VK_SUCCESS) return fail("createPipelineLayout", res);

    // 5. Two compatible RGBA8 render passes (full-framebuffer barriers, dependencyFlags=0)
    auto makeRenderPass = [&](bool loadExisting, VkRenderPass* outRp) -> VkResult {
        VkAttachmentDescription att = {};
        att.format = VK_FORMAT_R8G8B8A8_UNORM;
        att.samples = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp = loadExisting ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att.initialLayout = loadExisting ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                         : VK_IMAGE_LAYOUT_UNDEFINED;
        att.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        VkAttachmentReference colorRef = {};
        colorRef.attachment = 0;
        colorRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

        VkSubpassDescription subpass = {};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &colorRef;

        VkSubpassDependency deps[2] = {};
        deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
        deps[0].dstSubpass = 0;
        deps[0].srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                               VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        deps[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                (loadExisting ? VK_ACCESS_COLOR_ATTACHMENT_READ_BIT : 0u);
        deps[0].dependencyFlags = 0;

        deps[1].srcSubpass = 0;
        deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
        deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        deps[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        deps[1].dependencyFlags = 0;

        VkRenderPassCreateInfo rpCi = {};
        rpCi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpCi.attachmentCount = 1;
        rpCi.pAttachments = &att;
        rpCi.subpassCount = 1;
        rpCi.pSubpasses = &subpass;
        rpCi.dependencyCount = 2;
        rpCi.pDependencies = deps;
        return mFn.createRenderPass(mDevice, &rpCi, nullptr, outRp);
    };

    res = makeRenderPass(false, &mRenderPassDiscard);
    if (res != VK_SUCCESS) return fail("createRenderPass(discard)", res);
    res = makeRenderPass(true, &mRenderPassLoad);
    if (res != VK_SUCCESS) return fail("createRenderPass(load)", res);

    // 6. Compile SPIR-V shader modules and create 6 persistent pipelines (4 kSrc + 2 kSrcOver)
    VkPipelineCacheCreateInfo cacheCi = {};
    cacheCi.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    mFn.createPipelineCache(mDevice, &cacheCi, nullptr, &mPipelineCache);

    auto makeShader = [&](const uint32_t* code, size_t byteSize) -> VkShaderModule {
        VkShaderModuleCreateInfo smCi = {};
        smCi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smCi.codeSize = byteSize;
        smCi.pCode = code;
        VkShaderModule mod = VK_NULL_HANDLE;
        if (mFn.createShaderModule(mDevice, &smCi, nullptr, &mod) != VK_SUCCESS) {
            return VK_NULL_HANDLE;
        }
        return mod;
    };

    auto makeRustShader = [&](uint32_t spvId) -> VkShaderModule {
        size_t byteSize = 0;
        const uint32_t* code = yasvara_kaca_get_spv(spvId, &byteSize);
        if (!code || byteSize < 16) {
            return VK_NULL_HANDLE;
        }
        return makeShader(code, byteSize);
    };

    VkShaderModule vertMod = makeRustShader(YAS_KACA_SPV_FULLSCREEN_VERT);
    VkShaderModule fragMods[kNumShaders] = {
            makeRustShader(YAS_KACA_SPV_QUARTER_DOWN_FRAG),
            makeRustShader(YAS_KACA_SPV_HALF_DOWN_FRAG),
            makeRustShader(YAS_KACA_SPV_STOCK_UP_FRAG),
            makeRustShader(YAS_KACA_SPV_KACA_UP_FRAG),
            makeRustShader(YAS_KACA_SPV_CRISP_GLASS_FRAG),
    };
    auto destroyMods = [&]() {
        if (vertMod != VK_NULL_HANDLE) mFn.destroyShaderModule(mDevice, vertMod, nullptr);
        for (uint32_t i = 0; i < kNumShaders; ++i) {
            if (fragMods[i] != VK_NULL_HANDLE) {
                mFn.destroyShaderModule(mDevice, fragMods[i], nullptr);
            }
        }
    };
    if (vertMod == VK_NULL_HANDLE || !fragMods[0] || !fragMods[1] || !fragMods[2] ||
        !fragMods[3] || !fragMods[4]) {
        destroyMods();
        return fail("createShaderModule", VK_ERROR_INITIALIZATION_FAILED);
    }

    auto makePipeline = [&](VkShaderModule fragMod, bool blendOver, VkPipeline* outPipe) -> VkResult {
        VkPipelineShaderStageCreateInfo stages[2] = {};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vertMod;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fragMod;
        stages[1].pName = "main";

        VkPipelineVertexInputStateCreateInfo viCi = {};
        viCi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

        VkPipelineInputAssemblyStateCreateInfo iaCi = {};
        iaCi.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        iaCi.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo vpCi = {};
        vpCi.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vpCi.viewportCount = 1;
        vpCi.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rsCi = {};
        rsCi.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rsCi.polygonMode = VK_POLYGON_MODE_FILL;
        rsCi.cullMode = VK_CULL_MODE_NONE;
        rsCi.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rsCi.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo msCi = {};
        msCi.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        msCi.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineColorBlendAttachmentState cbAtt = {};
        cbAtt.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                               VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        if (blendOver) {
            cbAtt.blendEnable = VK_TRUE;
            cbAtt.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            cbAtt.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            cbAtt.colorBlendOp = VK_BLEND_OP_ADD;
            cbAtt.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            cbAtt.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            cbAtt.alphaBlendOp = VK_BLEND_OP_ADD;
        }

        VkPipelineColorBlendStateCreateInfo cbCi = {};
        cbCi.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cbCi.attachmentCount = 1;
        cbCi.pAttachments = &cbAtt;

        VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynCi = {};
        dynCi.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dynCi.dynamicStateCount = 2;
        dynCi.pDynamicStates = dynStates;

        VkGraphicsPipelineCreateInfo gpCi = {};
        gpCi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpCi.stageCount = 2;
        gpCi.pStages = stages;
        gpCi.pVertexInputState = &viCi;
        gpCi.pInputAssemblyState = &iaCi;
        gpCi.pViewportState = &vpCi;
        gpCi.pRasterizationState = &rsCi;
        gpCi.pMultisampleState = &msCi;
        gpCi.pColorBlendState = &cbCi;
        gpCi.pDynamicState = &dynCi;
        gpCi.layout = mPipelineLayout;
        gpCi.renderPass = blendOver ? mRenderPassLoad : mRenderPassDiscard;
        gpCi.subpass = 0;

        return mFn.createGraphicsPipelines(mDevice, mPipelineCache, 1, &gpCi, nullptr, outPipe);
    };

    for (uint32_t i = 0; i < kNumShaders; ++i) {
        res = makePipeline(fragMods[i], false, &mPipelinesSrc[i]);
        if (res != VK_SUCCESS) {
            destroyMods();
            return fail("createGraphicsPipelines(kSrc)", res);
        }
    }
    for (uint32_t i : {uint32_t(YAS_VK_BLUR_SHADER_STOCK_UP), uint32_t(YAS_VK_BLUR_SHADER_KACA_UP)}) {
        res = makePipeline(fragMods[i], true, &mPipelinesOver[i]);
        if (res != VK_SUCCESS) {
            destroyMods();
            return fail("createGraphicsPipelines(kSrcOver)", res);
        }
    }
    destroyMods();

    mInitialized = true;
    ALOGI("VkKawaseBlur Pure-Rust Kaca Vulkan 1.3 initialized (inline single-submit, 7 pipelines)");
    return true;
}

VkPipeline VkKawaseBlur::pipelineFor(uint8_t shader, uint8_t blendSrcOver) const {
    if (shader >= kNumShaders) return VK_NULL_HANDLE;
    return blendSrcOver ? mPipelinesOver[shader] : mPipelinesSrc[shader];
}

VkKawaseBlur::CachedSlot* VkKawaseBlur::getOrCreateSlotLocked(VkImage image, uint32_t width,
                                                              uint32_t height) {
    CachedSlot* freeSlot = nullptr;
    for (uint32_t i = 0; i < kMaxCachedSlots; ++i) {
        if (mSlotCache[i].image == image && mSlotCache[i].width == width &&
            mSlotCache[i].height == height && mSlotCache[i].view != VK_NULL_HANDLE &&
            mSlotCache[i].framebuffer != VK_NULL_HANDLE) {
            return &mSlotCache[i];
        }
        if (mSlotCache[i].image == VK_NULL_HANDLE && !freeSlot) {
            freeSlot = &mSlotCache[i];
        }
    }

    CachedSlot* slot = freeSlot;
    if (!slot) {
        slot = &mSlotCache[mSlotEvictCursor % kMaxCachedSlots];
        mSlotEvictCursor++;
        if (slot->framebuffer != VK_NULL_HANDLE || slot->view != VK_NULL_HANDLE) {
            mPendingRetire.push_back({slot->framebuffer, slot->view});
            slot->framebuffer = VK_NULL_HANDLE;
            slot->view = VK_NULL_HANDLE;
        }
        slot->image = VK_NULL_HANDLE;
        slot->descSet = VK_NULL_HANDLE;
    }

    VkImageViewCreateInfo ivCi = {};
    ivCi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivCi.image = image;
    ivCi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivCi.format = VK_FORMAT_R8G8B8A8_UNORM;
    ivCi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    ivCi.subresourceRange.baseMipLevel = 0;
    ivCi.subresourceRange.levelCount = 1;
    ivCi.subresourceRange.baseArrayLayer = 0;
    ivCi.subresourceRange.layerCount = 1;
    if (mFn.createImageView(mDevice, &ivCi, nullptr, &slot->view) != VK_SUCCESS) {
        slot->view = VK_NULL_HANDLE;
        return nullptr;
    }

    VkFramebufferCreateInfo fbCi = {};
    fbCi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbCi.renderPass = mRenderPassDiscard;
    fbCi.attachmentCount = 1;
    fbCi.pAttachments = &slot->view;
    fbCi.width = width;
    fbCi.height = height;
    fbCi.layers = 1;
    if (mFn.createFramebuffer(mDevice, &fbCi, nullptr, &slot->framebuffer) != VK_SUCCESS) {
        mFn.destroyImageView(mDevice, slot->view, nullptr);
        slot->view = VK_NULL_HANDLE;
        slot->framebuffer = VK_NULL_HANDLE;
        return nullptr;
    }

    VkDescriptorImageInfo imgInfo = {};
    imgInfo.sampler = mSampler;
    imgInfo.imageView = slot->view;
    imgInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    slot->descSet = mSlotDescSets[mSlotDescSetCursor % kSlotDescSetRingSize];
    mSlotDescSetCursor++;

    VkWriteDescriptorSet write = {};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = slot->descSet;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = &imgInfo;
    mFn.updateDescriptorSets(mDevice, 1, &write, 0, nullptr);

    slot->image = image;
    slot->width = width;
    slot->height = height;
    return slot;
}

sk_sp<SkImage> VkKawaseBlur::execute(SkiaGpuContext* context, const sk_sp<SkImage>& input,
                                     const sk_sp<SkSurface>* surfaces, uint32_t surfaceCount,
                                     const YasVkBlurPlan& plan) {
    if (!isEnabled() || !context ||
        context->getBackend_onlyUseForCriticalWorkarounds() != RenderEngine::SkiaBackend::Ganesh ||
        context->supportsProtectedContent() || !input || !surfaces || plan.valid == 0 ||
        plan.pass_count == 0 || plan.pass_count > YAS_VK_BLUR_MAX_PASSES ||
        static_cast<uint32_t>(plan.max_slot) >= surfaceCount ||
        surfaceCount > YAS_VK_BLUR_MAX_SLOTS) {
        return nullptr;
    }

    auto grCtx = context->grDirectContext();
    if (!grCtx || grCtx->backend() != GrBackendApi::kVulkan) {
        return nullptr;
    }

    VulkanDevice* vd = SkiaVkRenderEngine::getUnprotectedVulkanDevice();
    if (!vd || !vd->isInitialized()) {
        return nullptr;
    }

    const SkColorType inCt = input->colorType();
    if (inCt != kRGBA_8888_SkColorType && inCt != kRGB_888x_SkColorType) {
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(mMutex);
    if (!ensureInitializedLocked(vd)) {
        return nullptr;
    }

    SFTRACE_NAME("YasvaraVkKawaseBlur");

    // 1. Flush Skia's backdrop draw into Skia's active primary command buffer (NO vkQueueSubmit!)
    GrBackendTexture inBeTex;
    GrSurfaceOrigin inOrigin = kTopLeft_GrSurfaceOrigin;
    if (!SkImages::GetBackendTextureFromImage(input.get(), &inBeTex,
                                              /*flushPendingGrContextIO=*/true, &inOrigin) ||
        !inBeTex.isValid() || inOrigin != kTopLeft_GrSurfaceOrigin) {
        return nullptr;
    }

    GrVkImageInfo inVkInfo = {};
    if (!GrBackendTextures::GetVkImageInfo(inBeTex, &inVkInfo) ||
        inVkInfo.fImage == VK_NULL_HANDLE || inVkInfo.fFormat != VK_FORMAT_R8G8B8A8_UNORM ||
        inVkInfo.fSampleCount > 1 || inVkInfo.fYcbcrConversionInfo.isValid() ||
        inVkInfo.fImageLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
        (inVkInfo.fCurrentQueueFamily != VK_QUEUE_FAMILY_IGNORED &&
         inVkInfo.fCurrentQueueFamily != mQueueFamilyIndex)) {
        return nullptr;
    }

    GrBackendTexture slotBeTex[YAS_VK_BLUR_MAX_SLOTS];
    GrVkImageInfo slotVkInfo[YAS_VK_BLUR_MAX_SLOTS] = {};
    CachedSlot* slotEntries[YAS_VK_BLUR_MAX_SLOTS] = {};
    const uint32_t neededSlots = static_cast<uint32_t>(plan.max_slot) + 1;

    for (uint32_t s = 0; s < neededSlots; ++s) {
        if (!surfaces[s]) return nullptr;
        slotBeTex[s] = SkSurfaces::GetBackendTexture(
                surfaces[s].get(), SkSurfaces::BackendHandleAccess::kFlushRead);
        if (!slotBeTex[s].isValid() ||
            !GrBackendTextures::GetVkImageInfo(slotBeTex[s], &slotVkInfo[s]) ||
            slotVkInfo[s].fImage == VK_NULL_HANDLE ||
            slotVkInfo[s].fFormat != VK_FORMAT_R8G8B8A8_UNORM ||
            slotVkInfo[s].fSampleCount > 1 || slotVkInfo[s].fYcbcrConversionInfo.isValid()) {
            return nullptr;
        }
        const uint32_t sw = static_cast<uint32_t>(std::max(1, slotBeTex[s].width()));
        const uint32_t sh = static_cast<uint32_t>(std::max(1, slotBeTex[s].height()));
        slotEntries[s] = getOrCreateSlotLocked(slotVkInfo[s].fImage, sw, sh);
        if (!slotEntries[s]) return nullptr;
    }

    // 2. Acquire Skia's active primary VkCommandBuffer directly (zero extra vkQueueSubmit!)
    VkCommandBuffer cmd = GrDirectContexts::BeginVulkanExternalRecording(grCtx.get());
    if (cmd == VK_NULL_HANDLE) {
        return nullptr;
    }

    // 3. Create transient VkImageView for input and bind into rotating preallocated descriptor set
    VkImageView inputView = VK_NULL_HANDLE;
    VkImageViewCreateInfo inIvCi = {};
    inIvCi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    inIvCi.image = inVkInfo.fImage;
    inIvCi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    inIvCi.format = VK_FORMAT_R8G8B8A8_UNORM;
    inIvCi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    inIvCi.subresourceRange.baseMipLevel = 0;
    inIvCi.subresourceRange.levelCount = 1;
    inIvCi.subresourceRange.baseArrayLayer = 0;
    inIvCi.subresourceRange.layerCount = 1;
    if (mFn.createImageView(mDevice, &inIvCi, nullptr, &inputView) != VK_SUCCESS) {
        GrDirectContexts::EndVulkanExternalRecording(grCtx.get());
        return nullptr;
    }

    VkDescriptorSet inputDescSet = mInputDescSets[mInputSetCursor % kInputSetRingSize];
    mInputSetCursor++;

    VkDescriptorImageInfo inImgInfo = {};
    inImgInfo.sampler = mSampler;
    inImgInfo.imageView = inputView;
    inImgInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet inWrite = {};
    inWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    inWrite.dstSet = inputDescSet;
    inWrite.dstBinding = 0;
    inWrite.descriptorCount = 1;
    inWrite.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    inWrite.pImageInfo = &inImgInfo;
    mFn.updateDescriptorSets(mDevice, 1, &inWrite, 0, nullptr);

    // 4. Barrier input + any touched blur slot surfaces -> SHADER_READ_ONLY_OPTIMAL inline
    // inside Skia's primary command buffer so mRenderPassLoad never sees a layout mismatch
    // after Skia fallback (e.g. YCbCr video frames).
    VkImageMemoryBarrier barriers[1 + YAS_VK_BLUR_MAX_SLOTS] = {};
    uint32_t barrierCount = 0;

    auto pushBarrier = [&](VkImage img, VkImageLayout oldLayout) {
        VkImageMemoryBarrier& b = barriers[barrierCount++];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        b.oldLayout = oldLayout;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img;
        b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        b.subresourceRange.baseMipLevel = 0;
        b.subresourceRange.levelCount = 1;
        b.subresourceRange.baseArrayLayer = 0;
        b.subresourceRange.layerCount = 1;
    };

    pushBarrier(inVkInfo.fImage, inVkInfo.fImageLayout);
    for (uint32_t s = 0; s < neededSlots; ++s) {
        if (slotVkInfo[s].fImageLayout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            pushBarrier(slotVkInfo[s].fImage, slotVkInfo[s].fImageLayout);
        }
    }

    mFn.cmdPipelineBarrier(cmd,
                           VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                   VK_PIPELINE_STAGE_TRANSFER_BIT |
                                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                   VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                           0, 0, nullptr, 0, nullptr, barrierCount, barriers);

    const uint32_t inW = static_cast<uint32_t>(std::max(1, inBeTex.width()));
    const uint32_t inH = static_cast<uint32_t>(std::max(1, inBeTex.height()));

    bool ok = true;
    for (uint32_t p = 0; p < plan.pass_count; ++p) {
        const YasVkBlurPass& pass = plan.passes[p];
        if (pass.dst_slot >= neededSlots) {
            ok = false;
            break;
        }
        VkPipeline pipe = pipelineFor(pass.shader, pass.blend_src_over);
        if (pipe == VK_NULL_HANDLE) {
            ok = false;
            break;
        }

        CachedSlot* dst = slotEntries[pass.dst_slot];
        VkDescriptorSet srcSet = VK_NULL_HANDLE;
        uint32_t srcW = 1;
        uint32_t srcH = 1;
        if (pass.src_slot == YAS_VK_BLUR_SRC_INPUT) {
            srcSet = inputDescSet;
            srcW = inW;
            srcH = inH;
        } else if (pass.src_slot < neededSlots) {
            srcSet = slotEntries[pass.src_slot]->descSet;
            srcW = slotEntries[pass.src_slot]->width;
            srcH = slotEntries[pass.src_slot]->height;
        } else {
            ok = false;
            break;
        }

        const uint32_t dstW = std::clamp(pass.dst_w, 1u, dst->width);
        const uint32_t dstH = std::clamp(pass.dst_h, 1u, dst->height);

        VkRenderPassBeginInfo rpBi = {};
        rpBi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpBi.renderPass = pass.blend_src_over ? mRenderPassLoad : mRenderPassDiscard;
        rpBi.framebuffer = dst->framebuffer;
        rpBi.renderArea.offset = {0, 0};
        rpBi.renderArea.extent = {dstW, dstH};
        mFn.cmdBeginRenderPass(cmd, &rpBi, VK_SUBPASS_CONTENTS_INLINE);

        mFn.cmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);

        VkViewport vp = {0.0f, 0.0f, static_cast<float>(dstW), static_cast<float>(dstH), 0.0f,
                         1.0f};
        mFn.cmdSetViewport(cmd, 0, 1, &vp);

        VkRect2D scissor = {{0, 0}, {dstW, dstH}};
        mFn.cmdSetScissor(cmd, 0, 1, &scissor);

        mFn.cmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mPipelineLayout, 0, 1,
                                  &srcSet, 0, nullptr);

        PushConstants pc = {
                pass.uv_scale_x,
                pass.uv_scale_y,
                pass.uv_bias_x,
                pass.uv_bias_y,
                pass.clamp_min_x,
                pass.clamp_min_y,
                pass.clamp_max_x,
                pass.clamp_max_y,
                pass.step_scale_x,
                pass.step_scale_y,
                1.0f / static_cast<float>(srcW),
                1.0f / static_cast<float>(srcH),
                pass.cross_fade,
                pass.weighted_cross_fade,
                0.0f,
                0.0f,
        };
        mFn.cmdPushConstants(cmd, mPipelineLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc),
                             &pc);

        mFn.cmdDraw(cmd, 3, 1, 0, 0);
        mFn.cmdEndRenderPass(cmd);
    }

    // 5. Return control to Skia and attach inputView + retired slot handles to Skia's
    // frame completion callback so GPU work finishes before any handle is destroyed.
    auto* deferred = new DeferredFrameResources{
            mDevice, mFn.destroyImageView, mFn.destroyFramebuffer, inputView, {}, {}};
    if (!mPendingRetire.empty()) {
        deferred->retiredFramebuffers.reserve(mPendingRetire.size());
        deferred->retiredViews.reserve(mPendingRetire.size());
        for (const RetiredSlot& retired : mPendingRetire) {
            if (retired.framebuffer != VK_NULL_HANDLE) {
                deferred->retiredFramebuffers.push_back(retired.framebuffer);
            }
            if (retired.view != VK_NULL_HANDLE) {
                deferred->retiredViews.push_back(retired.view);
            }
        }
        mPendingRetire.clear();
    }
    GrDirectContexts::EndVulkanExternalRecording(grCtx.get(), destroyDeferredFrameResources,
                                                 deferred);

    // 6. Synchronize Skia's CPU-side tracked VkImageLayout for input + all touched blur surfaces
    GrBackendTextures::SetVkImageLayout(&inBeTex, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    if (!ok) {
        return nullptr;
    }
    for (uint32_t s = 0; s < neededSlots; ++s) {
        GrBackendTextures::SetVkImageLayout(&slotBeTex[s],
                                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    return surfaces[0]->makeTemporaryImage();
}

sk_sp<SkImage> VkKawaseBlur::executeKacaRust(SkiaGpuContext* context, const sk_sp<SkImage>& input,
                                             const sk_sp<SkSurface>* surfaces,
                                             uint32_t surfaceCount, const YasKacaVkPlan& plan,
                                             sk_sp<SkImage>* outCrispGlass) {
    if (outCrispGlass) {
        outCrispGlass->reset();
    }
    if (!isEnabled() || !context ||
        context->getBackend_onlyUseForCriticalWorkarounds() != RenderEngine::SkiaBackend::Ganesh ||
        context->supportsProtectedContent() || !input || !surfaces || plan.valid == 0 ||
        plan.pass_count == 0 || plan.pass_count > YAS_KACA_VK_MAX_PASSES ||
        static_cast<uint32_t>(plan.max_slot) >= surfaceCount ||
        surfaceCount > YAS_KACA_VK_MAX_SLOTS) {
        return nullptr;
    }

    auto grCtx = context->grDirectContext();
    if (!grCtx || grCtx->backend() != GrBackendApi::kVulkan) {
        return nullptr;
    }

    VulkanDevice* vd = SkiaVkRenderEngine::getUnprotectedVulkanDevice();
    if (!vd || !vd->isInitialized()) {
        return nullptr;
    }

    const SkColorType inCt = input->colorType();
    if (inCt != kRGBA_8888_SkColorType && inCt != kRGB_888x_SkColorType) {
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(mMutex);
    if (!ensureInitializedLocked(vd)) {
        return nullptr;
    }

    SFTRACE_NAME("YasvaraKacaRustVkBlur");

    GrBackendTexture inBeTex;
    GrSurfaceOrigin inOrigin = kTopLeft_GrSurfaceOrigin;
    if (!SkImages::GetBackendTextureFromImage(input.get(), &inBeTex,
                                              /*flushPendingGrContextIO=*/true, &inOrigin) ||
        !inBeTex.isValid() || inOrigin != kTopLeft_GrSurfaceOrigin) {
        return nullptr;
    }

    GrVkImageInfo inVkInfo = {};
    if (!GrBackendTextures::GetVkImageInfo(inBeTex, &inVkInfo) ||
        inVkInfo.fImage == VK_NULL_HANDLE || inVkInfo.fFormat != VK_FORMAT_R8G8B8A8_UNORM ||
        inVkInfo.fSampleCount > 1 || inVkInfo.fYcbcrConversionInfo.isValid() ||
        inVkInfo.fImageLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
        (inVkInfo.fCurrentQueueFamily != VK_QUEUE_FAMILY_IGNORED &&
         inVkInfo.fCurrentQueueFamily != mQueueFamilyIndex)) {
        return nullptr;
    }

    GrBackendTexture slotBeTex[YAS_KACA_VK_MAX_SLOTS];
    GrVkImageInfo slotVkInfo[YAS_KACA_VK_MAX_SLOTS] = {};
    CachedSlot* slotEntries[YAS_KACA_VK_MAX_SLOTS] = {};
    const uint32_t neededSlots = static_cast<uint32_t>(plan.max_slot) + 1;

    for (uint32_t s = 0; s < neededSlots; ++s) {
        if (!surfaces[s]) return nullptr;
        slotBeTex[s] = SkSurfaces::GetBackendTexture(
                surfaces[s].get(), SkSurfaces::BackendHandleAccess::kFlushRead);
        if (!slotBeTex[s].isValid() ||
            !GrBackendTextures::GetVkImageInfo(slotBeTex[s], &slotVkInfo[s]) ||
            slotVkInfo[s].fImage == VK_NULL_HANDLE ||
            slotVkInfo[s].fFormat != VK_FORMAT_R8G8B8A8_UNORM ||
            slotVkInfo[s].fSampleCount > 1 || slotVkInfo[s].fYcbcrConversionInfo.isValid()) {
            return nullptr;
        }
        const uint32_t sw = static_cast<uint32_t>(std::max(1, slotBeTex[s].width()));
        const uint32_t sh = static_cast<uint32_t>(std::max(1, slotBeTex[s].height()));
        slotEntries[s] = getOrCreateSlotLocked(slotVkInfo[s].fImage, sw, sh);
        if (!slotEntries[s]) return nullptr;
    }

    VkCommandBuffer cmd = GrDirectContexts::BeginVulkanExternalRecording(grCtx.get());
    if (cmd == VK_NULL_HANDLE) {
        return nullptr;
    }

    VkImageView inputView = VK_NULL_HANDLE;
    VkImageViewCreateInfo inIvCi = {};
    inIvCi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    inIvCi.image = inVkInfo.fImage;
    inIvCi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    inIvCi.format = VK_FORMAT_R8G8B8A8_UNORM;
    inIvCi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    inIvCi.subresourceRange.baseMipLevel = 0;
    inIvCi.subresourceRange.levelCount = 1;
    inIvCi.subresourceRange.baseArrayLayer = 0;
    inIvCi.subresourceRange.layerCount = 1;
    if (mFn.createImageView(mDevice, &inIvCi, nullptr, &inputView) != VK_SUCCESS) {
        GrDirectContexts::EndVulkanExternalRecording(grCtx.get());
        return nullptr;
    }

    VkDescriptorSet inputDescSet = mInputDescSets[mInputSetCursor % kInputSetRingSize];
    mInputSetCursor++;

    VkDescriptorImageInfo inImgInfo = {};
    inImgInfo.sampler = mSampler;
    inImgInfo.imageView = inputView;
    inImgInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet inWrite = {};
    inWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    inWrite.dstSet = inputDescSet;
    inWrite.dstBinding = 0;
    inWrite.descriptorCount = 1;
    inWrite.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    inWrite.pImageInfo = &inImgInfo;
    mFn.updateDescriptorSets(mDevice, 1, &inWrite, 0, nullptr);

    VkImageMemoryBarrier barriers[1 + YAS_KACA_VK_MAX_SLOTS] = {};
    uint32_t barrierCount = 0;
    auto pushBarrier = [&](VkImage img, VkImageLayout oldLayout) {
        VkImageMemoryBarrier& b = barriers[barrierCount++];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        b.oldLayout = oldLayout;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img;
        b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        b.subresourceRange.baseMipLevel = 0;
        b.subresourceRange.levelCount = 1;
        b.subresourceRange.baseArrayLayer = 0;
        b.subresourceRange.layerCount = 1;
    };

    pushBarrier(inVkInfo.fImage, inVkInfo.fImageLayout);
    for (uint32_t s = 0; s < neededSlots; ++s) {
        if (slotVkInfo[s].fImageLayout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            pushBarrier(slotVkInfo[s].fImage, slotVkInfo[s].fImageLayout);
        }
    }

    mFn.cmdPipelineBarrier(cmd,
                           VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                   VK_PIPELINE_STAGE_TRANSFER_BIT |
                                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                   VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                           0, 0, nullptr, 0, nullptr, barrierCount, barriers);

    static_assert(sizeof(VkRenderPass) == sizeof(uint64_t), "64-bit Vulkan handles required");
    static_assert(sizeof(VkFramebuffer) == sizeof(uint64_t), "64-bit Vulkan handles required");
    static_assert(sizeof(VkPipeline) == sizeof(uint64_t), "64-bit Vulkan handles required");
    static_assert(sizeof(VkDescriptorSet) == sizeof(uint64_t), "64-bit Vulkan handles required");

    YasKacaVkExecCtx execCtx = {};
    execCtx.cmd = reinterpret_cast<void*>(cmd);
    execCtx.pipeline_layout = reinterpret_cast<uint64_t>(mPipelineLayout);
    execCtx.render_pass_discard = reinterpret_cast<uint64_t>(mRenderPassDiscard);
    execCtx.render_pass_load = reinterpret_cast<uint64_t>(mRenderPassLoad);
    for (uint32_t i = 0; i < YAS_KACA_NUM_PIPES; ++i) {
        execCtx.pipelines_src[i] = reinterpret_cast<uint64_t>(mPipelinesSrc[i]);
        execCtx.pipelines_over[i] = reinterpret_cast<uint64_t>(mPipelinesOver[i]);
    }
    execCtx.input_desc_set = reinterpret_cast<uint64_t>(inputDescSet);
    execCtx.input_width = static_cast<uint32_t>(std::max(1, inBeTex.width()));
    execCtx.input_height = static_cast<uint32_t>(std::max(1, inBeTex.height()));
    execCtx.slot_count = neededSlots;
    for (uint32_t s = 0; s < neededSlots; ++s) {
        execCtx.slots[s].framebuffer = reinterpret_cast<uint64_t>(slotEntries[s]->framebuffer);
        execCtx.slots[s].desc_set = reinterpret_cast<uint64_t>(slotEntries[s]->descSet);
        execCtx.slots[s].width = slotEntries[s]->width;
        execCtx.slots[s].height = slotEntries[s]->height;
    }
    execCtx.cmd_begin_render_pass =
            reinterpret_cast<YasKacaPfnCmdBeginRenderPass>(mFn.cmdBeginRenderPass);
    execCtx.cmd_end_render_pass =
            reinterpret_cast<YasKacaPfnCmdEndRenderPass>(mFn.cmdEndRenderPass);
    execCtx.cmd_bind_pipeline = reinterpret_cast<YasKacaPfnCmdBindPipeline>(mFn.cmdBindPipeline);
    execCtx.cmd_set_viewport = reinterpret_cast<YasKacaPfnCmdSetViewport>(mFn.cmdSetViewport);
    execCtx.cmd_set_scissor = reinterpret_cast<YasKacaPfnCmdSetScissor>(mFn.cmdSetScissor);
    execCtx.cmd_bind_descriptor_sets =
            reinterpret_cast<YasKacaPfnCmdBindDescriptorSets>(mFn.cmdBindDescriptorSets);
    execCtx.cmd_push_constants =
            reinterpret_cast<YasKacaPfnCmdPushConstants>(mFn.cmdPushConstants);
    execCtx.cmd_draw = reinterpret_cast<YasKacaPfnCmdDraw>(mFn.cmdDraw);

    const bool ok = (yasvara_kaca_vk_record_passes(&execCtx, &plan) != 0);

    auto* deferred = new DeferredFrameResources{
            mDevice, mFn.destroyImageView, mFn.destroyFramebuffer, inputView, {}, {}};
    if (!mPendingRetire.empty()) {
        deferred->retiredFramebuffers.reserve(mPendingRetire.size());
        deferred->retiredViews.reserve(mPendingRetire.size());
        for (const RetiredSlot& retired : mPendingRetire) {
            if (retired.framebuffer != VK_NULL_HANDLE) {
                deferred->retiredFramebuffers.push_back(retired.framebuffer);
            }
            if (retired.view != VK_NULL_HANDLE) {
                deferred->retiredViews.push_back(retired.view);
            }
        }
        mPendingRetire.clear();
    }
    GrDirectContexts::EndVulkanExternalRecording(grCtx.get(), destroyDeferredFrameResources,
                                                 deferred);

    GrBackendTextures::SetVkImageLayout(&inBeTex, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    if (!ok) {
        return nullptr;
    }
    for (uint32_t s = 0; s < neededSlots; ++s) {
        GrBackendTextures::SetVkImageLayout(&slotBeTex[s],
                                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    if (outCrispGlass && plan.has_crisp_glass != 0 &&
        YAS_KACA_VK_CRISP_SLOT < neededSlots && surfaces[YAS_KACA_VK_CRISP_SLOT]) {
        *outCrispGlass = surfaces[YAS_KACA_VK_CRISP_SLOT]->makeTemporaryImage();
    }
    return surfaces[0]->makeTemporaryImage();
}

} // namespace skia
} // namespace renderengine
} // namespace android
