/*
 * SPDX-FileCopyrightText: The Yasvara Project
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <SkImage.h>
#include <SkSurface.h>
#include <vulkan/vulkan.h>

#include <cstdint>
#include <mutex>
#include <vector>

#include "../compat/SkiaGpuContext.h"
#include "yasvara_compositor_ffi.h"
#include "yasvara_kaca_ffi.h"

namespace android {
namespace renderengine {
namespace skia {

class VulkanDevice;

/**
 * Stage 2 `re-vk` Direct Vulkan 1.3 Fullscreen-Triangle Dual-Kawase Blur Executor (`SPEC-0059`).
 *
 * Consumes a zero-allocation `YasVkBlurPlan` computed by `#![no_std]` Rust (`yasvara_compositor`)
 * and records all downsample + upsample passes INLINE into Skia Ganesh's active primary
 * `VkCommandBuffer` (`GrDirectContexts::BeginVulkanExternalRecording`) — zero extra
 * `vkQueueSubmit` / KGSL ioctls per frame, zero per-pass Skia `GrSkSLFP`/`GrVkOpsRenderPass`
 * overhead, and native Adreno TBDR `LOAD_OP_DONT_CARE` tile execution.
 *
 * Runtime kill-switch: `persist.yasvara.re.vk_blur` (default 1; set 0 for instant Skia fallback).
 */
class VkKawaseBlur {
public:
    VkKawaseBlur() = default;
    ~VkKawaseBlur();

    VkKawaseBlur(const VkKawaseBlur&) = delete;
    VkKawaseBlur& operator=(const VkKawaseBlur&) = delete;

    // Lock-free cached property check (`persist.yasvara.re.vk_blur`, default true).
    static bool isEnabled();

    // Executes `plan` from `input` across `surfaces[0..plan.max_slot]`, returning
    // `surfaces[0]->makeTemporaryImage()` on success or `nullptr` if caller must fall back to Skia.
    sk_sp<SkImage> execute(SkiaGpuContext* context, const sk_sp<SkImage>& input,
                           const sk_sp<SkSurface>* surfaces, uint32_t surfaceCount,
                           const YasVkBlurPlan& plan);

    // Pure-Rust Kaca dual-output Vulkan 1.3 executor: invokes `yasvara_kaca_vk_record_passes()`
    // directly into Skia Ganesh's active primary VkCommandBuffer, outputting BOTH the lush L1
    // backdrop bokeh (return value) AND the dedicated 9-tap crisp optical glass buffer (`slot 4`)
    // into `outCrispGlass`.
    sk_sp<SkImage> executeKacaRust(SkiaGpuContext* context, const sk_sp<SkImage>& input,
                                   const sk_sp<SkSurface>* surfaces, uint32_t surfaceCount,
                                   const YasKacaVkPlan& plan, sk_sp<SkImage>* outCrispGlass);

    // Retires cached VkImageView/VkFramebuffer wrappers for deferred GPU-safe destruction
    // when preallocated AHardwareBuffer surfaces are destroyed/reallocated.
    void invalidateSlotCache();

    // Releases all Vulkan objects safely before VkDevice teardown.
    void teardown();

private:
    static constexpr uint32_t kInputSetRingSize = 128;
    static constexpr uint32_t kMaxCachedSlots = 32;
    static constexpr uint32_t kSlotDescSetRingSize = 128;
    static constexpr uint32_t kNumShaders = YAS_KACA_NUM_PIPES;

    struct RetiredSlot {
        VkFramebuffer framebuffer = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
    };

    struct PushConstants {
        float uv_scale_x;
        float uv_scale_y;
        float uv_bias_x;
        float uv_bias_y;
        float clamp_min_x;
        float clamp_min_y;
        float clamp_max_x;
        float clamp_max_y;
        float step_scale_x;
        float step_scale_y;
        float inv_src_w;
        float inv_src_h;
        float cross_fade;
        float weighted_fade;
        float pad0;
        float pad1;
    };
    static_assert(sizeof(PushConstants) == 64, "PushConstants must be 64 bytes");

    struct CachedSlot {
        VkImage image = VK_NULL_HANDLE;
        uint32_t width = 0;
        uint32_t height = 0;
        VkImageView view = VK_NULL_HANDLE;
        VkFramebuffer framebuffer = VK_NULL_HANDLE;
        VkDescriptorSet descSet = VK_NULL_HANDLE; // Preallocated once at init
    };

    struct VkFuncs {
        PFN_vkDeviceWaitIdle deviceWaitIdle = nullptr;
        PFN_vkCreateSampler createSampler = nullptr;
        PFN_vkDestroySampler destroySampler = nullptr;
        PFN_vkCreateDescriptorSetLayout createDescriptorSetLayout = nullptr;
        PFN_vkDestroyDescriptorSetLayout destroyDescriptorSetLayout = nullptr;
        PFN_vkCreateDescriptorPool createDescriptorPool = nullptr;
        PFN_vkDestroyDescriptorPool destroyDescriptorPool = nullptr;
        PFN_vkAllocateDescriptorSets allocateDescriptorSets = nullptr;
        PFN_vkUpdateDescriptorSets updateDescriptorSets = nullptr;
        PFN_vkCreatePipelineLayout createPipelineLayout = nullptr;
        PFN_vkDestroyPipelineLayout destroyPipelineLayout = nullptr;
        PFN_vkCreateRenderPass createRenderPass = nullptr;
        PFN_vkDestroyRenderPass destroyRenderPass = nullptr;
        PFN_vkCreateShaderModule createShaderModule = nullptr;
        PFN_vkDestroyShaderModule destroyShaderModule = nullptr;
        PFN_vkCreatePipelineCache createPipelineCache = nullptr;
        PFN_vkDestroyPipelineCache destroyPipelineCache = nullptr;
        PFN_vkCreateGraphicsPipelines createGraphicsPipelines = nullptr;
        PFN_vkDestroyPipeline destroyPipeline = nullptr;
        PFN_vkCreateImageView createImageView = nullptr;
        PFN_vkDestroyImageView destroyImageView = nullptr;
        PFN_vkCreateFramebuffer createFramebuffer = nullptr;
        PFN_vkDestroyFramebuffer destroyFramebuffer = nullptr;
        PFN_vkCmdPipelineBarrier cmdPipelineBarrier = nullptr;
        PFN_vkCmdBeginRenderPass cmdBeginRenderPass = nullptr;
        PFN_vkCmdEndRenderPass cmdEndRenderPass = nullptr;
        PFN_vkCmdBindPipeline cmdBindPipeline = nullptr;
        PFN_vkCmdSetViewport cmdSetViewport = nullptr;
        PFN_vkCmdSetScissor cmdSetScissor = nullptr;
        PFN_vkCmdBindDescriptorSets cmdBindDescriptorSets = nullptr;
        PFN_vkCmdPushConstants cmdPushConstants = nullptr;
        PFN_vkCmdDraw cmdDraw = nullptr;
    };

    bool ensureInitializedLocked(VulkanDevice* vd);
    void teardownLocked();
    void clearSlotCacheLocked();
    CachedSlot* getOrCreateSlotLocked(VkImage image, uint32_t width, uint32_t height);
    VkPipeline pipelineFor(uint8_t shader, uint8_t blendSrcOver) const;

    std::mutex mMutex;
    VulkanDevice* mVkDevice = nullptr;
    VkDevice mDevice = VK_NULL_HANDLE;
    uint32_t mQueueFamilyIndex = 0;
    bool mInitialized = false;
    bool mInitFailed = false;
    VkFuncs mFn;

    VkSampler mSampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout mDescSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool mDescPool = VK_NULL_HANDLE;
    VkPipelineLayout mPipelineLayout = VK_NULL_HANDLE;
    VkRenderPass mRenderPassDiscard = VK_NULL_HANDLE; // kSrc (LOAD_OP_DONT_CARE)
    VkRenderPass mRenderPassLoad = VK_NULL_HANDLE;    // kSrcOver (LOAD_OP_LOAD)
    VkPipelineCache mPipelineCache = VK_NULL_HANDLE;
    VkPipeline mPipelinesSrc[kNumShaders] = {};
    VkPipeline mPipelinesOver[kNumShaders] = {};

    VkDescriptorSet mInputDescSets[kInputSetRingSize] = {};
    uint32_t mInputSetCursor = 0;
    VkDescriptorSet mSlotDescSets[kSlotDescSetRingSize] = {};
    uint32_t mSlotDescSetCursor = 0;
    CachedSlot mSlotCache[kMaxCachedSlots] = {};
    uint32_t mSlotEvictCursor = 0;
    std::vector<RetiredSlot> mPendingRetire;
};

} // namespace skia
} // namespace renderengine
} // namespace android
