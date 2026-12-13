/*
 * Copyright 2024 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "GaneshVkRenderEngine.h"

#include "ShaderCache.h"

#include <include/gpu/ganesh/vk/GrVkBackendSemaphore.h>

#include <android-base/stringprintf.h>
#include <common/Panopticon.h>

#include <common/trace.h>
#include <log/log_main.h>
#include <sync/sync.h>
#include <vulkan/vulkan_core.h>

#include <atomic>

namespace android::renderengine::skia {

using base::StringAppendF;

std::unique_ptr<GaneshVkRenderEngine> GaneshVkRenderEngine::create(
        const RenderEngineCreationArgs& args) {
    std::unique_ptr<GaneshVkRenderEngine> engine(new GaneshVkRenderEngine(args));
    engine->ensureContextsCreated();

    if (engine->getVulkanDevice(false).isInitialized()) {
        ALOGD("GaneshVkRenderEngine::%s: successfully initialized GaneshVkRenderEngine", __func__);
        return engine;
    } else {
        ALOGE("GaneshVkRenderEngine::%s: could not create GaneshVkRenderEngine. "
              "Likely insufficient Vulkan support",
              __func__);
        return {};
    }
}

namespace {
struct ExportableSemaphoreRef {
    VulkanDevice& vulkanDevice;
    VkSemaphore semaphore;
    std::atomic<int> refs{2};
    std::atomic<bool> recyclable{false};

    void unref() {
        if (refs.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            if (recyclable.load(std::memory_order_acquire)) {
                vulkanDevice.releaseExportableSemaphore(semaphore);
            } else {
                vulkanDevice.destroySemaphore(semaphore);
            }
            delete this;
        }
    }
};
} // namespace

// Ganesh-specific function signature for fFinishedProc callback.
static void unref_semaphore(void* semaphore) {
    auto* info = reinterpret_cast<ExportableSemaphoreRef*>(semaphore);
    info->unref();
}

std::unique_ptr<SkiaGpuContext> GaneshVkRenderEngine::createContext(
        VulkanDevice& vulkanDevice, bool makeProtected) {
    auto driverVersion = vulkanDevice.driverVersion();
    GrContextOptions::PersistentCache& cache =
            ganeshPersistentCache(&driverVersion, sizeof(driverVersion));
    return SkiaGpuContext::MakeVulkan_Ganesh(
        vulkanDevice.createSkiaVulkanBackendContext(/*threadSafeVMA=*/false, makeProtected), cache);
}

void GaneshVkRenderEngine::waitFenceImpl(SkiaGpuContext* context, base::borrowed_fd fenceFd,
                                         const ftl::Flags<DrawingOptions> /*options*/) {
    VkSemaphore waitSemaphore = importSemaphoreOrSyncWait(getVulkanDevice(context), fenceFd);
    if (waitSemaphore != VK_NULL_HANDLE) {
        GrBackendSemaphore beSemaphore = GrBackendSemaphores::MakeVk(waitSemaphore);
        constexpr bool kDeleteAfterWait = true;
        context->grDirectContext()->wait(1, &beSemaphore, kDeleteAfterWait);
    }
}

base::expected<base::unique_fd, status_t> GaneshVkRenderEngine::flushAndSubmit(
        SkiaGpuContext* context, const std::string& /*outputName*/,
        const ftl::Flags<DrawingOptions> /*options*/) {
    sk_sp<GrDirectContext> grContext = context->grDirectContext();
    VulkanDevice& vulkanDevice = getVulkanDevice(isProtected());

    // Ensures previously collected (non-zero) memory stats are present in traces.
    // Specifically called *before* other non-trivial submit work to establish a baseline, so that
    // subsequent incremental changes can be correlated against trace slices. Always trace stats for
    // both contexts (if supported), as unfreed remnants of e.g. past protected usage may still be
    // contributing to memory usage.
    getVulkanDevice(/*protectedContext=*/false).traceMemoryStats();
    if (supportsProtectedContent()) {
        getVulkanDevice(/*protectedContext=*/true).traceMemoryStats();
    }

    VkSemaphore semaphore = vulkanDevice.createExportableSemaphore();
    GrBackendSemaphore backendSemaphore = GrBackendSemaphores::MakeVk(semaphore);

    GrFlushInfo flushInfo;
    ExportableSemaphoreRef* semaphoreRef = nullptr;
    if (semaphore != VK_NULL_HANDLE) {
        semaphoreRef = new ExportableSemaphoreRef{vulkanDevice, semaphore};
        flushInfo.fNumSemaphores = 1;
        flushInfo.fSignalSemaphores = &backendSemaphore;
        flushInfo.fFinishedProc = unref_semaphore;
        flushInfo.fFinishedContext = semaphoreRef;
    }
    GrSemaphoresSubmitted submitted;
    {
        SFTRACE_NAME("flush context");
        auto slice = panopticon::slice(panopticon::SliceType::CG_Skia_flush);
        submitted = grContext->flush(flushInfo);
    }
    bool submitOk = false;
    {
        auto slice = panopticon::slice(panopticon::SliceType::CG_Skia_submit);
        submitOk = grContext->submit(GrSyncCpu::kNo);
    }
    int drawFenceFd = -1;
    if (semaphore != VK_NULL_HANDLE) {
        if (submitOk && GrSemaphoresSubmitted::kYes == submitted) {
            drawFenceFd = vulkanDevice.exportSemaphoreSyncFd(semaphore);
            // SYNC_FD export has transference semantics, resetting the semaphore payload
            // once GPU work completes, so it is safe to recycle once both refs drop.
            semaphoreRef->recyclable.store(drawFenceFd >= 0, std::memory_order_release);
        } else if (submitOk && GrSemaphoresSubmitted::kNo == submitted) {
            semaphoreRef->recyclable.store(true, std::memory_order_release);
        } else {
            semaphoreRef->recyclable.store(false, std::memory_order_release);
        }
        // Now that drawFenceFd has been created, we can release our reference to this semaphore
        flushInfo.fFinishedProc(semaphoreRef);
    }
    base::unique_fd res(drawFenceFd);
    ShaderCache::get(SkiaBackend::Ganesh).onGaneshVkFrameFlushed(grContext.get());
    return res;
}

void GaneshVkRenderEngine::appendBackendSpecificInfoToDump(std::string& result,
                                                           const ftl::Flags<DumpOptions> options) {
    StringAppendF(&result, "\n ------------RE Vulkan (Ganesh)----------\n");
    SkiaVkRenderEngine::appendBackendSpecificInfoToDump(result, options);
}

} // namespace android::renderengine::skia
