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

#include <atomic>

namespace android::renderengine::skia {

using base::StringAppendF;
using uirenderer::skiapipeline::ShaderCache;

std::unique_ptr<GaneshVkRenderEngine> GaneshVkRenderEngine::create(
        const RenderEngineCreationArgs& args) {
    std::unique_ptr<GaneshVkRenderEngine> engine(new GaneshVkRenderEngine(args));
    engine->ensureContextsCreated();

    if (getVulkanInterface(false).isInitialized()) {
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
    VulkanInterface& vulkanInterface;
    VkSemaphore semaphore;
    std::atomic<int> refs{2};
    std::atomic<bool> recyclable{false};

    void unref() {
        if (refs.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            if (recyclable.load(std::memory_order_acquire)) {
                vulkanInterface.releaseExportableSemaphore(semaphore);
            } else {
                vulkanInterface.destroySemaphore(semaphore);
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
        VulkanInterface& vulkanInterface) {
    auto driverVersion = vulkanInterface.driverVersion();
    GrContextOptions::PersistentCache& cache =
            ganeshPersistentCache(&driverVersion, sizeof(driverVersion));
    return SkiaGpuContext::MakeVulkan_Ganesh(
        vulkanInterface.createSkiaVulkanBackendContext(/*threadSafeVMA=*/false),
        cache);
}

void GaneshVkRenderEngine::waitFenceImpl(SkiaGpuContext* context, base::borrowed_fd fenceFd) {
    if (fenceFd.get() < 0) return;

    const int dupedFd = dup(fenceFd.get());
    if (dupedFd < 0) {
        ALOGE("failed to create duplicate fence fd: %d", dupedFd);
        sync_wait(fenceFd.get(), -1);
        return;
    }

    base::unique_fd fenceDup(dupedFd);
    VkSemaphore waitSemaphore =
            getVulkanInterface(isProtected()).importSemaphoreFromSyncFd(fenceDup.release());
    GrBackendSemaphore beSemaphore = GrBackendSemaphores::MakeVk(waitSemaphore);
    constexpr bool kDeleteAfterWait = true;
    context->grDirectContext()->wait(1, &beSemaphore, kDeleteAfterWait);
}

base::unique_fd GaneshVkRenderEngine::flushAndSubmit(SkiaGpuContext* context,
                                                     sk_sp<SkSurface> dstSurface) {
    sk_sp<GrDirectContext> grContext = context->grDirectContext();

    VulkanInterface& vi = getVulkanInterface(isProtected());
    VkSemaphore semaphore = vi.createExportableSemaphore();
    GrBackendSemaphore backendSemaphore = GrBackendSemaphores::MakeVk(semaphore);

    GrFlushInfo flushInfo;
    ExportableSemaphoreRef* semaphoreRef = nullptr;
    if (semaphore != VK_NULL_HANDLE) {
        semaphoreRef = new ExportableSemaphoreRef{vi, semaphore};
        flushInfo.fNumSemaphores = 1;
        flushInfo.fSignalSemaphores = &backendSemaphore;
        flushInfo.fFinishedProc = unref_semaphore;
        flushInfo.fFinishedContext = semaphoreRef;
    }
    auto slice = panopticon::slice(panopticon::SliceType::CG_Skia_submit);
    GrSemaphoresSubmitted submitted = dstSurface ? grContext->flush(dstSurface.get(), flushInfo)
                                                 : grContext->flush(flushInfo);
    const bool submitOk = grContext->submit(GrSyncCpu::kNo);
    int drawFenceFd = -1;
    if (semaphore != VK_NULL_HANDLE) {
        if (submitOk && GrSemaphoresSubmitted::kYes == submitted) {
            drawFenceFd = vi.exportSemaphoreSyncFd(semaphore);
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

void GaneshVkRenderEngine::appendBackendSpecificInfoToDump(std::string& result) {
    StringAppendF(&result, "\n ------------RE Vulkan (Ganesh)----------\n");
    SkiaVkRenderEngine::appendBackendSpecificInfoToDump(result);
}

} // namespace android::renderengine::skia
