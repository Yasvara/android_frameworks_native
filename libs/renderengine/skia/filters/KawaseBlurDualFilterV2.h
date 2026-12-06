/*
 * Copyright 2025 The Android Open Source Project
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

#pragma once

#include <SkCanvas.h>
#include <SkImage.h>
#include <SkRuntimeEffect.h>
#include <SkSurface.h>
#include "BlurFilter.h"

#include "../AutoBackendTexture.h"
#include "RuntimeEffectManager.h"
#include "VkKawaseBlur.h"
#include "ui/Size.h"

namespace android {
namespace renderengine {
namespace skia {

using android::hardware::graphics::common::V1_2::BufferUsage;

/**
 * This is an implementation of a Kawase blur with dual-filtering passes, as described in here:
 * https://community.arm.com/cfs-file/__key/communityserver-blogs-components-weblogfiles/00-00-00-20-66/siggraph2015_2D00_mmg_2D00_marius_2D00_slides.pdf
 * https://community.arm.com/cfs-file/__key/communityserver-blogs-components-weblogfiles/00-00-00-20-66/siggraph2015_2D00_mmg_2D00_marius_2D00_notes.pdf
 * It uses fixed blur radii in the downsampling passes to minimize aliasing, and dynamic radii
 * in the upsampling passes to produce sufficiently smooth blurs and support animation.
 *
 * Yasvara Kaca Engine extension: when a Kaca archetype is active, dispatches the zero-drift
 * ceil-halved C1 Dual-Kawase R8 pyramid (planned by `libyasvara_kaca_rs`) ending at half-res
 * L=1 (0.5x) with hardware `kSrcOver` Hermite inter-octave blending. When Stock AOSP is active,
 * runs the upstream path with 1 relaxed atomic check and 0 extra allocations.
 */
class KawaseBlurDualFilterV2 : public BlurFilter {
public:
    static constexpr int kMaxSurfaces = 4;
    static constexpr float kInverseInputScale = 1.0f / kInputScale;
    static constexpr float kScales[kMaxSurfaces] = {1 * kInverseInputScale, 2 * kInverseInputScale,
                                                    4 * kInverseInputScale, 8 * kInverseInputScale};

    explicit KawaseBlurDualFilterV2(RuntimeEffectManager& effectManager);
    virtual ~KawaseBlurDualFilterV2();

    // Execute blur, saving it to a texture
    sk_sp<SkImage> generateTemporaryImage(SkiaGpuContext* context, const DisplaySettings& display,
                                          const uint32_t radius, const sk_sp<SkImage> blurInput,
                                          const SkRect& blurRect) const override;

    float getOutputInverseScale() const override { return mLastOutputInvScale; }

    bool areBuffersPreallocated(const SkiaGpuContext* context, ui::Size displaySize) const override;
    // Note: the buffer preallocation code path is never enabled for the unprotected context on
    // GaneshGL due to performance reasons (nuance around texture copying logic for wrapped AHBs).
    // It can be enabled for the protected context on GaneshGL for memory savings, as protected
    // memory is extremely limited.
    void preallocateBuffers(SkiaGpuContext* context, ui::Size size) override;

    void markPrimaryOutputCached() const override;
    bool preservePrimaryOutputForSecondaryPass(SkiaGpuContext* context,
                                               const DisplaySettings& display) const override;

private:
    struct UpSampleLayout {
        size_t uniformBytes = 0;
        size_t blurOffsetOff = 0;
        size_t crossFadeOff = 0;
        size_t weightedCrossFadeOff = 0;
        bool valid = false;
    };

    struct KacaPassLayout {
        size_t uniformBytes = 0;
        size_t offsetOff = 0;
        size_t clampMaxOff = 0;
        size_t crossFadeOff = 0;
        size_t weightedCrossFadeOff = 0;
        bool valid = false;
    };

    static constexpr uint64_t kUnprotectedUsageFlags =
            BufferUsage::GPU_RENDER_TARGET | BufferUsage::GPU_TEXTURE;
    static constexpr uint64_t kProtectedUsageFlags =
            kUnprotectedUsageFlags | BufferUsage::PROTECTED;

    sk_sp<SkRuntimeEffect> mQuarterResDownSampleBlurEffect;
    sk_sp<SkRuntimeEffect> mHalfResDownSampleBlurEffect;
    sk_sp<SkRuntimeEffect> mUpSampleBlurEffect;

    // Prewarmed Yasvara Kaca zero-drift R8 Dual-Kawase pyramid effects.
    sk_sp<SkRuntimeEffect> mKacaDownEffect;
    sk_sp<SkRuntimeEffect> mKacaUpEffect;

    UpSampleLayout mUpSampleLayout;
    KacaPassLayout mKacaDownLayout;
    KacaPassLayout mKacaUpLayout;

    mutable float mLastOutputInvScale = kInverseInputScale;
    mutable bool mLastOutputWasKaca = false;
    mutable bool mPrimaryOutputPinned = false;
    mutable bool mPinnedOutputWasKaca = false;

    mutable AutoBackendTexture::CleanupManager mTextureCleanupMgr GUARDED_BY(mRenderingMutex);
    // Mutex guarding rendering operations, so that internal state related to
    // rendering that is potentially modified by multiple threads is guaranteed thread-safe.
    mutable std::mutex mRenderingMutex;
    mutable std::shared_ptr<AutoBackendTexture::LocalRef> mUnprotectedTextures[kMaxSurfaces];
    mutable std::shared_ptr<AutoBackendTexture::LocalRef> mUnprotectedAuxTexture;
    std::shared_ptr<AutoBackendTexture::LocalRef> mProtectedTextures[kMaxSurfaces];
    ui::Size mUnprotectedDisplaySize;
    ui::Size mProtectedDisplaySize;

    // Lazily preallocated ceil-halved L1..L4 surfaces (0.5x..0.0625x) for Graphite/protected Kaca.
    mutable std::shared_ptr<AutoBackendTexture::LocalRef> mKacaUnprotectedTextures[kMaxSurfaces];
    mutable std::shared_ptr<AutoBackendTexture::LocalRef> mKacaUnprotectedAuxTexture;
    mutable std::shared_ptr<AutoBackendTexture::LocalRef> mKacaProtectedTextures[kMaxSurfaces];
    mutable ui::Size mKacaUnprotectedDisplaySize;
    mutable ui::Size mKacaProtectedDisplaySize;

    // Stage 2 re-vk Rust-planned direct Vulkan 1.3 Dual-Kawase blur executor (unprotected Ganesh).
    mutable std::unique_ptr<VkKawaseBlur> mVkBlur;

    sk_sp<SkImage> generateKacaTemporaryImage(SkiaGpuContext* context,
                                              const DisplaySettings& display,
                                              const uint32_t blurRadius,
                                              const sk_sp<SkImage>& input,
                                              const SkRect& blurRect,
                                              const YasKacaConfig& cfg) const;

    void ensureKacaPreallocatedLocked(SkiaGpuContext* context, ui::Size size) const
            REQUIRES(mRenderingMutex);

    std::shared_ptr<AutoBackendTexture::LocalRef> allocAuxTextureLocked(
            SkiaGpuContext* context, int32_t w, int32_t h, const char* name) const
            REQUIRES(mRenderingMutex);

    void kacaPassInto(const sk_sp<SkSurface>& drawSurface, sk_sp<SkShader> input,
                      const SkMatrix& localMatrix, float offset, float clampMaxX, float clampMaxY,
                      float alpha, bool isUpsample) const;

    void blurInto(const sk_sp<SkSurface>& drawSurface, const int destWidth,
                  const sk_sp<SkImage>& readImage, const SkIRect& srcRect,
                  const bool inputEdgesNeedClamp, const float radius, const float alpha,
                  const sk_sp<SkRuntimeEffect>&) const;

    void blurInto(const sk_sp<SkSurface>& drawSurface, const sk_sp<SkShader> input,
                  const SkIRect& srcRect, const SkMatrix& srcRectToInputMatrix,
                  const bool inputEdgesNeedClamp, const float radius, const float alpha,
                  const sk_sp<SkRuntimeEffect>&) const;
};

} // namespace skia
} // namespace renderengine
} // namespace android
