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

#define ATRACE_TAG ATRACE_TAG_GRAPHICS

#include "KawaseBlurDualFilterV2.h"

#include <SkAlphaType.h>
#include <SkBlendMode.h>
#include <SkCanvas.h>
#include <SkColorType.h>
#include <SkData.h>
#include <SkImage.h>
#include <SkImageInfo.h>
#include <SkM44.h>
#include <SkPaint.h>
#include <SkRRect.h>
#include <SkRect.h>
#include <SkRuntimeEffect.h>
#include <SkShader.h>
#include <SkSize.h>
#include <SkString.h>
#include <SkSurface.h>
#include <SkTileMode.h>
#include <common/ThreadStateCrashLogger.h>
#include <common/trace.h>
#include <include/gpu/GpuTypes.h>
#include <include/gpu/ganesh/GrDirectContext.h>
#include <include/gpu/ganesh/GrTypes.h>
#include <include/gpu/ganesh/SkSurfaceGanesh.h>
#include <log/log.h>

#include <android-base/properties.h>
#include <common/FlagManager.h>

#include <cstring>
#include "RuntimeEffectManager.h"
#include "renderengine/RenderEngine.h"
#include "yasvara_compositor_ffi.h"

namespace android {
namespace renderengine {
namespace skia {

// Samples each vertex of a diamond using a total of 4 samples.
// This shader is used for the initial 4x down-sampling pass, with the sampling offset
// handpicked to minimize aliasing.

const SkString kEffectSource_KawaseBlurDualFilterV2_QuarterResDownSampleBlurEffect(R"(
    uniform shader child;

    const float2 STEP_0 = float2( 0.25, 0.25);
    const float2 STEP_1 = float2( 0.25, -0.25);
    const float2 STEP_2 = float2(-0.25, -0.25);
    const float2 STEP_3 = float2(-0.25, 0.25);

    half4 main(float2 xy) {
        half3 c = child.eval(xy + STEP_0).rgb;
        c += child.eval(xy + STEP_1).rgb;
        c += child.eval(xy + STEP_2).rgb;
        c += child.eval(xy + STEP_3).rgb;

        return half4(c * 0.25, 1.0);
    }
)");

// Samples each vertex of a diamond plus the center pixel, using a total of 5 samples.
// This shader is used for the 2x down-sampling passes after the initial pass.
const SkString kEffectSource_KawaseBlurDualFilterV2_HalfResDownSampleBlurEffect(R"(
    uniform shader child;

    const float2 STEP_0 = float2( 0.5, 0.5);
    const float2 STEP_1 = float2( 0.5, -0.5);
    const float2 STEP_2 = float2(-0.5, -0.5);
    const float2 STEP_3 = float2(-0.5, 0.5);

    half4 main(float2 xy) {
        half3 c = child.eval(xy).rgb * 4.0;
        c += child.eval(xy + STEP_0).rgb;
        c += child.eval(xy + STEP_1).rgb;
        c += child.eval(xy + STEP_2).rgb;
        c += child.eval(xy + STEP_3).rgb;

        return half4(c * 0.125, 1.0);
    }
)");

// A shader to sample each vertex of a unit regular heptagon, plus the original fragment
// coordinate, using a total of 8 samples.
const SkString kEffectSource_KawaseBlurDualFilterV2_UpSampleBlurEffect(R"(
    uniform shader child;
    uniform float in_blurOffset;
    uniform float in_crossFade;
    uniform float in_weightedCrossFade;

    const float2 STEP_0 = float2( 1.0, 0.0);
    const float2 STEP_1 = float2( 0.623489802,  0.781831482);
    const float2 STEP_2 = float2(-0.222520934,  0.974927912);
    const float2 STEP_3 = float2(-0.900968868,  0.433883739);
    const float2 STEP_4 = float2( 0.900968868, -0.433883739);
    const float2 STEP_5 = float2(-0.222520934, -0.974927912);
    const float2 STEP_6 = float2(-0.623489802, -0.781831482);

    half4 main(float2 xy) {
        half3 c = child.eval(xy).rgb;

        c += child.eval(xy + STEP_0 * in_blurOffset).rgb;
        c += child.eval(xy + STEP_1 * in_blurOffset).rgb;
        c += child.eval(xy + STEP_2 * in_blurOffset).rgb;
        c += child.eval(xy + STEP_3 * in_blurOffset).rgb;
        c += child.eval(xy + STEP_4 * in_blurOffset).rgb;
        c += child.eval(xy + STEP_5 * in_blurOffset).rgb;
        c += child.eval(xy + STEP_6 * in_blurOffset).rgb;

        return half4(c * in_weightedCrossFade, in_crossFade);
    }
)");

// ── Yasvara Kaca R8 Zero-Drift Dual-Kawase Pyramid Shaders (FP16 ALU) ───────────────────────
// 5-tap exact 2.0x downsample with sub-texel clamp (W0 - 0.5) / 2^l to prevent odd-octave UV drift
// and unused-padding bleed on preallocated ceil-halved textures.
const SkString kEffectSource_KacaDualFilter_DownSampleEffect(R"(
    uniform shader child;
    uniform float in_offset;
    uniform float2 in_clampMax;

    half4 main(float2 xy) {
        float2 uv = xy * 2.0;
        float2 d = float2(in_offset);
        float2 lo = float2(0.5);
        half3 c = child.eval(clamp(uv, lo, in_clampMax)).rgb * half(4.0);
        c += child.eval(clamp(uv - d, lo, in_clampMax)).rgb;
        c += child.eval(clamp(uv + d, lo, in_clampMax)).rgb;
        c += child.eval(clamp(uv + float2(d.x, -d.y), lo, in_clampMax)).rgb;
        c += child.eval(clamp(uv + float2(-d.x, d.y), lo, in_clampMax)).rgb;
        return half4(c * half(0.125), half(1.0));
    }
)");

// 8-tap tent exact 0.5x upsample with precomputed weighted crossfade so the final L_high pass
// blends directly onto L_low via hardware SkBlendMode::kSrcOver (saves 1 FBO + 1 full GPU pass!).
const SkString kEffectSource_KacaDualFilter_UpSampleEffect(R"(
    uniform shader child;
    uniform float in_offset;
    uniform float2 in_clampMax;
    uniform float in_crossFade;
    uniform float in_weightedCrossFade;

    half4 main(float2 xy) {
        float2 uv = xy * 0.5;
        float2 d = float2(0.5 * in_offset);
        float2 d2 = d * 2.0;
        float2 lo = float2(0.5);

        half3 c = child.eval(clamp(uv + float2(-d2.x, 0.0), lo, in_clampMax)).rgb;
        c += child.eval(clamp(uv + float2( d2.x, 0.0), lo, in_clampMax)).rgb;
        c += child.eval(clamp(uv + float2(0.0, -d2.y), lo, in_clampMax)).rgb;
        c += child.eval(clamp(uv + float2(0.0,  d2.y), lo, in_clampMax)).rgb;
        c += child.eval(clamp(uv + float2(-d.x,  d.y), lo, in_clampMax)).rgb * half(2.0);
        c += child.eval(clamp(uv + float2( d.x,  d.y), lo, in_clampMax)).rgb * half(2.0);
        c += child.eval(clamp(uv + float2(-d.x, -d.y), lo, in_clampMax)).rgb * half(2.0);
        c += child.eval(clamp(uv + float2( d.x, -d.y), lo, in_clampMax)).rgb * half(2.0);

        return half4(c * half(in_weightedCrossFade), half(in_crossFade));
    }
)");

namespace {
// Ganesh Vulkan natively supports preallocated AHardwareBuffer render targets (same path already
// used for protected contexts), eliminating per-frame Budgeted::kNo vkAllocateMemory + kernel
// unmap_page_range churn. Only legacy GaneshGL stays non-preallocated.
bool supportsPreallocatedBlurBuffers(const SkiaGpuContext* context) {
    if (context->supportsProtectedContent() ||
        context->getBackend_onlyUseForCriticalWorkarounds() ==
                RenderEngine::SkiaBackend::Graphite) {
        return true;
    }
    auto gr = const_cast<SkiaGpuContext*>(context)->grDirectContext();
    return gr != nullptr && gr->backend() == GrBackendApi::kVulkan;
}
} // namespace

KawaseBlurDualFilterV2::KawaseBlurDualFilterV2(RuntimeEffectManager& effectManager,
                                               const SkiaCapture& capture,
                                               AutoBackendTexture::CleanupManager& cleanupMgr)
      : BlurFilter(effectManager),
        mTextureCleanupMgr(cleanupMgr),
        mCapture(capture),
        mVkBlur(std::make_unique<VkKawaseBlur>()) {
    mQuarterResDownSampleBlurEffect =
            effectManager.mKnownEffects[kKawaseBlurDualFilterV2_QuarterResDownSampleBlurEffect];
    mHalfResDownSampleBlurEffect =
            effectManager.mKnownEffects[kKawaseBlurDualFilterV2_HalfResDownSampleBlurEffect];
    mUpSampleBlurEffect = effectManager.mKnownEffects[kKawaseBlurDualFilterV2_UpSampleBlurEffect];
    mKacaDownEffect = effectManager.mKnownEffects[kKacaDualFilter_DownSampleEffect];
    mKacaUpEffect = effectManager.mKnownEffects[kKacaDualFilter_UpSampleEffect];

    auto resolveUniform = [](const sk_sp<SkRuntimeEffect>& fx, std::string_view name,
                             size_t& outOff) -> bool {
        const auto* u = fx ? fx->findUniform(name) : nullptr;
        if (!u) return false;
        outOff = u->offset;
        return true;
    };

    if (mUpSampleBlurEffect && mUpSampleBlurEffect->uniformSize() <= 32 &&
        mUpSampleBlurEffect->children().size() == 1) {
        mUpSampleLayout.uniformBytes = mUpSampleBlurEffect->uniformSize();
        mUpSampleLayout.valid =
                resolveUniform(mUpSampleBlurEffect, "in_blurOffset",
                               mUpSampleLayout.blurOffsetOff) &&
                resolveUniform(mUpSampleBlurEffect, "in_crossFade",
                               mUpSampleLayout.crossFadeOff) &&
                resolveUniform(mUpSampleBlurEffect, "in_weightedCrossFade",
                               mUpSampleLayout.weightedCrossFadeOff);
    }
    if (mKacaDownEffect && mKacaDownEffect->uniformSize() <= 32 &&
        mKacaDownEffect->children().size() == 1) {
        mKacaDownLayout.uniformBytes = mKacaDownEffect->uniformSize();
        mKacaDownLayout.valid =
                resolveUniform(mKacaDownEffect, "in_offset", mKacaDownLayout.offsetOff) &&
                resolveUniform(mKacaDownEffect, "in_clampMax", mKacaDownLayout.clampMaxOff);
    }
    if (mKacaUpEffect && mKacaUpEffect->uniformSize() <= 48 &&
        mKacaUpEffect->children().size() == 1) {
        mKacaUpLayout.uniformBytes = mKacaUpEffect->uniformSize();
        mKacaUpLayout.valid =
                resolveUniform(mKacaUpEffect, "in_offset", mKacaUpLayout.offsetOff) &&
                resolveUniform(mKacaUpEffect, "in_clampMax", mKacaUpLayout.clampMaxOff) &&
                resolveUniform(mKacaUpEffect, "in_crossFade", mKacaUpLayout.crossFadeOff) &&
                resolveUniform(mKacaUpEffect, "in_weightedCrossFade",
                               mKacaUpLayout.weightedCrossFadeOff);
    }
}

KawaseBlurDualFilterV2::~KawaseBlurDualFilterV2() {
    if (mVkBlur) {
        mVkBlur->teardown();
    }
}

void KawaseBlurDualFilterV2::markPrimaryOutputCached() const {
    std::lock_guard<std::mutex> lock(mRenderingMutex);
    mPrimaryOutputPinned = true;
    mPinnedOutputWasKaca = mLastOutputWasKaca;
}

std::shared_ptr<AutoBackendTexture::LocalRef> KawaseBlurDualFilterV2::allocAuxTextureLocked(
        SkiaGpuContext* context, int32_t w, int32_t h, const char* name) const {
    sp<GraphicBuffer> buffer =
            sp<GraphicBuffer>::make(w, h, PIXEL_FORMAT_RGBA_8888, 1, kUnprotectedUsageFlags, name);
    if (buffer->initCheck() != OK) {
        return nullptr;
    }
    std::unique_ptr<SkiaBackendTexture> backendTexture =
            context->makeBackendTexture(buffer->toAHardwareBuffer(), true);
    if (!backendTexture) {
        return nullptr;
    }
    return std::make_shared<AutoBackendTexture::LocalRef>(std::move(backendTexture),
                                                          mTextureCleanupMgr);
}

bool KawaseBlurDualFilterV2::preservePrimaryOutputForSecondaryPass(
        SkiaGpuContext* context, const DisplaySettings& /*display*/) const {
    if (!context || context->supportsProtectedContent() ||
        !supportsPreallocatedBlurBuffers(context)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mRenderingMutex);
    if (!mPrimaryOutputPinned) {
        // Slot 0 is already detached from the pinned primary backdrop image.
        return true;
    }

    if (mPinnedOutputWasKaca) {
        if (!mKacaUnprotectedTextures[0]) return false;
        if (!mKacaUnprotectedAuxTexture) {
            const int32_t auxW = std::max(1, (mKacaUnprotectedDisplaySize.width + 1) >> 1);
            const int32_t auxH = std::max(1, (mKacaUnprotectedDisplaySize.height + 1) >> 1);
            mKacaUnprotectedAuxTexture =
                    allocAuxTextureLocked(context, auxW, auxH, "YasvaraKacaDualFilterAux");
            if (!mKacaUnprotectedAuxTexture) return false;
        }
        std::swap(mKacaUnprotectedTextures[0], mKacaUnprotectedAuxTexture);
    } else {
        if (!mUnprotectedTextures[0]) return false;
        if (!mUnprotectedAuxTexture) {
            const int32_t side =
                    std::max(mUnprotectedDisplaySize.width, mUnprotectedDisplaySize.height);
            const int32_t dim = std::max(1, static_cast<int32_t>(static_cast<float>(side) /
                                                                 kScales[0]));
            mUnprotectedAuxTexture =
                    allocAuxTextureLocked(context, dim, dim, "KawaseBlurDualFilterV2Aux");
            if (!mUnprotectedAuxTexture) return false;
        }
        std::swap(mUnprotectedTextures[0], mUnprotectedAuxTexture);
    }
    mPrimaryOutputPinned = false;
    return true;
}

void KawaseBlurDualFilterV2::kacaPassInto(const sk_sp<SkSurface>& drawSurface, sk_sp<SkShader> input,
                                          const SkMatrix& localMatrix, const float offset,
                                          const float clampMaxX, const float clampMaxY,
                                          const float alpha, const bool isUpsample) const {
    if (!localMatrix.isIdentity()) {
        input = input->makeWithLocalMatrix(localMatrix);
    }
    SkPaint paint;
    const auto& fx = isUpsample ? mKacaUpEffect : mKacaDownEffect;
    const auto& layout = isUpsample ? mKacaUpLayout : mKacaDownLayout;
    if (layout.valid) {
        alignas(16) uint8_t uBuf[48] = {};
        std::memcpy(uBuf + layout.offsetOff, &offset, sizeof(offset));
        const SkV2 clampMax{clampMaxX, clampMaxY};
        std::memcpy(uBuf + layout.clampMaxOff, &clampMax, sizeof(clampMax));
        if (isUpsample) {
            const float weighted = alpha * (1.0f / 12.0f);
            std::memcpy(uBuf + layout.crossFadeOff, &alpha, sizeof(alpha));
            std::memcpy(uBuf + layout.weightedCrossFadeOff, &weighted, sizeof(weighted));
        }
        paint.setShader(fx->makeShader(SkData::MakeWithCopy(uBuf, layout.uniformBytes), &input, 1));
    } else {
        SkRuntimeShaderBuilder builder(fx);
        builder.child("child") = std::move(input);
        builder.uniform("in_offset") = offset;
        builder.uniform("in_clampMax") = SkV2{clampMaxX, clampMaxY};
        if (isUpsample) {
            builder.uniform("in_crossFade") = alpha;
            builder.uniform("in_weightedCrossFade") = alpha * (1.0f / 12.0f);
        }
        paint.setShader(builder.makeShader(nullptr));
    }
    paint.setBlendMode(alpha == 1.0f ? SkBlendMode::kSrc : SkBlendMode::kSrcOver);
    drawSurface->getCanvas()->drawPaint(paint);
}

void KawaseBlurDualFilterV2::clearPreallocatedBuffers(SkiaGpuContext* context) {
    std::lock_guard<std::mutex> lock(mRenderingMutex);
    const bool isProtected = context ? context->supportsProtectedContent() : true;
    if (isProtected) {
        for (int i = 0; i < kMaxDownscaleSurfaces; ++i) {
            mProtectedTextures[i].reset();
            mKacaProtectedTextures[i].reset();
        }
        mProtectedDisplaySize = ui::Size();
        mKacaProtectedDisplaySize = ui::Size();
    } else {
        if (mVkBlur) {
            mVkBlur->invalidateSlotCache();
        }
        for (int i = 0; i < kMaxDownscaleSurfaces; ++i) {
            mUnprotectedTextures[i].reset();
            mKacaUnprotectedTextures[i].reset();
        }
        mUnprotectedAuxTexture.reset();
        mKacaUnprotectedAuxTexture.reset();
        mKacaUnprotectedCrispTexture.reset();
        mLastCrispGlassImage.reset();
        mUnprotectedDisplaySize = ui::Size();
        mKacaUnprotectedDisplaySize = ui::Size();
        mPrimaryOutputPinned = false;
    }
}

void KawaseBlurDualFilterV2::ensureStockPreallocatedLocked(SkiaGpuContext* context,
                                                           ui::Size size) const {
    const bool isProtected = context->supportsProtectedContent();
    auto& texturesRef = isProtected ? mProtectedTextures : mUnprotectedTextures;
    ui::Size& displaySizeRef = isProtected ? mProtectedDisplaySize : mUnprotectedDisplaySize;
    if (texturesRef[0] != nullptr && size.width <= displaySizeRef.width &&
        size.height <= displaySizeRef.height) {
        return;
    }

    const uint64_t usageFlags = isProtected ? kProtectedUsageFlags : kUnprotectedUsageFlags;
    const int32_t side = std::max(size.width, size.height);
    displaySizeRef = ui::Size(side, side);
    const bool hadExisting = (texturesRef[0] != nullptr || mUnprotectedAuxTexture != nullptr);
    if (!isProtected && hadExisting) {
        // Submit pending Skia work without stalling the CPU; mVkBlur->invalidateSlotCache()
        // calls vkDeviceWaitIdle() when active, draining both Skia and direct-Vulkan work
        // in a single sync (AutoBackendTexture::LocalRef defers Skia-owned destruction).
        if (context->getBackend_onlyUseForCriticalWorkarounds() ==
            RenderEngine::SkiaBackend::Ganesh) {
            if (auto gr = context->grDirectContext()) {
                gr->flushAndSubmit(GrSyncCpu::kNo);
            }
        }
        if (mVkBlur) {
            mVkBlur->invalidateSlotCache();
        }
        mUnprotectedAuxTexture.reset();
        if (!mPinnedOutputWasKaca) {
            mPrimaryOutputPinned = false;
        }
    }
    for (int i = 0; i < kMaxDownscaleSurfaces; i++) {
        const int newW = std::max(1, static_cast<int>(static_cast<float>(side) / kScales[i]));
        const int newH = std::max(1, static_cast<int>(static_cast<float>(side) / kScales[i]));
        sp<GraphicBuffer> buffer = sp<GraphicBuffer>::make(newW, newH, PIXEL_FORMAT_RGBA_8888, 1,
                                                           usageFlags, "KawaseBlurDualFilterV2");
        LOG_THREAD_STATE_AND_CRASH_IF(buffer->initCheck() != OK,
                                      "Failed to preallocate blur surface i=%d (%dx%d): %s", i,
                                      newW, newH, statusToString(buffer->initCheck()).c_str());
        std::unique_ptr<SkiaBackendTexture> backendTexture =
                context->makeBackendTexture(buffer->toAHardwareBuffer(), true);
        texturesRef[i] = std::make_shared<AutoBackendTexture::LocalRef>(std::move(backendTexture),
                                                                        mTextureCleanupMgr);
    }
}

void KawaseBlurDualFilterV2::ensureKacaPreallocatedLocked(SkiaGpuContext* context,
                                                          ui::Size size) const {
    const bool isProtected = context->supportsProtectedContent();
    auto& texturesRef = isProtected ? mKacaProtectedTextures : mKacaUnprotectedTextures;
    ui::Size& displaySizeRef = isProtected ? mKacaProtectedDisplaySize : mKacaUnprotectedDisplaySize;
    if (texturesRef[0] != nullptr && size.width <= displaySizeRef.width &&
        size.height <= displaySizeRef.height) {
        return;
    }

    const uint64_t usageFlags = isProtected ? kProtectedUsageFlags : kUnprotectedUsageFlags;
    displaySizeRef = size;
    const bool hadExisting =
            (texturesRef[0] != nullptr || mKacaUnprotectedAuxTexture != nullptr);
    if (!isProtected && hadExisting) {
        // Submit pending Skia work without stalling the CPU; mVkBlur->invalidateSlotCache()
        // calls vkDeviceWaitIdle() when active, draining both Skia and direct-Vulkan work
        // in a single sync (AutoBackendTexture::LocalRef defers Skia-owned destruction).
        if (context->getBackend_onlyUseForCriticalWorkarounds() ==
            RenderEngine::SkiaBackend::Ganesh) {
            if (auto gr = context->grDirectContext()) {
                gr->flushAndSubmit(GrSyncCpu::kNo);
            }
        }
        if (mVkBlur) {
            mVkBlur->invalidateSlotCache();
        }
        mKacaUnprotectedAuxTexture.reset();
        mKacaUnprotectedCrispTexture.reset();
        mLastCrispGlassImage.reset();
        if (mPinnedOutputWasKaca) {
            mPrimaryOutputPinned = false;
        }
    }
    int32_t w = size.width;
    int32_t h = size.height;
    int32_t l1W = 1;
    int32_t l1H = 1;
    for (int i = 0; i < kMaxDownscaleSurfaces; i++) {
        w = std::max(1, (w + 1) >> 1);
        h = std::max(1, (h + 1) >> 1);
        if (i == 0) {
            l1W = w;
            l1H = h;
        }
        sp<GraphicBuffer> buffer = sp<GraphicBuffer>::make(w, h, PIXEL_FORMAT_RGBA_8888, 1,
                                                           usageFlags, "YasvaraKacaDualFilter");
        LOG_THREAD_STATE_AND_CRASH_IF(buffer->initCheck() != OK,
                                      "Failed to preallocate Kaca blur surface i=%d (%dx%d): %s",
                                      i, w, h, statusToString(buffer->initCheck()).c_str());
        std::unique_ptr<SkiaBackendTexture> backendTexture =
                context->makeBackendTexture(buffer->toAHardwareBuffer(), true);
        texturesRef[i] = std::make_shared<AutoBackendTexture::LocalRef>(std::move(backendTexture),
                                                                        mTextureCleanupMgr);
    }
    if (!isProtected) {
        mKacaUnprotectedCrispTexture =
                allocAuxTextureLocked(context, l1W, l1H, "YasvaraKacaCrispGlass");
    }
}

sk_sp<SkImage> KawaseBlurDualFilterV2::generateKacaTemporaryImage(
        SkiaGpuContext* context, const DisplaySettings& display, const uint32_t blurRadius,
        const sk_sp<SkImage>& input, const SkRect& blurRect, const YasKacaConfig& cfg) const {
    SFTRACE_NAME("YasvaraKacaPyramid");

    SkIRect targetBlurRect;
    blurRect.roundIn(&targetBlurRect);
    const uint32_t srcW = static_cast<uint32_t>(std::max(1, targetBlurRect.width()));
    const uint32_t srcH = static_cast<uint32_t>(std::max(1, targetBlurRect.height()));

    YasKacaPyramidPlan plan{};
    yasvara_kaca_plan_pyramid(srcW, srcH, blurRadius, &cfg, &plan);
    mLastOutputInvScale = plan.output_inv_scale; // 2.0f (half-res L=1)
    mLastOutputWasKaca = true;

    const bool skipLow = plan.octave_blend_weight >= 0.995f && plan.level_high > plan.level_low;
    const bool skipHigh = plan.octave_blend_weight <= 0.005f || plan.level_high <= plan.level_low;
    const bool doBlend = !skipLow && !skipHigh;
    const uint32_t maxNeededLevel = skipHigh ? plan.level_low : plan.level_high; // in [1..4]

    const bool isProtected = context->supportsProtectedContent();
    const bool usesPreallocated = supportsPreallocatedBlurBuffers(context);

    // Downsample surfaces[0..3] map to L=1 (0.5x), L=2 (0.25x), L=3 (0.125x), L=4 (0.0625x),
    // and slot 4 (`downSurfs[4]`) holds the dedicated crisp 9-tap Golden-Angle optical glass
    // surface (0.5x) for Control Center (40..80 px) OR when SkiaRenderEngine requests single-submit
    // multi-radius reuse (`mForceCrispGlassOutput`, e.g. Dock r=10 + Search Pill r=30 sharing the
    // single r=94 App Library Vulkan pyramid at locked 120 FPS!).
    const bool forcedCrisp = mForceCrispGlassOutput;
    mForceCrispGlassOutput = false;
    const bool wantCrispGlass = usesPreallocated && !isProtected &&
            cfg.gpu_tier != YAS_KACA_TIER_LOW &&
            (forcedCrisp || (blurRadius >= 40 && blurRadius <= 80)) &&
            (cfg.surface_archetype == YAS_KACA_IOS27_GLASS ||
             cfg.surface_archetype == YAS_KACA_LIQUID_GLASS_REGULAR ||
             cfg.surface_archetype == YAS_KACA_LIQUID_GLASS_CLEAR ||
             cfg.surface_archetype == YAS_KACA_PRISMATIC_CROWN);
    sk_sp<SkSurface> downSurfs[YAS_KACA_VK_MAX_SLOTS];
    uint32_t activeSlotCount = maxNeededLevel;
    mLastCrispGlassImage.reset();
    if (usesPreallocated) {
        std::lock_guard<std::mutex> lock(mRenderingMutex);
        const ui::Size reqSize = display.physicalDisplay.isEmpty()
                ? ui::Size(static_cast<int32_t>(srcW), static_cast<int32_t>(srcH))
                : display.physicalDisplay.getSize();
        ensureKacaPreallocatedLocked(context, reqSize);
        auto& texRef = isProtected ? mKacaProtectedTextures : mKacaUnprotectedTextures;
        const uint32_t fetchCount = wantCrispGlass ? kMaxDownscaleSurfaces : maxNeededLevel;
        for (uint32_t i = 0; i < fetchCount; ++i) {
            downSurfs[i] = texRef[i]->getOrCreateSurface(display.outputDataspace);
        }
        if (wantCrispGlass && mKacaUnprotectedCrispTexture) {
            downSurfs[YAS_KACA_VK_CRISP_SLOT] =
                    mKacaUnprotectedCrispTexture->getOrCreateSurface(display.outputDataspace);
            if (downSurfs[YAS_KACA_VK_CRISP_SLOT]) {
                activeSlotCount = YAS_KACA_VK_MAX_SLOTS;
            }
        }
    } else {
        for (uint32_t i = 0; i < maxNeededLevel; ++i) {
            downSurfs[i] = context->createRenderTarget(
                    input->imageInfo().makeWH(plan.level_width[i], plan.level_height[i]),
                    "YasvaraKacaLevel");
            LOG_THREAD_STATE_AND_CRASH_IF(!downSurfs[i], "%s: Failed to create Kaca level %u",
                                          __func__, i + 1);
        }
    }

    // Pure-Rust Kaca Direct Vulkan 1.3 dual-output blur + crisp optical glass fast path:
    // plans AND records all fullscreen-triangle passes inside `libyasvara_kaca_rs`!
    if (usesPreallocated && !isProtected && mVkBlur && VkKawaseBlur::isEnabled() &&
        context->getBackend_onlyUseForCriticalWorkarounds() == RenderEngine::SkiaBackend::Ganesh) {
        const bool emitCrisp = (activeSlotCount == YAS_KACA_VK_MAX_SLOTS);
        YasKacaVkQuery vkq = {};
        vkq.src_w = srcW;
        vkq.src_h = srcH;
        vkq.blur_rect_left = blurRect.fLeft;
        vkq.blur_rect_top = blurRect.fTop;
        vkq.level_low = plan.level_low;
        vkq.level_high = plan.level_high;
        vkq.offset_low = plan.offset_low;
        vkq.offset_high = plan.offset_high;
        vkq.octave_blend_weight = plan.octave_blend_weight;
        vkq.want_crisp_glass = emitCrisp ? 1u : 0u;
        // Multi-radius transition reuse (`forcedCrisp`): lighter 1.55 px disk keeps sliding Dock
        // clear & crisp while Control Center uses full 2.25 px Golden-Angle bokeh.
        vkq.crisp_step_px = forcedCrisp ? 1.55f : 2.25f;
        for (int i = 0; i < kMaxDownscaleSurfaces; ++i) {
            vkq.level_width[i] = plan.level_width[i];
            vkq.level_height[i] = plan.level_height[i];
            vkq.level_clamp_max_x[i] = plan.level_clamp_max_x[i];
            vkq.level_clamp_max_y[i] = plan.level_clamp_max_y[i];
        }
        YasKacaVkPlan vkPlan = {};
        yasvara_kaca_plan_vk_pyramid(&vkq, &vkPlan);
        sk_sp<SkImage> crispImg;
        if (sk_sp<SkImage> vkOut = mVkBlur->executeKacaRust(context, input, downSurfs,
                                                            activeSlotCount, vkPlan, &crispImg)) {
            mLastCrispGlassImage = std::move(crispImg);
            return vkOut;
        }
    }

    const SkSamplingOptions linear(SkFilterMode::kLinear, SkMipmapMode::kNone);

    // 1. Shared zero-drift downsample chain: input -> L1 -> ... -> maxNeededLevel.
    const float downOffset = skipHigh
            ? plan.offset_low
            : (skipLow ? plan.offset_high
                       : (plan.offset_low +
                          (plan.offset_high - plan.offset_low) * plan.octave_blend_weight));
    {
        // Translate input coordinates so (0, 0) maps to (blurRect.fLeft, blurRect.fTop).
        SkMatrix srcMatrix = SkMatrix::Translate(-blurRect.fLeft, -blurRect.fTop);
        auto srcShader =
                input->makeShader(SkTileMode::kClamp, SkTileMode::kClamp, linear, &srcMatrix);
        const float srcClampX = static_cast<float>(srcW) - 0.5f;
        const float srcClampY = static_cast<float>(srcH) - 0.5f;
        kacaPassInto(downSurfs[0], std::move(srcShader), SkMatrix::I(), downOffset, srcClampX,
                     srcClampY, 1.0f, /*isUpsample=*/false);
    }
    for (uint32_t i = 1; i < maxNeededLevel; ++i) {
        auto prevImg = downSurfs[i - 1]->makeTemporaryImage();
        auto prevShader = prevImg->makeShader(SkTileMode::kClamp, SkTileMode::kClamp, linear);
        kacaPassInto(downSurfs[i], std::move(prevShader), SkMatrix::I(), downOffset,
                     plan.level_clamp_max_x[i - 1], plan.level_clamp_max_y[i - 1], 1.0f,
                     /*isUpsample=*/false);
    }

    // In-place reconstruction back into L=1 (`downSurfs[0]`): reuses `downSurfs[lvl - 1]` with
    // ZERO extra intermediate RenderTarget allocations! Safe when reconstructing L_low then L_high
    // because L_low only overwrites indices `< level_low - 1`, leaving `downSurfs[level_high - 1]`
    // completely intact for the subsequent L_high pass.
    auto upsampleToL1InPlace = [&](uint32_t startLevel, float offset, float finalAlpha) {
        for (uint32_t lvl = startLevel - 1; lvl >= 1; --lvl) {
            const bool isFinal = (lvl == 1);
            auto srcImg = downSurfs[lvl]->makeTemporaryImage();
            auto srcShader = srcImg->makeShader(SkTileMode::kClamp, SkTileMode::kClamp, linear);
            kacaPassInto(downSurfs[lvl - 1], std::move(srcShader), SkMatrix::I(), offset,
                         plan.level_clamp_max_x[lvl], plan.level_clamp_max_y[lvl],
                         isFinal ? finalAlpha : 1.0f, /*isUpsample=*/true);
        }
    };

    // 2. Reconstruct L_low into downSurfs[0] (L=1) unless L_high is already at 100% weight.
    if (!skipLow && plan.level_low >= 2) {
        upsampleToL1InPlace(plan.level_low, plan.offset_low, 1.0f);
    }

    // 3. Reconstruct L_high into downSurfs[0]: kSrc when skipLow (100%), or kSrcOver Hermite blend.
    if (skipLow && plan.level_high >= 2) {
        upsampleToL1InPlace(plan.level_high, plan.offset_high, 1.0f);
    } else if (doBlend) {
        upsampleToL1InPlace(plan.level_high, plan.offset_high, plan.octave_blend_weight);
    }

    return downSurfs[0]->makeTemporaryImage();
}

void KawaseBlurDualFilterV2::blurInto(const sk_sp<SkSurface>& drawSurface, const int destWidth,
                                      const sk_sp<SkImage>& readImage, const SkIRect& srcRect,
                                      const bool inputEdgesNeedClamp, const float radius,
                                      const float alpha, const sk_sp<SkRuntimeEffect>& blurEffect,
                                      const char* label) const {
    const float scale = static_cast<float>(destWidth) / static_cast<float>(srcRect.width());
    SkMatrix blurMatrix = SkMatrix::Scale(scale, scale);
    const SkSamplingOptions linear(SkFilterMode::kLinear, SkMipmapMode::kNone);
    if (!inputEdgesNeedClamp) {
        blurInto(drawSurface,
                 readImage->makeShader(SkTileMode::kClamp, SkTileMode::kClamp, linear, &blurMatrix),
                 srcRect, SkMatrix::I(), /*inputEdgesNeedClamp=*/false, radius, alpha, blurEffect,
                 label);
    } else {
        blurInto(drawSurface, readImage->makeShader(SkTileMode::kClamp, SkTileMode::kClamp, linear),
                 srcRect, blurMatrix, /*inputEdgesNeedClamp=*/true, radius, alpha, blurEffect,
                 label);
    }
}

void KawaseBlurDualFilterV2::blurInto(const sk_sp<SkSurface>& drawSurface, sk_sp<SkShader> input,
                                      const SkIRect& srcRect, const SkMatrix& srcRectToInputMatrix,
                                      const bool inputEdgesNeedClamp, const float radius,
                                      const float alpha, const sk_sp<SkRuntimeEffect>& blurEffect,
                                      const char* label) const {
    // Using preallocated textures that may be larger than the current blur region could lead to
    // bilinear filtering sampling beyond the desired bounds. This is prevented by insetting srcRect
    // slightly more than 0.5 texel (with a tiny epsilon to avoid rounding ambiguity on some
    // drivers. The epsilon of 0.0001 is lifted from Skia).
    if (inputEdgesNeedClamp) {
        constexpr float insetFactor = 0.5001f;
        SkRect insetRect = SkRect::Make(srcRect).makeInset(insetFactor, insetFactor);
        if (insetRect.width() < 0) {
            const float centerX = insetRect.centerX();
            insetRect.fLeft = centerX;
            insetRect.fRight = centerX;
        }
        if (insetRect.height() < 0) {
            const float centerY = insetRect.centerY();
            insetRect.fTop = centerY;
            insetRect.fBottom = centerY;
        }
        input = SkShaders::CoordClamp(std::move(input), insetRect);
    }
    if (!srcRectToInputMatrix.isIdentity()) {
        input = input->makeWithLocalMatrix(srcRectToInputMatrix);
    }

    SkPaint paint;
    if (blurEffect == mUpSampleBlurEffect) {
        if (radius == 0) {
            paint.setShader(std::move(input));
            paint.setAlphaf(alpha);
        } else if (mUpSampleLayout.valid) {
            alignas(16) uint8_t uBuf[32] = {};
            const float weighted = alpha * 0.125f;
            std::memcpy(uBuf + mUpSampleLayout.blurOffsetOff, &radius, sizeof(radius));
            std::memcpy(uBuf + mUpSampleLayout.crossFadeOff, &alpha, sizeof(alpha));
            std::memcpy(uBuf + mUpSampleLayout.weightedCrossFadeOff, &weighted, sizeof(weighted));
            paint.setShader(blurEffect->makeShader(
                    SkData::MakeWithCopy(uBuf, mUpSampleLayout.uniformBytes), &input, 1));
        } else {
            SkRuntimeShaderBuilder blurBuilder(blurEffect);
            blurBuilder.child("child") = std::move(input);
            blurBuilder.uniform("in_crossFade") = alpha;
            blurBuilder.uniform("in_weightedCrossFade") = alpha * 0.125f;
            blurBuilder.uniform("in_blurOffset") = radius;
            paint.setShader(blurBuilder.makeShader(nullptr));
        }
    } else if (blurEffect->uniformSize() == 0 && blurEffect->children().size() == 1) {
        paint.setShader(blurEffect->makeShader(/*uniforms=*/nullptr, &input, 1));
    } else {
        SkRuntimeShaderBuilder blurBuilder(blurEffect);
        blurBuilder.child("child") = std::move(input);
        paint.setShader(blurBuilder.makeShader(nullptr));
    }
    paint.setBlendMode(alpha == 1.0f ? SkBlendMode::kSrc : SkBlendMode::kSrcOver);

    SkiaCapture::OffscreenState captureState;
    SkCanvas* canvas = mCapture.tryOffscreenCapture(drawSurface.get(), &captureState);
    if (CC_UNLIKELY(mCapture.isCaptureRunning())) {
        canvas->drawAnnotation(SkRect::MakeEmpty(), label, nullptr);
    }

    canvas->drawPaint(paint);

    mCapture.endOffscreenCapture(&captureState);
}

// Calculates the parameters for the multi-pass Kawase-like dual filtering blur.
KawaseBlurDualFilterV2::FilterParams KawaseBlurDualFilterV2::calculateFilterParams(
        uint32_t blurRadius) {
    const float radius = blurRadius * 0.57735f;
    const float filterDepth = std::min(kMaxDownscaleSurfaces - 1.0f, radius * kInputScale / 2.5f);
    const int filterPasses =
            std::min(kMaxDownscaleSurfaces - 1, static_cast<int>(ceil(filterDepth)));

    float sumSquaredR = 0;
    float sumSquaredStep = 0;
    for (int i = 0; i < filterPasses; i++) {
        const float alpha = std::min(1.0f, filterDepth - i);
        sumSquaredR += powf(powf(2.0f, i - 1) * alpha * M_SQRT2, 2.0f);
        sumSquaredStep += powf(powf(2.0f, i) * alpha, 2.0f);
    }
    float step = sqrt(std::max(0.0f, powf(radius * kInputScale, 2) - sumSquaredR) /
                      (sumSquaredStep == 0 ? 1.0f : sumSquaredStep));

    return {filterPasses, filterDepth, step};
}

sk_sp<SkImage> KawaseBlurDualFilterV2::generateTemporaryImage(
        SkiaGpuContext* context, const DisplaySettings& display, const uint32_t blurRadius,
        const sk_sp<SkImage> input, const SkRect& blurRect, LayerSwapChain* swapChain) const {
    LOG_ALWAYS_FATAL_IF(input == nullptr,
                        "%s: generateTemporaryImage called with null input image!", __func__);

    // Yasvara Kaca fast-path check: 1 relaxed atomic load when Stock AOSP is active.
    const YasKacaConfig kacaCfg = getLiveKacaConfig();
    if (yasvara_kaca_uses_r8_pyramid(&kacaCfg) && mKacaDownEffect && mKacaUpEffect) {
        return generateKacaTemporaryImage(context, display, blurRadius, input, blurRect, kacaCfg);
    }
    mLastOutputInvScale = kInverseInputScale;
    mLastOutputWasKaca = false;
    mLastCrispGlassImage.reset();

    const FilterParams params = calculateFilterParams(blurRadius);
    const int filterPasses = params.passes;
    const float filterDepth = params.depth;
    const float step = params.step;

    SFTRACE_INT("KawaseBlur_FilterPasses", filterPasses);
    SFTRACE_INT("KawaseBlur_RequestedRadius", blurRadius);

    // Ensure that no (partial) pixels outside the blurRect are included in the blur.
    SkIRect targetBlurRect;
    blurRect.roundIn(&targetBlurRect);

    auto makeSurface = [&](float scale, const char* label) -> sk_sp<SkSurface> {
        const int newW =
                std::max(1, static_cast<int>(static_cast<float>(targetBlurRect.width()) / scale));
        const int newH =
                std::max(1, static_cast<int>(static_cast<float>(targetBlurRect.height()) / scale));
        sk_sp<SkSurface> surface =
                context->createRenderTarget(input->imageInfo().makeWH(newW, newH), label);
        if (!surface) {
            ALOGE("KDV2: Failed to create surface for blurring! (scale=%f, label=%s)", scale,
                  label);
        }
        return surface;
    };

    auto makeImageInfo = [&](float scale) -> SkImageInfo {
        const int newW =
                std::max(1, static_cast<int>(static_cast<float>(targetBlurRect.width()) / scale));
        const int newH =
                std::max(1, static_cast<int>(static_cast<float>(targetBlurRect.height()) / scale));
        return input->imageInfo().makeWH(newW, newH);
    };

    const bool isProtected =
            swapChain ? swapChain->mCurrentIsProtected : context->supportsProtectedContent();
    const bool isGraphite = context->getBackend_onlyUseForCriticalWorkarounds() ==
            RenderEngine::SkiaBackend::Graphite;

    // Preallocate on Graphite (always) or Ganesh (protected context via swapChain, or unprotected
    // Ganesh Vulkan via internal preallocated AHB surfaces for direct Vulkan fast-path).
    bool usesSwapChainTextures = swapChain != nullptr && (isGraphite || isProtected);
    bool usesPreallocatedTextures = usesSwapChainTextures;

    std::array<std::shared_ptr<AutoBackendTexture::LocalRef>, kMaxSurfaces> localTextures;
    if (usesSwapChainTextures) {
        const auto& textures =
                isProtected ? swapChain->mProtectedTextures : swapChain->mUnprotectedTextures;
        if (textures[0] == nullptr) {
            ALOGW("Preallocated textures are missing. Falling back to synchronous rendering.");
            usesSwapChainTextures = false;
            usesPreallocatedTextures = false;
        } else {
            if (!swapChain->mScratchModeOnly) {
                for (int i = 0; i < kMaxSurfaces; i++) {
                    localTextures[i] = textures[i];
                }
            } else {
                // In scratch mode (secondary blurs during multi-blur), borrow the 4 idle surfaces
                // without touching index 0 (primary blur's downscaled input) or index
                // 4 + ((mIdx + 1) % 2) (primary blur's active readback lag buffer).
                // Crucially, use the dead lag buffer (4 + mIdx) as localTextures[0] because it is
                // scaled at 4x, matching the exact resolution needed for full-screen windows!
                localTextures[0] = textures[4 + swapChain->mIdx];
                localTextures[1] = textures[1];
                localTextures[2] = textures[2];
                localTextures[3] = textures[3];
                localTextures[4] = nullptr;
                localTextures[5] = nullptr;
            }
        }
    }

    if (!usesPreallocatedTextures && supportsPreallocatedBlurBuffers(context)) {
        std::lock_guard<std::mutex> lock(mRenderingMutex);
        const ui::Size reqSize = display.physicalDisplay.isEmpty()
                ? ui::Size(std::max(1, targetBlurRect.width()),
                           std::max(1, targetBlurRect.height()))
                : display.physicalDisplay.getSize();
        ensureStockPreallocatedLocked(context, reqSize);
        const auto& internalTextures = isProtected ? mProtectedTextures : mUnprotectedTextures;
        if (internalTextures[0] != nullptr) {
            for (int i = 0; i < kMaxDownscaleSurfaces; i++) {
                localTextures[i] = internalTextures[i];
            }
            usesPreallocatedTextures = true;
        }
    }

    // Pipeline (async off-critical-path rendering) only if using swapChain and not in scratch mode
    const bool usesPipelinedRendering = usesSwapChainTextures && !swapChain->mScratchModeOnly &&
            !display.skipBlurTracking && supportsPipelining();
    SFTRACE_INT("KawaseBlur_Pipelined", usesPipelinedRendering ? 1 : 0);

    // Render into surfaces downscaled by 1x, 2x, 4x and 8x from the initial downscale.
    sk_sp<SkSurface> surfaces[kMaxSurfaces];
    SkImageInfo imageInfos[kMaxSurfaces];
    const int requiredSurfaces =
            usesPreallocatedTextures ? (usesPipelinedRendering ? 6 : 4) : (filterPasses + 1);

    if (!usesPreallocatedTextures) {
        for (int i = 0; i < kMaxSurfaces; i++) {
            surfaces[i] = filterPasses >= i
                    ? makeSurface(kScales[i], "DualKawaseV2_NonPreallocBlurStep")
                    : nullptr;
            imageInfos[i] = surfaces[i] != nullptr ? surfaces[i]->imageInfo() : SkImageInfo();
        }
    } else {
        for (int i = 0; i < kMaxSurfaces; i++) {
            if (i < requiredSurfaces) {
                LOG_ALWAYS_FATAL_IF(!localTextures[i],
                                    "KDV2: Required preallocated texture at index %d is null!", i);
                surfaces[i] = localTextures[i]->getOrCreateSurface(display.outputDataspace);
            } else {
                surfaces[i] = nullptr;
            }
            imageInfos[i] = makeImageInfo(kScales[i]);
        }
    }

    for (int i = 0; i < requiredSurfaces; i++) {
        LOG_ALWAYS_FATAL_IF(!surfaces[i],
                            "KDV2: Failed to create or retrieve required surface at index %d for "
                            "blurring!",
                            i);
    }

    // Stage 2 re-vk fast path: Rust-planned direct Vulkan 1.3 fullscreen-triangle Dual-Kawase
    if (usesPreallocatedTextures && !usesPipelinedRendering && !isProtected && mVkBlur &&
        VkKawaseBlur::isEnabled() &&
        context->getBackend_onlyUseForCriticalWorkarounds() == RenderEngine::SkiaBackend::Ganesh) {
        YasVkBlurStockQuery vkq = {};
        vkq.blur_radius = blurRadius;
        vkq.target_w = targetBlurRect.width();
        vkq.target_h = targetBlurRect.height();
        vkq.target_left = targetBlurRect.fLeft;
        vkq.target_top = targetBlurRect.fTop;
        vkq.blur_rect_left = blurRect.fLeft;
        vkq.blur_rect_top = blurRect.fTop;
        vkq.clamp_edges = 1;
        YasVkBlurPlan vkPlan = {};
        yasvara_vk_blur_plan_stock(&vkq, &vkPlan);
        if (sk_sp<SkImage> vkOut = mVkBlur->execute(
                    context, input, surfaces, static_cast<uint32_t>(filterPasses + 1), vkPlan)) {
            return vkOut;
        }
    }

    // Start by downscaling and doing the first blur pass
    {
        // For sampling Skia's API expects the inverse of what logically seems appropriate. In this
        // case one may expect Translate(blurRect.fLeft, blurRect.fTop) * Scale(kInverseInputScale)
        // but instead we must do the inverse.
        SkMatrix blurMatrix = SkMatrix::Translate(-blurRect.fLeft, -blurRect.fTop);
        blurMatrix.postScale(kInputScale, kInputScale);
        const SkSamplingOptions linear(SkFilterMode::kLinear, SkMipmapMode::kNone);
        if (!usesPreallocatedTextures) {
            auto sourceShader =
                    input->makeShader(SkTileMode::kClamp, SkTileMode::kClamp, linear, &blurMatrix);
            blurInto(surfaces[0], std::move(sourceShader), targetBlurRect, SkMatrix::I(),
                     /*inputEdgesNeedClamp=*/false,
                     0, // unused blur radius. The blur effect hardcodes the radius.
                     1.0f, mQuarterResDownSampleBlurEffect, "QuarterResDownsample");
        } else {
            auto sourceShader = input->makeShader(SkTileMode::kClamp, SkTileMode::kClamp, linear);
            blurInto(surfaces[0], std::move(sourceShader), targetBlurRect, blurMatrix,
                     /*inputEdgesNeedClamp=*/true,
                     0, // unused blur radius. The blur effect hardcodes the radius.
                     1.0f, mQuarterResDownSampleBlurEffect, "QuarterResDownsample");
        }
    }

    // Relocate tracking variables across async barriers. If we are not running asynchronously,
    // execute synchronously to save memory/latency.
    if (!usesPipelinedRendering) {
        executeCascadeBlur(surfaces, imageInfos, filterPasses, filterDepth, step,
                           usesPreallocatedTextures);
        return surfaces[0]->makeTemporaryImage();
    }

    // Update configuration state variables to be consumed by the async swap chains.
    {
        auto& chain = *swapChain;
        chain.mFilterPasses = filterPasses;
        chain.mFilterDepth = filterDepth;
        chain.mStep = step;
        chain.mCurrentIsProtected = isProtected;
        chain.mCurrentOutputDataspace = display.outputDataspace;
        for (int k = 0; k < kMaxSurfaces; ++k) {
            chain.mCurrentImageInfos[k] = imageInfos[k];
        }
        chain.mNeedsPropagation = true;
    }

    // Prime both trailing lag textures on the first frame to avoid rendering empty black blurs.
    auto& chain = *swapChain;
    if (!chain.mInitialChainAcquired) {
        executeCascadeBlur(surfaces, imageInfos, filterPasses, filterDepth, step,
                           usesPreallocatedTextures);

        // Prime both double-buffered trailing lag textures with the first frame's blur.
        blurInto(surfaces[4], imageInfos[0].width(), surfaces[0]->makeTemporaryImage(),
                 imageInfos[0].bounds(), true, 0, 1.0f, mUpSampleBlurEffect, "UpsamplePriming1");
        blurInto(surfaces[5], imageInfos[0].width(), surfaces[0]->makeTemporaryImage(),
                 imageInfos[0].bounds(), true, 0, 1.0f, mUpSampleBlurEffect, "UpsamplePriming2");

        chain.mInitialChainAcquired = true;
        chain.mNeedsPropagation = false; // Avoid duplicate work on swap chains this round
        const uint8_t safeLagId = (chain.mIdx + 1) % 2;
        return surfaces[4 + safeLagId] ? surfaces[4 + safeLagId]->makeTemporaryImage()
                                       : surfaces[0]->makeTemporaryImage();
    }

    // Return the safe alternating read-back frame slot to bypass the current
    // frame's composition wait.
    uint8_t safeLagId = (chain.mIdx + 1) % 2;
    sk_sp<SkImage> readyTex = surfaces[4 + safeLagId]
            ? surfaces[4 + safeLagId]->makeTemporaryImage()
            : surfaces[0]->makeTemporaryImage();

    return readyTex;
}

void KawaseBlurDualFilterV2::firstFrame(LayerSwapChain* swapChain) {
    if (!swapChain) return;
    swapChain->mInitialChainAcquired = false;
}

bool KawaseBlurDualFilterV2::swapChains(LayerSwapChain* swapChain) {
    if (!swapChain) return false;
    auto& chain = *swapChain;
    if (!chain.mNeedsPropagation) return false;

    sk_sp<SkSurface> cascadeNodes[kMaxSurfaces];
    const auto& texBlocks =
            chain.mCurrentIsProtected ? chain.mProtectedTextures : chain.mUnprotectedTextures;
    for (int i = 0; i < kMaxSurfaces; i++) {
        if (texBlocks[i]) {
            cascadeNodes[i] = texBlocks[i]->getOrCreateSurface(chain.mCurrentOutputDataspace);
        }
    }

    if (!cascadeNodes[0]) return false;

    uint8_t writeId = 4 + chain.mIdx;

    // Perform the full cascade blur execution asynchronously, completely outside
    // of the critical path.
    for (int i = 0; i < chain.mFilterPasses; i++) {
        if (!cascadeNodes[i] || !cascadeNodes[i + 1]) break;
        blurInto(cascadeNodes[i + 1], chain.mCurrentImageInfos[i + 1].width(),
                 cascadeNodes[i]->makeTemporaryImage(), chain.mCurrentImageInfos[i].bounds(), true,
                 0, 1.0f, mHalfResDownSampleBlurEffect, "HalfResDownsampleAsync");
    }

    // If filterPasses == 0 (e.g., during fade-out animations to radius 0), neither loop executes.
    // Ensure the trailing lag buffer is updated with the current frame's unblurred input instead of
    // freezing.
    if (chain.mFilterPasses == 0) {
        if (cascadeNodes[writeId] && cascadeNodes[0]) {
            blurInto(cascadeNodes[writeId], chain.mCurrentImageInfos[0].width(),
                     cascadeNodes[0]->makeTemporaryImage(), chain.mCurrentImageInfos[0].bounds(),
                     true, 0, 1.0f, mUpSampleBlurEffect, "ZeroPassLagPrimeAsync");
        }
    }

    for (int i = chain.mFilterPasses - 1; i >= 0; i--) {
        if (!cascadeNodes[i] || !cascadeNodes[i + 1]) break;

        // Redirect the final upsample step directly to the target trailing lag buffer slot to
        // save an extra GPU copy pass.
        sk_sp<SkSurface> targetSurface = (i == 0) ? cascadeNodes[writeId] : cascadeNodes[i];
        LOG_ALWAYS_FATAL_IF(!targetSurface,
                            "KDV2: Target surface for upsample is null (writeId=%u, idx=%u)!",
                            writeId, chain.mIdx);

        const float alpha = std::min(1.0f, chain.mFilterDepth - i);

        // When redirecting the final upsample pass (i == 0) to the trailing lag buffer (writeId),
        // if alpha < 1.0f, blurInto selects SkBlendMode::kSrcOver. Because writeId contains stale
        // blur data from 2 frames ago, blending over it without clearing causes progressive
        // ghosting. To prevent this, prime writeId with the current frame's unblurred input
        // (cascadeNodes[0]) first!
        if (i == 0 && alpha < 1.0f && cascadeNodes[0]) {
            blurInto(targetSurface, chain.mCurrentImageInfos[0].width(),
                     cascadeNodes[0]->makeTemporaryImage(), chain.mCurrentImageInfos[0].bounds(),
                     true, 0, 1.0f, mUpSampleBlurEffect, "UpsampleLagPrimeAsync");
        }

        blurInto(targetSurface, chain.mCurrentImageInfos[i].width(),
                 cascadeNodes[i + 1]->makeTemporaryImage(),
                 chain.mCurrentImageInfos[i + 1].bounds(), true, chain.mStep, alpha,
                 mUpSampleBlurEffect, "UpsampleAsync");
    }

    chain.mIdx = (chain.mIdx + 1) % 2;
    chain.mNeedsPropagation = false;
    return true;
}

bool KawaseBlurDualFilterV2::areBuffersPreallocated(const SkiaGpuContext* context,
                                                    ui::Size displaySize,
                                                    LayerSwapChain* chain) const {
    if (chain == nullptr) return false;
    const bool isProtected = context->supportsProtectedContent();

    // Lie about swap-chain buffers being preallocated on unprotected Ganesh (matches
    // allocateBuffers() returning empty for unprotected Ganesh; Ganesh Vulkan uses internal
    // preallocated surfaces directly in generateTemporaryImage()).
    if (!isProtected &&
        context->getBackend_onlyUseForCriticalWorkarounds() == RenderEngine::SkiaBackend::Ganesh) {
        return true;
    }

    const auto& preallocatedTextures =
            isProtected ? chain->mProtectedTextures : chain->mUnprotectedTextures;
    if (preallocatedTextures[0] == nullptr) {
        return false;
    }

    const ui::Size preallocatedDisplaySize =
            isProtected ? chain->mProtectedDisplaySize : chain->mUnprotectedDisplaySize;
    return displaySize.width <= preallocatedDisplaySize.width &&
            displaySize.height <= preallocatedDisplaySize.height;
}

std::vector<std::shared_ptr<AutoBackendTexture::LocalRef>> KawaseBlurDualFilterV2::allocateBuffers(
        SkiaGpuContext* context, ui::Size size, bool isProtected) {
    std::vector<std::shared_ptr<AutoBackendTexture::LocalRef>> textures;
    if (!isProtected &&
        context->getBackend_onlyUseForCriticalWorkarounds() == RenderEngine::SkiaBackend::Ganesh) {
        return textures;
    }

    const uint64_t usageFlags = isProtected ? kProtectedUsageFlags : kUnprotectedUsageFlags;
    const int32_t side = std::max(size.width, size.height);

    const PixelFormat format = PIXEL_FORMAT_RGBA_8888;

    textures.reserve(kMaxSurfaces);
    size_t totalBytes = 0;
    for (int i = 0; i < kMaxSurfaces; i++) {
        const int newW = std::max(1, static_cast<int>(static_cast<float>(side) / kScales[i]));
        const int newH = std::max(1, static_cast<int>(static_cast<float>(side) / kScales[i]));

        sp<GraphicBuffer> buffer = sp<GraphicBuffer>::make(newW, newH, format, 1, usageFlags,
                                                           "KawaseBlurDualFilterV2");
        if (buffer == nullptr || buffer->initCheck() != OK) {
            ALOGE("Failed to allocate GraphicBuffer for blur pass %d!", i);
            return {};
        }
        std::unique_ptr<SkiaBackendTexture> backendTexture =
                context->makeBackendTexture(buffer->toAHardwareBuffer(), true);
        if (backendTexture == nullptr) {
            ALOGE("Failed to create backend texture for blur pass %d!", i);
            return {};
        }
        auto localRef = std::make_shared<AutoBackendTexture::LocalRef>(std::move(backendTexture),
                                                                       mTextureCleanupMgr);
        textures.push_back(std::move(localRef));
        totalBytes += newW * newH * bytesPerPixel(format);
    }
    ALOGD("Lazily (re)allocated %zu bytes of %s memory for intermediate blur surfaces (%dx%d "
          "display)",
          totalBytes, isProtected ? "protected" : "unprotected", size.width, size.height);
    return textures;
}

void KawaseBlurDualFilterV2::executeCascadeBlur(sk_sp<SkSurface> surfaces[],
                                                const SkImageInfo imageInfos[],
                                                const int filterPasses, const float filterDepth,
                                                const float step,
                                                const bool usesPreallocatedTextures) const {
    for (int i = 0; i < filterPasses; i++) {
        if (!surfaces[i + 1]) break;
        blurInto(surfaces[i + 1], imageInfos[i + 1].width(), surfaces[i]->makeTemporaryImage(),
                 imageInfos[i].bounds(), usesPreallocatedTextures, 0, 1.0f,
                 mHalfResDownSampleBlurEffect, "HalfResDownsample");
    }
    for (int i = filterPasses - 1; i >= 0; i--) {
        if (!surfaces[i] || !surfaces[i + 1]) break;
        blurInto(surfaces[i], imageInfos[i].width(), surfaces[i + 1]->makeTemporaryImage(),
                 imageInfos[i + 1].bounds(), usesPreallocatedTextures, step,
                 std::min(1.0f, filterDepth - i), mUpSampleBlurEffect, "Upsample");
    }
}

} // namespace skia
} // namespace renderengine
} // namespace android
