#include "BoxShadowUtils.h"

#include <common/trace.h>
#include <include/core/SkBitmap.h>
#include <include/core/SkImage.h>
#include <include/core/SkVertices.h>
#include <yasvara_compositor_ffi.h>
#include <cmath>
#include <cstring>

namespace android::renderengine::skia {

// A shadow shader that uses a 9-patch mesh. It works similarly to Skia's
// ShadowRRectOp fragment shader. The distance from the center is normalized
// and used to look up the shadow opacity in a precomputed table (LUT).
//
// We use two uniforms, lutScale and lutBias, to map the distance to the LUT:
//   texX = d * lutScale + lutBias
//
const SkString kEffectSource_BoxShadowEffect(R"(
uniform shader u_blurLUT;
uniform half4  u_shadowColor;
uniform float  u_lutScale;
uniform float  u_lutBias;

half4 main(float2 offset) {
    float d = length(offset);
    float texX = clamp(d * u_lutScale + u_lutBias, 0.0, 255.0);
    half factor = u_blurLUT.eval(float2(texX, 0.5)).a;
    return u_shadowColor * factor;
}
)");

// 256x1 Alpha-8 LUT storing 0.5*erfc(t), t in [-4,+4].
// Skia handles uploading this CPU-backed LUT to the GPU automatically.
static sk_sp<SkImage> makeBlurLUT() {
    constexpr int kSize = 256;
    SkBitmap bmp;
    bmp.allocPixels(SkImageInfo::Make(kSize, 1, kAlpha_8_SkColorType, kPremul_SkAlphaType));
    auto* px = reinterpret_cast<uint8_t*>(bmp.getPixels());
    for (int i = 0; i < kSize; i++) {
        float t = (static_cast<float>(i) / 255.0f) * 8.0f - 4.0f;
        px[i] = static_cast<uint8_t>(0.5f * erfcf(t) * 255.0f + 0.5f);
    }
    bmp.setImmutable();
    return SkImages::PinnableRasterFromBitmap(bmp);
}

// 9-patch mesh
//
//  0 -- 1 ----- 2 -- 3
//  | \  |  \    | /  |
//  4 -- 5 ----- 6 -- 7
//  | /  |  /    | /  |
//  8 -- 9 -----10 --11
//  | /  |  \    | \  |
// 12 --13 -----14 --15
//
// Inner vertices (5,6,9,10): offset = (0,0), d = 0  (fully opaque)
// Edge  vertices:            offset perpendicular to edge, |offset| = 1
// Corner vertices:           offset along 45 degree diagonal, |offset| = 1

static constexpr uint16_t kIndices[54] = {
        // Top row
        0, 4, 5, 0, 5, 1, 1, 5, 6, 1, 6, 2, 2, 6, 3, 3, 6, 7,
        // Middle row
        4, 8, 5, 5, 8, 9, 5, 9, 6, 6, 9, 10, 6, 10, 7, 7, 10, 11,
        // Bottom row
        8, 12, 9, 9, 12, 13, 9, 13, 14, 9, 14, 10, 10, 14, 15, 10, 15, 11};

// This table defines the offset directions for the 16 vertices in row-major order.
// We intentionally leave corner offsets un-normalized (e.g., -1, -1) so the
// distance calculation scales evenly in all directions.
static constexpr float kOffsets[16][2] = {
        {-1, -1}, {0, -1}, {0, -1}, {1, -1}, {-1, 0}, {0, 0}, {0, 0}, {1, 0},
        {-1, 0},  {0, 0},  {0, 0},  {1, 0},  {-1, 1}, {0, 1}, {0, 1}, {1, 1},
};

static sk_sp<SkVertices> buildShadowMesh(const SkRect& rect, float cornerRadius, float spreadRadius,
                                         float offsetX, float offsetY, float sigma) {
    float cr = cornerRadius + spreadRadius;
    float extent = sigma * 3.0f;

    SkRect layerRect = rect.makeOutset(spreadRadius, spreadRadius).makeOffset(offsetX, offsetY);

    // Calculate the inner rectangle so the rounded corners fit inside the corner quads.
    float insetX = fminf(cr, layerRect.width() * 0.5f);
    float insetY = fminf(cr, layerRect.height() * 0.5f);

    float xs[4] = {layerRect.fLeft - extent, layerRect.fLeft + insetX, layerRect.fRight - insetX,
                   layerRect.fRight + extent};
    float ys[4] = {layerRect.fTop - extent, layerRect.fTop + insetY, layerRect.fBottom - insetY,
                   layerRect.fBottom + extent};

    SkVertices::Builder builder(SkVertices::kTriangles_VertexMode, 16, 54,
                                SkVertices::kHasTexCoords_BuilderFlag);
    SkPoint* positions = builder.positions();
    SkPoint* texcoords = builder.texCoords();

    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) {
            int i = r * 4 + c;
            positions[i] = {xs[c], ys[r]};
            texcoords[i] = {kOffsets[i][0], kOffsets[i][1]};
        }
    }

    memcpy(builder.indices(), kIndices, sizeof(kIndices));
    return builder.detach();
}

BoxShadowUtils::BoxShadowUtils(RuntimeEffectManager& manager) : mManager(manager) {
    mBlurLUT = makeBlurLUT();
}

void BoxShadowUtils::drawBoxShadows(SkCanvas* canvas, const SkRect& rect, float cornerRadius,
                                    const android::gui::BoxShadowSettings& settings,
                                    bool supportsFpk, bool isInteriorOccluded,
                                    const sk_sp<SkColorFilter>& colorTransform) {
    SFTRACE_NAME("drawBoxShadows_MultipleLayers");
    if (settings.boxShadows.empty()) {
        return;
    }

    auto lutShader = mBlurLUT->makeShader(SkTileMode::kClamp, SkTileMode::kClamp,
                                          SkSamplingOptions(SkFilterMode::kLinear));

    // Draw each shadow layer separately (ambient first, key on top).
    for (size_t i = settings.boxShadows.size(); i > 0; i--) {
        const auto& params = settings.boxShadows[i - 1];

        float sigma = convertBlurUserRadiusToSigma(params.blurRadius);
        float cr = cornerRadius + params.spreadRadius;
        float invSigmaSqrt2 = 1.0f / (sigma * 1.41421356f);

        // The distance d in the range [0, 1] maps to an SDF value in the range [-cr, +3 * sigma]
        // along straight edges.
        float distScale = invSigmaSqrt2 * (255.0f / 8.0f);
        float lutScale = (cr + 3.0f * sigma) * distScale;
        float lutBias = -cr * distScale + 127.5f;

        auto mesh = buildShadowMesh(rect, cornerRadius, params.spreadRadius, params.offsetX,
                                    params.offsetY, sigma);
        if (!mesh) continue;

        SkRuntimeShaderBuilder builder(mManager.mKnownEffects[kBoxShadowEffect]);
        builder.uniform("u_shadowColor") = SkColor4f::FromColor(params.color);
        builder.uniform("u_lutScale") = lutScale;
        builder.uniform("u_lutBias") = lutBias;
        builder.child("u_blurLUT") = lutShader;

        SkPaint paint;
        paint.setAntiAlias(false);
        paint.setColorFilter(colorTransform);
        paint.setShader(builder.makeShader());

        canvas->drawVertices(mesh, SkBlendMode::kDst, paint);
    }

    if (supportsFpk && isInteriorOccluded) {
        SFTRACE_NAME("FPKOpt_MultipleLayers");
        float kSin45Deg = 0.70710678118f;
        SkRect killRect = rect;
        float inset = (1.0f - kSin45Deg) * cornerRadius;
        killRect.inset(inset, inset);
        // Must be pixel aligned to generate glClear
        killRect.fLeft = ceilf(killRect.fLeft);
        killRect.fTop = ceilf(killRect.fTop);
        killRect.fRight = floorf(killRect.fRight);
        killRect.fBottom = floorf(killRect.fBottom);
        SkPaint p;
        p.setAntiAlias(false);
        p.setColor(0);
        // This optimization is just for Ganesh and can be removed once graphite is
        // enabled.
        // E.g. on ARM Mali-G710 MP7 with 4 chrome windows open this
        // reduces GPU work period from 16ms to 10ms.
        p.setBlendMode(SkBlendMode::kSrc);
        canvas->drawRect(killRect, p);
    }
}

void BoxShadowUtils::drawBorder(SkCanvas* canvas, const SkRect& rect, float cornerRadius,
                                const SkColor4f& color, float borderWidth,
                                const sk_sp<SkColorFilter>& colorTransform) {
    SFTRACE_CALL();
    if (borderWidth <= 0) return;

    // Prepare color and transparent color for fringe
    SkColor c = color.toSkColor();
    SkColor c0 = SkColorSetA(c, 0);

    // Max segments is 16: nPerim = 68, vertexCount = 272, indexCount = 1224.
    SkPoint pos[272];
    SkColor colors[272];
    uint16_t indices[1224];

    static_assert(sizeof(SkPoint) == 2 * sizeof(float));
    const YasBorderMeshCounts counts = yasvara_renderengine_build_border_mesh(
            rect.fLeft, rect.fTop, rect.fRight, rect.fBottom, cornerRadius, borderWidth, c, c0,
            reinterpret_cast<float*>(pos), colors, indices);
    if (counts.vertex_count == 0 || counts.index_count == 0) return;

    sk_sp<SkVertices> vertices = SkVertices::MakeCopy(
            SkVertices::kTriangles_VertexMode, static_cast<int>(counts.vertex_count), pos, nullptr,
            colors, static_cast<int>(counts.index_count), indices);

    SkPaint paint;
    paint.setColor(SK_ColorWHITE);
    paint.setBlendMode(SkBlendMode::kSrcOver);
    paint.setAntiAlias(false);
    paint.setColorFilter(colorTransform);
    canvas->drawVertices(vertices, SkBlendMode::kModulate, paint);
}
} // namespace android::renderengine::skia
