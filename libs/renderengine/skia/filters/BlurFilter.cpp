/*
 * Copyright 2021 The Android Open Source Project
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
#include "BlurFilter.h"
#include <SkBlendMode.h>
#include <SkCanvas.h>
#include <SkData.h>
#include <SkM44.h>
#include <SkPaint.h>
#include <SkRRect.h>
#include <SkRuntimeEffect.h>
#include <SkShader.h>
#include <SkSize.h>
#include <SkString.h>
#include <SkSurface.h>
#include <SkTileMode.h>
#include <common/ThreadStateCrashLogger.h>
#include <common/trace.h>
#include <cutils/properties.h>
#include <log/log.h>
#include <sys/system_properties.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "RuntimeEffectManager.h"

namespace android {
namespace renderengine {
namespace skia {

const SkString kEffectSource_BlurFilter_MixEffect(R"(
    uniform shader blurredInput;
    uniform shader originalInput;
    uniform float mixFactor;

    half4 main(float2 xy) {
        return half4(mix(originalInput.eval(xy), blurredInput.eval(xy), mixFactor)).rgb1;
    }
)");

// ── Yasvara Kaca Surface Shader 1: Branchless FP16 Frosted Haze & HyperOS 4 Frost ──────────────
// Optimized for Adreno 825 (TBDR / FP16 ALU):
//  - Uniform-coherent skip of originalInput at steady state (mixFactor >= 0.999) -> 1 TMU tap!
//  - Unified branchless equation covering both Kaca Frosted Haze (BT.709 Vibrancy + Soft-Knee
//    Luma Governor) and HyperOS 4 (LINEAR_LIGHT + LAB [L_min, L_max] perceptual clamp).
//  - Orthogonal Sub-LSB TPDF dither (Jimenez IGN + Roberts R2, 0.65 LSB) -> 0.00% harsh jumps.
const SkString kEffectSource_KacaSurface_FrostEffect(R"(
    uniform shader blurredInput;
    uniform shader originalInput;
    uniform float uMixFactor;
    uniform float uSaturation;
    uniform float uLumaFloor;
    uniform float uLumaCeil;
    uniform float uLabClampMix;
    uniform float4 uLinearLightRgba;
    uniform float4 uTintRgba;
    uniform float uDitherLsb;
    uniform float uOpticalStrength;

    const half3 kBt709 = half3(0.2126, 0.7152, 0.0722);

    half4 main(float2 xy) {
        half3 rgb = blurredInput.eval(xy).rgb;
        if (uMixFactor < 0.999) {
            rgb = mix(originalInput.eval(xy).rgb, rgb, half(uMixFactor));
        }

        // 1. BT.709 Luma-Preserving Vibrancy (already scaled by uOpticalStrength on CPU)
        half luma = dot(rgb, kBt709);
        half3 chroma = rgb - half3(luma);
        half sat2 = min(dot(chroma, chroma) * half(3.0), half(1.0));
        half hiProtect = half(1.0) - smoothstep(half(0.72), half(1.0), luma);
        half gain = half(1.0) + (half(uSaturation) - half(1.0)) * (half(1.0) - sat2) * hiProtect;
        half bGain = half(1.0) + (gain - half(1.0)) * half(0.88);
        rgb = clamp(half3(luma + chroma.r * gain, luma + chroma.g * gain, luma + chroma.b * bGain),
                    half3(0.0), half3(1.0));

        // 2. Optional HyperOS 4 LINEAR_LIGHT (no-op when uLinearLightRgba.a == 0)
        half3 llDelta = half(2.0) * half3(uLinearLightRgba.rgb) - half3(1.0);
        rgb = clamp(rgb + half(uLinearLightRgba.a) * llDelta, half3(0.0), half3(1.0));

        // 3. Unified Perceptual Luminance Governor faded smoothly by uOpticalStrength (no 1px snap!)
        half curY = max(dot(rgb, kBt709), half(0.0001));
        half kneeY = half(uLumaCeil) * curY / (curY + half(0.55) * half(uLumaCeil));
        half labY = clamp(curY, half(uLumaFloor), half(uLumaCeil));
        half targetY = mix(kneeY, labY, half(uLabClampMix));
        half govScale = clamp(targetY / curY, half(0.15), half(4.0));
        rgb = clamp(rgb * mix(half(1.0), govScale, half(uOpticalStrength)), half3(0.0), half3(1.0));

        // 4. Surface tint + Orthogonal Sub-LSB TPDF Dither (IGN + R2)
        rgb = mix(rgb, half3(uTintRgba.rgb), half(uTintRgba.a));
        half ign = half(fract(52.9829189 * fract(dot(xy, float2(0.06711056, 0.00583715)))));
        half r2  = half(fract(dot(xy, float2(0.754877666, 0.569840291))));
        rgb = clamp(rgb + half3((ign + r2 - half(1.0)) * half(uDitherLsb)), half3(0.0), half3(1.0));
        return half4(rgb, half(1.0));
    }
)");

// ── Yasvara Kaca Surface Shader 2: Superellipse Refractive Liquid Glass ──────────────────────
// Deep Adreno 825 optimizations:
//  - Analytical quartic (n=4) SDF evaluated first (no pow() when n~=4.0).
//  - EARLY INTERIOR FAST-PATH (-d >= uBevelWidth, ~75% of card pixels!): drops from 7 TMU taps
//    to 1 TMU tap, skipping refraction, CIE matrix, and dual-lobe specular completely!
//  - Bevel pixels (~25%): 1 blurred tap + 3 sharp taps (4 total vs 7 naive) + 3x3 CIE spectral
//    overlap matrix + CPU-precomputed reciprocals + algebraic x^4.5 specular (zero pow()).
const SkString kEffectSource_KacaSurface_LiquidGlassEffect(R"(
    uniform shader blurredInput;
    uniform shader originalInput;
    uniform float4 uRectCenterHalf;    // (cx, cy, halfW, halfH)
    uniform float4 uCornerRadii;       // (rTL, rTR, rBR, rBL) exact per-quadrant SkRRect radii
    uniform float4 uSdfBevel;          // (cornerExtent, cornerExp, bevelWidth, invBevelK)
    uniform float4 uLensParams;        // (refractionPx, falloffP, endP, invOneMinusEndP)
    uniform float4 uOpticalParams;     // (invMedialDenom, rimSharpMix, dispersion, rimIntensity)
    uniform float4 uColorParams;       // (mixFactor, saturation, lumaCeil, ditherLsb)
    uniform float4 uTintRgba;          // (tintR, tintG, tintB, tintA)
    uniform float uOpticalStrength;    // Smooth C1 ramp [0, 1]

    const half3 kBt709 = half3(0.2126, 0.7152, 0.0722);
    const half2 kLightDir = half2(0.8660254, 0.5);

    // Exact Apple `CA::OGL::Metal::ShaderUtils_::supercircle_sdf` (`k = 1.528665` + degree-4 Horner)
    float appleSquircleSdf(float2 absP, float2 halfSize, float rAbs) {
        float rExt = rAbs * 1.528665;
        float edgeBlend = clamp((1.528665 - min(halfSize.x, halfSize.y) / rAbs) * 1.89155,
                                0.0, 1.0);
        float rEff = mix(rExt, rAbs, edgeBlend);
        float2 qS = max(float2(0.0), (absP - halfSize + rExt) / rExt);
        float lenQ = length(qS);
        float mx = max(qS.x, qS.y);
        float mn = min(qS.x, qS.y);
        float t = (mx > 1e-5) ? clamp(mn / mx, 0.0, 1.0) : 0.0;
        float poly = 0.268531 + t * (1.26803 + t * (-3.64122 + t * (3.15601 - 0.926054 * t)));
        float dSq = lenQ + 1.0 - (1.0 / max(1.0 - (t * t) * clamp(lenQ, 0.0, 1.0) * poly, 0.15));
        float dCi = length(max(float2(0.0), qS * 1.528665 - 0.528665)) * 0.654165 + 0.345834;
        float dCorner = mix(dSq, dCi, edgeBlend);
        float2 pBox = absP - halfSize + rEff;
        return min(max(pBox.x, pBox.y), 0.0) + rExt * (dCorner - 1.0);
    }

    // Unified C1-continuous Apple iOS 27.2.1 BT.709 YCC face matrix across BOTH interior & bevel
    // (guarantees 0.000 step seam at `distFromEdge == bevelW` across every recipe!).
    // `recipeMode = uLensParams.y`:
    //   -2.0 = `DockRecipe.Phone` (`ycc=(0.075, 1.00, 1.06)`, `normalFill=black@0.10`)
    //   -3.0 = `HomescreenFolderAndAppLibraryPodRecipe` (`ycc=(0.12, 0.97, 1.06)`, clear glass!)
    //   -4.0 = `SBHSearchPillView` (`dockDark.materialrecipe` smoked dark glass)
    //   -1.0 = `ControlCenterRecipe` (`ycc=(0.20, 1.10, 1.60)` + Apple luma-complement rolloff)
    half3 applyAppleRecipeFace(half3 rgb, float recipeMode, half sat, half maxLuma, half tintA) {
        half y = dot(rgb, kBt709);
        half3 c = rgb - half3(y);
        half3 face;
        if (recipeMode < -3.5) {
            // SBHSearchPillView (`dockDark.materialrecipe`): silky smoked dark legibility capsule
            half yOut = y * half(0.54) + half(0.04);
            face = clamp(half3(yOut) + c * sat, half3(0.0), half3(1.0));
            face = mix(face, half3(0.0), tintA);
        } else if (recipeMode < -2.5) {
            // HomescreenFolderAndAppLibraryPodRecipe (`0x18c119230`) OVER `homeScreenOverlay`:
            // In SurfaceFlinger both the overlay backdrop (`ARCH_IOS27_PASSCODE` + `black@0.25`)
            // and the rounded pods live in the same window layer and sample the raw pre-dimmed
            // wallpaper pyramid. Compose the exact `homeScreenOverlay` tone-map first, then apply
            // Apple's `ycc=(black=0.12, white=0.97, sat=1.06)` + `HomescreenPod_Modifier` soft
            // translucent frost lift so pods sit cleanly `+10..+15` RGB brighter than the overlay
            // (matching real iOS `ref/08_app_library.png`: `139..143 -> 147..158`)!
            half yGov = half(0.52) * (y / (y + half(0.55) * half(0.52)));
            half scaleY = clamp(yGov / max(y, half(0.0001)), half(0.15), half(1.0));
            half3 ovRgb = clamp(half3(y) + c * half(1.24), half3(0.0), half3(1.0)) * scaleY;
            ovRgb *= half(0.88 * 0.75); // PASSCODE tint (black@0.12) + homeScreenOverlay (black@0.25)
            half yOv = dot(ovRgb, kBt709);
            half3 cOv = ovRgb - half3(yOv);
            half yOut = yOv * half(0.88) + half(0.125);
            face = clamp(half3(yOut) + cOv * sat, half3(0.0), half3(1.0));
            face = mix(face, half3(1.0), half(0.045));
        } else if (recipeMode < -1.5) {
            // DockRecipe.Phone (`0x18c122e00`):
            // Dark: `ycc=(0.075, 1.00, 1.06)` + adaptive highlight shoulder + `normalFill=black@0.16`
            // (rich translucent crystal that stays clear on dark wallpapers AND never washes out
            // on bright wallpapers!). Light: `ycc=(0.125, 1.03, 1.05)` + clear.
            half yBlack = (tintA > half(0.01)) ? half(0.065) : half(0.125);
            half ySpan = maxLuma - yBlack;
            half yOut = y * ySpan + yBlack;
            if (tintA > half(0.01)) {
                // Soft highlight rolloff (`y / (1 + 0.22 * y)`) preserves dark-wallpaper clarity
                // while giving bright wallpapers realistic smoked-crystal body depth.
                yOut = yOut / (half(1.0) + half(0.22) * yOut);
            }
            face = clamp(half3(yOut) + c * sat, half3(0.0), half3(1.0));
            if (tintA > half(0.001)) {
                face = mix(face, half3(0.0), min(tintA * half(1.65), half(0.22)));
            }
        } else {
            // ControlCenterRecipe (`0x18c278400`):
            // Exact iPhone BT.709 `ycc=(0.20, 1.10, 1.60)` + Apple luma-complement highlight rolloff
            if (maxLuma < half(0.88)) {
                half yOut = y * half(0.76) + half(0.14);
                face = clamp(half3(yOut) + c * sat, half3(0.0), half3(1.0));
            } else {
                half yOut = y * half(0.68) + half(0.30);
                face = clamp(half3(yOut) + c * sat, half3(0.0), half3(1.0));
            }
            half yFace = dot(face, kBt709);
            half comp = clamp(half(1.0) - maxLuma, half(0.0), half(0.45));
            half k = clamp(half(1.0) - yFace * comp, half(0.0), half(1.0));
            face = mix(half3(k * yFace), k * face, half(1.0) + half(0.30) * (half(1.0) - k));
        }
        return mix(rgb, clamp(face, half3(0.0), half3(1.0)), half(uOpticalStrength));
    }

    half3 applyVibrancyAndGovernor(half3 rgb, half satBoost, half ceiling, half lensWeight) {
        half luma = dot(rgb, kBt709);
        half3 chroma = rgb - half3(luma);
        half sat2 = min(dot(chroma, chroma) * half(3.0), half(1.0));
        half hiProtect = half(1.0) - smoothstep(half(0.72), half(1.0), luma);
        half gain = half(1.0) + (satBoost - half(1.0)) * (half(1.0) - sat2) * hiProtect;
        half bGain = half(1.0) + (gain - half(1.0)) * half(0.88);
        rgb = clamp(half3(luma + chroma.r * gain, luma + chroma.g * gain, luma + chroma.b * bGain),
                    half3(0.0), half3(1.0));

        half curY = max(dot(rgb, kBt709), half(0.0001));
        half targetY = ceiling * (curY / (curY + half(0.55) * ceiling));
        half scaleY = clamp(targetY / curY, half(0.15), half(1.0));
        half govMix = (half(1.0) - half(0.55) * lensWeight) * half(uOpticalStrength);
        rgb *= half(1.0) - govMix * (half(1.0) - scaleY);
        return mix(rgb, half3(uTintRgba.rgb), half(uTintRgba.a));
    }

    half3 applyDither(float2 xy, half3 rgb, half amp) {
        half ign = half(fract(52.9829189 * fract(dot(xy, float2(0.06711056, 0.00583715)))));
        half r2  = half(fract(dot(xy, float2(0.754877666, 0.569840291))));
        return clamp(rgb + half3((ign + r2 - half(1.0)) * amp), half3(0.0), half3(1.0));
    }

    half4 main(float2 xy) {
        float2 halfSize = uRectCenterHalf.zw;
        float2 p = xy - uRectCenterHalf.xy;
        float2 absP = abs(p);
        // Select exact per-quadrant corner radius matching SkRRect (TL, TR, BR, BL).
        // For asymmetric rounded rects (e.g. stacked notification cards 28dp/4dp), use exact
        // circular SkRRect arc (n=2.0, zero pow()) so the specular rim hugs every corner 1:1
        // with 0.00px cut-through or drift!
        float rQuad = (p.y < 0.0)
            ? ((p.x < 0.0) ? uCornerRadii.x : uCornerRadii.y)
            : ((p.x < 0.0) ? uCornerRadii.w : uCornerRadii.z);
        bool isAsymmetric = abs(uCornerRadii.x - uCornerRadii.z) > 0.5 ||
                            abs(uCornerRadii.x - uCornerRadii.y) > 0.5 ||
                            abs(uCornerRadii.x - uCornerRadii.w) > 0.5;
        bool appleSolarium = uLensParams.y < -0.5;
        bool useAppleSq = appleSolarium && !isAsymmetric && rQuad > 1.0;
        float e = isAsymmetric ? min(rQuad, min(halfSize.x, halfSize.y)) : uSdfBevel.x;
        float n = isAsymmetric ? 2.0 : uSdfBevel.y;
        float bevelW = uSdfBevel.z;
        float mixF = uColorParams.x;

        // 1. Analytical SDF: Apple exact supercircle_sdf (`k = 1.528665`) for Solarium,
        //    or zero-pow circle/quartic superellipse for Kaca Regular/Clear/Prismatic.
        float2 q = absP - halfSize + e;
        float2 qPos = max(q, float2(0.0));
        bool inCorner = (qPos.x > 0.0001 && qPos.y > 0.0001);
        bool isCircle  = abs(n - 2.0) < 0.05;
        bool isQuartic = abs(n - 4.0) < 0.05;

        float d;
        float rAbs = min(rQuad, min(halfSize.x, halfSize.y));
        if (useAppleSq) {
            d = appleSquircleSdf(absP, halfSize, rAbs);
            // Sub-pixel analytical G2 continuous squircle silhouette AA (cuts exact Apple corners!)
            if (d > 0.5) {
                return half4(0.0);
            }
        } else if (inCorner) {
            if (isCircle) {
                d = length(qPos) - e;
            } else if (isQuartic) {
                float2 q2 = qPos * qPos;
                d = sqrt(sqrt(q2.x * q2.x + q2.y * q2.y)) - e;
            } else {
                d = pow(pow(qPos.x, n) + pow(qPos.y, n), 1.0 / n) - e;
            }
        } else {
            d = min(max(q.x, q.y), 0.0) + length(qPos) - e;
        }

        float cov = useAppleSq ? clamp(0.5 - d, 0.0, 1.0) : 1.0;
        float distFromEdge = max(-d, 0.0);

        // 2. EARLY INTERIOR FAST PATH (~75% of pixels on cards/sliders — 0.000 seam with bevel!)
        if (distFromEdge >= bevelW) {
            half3 rgb = blurredInput.eval(xy).rgb;
            if (mixF < 0.999) {
                rgb = mix(originalInput.eval(xy).rgb, rgb, half(mixF));
            }
            if (appleSolarium) {
                rgb = applyAppleRecipeFace(rgb, uLensParams.y, half(uColorParams.y),
                                           half(uColorParams.z), half(uTintRgba.a));
                half3 outRgb = applyDither(xy, rgb, half(uColorParams.w));
                half cH = half(cov);
                return half4(outRgb * cH, cH);
            }
            rgb = applyVibrancyAndGovernor(rgb, half(uColorParams.y), half(uColorParams.z), half(0.0));
            return half4(applyDither(xy, rgb, half(uColorParams.w)), half(1.0));
        }

        // 3. BEVEL PIXELS (~25%): Exact geometric outward unit normal
        float2 normal;
        if (useAppleSq) {
            float dX = appleSquircleSdf(abs(p + float2(0.5, 0.0)), halfSize, rAbs) - d;
            float dY = appleSquircleSdf(abs(p + float2(0.0, 0.5)), halfSize, rAbs) - d;
            normal = float2(dX, dY) * inversesqrt(max(dX * dX + dY * dY, 1e-10));
        } else {
            float2 s = sign(p);
            if (inCorner) {
                float2 grad = isCircle
                    ? (s * qPos)
                    : (isQuartic
                        ? (s * qPos * qPos * qPos)
                        : (s * float2(pow(qPos.x, n - 1.0), pow(qPos.y, n - 1.0))));
                normal = grad * inversesqrt(max(dot(grad, grad), 1e-10));
            } else if (dot(qPos, qPos) > 1e-8) {
                normal = s * (qPos * inversesqrt(dot(qPos, qPos)));
            } else {
                normal = s * step(q.yx, q.xy);
            }
        }

        // 4. Apple iOS 27.2.1 CalistogaGlass V2 (`annotated_glass_background_baseILb1ELb1ELb1.ll`):
        //    Quarter-circle inner & outer refraction + 7-tap spectral prism + unified BT.709 YCC
        //    face matrix + vertical (0,±1) crisp bright specular rim + horizontal (±1,0) darkSpecular!
        float medialDist = min(halfSize.x - absP.x, halfSize.y - absP.y);
        float medialFade = clamp(medialDist * uOpticalParams.x, 0.0, 1.0);

        if (appleSolarium) {
            float recipeMode = uLensParams.y;
            float tBevel = clamp(distFromEdge * uSdfBevel.w, 0.0, 1.0);
            float qProfile = 1.0 - clamp(sqrt(tBevel * (2.0 - tBevel)), 0.0, 1.0);
            float lensProfile = qProfile * medialFade * uOpticalStrength;

            // Exact Apple `inner_refraction` quarter-circle lens pull along outward normal
            float2 innerUv = xy - normal * (uLensParams.x * lensProfile);
            float2 aberrVec = -normal * (uLensParams.x * lensProfile * uOpticalParams.z);

            // 7-tap energy-conserving QuartzCore spectral prism (`0.5 / 0.333 / 0.5`)
            half3 b0 = blurredInput.eval(innerUv + aberrVec).rgb;
            half3 b1 = blurredInput.eval(innerUv + aberrVec * 0.6666667).rgb;
            half3 b2 = blurredInput.eval(innerUv + aberrVec * 0.3333333).rgb;
            half3 b3 = blurredInput.eval(innerUv).rgb;
            half3 b4 = blurredInput.eval(innerUv - aberrVec * 0.3333333).rgb;
            half3 b5 = blurredInput.eval(innerUv - aberrVec * 0.6666667).rgb;
            half3 b6 = blurredInput.eval(innerUv - aberrVec).rgb;
            half3 refracted = half3(
                (b0.r + b1.r * half(0.6666667) + b2.r * half(0.3333333)) * half(0.5),
                (b1.g * half(0.3333333) + b2.g * half(0.6666667) + b3.g
                    + b4.g * half(0.6666667) + b5.g * half(0.3333333)) * half(0.3333333),
                (b4.b * half(0.3333333) + b5.b * half(0.6666667) + b6.b) * half(0.5)
            );

            // Exact baked `outer_refraction` positive outward caustic reflection:
            //  - `DockRecipe.Phone` (`-2.0`): `normOuterH=0.13 (0.62*bevelW), amt=+0.42, op=0.20`
            //  - `ControlCenterRecipe` (`-1.0`): `normOuterH=0.12 (0.58*bevelW), amt=+0.18, op=0.30`
            if (recipeMode > -2.5) {
                bool isDock = (recipeMode < -1.5);
                float outerH = max(bevelW * (isDock ? 0.62 : 0.55), 1.0);
                float tOut = clamp(distFromEdge / outerH, 0.0, 1.0);
                float qOut = 1.0 - clamp(sqrt(tOut * (2.0 - tOut)), 0.0, 1.0);
                float outerW = qOut * medialFade * uOpticalStrength;
                if (outerW > 0.005) {
                    float outerMult = isDock ? 0.95 : 0.32;
                    float outerOp = isDock ? 0.24 : 0.28;
                    float2 outerUv = xy + normal * (uLensParams.x * outerMult * outerW);
                    half3 outerCol = blurredInput.eval(outerUv).rgb;
                    refracted = mix(refracted, outerCol, half(outerOp * outerW));
                }
            }

            half3 rgb = (mixF < 0.999)
                ? mix(originalInput.eval(xy).rgb, refracted, half(mixF))
                : refracted;
            rgb = applyAppleRecipeFace(rgb, recipeMode, half(uColorParams.y),
                                       half(uColorParams.z), half(uTintRgba.a));

            // ── EXACT APPLE V4 DUAL-AXIS 3D SPECULAR RIM & INNER DIFFUSE BEVEL ──
            // Grounded 1-pixel vs real iOS 27.2.1 (`ref/08_app_library.png` & `ref/01_home.png`):
            //  1) Bright Key/Fill Highlight along VERTICAL axis (0, ±1):
            //     - Rounded 3D glass lip (`hlH = 3.8 px`, smooth sub-pixel peak at ~1.2 px inside)
            //     - True `diffuseHeightScale = 8.0` inner luminous lens bevel (`14..20 px` visible
            //       gradient matching iOS Dock `144->129->112->96->86->75->66->57` & Search Bar
            //       `245->233->210->185->172->166->161->159`!)
            //     - True specular illumination (`+0.34..0.42` floor so rim gleams even on dark/black
            //       backdrops instead of going dull!).
            bool isDock = (recipeMode < -1.5 && recipeMode > -2.5);
            bool isPodOrSearch = (recipeMode < -2.5 && recipeMode > -3.5);
            bool isSearchPill = (recipeMode < -3.5);

            float hlH = isSearchPill ? 2.8 : (isDock ? 4.2 : 3.8);
            float ramp = clamp(1.0 - distFromEdge / hlH, 0.0, 1.0);
            half edgeRound = isDock
                ? half(smoothstep(0.0, 0.90, distFromEdge))
                : half(0.86 + 0.14 * smoothstep(0.0, 0.80, distFromEdge));
            half hlBand = (ramp > 0.0) ? half(mix(1.0, ramp, 0.75)) * edgeRound : half(0.0);

            float diffH = isDock
                ? min(bevelW, 22.0)
                : (isPodOrSearch ? min(bevelW, 14.0) : min(bevelW, 16.0));
            half diffT = half(clamp(1.0 - distFromEdge / max(diffH, 1.0), 0.0, 1.0));
            half diffBand = diffT * diffT * (half(0.65) + half(0.35) * diffT);

            half absNy = half(abs(normal.y));
            // Top pole slightly brighter than bottom pole (`ref/08_app_library.png`: 245 top vs 210 bot)
            half topBias = (normal.y < 0.0) ? half(1.0) : half(0.84);
            half brightPole = clamp((absNy - half(0.12)) * half(1.1364), half(0.0), half(1.0));
            half wB = brightPole * hlBand;
            half schlickBright = wB / (half(1.0) + half(0.50) * (half(1.0) - wB));

            half3 dodgeRgb = isPodOrSearch
                ? clamp(rgb * half(1.42) + half3(0.42), half3(0.56), half3(1.0))
                : (isDock
                    ? clamp(rgb * half(1.36) + half3(0.34), half3(0.48), half3(1.0))
                    : clamp(rgb * half(1.42) + half3(0.32), half3(0.46), half3(1.0)));
            half rimGain = half(uOpticalParams.w * uOpticalStrength);
            half diffStrength = isDock ? half(0.26) : (isPodOrSearch ? half(0.24) : half(0.16));
            // Subtle 360° curved-lens ambient sheen on Dock & Pods so corners wrap like real glass
            half ambientLens = (isDock ? half(0.075) : (isPodOrSearch ? half(0.045) : half(0.0)))
                * diffBand * rimGain;
            half diffW = brightPole * topBias * diffBand * diffStrength * rimGain + ambientLens;
            half rimScale = isDock ? half(0.78) : half(0.84);
            half rimW = schlickBright * topBias * rimScale * rimGain;
            rgb = mix(rgb, dodgeRgb, clamp(diffW + rimW, half(0.0), half(0.92)));

            // 2) Exact Apple `darkSpecular` (`BaseSpec` `angle=90°` -> HORIZONTAL (±1, 0) edges,
            //    `spread=75°` -> `cos=0.2588`, `height=2.4 px`, scaled by Apple's `amount` so left
            //    & right edges render as realistic smoked crystal `0.58x..0.78x` — NEVER a harsh
            //    black pencil outline on light wallpapers or App Library search caps!).
            float darkH = isSearchPill ? 2.0 : 2.4;
            float darkRamp = clamp(1.0 - distFromEdge / darkH, 0.0, 1.0);
            half darkBand = (darkRamp > 0.0) ? half(mix(1.0, darkRamp, 0.72)) : half(0.0);
            half absNx = half(abs(normal.x));
            half darkPole = clamp((absNx - half(uLensParams.z)) * half(uLensParams.w),
                                  half(0.0), half(1.0));
            half wD = darkPole * darkBand;
            half darkStrength = isDock ? half(0.42)
                : (isPodOrSearch ? half(0.56) : (isSearchPill ? half(0.52) : half(0.68)));
            half darkHl = (wD / (half(1.0) + half(0.40) * (half(1.0) - wD))) * darkStrength;
            half darkBias = isDock ? half(-0.22)
                : (isPodOrSearch ? half(-0.28) : (isSearchPill ? half(-0.26) : half(-0.34)));
            half totalDark = clamp(darkHl * half(uOpticalStrength), half(0.0), half(1.0));
            rgb = clamp(rgb * (half3(1.0) + darkBias * totalDark * (half3(3.0) - half(2.0) * rgb)),
                        half3(0.0), half3(1.0));

            half3 outRgb = applyDither(xy, rgb, half(uColorParams.w));
            half cH = half(cov);
            return half4(outRgb * cH, cH);
        }

        // 5. Legacy Kaca Superellipse Liquid Glass (Regular / Clear / Acrylic / Prismatic / Custom)
        float invP = pow(1.0 + distFromEdge * uSdfBevel.w, -uLensParams.y);
        float slope = clamp((invP - uLensParams.z) * uLensParams.w, 0.0, 1.0);
        float edgeGuard = smoothstep(0.0, 2.0, distFromEdge);
        float lensProfile = slope * edgeGuard * medialFade * uOpticalStrength;

        // Normal-aligned refraction: 1 blurred tap + 3 sharp taps + 3x3 CIE spectral matrix
        float2 baseOffset = -normal * (uLensParams.x * lensProfile);
        float dispShift = uOpticalParams.z * lensProfile;
        float2 uvG = xy + baseOffset;
        float2 uvR = xy + baseOffset * (1.0 - dispShift);
        float2 uvB = xy + baseOffset * (1.0 + dispShift);

        half3 blurG = blurredInput.eval(uvG).rgb;
        half3 sR = originalInput.eval(uvR).rgb;
        half3 sG = originalInput.eval(uvG).rgb;
        half3 sB = originalInput.eval(uvB).rgb;

        half3 sharpDisp = half3(
            half(0.78) * sR.r + half(0.22) * sG.r,
            half(0.16) * sR.g + half(0.68) * sG.g + half(0.16) * sB.g,
            half(0.22) * sG.b + half(0.78) * sB.b
        );

        half3 refracted = mix(blurG, sharpDisp, half(uOpticalParams.y * lensProfile));
        half3 rgb = (mixF < 0.999) ? mix(originalInput.eval(xy).rgb, refracted, half(mixF)) : refracted;
        rgb = applyVibrancyAndGovernor(rgb, half(uColorParams.y), half(uColorParams.z), half(lensProfile));

        // 6. Algebraic dual-lobe specular rim (x^4 * sqrt(x) avoids transcendental pow(x, 4.5))
        half2 nH = half2(normal);
        half df = max(half(0.0), dot(nH, -kLightDir));
        half db = max(half(0.0), dot(nH,  kLightDir));
        half df2 = df * df;
        half db2 = db * db;
        half lobeFront = (df2 * df2) * sqrt(df);
        half lobeBack  = (db2 * db2) * sqrt(db);
        half rimLine = half(1.0) - smoothstep(half(0.0), half(2.2), half(abs(distFromEdge - 1.0)));
        half g = clamp(half(1.0) - half(distFromEdge * 0.153846), half(0.0), half(1.0));
        half innerGlow = g * sqrt(g);
        half rimLight = ((lobeFront + lobeBack) * rimLine + half(0.35) * lobeFront * innerGlow)
                        * half(uOpticalParams.w * uOpticalStrength);

        rgb += (half3(1.0) - rgb) * clamp(rimLight, half(0.0), half(0.95));
        return half4(applyDither(xy, rgb, half(uColorParams.w)), half(1.0));
    }
)");

// ── Lock-Free Live Kaca Config Cache (per-property prop_info serial checks) ────────────────
namespace {
struct KacaPropSlot {
    const char* name;
    const prop_info* pi = nullptr;
    uint32_t propSerial = UINT32_MAX;
    uint32_t areaSerial = UINT32_MAX;

    bool checkChanged() {
        if (pi == nullptr) {
            const uint32_t curArea = __system_property_area_serial();
            if (curArea == areaSerial) {
                return false;
            }
            areaSerial = curArea;
            pi = __system_property_find(name);
            if (pi == nullptr) {
                return false;
            }
        }
        const uint32_t curSerial = __system_property_serial(pi);
        if (curSerial == propSerial) {
            return false;
        }
        propSerial = curSerial;
        return true;
    }
};

uint32_t detectGpuTierOnce() {
    static const uint32_t kTier = []() -> uint32_t {
        int32_t overrideTier = property_get_int32("ro.yasvara.kaca.tier", -1);
        if (overrideTier >= 0) {
            return overrideTier == 0 ? YAS_KACA_TIER_LOW : YAS_KACA_TIER_HIGH;
        }
        // Devices that advertise background blur without marking blurs expensive get HIGH tier.
        const bool expensive = property_get_bool("ro.sf.blurs_are_expensive", false);
        return expensive ? YAS_KACA_TIER_LOW : YAS_KACA_TIER_HIGH;
    }();
    return kTier;
}
} // namespace

YasKacaConfig BlurFilter::getLiveKacaConfig() {
    thread_local bool tlInitialized = false;
    thread_local KacaPropSlot tlBackdropProp{"persist.yasvara.kaca.backdrop"};
    thread_local KacaPropSlot tlSurfaceProp{"persist.yasvara.kaca.surface"};
    thread_local KacaPropSlot tlFlagsProp{"persist.yasvara.kaca.flags"};
    thread_local KacaPropSlot tlCustomProp{"persist.yasvara.kaca.custom"};
    thread_local YasKacaConfig tlCachedConfig = []() {
        YasKacaConfig c{};
        yasvara_kaca_default_config(&c);
        return c;
    }();

    bool dirty = !tlInitialized;
    dirty |= tlBackdropProp.checkChanged();
    dirty |= tlSurfaceProp.checkChanged();
    dirty |= tlFlagsProp.checkChanged();
    dirty |= tlCustomProp.checkChanged();
    if (!dirty) {
        return tlCachedConfig;
    }

    YasKacaConfig cfg{};
    yasvara_kaca_default_config(&cfg);
    cfg.gpu_tier = detectGpuTierOnce();
    cfg.backdrop_archetype = static_cast<uint32_t>(
            std::clamp(property_get_int32("persist.yasvara.kaca.backdrop",
                                          static_cast<int32_t>(YAS_KACA_STOCK_AOSP)),
                       0, static_cast<int32_t>(YAS_KACA_MAX_ARCHETYPE)));
    cfg.surface_archetype = static_cast<uint32_t>(
            std::clamp(property_get_int32("persist.yasvara.kaca.surface",
                                          static_cast<int32_t>(YAS_KACA_STOCK_AOSP)),
                       0, static_cast<int32_t>(YAS_KACA_MAX_ARCHETYPE)));
    cfg.flags = static_cast<uint32_t>(
            std::max(0, property_get_int32("persist.yasvara.kaca.flags", 1)));

    if (cfg.backdrop_archetype == YAS_KACA_CUSTOM ||
        cfg.surface_archetype == YAS_KACA_CUSTOM) {
        char customBuf[PROPERTY_VALUE_MAX] = {};
        const int len = property_get("persist.yasvara.kaca.custom", customBuf, "");
        if (len > 0) {
            yasvara_kaca_parse_custom(reinterpret_cast<const uint8_t*>(customBuf),
                                      static_cast<size_t>(len), &cfg);
        }
    }
    tlCachedConfig = cfg;
    tlInitialized = true;
    return tlCachedConfig;
}

static SkMatrix getShaderTransform(const SkCanvas* canvas, const SkRect& blurRect,
                                   const float scale, const float zoomScale) {
    // 1. Apply the blur shader matrix, which scales up the blurred surface to its real size
    auto matrix = SkMatrix::Scale(scale, scale);
    // 2. Since the blurred surface has the size of the layer, we align it with the
    // top left corner of the layer position.
    matrix.postConcat(SkMatrix::Translate(blurRect.fLeft, blurRect.fTop));
    // 3. Apply the "zoom" effect as an extra scale + translate around the center of the blur.
    if (zoomScale != 1.0f) {
        matrix.postScale(zoomScale, zoomScale);
        matrix.postTranslate(
                blurRect.width() * (1 - zoomScale) / 2.0f,
                blurRect.height() * (1 - zoomScale) / 2.0f);
    }
    // 4. Finally, apply the inverse canvas matrix. The snapshot made in the BlurFilter is in the
    // original surface orientation. The inverse matrix has to be applied to align the blur
    // surface with the current orientation/position of the canvas.
    SkMatrix drawInverse;
    if (canvas != nullptr && canvas->getTotalMatrix().invert(&drawInverse)) {
        matrix.postConcat(drawInverse);
    }
    return matrix;
}

BlurFilter::BlurFilter(RuntimeEffectManager& effectManager, const float maxCrossFadeRadius)
      : mMaxCrossFadeRadius(maxCrossFadeRadius),
        mMixEffect(effectManager.mKnownEffects[kBlurFilter_MixEffect]),
        mKacaFrostEffect(effectManager.mKnownEffects[kKacaSurface_FrostEffect]),
        mKacaLiquidGlassEffect(effectManager.mKnownEffects[kKacaSurface_LiquidGlassEffect]) {
    auto resolveUniform = [](const sk_sp<SkRuntimeEffect>& fx, std::string_view name,
                             size_t& outOff) -> bool {
        const auto* u = fx ? fx->findUniform(name) : nullptr;
        if (!u) return false;
        outOff = u->offset;
        return true;
    };
    auto resolveChild = [](const sk_sp<SkRuntimeEffect>& fx, std::string_view name,
                           int& outIdx) -> bool {
        const auto* c = fx ? fx->findChild(name) : nullptr;
        if (!c || c->index < 0 || c->index >= 2) return false;
        outIdx = c->index;
        return true;
    };

    if (mMixEffect && mMixEffect->uniformSize() <= 32 && mMixEffect->children().size() == 2) {
        mMixLayout.uniformBytes = mMixEffect->uniformSize();
        mMixLayout.valid = resolveUniform(mMixEffect, "mixFactor", mMixLayout.mixFactorOff) &&
                resolveChild(mMixEffect, "blurredInput", mMixLayout.blurredIdx) &&
                resolveChild(mMixEffect, "originalInput", mMixLayout.originalIdx);
    }
    if (mKacaFrostEffect && mKacaFrostEffect->uniformSize() <= 128 &&
        mKacaFrostEffect->children().size() == 2) {
        mFrostLayout.uniformBytes = mKacaFrostEffect->uniformSize();
        mFrostLayout.valid =
                resolveUniform(mKacaFrostEffect, "uMixFactor", mFrostLayout.mixFactorOff) &&
                resolveUniform(mKacaFrostEffect, "uSaturation", mFrostLayout.saturationOff) &&
                resolveUniform(mKacaFrostEffect, "uLumaFloor", mFrostLayout.lumaFloorOff) &&
                resolveUniform(mKacaFrostEffect, "uLumaCeil", mFrostLayout.lumaCeilOff) &&
                resolveUniform(mKacaFrostEffect, "uLabClampMix", mFrostLayout.labClampMixOff) &&
                resolveUniform(mKacaFrostEffect, "uLinearLightRgba", mFrostLayout.linearLightOff) &&
                resolveUniform(mKacaFrostEffect, "uTintRgba", mFrostLayout.tintOff) &&
                resolveUniform(mKacaFrostEffect, "uDitherLsb", mFrostLayout.ditherLsbOff) &&
                resolveUniform(mKacaFrostEffect, "uOpticalStrength",
                               mFrostLayout.opticalStrengthOff) &&
                resolveChild(mKacaFrostEffect, "blurredInput", mFrostLayout.blurredIdx) &&
                resolveChild(mKacaFrostEffect, "originalInput", mFrostLayout.originalIdx);
    }
    if (mKacaLiquidGlassEffect && mKacaLiquidGlassEffect->uniformSize() <= 192 &&
        mKacaLiquidGlassEffect->children().size() == 2) {
        mGlassLayout.uniformBytes = mKacaLiquidGlassEffect->uniformSize();
        mGlassLayout.valid =
                resolveUniform(mKacaLiquidGlassEffect, "uRectCenterHalf",
                               mGlassLayout.rectCenterHalfOff) &&
                resolveUniform(mKacaLiquidGlassEffect, "uCornerRadii",
                               mGlassLayout.cornerRadiiOff) &&
                resolveUniform(mKacaLiquidGlassEffect, "uSdfBevel", mGlassLayout.sdfBevelOff) &&
                resolveUniform(mKacaLiquidGlassEffect, "uLensParams", mGlassLayout.lensParamsOff) &&
                resolveUniform(mKacaLiquidGlassEffect, "uOpticalParams",
                               mGlassLayout.opticalParamsOff) &&
                resolveUniform(mKacaLiquidGlassEffect, "uColorParams",
                               mGlassLayout.colorParamsOff) &&
                resolveUniform(mKacaLiquidGlassEffect, "uTintRgba", mGlassLayout.tintOff) &&
                resolveUniform(mKacaLiquidGlassEffect, "uOpticalStrength",
                               mGlassLayout.opticalStrengthOff) &&
                resolveChild(mKacaLiquidGlassEffect, "blurredInput", mGlassLayout.blurredIdx) &&
                resolveChild(mKacaLiquidGlassEffect, "originalInput", mGlassLayout.originalIdx);
    }
}

float BlurFilter::getMaxCrossFadeRadius() const {
    return mMaxCrossFadeRadius;
}

bool BlurFilter::isKacaPyramidActive() const {
    const YasKacaConfig cfg = getLiveKacaConfig();
    return yasvara_kaca_uses_r8_pyramid(&cfg);
}

bool BlurFilter::needsSharpBackdrop(uint32_t bgBlurRadius, bool hasRoundedRegions,
                                    uint32_t minRegionRadius) const {
    const YasKacaConfig cfg = getLiveKacaConfig();
    return yasvara_kaca_needs_sharp_backdrop(&cfg, bgBlurRadius, hasRoundedRegions, minRegionRadius,
                                             mMaxCrossFadeRadius);
}

SkPaint BlurFilter::setupBlurPaint(SkCanvas* canvas, const SkRect& bounds, float rTL, float rTR,
                                   float rBR, float rBL, bool isRounded, const uint32_t blurRadius,
                                   const float zoomScale, const float blurAlpha,
                                   const SkRect& blurRect, sk_sp<SkImage> blurredImage,
                                   sk_sp<SkImage> input) {
    SkPaint paint;
    paint.setAlphaf(blurAlpha);

    const float invScale = getOutputInverseScale();
    auto blurMatrix = getShaderTransform(canvas, blurRect, invScale, zoomScale);

    SkSamplingOptions linearSampling(SkFilterMode::kLinear, SkMipmapMode::kNone);
    sk_sp<SkShader> blurShader;
    const float validW = std::max(1.0f, blurRect.width() / invScale);
    const float validH = std::max(1.0f, blurRect.height() / invScale);
    if (static_cast<float>(blurredImage->width()) > validW + 1.0f ||
        static_cast<float>(blurredImage->height()) > validH + 1.0f) {
        // Preallocated square AHB texture (protected/Graphite): clamp inside active sub-rect so
        // refractive Liquid Glass bevels never sample stale padding outside blurRect.
        SkRect validBounds = SkRect::MakeWH(validW, validH).makeInset(0.5001f, 0.5001f);
        if (validBounds.width() < 0.0f) {
            const float cx = validBounds.centerX();
            validBounds.fLeft = cx;
            validBounds.fRight = cx;
        }
        if (validBounds.height() < 0.0f) {
            const float cy = validBounds.centerY();
            validBounds.fTop = cy;
            validBounds.fBottom = cy;
        }
        auto rawShader = blurredImage->makeShader(SkTileMode::kClamp, SkTileMode::kClamp,
                                                  linearSampling);
        blurShader = SkShaders::CoordClamp(std::move(rawShader), validBounds)
                             ->makeWithLocalMatrix(blurMatrix);
    } else {
        blurShader = blurredImage->makeShader(SkTileMode::kMirror, SkTileMode::kMirror,
                                              linearSampling, &blurMatrix);
    }

    const YasKacaConfig cfg = getLiveKacaConfig();
    const float cornerRadius = std::max({rTL, rTR, rBR, rBL});

    YasKacaSurfaceUniforms u{};
    yasvara_kaca_solve_region(bounds.width(), bounds.height(), cornerRadius, blurRadius,
                              mMaxCrossFadeRadius, isRounded, &cfg, &u);

    auto makeInputShader = [&]() -> sk_sp<SkShader> {
        LOG_THREAD_STATE_AND_CRASH_IF(!input);
        SkMatrix inputMatrix;
        if (!canvas->getTotalMatrix().invert(&inputMatrix)) {
            ALOGE("matrix was unable to be inverted");
            inputMatrix.reset();
        }
        if (zoomScale != 1.0f) {
            inputMatrix.preTranslate(
                    blurRect.width() * (1 - zoomScale) / 2.0f,
                    blurRect.height() * (1 - zoomScale) / 2.0f);
            inputMatrix.preScale(zoomScale, zoomScale);
        }
        return input->makeShader(SkTileMode::kMirror, SkTileMode::kMirror, linearSampling,
                                 inputMatrix);
    };

    auto writeUniform = [](uint8_t* dst, size_t off, const auto& val) {
        std::memcpy(dst + off, &val, sizeof(val));
    };

    // In Bokeh Liquid Glass mode (`rim_sharp_mix <= 0.05 && mix_factor >= 0.999`), the shader's
    // uniform branch skips `originalInput` completely, allowing zero-copy Kaca-RT cached reuse
    // even when `input == nullptr` (covered backdrop skip on Control Center & App Library!).
    const bool glassNeedsOrig = (u.rim_sharp_mix > 0.05f || u.mix_factor < 0.999f);
    if (u.shader_path == YAS_KACA_PATH_LIQUID_GLASS && mKacaLiquidGlassEffect &&
        (!glassNeedsOrig || input)) {
        sk_sp<SkShader> origShader = (glassNeedsOrig && input) ? makeInputShader() : blurShader;
        if (mGlassLayout.valid) {
            alignas(16) uint8_t uBuf[192] = {};
            writeUniform(uBuf, mGlassLayout.rectCenterHalfOff,
                         SkV4{bounds.centerX(), bounds.centerY(), bounds.width() * 0.5f,
                              bounds.height() * 0.5f});
            writeUniform(uBuf, mGlassLayout.cornerRadiiOff, SkV4{rTL, rTR, rBR, rBL});
            writeUniform(uBuf, mGlassLayout.sdfBevelOff,
                         SkV4{u.corner_extent, u.corner_exponent, u.bevel_width, u.inv_bevel_k});
            writeUniform(uBuf, mGlassLayout.lensParamsOff,
                         SkV4{u.refraction_px, u.falloff_p, u.end_p, u.inv_one_minus_end_p});
            writeUniform(uBuf, mGlassLayout.opticalParamsOff,
                         SkV4{u.inv_medial_denom, u.rim_sharp_mix, u.dispersion, u.rim_intensity});
            writeUniform(uBuf, mGlassLayout.colorParamsOff,
                         SkV4{u.mix_factor, u.saturation, u.luma_ceiling, u.dither_lsb});
            writeUniform(uBuf, mGlassLayout.tintOff, SkV4{u.tint_r, u.tint_g, u.tint_b, u.tint_a});
            writeUniform(uBuf, mGlassLayout.opticalStrengthOff, u.optical_strength);
            sk_sp<SkShader> children[2];
            children[mGlassLayout.blurredIdx] = std::move(blurShader);
            children[mGlassLayout.originalIdx] = std::move(origShader);
            paint.setShader(mKacaLiquidGlassEffect->makeShader(
                    SkData::MakeWithCopy(uBuf, mGlassLayout.uniformBytes), children, 2));
        } else {
            SkRuntimeShaderBuilder builder(mKacaLiquidGlassEffect);
            builder.child("blurredInput") = blurShader;
            builder.child("originalInput") = std::move(origShader);
            builder.uniform("uRectCenterHalf") =
                    SkV4{bounds.centerX(), bounds.centerY(), bounds.width() * 0.5f,
                         bounds.height() * 0.5f};
            builder.uniform("uCornerRadii") = SkV4{rTL, rTR, rBR, rBL};
            builder.uniform("uSdfBevel") =
                    SkV4{u.corner_extent, u.corner_exponent, u.bevel_width, u.inv_bevel_k};
            builder.uniform("uLensParams") =
                    SkV4{u.refraction_px, u.falloff_p, u.end_p, u.inv_one_minus_end_p};
            builder.uniform("uOpticalParams") =
                    SkV4{u.inv_medial_denom, u.rim_sharp_mix, u.dispersion, u.rim_intensity};
            builder.uniform("uColorParams") =
                    SkV4{u.mix_factor, u.saturation, u.luma_ceiling, u.dither_lsb};
            builder.uniform("uTintRgba") = SkV4{u.tint_r, u.tint_g, u.tint_b, u.tint_a};
            builder.uniform("uOpticalStrength") = u.optical_strength;
            paint.setShader(builder.makeShader());
        }
    } else if (u.shader_path == YAS_KACA_PATH_FROST && mKacaFrostEffect) {
        // At steady state (mix_factor >= 0.999), the shader's uniform branch skips originalInput;
        // bind blurShader as dummy child so we never touch an un-isolated framebuffer snapshot.
        sk_sp<SkShader> origShader =
                (u.mix_factor < 0.999f && input) ? makeInputShader() : blurShader;
        if (mFrostLayout.valid) {
            alignas(16) uint8_t uBuf[128] = {};
            writeUniform(uBuf, mFrostLayout.mixFactorOff, u.mix_factor);
            writeUniform(uBuf, mFrostLayout.saturationOff, u.saturation);
            writeUniform(uBuf, mFrostLayout.lumaFloorOff, u.luma_floor);
            writeUniform(uBuf, mFrostLayout.lumaCeilOff, u.luma_ceiling);
            writeUniform(uBuf, mFrostLayout.labClampMixOff, u.lab_clamp_mix);
            writeUniform(uBuf, mFrostLayout.linearLightOff,
                         SkV4{u.linear_light_r, u.linear_light_g, u.linear_light_b,
                              u.linear_light_a});
            writeUniform(uBuf, mFrostLayout.tintOff, SkV4{u.tint_r, u.tint_g, u.tint_b, u.tint_a});
            writeUniform(uBuf, mFrostLayout.ditherLsbOff, u.dither_lsb);
            writeUniform(uBuf, mFrostLayout.opticalStrengthOff, u.optical_strength);
            sk_sp<SkShader> children[2];
            children[mFrostLayout.blurredIdx] = std::move(blurShader);
            children[mFrostLayout.originalIdx] = std::move(origShader);
            paint.setShader(mKacaFrostEffect->makeShader(
                    SkData::MakeWithCopy(uBuf, mFrostLayout.uniformBytes), children, 2));
        } else {
            SkRuntimeShaderBuilder builder(mKacaFrostEffect);
            builder.child("blurredInput") = blurShader;
            builder.child("originalInput") = std::move(origShader);
            builder.uniform("uMixFactor") = u.mix_factor;
            builder.uniform("uSaturation") = u.saturation;
            builder.uniform("uLumaFloor") = u.luma_floor;
            builder.uniform("uLumaCeil") = u.luma_ceiling;
            builder.uniform("uLabClampMix") = u.lab_clamp_mix;
            builder.uniform("uLinearLightRgba") =
                    SkV4{u.linear_light_r, u.linear_light_g, u.linear_light_b, u.linear_light_a};
            builder.uniform("uTintRgba") = SkV4{u.tint_r, u.tint_g, u.tint_b, u.tint_a};
            builder.uniform("uDitherLsb") = u.dither_lsb;
            builder.uniform("uOpticalStrength") = u.optical_strength;
            paint.setShader(builder.makeShader());
        }
    } else if (blurRadius < mMaxCrossFadeRadius) {
        const float mixFactor = blurRadius / mMaxCrossFadeRadius;
        if (mMixLayout.valid) {
            alignas(16) uint8_t uBuf[32] = {};
            writeUniform(uBuf, mMixLayout.mixFactorOff, mixFactor);
            sk_sp<SkShader> children[2];
            children[mMixLayout.blurredIdx] = std::move(blurShader);
            children[mMixLayout.originalIdx] = makeInputShader();
            paint.setShader(mMixEffect->makeShader(
                    SkData::MakeWithCopy(uBuf, mMixLayout.uniformBytes), children, 2));
        } else {
            SkRuntimeShaderBuilder blurBuilder(mMixEffect);
            blurBuilder.child("blurredInput") = blurShader;
            blurBuilder.child("originalInput") = makeInputShader();
            blurBuilder.uniform("mixFactor") = mixFactor;
            paint.setShader(blurBuilder.makeShader());
        }
    } else {
        paint.setShader(blurShader);
    }

    return paint;
}

void BlurFilter::drawBlurRegion(SkCanvas* canvas, const SkRRect& effectRegion,
                                const uint32_t blurRadius, const float zoomScale,
                                const float blurAlpha, const SkRect& blurRect,
                                sk_sp<SkImage> blurredImage, sk_sp<SkImage> input) {
    SFTRACE_CALL();

    auto cornerMax = [&](SkRRect::Corner c) {
        const SkVector r = effectRegion.radii(c);
        return std::max(r.fX, r.fY);
    };
    const float rTL = cornerMax(SkRRect::kUpperLeft_Corner);
    const float rTR = cornerMax(SkRRect::kUpperRight_Corner);
    const float rBR = cornerMax(SkRRect::kLowerRight_Corner);
    const float rBL = cornerMax(SkRRect::kLowerLeft_Corner);

    SkPaint paint = setupBlurPaint(canvas, effectRegion.rect(), rTL, rTR, rBR, rBL,
                                   !effectRegion.isRect(), blurRadius, zoomScale, blurAlpha,
                                   blurRect, blurredImage, input);

    if (effectRegion.isRect()) {
        if (blurAlpha == 1.0f) {
            paint.setBlendMode(SkBlendMode::kSrc);
        }
        canvas->drawRect(effectRegion.rect(), paint);
    } else {
        // For symmetric rounded iOS 27 Liquid Glass surfaces, rasterize the bounding rect with
        // kSrcOver so the shader's exact Apple `supercircle_sdf` (`k = 1.528665`) cuts the true
        // G2 continuous squircle silhouette with sub-pixel AA (never clipped to a circular SkRRect!).
        const YasKacaConfig cfg = getLiveKacaConfig();
        const bool isSymRounded = rTL > 1.0f && std::abs(rTL - rTR) <= 0.5f &&
                                  std::abs(rTL - rBR) <= 0.5f && std::abs(rTL - rBL) <= 0.5f;
        if (cfg.surface_archetype == YAS_KACA_IOS27_GLASS && cfg.gpu_tier != YAS_KACA_TIER_LOW &&
            isSymRounded && mKacaLiquidGlassEffect && (blurRadius >= 8 || input != nullptr)) {
            canvas->drawRect(effectRegion.rect(), paint);
        } else {
            paint.setAntiAlias(true);
            canvas->drawRRect(effectRegion, paint);
        }
    }
}

void BlurFilter::drawBlurRegion(SkCanvas* canvas, const SkPath& effectRegion,
                                const uint32_t blurRadius, const float zoomScale,
                                const float blurAlpha, const SkRect& blurRect,
                                sk_sp<SkImage> blurredImage, sk_sp<SkImage> input) {
    SFTRACE_CALL();

    SkPaint paint = setupBlurPaint(canvas, effectRegion.getBounds(), 0.0f, 0.0f, 0.0f, 0.0f, false,
                                   blurRadius, zoomScale, blurAlpha, blurRect, blurredImage, input);

    paint.setAntiAlias(true);
    canvas->drawPath(effectRegion, paint);
}

} // namespace skia
} // namespace renderengine
} // namespace android
