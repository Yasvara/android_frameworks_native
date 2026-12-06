#version 450
precision mediump float;

layout(set = 0, binding = 0) uniform sampler2D uSrc;
layout(location = 0) out mediump vec4 outColor;

layout(push_constant) uniform Push {
    highp vec2 uv_scale;
    highp vec2 uv_bias;
    highp vec2 clamp_min;
    highp vec2 clamp_max;
    highp vec2 step_scale;
    highp vec2 inv_src_size;
    highp float cross_fade;
    highp float weighted_fade;
    highp vec2 _pad;
} pc;

mediump vec3 sampleClamped(highp vec2 xy) {
    return texture(uSrc, clamp(xy, pc.clamp_min, pc.clamp_max) * pc.inv_src_size).rgb;
}

const highp vec2 STEP_0 = vec2( 1.0, 0.0);
const highp vec2 STEP_1 = vec2( 0.623489802,  0.781831482);
const highp vec2 STEP_2 = vec2(-0.222520934,  0.974927912);
const highp vec2 STEP_3 = vec2(-0.900968868,  0.433883739);
const highp vec2 STEP_4 = vec2( 0.900968868, -0.433883739);
const highp vec2 STEP_5 = vec2(-0.222520934, -0.974927912);
const highp vec2 STEP_6 = vec2(-0.623489802, -0.781831482);

void main() {
    highp vec2 src = gl_FragCoord.xy * pc.uv_scale + pc.uv_bias;
    highp vec2 d = pc.step_scale;
    mediump vec3 c = sampleClamped(src);
    c += sampleClamped(src + STEP_0 * d);
    c += sampleClamped(src + STEP_1 * d);
    c += sampleClamped(src + STEP_2 * d);
    c += sampleClamped(src + STEP_3 * d);
    c += sampleClamped(src + STEP_4 * d);
    c += sampleClamped(src + STEP_5 * d);
    c += sampleClamped(src + STEP_6 * d);
    outColor = vec4(c * pc.weighted_fade, pc.cross_fade);
}
