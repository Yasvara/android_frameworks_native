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

void main() {
    highp vec2 src = gl_FragCoord.xy * pc.uv_scale + pc.uv_bias;
    highp vec2 d = pc.step_scale;
    highp vec2 d2 = d * 2.0;
    mediump vec3 c = sampleClamped(src + vec2(-d2.x, 0.0));
    c += sampleClamped(src + vec2( d2.x, 0.0));
    c += sampleClamped(src + vec2(0.0, -d2.y));
    c += sampleClamped(src + vec2(0.0,  d2.y));
    c += sampleClamped(src + vec2(-d.x,  d.y)) * 2.0;
    c += sampleClamped(src + vec2( d.x,  d.y)) * 2.0;
    c += sampleClamped(src + vec2(-d.x, -d.y)) * 2.0;
    c += sampleClamped(src + vec2( d.x, -d.y)) * 2.0;
    outColor = vec4(c * pc.weighted_fade, pc.cross_fade);
}
