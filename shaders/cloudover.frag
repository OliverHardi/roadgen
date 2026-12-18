#version 450
// The clouds over everything drawn (sky.cpp): clouds.frag's colour and
// cover (half resolution), at the cumulus' own depth, so the depth test
// keeps them where they are nearer than the ground (in front of a far
// mountain) and drops them behind it; over the sky everywhere. Blended in
// linear light: the cloud's own colour (its radiance over its cover) at
// its cover.
layout(location = 0) in vec2 vNdc;
layout(set = 2, binding = 0) uniform sampler2D uClouds;
layout(set = 2, binding = 1) uniform sampler2D uCloudDist;
layout(set = 3, binding = 0) uniform SkyU {
    vec4 uSunDir;
    vec4 uF, uR, uU;      // camera: forward, right / fx, up / fy
    vec4 uFog;            // fog away from the sun (linear); w: exposure
    vec4 uFogSun;         // toward it; w: how tightly
    vec4 uSunRad;         // the sun's radiance here; w: night
    vec4 uAmbRad;         // the sky's; w: radians a pixel
    vec4 uCloud;          // coverage, base and top over the camera (m), density
    vec4 uCloudMore;      // the noise's frame under the camera (m), its period (m), on
    vec4 uCirrus;         // amount, height over the camera (m), scale, the camera's height (m)
    vec4 uCirrusMore;     // its noise's frame under the camera (m), its period (m), the curvature (1 / 2R, scaled)
};
layout(location = 0) out vec4 frag;

void main() {
    vec2 uv = vec2(0.5 + 0.5 * vNdc.x, 0.5 - 0.5 * vNdc.y);
    vec4 cl = texture(uClouds, uv);
    float a = 1.0 - cl.a;
    if (a < 0.003) discard;
    vec3 d = normalize(uF.xyz + vNdc.x * uR.xyz + vNdc.y * uU.xyz);
    float t = texelFetch(uCloudDist, ivec2(uv * vec2(textureSize(uCloudDist, 0))), 0).r;
    float fwd = max(t * dot(d, uF.xyz), uSunDir.w);
    gl_FragDepth = uSunDir.w / fwd;  // (reversed Z, infinite: near over the forward distance)
    frag = vec4((cl.rgb / a) * uFog.w, a);  // (linear, as the sky)
}
