Texture2D<float4> color_in;
Texture2D<float4> nd_in;
RWTexture2D<float4> out_image;
uniform int width, height;
uniform float depth_thresh, normal_thresh;
uniform float3 line_color;
uniform int radius;         //thicker outline

// normal_image is cleared to (0,0,0, 1e6), so any pixel this far away is
// empty background (no surface was drawn there).
static const float BG_DEPTH = 1e5;

[shader("compute")]
[numthreads(16, 16, 1)]
void outline(uint3 tid: SV_DispatchThreadID) {
    int2 p = int2(tid.xy);
    if (p.x >= width || p.y >= height) return;
    float4 c = nd_in[p];
    bool c_bg = c.w > BG_DEPTH;
    float edge = 0.0;
    for (int dy = -radius; dy <= radius; dy++) {
        for (int dx = -radius; dx <= radius; dx++) {
            if (dx * dx + dy * dy > radius * radius) continue; // round brush, not square
            int2 q = clamp(p + int2(dx, dy), int2(0, 0), int2(width - 1, height - 1));
            float4 o = nd_in[q];
            bool o_bg = o.w > BG_DEPTH;

            // Background next to background: nothing there, no line.
            // (Its normal is (0,0,0), so the normal test below would
            // wrongly call every background pixel an edge.)
            if (c_bg && o_bg) continue;

            // Surface next to background: that's the silhouette.
            if (c_bg != o_bg) { edge = 1.0; continue; }

            // Surface next to surface: depth jumps (one object in front of
            // another) and normal jumps (creases).
            float dd = abs(o.w - c.w) / max(min(o.w, c.w), 1e-4);
            float nd = 1.0 - dot(o.xyz, c.xyz);
            edge = max(edge, max(smoothstep(depth_thresh, depth_thresh * 2.0, dd),
                                 smoothstep(normal_thresh, normal_thresh * 1.5, nd)));
        }
    }
    out_image[p] = float4(lerp(color_in[p].rgb, line_color, edge), 1.0);
}
