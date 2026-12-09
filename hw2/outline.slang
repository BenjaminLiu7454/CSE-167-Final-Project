Texture2D<float4> color_in;
Texture2D<float4> nd_in;
RWTexture2D<float4> out_image;
uniform int width, height;
uniform float depth_thresh, normal_thresh;
uniform float3 line_color;
uniform int radius;         //thicker outline

                                                                                // BOIL: hand-drawn "boiling" lines 
uniform int boil_frame;                                                         // changes a few times per second (floor(t * boil_fps)); same value = same wobble
uniform float boil_amount;                                                      // how far lines wander, in pixels (0 = off)
uniform float boil_scale;                                                       // size of one wiggle along the line, in pixels

float hash(int2 c, int seed) {                                                  // Integer hash -> [0, 1]. Same inputs always give the same value, so a
    uint h = uint(c.x) * 73856093u ^ uint(c.y) * 19349663u ^ uint(seed) * 83492791u;    // given boil_frame always produces the same drawing (no flicker within it).
    h = (h ^ (h >> 13u)) * 1274126177u;
    h ^= h >> 16u;
    return float(h & 0xffffu) / 65535.0;
}
float value_noise(float2 x, int seed) {                                         // Smooth 2D value noise: random values on a grid, blended smoothly between
    int2 i = int2(floor(x));                                                    // grid points, so nearby pixels get similar offsets and lines stay connected.
    float2 f = frac(x);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash(i, seed);
    float b = hash(i + int2(1, 0), seed);
    float c = hash(i + int2(0, 1), seed);
    float d = hash(i + int2(1, 1), seed);
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

int2 boil_offset(int2 p) {                                                      // Per-pixel displacement in pixels, in [-boil_amount, boil_amount].
    float2 x = float2(p) / max(boil_scale, 1.0);
    float2 n = float2(value_noise(x, boil_frame * 2), value_noise(x, boil_frame * 2 + 1));
    return int2(round((n * 2.0 - 1.0) * boil_amount));
}

// normal_image is cleared to (0,0,0, 1e6), so any pixel this far away is
// empty background (no surface was drawn there).
static const float BG_DEPTH = 1e5;

[shader("compute")]
[numthreads(16, 16, 1)]
void outline(uint3 tid: SV_DispatchThreadID) {
    int2 p = int2(tid.xy);
    if (p.x >= width || p.y >= height) return;

    // BOIL: run the edge test at a slightly shifted spot. Shifting the
    // lookup moves the detected line the other way, so lines wobble.
    int2 pb = clamp(p + boil_offset(p), int2(0, 0), int2(width - 1, height - 1));

    float4 c = nd_in[pb];                                           // BOIL: was nd_in[p]
    bool c_bg = c.w > BG_DEPTH;
    float edge = 0.0;
    for (int dy = -radius; dy <= radius; dy++) {
        for (int dx = -radius; dx <= radius; dx++) {
            if (dx * dx + dy * dy > radius * radius) continue; // round brush, not square
            int2 q = clamp(pb + int2(dx, dy), int2(0, 0), int2(width - 1, height - 1));  // BOIL: was p + ...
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
    out_image[p] = float4(lerp(color_in[p].rgb, line_color, edge), 1.0);  // shading stays put; only lines move
}
