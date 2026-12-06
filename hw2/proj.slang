StructuredBuffer<float3> vertices;
StructuredBuffer<float3> vertex_normals;
StructuredBuffer<float2> vertex_uvs;

uniform float4x4 MVP;
uniform float4x4 model_matrix;
uniform float3x3 normal_matrix;
uniform float3 light_dir;
uniform float3 light_color;
uniform float3 camera_position;
uniform float3 Ks;
uniform float exponent;



Texture2D<float4> Kd_texture;
SamplerState Kd_sampler;

// TAM: one layer per tone, layer 0 = lightest. Stored as ink COVERAGE
// (0 = paper, 1 = full ink), see the Python loader.
Texture2DArray<float> tam;
SamplerState tam_sampler;        // wrap addressing + trilinear filtering
uniform float hatch_scale;       // how many times the hatch tile repeats over uv

static const int TAM_LAYERS = 6;


struct VertexOutput {
    float4 position : SV_Position;
    float3 world_position : TEXCOORD0;
    float3 world_normal : TEXCOORD1;
    float2 uv : TEXCOORD2;
};

[shader("vertex")]
VertexOutput vertex_main(uint vid : SV_VertexID) {
    VertexOutput output;

    float3 position = vertices[vid];
    float3 normal = vertex_normals[vid];
    float2 uv = vertex_uvs[vid];

    float4 world_position = mul(model_matrix, float4(position, 1.0));

    output.position = mul(MVP, float4(position, 1.0));
    output.world_position = world_position.xyz;
    output.world_normal = mul(normal_matrix, normal);
    output.uv = uv;

    return output;
}

// Ink coverage for a tone in [0,1] (0 = white, 1 = darkest), blending
// between the two neighbouring TAM layers. "Level 0" is blank paper.
float tam_coverage(float2 uv, float tone) {
    float scaled = saturate(tone) * TAM_LAYERS;          // 0 .. 6
    float i = min(floor(scaled), TAM_LAYERS - 1);         // 0 .. 5
    float f = scaled - i;                                 // 0 .. 1

    // Sample both unconditionally (Sample needs derivatives, so keep it
    // out of divergent branches), then mask the "paper" case.
    float cov_low  = tam.Sample(tam_sampler, float3(uv, max(i - 1.0, 0.0)));
    cov_low *= (i > 0.0) ? 1.0 : 0.0;
    float cov_high = tam.Sample(tam_sampler, float3(uv, i));

    return lerp(cov_low, cov_high, f);
}

struct FragOut {                //returns color + normal
    float4 color : SV_Target0;
    float4 normal_depth : SV_Target1; // xyz = normal, w = distance to camera
};

[shader("fragment")]
FragOut fragment_main(VertexOutput input) {
    float3 Kd = Kd_texture.Sample(Kd_sampler, input.uv).rgb;

    float3 n = normalize(input.world_normal);
    float3 l = normalize(light_dir);
    float3 v = normalize(camera_position - input.world_position);

    // Lighting as a scalar intensity (no albedo) -> drives the hatching.
    float ndotl = max(0.0, dot(n, l));
    float spec = 0.0;
    if (ndotl > 0.0) {
        float3 r = reflect(-l, n);
        spec = pow(max(0.0, dot(r, v)), exponent) * dot(Ks, float3(0.333, 0.333, 0.333));
    }
    float light_lum = dot(light_color, float3(0.299, 0.587, 0.114));
    float brightness = saturate(0.2 + 0.8 * ndotl * light_lum + spec);

    float tone = 1.0 - brightness;
    float coverage = tam_coverage(input.uv * hatch_scale, tone);

    // Colors are 0..1, and must be float3(...) not (a, b, c).
    float3 paper_color = float3(1.0, 1.0, 1.0);
    float3 ink_color   = float3(0.05, 0.05, 0.08);

    float3 color = lerp(paper_color, ink_color, coverage);
    FragOut o;
        o.color = float4(color, 1.0);
        o.normal_depth = float4(n, length(camera_position - input.world_position));
        return o;
    }

