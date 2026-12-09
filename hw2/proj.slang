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
                                                                       
Texture2DArray<float> tam;                                                      // TAM: one layer per tone 0 = lightest 1 = darkest
SamplerState tam_sampler;                                                       // wrap addressing + trilinear filtering
uniform float hatch_scale;                                                      // how many times the hatch tile repeats over uv
static const int TAM_LAYERS = 6;                                                //
                                                                                // TRIPLANAR MAPPING:
uniform int use_triplanar;                                                      // 1 for meshes without UVs
uniform float3 obj_min;                                                         // bounding box min (object space)
uniform float obj_extent;                                                       // bounding box longest side
uniform float triplanar_sharpness;                                              // ~6: higher = narrower blend zones
uniform float4 flat_color;                                                      // FLAT: w = 1 -> draw this object as one solid color, no hatching

struct VertexOutput {
    float4 position : SV_Position;
    float3 world_position : TEXCOORD0;
    float3 world_normal : TEXCOORD1;
    float2 uv : TEXCOORD2;
    float3 obj_position : TEXCOORD3;                                            // TRIMAP
    float3 obj_normal : TEXCOORD4;                                              // TRIMAP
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
    output.obj_position = position;                                             // TRIMAP raw (object space) pos
    output.obj_normal = normal;                                                 // TRIMAP normal
    return output;
}
                                                                                // Ink coverage for a tone in [0,1] (0 = white, 1 = darkest), blending
float tam_coverage(float2 uv, float tone) {                                     // between the two neighbouring TAM layers. "Level 0" is blank paper.
    float scaled = saturate(tone) * TAM_LAYERS;                                 // 0 .. 6             
    float i = min(floor(scaled), TAM_LAYERS - 1);                               // 0 .. 5     
    float f = scaled - i;                                                       // 0 .. 1
                                                                                //
    float cov_low = tam.Sample(tam_sampler, float3(uv, max(i - 1.0, 0.0)));     // Sample both unconditionally (Sample needs derivatives, so keep it
    cov_low *= (i > 0.0) ? 1.0 : 0.0;                                           // out of divergent branches), then mask the "paper" case.
    float cov_high = tam.Sample(tam_sampler, float3(uv, i));                    //
                                                                                //
    return lerp(cov_low, cov_high, f);                                          //
}

struct FragOut {                                                                //struct replacing float4 (now float4 color + float4 normal_depth)
    float4 color : SV_Target0;                                                  //
    float4 normal_depth : SV_Target1;                                           // (x,y,z,w) xyz = normal, w = distance to camera
};

[shader("fragment")]
FragOut fragment_main(VertexOutput input) {
    float3 Kd = Kd_texture.Sample(Kd_sampler, input.uv).rgb;

    float3 n = normalize(input.world_normal);
    float3 l = normalize(light_dir);
    float3 v = normalize(camera_position - input.world_position);

    float ambient = 0.2;                                                        // Lighting as a scalar intensity (no albedo) -> drives the hatching.
    float ndotl = max(0.0, dot(n, l));                                          // ambient is just brightness (float), and ndot1 stays the same
    float specular = 0.0;                                                       // specular is only a float instead of float4, we only need to know
                                                                                // the brightness for hatching
    if (ndotl > 0.0) {                                                          // Phong specular lighting (used in original as well) but calculates brightness only
        float3 r = reflect(-l, n);                      
        specular = pow(max(0.0, dot(r, v)), exponent) * dot(Ks, float3(0.333, 0.333, 0.333));
    }
    float light_lum = dot(light_color, float3(0.2126, 0.7152, 0.0722));         // luminance, lights RGB value to one intensity, using standard luminance values
    float brightness = saturate(ambient + 0.8 * ndotl * light_lum + specular);  // brightness, ambient +  diffuse

    float tone = 1.0 - brightness;                                              // flips brightness --> dark since TAM is ordered by how much "ink" there is
    tone = pow(saturate(1.0 - brightness), 0.7);                                // NEW push more of the surface into mid tones
    float coverage;                             
    if (use_triplanar != 0) {                                                   // TRIMAP the triplanar mapping itself 
        float3 p = (input.obj_position - obj_min) / obj_extent * hatch_scale;   // get obj position
        float3 w = pow(abs(normalize(input.obj_normal)), triplanar_sharpness);  // normalize
        w /= (w.x + w.y + w.z);
        coverage = w.x * tam_coverage(p.zy, tone)                               // surfaces facing ±x
                   + w.y * tam_coverage(p.xz, tone)                             // surfaces facing ±y
                   + w.z * tam_coverage(p.xy, tone);                            // surfaces facing ±z
    } else {
        coverage = tam_coverage(input.uv * hatch_scale, tone);
    }

    float3 paper_color = float3(1.0, 1.0, 1.0);                                 // color floats are from 0-1 not 0-255 and must include float3
    float3 ink_color   = float3(0.05, 0.05, 0.08); 
    //paper_color = float3(0.0, 0.0, 0.0);                                      //red n black scheme                               
    //ink_color   = float3(1.05, 0.00, 0.0);

    float3 flat_face = cross(ddx(input.world_position), ddy(input.world_position));
    float3 flatn = normalize(flat_face);

    coverage = smoothstep(0.1, 0.55, coverage);                                 // NEW smoothtep so grey becomes either solid ink or nothing
    float3 color = lerp(paper_color, ink_color, coverage);                      // linearally interpolates paper color, ink, coverage 
    FragOut o;                                                                  // store all values in the output o
    if (flat_color.w > 0.5) {                                                   // FLAT: solid color objects (e.g. black plane over a doorway)
        color = flat_color.rgb;
    }
        o.color = float4(pow(color, 2.2), 1.0);
        //o.normal_depth = float4(n, length(camera_position - input.world_position));
        o.normal_depth = float4(flatn, length(camera_position - input.world_position)); // using flat face normals for face depth instead of smooth
        
    return o;
}

