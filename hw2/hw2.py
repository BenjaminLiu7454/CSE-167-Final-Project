import slangpy as spy
import device
import buffer
import window
import math
from . import hw2_scene
import time
import statistics
import numpy as np
import image
from PIL import Image
import os   
import video                                                                    # video


def interpolate_transformation(transform_keyframes, t):
    if t <= transform_keyframes[0]["time"]:             #from hw 1
        return transform_keyframes[0]["transform"]      #clamp test to ensure t
    if t >= transform_keyframes[-1]["time"]:            # is between the time of the first
        return transform_keyframes[-1]["transform"]     # and last keyframe
    
    for kf in range(len(transform_keyframes) - 1):
        k0 = transform_keyframes[kf]                    #k0 & k1 same as hw1
        k1 = transform_keyframes[kf + 1]
        t0, t1 = k0["time"], k1["time"]                 #keyframe time

        if t0 <= t <= t1:                                  
            w = (t - t0) / (t1 - t0)                    #the fraction of time i am from frame [kf] -> [kf+1]
            frames = []                                 #stores parameters of the transformation for each time t,
            for op0, op1 in zip(k0["transform"], k1["transform"]):      #iterates through each keyframe for transformation
                name = next(iter(op0))                                  # the name of the transformation, iterating to see the transformation type                        

                if name == "lookat":                                    #added lookat interpolation
                    l0, l1 = op0["lookat"], op1["lookat"]
                    frames.append({"lookat": {                      
                        key: ((1 - w) * np.asarray(l0[key], dtype=np.float32)
                              + w * np.asarray(l1[key], dtype=np.float32)).tolist()
                        for key in ("position", "target", "up")
                    }})
                    continue

                a = np.asarray(op0[name], dtype=np.float32)             #numpy array of the transformation parameters of k0 
                b = np.asarray(op1[name], dtype=np.float32)             #same thing for k1
                frames.append({name: ((1 - w) * a + w * b).tolist()})   #appends [transformation name]: inbetween frame 
            return frames

    # Return a list of transformations in the same format
    # as the "transform" field in the scene JSON.
    interp_transforms = []

    return interp_transforms

def create_Kd_texture(slang_device, material, scene_dir):
    if 'texture' in material:
        filename = os.path.join(scene_dir, material['texture'])
        rgba = np.asarray(
            Image.open(filename).convert('RGBA'),
            dtype=np.uint8)
    else:
        color = material['Kd']
        rgba = np.array(
            [[[*color, 1.0]]], dtype=np.float32)
        rgba = np.uint8(np.round(np.clip(rgba, 0, 1) * 255))

    height, width = rgba.shape[:2]

    return slang_device.create_texture(
        width=width,
        height=height,
        format=spy.Format.rgba8_unorm_srgb,
        usage=spy.TextureUsage.shader_resource,
        data=np.array(rgba, dtype=np.uint8, copy=True, order='C').ravel()
    )


def simplify_mesh(vertices, faces, vertex_attributes, target_ratio=0.5):
    """
    Simplify a triangle mesh using vertex clustering.

    Args:
        vertices: (N, 3) vertex positions.
        faces: (M, 3) triangle indices.
        vertex_attributes: (N, D) vertex attributes.
        target_ratio: Approximate fraction of vertices to retain.

    Returns:
        simplified_vertices
        simplified_faces
        simplified_attributes
    """

    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)

    # Support arbitrary vertex attributes.
    vertex_attributes = np.asarray(vertex_attributes, dtype=np.float32)

    if len(vertices) == 0 or len(faces) == 0:
        return (
            vertices.copy(),
            faces.astype(np.uint32),
            vertex_attributes.copy()
        )

    if not (0.0 < target_ratio <= 1.0):
        raise ValueError("target_ratio must be between 0 and 1")

    # Return original if the ratio is 1
    if target_ratio == 1.0:
        return (
            vertices.copy(),
            faces.astype(np.uint32),
            vertex_attributes.copy()
        )

    # Validate generic attributes.
    if vertex_attributes.shape[0] != vertices.shape[0]:
        raise ValueError("Each vertex must have corresponding attributes")

    # 1. Calculate the mesh bounding box.
    bbox_min = vertices.min(axis=0)
    bbox_max = vertices.max(axis=0)
    bbox_size = bbox_max - bbox_min

    max_extent = float(np.max(bbox_size))

    if max_extent < 1e-8:
        return (
            vertices[:1].copy(),
            np.empty((0, 3), dtype=np.uint32),
            vertex_attributes[:1].copy()
        )

    # 2. Estimate the grid resolution.
    target_vertices = max(1, int(len(vertices) * target_ratio))

    # Cube root to turn 3d object into grid
    resolution = max(1, int(round(target_vertices ** (1.0 / 3.0))))

    cell_size = max_extent / resolution

    # 3. Calculate grid coordinates.
    grid_coords = np.floor((vertices - bbox_min) / cell_size).astype(np.int64)

    # 4. Assign every vertex a grid-cell ID.
    _, vertex_to_cell = np.unique(grid_coords,axis=0,return_inverse=True)

    num_cells = int(vertex_to_cell.max()) + 1
    counts = np.bincount(vertex_to_cell, minlength=num_cells)

    # 5. Average vertex positions and attributes.
    simplified_vertices = np.zeros(
        (num_cells, 3), dtype=np.float32
    )

    # Attribute dimension is now flexible.
    simplified_attributes = np.zeros((num_cells, vertex_attributes.shape[1]), dtype=np.float32)

    for axis in range(3):
        simplified_vertices[:, axis] = (
            np.bincount(
                vertex_to_cell,
                weights=vertices[:, axis],
                minlength=num_cells
            ) / counts
        )

    # Average every attribute channel.
    for axis in range(vertex_attributes.shape[1]):
        simplified_attributes[:, axis] = (
            np.bincount(vertex_to_cell, weights=vertex_attributes[:, axis], minlength=num_cells) / counts
        )

    # 6. Remap triangle indices.
    simplified_faces = vertex_to_cell[faces]

    # 7. Remove triangles with repeated vertex indices.
    non_degenerate = ((simplified_faces[:, 0] != simplified_faces[:, 1]) & (simplified_faces[:, 1] != simplified_faces[:, 2]) & (simplified_faces[:, 2] != simplified_faces[:, 0]))

    simplified_faces = simplified_faces[non_degenerate]

    # 8. Remove triangles with approximately zero area.
    if len(simplified_faces) > 0:
        p0 = simplified_vertices[simplified_faces[:, 0]]
        p1 = simplified_vertices[simplified_faces[:, 1]]
        p2 = simplified_vertices[simplified_faces[:, 2]]

        cross = np.cross(p1 - p0, p2 - p0)
        area_squared = np.sum(cross * cross, axis=1)

        valid_area = area_squared > 1e-16
        simplified_faces = simplified_faces[valid_area]

    # 9. Remove vertices no longer referenced by triangles.
    if len(simplified_faces) > 0:
        used_vertices, inverse_indices = np.unique(
            simplified_faces,
            return_inverse=True
        )

        simplified_vertices = simplified_vertices[used_vertices]
        simplified_attributes = simplified_attributes[used_vertices]

        simplified_faces = inverse_indices.reshape(-1, 3)

    else:
        simplified_vertices = np.empty(
            (0, 3), dtype=np.float32
        )
        simplified_attributes = np.empty(
            (0, vertex_attributes.shape[1]), dtype=np.float32
        )
        simplified_faces = np.empty((0, 3), dtype=np.int64)

    # UPDATED: Return generic attributes.
    return (
        np.ascontiguousarray(simplified_vertices, dtype=np.float32),
        np.ascontiguousarray(simplified_faces, dtype=np.uint32),
        np.ascontiguousarray(simplified_attributes, dtype=np.float32)
    )



def hw2_7(args):
    slang_device = spy.create_device()
    program = slang_device.load_program(
        "hw2/hw2_7.slang",
        ["vertex_main", "fragment_main"]
    )

    scene = hw2_scene.parse_scene(args.scene)
    camera = scene.camera
    width = camera.resolution[0]
    height = camera.resolution[1]
    a = width / height

    # LOD CONFIGURATION

    # Use the LOD ratios from the previous system.
    LOD_RATIOS = {
        "high": 1.0,
        "medium": 0.5,
        "low": 0.15
    }

    def select_lod(model_matrix, camera_position):

        mesh_position = model_matrix[:3, 3]

        distance = np.linalg.norm(mesh_position - camera_position)

        if distance < 10:
            return "high"

        elif distance < 25:
            return "medium"

        else:
            return "low"

    # GPU MESH UPLOAD WITH THREE LOD LEVELS

    gpu_meshes = []

    for mesh in scene.meshes:

        # Store all LOD versions for this mesh.
        lod_meshes = {}

        # Combine normals and UVs into one attribute array.
        vertex_attributes = np.concatenate(
            [
                mesh.vertex_normals,
                mesh.vertex_uvs
            ],
            axis=1
        )

        # Generate each LOD version.
        for lod_name, ratio in LOD_RATIOS.items():

            if ratio == 1.0:

                # Original mesh requires no simplification.
                lod_vertices = mesh.vertices
                lod_faces = mesh.faces
                lod_attributes = vertex_attributes

            else:

                # Simplify positions and attributes together
                lod_vertices, lod_faces, lod_attributes = simplify_mesh(
                    mesh.vertices,
                    mesh.faces,
                    vertex_attributes,
                    target_ratio=ratio
                )

                # Fallback if simplification removes every triangle.
                if len(lod_faces) == 0:
                    lod_vertices = mesh.vertices
                    lod_faces = mesh.faces
                    lod_attributes = vertex_attributes

            # Separate normals and UVs after simplification.
            lod_normals = lod_attributes[:, :3]
            lod_uvs = lod_attributes[:, 3:5]

            # Upload vertices.
            vertices = buffer.structured_typed_buffer_from_numpy(
                slang_device, lod_vertices, 'float3'
            )

            # Upload normals.
            vertex_normals = buffer.structured_typed_buffer_from_numpy(
                slang_device, lod_normals, 'float3'
            )

            # Upload UVs.
            vertex_uvs = buffer.structured_typed_buffer_from_numpy(
                slang_device, lod_uvs, 'float2'
            )

            # Create index buffer.
            indices_host = np.ascontiguousarray(
                lod_faces.reshape(-1),
                dtype=np.uint32
            )

            indices = slang_device.create_buffer(
                size=indices_host.nbytes,
                usage=spy.BufferUsage.index_buffer,
                data=indices_host
            )

            # Create render state.
            render_state = spy.RenderState({
                'viewports': [
                    spy.Viewport.from_size(width, height)
                ],
                'scissor_rects': [
                    spy.ScissorRect.from_size(width, height)
                ],
                'index_buffer': spy.BufferOffsetPair(indices),
                'index_format': spy.IndexFormat.uint32,
            })

            # Store this LOD's GPU resources.
            lod_meshes[lod_name] = {
                'vertices': vertices,
                'indices': indices,
                'vertex_normals': vertex_normals,
                'vertex_uvs': vertex_uvs,
                'render_state': render_state,

                # NEW: Store the triangle count for this LOD.
                'num_faces': len(lod_faces)
            }

        # Save all three LODs for this mesh.
        gpu_meshes.append(lod_meshes)

    color_image = slang_device.create_texture(
        width=width,
        height=height,
        format=spy.Format.rgba32_float,
        usage=(spy.TextureUsage.render_target |
               spy.TextureUsage.shader_resource |
               spy.TextureUsage.copy_source)
    )

    depth_image = slang_device.create_texture(
        width=width,
        height=height,
        format=spy.Format.d32_float,
        usage=spy.TextureUsage.depth_stencil
    )

    color_view = color_image.create_view()
    depth_view = depth_image.create_view()


    pipeline = slang_device.create_render_pipeline(
        program=program,
        input_layout=None,
        primitive_topology=spy.PrimitiveTopology.triangle_list,
        targets=[
            spy.ColorTargetDesc({"format": color_image.format})
        ],
        depth_stencil=spy.DepthStencilDesc({
            "format": spy.Format.d32_float,
            "depth_test_enable": True,
            "depth_write_enable": True,
            "depth_func": spy.ComparisonFunc.less,
        }),
        rasterizer=spy.RasterizerDesc({
            "cull_mode": spy.CullMode.none
        }),
    )

    render_pass_desc = spy.RenderPassDesc({
        'color_attachments': [
            spy.RenderPassColorAttachment({
                'view': color_view,
                'load_op': spy.LoadOp.clear,
                'store_op': spy.StoreOp.store,
                'clear_value': spy.float4(
                    scene.background[0],
                    scene.background[1],
                    scene.background[2], 1.0
                ),
            })
        ],
        'depth_stencil_attachment': spy.RenderPassDepthStencilAttachment({
            'view': depth_view,
            'depth_load_op': spy.LoadOp.clear,
            'depth_store_op': spy.StoreOp.dont_care,
            'depth_clear_value': 1.0,
        }),
    })

    clip_projection = np.array([
        [1 / (camera.s * a), 0, 0, 0],
        [0, 1 / camera.s, 0, 0],
        [0, 0, -1, -camera.z_near],
        [0, 0, -1, 0],
    ], dtype=np.float32)

    Kd_textures = [
        create_Kd_texture(
            slang_device,
            mesh.material,
            os.path.dirname(args.scene)
        )
        for mesh in scene.meshes
    ]

    Kd_sampler = slang_device.create_sampler()

    # Render frame with LOD selection

    def render_frame(command_encoder, t):

        t = t % scene.duration

        if camera.transform_keyframes:
            cam_to_world = hw2_scene.compose_transformations(
                interpolate_transformation(
                    camera.transform_keyframes, t
                )
            )
        else:
            cam_to_world = camera.cam_to_world

        view_matrix = np.linalg.inv(cam_to_world)

        # Camera world position used for LOD selection.
        camera_position = cam_to_world[:3, 3]

        render_pass = command_encoder.begin_render_pass(
            render_pass_desc
        )

        # Iterate through each mesh's LOD collection.
        for mesh, lod_meshes, Kd_texture in zip(
            scene.meshes, gpu_meshes, Kd_textures
        ):

            if mesh.transform_keyframes:
                model_matrix = hw2_scene.compose_transformations(
                    interpolate_transformation(
                        mesh.transform_keyframes, t
                    )
                )
            else:
                model_matrix = mesh.model_matrix

            # SELECT LOD FOR THIS MESH

            selected_lod = select_lod(model_matrix, camera_position)

            # Get the selected GPU mesh.
            gpu_mesh = lod_meshes[selected_lod]

            normal_matrix = np.linalg.inv(
                model_matrix[:3, :3]
            ).T

            normal_matrix = np.asarray(
                normal_matrix, dtype=np.float32
            )

            MVP = clip_projection @ view_matrix @ model_matrix

            root = render_pass.bind_pipeline(pipeline)
            cursor = spy.ShaderCursor(root)

            cursor.find_field("MVP").write(spy.float4x4(MVP))
            cursor.find_field("model_matrix").write(spy.float4x4(model_matrix))
            cursor.find_field("normal_matrix").write(spy.float3x3(normal_matrix))

            # Bind LOD buffers.
            cursor.find_field("vertices").write(gpu_mesh['vertices'])
            cursor.find_field("vertex_normals").write(gpu_mesh['vertex_normals'])
            cursor.find_field("vertex_uvs").write(gpu_mesh['vertex_uvs'])

            cursor.find_field("light_dir").write(spy.float3(scene.light_dir))
            cursor.find_field("light_color").write(spy.float3(scene.light_color))
            cursor.find_field("camera_position").write(spy.float3(camera_position))
            cursor.find_field("Kd_texture").write(Kd_texture)
            cursor.find_field("Kd_sampler").write(Kd_sampler)
            cursor.find_field("Ks").write(spy.float3(mesh.material['Ks']))
            cursor.find_field("exponent").write(mesh.material['exponent'])

            # Set render state for selected LOD.
            render_pass.set_render_state(gpu_mesh['render_state'])

            # Use selected LOD's triangle count.
            render_pass.draw_indexed(
                spy.DrawArguments({
                    "vertex_count": 3 * gpu_mesh['num_faces'],
                    "instance_count": 1,
                    "start_index_location": 0,
                })
            )

        render_pass.end()

    if args.output == None:

        app = window.App(slang_device, color_image)

        vars = {'time': 0.0}

        def update(t, vars):
            vars['time'] = t
            return vars

        def render(command_encoder, vars, img):
            render_frame(command_encoder, vars['time'])

        app.run(vars, render, update)

    else:

        t = args.time % scene.duration if hasattr(args, 'time') else 0.0

        command_encoder = slang_device.create_command_encoder()

        render_frame(command_encoder, t)

        slang_device.submit_command_buffer(command_encoder.finish())

        image.save_png(args.output,color_image.to_numpy())




def proj(args):
    slang_device = spy.create_device()

    program = slang_device.load_program(
        "hw2/proj.slang",
        ["vertex_main", "fragment_main"]
    )

    TAM_LAYERS = 6
    TAM_MIPS = 3
    TAM_DIR = 'hw2/tam'
    INK = spy.float3(0.0, 0.0, 0.0)

    # TONE ART MAP TEXTURES

    tam = slang_device.create_texture(
        type=spy.TextureType.texture_2d_array,
        format=spy.Format.r8_unorm,
        width=256,
        height=256,
        array_length=TAM_LAYERS,
        mip_count=TAM_MIPS,
        usage=(
            spy.TextureUsage.shader_resource |
            spy.TextureUsage.copy_destination
        ),
    )

    for layer in range(TAM_LAYERS):
        for mip in range(TAM_MIPS):
            path = os.path.join(
                TAM_DIR,
                f'tone_{layer}_mip{mip}.png'
            )

            img = Image.open(path).convert('L')
            coverage = 255 - np.asarray(img, dtype=np.uint8)

            tam.copy_from_numpy(
                np.ascontiguousarray(coverage),
                layer=layer,
                mip=mip
            )

    tam_sampler = slang_device.create_sampler(
        min_filter=spy.TextureFilteringMode.linear,
        mag_filter=spy.TextureFilteringMode.linear,
        mip_filter=spy.TextureFilteringMode.linear,
        address_u=spy.TextureAddressingMode.wrap,
        address_v=spy.TextureAddressingMode.wrap,
        address_w=spy.TextureAddressingMode.clamp_to_edge,
    )

    scene = hw2_scene.parse_scene(args.scene)
    camera = scene.camera

    width = camera.resolution[0]
    height = camera.resolution[1]
    a = width / height

    # LOD CONFIGURATION

    LOD_RATIOS = {
        "high": 1.0,
        "medium": 0.5,
        "low": 0.15
    }

    def select_lod(model_matrix, camera_position):
        # Get the mesh's world-space position.
        mesh_position = model_matrix[:3, 3]

        # Calculate the distance between the camera and mesh.
        distance = np.linalg.norm(
            mesh_position - camera_position
        )

        if distance < 10:
            return "high"
        elif distance < 25:
            return "medium"
        else:
            return "low"

    # GPU MESH UPLOAD WITH THREE LOD LEVELS

    gpu_meshes = []

    for mesh in scene.meshes:

        lod_meshes = {}

        # Combine normals and UVs into one attribute array.
        vertex_attributes = np.concatenate(
            [
                mesh.vertex_normals,
                mesh.vertex_uvs
            ],
            axis=1
        )

        # Generate and upload each LOD.
        for lod_name, ratio in LOD_RATIOS.items():

            if ratio == 1.0:
                # High LOD uses the original mesh.
                lod_vertices = mesh.vertices
                lod_faces = mesh.faces
                lod_attributes = vertex_attributes

            else:
                # Simplify the mesh and its vertex attributes.
                lod_vertices, lod_faces, lod_attributes = simplify_mesh(
                    mesh.vertices,
                    mesh.faces,
                    vertex_attributes,
                    target_ratio=ratio
                )

                # Fallback if simplification removes all triangles.
                if len(lod_faces) == 0:
                    lod_vertices = mesh.vertices
                    lod_faces = mesh.faces
                    lod_attributes = vertex_attributes

            # Separate normals and UVs.
            lod_normals = lod_attributes[:, :3].copy()
            lod_uvs = lod_attributes[:, 3:5]

            # Normalize averaged normals.
            normal_lengths = np.linalg.norm(
                lod_normals,
                axis=1,
                keepdims=True
            )

            lod_normals = lod_normals / np.maximum(
                normal_lengths,
                1e-8
            )

            # Upload vertices.
            vertices = buffer.structured_typed_buffer_from_numpy(slang_device,lod_vertices,'float3')

            # Upload normals.
            vertex_normals = buffer.structured_typed_buffer_from_numpy(slang_device,lod_normals,'float3')

            # Upload UVs.
            vertex_uvs = buffer.structured_typed_buffer_from_numpy(slang_device,lod_uvs,'float2')

            # Create index buffer.
            indices_host = np.ascontiguousarray(
                lod_faces.reshape(-1),
                dtype=np.uint32
            )

            indices = slang_device.create_buffer(
                size=indices_host.nbytes,
                usage=spy.BufferUsage.index_buffer,
                data=indices_host
            )

            # Create render state.
            render_state = spy.RenderState({
                'viewports': [
                    spy.Viewport.from_size(width, height)
                ],
                'scissor_rects': [
                    spy.ScissorRect.from_size(width, height)
                ],
                'index_buffer': spy.BufferOffsetPair(indices),
                'index_format': spy.IndexFormat.uint32,
            })

            # Store this LOD's GPU resources.
            lod_meshes[lod_name] = {
                'vertices': vertices,
                'indices': indices,
                'vertex_normals': vertex_normals,
                'vertex_uvs': vertex_uvs,
                'render_state': render_state,
                'num_faces': len(lod_faces)
            }

        # ========================================================
        # ORIGINAL TRIPLANAR INFORMATION
        # ========================================================

        uv = mesh.vertex_uvs

        use_triplanar = not (
            len(uv) and np.ptp(uv, axis=0).max() > 1e-6
        )

        obj_min = mesh.vertices.min(axis=0)

        obj_extent = float(
            (mesh.vertices.max(axis=0) - obj_min).max()
        )

        # Store LODs and triplanar information together.
        gpu_meshes.append({
            'lods': lod_meshes,
            'use_triplanar': int(use_triplanar),
            'obj_min': obj_min,
            'obj_extent': obj_extent
        })

    # ============================================================
    # RENDER TARGETS
    # ============================================================

    color_image = slang_device.create_texture(
        width=width,
        height=height,
        format=spy.Format.rgba32_float,
        usage=(
            spy.TextureUsage.render_target |
            spy.TextureUsage.shader_resource |
            spy.TextureUsage.copy_source
        )
    )

    depth_image = slang_device.create_texture(
        width=width,
        height=height,
        format=spy.Format.d32_float,
        usage=spy.TextureUsage.depth_stencil
    )

    normal_image = slang_device.create_texture(
        width=width,
        height=height,
        format=spy.Format.rgba32_float,
        usage=(
            spy.TextureUsage.render_target |
            spy.TextureUsage.shader_resource
        )
    )

    final_image = slang_device.create_texture(
        width=width,
        height=height,
        format=spy.Format.rgba32_float,
        usage=(
            spy.TextureUsage.unordered_access |
            spy.TextureUsage.shader_resource |
            spy.TextureUsage.copy_source
        )
    )

    color_view = color_image.create_view()
    depth_view = depth_image.create_view()
    normal_view = normal_image.create_view()

    # ============================================================
    # RENDER PIPELINE
    # ============================================================

    pipeline = slang_device.create_render_pipeline(
        program=program,
        input_layout=None,
        primitive_topology=spy.PrimitiveTopology.triangle_list,
        targets=[
            spy.ColorTargetDesc({
                "format": color_image.format
            }),
            spy.ColorTargetDesc({
                "format": normal_image.format
            })
        ],
        depth_stencil=spy.DepthStencilDesc({
            "format": spy.Format.d32_float,
            "depth_test_enable": True,
            "depth_write_enable": True,
            "depth_func": spy.ComparisonFunc.less,
        }),
        rasterizer=spy.RasterizerDesc({
            "cull_mode": spy.CullMode.none
        }),
    )

    # Outline compute shader.
    outline_shader = device.load_compute_shader(
        slang_device,
        'hw2/outline.slang',
        'outline'
    )

    render_pass_desc = spy.RenderPassDesc({
        'color_attachments': [
            spy.RenderPassColorAttachment({
                'view': color_view,
                'load_op': spy.LoadOp.clear,
                'store_op': spy.StoreOp.store,
                'clear_value': spy.float4(
                    scene.background[0],
                    scene.background[1],
                    scene.background[2],
                    1.0
                ),
            }),
            spy.RenderPassColorAttachment({
                'view': normal_view,
                'load_op': spy.LoadOp.clear,
                'store_op': spy.StoreOp.store,
                'clear_value': spy.float4(
                    0.0, 0.0, 0.0, 1e6
                ),
            }),
        ],
        'depth_stencil_attachment': spy.RenderPassDepthStencilAttachment({
            'view': depth_view,
            'depth_load_op': spy.LoadOp.clear,
            'depth_store_op': spy.StoreOp.dont_care,
            'depth_clear_value': 1.0,
        }),
    })

    # ============================================================
    # CAMERA PROJECTION
    # ============================================================

    clip_projection = np.array([
        [1 / (camera.s * a), 0, 0, 0],
        [0, 1 / camera.s, 0, 0],
        [0, 0, -1, -camera.z_near],
        [0, 0, -1, 0],
    ], dtype=np.float32)

    # ============================================================
    # MATERIAL TEXTURES
    # ============================================================

    Kd_textures = [
        create_Kd_texture(
            slang_device,
            mesh.material,
            os.path.dirname(args.scene)
        )
        for mesh in scene.meshes
    ]

    Kd_sampler = slang_device.create_sampler()

    # ============================================================
    # RENDER FRAME WITH LOD SELECTION
    # ============================================================

    def render_frame(command_encoder, t):

        t = t % scene.duration

        # Camera animation.
        if camera.transform_keyframes:
            cam_to_world = hw2_scene.compose_transformations(
                interpolate_transformation(
                    camera.transform_keyframes,
                    t
                )
            )
        else:
            cam_to_world = camera.cam_to_world

        view_matrix = np.linalg.inv(cam_to_world)

        # Camera world position for LOD selection.
        camera_position = cam_to_world[:3, 3]

        render_pass = command_encoder.begin_render_pass(
            render_pass_desc
        )

        for mesh, gpu_mesh, Kd_texture in zip(
            scene.meshes,
            gpu_meshes,
            Kd_textures
        ):

            # Mesh animation.
            if mesh.transform_keyframes:
                model_matrix = hw2_scene.compose_transformations(
                    interpolate_transformation(
                        mesh.transform_keyframes,
                        t
                    )
                )
            else:
                model_matrix = mesh.model_matrix

            # ====================================================
            # SELECT LOD
            # ====================================================

            selected_lod = select_lod(
                model_matrix,
                camera_position
            )

            lod_data = gpu_mesh['lods'][selected_lod]

            # ====================================================
            # TRANSFORM MATRICES
            # ====================================================

            normal_matrix = np.linalg.inv(model_matrix[:3, :3]).T

            normal_matrix = np.asarray(normal_matrix,dtype=np.float32)

            MVP = clip_projection @ view_matrix @ model_matrix

            # ====================================================
            # SHADER BINDINGS
            # ====================================================

            root = render_pass.bind_pipeline(pipeline)
            cursor = spy.ShaderCursor(root)
            cursor.find_field("MVP").write(spy.float4x4(MVP))
            cursor.find_field("model_matrix").write(spy.float4x4(model_matrix))
            cursor.find_field("normal_matrix").write(spy.float3x3(normal_matrix))
            # Bind the selected LOD's vertex buffers.
            cursor.find_field("vertices").write(lod_data['vertices'])
            cursor.find_field("vertex_normals").write(lod_data['vertex_normals'])
            cursor.find_field("vertex_uvs").write(lod_data['vertex_uvs'])
            # Lighting.
            cursor.find_field("light_dir").write(spy.float3(scene.light_dir))
            cursor.find_field("light_color").write(spy.float3(scene.light_color))
            cursor.find_field("camera_position").write(spy.float3(camera_position))
            # Material properties.
            cursor.find_field("Kd_texture").write(Kd_texture)
            cursor.find_field("Kd_sampler").write(Kd_sampler)
            cursor.find_field("Ks").write(spy.float3(mesh.material['Ks']))
            cursor.find_field("exponent").write(mesh.material['exponent'])
            # Tone art map properties.
            cursor.find_field("tam").write(tam)
            cursor.find_field("tam_sampler").write(tam_sampler)
            cursor.find_field("hatch_scale").write(4.0)
            cursor.find_field("ink_color").write(INK)
            # Triplanar properties.
            cursor.find_field("use_triplanar").write(gpu_mesh['use_triplanar'])
            cursor.find_field("obj_min").write(spy.float3(gpu_mesh['obj_min']))
            cursor.find_field("obj_extent").write(gpu_mesh['obj_extent'])

            cursor.find_field("triplanar_sharpness").write(6.0)


            render_pass.set_render_state(lod_data['render_state'])

            render_pass.draw_indexed(
                spy.DrawArguments({
                    "vertex_count": 3 * lod_data['num_faces'],
                    "instance_count": 1,
                    "start_index_location": 0,
                })
            )

        render_pass.end()

        outline_shader.kernel.dispatch(
            thread_count=[width, height, 1],
            command_encoder=command_encoder,
            vars={
                'color_in': color_image,
                'nd_in': normal_image,
                'out_image': final_image,
                'width': width,
                'height': height,
                'depth_thresh': 0.06,
                'normal_thresh': 0.6,
                'radius': 2,
                'line_color': INK,
                'boil_frame': int(t * 8),
                'boil_amount': 1.5,
                'boil_scale': 24.0,
            },
        )

    if args.output == None:

        app = window.App(
            slang_device,
            final_image
        )

        vars = {'time': 0.0}

        def update(t, vars):
            vars['time'] = t
            return vars

        def render(command_encoder, vars, img):
            render_frame(
                command_encoder,
                vars['time']
            )

        app.run(vars, render, update)

    elif video.is_video_path(args.output):

        video.save_video(args.output,slang_device,render_frame,final_image,
            duration=scene.duration,fps=args.fps,seconds=args.seconds)

    else:

        t = args.time % scene.duration if hasattr(args, 'time') else 0.0

        command_encoder = slang_device.create_command_encoder()

        render_frame(command_encoder, t)

        slang_device.submit_command_buffer(
            command_encoder.finish()
        )

        image.save_png(
            args.output,
            final_image.to_numpy()
        )
