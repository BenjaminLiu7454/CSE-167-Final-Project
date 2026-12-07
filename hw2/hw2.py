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

    # Upload meshes to GPU
    gpu_meshes = []
    for mesh in scene.meshes:
        vertices = buffer.structured_typed_buffer_from_numpy(
            slang_device, mesh.vertices, 'float3')
        vertex_normals = buffer.structured_typed_buffer_from_numpy(
            slang_device, mesh.vertex_normals, 'float3')
        vertex_uvs = buffer.structured_typed_buffer_from_numpy(
            slang_device, mesh.vertex_uvs, 'float2')
        indices_host = np.ascontiguousarray(
            mesh.faces.reshape(-1), dtype=np.uint32)
        indices = slang_device.create_buffer(
            size=indices_host.nbytes,
            usage=spy.BufferUsage.index_buffer,
            data=indices_host
        )

        render_state = spy.RenderState({
            'viewports': [spy.Viewport.from_size(width, height)],
            'scissor_rects': [spy.ScissorRect.from_size(width, height)],
            'index_buffer': spy.BufferOffsetPair(indices),
            'index_format': spy.IndexFormat.uint32,
        })

        gpu_meshes.append({
            'vertices': vertices,
            'indices': indices,
            'vertex_normals': vertex_normals,
            'vertex_uvs': vertex_uvs,
            'render_state': render_state
        })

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
                'clear_value': spy.float4(\
                    scene.background[0],
                    scene.background[1], 
                    scene.background[2], 1.0),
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
        create_Kd_texture(slang_device,
                          mesh.material,
                          os.path.dirname(args.scene))
        for mesh in scene.meshes
    ]

    Kd_sampler = slang_device.create_sampler()

    def render_frame(command_encoder, t):
        t = t % scene.duration
        if camera.transform_keyframes:
            cam_to_world = hw2_scene.compose_transformations(
                interpolate_transformation(camera.transform_keyframes, t)
            )
        else:
            cam_to_world = camera.cam_to_world

        view_matrix = np.linalg.inv(cam_to_world)

        render_pass = command_encoder.begin_render_pass(render_pass_desc)

        for mesh, gpu_mesh, Kd_texture in zip(scene.meshes, gpu_meshes, Kd_textures):
            if mesh.transform_keyframes:
                model_matrix = hw2_scene.compose_transformations(
                    interpolate_transformation(mesh.transform_keyframes, t)
                )
            else:
                model_matrix = mesh.model_matrix

            normal_matrix = np.linalg.inv(model_matrix[:3, :3]).T
            normal_matrix = np.asarray(normal_matrix, dtype=np.float32)

            MVP = clip_projection @ view_matrix @ model_matrix

            root = render_pass.bind_pipeline(pipeline)
            cursor = spy.ShaderCursor(root)

            cursor.find_field("MVP").write(spy.float4x4(MVP))
            cursor.find_field("model_matrix").write(spy.float4x4(model_matrix))
            cursor.find_field("normal_matrix").write(spy.float3x3(normal_matrix))
            cursor.find_field("vertices").write(gpu_mesh['vertices'])
            cursor.find_field("vertex_normals").write(gpu_mesh['vertex_normals'])
            cursor.find_field("vertex_uvs").write(gpu_mesh['vertex_uvs'])

            cursor.find_field("light_dir").write(spy.float3(scene.light_dir))
            cursor.find_field("light_color").write(spy.float3(scene.light_color))
            cursor.find_field("camera_position").write(
                spy.float3(cam_to_world[:3, 3]))

            cursor.find_field("Kd_texture").write(Kd_texture)
            cursor.find_field("Kd_sampler").write(Kd_sampler)
            cursor.find_field("Ks").write(spy.float3(mesh.material['Ks']))
            cursor.find_field("exponent").write(mesh.material['exponent'])
            cursor.find_field("Kd_texture").write(Kd_texture)

            render_pass.set_render_state(gpu_mesh['render_state'])
            render_pass.draw_indexed(spy.DrawArguments({
                "vertex_count": 3 * len(mesh.faces),
                "instance_count": 1,
                "start_index_location": 0,
            }))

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
        slang_device.submit_command_buffer(
            command_encoder.finish()
        )
        image.save_png(args.output, color_image.to_numpy())


def proj(args):
    slang_device = spy.create_device()
    program = slang_device.load_program(
        "hw2/proj.slang",
        ["vertex_main", "fragment_main"]
    )
    TAM_LAYERS = 6          # tone_0.png ... tone_5.png from tam_generator.py
    TAM_MIPS = 3            # 256, 128, 64
    TAM_DIR = 'hw2/tam'     # wherever you put the tone PNGs
    INK = spy.float3(0.0, 0.0, 0.0)

    tam = slang_device.create_texture(
        type=spy.TextureType.texture_2d_array,
        format=spy.Format.r8_unorm,
        width=256, height=256,
        array_length=TAM_LAYERS, mip_count=TAM_MIPS,
        usage=spy.TextureUsage.shader_resource | spy.TextureUsage.copy_destination,
    )
    for layer in range(TAM_LAYERS):          # tone 0..5
        for mip in range(TAM_MIPS):          # 256, 128, 64
            path = os.path.join(TAM_DIR, f'tone_{layer}_mip{mip}.png')
            img = Image.open(path).convert('L')
            coverage = 255 - np.asarray(img, dtype=np.uint8) #1 = ink
            tam.copy_from_numpy(np.ascontiguousarray(coverage), layer=layer, mip=mip)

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

    # Upload meshes to GPU
    gpu_meshes = []
    for mesh in scene.meshes:
        vertices = buffer.structured_typed_buffer_from_numpy(
            slang_device, mesh.vertices, 'float3')
        vertex_normals = buffer.structured_typed_buffer_from_numpy(
            slang_device, mesh.vertex_normals, 'float3')
        vertex_uvs = buffer.structured_typed_buffer_from_numpy(
            slang_device, mesh.vertex_uvs, 'float2')
        indices_host = np.ascontiguousarray(
            mesh.faces.reshape(-1), dtype=np.uint32)
        indices = slang_device.create_buffer(
            size=indices_host.nbytes,
            usage=spy.BufferUsage.index_buffer,
            data=indices_host
        )

        render_state = spy.RenderState({
                    'viewports': [spy.Viewport.from_size(width, height)],
                    'scissor_rects': [spy.ScissorRect.from_size(width, height)],
                    'index_buffer': spy.BufferOffsetPair(indices),
                    'index_format': spy.IndexFormat.uint32,
                })

        uv = mesh.vertex_uvs                                                    # TRIMAP compute per-mesh values in uplaod loop
        use_triplanar = not (len(uv) and np.ptp(uv, axis=0).max() > 1e-6)
        obj_min = mesh.vertices.min(axis=0)
        obj_extent = float((mesh.vertices.max(axis=0) - obj_min).max())

        gpu_meshes.append({
            'vertices': vertices,
            'indices': indices,
            'vertex_normals': vertex_normals,
            'vertex_uvs': vertex_uvs,
            'render_state': render_state,
            'use_triplanar': int(use_triplanar),                                # TRIMAP
            'obj_min': obj_min,
            'obj_extent': obj_extent,
        })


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

    normal_image = slang_device.create_texture(                                 #added
        width=width, height=height, format=spy.Format.rgba32_float,
        usage=spy.TextureUsage.render_target | spy.TextureUsage.shader_resource)
    normal_view = normal_image.create_view()
    final_image = slang_device.create_texture(
        width=width, height=height, format=spy.Format.rgba32_float,
        usage=(spy.TextureUsage.unordered_access | spy.TextureUsage.shader_resource
            | spy.TextureUsage.copy_source))



    color_view = color_image.create_view()
    depth_view = depth_image.create_view()

    pipeline = slang_device.create_render_pipeline(
        program=program,
        input_layout=None,
        primitive_topology=spy.PrimitiveTopology.triangle_list,
        targets=[
            spy.ColorTargetDesc({"format": color_image.format}),
            spy.ColorTargetDesc({"format": normal_image.format})                # added normal target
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

    outline_shader = device.load_compute_shader(slang_device, 'hw2/outline.slang', 'outline')       #outline shader

    render_pass_desc = spy.RenderPassDesc({                 
        'color_attachments': [
            spy.RenderPassColorAttachment({
                'view': color_view,
                'load_op': spy.LoadOp.clear,
                'store_op': spy.StoreOp.store,
                'clear_value': spy.float4(\
                    scene.background[0],
                    scene.background[1], 
                    scene.background[2], 1.0),
            }),
            spy.RenderPassColorAttachment({                                     # added rendercolorattachment SV_target -> normal image
                'view': normal_view,
                'load_op': spy.LoadOp.clear,
                'store_op': spy.StoreOp.store,
                'clear_value': spy.float4(0.0, 0.0, 0.0, 1e6),                  # background = very far
            }),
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
        create_Kd_texture(slang_device,
                          mesh.material,
                          os.path.dirname(args.scene))
        for mesh in scene.meshes
    ]

    Kd_sampler = slang_device.create_sampler()

    def render_frame(command_encoder, t):
        t = t % scene.duration
        if camera.transform_keyframes:
            cam_to_world = hw2_scene.compose_transformations(
                interpolate_transformation(camera.transform_keyframes, t)
            )
        else:
            cam_to_world = camera.cam_to_world

        view_matrix = np.linalg.inv(cam_to_world)

        render_pass = command_encoder.begin_render_pass(render_pass_desc)

        for mesh, gpu_mesh, Kd_texture in zip(scene.meshes, gpu_meshes, Kd_textures):
            if mesh.transform_keyframes:
                model_matrix = hw2_scene.compose_transformations(
                    interpolate_transformation(mesh.transform_keyframes, t)
                )
            else:
                model_matrix = mesh.model_matrix

            normal_matrix = np.linalg.inv(model_matrix[:3, :3]).T
            normal_matrix = np.asarray(normal_matrix, dtype=np.float32)

            MVP = clip_projection @ view_matrix @ model_matrix

            root = render_pass.bind_pipeline(pipeline)
            cursor = spy.ShaderCursor(root)

            cursor.find_field("MVP").write(spy.float4x4(MVP))
            cursor.find_field("model_matrix").write(spy.float4x4(model_matrix))
            cursor.find_field("normal_matrix").write(spy.float3x3(normal_matrix))
            cursor.find_field("vertices").write(gpu_mesh['vertices'])
            cursor.find_field("vertex_normals").write(gpu_mesh['vertex_normals'])
            cursor.find_field("vertex_uvs").write(gpu_mesh['vertex_uvs'])

            cursor.find_field("light_dir").write(spy.float3(scene.light_dir))
            cursor.find_field("light_color").write(spy.float3(scene.light_color))
            cursor.find_field("camera_position").write(
                spy.float3(cam_to_world[:3, 3]))

            cursor.find_field("Kd_texture").write(Kd_texture)
            cursor.find_field("Kd_sampler").write(Kd_sampler)
            cursor.find_field("Ks").write(spy.float3(mesh.material['Ks']))
            cursor.find_field("exponent").write(mesh.material['exponent'])
            cursor.find_field("Kd_texture").write(Kd_texture)
            cursor.find_field("tam").write(tam)
            cursor.find_field("tam_sampler").write(tam_sampler)
            cursor.find_field("hatch_scale").write(4.0)
            cursor.find_field("ink_color").write(INK)
            cursor.find_field("use_triplanar").write(gpu_mesh['use_triplanar']) # TRIMAP 
            cursor.find_field("obj_min").write(spy.float3(gpu_mesh['obj_min'])) #
            cursor.find_field("obj_extent").write(gpu_mesh['obj_extent'])       #
            cursor.find_field("triplanar_sharpness").write(6.0)                 #
            render_pass.set_render_state(gpu_mesh['render_state'])
            render_pass.draw_indexed(spy.DrawArguments({
                "vertex_count": 3 * len(mesh.faces),
                "instance_count": 1,
                "start_index_location": 0,
            }))


        render_pass.end()

        outline_shader.kernel.dispatch(
            thread_count=[width, height, 1],     # one thread per pixel
            command_encoder=command_encoder,
            # Globals in outline.slang must go through vars={...};
            # plain keyword args only bind to entry-point parameters.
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
                'boil_frame': int(t * 8),                                       # BOIL: redraw the lines 8 times per second
                'boil_amount': 1.5,                                             # BOIL: max wobble in pixels (0 = off)
                'boil_scale': 24.0,                                             # BOIL: length of one wiggle along the line, in pixels
            },
        )

    if args.output == None:
        app = window.App(slang_device, final_image)
        vars = {'time': 0.0}
        def update(t, vars):
            vars['time'] = t
            return vars

        def render(command_encoder, vars, img):
            render_frame(command_encoder, vars['time'])

        app.run(vars, render, update)
    elif video.is_video_path(args.output):                                              #video
        video.save_video(args.output, slang_device, render_frame, final_image,          #
                         duration=scene.duration, fps=args.fps, seconds=args.seconds)   #

    else:
        t = args.time % scene.duration if hasattr(args, 'time') else 0.0
        command_encoder = slang_device.create_command_encoder()
        render_frame(command_encoder, t)
        slang_device.submit_command_buffer(
            command_encoder.finish()
        )
        image.save_png(args.output, final_image.to_numpy())