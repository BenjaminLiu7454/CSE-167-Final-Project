import json
import numpy as np
import math
import os
import trimesh

class TriangleMesh:
    """
        A TriangleMesh contains the following:
        vertices -> [N, 3] float numpy array
        faces -> [M, 3] int numpy array
        vertex_colors -> [N, 3] float numpy array
        vertex_normals -> [N, 3] float numpy array
        vertex_uvs -> [N, 2] float numpy array
        model_matrix -> [4, 4] numpy array
        material -> {'Kd': (float, float, float),
                      'texture': string,
                      'texture_image': PIL image (from glTF files),
                      'Ks': (float, float, float)
                      'exponent': float}
    """
    def __init__(self,
                 vertices,
                 faces,
                 vertex_colors,
                 vertex_normals,
                 vertex_uvs,
                 model_matrix,
                 transform_keyframes,
                 material):
        self.vertices = vertices
        self.faces = faces
        self.vertex_colors = vertex_colors
        self.vertex_normals = vertex_normals
        self.vertex_uvs = vertex_uvs
        self.model_matrix = model_matrix
        self.transform_keyframes = transform_keyframes
        self.material = material

    def __repr__(self):
        return (
            f"TriangleMesh(\n"
            f"  vertices={self.vertices},\n"
            f"  faces={self.faces},\n"
            f"  vertex_colors={self.vertex_colors},\n"
            f"  vertex_normals={self.vertex_normals},\n"
            f"  vertex_uvs={self.vertex_uvs},\n"
            f"  model_matrix={self.model_matrix}\n"
            f"  transform_keyframes={self.transform_keyframes}\n"
            f"  material={self.material}\n"
            f")"
        )

class Camera:
    """
        A Camera contains the following:
        cam_to_world -> [4, 4] numpy array
        transform_keyframes -> [Transform]
        Transform ->  {'time': float,
                       'transform': [{'scale'|'translate'|'rotate_x'|'rotate_y'|'rotate_z'|'lookat': transformation values}]}
        resolution -> (int, int)
        s -> float
        z_near -> float
    """
    def __init__(self,
                 cam_to_world,
                 transform_keyframes,
                 resolution,
                 s,
                 z_near):
        self.cam_to_world = cam_to_world
        self.transform_keyframes = transform_keyframes
        self.resolution = resolution
        self.s = s
        self.z_near = z_near

    def __repr__(self):
        return (
            f"Camera(\n"
            f"  cam_to_world={self.cam_to_world},\n"
            f"  transform_keyframes={self.transform_keyframes},\n"
            f"  resolution={self.resolution},\n"
            f"  s={self.s},\n"
            f"  z_near={self.z_near}\n"
            f")"
        )

class Scene:
    """
        A Scene contains the following:
        camera -> Camera
        background -> (float, float, float)
        meshes -> [TriangleMesh]
        duration -> float (for HW 2.4)
        light_dir -> (float, float, float) (for HW2.7)
        light_color -> (float, float, float) (for HW2.7)
    """
    def __init__(self,
                 camera,
                 background,
                 meshes,
                 duration,
                 light_dir,
                 light_color):
        self.camera = camera
        self.background = background
        self.meshes = meshes
        self.duration = duration
        self.light_dir = light_dir
        self.light_color = light_color

    def __repr__(self):
        return (
            f"Scene(\n"
            f"  camera={self.camera},\n"
            f"  background={self.background},\n"
            f"  meshes={self.meshes},\n"
            f"  duration={self.duration}\n"
            f"  light_dir={self.light_dir}\n"
            f"  light_color={self.light_color}\n"
            f")"
        )

def gltf_material(mesh):
    """
    Read the base color from a glTF (PBR) material, so a .gltf/.glb file
    brings its own texture. Returns a dict that parse_scene() uses as the
    default material; anything under "material" in the scene JSON overrides it.
    """
    material = {}
    mat = getattr(mesh.visual, 'material', None)
    if mat is None:
        return material
    image = getattr(mat, 'baseColorTexture', None)
    if image is not None:
        # a PIL image (embedded in .glb, or loaded from the .gltf's folder)
        material['texture_image'] = image
    else:
        factor = getattr(mat, 'baseColorFactor', None)
        if factor is not None:
            # glTF colors are linear; Kd goes into an sRGB texture, so encode it
            linear = np.asarray(factor[:3], dtype=np.float32) / 255.0
            srgb = np.where(linear <= 0.0031308, 12.92 * linear,
                            1.055 * np.power(linear, 1.0 / 2.4) - 0.055)
            material['Kd'] = srgb.tolist()
    return material


def parse_triangle_mesh(filename: str) -> TriangleMesh:
    ext = os.path.splitext(filename)[1].lower()
    file_material = {}
    if ext in ('.ply', '.obj', '.gltf', '.glb'):                               # parse ply, obj and gltf/glb files
        # force='mesh' merges multi-part files (OBJ groups, glTF nodes) into one
        # mesh, with each glTF node's transform applied
        mesh = trimesh.load(filename, process=False, force='mesh')

        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32)

        # The "mesh.vertex_normals" call 
        # computes normals if they aren't stored in the PLY
        vertex_normals = np.asarray(
            mesh.vertex_normals, dtype=np.float32)

        uv = getattr(mesh.visual, 'uv', None)
        if uv is not None and len(uv) == len(vertices):                         # checks if UV array doesn't line up one per vertex
            vertex_uvs = np.array(uv, dtype=np.float32)
            if ext in ('.obj', '.gltf', '.glb'):
                # trimesh returns OpenGL-style UVs (v = 0 at the bottom of the
                # image); this renderer samples with v = 0 at the top, like glTF
                vertex_uvs[:, 1] = 1.0 - vertex_uvs[:, 1]
        else:
            # if there's no UVs we set everything to 00
            vertex_uvs = np.zeros(
                (len(vertices), 2), dtype=np.float32)

        if mesh.visual.kind == 'vertex':
            vertex_colors = np.asarray(
                mesh.visual.vertex_colors[:, :3],
                dtype=np.float32) / 255.0
        else:
            vertex_colors = np.ones_like(vertices)

        if ext in ('.gltf', '.glb'):
            file_material = gltf_material(mesh)

    else:
        with open(filename, 'r') as f:
            mesh = json.load(f)

        vertices = np.array(mesh['vertices'], dtype=np.float32)
        faces = np.array(mesh['faces'], dtype=np.int32)
        vertex_colors = np.array(
            mesh['vertex_colors'], dtype=np.float32)

        if 'vertex_normals' in mesh:
            vertex_normals = np.array(
                mesh['vertex_normals'], dtype=np.float32)
        else:
            # Generate smooth vertex normals.
            tri_mesh = trimesh.Trimesh(
                vertices=vertices,
                faces=faces,
                process=False)
            vertex_normals = np.asarray(
                tri_mesh.vertex_normals, dtype=np.float32)

        vertex_uvs = np.array(
            mesh.get('vertex_uvs',
                     np.zeros((len(vertices), 2))),
            dtype=np.float32)

    return TriangleMesh(
        vertices, faces, vertex_colors,
        vertex_normals, vertex_uvs,
        model_matrix=np.eye(4, dtype=np.float32),
        transform_keyframes=[],
        material=file_material)

def compose_transformations(transformations):
    """
        Given a list of transformations, compose them into a matrix.
    """
    F = np.eye(4, dtype=np.float32)

    for transform in transformations:
        pass
        M = np.eye(4, dtype=np.float32)
        if "scale" in transform:                        #scale transform
            sx, sy, sz = transform["scale"]             #[sx    0   0   0]
            M[0,0] = sx                                 #[0     sy  0   0]
            M[1,1] = sy                                 #[0     0   sz  0]
            M[2,2] = sz                                 #[0     0   0   1]
        elif "translate" in transform:                  #translate transform
            tx, ty, tz = transform["translate"]         #[1     0   0  tx]
            M[0,3] = tx                                 #[0     1   0  ty]
            M[1,3] = ty                                 #[0     0   1  tz]
            M[2,3] = tz                                 #[0     0   0   1]
        elif "rotate_x" in transform:
            theta = np.radians(transform["rotate_x"][0])  #rotate x transform
            M[1,1] = np.cos(theta)                      #[1     0   0   0]
            M[1,2] = -np.sin(theta)                     #[0     cs -sn  0]
            M[2,1] = np.sin(theta)                      #[0     sn  cs  0]
            M[2,2] = np.cos(theta)                      #[0     0   0   1]
        elif "rotate_y" in transform:
            theta = np.radians(transform["rotate_y"][0])  #rotate y transform
            M[0,0] = np.cos(theta)                      #[cs    0   sn  0]
            M[0,2] = np.sin(theta)                      #[0     1   0   0]
            M[2,0] = -np.sin(theta)                     #[-sn   0   cs  0]
            M[2,2] = np.cos(theta)                      #[0     0   0   1]
        elif "rotate_z" in transform:
            theta = np.radians(transform["rotate_z"][0])  #rotate z transform
            M[0,0] = np.cos(theta)                      #[cs   -sn  0   0]
            M[0,1] = -np.sin(theta)                     #[sn    cs  0   0]
            M[1,0] = np.sin(theta)                      #[0     0   1   0]
            M[1,1] = np.cos(theta)                      #[0     0   0   1]
        elif "lookat" in transform:                         #lookat transform
            look = transform["lookat"]                      #use dtype=np.float32 to take cross products
            pos = np.array(look["position"], dtype=np.float32)  #[rx   u'x -dx px]
            tar = np.array(look["target"],   dtype=np.float32)  #[ry   u'y -dy py]
            up  = np.array(look["up"],       dtype=np.float32)  #[rz   u'z -dz pz]  
                                                                #[0     0   0   1]
            d = tar - pos               #direction
            d = d/ np.linalg.norm(d)    #normalize
            r = np.cross(d,up)
            r = r / np.linalg.norm(r)
            u = np.cross(r,d)           #recompute up vector
            M[:3,0] = r     #(rx,ry,rz)
            M[:3,1] = u     #(u'x,u'y,u'z)
            M[:3,2] = -d    #(-dx,-dy,-dz)
            M[:3,3] = pos   #(px,py,pz)
        F = M @ F   
    return F

def parse_scene(filename : str) -> Scene:
    scene_dir = os.path.dirname(filename)
    with open(filename, 'r') as f:
        scene = json.load(f)
        duration = 1.0
        if 'duration' in scene:
            duration = scene['duration']
        camera = scene['camera']
        cam_to_world = np.eye(4, dtype=np.float32)
        if 'transform' in camera:
            cam_to_world = compose_transformations(camera['transform'])
        transform_keyframes = []
        if 'transform_keyframes' in camera:
            transform_keyframes = camera['transform_keyframes']
        camera = Camera(cam_to_world,
                        transform_keyframes,
                        camera.get('resolution', (640, 480)),
                        camera.get('s', 1.0),
                        camera.get('z_near', 1e-3))
        background = scene['background']
        meshes = []
        for obj in scene['objects']:
            mesh_filename = os.path.join(scene_dir, obj['filename'])
            mesh = parse_triangle_mesh(mesh_filename)
            if 'transform' in obj:
                mesh.model_matrix = compose_transformations(obj['transform'])
            if 'transform_keyframes' in obj:
                mesh.transform_keyframes = obj['transform_keyframes']
            # Hatching options (proj renderer):
            #   "mapping": "auto" (UVs if the mesh has them), "uv" or "triplanar"
            #   "hatch_scale": TAM tiles per UV unit / across the object (triplanar)
            mesh.mapping = obj.get('mapping', 'auto')
            mesh.hatch_scale = obj.get('hatch_scale', None)
            #   "flat_color": [r, g, b] draws the object as one solid color (no hatching)
            mesh.flat_color = obj.get('flat_color', None)
            # Use dictionary merging to set default material parameters
            # (defaults, then the mesh file's own material, e.g. from glTF,
            #  then the scene JSON's "material", which wins)
            mesh.material = {
                'Kd': [0.5, 0.5, 0.5],
                'Ks': [0.5, 0.5, 0.5],
                'exponent': 32.0,
                **mesh.material,
                **obj.get('material', {})
            }
            meshes.append(mesh)

        light_dir = (1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
        light_color = (1.0, 1.0, 1.0)
        if 'light' in scene:
            light = scene['light']
            if 'light_dir' in light:
                light_dir = light['light_dir']
                # normalize to unit direction
                light_dir = tuple((np.asarray(light_dir) / np.linalg.norm(light_dir)).tolist())
            if 'light_color' in light:
                light_color = light['light_color']

    return Scene(camera, background, meshes, duration, light_dir, light_color)