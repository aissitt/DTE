"""Shader setup for the DTE scene: Earth/Moon Hapke BRDF, Henyey-Greenberg
clouds, Principled fallbacks, and the star emission material."""

import os
import bpy

from utils import km_to_BU

def ensure_osl_node_inputs(script_node, input_defaults=None):
    """Reload an OSL script node and set defaults for any inputs in input_defaults."""
    script_node.update()
    if input_defaults:
        for name, value in input_defaults.items():
            if name in script_node.inputs:
                script_node.inputs[name].default_value = value


EARTH_A_BU = km_to_BU(6378.137)
EARTH_B_BU = km_to_BU(6356.752)
_GEODETIC_K = (6378.137 / 6356.752) ** 2
# topography: 0 (sea level and below) to 6400 m, linear in 8 bits (25.1 m per level,
# checked against Salar de Uyuni, Lake Titicaca, Lake Victoria and the South Pole); a
# 2 x 2 average of topography_21K.png. topography_10k.png is not linear in height
TOPOGRAPHY_MAP = "topography_10k_linear.png"
TOPOGRAPHY_MAX_KM = 6.4
# ldem_16_uint.tif (NASA SVS CGI Moon Kit): LOLA elevation in half-metres, unsigned 16
# bits, so map value 1 is 65535 half-metres
MOON_DEM_MAX_KM = 65535 * 0.5e-3


def latlon_texture_vector(nodes, links, location=(-1400, 0), k=_GEODETIC_K):
    """Equirectangular texture vector from object-space position.

    u = (lon + 180) / 360 with lon measured from object +X toward +Y, v = (lat + 90) / 180
    with geodetic latitude on the WGS84 ellipsoid. Returns the Combine XYZ output socket.
    """
    x0, y0 = location
    tc = nodes.new("ShaderNodeTexCoord")
    tc.location = (x0, y0)
    sep = nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (x0 + 180, y0)
    links.new(tc.outputs["Object"], sep.inputs[0])

    lon = nodes.new("ShaderNodeMath")
    lon.operation = 'ARCTAN2'
    lon.location = (x0 + 360, y0 + 120)
    links.new(sep.outputs["Y"], lon.inputs[0])
    links.new(sep.outputs["X"], lon.inputs[1])
    u = nodes.new("ShaderNodeMath")
    u.operation = 'MULTIPLY_ADD'
    u.location = (x0 + 540, y0 + 120)
    links.new(lon.outputs[0], u.inputs[0])
    u.inputs[1].default_value = 1.0 / (2.0 * 3.141592653589793)
    u.inputs[2].default_value = 0.5

    xy = nodes.new("ShaderNodeCombineXYZ")
    xy.location = (x0 + 360, y0 - 60)
    links.new(sep.outputs["X"], xy.inputs[0])
    links.new(sep.outputs["Y"], xy.inputs[1])
    rho = nodes.new("ShaderNodeVectorMath")
    rho.operation = 'LENGTH'
    rho.location = (x0 + 540, y0 - 60)
    links.new(xy.outputs[0], rho.inputs[0])
    zk = nodes.new("ShaderNodeMath")
    zk.operation = 'MULTIPLY'
    zk.location = (x0 + 540, y0 - 200)
    links.new(sep.outputs["Z"], zk.inputs[0])
    zk.inputs[1].default_value = k
    lat = nodes.new("ShaderNodeMath")
    lat.operation = 'ARCTAN2'
    lat.location = (x0 + 720, y0 - 120)
    links.new(zk.outputs[0], lat.inputs[0])
    links.new(rho.outputs["Value"], lat.inputs[1])
    v = nodes.new("ShaderNodeMath")
    v.operation = 'MULTIPLY_ADD'
    v.location = (x0 + 900, y0 - 120)
    links.new(lat.outputs[0], v.inputs[0])
    v.inputs[1].default_value = 1.0 / 3.141592653589793
    v.inputs[2].default_value = 0.5

    uv = nodes.new("ShaderNodeCombineXYZ")
    uv.location = (x0 + 1080, y0)
    links.new(u.outputs[0], uv.inputs[0])
    links.new(v.outputs[0], uv.inputs[1])
    return uv.outputs[0]


def _clamped_lookup(nodes, links, u, v, img, location):
    """Equirectangular lookup of img at (u, v) with v clamped to the centres of the first
    and last texel rows: the extension stays REPEAT so u wraps across the antimeridian,
    and the clamp keeps v from wrapping across a pole to the opposite pole's row.
    Returns (texture node, clamped v socket)."""
    h = img.size[1]
    x0, y0 = location
    vc = nodes.new("ShaderNodeClamp")
    vc.location = (x0 - 360, y0 - 80)
    links.new(v, vc.inputs["Value"])
    vc.inputs["Min"].default_value = 0.5 / h
    vc.inputs["Max"].default_value = 1.0 - 0.5 / h
    uv = nodes.new("ShaderNodeCombineXYZ")
    uv.location = (x0 - 180, y0)
    links.new(u, uv.inputs[0])
    links.new(vc.outputs[0], uv.inputs[1])
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.interpolation = 'Linear'
    tex.extension = 'REPEAT'
    tex.location = location
    links.new(uv.outputs[0], tex.inputs["Vector"])
    return tex, vc.outputs[0]


def _load_image(path, colorspace):
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def _image_node(nodes, links, path, colorspace, vector_socket, location):
    img = _load_image(path, colorspace)
    sep = nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (location[0] - 540, location[1])
    links.new(vector_socket, sep.inputs[0])
    tex, _ = _clamped_lookup(nodes, links, sep.outputs["X"], sep.outputs["Y"], img, location)
    return tex


def _bump_samples(nodes, links, img, uv, script_node, height_bu, k, location):
    """Feed script_node's height_bump.h inputs: four lookups of the height map img, one
    texel east, west, north and south of uv, with v clamped to the first and last texel
    rows, and the u and v spans between them. k is the latitude factor of uv
    (latlon_texture_vector). Replaces Blender's Bump node, whose OSL version reads
    derivatives that OSL on OptiX loses (the normals tilted 80-90 deg in low-orbit views)."""
    w, h = img.size
    x0, y0 = location
    sep = nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (x0 - 900, y0)
    links.new(uv, sep.inputs[0])
    u, v = sep.outputs["X"], sep.outputs["Y"]
    clamped = {}
    for n, (name, du, dv) in enumerate((("bump_e", 1.0 / w, 0.0), ("bump_w", -1.0 / w, 0.0),
                                        ("bump_n", 0.0, 1.0 / h), ("bump_s", 0.0, -1.0 / h))):
        loc = (x0, y0 - 250 * n)
        uu, vv = u, v
        if du:
            add = nodes.new("ShaderNodeMath")
            add.operation = 'ADD'
            add.location = (loc[0] - 720, loc[1])
            links.new(u, add.inputs[0])
            add.inputs[1].default_value = du
            uu = add.outputs[0]
        if dv:
            add = nodes.new("ShaderNodeMath")
            add.operation = 'ADD'
            add.location = (loc[0] - 720, loc[1] - 80)
            links.new(v, add.inputs[0])
            add.inputs[1].default_value = dv
            vv = add.outputs[0]
        tex, vc = _clamped_lookup(nodes, links, uu, vv, img, loc)
        clamped[name] = vc
        links.new(tex.outputs["Color"], script_node.inputs[name])
    span = nodes.new("ShaderNodeMath")
    span.operation = 'SUBTRACT'
    span.location = (x0 + 200, y0 - 1000)
    links.new(clamped["bump_n"], span.inputs[0])
    links.new(clamped["bump_s"], span.inputs[1])
    links.new(span.outputs[0], script_node.inputs["bump_dv"])
    links.new(clamped["bump_e"], script_node.inputs["bump_v"])
    script_node.inputs["bump_du"].default_value = 2.0 / w
    script_node.inputs["bump_height"].default_value = height_bu
    script_node.inputs["bump_k"].default_value = k


def _osl_node(nodes, filename, location=(-200, 0)):
    node = nodes.new("ShaderNodeScript")
    node.mode = 'EXTERNAL'
    node.filepath = bpy.path.abspath(f"//../Shaders/{filename}")
    node.location = location
    node.update()
    if not node.inputs:
        print(f"[Error] {filename} compiled with no inputs (check the .osl for errors)")
        return None
    return node


def _sun_vector_node(nodes, links, script_node, location=(-600, -400)):
    combine_sun = nodes.new("ShaderNodeCombineXYZ")
    combine_sun.name = "SunDirectionVector"
    combine_sun.label = "SunDirection"
    combine_sun.location = location
    links.new(combine_sun.outputs[0], script_node.inputs["sun_dir"])
    return combine_sun


def _fresh_material(obj_name):
    obj = bpy.data.objects.get(obj_name)
    if not obj or not obj.data.materials:
        print(f"[Error] {obj_name} object or material not found.")
        return None
    mat = obj.data.materials[0]
    mat.use_nodes = True
    mat.node_tree.nodes.clear()
    return mat


def _set_shell_geometry(script_node):
    from import_objects import CLOUD_ALTITUDE_KM
    for name, value in (("r_eq", EARTH_A_BU), ("r_pol", EARTH_B_BU), ("km_per_unit", km_to_BU(1.0) ** -1),
                        ("cloud_altitude_km", CLOUD_ALTITUDE_KM)):
        if name in script_node.inputs:
            script_node.inputs[name].default_value = value


def setup_realistic_earth_shader():
    """Earth surface material: earth_surface.osl with the colour texture, land/ocean
    mask and topography bump, all mapped from object-space latitude and longitude."""
    mat = _fresh_material("Earth")
    if mat is None:
        return
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    script_node = _osl_node(nodes, "earth_surface.osl")
    if script_node is None:
        return
    _set_shell_geometry(script_node)
    uv = latlon_texture_vector(nodes, links)

    textures = bpy.path.abspath("//../Textures")
    color_tex = _image_node(nodes, links, os.path.join(textures, "earth_color_10K.tif"), 'sRGB', uv, (-700, 200))
    mask_tex = _image_node(nodes, links, os.path.join(textures, "earth_landocean_8K_gray.png"), 'Non-Color', uv, (-700, -50))
    links.new(color_tex.outputs["Color"], script_node.inputs["color_map"])
    links.new(mask_tex.outputs["Color"], script_node.inputs["ocean_mask"])

    shadow_uv = _osl_node(nodes, "earth_cloud_shadow_uv.osl", (-1000, -350))
    if shadow_uv is not None:
        _set_shell_geometry(shadow_uv)
        shadow_tex = _image_node(nodes, links, os.path.join(textures, "earth_clouds_8K.tif"), 'Non-Color',
                                 shadow_uv.outputs["uv"], (-700, -300))
        shadow_tex.name = "CloudShadowMap"
        links.new(shadow_tex.outputs["Color"], script_node.inputs["cloud_shadow_map"])

    topo = _load_image(os.path.join(textures, TOPOGRAPHY_MAP), 'Non-Color')
    _bump_samples(nodes, links, topo, uv, script_node, km_to_BU(TOPOGRAPHY_MAX_KM), _GEODETIC_K, (-700, 650))

    sun = _sun_vector_node(nodes, links, script_node)
    if shadow_uv is not None:
        links.new(sun.outputs[0], shadow_uv.inputs["sun_dir"])
    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (200, 0)
    links.new(script_node.outputs["BSDF"], out.inputs["Surface"])
    script_node.update()
    print("Earth shader: earth_surface.osl (Lambertian land, Cox-Munk ocean, cloud shadows, attenuated sunlight).")


def setup_atmosphere_shader():
    """Atmosphere shell material: earth_atmosphere.osl single-scattering march."""
    mat = _fresh_material("Atmo")
    if mat is None:
        return
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    script_node = _osl_node(nodes, "earth_atmosphere.osl")
    if script_node is None:
        return
    _set_shell_geometry(script_node)
    _sun_vector_node(nodes, links, script_node)
    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (200, 0)
    links.new(script_node.outputs["BSDF"], out.inputs["Surface"])
    script_node.update()
    print("Atmosphere shader: earth_atmosphere.osl (Rayleigh, aerosol, ozone).")

def setup_earth_principled_shader():
    """Simple Earth shader: Principled BSDF with the RGB Earth texture as base color."""
    earth = bpy.data.objects.get("Earth")
    if not earth or not earth.data.materials:
        print("[Error] Earth object or material not found.")
        return

    mat = earth.data.materials[0]
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    # Principled BSDF
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    bsdf.inputs["Roughness"].default_value = 0.9
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.5

    # RGB Earth texture
    rgb_path = bpy.path.abspath("//../Textures/earth_color_10K.tif")
    if not os.path.exists(rgb_path):
        print(f"[Error] RGB land texture not found at {rgb_path}")
        return
    rgb_node = _image_node(nodes, links, rgb_path, 'sRGB', latlon_texture_vector(nodes, links), (-400, 0))
    links.new(rgb_node.outputs["Color"], bsdf.inputs["Base Color"])

    output_node = nodes.new("ShaderNodeOutputMaterial")
    output_node.location = (250, 0)
    links.new(bsdf.outputs["BSDF"], output_node.inputs["Surface"])

    print("Earth shader set to Principled BSDF with RGB texture.")

def _mean_linear_luminance(img):
    """Mean linear luminance of a loaded image (sRGB-encoded pixels are linearised)."""
    import numpy as np
    px = np.empty(len(img.pixels), dtype=np.float32)
    img.pixels.foreach_get(px)
    rgb = px.reshape(-1, 4)[:, :3]
    if img.colorspace_settings.name == 'sRGB':
        rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return float((rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)).mean())


def setup_moon_shader():
    """Moon material: moon_surface.osl (Hapke, no roughness) with the LROC colour map
    as local albedo contrast and the DEM as bump, mapped from object-space latitude
    and longitude."""
    mat = _fresh_material("Moon")
    if mat is None:
        return
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    script_node = _osl_node(nodes, "moon_surface.osl")
    if script_node is None:
        return
    uv = latlon_texture_vector(nodes, links, k=1.0)  # the Moon is a sphere: no WGS84 geodetic factor
    textures = bpy.path.abspath("//../Textures")
    color_path = os.path.join(textures, "lroc_color_poles_4k.tif")
    dem_path = os.path.join(textures, "ldem_16_uint.tif")
    if not (os.path.exists(color_path) and os.path.exists(dem_path)):
        print(f"[Error] Moon textures not found under {textures}")
        return
    color_tex = _image_node(nodes, links, color_path, 'sRGB', uv, (-700, 200))
    links.new(color_tex.outputs["Color"], script_node.inputs["color_map"])
    script_node.inputs["color_map_mean"].default_value = _mean_linear_luminance(color_tex.image)

    dem = _load_image(dem_path, 'Non-Color')
    _bump_samples(nodes, links, dem, uv, script_node, km_to_BU(MOON_DEM_MAX_KM), 1.0, (-700, 650))

    _sun_vector_node(nodes, links, script_node)
    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (200, 0)
    links.new(script_node.outputs["BSDF"], out.inputs["Surface"])
    script_node.update()
    print("Moon shader: moon_surface.osl (Hapke, LROC colour, DEM bump).")

def setup_moon_principled_shader():
    """Simple Moon shader: Principled BSDF."""
    moon = bpy.data.objects.get("Moon")
    if not moon or not moon.data.materials:
        print("[Error] Moon object or material not found.")
        return

    mat = moon.data.materials[0]
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    bsdf.inputs["Roughness"].default_value = 0.95
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.5

    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (250, 0)
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])

    print("Moon shader set to Principled BSDF.")

def setup_cloud_shader():
    """Cloud shell material: earth_clouds.osl with the opacity map mapped from
    object-space latitude and longitude."""
    mat = _fresh_material("clouds")
    if mat is None:
        return
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    script_node = _osl_node(nodes, "earth_clouds.osl")
    if script_node is None:
        return
    _set_shell_geometry(script_node)
    uv = latlon_texture_vector(nodes, links)
    cloud_path = bpy.path.abspath("//../Textures/earth_clouds_8K.tif")
    if not os.path.exists(cloud_path):
        print(f"[Error] Cloud texture not found at: {cloud_path}")
        return
    tex = _image_node(nodes, links, cloud_path, 'Non-Color', uv, (-700, 0))
    links.new(tex.outputs["Color"], script_node.inputs["opacity_map"])
    _bump_samples(nodes, links, tex.image, uv, script_node, km_to_BU(1.0), _GEODETIC_K, (-700, -300))
    _sun_vector_node(nodes, links, script_node)
    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (200, 0)
    links.new(script_node.outputs["BSDF"], out.inputs["Surface"])
    script_node.update()
    print("Cloud shader: earth_clouds.osl (two-stream slab, attenuated sunlight).")

def setup_cloud_principled_shader():
    """Simple cloud shader: white Principled BSDF with the cloud map as its coverage."""
    cloud = bpy.data.objects.get("clouds")
    if not cloud or not cloud.data.materials:
        print("[Error] Cloud object or material not found.")
        return

    mat = cloud.data.materials[0]
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    bsdf.inputs["Roughness"].default_value = 0.9
    bsdf.inputs["Metallic"].default_value = 0.0

    cloud_path = bpy.path.abspath("//../Textures/earth_clouds_8K.tif")
    if not os.path.exists(cloud_path):
        print(f"[Error] Cloud texture not found at: {cloud_path}")
        return
    bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    # the map is cloud cover (read as linear opacity, as by earth_clouds.osl): see-through
    # where there's no cloud. Without this the shell is opaque and the Earth renders as a
    # grey cloud-map ball
    tex = _image_node(nodes, links, cloud_path, 'Non-Color', latlon_texture_vector(nodes, links), (-400, 0))
    bw = nodes.new("ShaderNodeRGBToBW")
    bw.location = (-200, -200)
    links.new(tex.outputs["Color"], bw.inputs["Color"])
    links.new(bw.outputs["Val"], bsdf.inputs["Alpha"])

    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (250, 0)
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])

    mat.blend_method = 'BLEND'
    if hasattr(mat, 'shadow_method'):
        mat.shadow_method = 'HASHED'

    print("Cloud shader set to Principled BSDF.")

# =======================
# LEGACY SHADER FUNCTIONS
# =======================

# Old BSDF (BRDF approximation, not very good)
#def setup_albedo_map(enable=True):
#    if not enable:
#        print("Albedo map setup skipped (toggle is False).")
#        return

#    obj = bpy.data.objects.get("Earth")
#    if not obj:
#        print("[Error] Object 'Earth' not found.")
#        return

#    if not obj.data.materials or not obj.data.materials[0].use_nodes:
#        print("[Error] Earth has no node-based material.")
#        return

#    mat = obj.data.materials[0]
#    nodes = mat.node_tree.nodes
#    links = mat.node_tree.links

#    image_path = bpy.path.abspath("//../Textures/albedo.jpg")
#    if not os.path.exists(image_path):
#        print(f"[Error] Albedo image not found at {image_path}")
#        return

#    albedo_image = bpy.data.images.load(image_path)

#    # Albedo texture node 
#    albedo_node = nodes.new("ShaderNodeTexImage")
#    albedo_node.name = "Albedo Map"
#    albedo_node.image = albedo_image
#    albedo_node.image.colorspace_settings.name = 'Non-Color'
#    albedo_node.location = (-1200, 0)

#    # Layer Weight Node for angle incidence
#    lw_node = nodes.new("ShaderNodeLayerWeight")
#    lw_node.location = (-1200, -200)
#    lw_node.inputs["Blend"].default_value = 0.2  # Controls angular sharpness

#    # Color Ramp to shape BRDF reflectance
#    ramp_node = nodes.new("ShaderNodeValToRGB")
#    ramp_node.location = (-1000, -200)
#    cr = ramp_node.color_ramp
#    while len(cr.elements) > 2:
#        cr.elements.remove(cr.elements[0])
#    cr.elements[0].position = 0.0
#    cr.elements[0].color = (0.12, 0.12, 0.12, 1)  # subtle opposition brightening
#    mid = cr.elements.new(0.3)
#    mid.color = (0.35, 0.35, 0.35, 1)
#    cr.elements[1].position = 0.9
#    cr.elements[1].color = (0.75, 0.75, 0.75, 1)

#    # Multiply albedo * BRDF response
#    brdf_mix = nodes.new("ShaderNodeMixRGB")
#    brdf_mix.blend_type = 'MULTIPLY'
#    brdf_mix.inputs['Fac'].default_value = 1.0
#    brdf_mix.label = "Albedo × BRDF"
#    brdf_mix.location = (-800, 0)

#    links.new(albedo_node.outputs['Color'], brdf_mix.inputs[1])
#    links.new(ramp_node.outputs['Color'], brdf_mix.inputs[2])
#    links.new(lw_node.outputs['Facing'], ramp_node.inputs['Fac'])

#    # Combine with base color
#    bsdf_node = next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None)
#    if not bsdf_node:
#        print("[Error] No Principled BSDF node found.")
#        return

#    base_color_input = bsdf_node.inputs['Base Color']
#    original_input_link = base_color_input.links[0] if base_color_input.is_linked else None

#    if original_input_link:
#        final_mix = nodes.new("ShaderNodeMixRGB")
#        final_mix.blend_type = 'MULTIPLY'
#        final_mix.inputs['Fac'].default_value = 1.0
#        final_mix.label = "Base × (Albedo×BRDF)"
#        final_mix.location = (-500, 0)

#        links.new(original_input_link.from_socket, final_mix.inputs[1])
#        links.new(brdf_mix.outputs['Color'], final_mix.inputs[2])
#        links.new(final_mix.outputs['Color'], base_color_input)

#        print("Integrated base color × (albedo × angle-dependent BRDF).")
#        # eventually make a toggle to switch between default (grayscale only), hapke-lite, or full override
#    else:
#        links.new(brdf_mix.outputs['Color'], base_color_input)
#        print("No base color found — albedo × BRDF directly used.")

# ======================
# STAR MATERIALS
# ======================

