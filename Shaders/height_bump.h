// Bump normal from a height map, without derivatives.
//
// Blender's Bump node builds its offset height samples from OSL derivatives, and OSL on
// OptiX loses those through transform() (Dx of an object-space position reads 0 there,
// the correct pixel footprint on the CPU). Its slope then comes out wrong by a factor
// that grows as the pixel footprint shrinks: in low-orbit views the normals tilted
// 80-90 deg where the topography's real slopes are under a degree, so the ground got
// almost no direct sunlight. The SVM shading system and CPU OSL were right.
//
// Here the material samples the equirectangular height map one texel east and west
// (bump_e, bump_w) and one texel north and south (bump_n, bump_s), and the slopes are
// central differences over the true lengths of those steps on the body. bump_du is the
// u span between the east and west samples. The texture lookups clamp v to the first
// and last texel rows, so near a pole the north or south sample stops at the pole row
// instead of wrapping to the opposite pole; bump_dv is the v span actually sampled and
// bump_v the clamped v of the shading point. u, v
// follow latlon_texture_vector: u = atan2(y, x) / 2pi + 1/2, v = atan2(k z, rho) / pi
// + 1/2 (k = 1 for planetocentric latitude, (a/b)^2 for geodetic latitude on the
// ellipsoid). bump_height is the height of map value 1 in scene units; 0 turns the
// bump off.
#define BUMP_PARAMS \
    float bump_e = 0.0, \
    float bump_w = 0.0, \
    float bump_n = 0.0, \
    float bump_s = 0.0, \
    float bump_height = 0.0, \
    float bump_du = 0.0, \
    float bump_dv = 0.0, \
    float bump_v = 0.5, \
    float bump_k = 1.0

// p: object-space shading point; n: its unbumped object-space normal (unit). Returns
// the bumped object-space normal (unit). On the polar axis itself, n is returned
// unchanged.
normal height_bump(point p, normal n, float h_e, float h_w, float h_n, float h_s,
                   float height_bu, float du, float dv, float v_c, float k)
{
    float rho = hypot(p[0], p[1]);
    if (height_bu == 0.0 || du <= 0.0 || dv <= 0.0 || rho < 1e-6 * length(p))
        return n;
    vector east = vector(-p[1], p[0], 0.0) / rho;
    vector north = normalize(cross(n, east));
    float lat_p = atan2(k * p[2], rho);
    float lat_c = M_PI * (v_c - 0.5);
    float rho_c = rho * cos(lat_c) / cos(lat_p);
    float east_len = 2.0 * M_PI * du * rho_c;
    float drho = (p[0] * north[0] + p[1] * north[1]) / rho;
    float dlat_ds = k * (north[2] * rho - p[2] * drho) / (rho * rho + k * k * p[2] * p[2]);
    float north_len = M_PI * dv / dlat_ds;
    float s_e = (h_e - h_w) * height_bu / east_len;
    float s_n = (h_n - h_s) * height_bu / north_len;
    return normalize(n - s_e * east - s_n * north);
}
