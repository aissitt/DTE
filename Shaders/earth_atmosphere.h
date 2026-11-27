// Shared atmosphere model for earth_atmosphere.osl, earth_surface.osl and
// earth_clouds.osl. Lengths are object units of km_per_unit km; the Earth is an
// ellipsoid with semi-axes r_eq, r_eq, r_pol about the object origin (z is the pole).
// Coefficients are per km: Rayleigh scattering beta_r and ozone absorption beta_o3 (in
// a 30 km tent centred at 25 km) at the EPIC bands 680, 551 and 443 nm. Aerosol is set
// by its optical depth at 550 nm (aod_550) over scale height h_m, single-scattering
// albedo aerosol_ssa and Angstrom exponent angstrom; see aerosol_extinction().
// Scene radiometry: a Lambertian surface of albedo A under the Sun renders at
// sun_irradiance * A * cos / pi, so with sun_irradiance = pi emission equals I/F.

#define ATMO_PARAMS \
    float sun_irradiance = 3.14159265, \
    float km_per_unit = 10.0, \
    float r_eq = 637.8137, \
    float r_pol = 635.6752, \
    float cloud_altitude_km = 10.0, \
    color beta_r = color(5.802e-3, 13.558e-3, 33.1e-3), \
    float h_r = 8.0, \
    float aod_550 = 0.12, \
    float aerosol_ssa = 0.92, \
    float angstrom = 1.2, \
    float h_m = 1.2, \
    float g_m = 0.7, \
    color beta_o3 = color(0.650e-3, 1.881e-3, 0.085e-3), \
    float ms_gain = 1.0

// Aerosol extinction per km at the ground in the three bands.
color aerosol_extinction(float aod_550, float h_m, float angstrom)
{
    return (aod_550 / h_m) * color(pow(680.0 / 550.0, -angstrom),
                                   pow(551.0 / 550.0, -angstrom),
                                   pow(443.0 / 550.0, -angstrom));
}

float chapman_h(float X, float h, float mu)
{
    float c = sqrt(X + h);
    if (mu >= 0.0)
        return c / (c * mu + 1.0) * exp(-h);
    float x0 = sqrt(1.0 - mu * mu) * (X + h);
    float c0 = sqrt(x0);
    return 2.0 * c0 * exp(X - x0) - c / (1.0 - c * mu) * exp(-h);
}

float ground_radius(vector p, float r_eq, float r_pol)
{
    vector u = normalize(p);
    return 1.0 / sqrt((u[0] * u[0] + u[1] * u[1]) / (r_eq * r_eq) + u[2] * u[2] / (r_pol * r_pol));
}

// Ray-ellipsoid roots (semi-axes a, a, b). Returns 0 when the ray misses.
int ellipsoid_roots(point o, vector d, float a, float b, output float t0, output float t1)
{
    float k = a / b;
    vector os = vector(o[0], o[1], o[2] * k);
    vector ds = vector(d[0], d[1], d[2] * k);
    float qa = dot(ds, ds);
    float qb = dot(os, ds);
    float qc = dot(os, os) - a * a;
    float disc = qb * qb - qa * qc;
    t0 = 0.0;
    t1 = 0.0;
    if (disc < 0.0)
        return 0;
    float sq = sqrt(disc);
    t0 = (-qb - sq) / qa;
    t1 = (-qb + sq) / qa;
    return 1;
}

// Optical depth from p toward the Sun (Ls, object space) to space, with blocked=1
// when the Earth is in the way.
color sun_depth(point p, vector Ls, float r_eq, float r_pol, float kpu,
                color beta_r, float h_r, color bm_ext, float h_m,
                color beta_o3, output int blocked)
{
    float r = length(p);
    float rg = ground_radius(p, r_eq, r_pol);
    float mu = dot(p, Ls) / r;
    blocked = 0;
    if (mu < 0.0 && r * r * (1.0 - mu * mu) < rg * rg)
        blocked = 1;
    float h_km = max((r - rg) * kpu, 0.0);
    float rg_km = rg * kpu;
    float od_r = h_r * chapman_h(rg_km / h_r, h_km / h_r, mu);
    float od_m = h_m * chapman_h(rg_km / h_m, h_km / h_m, mu);
    float s = (rg_km / (rg_km + 25.0)) * sqrt(max(1.0 - mu * mu, 0.0));
    float am_o3 = 1.0 / sqrt(max(1.0 - s * s, 0.02));
    float o3_above = clamp((40.0 - h_km) / 30.0, 0.0, 1.0);
    return beta_r * od_r + bm_ext * od_m + beta_o3 * (15.0 * am_o3 * o3_above);
}

float phase_rayleigh(float c)
{
    return 3.0 / (16.0 * M_PI) * (1.0 + c * c);
}

float phase_cs(float c, float g)
{
    float gg = g * g;
    return 3.0 / (8.0 * M_PI) * (1.0 - gg) * (1.0 + c * c)
         / ((2.0 + gg) * pow(1.0 + gg - 2.0 * g * c, 1.5));
}

// Single scattering along o + d t for t in [t_a, t_b], marched with steps refined
// around t_c (closest approach to the centre). Accumulates into ins and tau.
void march_segment(point o, vector d, float t_a, float t_b, float t_c, int steps, vector Ls,
                   float r_eq, float r_pol, float kpu,
                   color beta_r, float h_r, color bm_sca, color bm_ext, float h_m, float g_m,
                   color beta_o3, output color ins, output color tau)
{
    ins = color(0.0);
    tau = color(0.0);
    if (t_b <= t_a)
        return;
    float tc = clamp(t_c, t_a, t_b);
    float cos_th = dot(d, Ls);
    float p_r = phase_rayleigh(cos_th);
    float p_m = phase_cs(cos_th, g_m);
    int half_steps = max(steps / 2, 2);
    for (int side = 0; side < 2; side++) {
        float seg = side == 0 ? (tc - t_a) : (t_b - tc);
        if (seg <= 0.0)
            continue;
        for (int i = 0; i < half_steps; i++) {
            float u0 = float(i) / float(half_steps);
            float u1 = float(i + 1) / float(half_steps);
            float a0, a1;
            if (side == 0) {
                a0 = tc - seg * (1.0 - u0) * (1.0 - u0);
                a1 = tc - seg * (1.0 - u1) * (1.0 - u1);
            } else {
                a0 = tc + seg * u0 * u0;
                a1 = tc + seg * u1 * u1;
            }
            float ds_km = (a1 - a0) * kpu;
            point x = o + d * (0.5 * (a0 + a1));
            float rg = ground_radius(x, r_eq, r_pol);
            float h_km = max((length(x) - rg) * kpu, 0.0);
            float rho_r = exp(-h_km / h_r);
            float rho_m = exp(-h_km / h_m);
            float rho_o = max(0.0, 1.0 - fabs(h_km - 25.0) / 15.0);
            color dtau = (beta_r * rho_r + bm_ext * rho_m + beta_o3 * rho_o) * ds_km;
            int blocked;
            color tau_s = sun_depth(x, Ls, r_eq, r_pol, kpu, beta_r, h_r, bm_ext, h_m, beta_o3, blocked);
            if (!blocked)
                ins += (beta_r * rho_r * p_r + bm_sca * rho_m * p_m)
                     * exp(-(tau + 0.5 * dtau)) * exp(-tau_s) * ds_km;
            tau += dtau;
        }
    }
}

// Cloud reflectance at overhead Sun from the cloud map value: the map less
// cover_floor (rescaled to [0, 1]), raised to cover_gamma, times cloud_gain, capped at
// r_max. Shared by the cloud layer and the cloud shadows on the surface.
#define CLOUD_PARAMS \
    float cloud_gain = 1.4, \
    float cover_floor = 0.0, \
    float cover_gamma = 1.15, \
    float r_max = 0.92

float cloud_r0(float cover, float cover_floor, float cover_gamma, float cloud_gain, float r_max)
{
    float c = pow(max(cover - cover_floor, 0.0) / max(1.0 - cover_floor, 1e-3), cover_gamma);
    return clamp(c * cloud_gain, 0.0, r_max);
}

// Two-stream conservative slab reflectance for cosine mu given r0 at overhead Sun
// (scaled optical depth (1 - g) tau = 2 r0 / (1 - r0)).
float cloud_reflectance(float r0, float mu)
{
    if (r0 <= 1e-4)
        return 0.0;
    float st = 2.0 * r0 / (1.0 - r0);
    return st / (st + 2.0 * sqrt(max(mu, 0.02)));
}

