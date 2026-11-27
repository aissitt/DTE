# Star-Field Attitude Validation

## Purpose

We validate the camera model and the full coordinate-frame chain end to end by
recovering camera attitude from a rendered star field and comparing it against the
known ground-truth orientation. Stars are a good check here because they sit outside
the scene and their directions are known exactly from a catalog. So if the rendered
stars land where the catalog says they should, to the point that we can solve
attitude from the image alone and recover the truth, then the
catalog -> world -> camera extrinsics -> intrinsics -> pixel chain is correct.

## Setup

Stars are taken from the Hipparcos catalog, filtered to roughly magnitude 7 (a few
hundred stars per frame). Each star's direction is a unit vector in the J2000
equatorial (ECI) world frame:

```
r_i = [ cos(δ_i) cos(α_i),  cos(δ_i) sin(α_i),  sin(δ_i) ]
```

with right ascension `α` and declination `δ`. We render a star-only scene at a set
of known attitudes `R_gt` (world -> camera). Each attitude is set by a boresight, the
direction the camera's optical axis points on the sky given in the same right
ascension and declination used for the stars, plus a roll angle about that axis;
these are the RA, Dec, and roll listed for each frame. For every frame we export the
rendered image, the camera intrinsics `K`, the ground-truth pose, and the truth
catalog (per star: id, `α`, `δ`, and `r_i`).

Note on the star PSF: the soft Gaussian star profile used here comes from a
compositor blur applied by the validation renderer, which renders a star-only black
scene. The production pipeline does not apply that blur (it would soften the whole
frame, Earth and RSO included), so dataset stars share the same per-star brightness
(`stars.emission_at_ref`) but render as sharper points sized by the dome prototype
(`stars.psf_target_px`).

Note on the dome radius: set `stars.radius_km` so the dome sits inside the camera clip
range (`camera.clip_end_km`) and beyond the scene geometry (Earth is roughly at the
orbit radius from the RSO). Outside the clip range the dome is culled and no stars
render at all.

## Method (per frame)

1. **Detect.** Find stars as local maxima above a fixed floor and compute
   sub-pixel centers by fitting a 2D Gaussian to each star. We render each star with
   a small Gaussian spread (a few pixels wide), so fitting a Gaussian fits the exact
   shape the star has in the image, which is the most precise way to locate its
   center. Only well-isolated stars (no close neighbor) are carried into the attitude
   solve and the identification, so crowded-field centroid bias does not enter the
   result.

2. **Back-project.** Map each centroid `(u, v)` to a unit line-of-sight in the
   camera frame using the pinhole model:
   ```
   b = normalize( [ (u - c_x)/f_x ,  (v - c_y)/f_y ,  1 ] )
   ```

3. **Identify.** Associate detections with catalog stars two independent ways:
   - *Known-correspondence:* project the catalog through `R_gt` and match by nearest
     pixel. This isolates the rendering and the frame chain.
   - *Lost-in-space:* match on inter-star angular distances `cos(θ_ij) = r_i · r_j`,
     which are rotation-invariant, voted against a catalog pair database and
     confirmed by RANSAC consensus. This uses no ground truth and is the realistic
     star-tracker case.

4. **Solve attitude (Wahba's problem).** Given matched pairs (`b_i` in the camera
   frame, `r_i` in the world frame), find the rotation minimizing
   ```
   J(R) = 1/2 · Σ_i w_i · || b_i - R r_i ||² .
   ```
   We use the SVD (Markley) method as the primary estimator: form the attitude
   profile matrix `B = Σ_i w_i · b_i r_iᵀ`, take its SVD `B = U Σ Vᵀ`, and
   ```
   R = U · diag(1, 1, det(U)·det(V)) · Vᵀ ,
   ```
   where the determinant term enforces a proper rotation. TRIAD (two-vector) is
   reported as an independent sanity baseline.

5. **Compare.** The attitude error is the rotation angle of the residual
   `R_err = R_est R_gtᵀ`, evaluated with the numerically stable form
   ```
   φ = atan2( || antisymmetric part of R_err || ,  tr(R_err) - 1 ) ,
   ```
   reported in arcseconds, together with the per-star angular residuals
   (angle between `R_est r_i` and `b_i`) and the number of stars matched. We also
   split the error into its **pointing** (cross-boresight) and **roll**
   (about-boresight) components, since roll is the intrinsically weaker axis of a
   star tracker (small lever arm about the optical axis).

## Pass criterion

A correct chain closes to the centroiding noise floor: per-star residuals on the
order of 10-20 arcsec and attitude error well under one arcminute, with detections
landing within about one pixel of the projected catalog. A correct frame gives a
near-zero, unstructured residual; a frame or convention error instead appears as a
large or systematically structured offset.

## Results (representative)

Validated over 100 known attitudes that sample the whole sky (a Fibonacci
distribution of boresights) with roll swept across frames:

- Known-correspondence attitude error: median 0.9", 90th percentile 2.1", max 3.2"
  (pointing is sub-arcsecond; roll is the larger component, as expected).
- Per-star residual RMS: about 10" (~0.04 px), the sub-pixel centroiding floor;
  this averages down over the matched stars into the sub-arcsecond pointing solution.
- Detections within 1 px of the projected catalog: ~100%; median offset ~0.002 px.
- Lost-in-space (no ground truth) recovers the same attitude independently
  (a few arcsec); TRIAD agrees as a noisier two-vector baseline.

Verdict: PASS. The closure is centroid-noise limited and orders of magnitude
below any tolerance relevant to downstream reconstruction or pose estimation.

## Reading the metrics

Several of the per-frame counts and errors are reported side by side, and they are
meant to differ:

- **Stars detected vs. catalog-in-FOV vs. matched.** "Catalog in FOV" is how many
  cataloged stars fall inside the frame; "detected" is how many we actually find in
  the image, which is slightly fewer because the faintest fall below the detection
  floor; and "matched" is the subset we pair to a cataloged star and keep for the
  solve. Matched is smaller again because we use only well-isolated stars, so a
  blended pair can never bias the result.

- **SVD vs. TRIAD.** Both estimate the same attitude. SVD uses every matched star and
  is statistically optimal; TRIAD uses only two vectors and is included as an
  independent sanity check, so its larger error is expected and just reflects how much
  a two-star solution gives up relative to the full one.

- **Lost-in-space vs. known-correspondence.** The known-correspondence error pairs
  detections with catalog stars using the ground-truth pose; lost-in-space identifies
  the field from the image alone, with no prior knowledge of where the camera was
  pointed. They agree to a few arcsec, which is the point we care about.

- **Pointing vs. roll.** Roll, the rotation about the optical axis, is the weaker axis
  of any star tracker because the lever arm about the boresight is small, so it is
  normally the larger of the two components.
