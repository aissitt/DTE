# DTE: Digital Twin Environment

DTE (Digital Twin Environment) is a Blender pipeline for rendering a chaser camera (and optional fixed/RSO-mounted cameras) observing a resident space object (RSO) in orbit around a physically-lit Earth. It runs headless on a cluster and produces RGB, depth, per-component masks, camera/object pose transforms in several conventions, and COCO/YOLO annotations. The intended use is generating labeled, pose-accurate datasets for satellite inspection tasks: detection/segmentation, 6DoF pose estimation, and 3D reconstruction (NeRF / 3D Gaussian Splatting). Built against Blender 4.3.

![Chaser-camera renders from the curated dataset: Sentinel-6 and ICESat-2 on natural-motion circumnavigations, Jason-1 tumbling, and Sentinel-6 against the limb](figures/renders.jpg)

![Jason-1 tumbling at 30 degrees per minute, every twelfth chaser frame of one pass over the dayside](figures/tumble.jpg)

## Contents

- [Quick start](#quick-start)
- [Checking a config before rendering](#checking-a-config-before-rendering)
- [Blender add-on](#blender-add-on)
- [Description](#description)
- [Installation](#installation)
- [LVLH / World / ECI Diagnostics](#lvlh--world--eci-diagnostics)
- [HIL-MI Cameras](#hil-mi-cameras-fixed-lvlh-offsets)
- [Dual-Camera Mode](#dual-camera-mode-chaser--rso-mounted)
- [Turntable Mode](#turntable-mode-object-centric-gt-pose)
- [SDA / Ephemeris-CSV Mode](#sda--ephemeris-csv-mode-space-domain-awareness)
- [Pointing Error](#pointing-error-imperfect-target-tracking)
- [Labeling and Dataset Exports](#labeling-and-dataset-exports-rgb-masks-coco-yolo)
- [Star-Field Attitude Validation](#star-field-attitude-validation)
- [Tests](#tests)
- [SLURM / HPC Usage](#slurm--hpc-usage)
- [Benchmark](benchmark/README.md) and the [curated dataset](https://huggingface.co/datasets/aissitt/dte-curated-v1)
- [Requirements](#requirements)
- [Folder Structure](#folder-structure)
- [Citation](#citation)
- [License](#license)

## Quick start

From a fresh clone on Linux, with Blender 4.3 or newer on the path. Windows paths appear in the [Installation](#installation) section; every command below has a Windows equivalent there.

1. Clone the repository and enter it:

   ```sh
   git clone https://github.com/aissitt/DTE
   cd DTE
   ```

2. Install the Python packages the pipeline needs into Blender's bundled Python:

   ```sh
   python3 install_blender_packages.py -p "$(which blender)"
   ```

3. Download the Skyfield ephemeris into `Skyfield/`:

   ```sh
   blender -b -P Scene/download_ephemeris.py
   ```

4. Run the tests, which need no rendering and take a few minutes:

   ```sh
   python3 Scene/tests/test_lvlh_frame.py
   blender -b Scene/programmatic_setup.blend --python-exit-code 1 -P Scene/tests/test_camera_transforms.py -- --total-frames 10
   blender -b --python-exit-code 1 -P Scene/tests/test_pointing_error.py
   ```

   `--python-exit-code 1` matters: without it Blender exits 0 even when the test raises. On a SLURM cluster, `sbatch SLURM/run_tests.sbatch` runs all three on a GPU node.

5. Render two frames with the shipped configuration:

   ```sh
   blender -b Scene/programmatic_setup.blend --python-exit-code 1 -P Scene/run.py -- \
     --project_root "$PWD" --output_path /path/to/output \
     --frame_chunk_start 0 --frame_chunk_end 2 \
     --save_frames --export_chaser_transforms --export_object_transforms \
     --export_transforms_frames camera,world,lvlh,body --run
   ```

   Cycles compiles its OptiX kernels the first time it renders on a given GPU model, which takes 25 to 35 minutes before the first frame appears and is then cached. `SLURM/run_smoke.sbatch` does the same two frames plus a two-frame ephemeris run as a batch job.

The run writes a scenario folder under `--output_path` named for the target, orbit and attitude, for example `Jason-1_LEO_NMC_dx64.80_lvlhfixed_ecl_brdf`. Inside it, `chaser_images/` holds the RGB frames, `chaser_depth/` the depth maps, `chaser_masks/` the per-component masks and `chaser_annotations/` the COCO and YOLO labels; the fixed rig writes the same set under `hilmi_<slug>_images` and its siblings, one group per camera. The camera and object poses are the `transforms_*.json` and `object_transforms_*.json` files at the top of the scenario folder, and each one carries a `convention` block saying which frame, direction and camera axes it uses. `run_metadata.json` records the configuration the run used.

What to change first: `configs/orbit_config.json` sets the target, the orbit and the inspection pattern, `configs/render_config.json` sets the frame rate, resolution, output path and which cameras render, and `config.json` names which sub-configs are in use. Sub-configs are merged over the repo defaults, so a config passed with `--config` only needs the keys it changes. Nested blocks merge key by key, so an overlay with `"camera": {"lens_mm": 85}` changes the lens and keeps the shipped resolution and clip distances; lists replace.

## Checking a config before rendering

The `dte` command reads the same configs as the pipeline and runs in plain Python 3.10 or newer, without Blender. Install it from the repo root, in any environment with pip:

```sh
pip install -e .
```

```sh
dte init inspection runs/jason_tumble
dte check runs/jason_tumble/config.json
dte preview runs/jason_tumble/config.json --plot runs/jason_tumble/preview.png
dte scene runs/jason_tumble/config.json -o runs/jason_tumble/scene.blend --frames 50
dte still runs/jason_tumble/config.json --frame 120 --scale 0.25
dte render runs/jason_tumble/config.json --dry-run
dte sbatch runs/jason_tumble/config.json --partition gpu --time 12:00:00 -o runs/jason_tumble/render.sbatch
dte doctor
```

`check` merges the repo config, the overlay and any `--set key=value` overrides exactly as `Scene/config_loader.py` does, validates the result against the schema in `dte/schema.py`, and reports what would make a run wrong without failing it: misspelled keys, `rso_cam_fixed` overriding the attitude mode, a tumble with zero rates, the physics-grounded shaders falling back to the CPU, missing segmented models or label maps, a far clip short of the Earth's limb, an orbit radius given as an altitude, and a chaser or monitoring camera too close for the RSO to fit in the frame. `--show` prints every merged value with the file it came from.

`preview` prints the frame count, the frames lost to umbra, the number of images, the chaser's range and the target's size in pixels, and the output folder, using the pipeline's own orbit, eclipse and naming functions; `--plot` draws the trajectory in LVLH. `render` and `sbatch` refuse a config with errors unless given `--force`. `dte schema` prints the JSON Schema, with units, groups, defaults and show-if conditions. `dte form -o builder.html` writes a single-file page built from that schema and this checkout's models and presets: edit a run in a browser, see the chaser trajectory, frame count and framing checks update as you type, and copy the overlay, which holds only the keys you changed.

`scene` builds the run's scene in headless Blender, keyframes the first `--frames` frames (all of them by default) without rendering anything, and saves it as a `.blend` with absolute paths, so it opens from any folder. `still` renders one chaser frame at a fraction of the configured resolution into `dte_still/` next to the config (emptied first), with labels, depth and exports off and the monitoring cameras off unless `--monitoring` is given. Both write their own copy of the merged config, so the run config itself is never changed; they cover the COPLANAR, VBAR, NMC and CORKSCREW patterns.

### Blender add-on

The add-on puts the same checks, numbers and launch commands in a sidebar tab in Blender. It drives the checkout it was generated from, so set it up on the machine that runs Blender:

1. Install Blender 4.3 or newer and the pipeline's packages into its Python with `install_blender_packages.py` (quick start step 2; the Windows form is under [Installation](#installation)). The default package set includes `jsonschema`, which the Check button uses.
2. Have the models, textures and the Skyfield ephemeris in place (quick start steps 1 and 3). Build scene, Render still and Render run start a background Blender on this checkout and need them.
3. Generate the add-on from the repository root. The file records the checkout's absolute path. Any Python 3.10 or newer with the `dte` requirements works; Blender's own Python already has them and leaves the system Python untouched:

   ```sh
   <blender folder>/4.3/python/bin/python3.11 -m dte addon -o dte_blender_addon.py
   ```

   ```powershell
   & "C:\Program Files\Blender Foundation\Blender 4.3\4.3\python\bin\python.exe" -m dte addon -o dte_blender_addon.py
   ```

   With `dte` installed through `pip install -e .`, `dte addon -o dte_blender_addon.py` does the same. The generated file is gitignored.
4. In Blender, open Edit > Preferences > Add-ons, choose Install from Disk from the menu at the top right, pick `dte_blender_addon.py` and tick it. The add-on's preferences show the repository path it recorded; change it there to point the panel at another checkout without regenerating the file.
5. In the 3D Viewport, press N and open the DTE tab.

The DTE tab holds one sub-panel per schema group (target, orbit, attitude, camera, monitoring cameras and so on), with the schema's titles, units, ranges and choices, the advanced keys behind a toggle and the keys that do not apply to the current pattern hidden. Open loads an overlay over the repo config; Save writes the loaded file plus the keys changed in the panel, and when the overlay names sub-config files that set those keys again, it folds them into the one file so the edits apply. Check and Numbers give the same results as `dte check` and `dte preview`, including unsaved edits. Under Preview and launch, Build scene runs `dte scene` in a background Blender and appends the result to the open file as a scene named "DTE preview" (a rebuild replaces it), Render still runs `dte still` and shows the frame in any open Image Editor, Render run starts the full render as a background process with its log next to the config, and Write sbatch writes the same command as an sbatch file. The panel stays responsive while these run, and each job shows its state, last log line and a stop button.

## Description

The scene holds the RSO at the origin and moves everything else (chaser camera, Earth, Moon, Sun directions) around it in ECI coordinates, so renders stay numerically clean for a small object against kilometre-scale world geometry. The Earth is a WGS84 ellipsoid with three OSL shaders (Cycles): a single-scattering atmosphere (Rayleigh, aerosol, ozone) on a shell 100 km up, a two-stream cloud layer 10 km up, and a surface with Lambertian land and Cox-Munk ocean glint, all lit by sunlight attenuated along its path through the atmosphere. The Moon uses a Hapke shader. Sun, Earth and Moon positions come from Skyfield ephemerides. On top of the rendering it computes viewpoint scores and optional coverage analysis, and exports everything a downstream reconstruction or pose-estimation pipeline needs.

![Pipeline: configuration, the Blender orchestration and shaders, and the rendered products](figures/pipeline.png)

The Earth shaders are checked against DSCOVR/EPIC natural-color images of the full disk at matching times (`Validation/`, see [Star-Field Attitude Validation](#star-field-attitude-validation) for the tooling):

![DSCOVR/EPIC images and DTE renders of the Earth at the same six times](figures/epic_validation.jpg)

A pass over the dayside in low orbit, from sunrise over the ocean to land under a high Sun:

![The Earth from low orbit: sunrise at the horizon, sun glint on the ocean, then clouds and land](figures/leo_pass.gif)

The same shaders from far range and from low orbit, and the Moon:

![The Earth at half and crescent phase, the Moon at half phase, and three low-orbit views: oblique ground under a high Sun, the day horizon, and the horizon with the Sun low behind it](figures/earth_moon.jpg)

Every scenario can be rendered in two regimes: physics-grounded (measured spacecraft materials, the OSL Earth and Moon) and heuristic (no specular spacecraft reflectance, Principled BSDF Earth with no atmosphere). The curated dataset holds both under identical geometry:

![The same chaser frames in the physics-grounded regime (top) and the heuristic regime (bottom): Sentinel-6, Jason-1, ICESat, Clementine and ICESat-2](figures/regimes.jpg)

### Scale and Measurements

The project uses a scene unit defined in code: 1 Blender Unit (BU) = 10,000 metres (SCENE_UNIT_IN_METERS = 10000). In other words, 1 BU = 10 km. The import and animation code converts real-world metres into BU automatically; the examples below show both real-world values and their BU equivalents.

Key examples:

- Earth diameter: 12,756 km -> 1,275.6 BU
- Atmosphere thickness (approx): 100 km -> 10 BU; total diameter with atmosphere approx 12,856 km -> 1,285.6 BU

Satellite dimensions are loaded from `CAD/Sat_Dimensions.json` by `Scene/import_objects.py`:
- Extended dimensions are taken from `AxisMap` (preferred) or from `X_cm/Y_cm/Z_cm`, then fall back to `Depth_cm/Length_cm/Height_cm`, then legacy `Width_cm/Height_cm/Depth_cm`.
- Stowed dimensions are taken from `AxisMapStowed` or `Stowed_X_cm/Stowed_Y_cm/Stowed_Z_cm` (legacy stowed keys supported).
- If stowed dimensions are missing for a satellite, the stowed size falls back to the extended size.

Optional per-satellite keys (all are *opt-in*; omit them for the default behavior):
- `BodyRotationDeg`: 3-element `[rx, ry, rz]` in degrees, applied as an XYZ-Euler rotation after scaling. Use this to correct GLBs whose native axes do not match the LVLH convention (V-bar = X, H-bar = Y, nadir = Z). The rotation is baked into the mesh data so it survives the per-frame LVLH attitude code that overwrites the parent's quaternion.
- `SkipScaling`: if `true`, the per-axis scaling step is bypassed and the satellite renders at its GLB-native size. Used when the GLB is already authored at real-world metric scale.
- `CadModel` (alias `cad_model`): optional path override naming a specific CAD file under `CAD/raw/`; useful when a satellite has multiple variant GLBs and the canonical one isn't `CAD/raw/<RSO_name>.glb`.

Notes:
- Satellites are intentionally tiny in BU because the scene encodes kilometre-scale world geometry in whole BU units while satellites are sized by fractional BU values (the import/scaling code handles conversions transparently).

Orbit classification thresholds and examples (from `Scene/utils.py`):
- The code classifies orbit types by orbital radius (distance from Earth's centre):
  - LEO: orbit_radius_km < 6371 + 2000 (i.e., under ~8,371 km)
  - MEO: 8,371 km <= orbit_radius_km < 6371 + 35,786 (i.e., under ~42,157 km)
  - GEO: orbit_radius_km >= 42,157 km

Example orbital radii and their BU conversions:
- LEO example (default used in code): 6,371 + 718 approx 7,089 km -> 708.9 BU
- MEO example (GPS-like): 6,371 + 20,200 approx 26,571 km -> 2,657.1 BU
- GEO example (geostationary): 6,371 + 35,786 = 42,157 km -> 4,215.7 BU

Adjustable inspection offset (`delta_x`):
- `delta_x` is specified in meters in `configs/orbit_config.json` (64.8 m, sized for Jason-1; 20 m when absent) and scales the inspection trajectory. The chaser comes within delta_x / 4 of the RSO on NMC and about 0.21 delta_x on V-bar, so delta_x should be about four times the range at which the RSO fills the frame. In BU: delta_x / SCENE_UNIT_IN_METERS.
- `delta_x` is used by the orbit generators and appears in plot/filename templates (see `plot_templates` in `configs/render_config.json`). Typical values are tens to hundreds of meters (tune depending on the RSO size and desired framing).

### Satellite Import and Geometry Conditioning

`Scene/import_objects.py` runs the following passes after importing the GLB/FBX, in order:

1. **Stray-cube removal.** Some GLBs ship with a default Blender unit cube alongside the actual mesh (the per-axis bbox below would otherwise be dominated by the cube and the satellite would get scaled to invisibility). Any imported mesh whose name starts with `cube` is silently dropped before scaling.
2. **Centering and body rotation, baked into mesh data.** A single global bounding box is computed in world space across *all* component meshes of the imported satellite. The transform `R_body · T(-global_center)` is then applied to each component mesh's vertex data, expressed in that mesh's local frame, so that:
   - the satellite's geometric center coincides with the parent empty (which the chaser camera tracks), and
   - each component's *relative* position within the satellite is preserved.
   The transform is committed to mesh data rather than Object transforms because the per-frame LVLH attitude code overwrites the parent's quaternion every frame; any rotation set on `obj.location` / `obj.rotation_euler` would be wiped. `obj.location` is left untouched.
3. **Per-axis or uniform scaling** according to `satellite_scale_mode` in `render_config.json` (see [configs/render_config.json](#configsrender_configjson)), respecting any per-satellite `SkipScaling` flag from `Sat_Dimensions.json`.

The console log line `[import_objects] Baked centering[ + rotation <BodyRotationDeg> deg] into mesh data for '<RSO>'` confirms the conditioning step ran.

## Installation

1. **Clone the repository:**

   ```sh
   git clone https://github.com/aissitt/DTE
   cd DTE
   ```

2. **Install Blender 4.3 or newer:** Follow the [official Blender installation guide](https://www.blender.org/download/). set folder's name and hierarchy as described in [Folder Structure](#folder-structure) section.

3. **Install required Python packages into Blender's Python**

   The project requires packages such as numpy, matplotlib, scikit-learn, skyfield, pandas and opencv-python to run inside Blender. Install them into Blender's bundled Python (recommended) using either the provided installer script or pip directly. Running `install_blender_packages.py` with no `-k` installs the full default set (which includes `opencv-python` and `pandas`, both required by the SDA / Ephemeris-CSV mode).

   - Using the repository installer (recommended):

     ```powershell
     python .\install_blender_packages.py -p "C:\Program Files\Blender Foundation\Blender 4.3\blender.exe" -k numpy matplotlib scikit-learn skyfield pandas opencv-python imageio imageio-ffmpeg pycocotools
     ```

   - Directly using Blender's bundled python + pip (example shows forcing binary wheels and installing into Blender's Python prefix):

     ```powershell
     & "C:\Program Files\Blender Foundation\Blender 4.3\4.3\python\bin\python.exe" -m pip install --upgrade --force-reinstall --no-cache-dir --only-binary=:all: --prefix "C:\Program Files\Blender Foundation\Blender 4.3\4.3\python" numpy matplotlib scikit-learn skyfield pandas opencv-python imageio imageio-ffmpeg pycocotools
     ```

   The SDA / Ephemeris-CSV mode additionally provisions its Gaia star catalog at run time via the ESA TAP service using the system `curl` binary (most Linux/macOS boxes have it; on Windows it ships with recent Windows 10/11). No manual catalog files are needed - see "SDA / Ephemeris-CSV mode" below.

4. **Download ephemeris data (Skyfield)**

   After packages are installed in the target Python, download the ephemeris file used by the simulations. You can run the downloader under Blender or under the bundled python.

   - Run under Blender (will invoke Blender's bundled Python and download into `Skyfield/`):

     ```powershell
     & "C:\Program Files\Blender Foundation\Blender 4.3\blender.exe" -b -P "C:\ResearchEnvs\DTE\Scene\download_ephemeris.py" -- --python "C:\Program Files\Blender Foundation\Blender 4.3\blender.exe"
     ```

   - Or run the downloader directly with the bundled python executable:

     ```powershell
     & "C:\Program Files\Blender Foundation\Blender 4.3\4.3\python\bin\python.exe" "C:\ResearchEnvs\DTE\Scene\download_ephemeris.py"
     ```

5. **Run the scene (interactive or headless)**

   You can run the scene and the animation either inside Blender (interactive) or in headless mode (recommended for batch runs and automation).

  - Interactive (open Blender GUI)

    1. Open `Scene/programmatic_setup.blend` in Blender.
    2. From the Blender Text Editor you can run `Scene/run.py` (Run Script). Note: when launched from the GUI the script will show the merged config but will not automatically perform the setup+animation because GUI-invoked runs do not receive CLI flags like `--run`.
      - To perform the full automated setup+animation, prefer the headless invocation below (recommended).
      - As an alternative inside the GUI you can invoke the functions manually from Blender's Python Console by adjusting the config.json and running `scene_setup.py` then `animation_and_lighting.py` -- this is intended for interactive debugging rather than automation.

   - Headless (background) -- good for automated runs or on remote machines:
     ```powershell
     & "C:\Program Files\Blender Foundation\Blender 4.3\blender.exe" -b "C:\ResearchEnvs\DTE\Scene\programmatic_setup.blend" -P "C:\ResearchEnvs\DTE\Scene\run.py" -- --project_root "C:\ResearchEnvs\DTE" --run
     ```

   Notes:
   - The `--project_root` argument points the runner at the repository root (where `config.json` lives).
   - When run inside Blender, `bpy` is available and the script will perform both scene setup and animation.

  Frame of reference & dynamics

  - The simulation keeps the resident space object (RSO) fixed at the scene origin each frame. The code sets the RSO location to (0,0,0) and keyframes it, then computes other objects (chaser, Earth, Moon, Sun vectors) in Earth-centered inertial (ECI) coordinates and subtracts the RSO ECI position so those objects are placed relative to the RSO.
  - Implementation notes: see `Scene/animation_core.py` (RSO kept at origin, chaser_scene = to_scene_units_km(chaser_eci_km - eci_km), earth_scene = to_scene_units_km(-rso_eci_km)) and unit conversion helpers in `Scene/utils.py` (SCENE_UNIT_IN_METERS, to_scene_units_km).
  - Why: keeping the RSO at origin preserves numeric and visual quality for small objects (avoids precision issues when Blender handles very large world coordinates). Lighting and viewpoint scoring also use vectors computed relative to the RSO (e.g., RSO->Sun direction = sun_vec_km - rso_eci_km).

6. Configuration

The project uses a small driver config (`config.json`) that points to sub-config files under `configs/`. `Scene/config_loader.py` performs the merge for every entry point: the repo `config.json` and its sub-configs are the base layer, a config named with `--config` overlays it, then CLI flags, then any dict a caller passes in. The merged result is shared through `config_loader.run_config()`, so a task config reaches every module. A config passed with `--config` can therefore name only the keys it changes.

### config.json (driver)

- `configs.orbit`: Path to `configs/orbit_config.json`.
- `configs.render`: Path to `configs/render_config.json`.
- `configs.scoring`: Path to `configs/scoring_config.json`.
- `configs.labeling`: Path to `configs/labeling_config.json`.

### configs/orbit_config.json

- `RSO_name`: Satellite name used for CAD import and dataset naming.
- `chaser_name`: Camera object name (used by animation and export).
- `orbit_radius_km`: Orbital radius in km from Earth center.
- `start_time`: UTC start time string for ephemeris (used by Sun/Earth/Moon animation).
- `orbit_inclination`: Orbit inclination in radians.
- `inspection_orbit`: Inspection orbit pattern used by `generate_orbits` (`COPLANAR`, `VBAR`, `NMC`, `CORKSCREW`). The special value `TURNTABLE` bypasses the orbit generators and instead runs the object-centric turntable renderer (see [Turntable Mode](#turntable-mode-object-centric-gt-pose)).
- `delta_x`: Inspection distance in meters (fed into CW/orbit generation and dataset naming).
- `z0`: Initial radial offset. Currently has no effect: `generate_orbits` does not pass it to the Clohessy-Wiltshire solution.
- `orbit_multiplier`: Number of orbital periods when total frames are derived from duration.
- `vbar_long_span`: If true, VBAR uses two periods (4*pi/omega) instead of one.
- `rso_attitude_mode`: RSO orientation mode. `"lvlh"` (default) keeps the RSO nadir-pointing with body axes aligned to LVLH (X→V-bar, Y→H-bar, Z→nadir/Earth). `"yaw_only"` is LVLH + rotation about the nadir axis (body Z) — the spacecraft stays Earth-pointing while yawing. `"spin"` uses the inertial Z-spin defined by the spin keys below. `"tumble"` applies multi-axis body-frame angular velocity for debris-like tumbling (see tumble keys below). Note: `"tumble"` with only Z-rate set is NOT the same as `"yaw_only"` — tumble rotates about a fixed inertial axis (orbit normal for inc=0), while yaw_only rotates about the nadir axis which moves with the orbit.
- `rso_cam_fixed`: If `true`, the RSO is locked to the LVLH frame so it appears **stationary** from LVLH-tracking cameras (chaser and HILMI). The RSO is counter-rotated each frame by the inverse of the orbital rotation, cancelling the apparent rotation that would otherwise be seen from LVLH-fixed viewpoints. This is the recommended mode for generating training data where the satellite should look the same from frame to frame. When enabled, the scenario folder attitude tag becomes `lvlhfixed` instead of `lvlh`. Default: `false`.
- `rso_spin_angle_deg`: Initial RSO spin angle around local Z (degrees). Only used when `rso_attitude_mode` is `"spin"`.
- `rso_spin_rate_deg_min`: RSO spin rate around local Z (degrees/minute). Only used when `rso_attitude_mode` is `"spin"`.
- `rso_tumble_rate_x_deg_min`: Tumble rate around body X axis (degrees/minute). Only used when `rso_attitude_mode` is `"tumble"`.
- `rso_tumble_rate_y_deg_min`: Tumble rate around body Y axis (degrees/minute). Only used when `rso_attitude_mode` is `"tumble"`.
- `rso_tumble_rate_z_deg_min`: Tumble rate around body Z axis (degrees/minute). Only used when `rso_attitude_mode` is `"tumble"`. The three rates define a body-frame angular velocity vector; quaternion integration each frame produces complex inertial-frame tumbling motion.
- `rso_yaw_rate_deg_min`: Yaw rate about nadir axis (degrees/minute). Only used when `rso_attitude_mode` is `"yaw_only"`. At 3°/min the spacecraft sweeps ~300° over a 100-min LEO orbit.
- `rso_yaw_angle_deg`: Initial yaw angle (degrees). Only used when `rso_attitude_mode` is `"yaw_only"`.
- `mode`: `single` or `multi` (selects single-orbit vs multi-orbit run path).
- `multi_orbit_radius_km`: List of altitudes above Earth's surface in km (or dict/pair forms). In multi mode, values are interpreted as altitudes unless you pass a dict with `radius_km`.

### configs/render_config.json

- `framerate`: Frames per second. Frame k is at `k * seconds_total / total_frames` seconds after `start_time`, so with `frames` unset a frame lands every `1/framerate` seconds and a run covering one orbital period stops one interval short of repeating its first position. The Sun, Moon, Earth and RSO are all keyframed on that timebase (`utils.timebase_seconds`).
- `frames`: If >0, uses this exact frame count, which then sets the interval to `seconds_total / frames`. If -1, frames are computed from `framerate * orbit_duration`.
- `output_path`: Base output folder for datasets (relative paths are resolved against `project_root`). The environment variable `CLI_OUTPUT_PATH`, when set, takes precedence over both this key and `--output_path`.
- `ephemeris_file`: Path to the Skyfield ephemeris file (relative paths resolved against `project_root`).
- `cad_dir`: Root directory for CAD files (used by imports and MegaPose export). Raw models are searched in `<cad_dir>/raw/`, then `<cad_dir>/`.
- `spacecraft_materials`: Default `true`. Applies `configs/spacecraft_materials.json` to the imported target by material name. Satellites with no block there render as modelled. Runs before `disable_reflective_sat_materials`, which overrides it.
- `results_root`: Root directory scanned by `weight_update.py` for 3DGS results; the weights it learns are written into the scoring sub-config named in `config.json`.
- `satellite_scale_mode`: `uniform` or `per_axis` scaling (see `Scene/import_objects.py`).
- `camera.lens_mm`: Camera focal length in mm (used by setup and intrinsics export).
- `camera.sensor_width_mm`: Camera sensor width in mm.
- `camera.clip_start_m`: Near clip distance in meters (converted to BU).
- `camera.clip_end_km`: Far clip distance in km (converted to BU). Default raised to 100,000 km so the chaser camera can see the full Earth disk and atmosphere shell at all orbit ranges without clipping.
- `camera.resolution_x`, `camera.resolution_y`: Render resolution (also used as defaults in labeling).
- `pointing_error.*`: Chaser boresight pointing error - imperfect target tracking, so the RSO wanders around the principal point instead of sitting pinned to it. See [Pointing Error](#pointing-error-imperfect-target-tracking). Keys: `enabled`, `rate_deg_s`, `amplitude_deg`, `axis`, `phase_deg`. Off unless `enabled` is set. Also accepted nested under `camera` or on a `configs/cameras.json` preset.
- `hide_atmosphere`: If true, leave out the atmosphere shell (no limb glow, haze or view-path attenuation). Default false.
- `hide_clouds`: If true, leave out the cloud layer. Default false.
- `plot_templates.orbit_plot`: Filename template for orbit plot output.
- `plot_templates.ellipsoid_coverage`: Filename template for ellipsoid coverage plot output.
- `plot_templates.octree_coverage`: Filename template for octree coverage plot output.
- `filter_eclipse`: If true, frames in umbra are skipped (no render/score/coverage for those frames). The run metadata will split the output into contiguous uneclipsed sequences.
- `render_engine`: Render engine to use (`CYCLES` or `BLENDER_EEVEE_NEXT`).
- `use_gpu`: If true, prefer GPU rendering for Cycles.
- `compute_backend`: Cycles compute backend (`CUDA` or `OPTIX`, depending on hardware/driver support).
- `use_brdf`: If true, use the OSL Earth, cloud, atmosphere and Moon shaders (Cycles only). If false, fall back to Principled BSDFs with no atmosphere.
- `use_brdf` note: OSL runs on CPU and can run on GPU with `OPTIX`. In this pipeline, BRDF + `compute_backend=OPTIX` keeps GPU; BRDF + non-OptiX backends falls back to CPU.
- `disable_reflective_sat_materials`: If true, dulls satellite materials (high roughness, metallic/specular off) for a “solid mode” look.
- `save_orbit_summary`: If true, save full orbit summary data (positions, scores) in the run metadata.
- `save_frames`: Render and save RGB frames to `chaser_images/`.
- `plot_orbit`: Generate orbit plots and save to the scenario folder.
- `hilmi_cameras.*`: See [HIL-MI Cameras](#hil-mi-cameras-fixed-lvlh-offsets). Keys: `enable`, `export`, `vision_convention`, `render`, `vbar_offset_m`, `hbar_offset_m`, `rbar_offset_m`, `extra`.
- `view_exposure_stops`: Exposure applied by the Standard view transform, in stops (default `0`). Raises image brightness without changing the lighting; pair with `fill_light_fraction` for reconstruction benchmarks where every side of the RSO must be visible.
- `fill_light_fraction`: Uniform ambient light from the world as a fraction of the Sun's irradiance (default `0`). Lights the side of the RSO facing away from the Sun; the camera still sees a black sky because the world emits for lighting rays only. Meant for reconstruction benchmarks, not radiometric studies.
- `render_depth`: If true, render depth maps (EXR float32 + PNG preview) alongside RGB frames.

#### Cycles render defaults (set in `rendering_utils.py`)

| Setting | Value | Notes |
|---|---|---|
| `samples` | 128 | Ray tracing samples per pixel. OptiX denoiser compensates. |
| `adaptive_sampling` | on, threshold 0.01 | Early-stops pixels that converge. |
| `denoiser` | `OPTIX` (or `OPENIMAGEDENOISE`) | Follows `compute_backend`. Hardware-accelerated on OptiX. |
| `persistent_data` | on | Keeps BVH in GPU memory between frames (faster animation). |
| `tile_size` | 256 | Optimized for high-VRAM GPUs (H200 80 GB). |
| `max_bounces` | 6 | Sufficient for space scenes (direct light + specular). |
| `glossy_bounces` | 4 | Preserves satellite panel reflections / BRDF specular. |
| `diffuse_bounces` | 3 | Limited indirect illumination in space. |
| `transmission_bounces` | 2 | No glass/water in space scenes. |
| `volume_bounces` | 0 | Disabled (no atmospheric volumes). |

**Quality vs speed:** To increase image quality at the cost of longer render times, raise `samples` (e.g., 256 or 512) and/or lower `adaptive_threshold` (e.g., 0.005). The current settings (128 samples + OptiX denoiser) produce visually clean results at ~2.5s/frame on H200; doubling samples roughly doubles render time per frame.

### configs/scoring_config.json

- `compute_octree_coverage`: If false, skip octree/POI coverage entirely.
- `plot_octree_coverage`: If true (and `compute_octree_coverage` is true), save octree coverage plots/stats under `coverage/`.
- `plot_ellipsoid_coverage`: If true, run ellipsoid coverage analysis after a run and save plots/stats in the scenario folder.
- `coverage.n_poi`: Number of POIs to sample on the mesh for octree coverage.
- `coverage.s2_deg`: S2 step in degrees for the visibility DB.
- `coverage.mig_C`, `coverage.mig_beta`, `coverage.mig_norm`: Parameters passed into the MIG info tracker.
- `scoring.ema_alpha`: EMA smoothing factor for viewpoint scores.
- `scoring.earth_limb_margin`: Margin factor for Earth limb occlusion penalty.
- `scoring.weights.visibility`, `scoring.weights.info`, `scoring.weights.sun`: Weights for score components (normalized; legacy `parallax` maps to `info`).

### configs/labeling_config.json

Non-DTE labeling (sat-only, using `labeling_tools/run_labeling.py`):
- `labeling.blender_path`: Blender executable to launch for headless renders.
- `labeling.output_root`: Output root for non-DTE renders (each path gets its own subfolder).
- `labeling.segmented_blend`: Path to a segmented `.blend` file; if empty, defaults to `CAD/segmented_blend/sat_components_<RSO>.blend`.
- `labeling.labels_json`: Labels file for mask colors; if empty, defaults to `labeling_tools/class_keys/labels_<RSO>.json`.
- `labeling.res`: Resolution `[W, H]` for RGB/mask renders.
- `labeling.seconds`: Seconds per path (frames = framerate * seconds; framerate comes from `render_config.json`).
- `labeling.az`, `labeling.el`, `labeling.dist`: Default azimuth/elevation/distance parameters for path presets.
- `labeling.depth`: Depth output mode (`none`, `exr`, `png16`, `rgba`).
- `labeling.paths`: List of path presets (e.g., `orbit(...)`, `spiral(...)`, `yaw_sweep(...)`, `pitch_sweep(...)`).
- `labeling.persp`: Use perspective camera (default is orthographic).
- `labeling.encode`: Encode mp4s after PNGs per path.
- `labeling.skip_existing`: Skip a path if its RGB+mask mp4s already exist.
Render engine:
- Non-DTE labeling uses `render_engine` from `configs/render_config.json` (`BLENDER_EEVEE_NEXT`, `BLENDER_EEVEE`, or `CYCLES`).

DTE labeling (full scene) — see [B. DTE labeling](#b-dte-labeling-full-scene) for usage:
- `labeling.dte.*`: Keys: `enable`, `use_segmented_glb`, `segmented_cad_dir`, `segmented_glb`, `labels_json` (`"auto"` resolves to `labeling_tools/class_keys/labels_<RSO>.json`), `render_masks`, `mask_output_dirname`, `suppress_non_rso`, `export_coco`, `export_yolo_grouped`.

Camera toggles:
- `render_chaser` (bool, default `true`): Whether to render the chaser (inspection) camera. When `false`, chaser images/depth/masks/annotations/videos are skipped. HILMI cameras are independent.
- `hilmi_cameras.render` (bool): Whether to render HILMI stationary cameras (controlled separately from chaser).

Transform exports — see [Transform Export Formats](#transform-export-formats) for output details:
- `export_chaser_transforms`: Export chaser camera poses.
- `hilmi_cameras.export`: Export HILMI camera poses (independent of chaser transform export).
- `export_object_transforms`, `export_transforms_frames`, `transforms_style`, `intrinsics_only`.

MegaPose export (also in `configs/labeling_config.json`):
- `megapose_export`: Enable MegaPose export after a run.
- `megapose_include_depth`: Include depth EXR in MegaPose output.
- `megapose_output_dir`: Base output folder (clamped under `Scene/megapose_examples/`).
- `megapose_label`: Label used in `meshes/<label>/` and metadata.
- `megapose_bbox_mode`: BBox strategy (currently only `project` is implemented; others fall back).
- `megapose_glb`: Optional GLB override for mesh export.
- `megapose_textures_dir`: Optional textures directory override.
- `megapose_depth_format`: Depth format (expects `exr` or `openexr`).
- `megapose_preview_frames`: Number of preview frames to export (>= 0).

CLI overrides (run.py):
- `--config` and `--project_root` choose where configs are loaded from.
- `--render_chaser` / `--no_render_chaser`: Toggle chaser camera rendering.
- `--export_chaser_transforms`: Export chaser poses.
- `--export_object_transforms`: Export RSO object transforms.
- `--export_transforms_frames "camera,world,lvlh,body"`: Comma-separated list of coordinate frames to export (default: `camera`).
- `--transforms_style nerf|opencv|both`: Pose export style (default from config).
- `--no_save_frames`: Disable image saving (useful for transforms-only regen).
- `--frame_chunk_start N`: First frame to render (inclusive). Overrides `resume_frame` so this chunk starts at frame N. Earlier frames are fast-forwarded (no Blender rendering/keyframing; tumble quaternion state is still accumulated).
- `--frame_chunk_end N`: Last frame to render (exclusive). The animation loop breaks once frame N is reached. Used together with `--frame_chunk_start` to split a run across multiple GPUs via SLURM array jobs.
- Other flags (e.g., `--RSO_name`, `--orbit_radius_km`, `--frames`, `--save_frames`) override merged config values for that run.

## LVLH / World / ECI Diagnostics

Use `Scene/lvlh_diagnostics.py` to generate unambiguous LVLH/world/ECI plots and a numeric self-test.

```powershell
& "C:\Program Files\Blender Foundation\Blender 4.3\blender.exe" -b `
  "C:\ResearchEnvs\DTE\Scene\programmatic_setup.blend" `
  -P "C:\ResearchEnvs\DTE\Scene\lvlh_diagnostics.py"
```

Outputs (under `Scene/Diagnostics/`):
- `lvlh_axes_plot.png` (LVLH axes only)
- `world_axes_plot.png` (World axes only)
- `lvlh_axes_plot_eci.png` (ECI axes only)

The script also prints sanity checks (axis endpoints, LVLH basis, and self-test assertions).

## HIL-MI Cameras (Fixed LVLH Offsets)

![The rig of the curated Sentinel-6 scenario in the LVLH frame: monitoring cameras C1 to C4 11.7 m out on the V-bar and H-bar axes, and the chaser's natural-motion circumnavigation in the orbital plane](figures/rig.png)

![One frame from the chaser (left) and the four monitoring cameras C1 to C4](figures/monitoring.jpg)

Enable in `configs/render_config.json`:

```json
"hilmi_cameras": {
  "enable": true,
  "export": true,
  "vision_convention": true
}
```

Flags:
- `enable`: create HIL‑MI cameras during `scene_setup.py`.
- `export`: write `hilmi_cameras_lvlh.json` into the scenario folder.
- `vision_convention`: if true, convert Blender camera basis to CV (+Z forward, x right, y down) in the export.
- `render`: if true (and `save_frames` is true), render each HILMI camera per frame. Also renders per-camera masks, exports per-camera transforms, and generates per-camera COCO/YOLO annotations.
- `vbar_offset_m`: V-bar (along-track) offset in meters for C1/C2. Left unset, it is sized to the RSO: the standoff at which the RSO's bounding sphere fills 90% of the field of view (5.5 m for RSOs outside the catalog).
- `hbar_offset_m`: H-bar (cross-track) offset in meters for C3/C4, sized the same way when unset (4.5 m for RSOs outside the catalog).
- `rbar_offset_m`: R-bar (nadir) offset in meters. When set, adds C5/C6, which are the only cameras off the orbital plane; without them the rig is coplanar and gives no elevation baseline. Unset by default.
- `extra`: list of additional cameras, each `{"name": ..., "slug": ..., "pos_m": [x, y, z]}` with the position given as an LVLH offset in meters. Use this for viewpoints off the principal axes, e.g. corners of a cube around the RSO.

This creates cameras at LVLH offsets:
- C1 = (+vbar_offset_m, 0, 0): V-bar forward
- C2 = (-vbar_offset_m, 0, 0): V-bar aft
- C3 = (0, +hbar_offset_m, 0): H-bar positive
- C4 = (0, -hbar_offset_m, 0): H-bar negative
- C5 = (0, 0, +rbar_offset_m): nadir, only when `rbar_offset_m` is set
- C6 = (0, 0, -rbar_offset_m): zenith, only when `rbar_offset_m` is set
- one camera per `extra` entry, at its own `pos_m`

Every camera writes to `hilmi_<slug>_images`, `hilmi_<slug>_masks`, `hilmi_<slug>_transforms` and `hilmi_<slug>_annotations`, where the slugs of the axis cameras are `vbar_fwd`, `vbar_aft`, `hbar_pos`, `hbar_neg`, `rbar_nadir` and `rbar_zenith`. The rig is defined once by `hilmi_rig()` in `Scene/camera_utils.py`; that function is the single source of truth for names, positions and folder names.

Export:
- `hilmi_cameras_lvlh.json` in the scenario folder
  - `T_LVLH_C` (row-major 4x4), `R_LVLH_C`, `t_LVLH_C`
  - Intrinsics (if an active scene camera exists)
  - Optional CV camera basis conversion (`vision_convention`).

`export_hilmi_cameras_lvlh()` in `Scene/camera_utils.py` computes the rig when the scene is set up and keeps it in the scene; `Scene/animation_and_lighting.py` writes it into the scenario folder, so concurrent runs never share the file. Change the camera offsets in the run config rather than editing the file.

## Dual-Camera Mode (Chaser + RSO-Mounted)

`Scene/dual_camera.py` adds support for rendering from the chaser camera *and* an RSO-mounted camera (`rso_cam`) in the same scene. Each camera renders into its own output subtree alongside the chaser's, so transforms and masks are kept per-camera.

The key implementation detail is a **per-frame mesh visibility flip**:

- When rendering the **chaser** view, the chaser mesh is hidden from render (otherwise it would occlude its own viewpoint).
- When rendering the **RSO-mounted** view, the chaser mesh is restored and the RSO meshes' materials are temporarily swapped to per-component emission colors (same swap used for chaser masks). `apply_chaser_mask_state(chaser_mesh, label_mats, label_names, all_objects)` in `Scene/dual_camera.py` performs this swap and is also re-used by the chaser-mask render path so the same color palette applies to both cameras' masks.

The wire-up lives in `Scene/animation_core.py`'s per-frame loop, gated by the dual-camera flags. Outputs for the RSO camera land in `rso_cam/images/`, `rso_cam/masks/`, and `rso_cam_transforms/` under the scenario folder (mirroring the chaser's `chaser_images/` / `chaser_masks/` layout).

### Mask-Only Re-render Mode

If you need to regenerate **only** the RSO-camera masks for a scenario whose chaser RGB has already been rendered (e.g. after changing a per-component label color or a segmented-CAD material assignment), set:

```jsonc
{
  "rso_cam_masks_only": true
}
```

in the render config — or equivalently export `DTE_RSO_CAM_MASKS_ONLY=1` before launching. In this mode `Scene/animation_core.py`:

- skips chaser RGB / depth / annotations export,
- forces `RESUME_FRAME=0` so every frame is revisited (instead of resuming from the highest existing chaser frame),
- deletes any stale `rso_cam/masks/mask_<frame>.png` before re-rendering it.

This is much cheaper than a full re-render when only the mask palette changes.

## Turntable Mode (Object-Centric GT-Pose)

Setting `inspection_orbit: "TURNTABLE"` in the orbit config switches `run.py` away from the orbit generators and into `Scene/turntable.py`. Instead of flying an orbit, the camera is placed on one or more Fibonacci-sphere shells around the RSO at the origin, each view looking at the RSO centroid. This is the in-Blender half of a ground-truth-pose reconstruction pipeline: it renders RGB, exports exact camera poses (no SfM needed), and writes the scene-frame RSO mesh so an initial point cloud can be Poisson-sampled in the matching frame.

`scene_setup.main` is run first with `enable_earth=false` (black background, RSO + lighting + camera only). Relevant config keys:

- `inspection_orbit`: must be `"TURNTABLE"`.
- `enable_earth`: set `false` for a clean object-only scene.
- `turntable.distances_m`: list of shell radii in meters (default `[8.0, 14.0]`).
- `turntable.n_per_shell`: number of views per shell (default `125`).

A turntable run needs only an overlay config, since everything else comes from the repo defaults:

```json
{
  "inspection_orbit": "TURNTABLE",
  "enable_earth": false,
  "turntable": {"distances_m": [8.0, 14.0], "n_per_shell": 125}
}
```

```sh
blender -b Scene/programmatic_setup.blend --python-exit-code 1 -P Scene/run.py -- \
  --project_root "$PWD" --config /path/to/turntable.json --output_path /path/to/out --save_frames --run
```

The converters under `colmap_export/` (`transforms_to_colmap.py`, `sample_mesh_init.py`) turn the turntable outputs into a COLMAP `sparse/0` (and an initial point cloud) for the Gaussian Splatting / NeRF trainers.

## SDA / Ephemeris-CSV Mode (Space Domain Awareness)

Setting `inspection_orbit: "EPHEMERIS_CSV"` switches `run.py` into `Scene/ephemeris_mode.py`. Instead of generating an orbit, it ingests a mission CSV (one row per timestep: target + chaser ECI/J2000 position, attitude, plus Sun/Moon) and renders what a chaser satellite's camera sees imaging the target over the physically based Earth, with a physically-scaled star field. One CSV row = one frame; the target (RSO) sits at the scene origin and everything else is placed relative to it in ECI.

It composes with the rest of DTE: swap the camera (`camera_preset` from `configs/cameras.json`), the satellite (`RSO_name`), and the labeling stack (`render_masks` -> component masks -> COCO/YOLO), the same as the other modes.

![Jason-1 at 20.7 km on the HyperScape100 preset with a 0.2 s exposure; the chaser slews to track it, so the stars streak while the target stays sharp. Inset: the target](figures/sda_stars.jpg)

Key pieces:

- **Camera presets** (`configs/cameras.json`): pick a sensor with `camera_preset`. The `HyperScape100` preset carries its full intrinsics plus an `exposure_s`, a `photometry` block (derived radiometric zero-point + render-response calibration), and a `streak` block.
- **Exposure-driven photometry**: `exposure_s` sets star *and* target brightness on one physical scale anchored to `photometry.zero_point_e_per_s_mag0` (e- per second from a mag-0 star). This sets the limiting magnitude and saturation; the zero-point is currently *derived* from optics+detector (swap in a measured value when available, the relative behavior is unchanged).
- **Motion-blur streak** (`streak.enabled`): while the camera slews to track the target, the inertial star/Earth field streaks by `slew_rate * exposure_s` while the tracked target stays sharp. Length is computed per frame from the line-of-sight rate; set `false` for clean point-source frames.
- **Auto star catalog**: with `stars: {"catalog": "gaia"}` the mode computes the boresight cone for the whole trajectory and fetches/caches the Gaia DR3 stars for it via the ESA TAP service (system `curl`). The cache resolves `gaia_cache_dir` -> `$DTE_GAIA_CACHE` -> `$SKYFIELD_DATA` -> `~/.cache/dte_gaia`, so a fresh machine self-provisions; it falls back to Hipparcos (auto-downloaded) if offline. An explicit `stars.gaia_csv` overrides.
- **Pointing error** (`pointing_error`, off by default): mis-points the boresight so the target wanders around the principal point instead of sitting pinned to it (+/-0.05 deg = +/-92 px on this sensor). See [Pointing Error](#pointing-error-imperfect-target-tracking); sweep flag `--pointing-error`.
- **Sensor noise** (`sensor_noise`, default on): adds physical shot + read noise (`sqrt(signal_e + read_noise_e^2)` from the photometry block) so the background is a realistic noise floor, not a clean black void. This makes the frames trainable and keeps a percentile stretch from collapsing on the sparse scene.
- **Outputs** (per frame, each in its own subfolder):
  - `chaser/` — **linear radiometric** masters: 12-bit data (4096 levels, matching the sensor ADC) stored in a 16-bit PNG container (PNG has no 12-bit format), scaled to span 0-65535 - so divide by 16 to recover raw 0-4095 ADC counts. Faint stars sit at ~1% of full scale, so these look near-black in a normal viewer - that is correct linear data, not a bug.
  - `detector/` — **detector-ready 8-bit** images: a percentile linear stretch with the black point near the top of the noise floor (default 85th/99.9th, set via `detector_stretch_pct`) so the sky reads dark with bright target/streaks on it - the right look for a sparse star field. The faint grain across the sky is the sensor noise floor (above); raise the black-point percentile (e.g. `[95, 99.9]`) for a cleaner sky, lower it for a noisier look. **Train on these.**
  - `previews/` — asinh-stretched previews. **Open these to eyeball a frame** (`chaser/` always looks dark).
  - `chaser_linear/` — 8-bit linear quick-look.
  - `labels/` — whole-target YOLO boxes (`class cx cy w h`, normalized) when `whole_object_bbox` is set.
  - `chaser_clean/` + `detector_clean/` — noise-free versions of `chaser/` and `detector/`, emitted from the same render when `emit_clean` is set (sweep flag `--clean`). The clean detector uses a true-black (0) black point, so it's target+stars on pure black with no grain.
  - `transforms_nerf.json` / `transforms_opencv.json`, `camera_intrinsics.json`, and `mission_meta.json` (per-frame range, phase, ECI positions, `whole_object_bbox_xywh`, and two magnitudes: `rendered_magnitude` measured from the target's actual rendered pixels - matches the image, use this - and `apparent_magnitude`, an analytic Lambertian-sphere estimate kept for reference. `rendered_magnitude_saturated` flags frames where the target clips, so the true magnitude is brighter).
- **Cadence**: `frame_step` (or the sweep runner's `--fps`) subsamples the CSV to a coarser output rate while still measuring the streak slew between native-resolution rows.

### Rendering a trajectory from a CSV

The CSV has one row per timestep with the target and chaser ECI/J2000 position and attitude and the Sun and Moon positions; the column names are listed at the top of `Scene/mission_csv.py`. A multi-target CSV appends `Target_<id>_*` blocks after the plain `Target_*` columns and needs no config change; the camera points at target 0. An overlay config names the CSV, the output folder, the model and the sensor:

```json
{
  "inspection_orbit": "EPHEMERIS_CSV",
  "ephemeris_csv": "/path/to/trajectory.csv",
  "output_path": "/path/to/output",
  "RSO_name": "Jason-1",
  "target_size_m": 8.95,
  "chaser_camera_mode": "quaternion",
  "chaser_boresight_axis": "+Z",
  "frame_step": 1,
  "sda_sensor": {"resolution_x": 4096, "resolution_y": 4096, "pixel_pitch_um": 5.5, "focal_length_mm": 586.637},
  "enable_earth": false,
  "enable_stars": true,
  "stars": {"catalog": "hipparcos", "mag_limit": 11.0},
  "streak": {"enabled": false},
  "sensor_noise": false,
  "output_bit_depth": 8,
  "whole_object_bbox": true,
  "resume": true,
  "labeling": {"dte": {"enable": true, "labels_json": "auto", "render_masks": true, "export_coco": true, "export_yolo_grouped": true}}
}
```

`chaser_camera_mode: "quaternion"` reads the chaser attitude from the CSV and `chaser_boresight_axis` names the body axis the camera looks along. Any two of focal length, pixel pitch and field of view fix the sensor; `target_size_m` is the target's longest dimension, used for the pixel-size reporting. Then

```sh
blender -b Scene/programmatic_setup.blend --python-exit-code 1 -P Scene/run.py -- \
  --project_root "$PWD" --config /path/to/mission.json --save_frames --run
```

Without `--save_frames --run` the command prints the merged config, the measured field of view and the frame count and exits, which is worth doing before a long render: pixels across the target scale as focal length times size over range, so a sensor sized for the near end of a trajectory can leave a small target at a few pixels at the far end, and `mission_meta.json` carries the per-frame size in pixels. With `"resume": true` a killed run continues from where it stopped when the same command is repeated; the resume is keyed to the settings, so a changed config starts over. A render killed mid-frame can leave a zero-byte mask that the COCO export fails on; `find <output>/masks -size 0` finds them. Translations in `transforms_nerf.json` and `transforms_opencv.json` are in Blender units, 1 BU = 10 km.

### Exposure / magnitude sweep

`run_sda_sweep.py` (repo root, a plain orchestrator - not a SLURM script) sweeps an orbit over target limiting magnitudes. For each magnitude it picks the exposure that reaches that depth (SNR-based, from the camera photometry) and renders the orbit at a chosen cadence, producing per magnitude a streaked **`magNN_physical/`** set (what the sensor really captures - use these) and an instantaneous **`magNN_pristine/`** reference.

```bash
python run_sda_sweep.py \
    --blender /path/to/blender --project-root /path/to/DTE \
    --csv /path/to/orbit.csv --out /path/to/sweep_out \
    --mags 6 9 12 --fps 0.2
```

On Linux/HPC, run the orchestrator inside a GPU allocation (it invokes Blender, which renders on the GPU); set `LD_LIBRARY_PATH` for Blender's libs as the other jobs do. `--no-pristine` renders only the physical frames; `--snr`, `--camera`, and `--psf-px` tune the depth/sensor/PSF. `--pointing-error` adds the tracking pointing error to every cell (tune with `--pointing-rate`, `--pointing-amp`, `--pointing-axis`); see [Pointing Error](#pointing-error-imperfect-target-tracking).

## Pointing Error (Imperfect Target Tracking)

Both render paths can mis-point the chaser boresight instead of aiming it perfectly at the target. Real tracking always leaves a residual, and a detector trained only on frames where the target sits exactly on the principal point learns that as a prior. The model (`camera_utils.PointingError`) pans the boresight at a **constant angular rate that reverses at +/- the error limit** - the limit cycle an attitude controller runs inside its deadband - so the error sweeps the band linearly rather than jumping about:

```json
"pointing_error": {
  "enabled": true,
  "rate_deg_s": 0.002,
  "amplitude_deg": 0.05,
  "axis": "pan",
  "phase_deg": 0.0
}
```

- `rate_deg_s` / `amplitude_deg`: the drift rate and the +/- limit. One full back-and-forth takes `4*amplitude/rate` seconds (the defaults, 0.002 deg/s over +/-0.05 deg, give a 100 s cycle).
- `axis`: `pan` (about the camera's up axis - the target moves horizontally), `tilt` (vertically), or `both` (split so the combined excursion is still `amplitude_deg`).
- `phase_deg`: where in the band the run starts, if you want several runs to sample the cycle differently.

The wave is driven by **elapsed mission seconds, not frame index**, so the same physical drift is reproduced at any output cadence. Note the flip side: when frames are spaced far wider than the cycle (an inspection run at 0.2 fps steps ~50 min per frame against an 80-100 s cycle) consecutive frames land at effectively unrelated points in the band. That is the model behaving correctly, not a bug - shorten the cadence or lengthen the cycle if you want the drift to read as continuous frame to frame.

Where to set it: the run config (top level, or nested under `camera`), or a preset in `configs/cameras.json` - the run config wins. It is **off unless enabled**, so existing runs are unchanged.

**In SDA / ephemeris-CSV mode.** On the HyperScape100 (1.96 arcsec/px) +/-0.05 deg is a **+/-92 px** excursion, so the target visibly wanders while staying well inside the 4096x3072 frame. Because the boresight is *moving* during the exposure, the drift also adds a smear on top of the tracking streak: it shifts the whole detector, so it adds (vector sum) to the star/Earth streak and, unlike the tracking slew, smears the target itself - which perfect tracking would otherwise hold sharp. That smear is `rate * exposure_s`: 0.74 px at 200 ms, ~3.7 px at 1 s, and below the `streak.min_px` threshold for the short exposures in the standard magnitude sweep, so in practice it only bites on long exposures. `mission_meta.json` records `pointing_error_deg`, `pointing_error_px`, `pointing_rate_deg_s` and `pointing_smear_px` per frame plus the model block at the top; the whole-target bbox is grown by the smear, and `labels/` follows the target's actual rendered position, so the GT stays correct. Only the offset is applied to `*_pristine` (no-streak) frames - those stay instantaneous by definition.

**In the regular inspection mode.** Same block, applied to `Chaser Cam` right before its per-frame keyframe, so the mis-point is baked into the rendered pose and into all exported transforms. Per-frame offsets are written to `pointing_error.json` in the scenario folder. Note the default camera is much wider (640x640, 50 mm / 36 mm sensor -> ~0.064 deg/px at the principal point), so the +/-0.05 deg default is under a pixel there; raise `amplitude_deg` to whatever your pointing budget is in degrees for a close-inspection camera.

## Labeling and Dataset Exports (RGB, Masks, COCO, YOLO)

The repo supports two labeling flows:

1) **Non-DTE (sat-only, simple turntable/orbit paths)**  
   Uses pre-segmented Blender assets and generates RGB + mask renders and COCO/YOLO outputs.  
   Outputs live under `labeling_tools/images/<SEQ>/` by default.

2) **DTE (full scene with Earth/Moon/lighting/ephemeris)**
   Uses the normal DTE pipeline but can also render per-component masks and export COCO/YOLO under the dataset folder (configurable via `output_path` in `render_config.json`).

### Using the original six-part Jason-1

The default Jason-1 is the 16-part model in `CAD/segmented/`. The earlier six-part model is kept for comparison and for reproducing old runs. Choose it per run by setting the model and its labels together, because labels must match the model's part names:

```json
"labeling": {
  "dte": {
    "enable": true,
    "segmented_glb": "CAD/segmented_variants/Jason-1_original/sat_components_Jason-1.glb",
    "labels_json": "CAD/segmented_variants/Jason-1_original/labels_Jason-1.json"
  }
}
```

For `labeling_tools/run_labeling.py`, set `labeling.segmented_blend` to `CAD/segmented_blend/sat_components_Jason-1_original.blend` and `labeling.labels_json` to the same labels file.

That model's `Thruster` is really the star tracker pack on the back wall, and the real thrusters and six antennas are in its `Body`.

### CAD files

| Folder | What | In the repo |
|---|---|---|
| `CAD/segmented/` | `sat_components_<RSO>.glb`: what DTE renders, with approved labels and materials | Yes |
| `CAD/segmented_blend/` | `sat_components_<RSO>.blend`: editing sources, needed by `labeling_tools/run_labeling.py` and `Scene/fix_segmented_materials.py` | No, gitignored |
| `CAD/segmented_variants/` | Alternative approved models, such as the original six-part Jason-1 | Yes |
| `CAD/raw/` | Unsegmented source models, including ISS, which has no segmented model | No, gitignored |
| `CAD/segmented_review/` | Review evidence, segmentation specs and retexture scripts | No, gitignored |

Rendering needs only `CAD/segmented/`, with labeling on or off. Set `labeling.dte.use_segmented_glb` to `false` to render a raw model, which needs `CAD/raw/`. Rebuilding a segmentation or rendering ISS needs a local copy of the gitignored folders.

### Segmented CAD prerequisite

Both flows require segmented CAD models where each satellite component is a separate named mesh in a "Components" collection. Source files live at `CAD/segmented_blend/sat_components_<RSO>.blend`, exported to `CAD/segmented/sat_components_<RSO>.glb`. The HEX→component map for each segmented satellite lives at `labeling_tools/class_keys/labels_<RSO>.json` and is consumed by both the DTE per-component mask render and the downstream `masks_to_coco.py` converter.

Currently supported segmented satellites (have both a `sat_components_<RSO>.blend` and a matching `labels_<RSO>.json`):

| RSO | Components |
|---|---|
| Jason-1 | Antenna_DORIS, Antenna_front, Antenna_GPS_NegX, Antenna_GPS_PosX, Antenna_LRA, Antenna_SBand_NegY, Antenna_SBand_PosY, Antenna_top, Body, Solar_left, Solar_right, Startracker, Thruster_1, Thruster_2, Thruster_3, Thruster_4 |
| Sentinel-6 | Antenna, Body, Instrument, Solar, Startracker |
| Clementine | (see `labeling_tools/class_keys/labels_Clementine.json`) |
| ICESat-2 | (see `labeling_tools/class_keys/labels_ICESatB.json`) |

To clean up materials and export a segmented `.blend` to `.glb`:
```bash
blender -b -P Scene/fix_segmented_materials.py -- --sat Jason-1
```
This removes unused material slots, recalculates normals, saves the cleaned `.blend`, and re-exports to `.glb`.

### A. Non-DTE labeling (satellite only)

1. Export/verify label colors from a segmented `.blend` (uses a 30-color deterministic palette, assigns in alphabetical mesh order):

```powershell
& "C:\Program Files\Blender Foundation\Blender 4.3\blender.exe" -b `
  "C:\ResearchEnvs\DTE\CAD\segmented_blend\sat_components_Clementine.blend" `
  --python "C:\ResearchEnvs\DTE\labeling_tools\colorize_and_export_labels.py" -- `
  --out "C:\ResearchEnvs\DTE\labeling_tools\class_keys\labels_Clementine.json"
```

2. Render RGB + masks along predefined camera paths:

```powershell
python "C:\ResearchEnvs\DTE\labeling_tools\run_labeling.py"
```

This reads `config.json` and merges `configs/labeling_config.json`, then writes to:
`labeling_tools/images/<SEQ>/{rgb,mask_color}/`

3. Convert masks to COCO and YOLO (grouped):

```powershell
& "C:\Program Files\Blender Foundation\Blender 4.3\4.3\python\bin\python.exe" `
  "C:\ResearchEnvs\DTE\labeling_tools\masks_to_coco.py" `
  --mask_dir "C:\ResearchEnvs\DTE\labeling_tools\images\<SEQ>\mask_color" `
  --rgb_dir  "C:\ResearchEnvs\DTE\labeling_tools\images\<SEQ>\rgb" `
  --labels   "C:\ResearchEnvs\DTE\labeling_tools\class_keys\labels_Clementine.json" `
  --out      "C:\ResearchEnvs\DTE\labeling_tools\images\<SEQ>\annotations_coco.json" `
  --fps 30 --video_name Clementine_orbit

& "C:\Program Files\Blender Foundation\Blender 4.3\4.3\python\bin\python.exe" `
  "C:\ResearchEnvs\DTE\labeling_tools\coco_to_yolo_grouped.py" `
  --root "C:\ResearchEnvs\DTE\labeling_tools\images\<SEQ>" `
  --coco "C:\ResearchEnvs\DTE\labeling_tools\images\<SEQ>\annotations_coco.json" `
  --images-dir "C:\ResearchEnvs\DTE\labeling_tools\images\<SEQ>\rgb" `
  --output-dir "C:\ResearchEnvs\DTE\labeling_tools\images\<SEQ>"
```

`masks_to_coco.py` optional flags:
- `--color_tolerance N` (default `10`): nearest-color fallback for unknown pixels. After exact-color matching against the `labels_<RSO>.json` palette, any remaining unrecognised pixel (typically anti-aliasing residue at component boundaries) is snapped to the closest label color whose L1 distance is within `N`, provided the closest label is closer than the background color. Set `0` to disable the fallback (strict exact match).
- `--whole_object_name NAME`: emit one additional COCO annotation per frame whose mask is the **union** of all per-component masks, under a new category called `NAME` (e.g. `Jason-1`). Useful for whole-satellite detection running alongside the per-component labels. Default empty (disabled).
- `--whole_object_supercategory CAT` (default `object`): supercategory for the whole-object category created above.

### B. DTE labeling (full scene)

![One chaser frame of Sentinel-6, its per-component mask, and the grouped polygons and boxes derived from the mask](figures/outputs.jpg)

Enable in `configs/labeling_config.json`: set `save_frames: true` and `labeling.dte.enable: true` (see [labeling config keys](#configslabeling_configjson) for all options).

Run the full DTE pipeline headless:

```powershell
& "C:\Program Files\Blender Foundation\Blender 4.3\blender.exe" -b `
  "C:\ResearchEnvs\DTE\Scene\programmatic_setup.blend" `
  -P "C:\ResearchEnvs\DTE\Scene\run.py" -- --project_root "C:\ResearchEnvs\DTE" --run
```

Outputs are written under the dataset folder. The scenario folder name encodes key config parameters:
`{RSO_name}_{orbit_type}_{inspection_orbit}_dx{delta_x}_{attitude}_{eclipse}[_brdf]`
e.g. `Jason-1_LEO_COPLANAR_dx10.00_lvlh_ecl_brdf`

| Tag | Source |
|---|---|
| `lvlh` / `lvlhfixed` / `spin` / `tumbleN` / `yawN` | `rso_attitude_mode` + `rso_cam_fixed` (tumble appends dominant rate, e.g. `tumble10`; yaw_only appends rate, e.g. `yaw3`) |
| `ecl` / `noecl` | `filter_eclipse` |
| `brdf` | appended when `use_brdf` is true |

```
<output_path>/<scenario>/
  # ── RGB images (per camera) ──
  chaser_images/              # RGB frames from chaser (inspection) camera
  hilmi_vbar_fwd_images/      # HILMI C1 (+X LVLH, along-track fwd)
  hilmi_vbar_aft_images/      # HILMI C2 (-X LVLH, along-track aft)
  hilmi_hbar_pos_images/      # HILMI C3 (+Y LVLH, cross-track)
  hilmi_hbar_neg_images/      # HILMI C4 (-Y LVLH, cross-track)

  # ── Mask images (per camera, per-component emission colors) ──
  chaser_masks/               # component masks for chaser camera
  hilmi_vbar_fwd_masks/       # component masks for HILMI C1
  hilmi_vbar_aft_masks/       # component masks for HILMI C2
  hilmi_hbar_pos_masks/       # component masks for HILMI C3
  hilmi_hbar_neg_masks/       # component masks for HILMI C4

  # ── Videos ──
  render.mp4                  # chaser video
  hilmi_vbar_fwd.mp4          # HILMI C1 video
  hilmi_vbar_aft.mp4          # HILMI C2 video
  hilmi_hbar_pos.mp4          # HILMI C3 video
  hilmi_hbar_neg.mp4          # HILMI C4 video

  # ── Camera transforms (chaser, at scenario root) ──
  transforms_nerf.json        # NeRF/3DGS: OpenGL camera-to-world 4x4
  transforms_opencv.json      # OpenCV/COLMAP: world-to-camera R|t
  transforms_world.json       # raw Blender world 4x4
  transforms_lvlh.json        # camera-to-LVLH 4x4
  transforms_body.json        # camera-to-RSO-body 4x4 (composed from LVLH + RSO rotation)
  camera_intrinsics.json      # fl_x, fl_y, cx, cy, w, h, K

  # ── Object (RSO) transforms (chaser, at scenario root) ──
  object_transforms_world.json  # RSO pose per frame (Blender world)
  object_transforms_lvlh.json   # RSO pose per frame (LVLH)

  # ── HILMI camera transforms (per camera subfolder) ──
  hilmi_vbar_fwd_transforms/
    transforms_nerf.json
    transforms_opencv.json
    transforms_world.json
    transforms_lvlh.json
    transforms_body.json
    camera_intrinsics.json
  hilmi_vbar_aft_transforms/    # same structure
  hilmi_hbar_pos_transforms/    # same structure
  hilmi_hbar_neg_transforms/    # same structure

  # ── Annotations (per camera) ──
  chaser_annotations/
    annotations_coco.json       # COCO format (RLE masks, bboxes, track_ids)
    labels_det_grouped/         # YOLOv8 detection labels (per frame .txt)
    labels_seg_grouped/         # YOLOv8 segmentation labels (per frame .txt)
    classes_grouped.txt         # group class names (line per class, index order)
    class_groups.csv            # original category -> group mapping
  hilmi_vbar_fwd_annotations/   # same structure
  hilmi_vbar_aft_annotations/   # same structure
  hilmi_hbar_pos_annotations/   # same structure
  hilmi_hbar_neg_annotations/   # same structure

  # ── Metadata ──
  run_metadata.json             # scene_id, sequences, orbit params, render config
```

Eclipse-aware sequences:
- When `filter_eclipse` is true, frames in umbra are skipped entirely (no render, no annotations).
- `run_metadata.json` includes `scene_id` and a `sequences[]` list for contiguous uneclipsed periods.
- Each `sequences[]` entry has `sequence_id`, `start_frame`, `end_frame`, and `frame_count`.

Tip: if `save_frames` is false, labeling is forced to error to avoid silent skips.

### Transform Export Formats

The pipeline exports camera and object transforms in multiple coordinate conventions. All are controlled by `transforms_style` (`"nerf"`, `"opencv"`, or `"both"`) and `export_transforms_frames` (`["camera", "world", "lvlh", "body"]`).

**NeRF / 3DGS** (`transforms_nerf.json`):
- 4x4 camera-to-world matrices in the nerf-synthetic (Blender) convention: -Z forward, +Y up, identical to Blender's `matrix_world`. NeRF/3DGS Blender-format loaders apply the OpenCV axis flip themselves, so this file is not pre-flipped.
- Each frame: `{"file_path": "...", "transform_matrix": [[...], ...]}`
- Includes intrinsics at top level: `fl_x`, `fl_y`, `cx`, `cy`, `w`, `h`.

**OpenCV / COLMAP** (`transforms_opencv.json`):
- World-to-camera rotation `R` (3x3) and translation `t` (3x1) in OpenCV convention (+Z forward, +X right, +Y down).
- Each frame: `{"file_path": "...", "R": [[...]], "t": [...]}`
- Includes `K` (3x3 intrinsic matrix) at top level.

**Blender World** (`transforms_world.json`):
- Raw 4x4 `matrix_world` from Blender (Z-up, right-handed).

**LVLH** (`transforms_lvlh.json`):
- Camera-to-LVLH 4x4 matrix (X = V-bar/along-track, Y = H-bar/cross-track, Z = R-bar/nadir).

**Body** (`transforms_body.json`):
- Camera-to-RSO-body 4x4 matrix. Pre-composed from LVLH transforms and the RSO's LVLH rotation.
- For non-tumbling scenarios (`rso_attitude_mode="lvlh"`), body == LVLH (RSO rotation is identity).
- For tumbling scenarios, this gives the camera pose relative to the RSO's rotating body frame — directly usable for 6DoF pose estimation without additional composition.

**Object transforms** (`object_transforms_world.json`, `object_transforms_lvlh.json`):
- RSO pose per frame as a 4x4 object-to-frame matrix, decomposed from `matrix_world` to extract pure rotation (no scale contamination).
- The object pose has no camera convention, so there are no nerf or opencv variants; `object_transforms_world.json` is the object in Blender world axes and `object_transforms_lvlh.json` is the same pose in LVLH.

**Convention block:** every transform file carries a `convention` object naming the frame the matrices are in, what they map, the units, and, for camera poses, the camera axes:

```json
"convention": {
  "frame": "world",
  "direction": "camera_to_world",
  "units": "blender_units",
  "blender_unit_in_meters": 10000,
  "camera_axes": "blender (-Z forward, +Y up)"
}
```

Read that block rather than inferring the convention from the file name. Two files describe the same pose in different camera axes on purpose: `transforms_body.json` uses Blender axes and `hilmi_poses/pose_XXXXX.json` uses OpenCV axes when `hilmi_cameras.vision_convention` is true, so they differ by the basis change `R_B2CV = diag(1, -1, -1)` in `Scene/camera_utils.py`.

**Quaternion order:** `w` first in `hilmi_poses`, in the mission CSV read by ephemeris mode, and in the COLMAP export; `x` first in `quaternions.json` from dual-camera mode.

**Camera-to-body transforms (tumbling RSO):**

For 6DoF pose estimation, use `transforms_body.json` (chaser) or `hilmi_*_transforms/transforms_body.json` (HILMI). These give the camera pose directly in the RSO body frame. For non-tumbling scenarios, body == LVLH. For tumbling scenarios, the RSO body rotation has been composed in.

Per-frame body-relative poses for HILMI cameras are also available in `hilmi_poses/pose_XXXXX.json` (`R_body_C`, `t_body_C`, `q_body_C` per HILMI camera).

<details>
<summary>Manual composition from LVLH (if transforms_body.json is unavailable)</summary>

```python
import numpy as np

# T_cam_lvlh: 4x4 from transforms_lvlh.json (chaser or HILMI)
# T_rso_lvlh: 4x4 from object_transforms_lvlh.json (same frame index)
R_rso = T_rso_lvlh[:3, :3]          # RSO rotation in LVLH
T_cam_body = np.eye(4)
T_cam_body[:3, :3] = R_rso.T @ T_cam_lvlh[:3, :3]
T_cam_body[:3, 3]  = R_rso.T @ T_cam_lvlh[:3, 3]
```

For non-tumbling scenarios (`rso_attitude_mode="lvlh"`), `R_rso` is identity and `T_cam_body == T_cam_lvlh`.
</details>

**Camera intrinsics** (`camera_intrinsics.json`):
- `fl_x`, `fl_y`: focal lengths in pixels.
- `cx`, `cy`: principal point in pixels.
- `w`, `h`: resolution.
- `K`: 3x3 intrinsic matrix.

### YOLO Label Format

YOLO labels follow the standard **YOLOv8** format with class grouping (multiple fine-grained component categories merged into coarser groups via regex rules).

**Detection** (`labels_det_grouped/<frame>.txt`):
```
<group_class_id> <cx> <cy> <w> <h>
```
- 5 tokens per line: class index + normalized center-x, center-y, width, height (all in [0,1]).

**Segmentation** (`labels_seg_grouped/<frame>.txt`):
```
<group_class_id> <x1> <y1> <x2> <y2> ... <xN> <yN>
```
- Odd number of tokens: class index + polygon vertices as normalized x,y pairs.

**Classes** come from per-component metadata, not from re-cutting a model. Every component keeps its own mesh and mask colour, and `labeling_tools/class_keys/labels_<RSO>.json` records, for each one, its `kind` (what the part physically is), its `class` (antenna, startracker, thruster, instrument, body or solar) and `on_body`. Reviewer decisions live in `labeling_tools/component_classes.json`; after changing them, run `python labeling_tools/component_classes.py` to rewrite the labels files.

Pick a class set with `--class-set` on `coco_to_yolo_grouped.py`, or `class_set` in the labeling config. No new render is needed: re-running the script on an existing `annotations_coco.json` relabels it, provided that COCO file was written after this metadata was added.

| Class set | Labels |
|---|---|
| `fused` (default) | antenna, startracker, thruster, body, solar: on-body instruments merge into body |
| `full` | the same plus instrument |
| `kind` | one per kind, such as telescope, radiator and rtg |
| `component` | one per component. The whole-satellite class is not line 0 here, so satviz's `label_agg` cannot read it |

- `classes_grouped.txt` lists group names in index order.
- `class_groups.csv` maps each original COCO category to its group, followed by `kind`, `class` and `on_body`.

### COCO Annotation Format

COCO annotations (`annotations_coco.json`) follow the standard COCO format:
- **Images**: `id`, `file_name`, `width`, `height`, `frame_index`.
- **Categories**: `id`, `name`, `supercategory` (from `labels_<RSO>.json`), plus `track_id` for multi-object tracking.
- **Annotations**: `id`, `image_id`, `category_id`, `bbox` (XYWH), `area`, `iscrowd`, `segmentation` (compressed RLE via pycocotools).

## Star-Field Attitude Validation

The tooling under `Validation/` checks the camera model and the full coordinate-frame chain (catalog -> world -> camera extrinsics -> intrinsics -> pixel) end to end. `Validation/render_star_field.py` renders a star-only scene at a set of known attitudes using the Hipparcos catalog, and `Validation/validate_star_attitude.py` recovers attitude from each rendered frame (star detection, sub-pixel centroiding, known-correspondence and lost-in-space identification, Wahba/SVD attitude solve) and compares it against the ground-truth pose. A correct chain closes to the centroiding noise floor (per-star residuals ~10-20 arcsec, attitude error well under an arcminute).

![A rendered star field with the catalog stars projected through the ground-truth pose (circles) and the detected centroids (crosses)](figures/star_validation.png)

Run headless with `SLURM/run_star_field.sbatch` (render) and `SLURM/run_validate_stars.sbatch` (solve). Full method, pass criterion, and representative results are in [`Validation/STAR_VALIDATION.md`](Validation/STAR_VALIDATION.md).

`Validation/` also holds the EPIC Earth-appearance validation tooling (`pull_epic.py`, `render_epic_match.py`, `compare_metrics.py`) used to compare the Earth shaders against real DSCOVR/EPIC natural-colour imagery, and `render_earth_lookdev.py` (`SLURM/run_earth_lookdev.sbatch`), which renders the EPIC views plus fixed far and low-orbit views with shader parameter overrides for look development.

## Tests

Four tests cover the geometry and configuration the rest of the pipeline depends on. None of them render.

- `Scene/tests/test_lvlh_frame.py` runs in plain Python and checks the LVLH frame: that the basis is orthonormal and right handed, that Z is nadir and X is the along-track direction, and that a camera placed at an LVLH offset comes back at that offset when a pose is re-expressed in LVLH. It runs at inclinations up to polar, where the frame used to be built two different ways.
- `Scene/tests/test_camera_transforms.py` runs inside Blender. It builds the scene and the animation timeline from the repo config, then checks intrinsics against a direct calculation, the NeRF and OpenCV exports through the functions the pipeline itself calls, the rig definition against its config keys, and that every rig camera in the scene looks at the RSO.
- `Scene/tests/test_dte_cli.py` runs in plain Python and checks the `dte` command against the pipeline: the merge matches `config_loader` on the repo config, an overlay and every curated config, the schema's code defaults match `config_loader.DEFAULTS`, every shipped sweep config passes without errors, the predicted frame counts match curated scenarios on disk, and the config that `dte scene`, `dte still` and the add-on hand to Blender reproduces every curated config apart from the preview switches.
- `Scene/tests/test_pointing_error.py` runs inside Blender and checks the pointing-error wave, its pixel offsets on both render paths, and how a run config and a camera preset resolve against each other.

```sh
python3 Scene/tests/test_lvlh_frame.py
python3 Scene/tests/test_dte_cli.py
blender -b Scene/programmatic_setup.blend --python-exit-code 1 -P Scene/tests/test_camera_transforms.py -- --total-frames 10
blender -b --python-exit-code 1 -P Scene/tests/test_pointing_error.py
```

`--python-exit-code 1` makes Blender exit non-zero when a test raises; without it a crashed test reports success. `SLURM/run_tests.sbatch` runs all four on a GPU node and `SLURM/run_smoke.sbatch` renders two inspection frames and two ephemeris frames end to end. The camera-transform test writes to `DTE_TEST_OUTPUT` when that is set and to a temporary directory otherwise, so it never writes into a dataset folder.

## SLURM / HPC Usage

The pipeline runs headless on HPC clusters via SLURM. Example sbatch scripts are in `SLURM/`.

### Running a production job

```bash
sbatch --partition=<gpu partition> SLURM/run_prod.sbatch
```

Submit from the repository root; the scripts take their defaults from the submit directory. The sbatch script:
1. Verifies GPU capability (OptiX requires compute capability >= 5.0).
2. Runs Blender headless with `run.py`, passing `--project_root`, `--config`, `--output_path`, and feature flags.
3. Profiles memory usage (host RAM + GPU VRAM) every 30s to a CSV log.
4. Runs output verification at the end (counts images, masks, transforms, annotations).

### Key sbatch parameters

- `--partition`: the GPU partition, given on the command line because it differs between clusters.
- `--gres=gpu:1`: one GPU.
- `--mem=8G`: host memory, enough for a single render.
- `--time=12:00:00`: wall time; a full orbit at 0.2 fps takes a few hours.
- Logs go to `SLURM/logs/<job name>_<job id>.out` under the submit directory.

### Running a parameter sweep

The sweep system generates datasets across combinations of RSOs, orbits, distances, attitudes, and physics modes.

```bash
# 1. Generate configs (creates configs/sweep/<id>/ dirs + SLURM/sweep_manifest.json)
python3 SLURM/generate_sweep.py

# 2. Submit as SLURM array (%8 = max 8 concurrent tasks)
sbatch --array=0-287%8 SLURM/run_sweep.sbatch
```

`generate_sweep.py` defines the sweep grid (RSOs, orbits, delta_x, attitudes, tumble rates) and creates per-task config directories. Edit the constants at the top of the script to change the sweep parameters. Outputs go to `output_runs/physical/` and `output_runs/non-physical/` under the repository, or under `DTE_SWEEP_OUTPUT` when that is set, with unique scenario folder names.

### Running the RPO sweep (HILMI multicam)

The RPO sweep generates 144 physical-only scenarios with HILMI multicam enabled under `output_runs/rpo`.

```bash
# 1. Generate configs (creates configs/sweep_rpo/<id>/ dirs + SLURM/sweep_manifest_rpo.json)
python3 SLURM/generate_sweep_rpo.py

# 2. Submit as SLURM array (flood cluster or limit concurrency with %N)
sbatch --array=0-143 SLURM/run_sweep_rpo.sbatch
```

Parameters: 3 RSOs (Jason-1, Clementine, ICESatB) x 4 orbits (VBAR, COPLANAR, CORKSCREW, NMC) x 3 distances (10, 30, 50 m) x 4 attitudes (lvlh, tumble@1/5/10 dpm) = 144 scenarios. All physical (BRDF on, reflective materials on), HILMI cameras enabled with rendering, `rso_cam_fixed=false`. Each scenario folder includes `hilmi_cameras_lvlh.json` with static HILMI camera LVLH positions and distances.

### Chunked parallel rendering

For long runs (many thousands of frames), split across multiple GPUs using `--frame_chunk_start` / `--frame_chunk_end` with SLURM array jobs:

```bash
#!/bin/bash
#SBATCH --array=0-15
#SBATCH --gres=gpu:1

TOTAL_FRAMES=11883
NUM_CHUNKS=16
CHUNK_SIZE=$(( (TOTAL_FRAMES + NUM_CHUNKS - 1) / NUM_CHUNKS ))

CHUNK_START=$(( SLURM_ARRAY_TASK_ID * CHUNK_SIZE ))
CHUNK_END=$(( CHUNK_START + CHUNK_SIZE ))
[ ${CHUNK_END} -gt ${TOTAL_FRAMES} ] && CHUNK_END=${TOTAL_FRAMES}

blender -b Scene/programmatic_setup.blend -P Scene/run.py -- \
    --project_root /path/to/DTE --config configs/my_config.json \
    --frame_chunk_start ${CHUNK_START} --frame_chunk_end ${CHUNK_END} --run
```

How it works:
- `--frame_chunk_start` overrides `resume_frame`, so the task starts rendering at that frame. Frames before `chunk_start` are fast-forwarded (no Blender API calls except tumble quaternion accumulation for tumble mode).
- `--frame_chunk_end` breaks the animation loop once that frame is reached (exclusive).
- Each chunk writes images to the same output directory. Since frame filenames include the frame number (`frame_XXXXX.png`), there are no conflicts between chunks.
- Eclipse-filtered frames within the chunk range are skipped as usual.
- Chunks covering fully eclipsed ranges finish in seconds.
- After all chunks complete, run a transforms regen pass (`--no_save_frames --no_render_chaser --export_chaser_transforms --export_object_transforms`) to export consistent transforms from all rendered images.

### Environment setup

The scripts in `SLURM/` take their defaults from the directory they are submitted from, so submit them from the repository root. They look for `blender` on the path and then at `~/blender/blender`, put its `lib_x11` folder on `LD_LIBRARY_PATH` for headless rendering, write their logs to `SLURM/logs/` and their outputs to `output_runs/`. Environment variables override these without editing the scripts: `BLENDER` (the Blender binary), `DTE_ROOT` (this checkout), `DTE_PYTHON` (a Python with numpy for the manifest reads), `DTE_LOG_DIR`, `DTE_OUTPUT_PATH` (the dataset root of the production and sweep jobs) and, for the sweep generators, `DTE_SWEEP_OUTPUT`. `dte sbatch` writes a script for any other cluster. The Python packages listed under [Installation](#installation) must be in Blender's bundled Python.

## Requirements

- Blender 4.3 or newer.
- An NVIDIA GPU with OptiX support (compute capability 5.0 or higher). The physics-grounded shaders are OSL and run on the GPU only through OptiX; on other backends they fall back to the CPU.
- About 2 GB of disk for the textures, models and ephemerides.

## Folder Structure

The repository is organized as follows (top-level files and important folders):

```
DTE/
- config.json                  # driver config (points to configs/*)
- configs/                     # sub-configs (orbit/render/scoring/labeling)
    orbit_config.json
    render_config.json
    scoring_config.json
    labeling_config.json
- CAD/                         # CAD models and Sat_Dimensions.json
    raw/                       # unsegmented source models; gitignored, not in a fresh clone
    segmented/                 # sat_components_<RSO>.glb, what DTE renders
    segmented_blend/           # sat_components_<RSO>.blend editing sources; gitignored
- Scene/                       # Blender scenes, scripts, and pipeline core
    programmatic_setup.blend
    run.py                         # main entry point
    scene_setup.py
    animation_core.py              # rendering, transforms, mask export, COCO/YOLO
    animation_and_lighting.py
    import_objects.py              # CAD import + segmented GLB resolution + geometry conditioning
    dual_camera.py                 # dual chaser/RSO-cam: per-frame mesh visibility flip + mask material swap
    turntable.py                   # object-centric turntable render mode (GT-pose, no SfM)
    orbit_utils.py                 # inspection-orbit generators (COPLANAR/VBAR/NMC/CORKSCREW)
    viewpoint_scoring.py           # viewpoint scores + octree/ellipsoid coverage
    camera_utils.py                # HIL-MI camera setup, validation, lvlh export
    rendering_utils.py             # Cycles/EEVEE render settings
    shaders.py                     # OSL Earth/cloud/atmosphere/Moon shader setup
    fix_segmented_materials.py     # clean materials + re-export .blend -> .glb
    utils.py                       # unit conversions, orbit classification
    download_ephemeris.py
    lvlh_diagnostics.py
- labeling_tools/              # labeling pipeline scripts
    colorize_and_export_labels.py  # generate labels JSON from segmented .blend
    masks_to_coco.py               # mask images -> COCO annotations
    coco_to_yolo_grouped.py        # COCO -> grouped YOLOv8 labels
    run_labeling.py                # non-DTE sat-only labeling runner
    class_keys/                    # generated label color mappings
      labels_<RSO>.json
- colmap_export/               # turntable outputs -> COLMAP sparse/0 + init point cloud
    transforms_to_colmap.py
    sample_mesh_init.py
- Validation/                  # star-field attitude validation + EPIC Earth-appearance checks
    render_star_field.py           # render star-only frames at known attitudes
    validate_star_attitude.py      # recover + compare attitude per frame
    STAR_VALIDATION.md             # method, pass criterion, results
    render_epic_match.py           # match EPIC Earth imagery (shader validation)
- benchmark/                  # official split and reference-result pipeline (see benchmark/README.md)
- megapose_utils.py            # MegaPose export helpers
- SLURM/                       # SLURM sbatch scripts for HPC runs
    run_prod.sbatch
    run_sweep.sbatch             # SLURM array job for parameter sweeps
    generate_sweep.py            # generates sweep configs + manifest
    run_sweep_rpo.sbatch         # RPO sweep array job (HILMI + memory profiler)
    generate_sweep_rpo.py        # generates RPO sweep configs + manifest
    run_lvlh_diag.sbatch
    fix_materials.sbatch
- Shaders/                     # OSL shaders: Earth surface, clouds, atmosphere, Moon
- Skyfield/                    # ephemeris data (de430t.bsp)
- Textures/                    # Earth textures, nightlights, topography
- install_blender_packages.py  # helper to install packages into Blender's Python
- README.md
```

## Citation

If you use DTE, the curated dataset or the benchmark, cite the paper:

```bibtex
@inproceedings{issitt2027dte,
  author    = {Issitt, Arianna and White, Ryan T.},
  title     = {A Digital Twin Benchmark for Explainable and Robust Autonomous Space Perception: With Physically-Based Rendering, {BRDF} Materials, and Ephemeris-Driven Illumination},
  booktitle = {AIAA SCITECH 2027 Forum},
  year      = {2027}
}
```

`CITATION.cff` carries the same reference in machine-readable form.

## License

The code in this repository is released under the Apache License 2.0; see [LICENSE](LICENSE). The curated dataset, https://huggingface.co/datasets/aissitt/dte-curated-v1, is released separately under the Creative Commons Attribution 4.0 International license (CC BY 4.0).
