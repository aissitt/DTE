# DTE benchmark

Reference-result pipeline for the curated DTE dataset: the official split, the YOLO detection and segmentation baselines, performance retention, PEEK explanation stability, HLoc Structure from Motion and 3D Gaussian Splatting. Every table of reference results is produced by `run_all.sh` and printed by `scripts/tables.py`.

## Layout

```
config.sh          shared settings, sourced by every job
run_all.sh         submits the whole pipeline as dependent SLURM jobs
split/             official split, scene paths relative to the dataset root
scripts/           Python for every phase; common.py holds paths, cameras and the class scheme
slurm/             one sbatch file per phase
hloc/run.py        HLoc driver (retrieval, matching, mapping with fallbacks, transforms export)
hloc/hloc-1252817.patch   changes to Hierarchical-Localization at commit 1252817
```

## Requirements

- The curated dataset from https://huggingface.co/datasets/aissitt/dte-curated-v1, unpacked so that `<root>/physical/{train,test}`, `<root>/heuristic/{train,test}` and `<root>/robustness/<tag>` hold the scene folders listed in `split/`:

  ```sh
  hf download aissitt/dte-curated-v1 --repo-type dataset --local-dir dte_curated_v1
  cd dte_curated_v1 && sha256sum -c SHA256SUMS && find . -name '*.tar' -execdir tar -xf {} \; -delete
  ```

- SLURM with GPU nodes. The YOLO, PEEK, HLoc and 3DGS jobs each need one GPU.
- Three conda environments, named by `YOLO_ENV`, `HLOC_ENV` and `GS_ENV`. The versions used for the reference results are:

  | Environment | Default name | Packages |
  |---|---|---|
  | YOLO, PEEK, tables | `yolo_bench` | Python 3.11, torch 2.4.1 (CUDA 12.1), ultralytics 8.4.21, pycocotools 2.0.11, numpy 1.26.4, pandas, scipy, opencv-python |
  | HLoc | `hloc` | Python 3.10, torch 2.8.0, pycolmap 3.12.6, kornia 0.8.1, h5py, numpy 1.26.4, pandas, scipy |
  | 3DGS | `3dgs_cu124` | Python 3.10, torch 2.6.0 (CUDA 12.4), the gaussian-splatting requirements, lpips, plyfile |

- Three external checkouts:

  | Variable | Repository | Commit |
  |---|---|---|
  | `HLOC_REPO` | https://github.com/cvg/Hierarchical-Localization | `1252817`, with `hloc/hloc-1252817.patch` applied |
  | `GS_REPO` | https://github.com/graphdeco-inria/gaussian-splatting | `54c035f`, submodules as pinned there |
  | `PEEK_REPO` | https://github.com/Kenzie-Meni/PEEK | `f4028e9` |

  ```sh
  git clone https://github.com/cvg/Hierarchical-Localization && cd Hierarchical-Localization
  git checkout 1252817 && git apply /path/to/DTE/benchmark/hloc/hloc-1252817.patch
  ```

  The patch passes the mapper options in `slurm/hloc.sbatch` through to pycolmap, which drops them otherwise. It also loads images in a single process, and fills in keypoint scales and orientations for matchers that need them.

## Configuration

Every job sources `config.sh`. The variables it reads are:

| Variable | Meaning | Default |
|---|---|---|
| `BENCH_DIR` | this folder (set by `run_all.sh`) | required for single jobs |
| `DTE_DATA` | curated dataset root | required |
| `DTE_BENCH_WORK` | where every output goes | `$DTE_DATA/baselines` |
| `CONDA_ROOT` | conda installation | `conda info --base` |
| `YOLO_ENV`, `HLOC_ENV`, `GS_ENV` | environment names | `yolo_bench`, `hloc`, `3dgs_cu124` |
| `HLOC_REPO`, `GS_REPO`, `PEEK_REPO` | external checkouts | required by their phases |
| `GPU_PARTITION`, `CPU_PARTITION` | partitions for GPU and CPU jobs | scheduler default |
| `SBATCH_GPU_EXTRA`, `SBATCH_CPU_EXTRA` | further sbatch options | empty |
| `START_DELAY` | seconds each job waits before reading code | 0 |
| `BENCH_SITE` | a shell file sourced first, for cluster settings | none |

A site file keeps cluster settings out of the commands. It may also define `site_env`, which runs after each conda activation and receives the environment name:

```sh
CONDA_ROOT=/opt/miniforge3
export HLOC_REPO=/opt/src/Hierarchical-Localization GS_REPO=/opt/src/gaussian-splatting PEEK_REPO=/opt/src/PEEK
GPU_PARTITION=gpu
CPU_PARTITION=cpu
site_env() {
  [ "$1" = "3dgs_cu124" ] && export CUDA_HOME=/usr/local/cuda-12.4
}
```

## Running everything

```sh
export DTE_DATA=/data/dte_curated_v1 BENCH_SITE=$HOME/bench_site.sh
RADIUS=3.5587181681049147 bash benchmark/run_all.sh
```

`RADIUS` is the bounding radius of the test spacecraft (Sentinel-6) in metres, used to initialize the point cloud for 3DGS from ground-truth poses. `run_all.sh` refuses to start while earlier outputs exist in `DTE_BENCH_WORK`; `CLEAN=1` deletes them first. `SEEDS` (default `7 8 9`), `HLOC_RUNS` (default 5) and `GS_REPS` (default 3) set the repetitions. Logs go to `$DTE_BENCH_WORK/logs`.

The jobs, in dependency order:

1. `build_data`: checks that the complete scenes are exactly the official split, writes the manifests and builds the YOLO datasets and the test index.
2. `yolo_train` and `eval_yolo` for each seed, regime and task (12 trainings).
3. `peek_stability`: regime and phase pairs for every model, distance pairs for the first seed, and a seed-reference pair between the first two seeds.
4. `hloc` on the 12 test scenes and `hloc_post` (scoring and 3DGS preparation), once per HLoc run. After run 1, `launch_3dgs_hloc` trains 3DGS on the scenes with at least 50 registered frames.
5. `gt_colmap`, then `train_3dgs` from ground-truth poses on all 12 test scenes, once per repeat.
6. `tables`: retention per seed, the seed tables, the PEEK summary, and `results/tables.txt`.

The 3DGS jobs on HLoc poses are submitted from inside a job, so `tables` does not wait for them. Run it again when they finish:

```sh
BENCH_DIR=$PWD/benchmark sbatch --output=tables.%j.out benchmark/slurm/tables.sbatch
```

Each phase can also be submitted on its own with the variables at the top of its sbatch file, for example:

```sh
BENCH_DIR=$PWD/benchmark REGIME=physical TASK=det SEED=7 sbatch benchmark/slurm/yolo_train.sbatch
```

## Outputs

```
manifests/                 scene lists with absolute paths, scene_index.csv
yolo/                      YOLO datasets (<regime>/<det|seg>/{train,val}) and test_index.csv
yolo_runs/                 trainings, <regime>_<task>_s<seed>
hloc/run<i>/               HLoc and COLMAP outputs, <regime>/<scene>
splat/3dgs/                3DGS from HLoc run 1
splat/3dgs_gt_rep<i>/      3DGS from ground-truth poses
results/yolo/              per-model mAP for every subset of the test index, predictions
results/peek/              per-model PEEK pair statistics
results/                   hloc_metrics_run<i>.csv, 3dgs_gt_metrics_rep<i>.csv, 3dgs_metrics.csv,
                           retention_s<seed>.csv, yolo_seed_table.csv, retention_seed_table.csv,
                           peek_stability.csv, tables.txt
```

## Protocol

- Split: train on Jason-1, Clementine, ICESat and ICESat-2 (24 scenes per regime), test on Sentinel-6 (6 scenes per regime). The perturbation set holds Sentinel-6 NMC LVLH-fixed at 1.5 and 2 times the standoff and at start times shifted by three and six months.
- YOLO data pools the chaser and the four monitoring cameras. Validation is a contiguous 10% block of each scene and camera sequence of the training split.
- Classes: `antenna, body, instrument, solar, startracker, thruster`. mAP averages the classes that have test ground truth. Per-class AP@0.5 is written alongside.
- YOLO26s from scratch at 640 px, 500 epochs with patience 50, no augmentation. Detection uses MuSGD with lr0 0.01 and batch 32; segmentation uses Adam with lr0 0.001 and batch 16. Seeds 7, 8 and 9.
- Scoring: pycocotools mAP@0.5 and mAP@0.5:0.95 (confidence 0.001, NMS IoU 0.6, 100 detections) on every subset of the test index: all, viewpoint, camera, orbit, attitude, and their combinations. Segmentation is scored as full-resolution masks.
- Retention: perturbed mAP@0.5 over baseline mAP@0.5 for the physics-grounded-trained models. The baseline is Sentinel-6 NMC LVLH-fixed physics-grounded. Axes are distance, solar phase, attitude (NMC tumbles) and orbit (V-bar LVLH-fixed).
- PEEK: for image pairs with identical chaser-to-spacecraft geometry, S_map is the mean spatial correlation of the per-layer PEEK maps and S_RVC is one minus the Jensen-Shannon divergence of the relative variance contributions. Pair sets are regime, solar phase, distance and seed.
- HLoc on each test scene's chaser images: SuperPoint (aachen), mutual nearest-neighbour matching, NetVLAD retrieval with 30, 60 and 100 pairs as fallbacks, and the mapper options in `slurm/hloc.sbatch`. Metrics are computed on the largest model: registered fraction, rotation error after Sim(3) and after rotation-only alignment to the ground-truth camera-to-body poses, relative rotation error between consecutive frames, and relative ATE.
- 3DGS: every 8th frame held out, 30000 iterations, PSNR, SSIM and LPIPS on the held-out frames. From HLoc poses, scenes need at least 50 registered frames. From ground-truth poses, the point cloud is initialized uniformly in a sphere of 1.1 times `RADIUS`.

Every job prints the md5 of the code and inputs it uses and deletes its own previous outputs before writing.
