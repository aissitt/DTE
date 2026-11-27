#!/usr/bin/env python3
r"""Install Python packages into Blender's bundled Python (or any Python executable).

Point --python at either a Blender executable (we query it for its bundled Python)
or a Python interpreter directly.

Usage:
    python install_blender_packages.py --python C:\path\to\blender.exe
    python install_blender_packages.py --python C:\Python311\python.exe

On Windows, run from an elevated prompt if installing to a protected location.
"""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

DEFAULT_PACKAGES = ["skyfield", "matplotlib", "scikit-learn", "numpy", "OpenEXR", "opencv-python", "pycocotools", "pandas",
                    "imageio", "imageio-ffmpeg", "jsonschema"]
SCIKIT_ALIASES = {"scikit": "scikit-learn", "scikit-learn": "scikit-learn"}


def run(cmd, check=True, capture_output=False):
    if isinstance(cmd, (list, tuple)):
        pass
    else:
        cmd = shlex.split(cmd)
    return subprocess.run(cmd, check=check, capture_output=capture_output, text=True)


def resolve_python_executable(path_str: str) -> Path:
    """Resolve a blender.exe or python.exe path to the Python interpreter to install into.

    For a Blender executable, query it for its bundled Python.
    """
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"Provided path does not exist: {path_str}")

    name = p.name.lower()
    if "blender" in name:
        print(f"Detected Blender executable at {p}. Querying for bundled Python... ")
        try:
            # run Blender headless and have it print sys.executable as JSON
            cmd = [str(p), "--background", "--python-expr", "import sys, json; print(json.dumps({'python': sys.executable}))"]
            res = run(cmd, check=True, capture_output=True)
            out = res.stdout.strip()
            # Blender is noisy; scan from the end for our JSON line
            for line in out.splitlines()[::-1]:
                line = line.strip()
                if line.startswith("{") and "python" in line:
                    data = json.loads(line)
                    py = Path(data.get("python"))
                    if py.exists():
                        print(f"-> Found bundled python: {py}")
                        return py
            raise RuntimeError("Could not parse Blender output to locate bundled python executable")
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to run Blender to query python: {e}\nstdout:\n{e.stdout}\nstderr:\n{e.stderr}")
    else:
        # already a python executable
        return p


def ensure_pip(python_exe: Path):
    try:
        run([str(python_exe), "-m", "pip", "--version"], check=True, capture_output=True)
        return
    except subprocess.CalledProcessError:
        print("pip not found in the target Python; bootstrapping with ensurepip...")
        try:
            run([str(python_exe), "-m", "ensurepip", "--upgrade"], check=True)
            run([str(python_exe), "-m", "pip", "install", "--upgrade", "pip"], check=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to install pip into target Python: {e}")


def install_packages(python_exe: Path, packages):
    ensure_pip(python_exe)
    pkgs_to_install = [SCIKIT_ALIASES.get(p, p) for p in packages]
    if pkgs_to_install:
        cmd = [str(python_exe), "-m", "pip", "install", "--no-cache-dir"] + pkgs_to_install
        print("Installing from PyPI:", pkgs_to_install)
        run(cmd, check=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Install packages into Blender's Python or any Python executable.")
    parser.add_argument("--python", "-p", required=True,
                        help="Path to Blender executable or to a Python executable")
    parser.add_argument("--packages", "-k", nargs="*", default=DEFAULT_PACKAGES,
                        help=f"List of packages to install (default: {', '.join(DEFAULT_PACKAGES)})")
    parser.add_argument("--prefix", help="Optional prefix path to pass to pip (useful to install into Blender's Python dir)")
    parser.add_argument("--only-binary", action="store_true",
                        help="Pass --only-binary=:all: to pip to prefer prebuilt binary wheels")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be installed, don't run pip")
    parser.add_argument("--scikit", choices=["scikit-learn", "scikit-image"], default="scikit-learn",
                        help="Which 'scikit' package to install if user supplied the alias 'scikit' (default: scikit-learn)")
    return parser.parse_args()


def main():
    args = parse_args()

    # expand the "scikit" alias
    pkgs = []
    for p in args.packages:
        if p == "scikit":
            pkgs.append(args.scikit)
        else:
            pkgs.append(p)

    try:
        python_exe = resolve_python_executable(args.python)
    except Exception as e:
        print(f"Error resolving python executable: {e}")
        sys.exit(2)

    print(f"Using Python executable: {python_exe}")
    print(f"Packages to install: {pkgs}")
    if args.prefix:
        print(f"pip prefix: {args.prefix}")
    if args.only_binary:
        print("pip: only-binary enabled (will prefer wheels)")

    if args.dry_run:
        print("Dry run requested; exiting before making changes.")
        return

    try:
        def _install(python_exe_inner, packages_inner):
            ensure_pip(python_exe_inner)
            pkgs_to_install_inner = [SCIKIT_ALIASES.get(p, p) for p in packages_inner]
            if pkgs_to_install_inner:
                cmd = [str(python_exe_inner), "-m", "pip", "install", "--no-cache-dir"]
                if args.only_binary:
                    cmd += ["--only-binary", ":all:"]
                if args.prefix:
                    cmd += ["--prefix", args.prefix]
                cmd += pkgs_to_install_inner
                print("Running:", " ".join(cmd))
                run(cmd, check=True)

        _install(python_exe, pkgs)
    except subprocess.CalledProcessError as e:
        print("pip failed:\n", e)
        sys.exit(3)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(4)

    print("All requested packages installed (or were already present).")


if __name__ == "__main__":
    main()
