"""Download the Skyfield ephemeris (de430t.bsp) into the repo Skyfield/ folder.

Can run directly, or shell out to a Blender/Python interpreter that has Skyfield
installed via --python.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def do_download(repo_root: Path):
	# import here so it resolves under whichever interpreter ends up running this
	try:
		from skyfield.api import load
	except ModuleNotFoundError:
		print("skyfield is not installed in the current Python environment.")
		print()
		print("Options:")
		print("  1) Run this script using Blender's bundled Python so Skyfield is available there:")
		print("       python download_ephemeris.py --python \"C:\\Path\\To\\Blender\\blender.exe\"")
		print("     This will launch Blender in background and invoke its Python to download the ephemeris.")
		print()
		print("  2) Run this script under a Python interpreter that has Skyfield installed:")
		print("       python download_ephemeris.py --python \"C:\\Path\\To\\python.exe\"")
		print()
		print("  3) Install Skyfield into the current environment and retry:")
		print("       pip install --upgrade pip")
		print("       pip install skyfield")
		print()
		sys.exit(2)

	skyfield_dir = os.path.abspath(os.path.join(str(repo_root), 'Skyfield'))
	os.makedirs(skyfield_dir, exist_ok=True)
	load.directory = skyfield_dir

	print("Downloading ephemeris file (if not cached)...")
	eph = load('de430t.bsp')
	print(json.dumps({"status": "ok", "path": eph.path}))


def run_under_blender(blender_path: Path, repo_root: Path):
	# one-liner to run inside Blender's bundled Python
	repo_repr = repr(str(repo_root))
	pyexpr = (
		"import json,os;"
		"from skyfield.api import load;"
		f"repo_root={repo_repr};"
		"skyfield_dir=os.path.abspath(os.path.join(repo_root,'Skyfield'));"
		"os.makedirs(skyfield_dir,exist_ok=True);"
		"load.directory=skyfield_dir;"
		"eph=load('de430t.bsp');"
		"print(json.dumps({'status':'ok','path':eph.path}))"
	)
	cmd = [str(blender_path), "--background", "--python-expr", pyexpr]
	print("Running Blender to download ephemeris using bundled Python...")
	res = subprocess.run(cmd, capture_output=True, text=True)
	if res.returncode != 0:
		print("Blender run failed. stdout:\n", res.stdout)
		print("stderr:\n", res.stderr)
		raise RuntimeError("Blender failed to execute the download expression")

	# pull the status JSON out of Blender's stdout (last matching line)
	for line in res.stdout.splitlines()[::-1]:
		line = line.strip()
		if line.startswith('{') and 'status' in line:
			try:
				data = json.loads(line)
				print(json.dumps(data))
				return
			except Exception:
				break
	# fallback: dump raw stdout
	print(res.stdout)


def run_under_python(python_path: Path, script_path: Path):
	# re-run this script under the given python with --local-run
	cmd = [str(python_path), str(script_path), '--local-run']
	print(f"Running {script_path.name} under {python_path}...")
	res = subprocess.run(cmd, capture_output=True, text=True)
	if res.returncode != 0:
		print("Subprocess failed. stdout:\n", res.stdout)
		print("stderr:\n", res.stderr)
		raise RuntimeError("Target Python failed to execute download script")
	print(res.stdout)


def parse_args():
	p = argparse.ArgumentParser(description='Download Skyfield ephemeris into the repo Skyfield folder.')
	p.add_argument('--python', '-p', help='Path to Blender executable or to a Python executable to run the download under')
	p.add_argument('--local-run', action='store_true', help=argparse.SUPPRESS)
	return p.parse_args()


def main():
	args = parse_args()
	repo_root = Path(__file__).resolve().parent.parent

	if args.local_run:
		# already under the target interpreter
		do_download(repo_root)
		return

	if not args.python:
		# run under the current interpreter
		do_download(repo_root)
		return

	target = Path(args.python)
	if not target.exists():
		print(f"Provided path does not exist: {target}")
		sys.exit(2)

	# directory given: hunt for a usable executable inside it
	if target.is_dir():
		# prefer a python.exe
		python_matches = list(target.rglob('python.exe'))
		if python_matches:
			chosen = python_matches[0]
			try:
				run_under_python(chosen, Path(__file__))
				return
			except Exception as e:
				print(f"Error running under discovered python {chosen}: {e}")
				sys.exit(4)

		# else fall back to a blender.exe
		blender_matches = list(target.rglob('blender.exe'))
		if blender_matches:
			chosen = blender_matches[0]
			try:
				run_under_blender(chosen, repo_root)
				return
			except Exception as e:
				print(f"Error running under discovered blender {chosen}: {e}")
				sys.exit(3)

		print(f"No python.exe or blender.exe found under directory: {target}")
		print("Please point --python to the Blender install folder or to a python.exe inside it.")
		sys.exit(5)

	# file given: is it Blender or Python?
	name = target.name.lower()
	if 'blender' in name:
		try:
			run_under_blender(target, repo_root)
		except Exception as e:
			print(f"Error: {e}")
			sys.exit(3)
	elif name.startswith('python') or name == 'python.exe':
		try:
			run_under_python(target, Path(__file__))
		except Exception as e:
			print(f"Error: {e}")
			sys.exit(4)
	else:
		print(f"Provided file does not look like Blender or Python executable: {target}")
		print("If this is a Blender install directory, pass that directory instead and the script will search for the correct executable.")
		sys.exit(6)


if __name__ == '__main__':
	main()
