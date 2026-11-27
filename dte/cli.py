"""dte: check, preview and launch DTE runs without opening Blender.

    dte check   CONFIG [--set k=v ...] [--show]   merged config, errors and warnings
    dte preview CONFIG [--set k=v ...] [--plot P] frames, eclipse, images, range, target pixels
    dte init    {inspection,turntable,ephemeris} DIR
    dte render  CONFIG [--dry-run]                run headless Blender on this machine
    dte scene   CONFIG -o SCENE.blend [--frames N] build the keyframed scene and save it, no render
    dte still   CONFIG --frame K [--scale S]      render one low-resolution chaser frame
    dte addon   [-o FILE]                         write the Blender sidebar add-on for this checkout
    dte sbatch  CONFIG --partition P --time T     write an sbatch file for the same command
    dte doctor  [--blender-python]                environment and asset checks
    dte form    [-o FILE]                         write the HTML config builder
    dte schema                                    the config schema as JSON
"""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

from . import form, launch, lint, preview, schema
from .config import merge, parse_set

COLOR = {"ERROR": "\033[31m", "WARN": "\033[33m", "INFO": "\033[2m"}


def _paint(level, text, tty):
    return f"{COLOR[level]}{text}\033[0m" if tty else text


def _merged(args):
    return merge(args.config, parse_set(args.set))


def _report(findings, tty):
    for f in findings:
        print(_paint(f["level"], f"{f['level']:<5}", tty), f"[{f['rule']}]", f["message"])
    n_err = sum(f["level"] == "ERROR" for f in findings)
    n_warn = sum(f["level"] == "WARN" for f in findings)
    print(f"{n_err} error(s), {n_warn} warning(s)")
    return n_err


def cmd_check(args):
    m = _merged(args)
    tty = sys.stdout.isatty()
    if args.show:
        sch = schema.build()
        w = max(len(k) for k in m.config)
        for k in sorted(m.config, key=lambda k: (k not in sch["properties"], k)):
            print(f"{k:<{w}}  {json.dumps(m.config[k])[:70]:<70}  {m.source.get(k, '')}")
        print()
    findings = lint.run(m)
    if args.json:
        print(json.dumps(findings, indent=2))
        return 1 if any(f["level"] == "ERROR" for f in findings) else 0
    return 1 if _report(findings, tty) else 0


def cmd_preview(args):
    m = _merged(args)
    s = preview.summarize(m.config)
    print(preview.format_summary(s))
    if args.plot:
        if "_pos" not in s:
            print("no trajectory to plot for this pattern")
        else:
            preview.plot(s, m.config, args.plot)
            print(f"plot: {args.plot}")
    findings = [f for f in lint.run(m) if f["level"] != "INFO"]
    if findings:
        print()
        _report(findings, sys.stdout.isatty())
    return 0


def cmd_init(args):
    path = launch.write_starter(args.kind, args.dir)
    print(f"wrote {path}; check it with: dte check {path}")
    return 0


def _gate(args):
    m = merge(args.config)
    errs = [f for f in lint.run(m) if f["level"] == "ERROR"]
    if errs and not args.force:
        _report(errs, sys.stderr.isatty())
        print("fix the errors or pass --force", file=sys.stderr)
        return False
    return True


def cmd_render(args):
    cmd = launch.blender_command(args.config, extra=args.blender_args)
    print(" ".join(cmd))
    if args.dry_run or not _gate(args):
        return 0 if args.dry_run else 1
    return subprocess.call(cmd)


def _run_preview(args, cmd):
    print(" ".join(shlex.quote(c) for c in cmd))
    if args.dry_run or not _gate(args):
        return 0 if args.dry_run else 1
    return subprocess.call(cmd, env=launch.blender_env(cmd[0]))


def cmd_scene(args):
    try:
        cmd = launch.scene_command(args.config, args.out, args.frames)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    rc = _run_preview(args, cmd)
    if rc == 0 and not args.dry_run:
        print(f"scene: {Path(args.out).resolve()}")
    return rc


def cmd_still(args):
    out = Path(args.out_dir or Path(args.config).resolve().parent / "dte_still")
    try:
        cmd, name = launch.still_command(args.config, args.frame, out, args.scale, args.monitoring)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    rc = _run_preview(args, cmd)
    if rc == 0 and not args.dry_run:
        img, _ = launch.find_still(out, name)
        if img is None:
            print(f"no {name} under {out}; the frame may fall in an eclipse cut", file=sys.stderr)
            return 1
        print(f"still: {img}")
    return rc


def cmd_addon(args):
    from . import addon
    path = addon.write(args.out)
    print(f"wrote {path}; in Blender: Edit > Preferences > Add-ons > Install from Disk")
    return 0


def cmd_sbatch(args):
    if not _gate(args):
        return 1
    text = launch.sbatch_script(args.config, args.partition, args.time, args.mem, args.cpus, args.log_dir,
                                args.job_name, args.blender_args, args.settle)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
        print(f"wrote {args.out}; submit with: sbatch {args.out}")
    else:
        print(text, end="")
    return 0


def cmd_doctor(args):
    m = merge(args.config) if args.config else merge()
    ok_all = True
    for ok, label, detail in launch.doctor(m.config, args.blender_python):
        ok_all &= ok
        print(f"{'ok ' if ok else 'FAIL'}  {label:<24} {detail}")
    return 0 if ok_all else 1


def cmd_form(args):
    html = form.render(fragment=args.fragment)
    with open(args.out, "w") as f:
        f.write(html)
    print(f"wrote {args.out} ({len(html) // 1024} KB); open it in a browser")
    return 0


def cmd_schema(args):
    print(schema.dumps())
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dte", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def with_config(p, required=True):
        p.add_argument("config", nargs=None if required else "?", help="overlay config.json (repo config is the base)")
        p.add_argument("--set", action="append", metavar="KEY=VALUE",
                       help="override a key, as a CLI flag would; VALUE is JSON when it parses")

    p = sub.add_parser("check", help="merged config, schema errors and lint warnings")
    with_config(p)
    p.add_argument("--show", action="store_true", help="print every merged value and the layer it came from")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("preview", help="frames, eclipse, images, range and target size, without Blender")
    with_config(p)
    p.add_argument("--plot", metavar="PNG")
    p.set_defaults(fn=cmd_preview)

    p = sub.add_parser("init", help="write a starter overlay config")
    p.add_argument("kind", choices=sorted(launch.STARTERS))
    p.add_argument("dir")
    p.set_defaults(fn=cmd_init)

    for name, fn, hlp in (("render", cmd_render, "run headless Blender here"),
                          ("sbatch", cmd_sbatch, "write an sbatch script for the render")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("config")
        p.add_argument("--force", action="store_true", help="run even when the check reports errors")
        p.add_argument("blender_args", nargs="*", help="extra run.py flags after --, e.g. -- --frame_chunk_start 0")
        p.set_defaults(fn=fn)
    sub.choices["render"].add_argument("--dry-run", action="store_true")
    sb = sub.choices["sbatch"]
    sb.add_argument("--partition", required=True)
    sb.add_argument("--time", required=True, help="e.g. 12:00:00; set it well above the expected runtime")
    sb.add_argument("--mem", default="8G")
    sb.add_argument("--cpus", type=int, default=8)
    sb.add_argument("--log-dir")
    sb.add_argument("--job-name")
    sb.add_argument("--settle", type=int, default=120, metavar="SECONDS",
                    help="wait before starting so a node's NFS cache sees recently edited code (0 to skip)")
    sb.add_argument("-o", "--out")

    p = sub.add_parser("scene", help="build the keyframed scene and save it as a .blend, without rendering")
    p.add_argument("config")
    p.add_argument("-o", "--out", required=True, metavar="SCENE.blend")
    p.add_argument("--frames", type=int, help="keyframe only the first N frames (default: all)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true", help="run even when the check reports errors")
    p.set_defaults(fn=cmd_scene)

    p = sub.add_parser("still", help="render one low-resolution chaser frame")
    p.add_argument("config")
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--scale", type=float, default=0.5, help="fraction of the configured resolution")
    p.add_argument("--monitoring", action="store_true", help="also render the monitoring cameras")
    p.add_argument("--out-dir", help="emptied first (default: dte_still next to the config)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true", help="run even when the check reports errors")
    p.set_defaults(fn=cmd_still)

    p = sub.add_parser("addon", help="write the Blender sidebar add-on for this checkout")
    p.add_argument("-o", "--out", default="dte_blender_addon.py")
    p.set_defaults(fn=cmd_addon)

    p = sub.add_parser("doctor", help="environment and asset checks")
    p.add_argument("config", nargs="?")
    p.add_argument("--blender-python", action="store_true", help="also check the packages in Blender's Python")
    p.set_defaults(fn=cmd_doctor)

    p = sub.add_parser("form", help="write the HTML config builder for this checkout")
    p.add_argument("-o", "--out", default="dte_config_builder.html")
    p.add_argument("--fragment", action="store_true", help="page body only, for hosts that add their own document")
    p.set_defaults(fn=cmd_form)

    p = sub.add_parser("schema", help="print the config schema (JSON Schema 2020-12)")
    p.set_defaults(fn=cmd_schema)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
