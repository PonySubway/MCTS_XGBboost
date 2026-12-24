"""Isolate an XGBoost 2.1.4 Windows DLL with the matching Python package."""

import argparse
from importlib.metadata import distribution
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dll", type=Path)
    parser.add_argument("mingw_bin", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    installed = distribution("xgboost")
    if installed.version != "2.1.4":
        raise RuntimeError("Packaging requires the installed XGBoost 2.1.4 Python wrapper")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    stage = output / "stage"
    package = stage / "xgboost"
    shutil.copytree(installed.locate_file("xgboost"), package, ignore=shutil.ignore_patterns("__pycache__"))
    metadata = f"xgboost-{installed.version}.dist-info"
    shutil.copytree(installed.locate_file(metadata), stage / metadata, ignore=shutil.ignore_patterns("RECORD"))
    native = package / "lib"
    shutil.copy2(args.dll, native / "xgboost.dll")
    for runtime in ("libstdc++-6.dll", "libgcc_s_seh-1.dll", "libgomp-1.dll", "libwinpthread-1.dll", "libdl.dll"):
        shutil.copy2(args.mingw_bin / runtime, native / runtime)
    subprocess.run([sys.executable, "-B", "-m", "wheel", "pack", str(stage), "--dest-dir", str(output)], check=True)
    wheel, = output.glob("*.whl")
    subprocess.run([sys.executable, "-B", "-m", "pip", "install", "--no-index", "--no-deps", "--no-compile",
                    "--target", str(output / "site"), str(wheel)], check=True)


if __name__ == "__main__":
    main()
