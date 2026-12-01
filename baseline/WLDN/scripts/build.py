"""Compile the WLDN candidate-compression extension in the active environment."""

import os
from pathlib import Path
import subprocess
import sysconfig

import pybind11
from baseline.WLDN.model.bond_order.data import OUT


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve().parents[1] / "model/bond_order/compress.cpp"
    binary = OUT / ("wldn_compress" + sysconfig.get_config_var("EXT_SUFFIX"))
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-I" + pybind11.get_include(),
            "-I" + sysconfig.get_path("include"),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    print(binary)


if __name__ == "__main__":
    main()
