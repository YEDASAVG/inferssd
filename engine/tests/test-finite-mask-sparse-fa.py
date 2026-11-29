# SPDX-License-Identifier: Apache-2.0
"""Build/run the finite-mask FLASH_ATTN_EXT numeric cases in a disposable directory.

CUDA validation (after building test-backend-ops separately):
  python3 engine/tests/test-finite-mask-sparse-fa.py --binary /path/to/test-backend-ops --backend CUDA0
The default CPU run validates the reference fixtures, not CUDA execution.
"""
import argparse
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile


def run(argv, cwd):
    print(f"argv={argv!r} cwd={str(cwd)!r}", flush=True)
    result = subprocess.run(argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, timeout=1200)
    print(result.stdout, end="", flush=True)
    if result.returncode:
        raise RuntimeError(f"returncode={result.returncode}")
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=pathlib.Path)
    parser.add_argument("--backend", default="CPU")
    args = parser.parse_args()
    root = pathlib.Path(__file__).resolve().parents[2]
    scratch = root.parent / "evidence"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="finite-mask-fa-", dir=scratch) as tmp:
        binary = args.binary
        if binary is None:
            if args.backend != "CPU":
                parser.error("CUDA checks require --binary from the separate CUDA validation build")
            cmake = [shutil.which("cmake")] if shutil.which("cmake") else [sys.executable, "-m", "cmake"]
            run(cmake + ["-S", str(root), "-B", tmp, "-DGGML_CUDA=OFF", "-DGGML_METAL=OFF",
                         "-DGGML_BLAS=OFF", "-DLLAMA_BUILD_TESTS=ON", "-DLLAMA_BUILD_EXAMPLES=OFF",
                         "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_BUILD_TOOLS=OFF"], root)
            run(cmake + ["--build", tmp, "--target", "test-backend-ops", "--parallel", "4"], root)
            binary = pathlib.Path(tmp) / "bin" / "test-backend-ops"
        output = run([str(binary.resolve()), "test", "-b", args.backend, "-o", "FLASH_ATTN_EXT",
                      "-p", "n_kv_max=[1-9][0-9]*", "--output", "console"], root)
        # The backend tester historically succeeds with zero supported cases. Require all nine.
        summaries = re.findall(r"(\d+)/(\d+) tests passed", output)
        if ("not supported" in output.lower() or not summaries or
                not any(int(ok) == 9 and int(total) == 9 for ok, total in summaries)):
            raise RuntimeError("expected nine executed, supported numeric cases")
        print("finite-mask numeric cases: 9/9 executed; backend=" + args.backend)


if __name__ == "__main__":
    main()
