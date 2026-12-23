"""Build GPU4PySCF 1.7.6 for CUDA 12 with MSVC and install it into a Windows environment.

GPU4PySCF publishes Linux wheels only. CUDA on Windows requires MSVC, so this
script applies the small source changes MSVC needs and builds the libraries the
study uses. It requires the CUDA 12 toolkit, Visual Studio 2019 Build Tools,
cmake, ninja and git. Exchange-correlation terms are evaluated by the CPU libxc
in the PySCF build through GPU4PySCF's existing fallback.
"""

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import urllib.request

VERSION = "1.7.6"
URL = f"https://github.com/pyscf/gpu4pyscf/archive/refs/tags/v{VERSION}.tar.gz"
SHA256 = "0baa7d921b583cde189a0c27695eea5efeb032d80ebe88c02d3c070429ec3154"
DISTRIBUTION = "gpu4pyscf-cuda12x"
CUDA_ROOT = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0")
VCVARS = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat")

CMAKE_HEADER = """project (gpu4pyscf C CXX CUDA)
set(CMAKE_SHARED_LIBRARY_PREFIX lib)
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR})
add_compile_definitions(_USE_MATH_DEFINES NOMINMAX _CRT_SECURE_NO_WARNINGS)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=/Zc:__cplusplus")"""

# Exact replacements; each must match exactly once in the LF-normalized source.
PATCHES = {
    "gpu4pyscf/lib/CMakeLists.txt": [
        ("project (gpu4pyscf C CXX CUDA Fortran)", CMAKE_HEADER),
        ('set(CMAKE_C_FLAGS "-Wall ${CMAKE_C_FLAGS}")', ""),
        ("add_subdirectory(sem)\n", ""),
    ],
    "gpu4pyscf/lib/gint/gint.h": [
        ("#include <stddef.h>\n", "#include <stddef.h>\n#include <stdint.h>\n"
         "#if defined(_MSC_VER) && !defined(__CUDACC__)\n#define __restrict__ __restrict\n#endif\n"),
    ],
    "gpu4pyscf/lib/gdft/libxc.cu": [("#include <dlfcn.h>\n", "")],
    "gpu4pyscf/lib/gint/j_engine_matrix_reorder.c": [
        ("double D_hermite[(l + 1) * (l + 2) * (l + 3) / 6];",
         "double *D_hermite = malloc(sizeof(double) * ((l + 1) * (l + 2) * (l + 3) / 6));"),
        ("                                = D_hermite[i_t];\n                        }\n",
         "                                = D_hermite[i_t];\n                        }\n                free(D_hermite);\n"),
    ],
    "gpu4pyscf/lib/cusolver.py": [('import ctypes\nfrom ctypes.util import find_library\n', 'import ctypes\nimport os\nfrom ctypes.util import find_library\n'), ("libcusolver = find_library('cusolver')\nlibcusolver = ctypes.CDLL(libcusolver)\n", "libcusolver = ctypes.CDLL(os.path.join(os.environ['CUDA_PATH'], 'bin', 'cusolver64_11.dll'))\n")],
    "gpu4pyscf/lib/cublas.py": [('import ctypes\nfrom cupy.cuda import device\n', 'import ctypes\nimport os\nfrom cupy.cuda import device\n'), ("libcublas = ctypes.CDLL('libcublas.so')\n", "libcublas = ctypes.CDLL(os.path.join(os.environ['CUDA_PATH'], 'bin', 'cublas64_12.dll'))\n")],
    "gpu4pyscf/lib/cutensor.py": [('from gpu4pyscf.lib import logger\n\ntry:\n    import cupy_backends.cuda.libs.cutensor  # NOQA\n',
        "from gpu4pyscf.lib import logger\n\nimport os, site\nos.add_dll_directory(os.path.join(os.environ['CUDA_PATH'], 'bin'))\nfor _folder in site.getsitepackages():\n    if os.path.isdir(os.path.join(_folder, 'cutensor', 'bin')):\n        os.add_dll_directory(os.path.join(_folder, 'cutensor', 'bin'))\n\ntry:\n    import cupy_backends.cuda.libs.cutensor  # NOQA\n")],
    "gpu4pyscf/dft/libxc.py": [
        ("_libxc.xc_version_string.restype = ctypes.c_char_p\n"
         "__version__ = _libxc.xc_version_string().decode() + ' (CUDA)'\n",
         "if _libxc is None:\n    __version__ = 'CPU libxc fallback'\n    XC_IDS = np.zeros(0, dtype=np.int32)\n    XC_CODES = {}\n"
         "else:\n    _libxc.xc_version_string.restype = ctypes.c_char_p\n"
         "    __version__ = _libxc.xc_version_string().decode() + ' (CUDA)'\n"),
    ],
    "gpu4pyscf/dft/numint.py": [
        ("ret = ni_cpu.eval_xc_eff(xc_code, rho.get(), deriv, xctype=xctype)",
         "ret = list(ni_cpu.eval_xc_eff(xc_code, rho.get(), deriv, xctype=xctype))"),
    ],
}


def download(url, target):
    """Download with urllib; if the TLS chain cannot be checked (e.g. a Python whose OpenSSL lacks an intermediate certificate), use the
    curl.exe of Windows, which checks the chain against the Windows certificate store.  The caller verifies the pinned checksum."""
    try:
        with urllib.request.urlopen(url, timeout=120) as response, open(target, "wb") as handle:
            shutil.copyfileobj(response, handle)
    except OSError as error:
        print(f"urllib could not download {url} ({error}); trying curl.exe", flush=True)
        curl = SYSTEM32 / "curl.exe" if "SYSTEM32" in globals() else Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "curl.exe"
        subprocess.run([str(curl), "--fail", "--location", "--silent", "--show-error", "--connect-timeout", "30", "--speed-limit", "10000",
                        "--speed-time", "60", "--retry", "5", "--retry-delay", "10", "--retry-all-errors", "--output", str(target), url], check=True)


def run(command, **options):
    print("+", " ".join(str(part) for part in command), flush=True)
    subprocess.run([str(part) for part in command], check=True, **options)


def remove_tree(path):
    """Delete a build directory, including the read-only object files in Git checkouts."""
    def writable(function, target, _):
        os.chmod(target, stat.S_IWRITE)
        function(target)
    if path.exists():
        shutil.rmtree(path, onerror=writable)


def source_tree(build):
    archive = build / f"gpu4pyscf-{VERSION}.tar.gz"
    if not archive.is_file() or hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        download(URL, archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise SystemExit("GPU4PySCF source does not match its pinned checksum")
    tree = build / f"gpu4pyscf-{VERSION}"
    remove_tree(tree)
    prefix = f"gpu4pyscf-{VERSION}/gpu4pyscf/"
    with tarfile.open(archive) as stream:
        members = [member for member in stream.getmembers() if member.isfile() and member.name.startswith(prefix)]
        stream.extractall(build, members=members)
    for relative, edits in PATCHES.items():
        path = tree / relative
        text = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
        for old, new in edits:
            if text.count(old) != 1:
                raise SystemExit(f"Unexpected GPU4PySCF source in {relative}: {old[:60]!r}")
            text = text.replace(old, new)
        path.write_bytes(text.encode("utf-8"))
    # MSVC's C OpenMP accepts only a previously declared loop variable.
    for relative, expected in (("gvhf-md/md_pairdata.c", 4), ("pbc/sorting.c", 2)):
        path = tree / "gpu4pyscf/lib" / relative
        text = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
        text, count = re.subn(r"(#pragma omp (?:parallel )?for[^\n]*\n)(\s*)for \((int(?:64_t)?) (\w+) = ",
                              r"\3 \4;\n\1\2for (\4 = ", text)
        if count != expected:
            raise SystemExit(f"Unexpected OpenMP loops in {relative}: {count}")
        path.write_bytes(text.encode("utf-8"))
    return tree


def compile_libraries(tree, build, tools, jobs):
    if not VCVARS.is_file() or not (CUDA_ROOT / "bin/nvcc.exe").is_file():
        raise SystemExit("Visual Studio 2019 Build Tools and the CUDA 12.0 toolkit are required")
    binary = build / "cmake"
    remove_tree(binary)
    git = Path(shutil.which("git")).parent
    script = build / "compile.bat"
    script.write_text(
        "@echo off\n"
        f'call "{VCVARS}" >nul\n'
        f'set "PATH=%PATH%;{tools};{git}"\n'
        f'set "CUDA_PATH={CUDA_ROOT}"\n'
        f'cmake -S "{tree / "gpu4pyscf/lib"}" -B "{binary}" -G Ninja -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl '
        "-DCMAKE_CUDA_COMPILER=nvcc -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCHITECTURES=80-real -DBUILD_LIBXC=OFF "
        "-DBUILD_SOLVENT=OFF -DBUILD_CUTLASS=ON -Wno-dev || exit /b 1\n"
        f'cmake --build "{binary}" -j {jobs} || exit /b 1\n', encoding="ascii")
    run(["cmd", "/c", script])


def install(tree, environment):
    site = environment / "Lib/site-packages"
    destination = site / "gpu4pyscf"
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(tree / "gpu4pyscf", destination, ignore=shutil.ignore_patterns("deps", "__pycache__", "tests"))
    information = site / f"{DISTRIBUTION.replace('-', '_')}-{VERSION}.egg-info"
    if information.exists():
        shutil.rmtree(information)
    information.mkdir()
    (information / "PKG-INFO").write_text(f"Metadata-Version: 2.1\nName: {DISTRIBUTION}\nVersion: {VERSION}\n", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--environment", type=Path, default=Path(sys.prefix))
    parser.add_argument("--build-dir", type=Path, default=Path(".bootstrap/gpu4pyscf-build"))
    parser.add_argument("--tools", type=Path, default=Path(r"C:\mingw64\mingw64\bin"),
                        help="Directory that provides cmake and ninja")
    parser.add_argument("--jobs", type=int, default=8)
    arguments = parser.parse_args()
    if os.name != "nt":
        raise SystemExit("This script is only for Windows; use setup.sh elsewhere.")
    build = arguments.build_dir.resolve()
    build.mkdir(parents=True, exist_ok=True)
    tree = source_tree(build)
    compile_libraries(tree, build, arguments.tools, arguments.jobs)
    install(tree, arguments.environment.resolve())
    print(f"GPU4PySCF {VERSION} installed in {arguments.environment.resolve()}")


if __name__ == "__main__":
    main()
