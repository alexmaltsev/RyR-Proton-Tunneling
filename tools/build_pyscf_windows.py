"""Build the pinned PySCF from source with MinGW-w64 and install it into a Windows environment.

PySCF publishes no Windows wheels, but its C libraries compile under MinGW-w64.
This script is run by `setup.ps1 cpu`; it needs gcc, g++, cmake, ninja and git.
libxcfun is left out: the study uses libxc functionals only, and its upstream
patch step cannot run under cmd.exe.
"""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

PYSCF_VERSION = "2.14.0"
OPENBLAS_VERSION = "0.3.34"
OPENBLAS_URL = (f"https://github.com/OpenMathLib/OpenBLAS/releases/download/v{OPENBLAS_VERSION}/"
                f"OpenBLAS-{OPENBLAS_VERSION}-x64.zip")
OPENBLAS_SHA256 = "e9cb6134541f36c27346d5fc5995652f060fba227cebbbabcbda5a5a44d7c76b"
SYSTEM32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"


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


def find_mingw(explicit):
    candidates = [Path(explicit)] if explicit else []
    candidates += [Path(os.environ["RYR_MINGW"])] if os.environ.get("RYR_MINGW") else []
    candidates += [Path(r"C:\mingw64\mingw64\bin"), Path(r"C:\mingw64\bin"), Path(r"C:\msys64\ucrt64\bin")]
    for folder in candidates:
        if all((folder / f"{tool}.exe").is_file() for tool in ("gcc", "g++", "cmake", "ninja", "objdump")):
            machine = subprocess.check_output([folder / "gcc.exe", "-dumpmachine"], text=True).strip()
            if machine == "x86_64-w64-mingw32":
                return folder
    raise SystemExit("No 64-bit MinGW-w64 toolchain with gcc, g++, cmake and ninja was found; "
                     "pass --mingw or set RYR_MINGW to its bin directory.")


def source_tree(build):
    tree = build / f"pyscf-{PYSCF_VERSION}"
    if not tree.is_dir():
        downloads = build / "sdist"
        run([sys.executable, "-m", "pip", "download", "--no-deps", "--no-binary=:all:", "--no-build-isolation",
             f"pyscf=={PYSCF_VERSION}", "-d", downloads])
        with tarfile.open(downloads / f"pyscf-{PYSCF_VERSION}.tar.gz") as archive:
            archive.extractall(build)
    cmake_file = tree / "pyscf/lib/CMakeLists.txt"
    text = cmake_file.read_bytes().decode("utf-8")
    # libxc's optional test suite refuses to configure without a bzip2 executable.
    old, new = "-DENABLE_FORTRAN=0 -DDISABLE_KXC=0", "-DBUILD_TESTING=0 -DENABLE_FORTRAN=0 -DDISABLE_KXC=0"
    if new not in text:
        if text.count(old) != 1:
            raise SystemExit("Unexpected PySCF CMakeLists.txt; the libxc options were not found")
        cmake_file.write_bytes(text.replace(old, new).encode("utf-8"))
    return tree


def openblas(build):
    folder = build / "openblas"
    if not (folder / "lib/libopenblas.dll.a").is_file():
        archive = build / "openblas.zip"
        download(OPENBLAS_URL, archive)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != OPENBLAS_SHA256:
            raise SystemExit("OpenBLAS download does not match its pinned checksum")
        with zipfile.ZipFile(archive) as stream:
            stream.extractall(folder)
    return folder


def compile_libraries(tree, blas, build, mingw, jobs):
    environment = dict(os.environ, PATH=os.pathsep.join([str(mingw), str(Path(shutil.which("git")).parent),
                                                         str(SYSTEM32), str(SYSTEM32.parent)]))
    binary = build / "cmake"
    run(["cmake", "-S", tree / "pyscf/lib", "-B", binary, "-G", "Ninja", "-DCMAKE_C_COMPILER=gcc",
         "-DCMAKE_CXX_COMPILER=g++", f"-DBLAS_LIBRARIES={(blas / 'lib/libopenblas.dll.a').as_posix()}",
         "-DENABLE_XCFUN=OFF", "-DENABLE_FFTW=OFF", "-Wno-dev"], env=environment)
    run(["cmake", "--build", binary, "-j", jobs], env=environment)


def imports(objdump, path):
    report = subprocess.check_output([objdump, "-p", path], text=True, errors="replace")
    return [line.split(":", 1)[1].strip() for line in report.splitlines() if "DLL Name:" in line]


def install(tree, blas, environment, mingw):
    site = environment / "Lib/site-packages"
    destination = site / "pyscf"
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(tree / "pyscf", destination, ignore=shutil.ignore_patterns("deps", "__pycache__", "config.h"))
    information = site / f"pyscf-{PYSCF_VERSION}.egg-info"
    if information.exists():
        shutil.rmtree(information)
    shutil.copytree(tree / "pyscf.egg-info", information)
    library = destination / "lib"
    for path in (tree / "pyscf/lib/deps/bin/libcint.dll", tree / "pyscf/lib/deps/bin/libxc.dll",
                 blas / "bin/libopenblas.dll"):
        shutil.copy2(path, library / path.name)
    # Copy every remaining MinGW runtime DLL that the libraries need, transitively.
    objdump = mingw / "objdump.exe"
    pending = list(library.glob("*.dll"))
    while pending:
        for name in imports(objdump, pending.pop()):
            if name.lower().startswith("api-ms-win") or (SYSTEM32 / name).is_file() or (library / name).is_file():
                continue
            source = mingw / name
            if not source.is_file():
                raise SystemExit(f"Required DLL was not found in the toolchain: {name}")
            shutil.copy2(source, library / name)
            pending.append(library / name)
    # PySCF's Windows dependency table assumes the MSVC name xc.dll for libxc.
    misc = library / "misc.py"
    text = misc.read_bytes().decode("utf-8")
    old, new = "'libxc_itrf':    ['xc'],", "'libxc_itrf':    ['libxc'],"
    if text.count(old) != 1:
        raise SystemExit("Unexpected pyscf/lib/misc.py; the libxc dependency entry was not found")
    misc.write_bytes(text.replace(old, new).encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--environment", type=Path, default=Path(sys.prefix))
    parser.add_argument("--build-dir", type=Path, default=Path(".bootstrap/pyscf-build"))
    parser.add_argument("--mingw", help="MinGW-w64 bin directory")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    arguments = parser.parse_args()
    if os.name != "nt":
        raise SystemExit("This script is only for Windows; use setup.sh elsewhere.")
    build = arguments.build_dir.resolve()
    build.mkdir(parents=True, exist_ok=True)
    mingw = find_mingw(arguments.mingw)
    tree = source_tree(build)
    blas = openblas(build)
    compile_libraries(tree, blas, build, mingw, arguments.jobs)
    install(tree, blas, arguments.environment.resolve(), mingw)
    print(f"PySCF {PYSCF_VERSION} installed in {arguments.environment.resolve()}")


if __name__ == "__main__":
    main()
