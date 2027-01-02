@echo off
REM build_pyhailort_wheel.bat - rebuild the PATCHED pyhailort 5.5.0 wheel against the installed SDK.
REM
REM Toolchain facts (docs/HAILORT-5.5.0-UPGRADE.md, validated 2026-12-31 / 2027-01-01):
REM   * MSVC 14.29 (VS2019 toolset, _MSC_VER 1929) is MANDATORY: the official libhailort.dll was
REM     built with it; a 14.4x build imports fine but inline header writes land on wrong offsets
REM     (configure() passes, run() segfaults).
REM   * pybind11 2.13.x (3.x breaks pyhailort.cpp: typed tuples, C3487).
REM   * LTO is OFF in src/CMakeLists.txt (kept by prudence).
REM   * Sources: _dl/hailort-550/hailort-5.5.0 (gitignored) = pristine tarball + the patch stored in
REM     docs/patches/pyhailort-5.5.0-ugen300.patch (regenerate with make_pyhailort_patch.sh). To rebuild
REM     that tree from scratch: tar xzf hailort-5.5.0.tar.gz && patch -d hailort-5.5.0 -p1 < the patch
REM     (verified 2027-01-02: pristine + patch is byte-identical to the sources of the shipped wheel).
REM   * This script was used to build the shipped wheel (sha256 6c7e694d..., 476 181 o) on 2027-01-02.
REM
REM Usage (Git Bash:  MSYS_NO_PATHCONV=1 cmd.exe /c scripts\\windows\\build_pyhailort_wheel.bat
REM                    [source root] [build venv python] )
REM Output: <source root>/hailort/libhailort/bindings/python/platform/wheelout/hailort-5.5.0-cp312-cp312-win_amd64.whl
REM Then: pip install --force-reinstall --no-deps <wheel> into a CLEAN venv and run
REM       bench/validate_rebuilt_wheel.py (10 checks) BEFORE touching the project .venv.
setlocal
set "ROOT=%~dp0..\.."
set "SRC=%~1"
if "%SRC%"=="" set "SRC=%ROOT%\_dl\hailort-550\hailort-5.5.0"
set "BUILDPY=%~2"
if "%BUILDPY%"=="" set "BUILDPY=%ROOT%\_dl\hailort-550\buildvenv\Scripts\python.exe"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.29.30133
if errorlevel 1 exit /b 1
set "LIBHAILORT_PATH=C:\Program Files\HailoRT\lib\libhailort.lib"
set "HAILORT_INCLUDE_DIR=C:\Program Files\HailoRT\include"
set "PYTHON_EXECUTABLE=%BUILDPY%"
cd /d "%SRC%\hailort\libhailort\bindings\python\platform"
"%BUILDPY%" -m pip wheel . -w wheelout --no-deps
exit /b %errorlevel%
