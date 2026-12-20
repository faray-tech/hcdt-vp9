@echo off
setlocal
pushd "%~dp0"

if exist "%~dp0build.local.bat" (
    call "%~dp0build.local.bat"
    if errorlevel 1 exit /b 1
)

where cl.exe >nul 2>nul
if errorlevel 1 goto :init_msvc
if not defined INCLUDE goto :init_msvc
goto :msvc_ready

:init_msvc
if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" (
    for /f "usebackq delims=" %%I in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
        if exist "%%I\VC\Auxiliary\Build\vcvars64.bat" (
            call "%%I\VC\Auxiliary\Build\vcvars64.bat" >nul
        )
    )
)

:msvc_ready
where cl.exe >nul 2>nul
if errorlevel 1 (
    echo [ERROR] MSVC cl.exe not found. Install Visual Studio C++ x64 build tools or run from an x64 Native Tools Command Prompt.
    exit /b 1
)

if defined CUDA_PATH (
    if exist "%CUDA_PATH%\bin" (
        set "PATH=%CUDA_PATH%\bin;%PATH%"
    )
)

set "CMAKE_GEN_ARG="
where ninja.exe >nul 2>nul
if not errorlevel 1 set "CMAKE_GEN_ARG=-G Ninja"

if not exist build mkdir build
if defined FFMPEG_ROOT (
    cmake -S . -B build %CMAKE_GEN_ARG% -DCMAKE_BUILD_TYPE=Release "-DFFMPEG_ROOT=%FFMPEG_ROOT%" %*
) else (
    cmake -S . -B build %CMAKE_GEN_ARG% -DCMAKE_BUILD_TYPE=Release %*
)
if errorlevel 1 exit /b 1

cmake --build build --config Release --parallel 16
if errorlevel 1 exit /b 1

echo Build succeeded: build\hcdt-vp9.exe
