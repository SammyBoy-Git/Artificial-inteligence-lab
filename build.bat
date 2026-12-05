@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Artificial Intelligence Lab - Build

if not exist data mkdir data
if not exist logs mkdir logs
if not exist checkpoints mkdir checkpoints
if not exist build mkdir build

rem ---- Find a C++ compiler ----
set "BUILD="
where cl >nul 2>&1 && set "BUILD=msvc"
if not defined BUILD where g++ >nul 2>&1 && set "BUILD=gcc"
if not defined BUILD call :find_vs

if not defined BUILD (
    echo No C++ compiler found.
    echo Install Visual Studio Build Tools with the C++ workload, or MinGW-w64.
    pause
    exit /b 1
)
echo Compiler: %BUILD%
echo.

rem ---- Compile the logo into a resource file (gives ailab.exe its icon) ----
set "ICON_RES="
if not exist ailab.rc goto :noicon
if not exist ailab.ico goto :noicon
if "%BUILD%"=="msvc" (
    rc /nologo /fo build\ailab.res ailab.rc && set "ICON_RES=build\ailab.res"
) else (
    windres ailab.rc -O coff -o build\ailab.res && set "ICON_RES=build\ailab.res"
)
:noicon
if defined ICON_RES (
    echo Logo: embedded
) else (
    echo WARNING: logo not embedded. Building without the icon.
)
echo.

rem ---- Build the windowed app (no console window) ----
rem shell32 is needed for the system tray icon.
if "%BUILD%"=="msvc" (
    cl /nologo /EHsc /std:c++17 /O2 /Fe:ailab.exe /Fo:build\ main.cpp stats.cpp %ICON_RES% /link /SUBSYSTEM:WINDOWS user32.lib gdi32.lib kernel32.lib shell32.lib || goto :fail
) else (
    g++ -std=c++17 -O2 -mwindows main.cpp stats.cpp %ICON_RES% -o ailab.exe -lgdi32 -luser32 -lkernel32 -lshell32 || goto :fail
)
echo.
echo Build succeeded: ailab.exe
echo.

rem ---- Check PyTorch + CUDA (shows the real error if it fails) ----
set "PY="
where py >nul 2>&1 && set "PY=py -3"
if not defined PY where python >nul 2>&1 && set "PY=python"
if not defined PY (
    echo WARNING: Python was not found on PATH. Install Python 3.12 from python.org and tick "Add python.exe to PATH".
    echo.
    goto :launch
)
%PY% -c "import sys, os; sys.path.insert(0, os.path.abspath('Dependencies')); import torch; ok = torch.cuda.is_available(); print('PyTorch', torch.__version__, '| CUDA build', torch.version.cuda, '| CUDA available', ok); sys.exit(0 if ok else 1)"
if errorlevel 1 (
    echo WARNING: PyTorch with CUDA was not found. Training will not work yet.
    echo The message above shows the reason. Send it to the developer if it is not clear.
    echo.
)

:launch
rem ---- Optionally launch the lab ----
choice /c YN /m "Run ailab now"
if errorlevel 2 goto :end
start "" ailab.exe
goto :end

:fail
echo.
echo BUILD FAILED. Read the errors above.
pause
exit /b 1

:find_vs
rem Locate Visual Studio with vswhere and load its x64 build environment.
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" exit /b 0
set "VSDIR="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR exit /b 0
if exist "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" (
    call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
    set "BUILD=msvc"
)
exit /b 0

:end
echo.
pause
endlocal
