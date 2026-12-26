@echo off
chcp 65001 >nul
setlocal EnableExtensions

cd /d "%~dp0"

set "NO_PAUSE=0"
set "ARGS="
:parse_args
if "%~1"=="" goto :after_args
if /I "%~1"=="--no-pause" (
  set "NO_PAUSE=1"
) else (
  set "ARGS=%ARGS% "%~1""
)
shift
goto :parse_args
:after_args

set "TARGET_ENV=hcd-yolo"
set "PY_EXE="

rem 1) Already inside hcd-yolo environment
if /I "%CONDA_DEFAULT_ENV%"=="%TARGET_ENV%" if exist "%CONDA_PREFIX%\python.exe" (
  set "PY_EXE=%CONDA_PREFIX%\python.exe"
  goto :env_ready
)

rem 2) Dynamically locate CONDA_BASE (no hardcoded drive letters or local paths)
set "CONDA_BASE="
for /f "delims=" %%i in ('conda info --base 2^>nul') do set "CONDA_BASE=%%i"

if not defined CONDA_BASE (
  for /f "delims=" %%i in ('where conda.exe 2^>nul') do (
    if not defined CONDA_BASE for %%a in ("%%~dpi..") do set "CONDA_BASE=%%~fa"
  )
)

if not defined CONDA_BASE (
  for /f "delims=" %%i in ('where conda.bat 2^>nul') do (
    if not defined CONDA_BASE for %%a in ("%%~dpi..\..") do set "CONDA_BASE=%%~fa"
  )
)

if not defined CONDA_BASE (
  for %%d in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%ProgramData%\miniconda3" "%ProgramData%\anaconda3") do (
    if not defined CONDA_BASE if exist "%%~d\envs\%TARGET_ENV%\python.exe" set "CONDA_BASE=%%~d"
  )
)

if defined CONDA_BASE if exist "%CONDA_BASE%\envs\%TARGET_ENV%\python.exe" (
  set "CONDA_PREFIX=%CONDA_BASE%\envs\%TARGET_ENV%"
  set "CONDA_DEFAULT_ENV=%TARGET_ENV%"
  set "PY_EXE=%CONDA_BASE%\envs\%TARGET_ENV%\python.exe"
  set "PATH=%CONDA_PREFIX%;%CONDA_PREFIX%\Library\mingw-w64\bin;%CONDA_PREFIX%\Library\usr\bin;%CONDA_PREFIX%\Library\bin;%CONDA_PREFIX%\Scripts;%PATH%"
  goto :env_ready
)

echo.
echo [错误] 未能自动定位到 Conda 或虚拟环境 "%TARGET_ENV%"。
echo 请先安装 Miniconda/Anaconda 并创建环境：
echo   conda create -n %TARGET_ENV% python=3.11 -y
echo   conda activate %TARGET_ENV%
echo   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
echo   pip install -r "requirements.txt"
echo.
if "%NO_PAUSE%"=="0" pause
exit /b 1

:env_ready
echo [启动] 环境: %TARGET_ENV% (%PY_EXE%)
"%PY_EXE%" "scripts\run_experiments.py" %ARGS%
set "EXIT_CODE=%ERRORLEVEL%"
echo.
if "%NO_PAUSE%"=="0" pause
exit /b %EXIT_CODE%
