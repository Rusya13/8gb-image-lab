@echo off
rem Optional: installs Unlimited-SVG (picture to editable SVG) for the lab's "Make SVG" button.
rem Makes a second private Python environment in .venv-svg (about 2.5 GB, once). The model
rem (6.7 GB) downloads the first time you press Make SVG. Run run.bat as usual afterwards.
setlocal
cd /d "%~dp0"

set "PY="
py -3.12 -c "" >nul 2>nul && set "PY=py -3.12"
if not defined PY (
  python -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)" >nul 2>nul && set "PY=python"
)
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe""
if not defined PY if exist "%ProgramFiles%\Python312\python.exe" set "PY="%ProgramFiles%\Python312\python.exe""
if not defined PY (
  echo Python 3.12 was not found. Install it from https://www.python.org/downloads/ ^(tick "Add to PATH"^) and run this again.
  exit /b 1
)

if not exist ".venv-svg\Scripts\python.exe" (
  echo Creating the SVG environment in .venv-svg ...
  %PY% -m venv .venv-svg || exit /b 1
)
echo Installing the SVG packages ^(about 2.5 GB, once^) ...
".venv-svg\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements-svg.lock --extra-index-url https://download.pytorch.org/whl/cu124 || exit /b 1
echo ok> ".venv-svg\installed.txt"
echo.
echo Done. Start the lab with run.bat; Make SVG appears under each picture.
