@echo off
setlocal EnableExtensions
title aiVC - Living Pixels
cd /d "%~dp0"

if not exist "reVC.exe" ( echo reVC.exe is missing. Extract the aiVC zip into your Vice City folder. & pause & exit /b 1 )
if not exist "models\gta3.img" if not exist "models\GTA3.IMG" (
  echo This folder doesn't look like a GTA Vice City folder ^(models\gta3.img is missing^).
  echo Extract the aiVC zip into a COPY of your Vice City folder, then run this again.
  pause & exit /b 1
)

set "SERVER="
set "KEY="
for /f "tokens=1,* delims==" %%a in ('findstr /r /c:"^ *server *=" ai_config.txt') do set "SERVER=%%b"
for /f "tokens=1,* delims==" %%a in ('findstr /r /c:"^ *api_key *=" ai_config.txt') do set "KEY=%%b"
set "SERVER=%SERVER: =%"
if defined KEY set "KEY=%KEY: =%"
if /i "%~1"=="--change-key" set "KEY="

:check_key
if not defined KEY goto ask_key
echo Checking your API key...
set "CODE="
for /f %%c in ('curl.exe -s -o nul -m 20 -w "%%{http_code}" -H "X-API-Key: %KEY%" "%SERVER%/health"') do set "CODE=%%c"
if "%CODE%"=="200" goto play
if "%CODE%"=="401" ( echo. & echo That API key was not accepted. & goto ask_key )
if "%CODE%"=="429" ( echo. & echo This key reached its daily limit. The AI will work again tomorrow. & pause & goto play )
echo.
echo Can't reach the AI server ^(%SERVER%^). Check your internet connection.
echo The game will start, but the characters won't talk until the server can be reached.
pause
goto play

:ask_key
echo.
echo Paste your Living Pixels API key (it starts with lp_) and press Enter.
echo (Right-click pastes in this window.)
set "KEY="
set /p "KEY=API key: "
if not defined KEY goto ask_key
set "KEY=%KEY: =%"
if /i not "%KEY:~0,3%"=="lp_" ( echo That doesn't look like a key: keys start with lp_ & goto ask_key )
powershell -NoProfile -Command "$k=$env:KEY; (Get-Content -LiteralPath 'ai_config.txt') -replace '^\s*api_key\s*=.*', ('api_key = ' + $k) | Set-Content -LiteralPath 'ai_config.txt'"
goto check_key

:play
echo.
echo Starting Vice City. Walk up to anyone, HOLD T, speak, and let go.
echo (A log is written to aivc_log.txt in this folder.)
start "aiVC" /min cmd /c "reVC.exe > aivc_log.txt 2>&1"
timeout /t 3 >nul
exit /b 0
