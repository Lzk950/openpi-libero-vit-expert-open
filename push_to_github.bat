@echo off
chcp 65001 >nul
REM ============================================================
REM  推送 openpi-libero-vit-expert-open 到 GitHub
REM  用法：push_to_github.bat <你的GitHub用户名> <PersonalAccessToken>
REM ============================================================
setlocal

set "GH_USER=%~1"
set "GH_TOKEN=%~2"

if "%GH_USER%"=="" (
    echo 用法: %~nx0 ^<GitHub用户名^> ^<PersonalAccessToken^>
    exit /b 1
)
if "%GH_TOKEN%"=="" (
    echo 用法: %~nx0 ^<GitHub用户名^> ^<PersonalAccessToken^>
    exit /b 1
)

cd /d "%~dp0"
echo [1/3] 设置远端为 %GH_USER%/openpi-libero-vit-expert-open
git remote remove origin 2>nul
git remote add origin "https://github.com/%GH_USER%/openpi-libero-vit-expert-open.git"

echo [2/3] 推送
git push -u "https://%GH_USER%:%GH_TOKEN%@github.com/%GH_USER%/openpi-libero-vit-expert-open.git" main
if errorlevel 1 (
    echo.
    echo 推送失败。常见原因：
    echo   - 仓库还没在 GitHub 上创建（先在网页建一个同名空仓库，不要勾 README）
    echo   - token 权限不足（需要 repo 权限）
    exit /b 1
)

echo [3/3] 完成
echo.
echo 仓库地址: https://github.com/%GH_USER%/openpi-libero-vit-expert-open
endlocal
