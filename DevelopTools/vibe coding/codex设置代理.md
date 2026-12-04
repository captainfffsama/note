---
tags:
  - "#codex"
  - "#代理"
---
# Ubuntu

修改 chatgpt.desktop，通常位于：`/usr/share/applications/chatgpt.desktop`,内容通常如下：

```
[Desktop Entry]
Name=ChatGPT
Comment=ChatGPT by OpenAI
GenericName=AI assistant
Exec=chatgpt %U
Icon=chatgpt
Type=Application
StartupNotify=true
Categories=Utility;Development;
MimeType=x-scheme-handler/codex;x-scheme-handler/http;x-scheme-handler/https;text/csv;application/vnd.openxmlformats-officedocument.wordprocessingm
l.document;application/vnd.openxmlformats-officedocument.presentationml.presentation;text/tab-separated-values;application/vnd.ms-excel;application
/vnd.ms-excel.sheet.macroEnabled.12;application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;
```

将其中 `Exec=chatgpt %U` 改为 `Exec=chatgpt --proxy-server=http://127.0.0.1:7890 %U`

cli 的设置则修改 `~/.codex/.env` 为（没有就新建）：

```bash
HTTP_PROXY="http://127.0.0.1:7890"
HTTPS_PROXY="http://127.0.0.1:7890"
ALL_PROXY="socks5://127.0.0.1:7890"
NO_PROXY="localhost,127.0.0.1,::1"
```

# windows

cli 的设置同理 ubuntu，.env 位于 `C:\Users\captain\.codex`:

修改内容如下：

```bash
HTTP_PROXY="http://127.0.0.1:7890"
HTTPS_PROXY="http://127.0.0.1:7890"
ALL_PROXY="socks5://127.0.0.1:7890"
NO_PROXY="localhost,127.0.0.1,::1"
```

## app 从任务栏启动方式
### 一键创建动态启动脚本和快捷方式

```powershell
# ===== 配置 =====
$proxy = "http://127.0.0.1:7890"
$scriptDir = Join-Path $env:LOCALAPPDATA "CodexProxy"
$scriptPath = Join-Path $scriptDir "Launch-Codex.ps1"
$desktop = [Environment]::GetFolderPath("Desktop")

# 创建脚本目录
New-Item -ItemType Directory -Path $scriptDir -Force | Out-Null

# ===== 生成动态启动脚本 =====
$scriptContent = @'
$ErrorActionPreference = "Stop"

# 动态获取 Microsoft Store Codex 安装路径
$package = Get-AppxPackage -Name "OpenAI.Codex" |
    Sort-Object Version -Descending |
    Select-Object -First 1

if (-not $package) {
    throw "Codex App 未安装"
}

$exe = Join-Path $package.InstallLocation "app\ChatGPT.exe"

if (-not (Test-Path $exe)) {
    throw "找不到 Codex 可执行文件: $exe"
}

# 使用代理启动 Codex
Start-Process `
    -FilePath $exe `
    -ArgumentList "--proxy-server=http://127.0.0.1:7890" `
    -WorkingDirectory (Split-Path $exe)
'@

Set-Content -Path $scriptPath -Value $scriptContent -Encoding UTF8

# ===== 创建快捷方式 =====
$shell = New-Object -ComObject WScript.Shell

$shortcut = $shell.CreateShortcut(
    (Join-Path $desktop "Codex Proxy.lnk")
)

$shortcut.TargetPath = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"

$shortcut.Arguments = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$scriptPath`""

$shortcut.WorkingDirectory = $scriptDir

# 尝试使用 Codex 图标
$package = Get-AppxPackage -Name "OpenAI.Codex" |
    Sort-Object Version -Descending |
    Select-Object -First 1

if ($package) {
    $exe = Join-Path $package.InstallLocation "app\ChatGPT.exe"
    if (Test-Path $exe) {
        $shortcut.IconLocation = "$exe,0"
    }
}

$shortcut.Save()

Write-Host "创建成功：$desktop\Codex Proxy.lnk"
```

执行完生成启动脚本 `%LOCALAPPDATA%\CodexProxy\Launch-Codex.ps1`,快捷方式：`Codex Proxy.lnk`.

完全退出原始 chatgpt App。

建议先取消固定任务栏中原来的 Codex，然后右键新建的 `Codex Proxy.lnk`，选择 **固定到任务栏**。

需要注意，Windows 11 对 PowerShell 脚本快捷方式可能不提供直接固定选项。即使固定成功，运行中的 Codex 也可能显示成另一个任务栏图标，这是 Microsoft Store 应用的身份关联机制所致。

另外，Codex 更新后，快捷方式中的图标路径可能失效，但不影响脚本动态查找新版本并启动应用。

**后续修改代理端口**

如果将来代理端口从 `7890` 改成 `7897`，只需要打开：

```
notepad "$env:LOCALAPPDATA\CodexProxy\Launch-Codex.ps1"
```

将脚本中的：

```
--proxy-server=http://127.0.0.1:7890
```

修改为：

```
--proxy-server=http://127.0.0.1:7897
```

保存即可，无需重新创建快捷方式。

**补充说明：** 脚本只负责在启动时传入代理参数，不会修改 Windows 全局代理。代理服务需要已经在 `127.0.0.1:7890` 监听。如果 Codex 已在运行，建议先完全退出再通过快捷方式启动，避免单实例机制复用未启用代理的旧进程。