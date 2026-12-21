---
tags:
  - "#ai设置"
  - "#代理"
  - "#antigravity"
---
# windows
## 创建 PowerShell 代理启动脚本

假设 antigravity 安装在：`C:\Users\captain\AppData\Local\Programs\antigravity\Antigravity.exe`

代理 ip 是：`http://127.0.0.1:7890`

创建启动脚本名为:`antigravity-proxy.ps1`,假设放在 `C:\Users\captain\Scripts\antigravity-proxy.ps1`

```powershell

# HTTP proxy
$env:HTTP_PROXY = "http://127.0.0.1:7890"
$env:HTTPS_PROXY = "http://127.0.0.1:7890"
$env:NO_PROXY = "localhost,127.0.0.1,::1,HC-linux-xiaomi"

# Force Windows OpenSSH
$env:ANTIGRAVITY_SSH_BIN = "C:\Windows\System32\OpenSSH\ssh.exe"

# Application path
$appDir = "C:\Users\captain\AppData\Local\Programs\antigravity"
$appExe = Join-Path $appDir "Antigravity.exe"

Start-Process -FilePath $appExe `
    -WorkingDirectory $appDir `
    -WindowStyle Normal


```

## 创建桌面快捷方式

打开 Windows PowerShell（不需要管理员权限），复制并执行以下全部代码（按需调整）：

```powershell
$WshShell = New-Object -ComObject WScript.Shell

$Desktop = [Environment]::GetFolderPath("Desktop")

$Shortcut = $WshShell.CreateShortcut(
    "$Desktop\Antigravity Proxy.lnk"
)

$Shortcut.TargetPath = "C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"

$Shortcut.Arguments = '-NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File "C:\Users\captain\Scripts\antigravity-proxy.ps1"'

$Shortcut.WorkingDirectory = "C:\Users\captain\AppData\Local\Programs\antigravity"

$Shortcut.IconLocation = "C:\Users\captain\AppData\Local\Programs\antigravity\Antigravity.exe,0"

$Shortcut.Description = "Launch Antigravity with HTTP Proxy"

$Shortcut.Save()
```