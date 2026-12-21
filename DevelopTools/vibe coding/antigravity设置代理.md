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

## windos 搭配 agy powertools 的方法


`agy-powertools` 通过本地 Chrome DevTools Protocol (CDP) 挂载到 Antigravity 2.0，**核心要求是启动 `Antigravity.exe` 时必须带上 `--remote-debugging-port=0` 参数**（参见 [launcher.mjs](file:///C:/Users/captain/.gemini/config/plugins/agy-powertools/lib/launcher.mjs#L16)）。

因为你的桌面快捷方式指向的是 `powershell.exe` 而不是直接指向 `Antigravity.exe`，插件无法自动给你的 `.ps1` 脚本注入该参数。你有以下两种适配方案：

---

### 方案一：最小改动，继续用你的脚本管理代理（推荐）

只需修改 `C:\Users\captain\Scripts\antigravity-proxy.ps1`，在 `Start-Process` 中加上 `-ArgumentList` 传入 `--remote-debugging-port=0` 即可，**桌面快捷方式无需修改**。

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

# 关键改动：添加 --remote-debugging-port=0 适配 agy-powertools（同时透传其他参数）
$launchArgs = @("--remote-debugging-port=0")
if ($args.Count -gt 0) {
    $launchArgs += $args
}

Start-Process -FilePath $appExe `
    -ArgumentList $launchArgs `
    -WorkingDirectory $appDir `
    -WindowStyle Normal
```

**注意事项：**

1. **`NO_PROXY` 必须保留回环地址**：你脚本里的 `localhost,127.0.0.1,::1` 已经配好了，千万不要删，否则本地 CDP 调试连接走代理会导致插件连不上。
2. **避免代理配置冲突**：使用该脚本管理代理时，请保持 **Powertools -> 设置 -> 账号与网络 -> 启用独立代理（免 TUN）** 为**关闭**状态。
3. **生效方式**：保存脚本后，彻底退出当前 Antigravity，再双击你原来的 `Antigravity Proxy` 桌面快捷方式启动即可。

---

### 方案二：改由 `agy-powertools` 统一接管代理与启动参数

`agy-powertools` 自带了 Windows 直启脚本 [launch-windows.mjs](file:///C:/Users/captain/.gemini/config/plugins/agy-powertools/scripts/launch-windows.mjs) 和免 TUN 独立代理功能（会自动处理 `--remote-debugging-port=0`、`HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY`、Chromium `--proxy-server` 参数及 `NO_PROXY`）。

如果你想在插件界面里统一开关/切换代理，同时保留 `ANTIGRAVITY_SSH_BIN` 环境变量：

1. 在 **Powertools -> 设置 -> 账号与网络** 中开启 **独立代理（免 TUN）**，填入 `http://127.0.0.1:7890`，绕过列表填 `localhost,127.0.0.1,::1,HC-linux-xiaomi`。
2. 将 `antigravity-proxy.ps1` 改为调用插件的直启脚本：

```powershell
# Force Windows OpenSSH
$env:ANTIGRAVITY_SSH_BIN = "C:\Windows\System32\OpenSSH\ssh.exe"

$launchScript = "$env:USERPROFILE\.gemini\config\plugins\agy-powertools\scripts\launch-windows.mjs"
$nodeExe = (Get-Command node -ErrorAction SilentlyContinue).Source
if (-not $nodeExe) {
    $nodeExe = "$env:APPDATA\Antigravity\bin\agy-node.cmd"
}

& $nodeExe $launchScript @args
```

这样同样**不需要修改桌面快捷方式**，且后续在插件内切换代理或切号重启时都能保持一致。

# Ubuntu
## 开启默认 Auto 模式

以下来自 gemini 回答解决方案：

antigravity 使用 tar.gz 安装在 `~/tools/Antigravity-x64`

Antigravity 2.39.0 调整了压缩包的目录结构，后端二进制文件已从旧版的 `resources/app/extensions/antigravity/bin/language_server_linux_*` 简化为 **`resources/bin/language_server`**（去掉了 `_linux_x64` 后缀），因此按旧文件名搜索只会匹配到主程序。

请按以下步骤针对新版路径配置 AppArmor 规则：

1. **查看 `resources/bin` 目录下的实际二进制文件** 运行以下命令，确认 `language_server` 及可能内置的沙盒辅助程序（如 `bwrap`）：

    ```shell
    ls -la /home/hc-em/tools/Antigravity-x64/resources/bin/
    ```

    _验证方式：_ 终端输出中应能看到 `language_server`（以及 `agy` 等可执行文件）。

    
2. **更新 AppArmor 配置文件 `/etc/apparmor.d/antigravity-sandbox`** 使用通配符 `/home/hc-em/tools/Antigravity-x64/resources/bin/*` 一次性放行该目录下的 `language_server` 及相关后端组件（同时包含主程序与 `chrome-sandbox`）：

    ```shell
    sudo tee /etc/apparmor.d/antigravity-sandbox <<'EOF'
    abi <abi/4.0>,
    include <tunables/global>
    
    profile antigravity-tarball-app /home/hc-em/tools/Antigravity-x64/antigravity flags=(unconfined) {
      userns,
    }
    
    profile antigravity-tarball-sandbox /home/hc-em/tools/Antigravity-x64/chrome-sandbox flags=(unconfined) {
      userns,
    }
    
    profile antigravity-tarball-bin /home/hc-em/tools/Antigravity-x64/resources/bin/* flags=(unconfined) {
      userns,
    }
    EOF
    ```

    _验证方式：_ 运行 `cat /etc/apparmor.d/antigravity-sandbox`，确认三段 `profile` 均完整写入且无语法错误。

    
3. **重新加载 AppArmor 策略到内核**

    ```shell
    sudo apparmor_parser -r /etc/apparmor.d/antigravity-sandbox
    sudo aa-status | grep antigravity
    ```

    _验证方式：_ `aa-status` 输出中列出 `antigravity-tarball-app`、`antigravity-tarball-sandbox` 和 `antigravity-tarball-bin`，且无任何报错。

    
4. **清理残留进程并重启 Antigravity** 旧进程不会自动继承新加载的 AppArmor 策略，必须全部结束再重新启动：

    ```shell
    pkill -f /home/hc-em/tools/Antigravity-x64
    ```

    确认后台进程退出后，重新运行 `/home/hc-em/tools/Antigravity-x64/antigravity`。_验证方式：_ 打开 **Settings - General - Global Permissions - Permission Preset**（或聊天框下方的权限切换菜单），选择 **Auto**，确认提示消失且能正常设为默认。

### 补充排查

- **系统自带 `bwrap` 被拦截：** 若重启后仍提示沙盒不可用，可运行 `sudo dmesg -T | grep -i "apparmor.*DENIED"` 检查是否拦截了 `/usr/bin/bwrap`。若日志显示该路径，在 `/etc/apparmor.d/antigravity-sandbox` 中追加 `profile antigravity-sys-bwrap /usr/bin/bwrap flags=(unconfined) { userns, }` 并重新执行 `sudo apparmor_parser -r /etc/apparmor.d/antigravity-sandbox` 即可。
    
- **Google 组织账号策略限制：** 如果是企业或组织托管的 Google 账号，服务端策略通常会在账号级别禁用 `Auto` 模式，此时即使本地沙盒可用也无法切换。

# app 走代理

参见 [Linux 桌面在非 TUN 模式下给 Antigravity 设置代理](../../Clippings/Linux%20桌面在非%20TUN%20模式下给%20Antigravity%20设置代理.md)

# windows ssh 连 linux 卡 download

在 Linux 上为 `wget` 和 `curl` 配置默认代理

```bash
cat << 'EOF' >> ~/.wgetrc
use_proxy = on
http_proxy = http://127.0.0.1:7890
https_proxy = http://127.0.0.1:7890
EOF

echo 'proxy = "http://127.0.0.1:7890"' >> ~/.curlrc
```

清理遗留：

```bash
rm -f ~/.antigravity-server/.installation_lock ~/.antigravity-server/*.pid \
      ~/.antigravity-ide-server/.installation_lock ~/.antigravity-ide-server/*.pid
```

若 linux 没代理 window 有代理，可以通过 ssh 端口反向转发：

打开 Windows 本机的 SSH 配置文件 `C:\Users\<你的Windows用户名>\.ssh\config`，在对应的 Linux 主机配置下添加 `RemoteForward`（如果 Linux 本机已经运行了 `7890` 端口的代理，可跳过此步直接看第 2 步）

```
Host my-linux
    HostName <Linux服务器IP>
    User <Linux用户名>
    RemoteForward 7890 127.0.0.1:7890
```

_验证方式：_ 在 Windows 终端执行 `ssh my-linux "curl -I -s -x [http://127.0.0.1:7890](http://127.0.0.1:7890) [https://www.google.com](https://www.google.com) | head -n 1"`，若返回 `HTTP/1.1 200 OK` 或 `301`/`302`，说明 Windows 代理已成功映射到 Linux。