// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Starts the server with the machine: a systemd service on Linux, a scheduled task on
//! Windows, a launch agent on macOS.

use std::path::Path;
use std::process::Command;

type Outcome = Result<(), String>;

fn run(program: &str, args: &[&str]) -> Outcome {
    let out = Command::new(program).args(args).output().map_err(|e| format!("{program}: {e}"))?;
    if out.status.success() {
        return Ok(());
    }
    let said = [out.stdout, out.stderr].concat();
    Err(format!("{program} {}: {}", args.first().unwrap_or(&""), String::from_utf8_lossy(&said).trim()))
}

/// Everything the service receives, checked: it ends up inside a unit file or a task definition.
fn checked(args: &[String]) -> Outcome {
    match args.iter().find(|a| a.contains(['\n', '\r', '"', '%', '\\']) && !Path::new(a).is_absolute()) {
        Some(a) => Err(format!("{a:?} cannot be passed to a service")),
        None => Ok(()),
    }
}

#[cfg(target_os = "linux")]
const UNIT: &str = "/etc/systemd/system/desireeia-server.service";
#[cfg(target_os = "linux")]
const DATA: &str = "/var/lib/desireeia";
/// Written only when who installs asks for it: the service may then use sudo without a password.
#[cfg(target_os = "linux")]
const SUDO: &str = "/etc/sudoers.d/desireeia-server";

#[cfg(any(target_os = "linux", test))]
fn unit(exe: &str, data: &str, args: &[String], root_shell: bool) -> String {
    let walls = if root_shell { String::new() } else { format!("NoNewPrivileges=yes\nProtectSystem=strict\nReadWritePaths={data}\nPrivateTmp=yes\n") };
    let quoted: String = args.iter().map(|a| format!(" \"{}\"", a.replace('\\', "\\\\").replace('"', "\\\"").replace('%', "%%").replace('$', "$$"))).collect();
    format!(
        "[Unit]\nDescription=DesireeIA server\nAfter=network-online.target\nWants=network-online.target\n\n\
         [Service]\nExecStart=\"{exe}\" --service --data-dir {data}{quoted}\nUser=desireeia\nSupplementaryGroups=video render\n\
         Environment=HOME={data}\nRestart=on-failure\nRestartSec=3\nLimitMEMLOCK=infinity\n\
         {walls}\n[Install]\nWantedBy=multi-user.target\n"
    )
}

#[cfg(target_os = "linux")]
pub fn install(args: &[String], root_shell: bool) -> Outcome {
    checked(args)?;
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    for group in ["video", "render"] {
        let _ = run("groupadd", &["--system", "--force", group]);
    }
    if run("id", &["desireeia"]).is_err() {
        run("useradd", &["--system", "--home-dir", DATA, "--shell", "/usr/sbin/nologin", "--user-group", "desireeia"])?;
    }
    run("install", &["-d", "-o", "desireeia", "-g", "desireeia", "-m", "750", DATA])?;
    // A copy the service can read, and replace when there is a new version: the folder of a person is closed to it.
    let (bin, own) = (format!("{DATA}/bin"), format!("{DATA}/bin/desireeia-server"));
    run("install", &["-d", "-o", "desireeia", "-g", "desireeia", "-m", "750", &bin])?;
    if exe != Path::new(&own) {
        run("install", &["-o", "desireeia", "-g", "desireeia", "-m", "755", &exe.display().to_string(), &own])?;
    }
    if root_shell {
        std::fs::write(SUDO, "desireeia ALL=(ALL) NOPASSWD: ALL\n").map_err(|e| format!("{SUDO}: {e} (is sudo installed?)"))?;
        run("chmod", &["440", SUDO])?;
        println!("The service may use sudo: the shell of dev-tuning-engine and the agent can do anything on this machine.");
    } else {
        let _ = std::fs::remove_file(SUDO);
    }
    std::fs::write(UNIT, unit(&own, DATA, args, root_shell)).map_err(|e| format!("{UNIT}: {e} (run it with sudo)"))?;
    run("systemctl", &["daemon-reload"])?;
    run("systemctl", &["enable", "desireeia-server"])?;
    run("systemctl", &["restart", "desireeia-server"])?;
    println!("DesireeIA server starts with this machine. Data: {DATA}\nLog: journalctl -u desireeia-server");
    Ok(())
}

#[cfg(target_os = "linux")]
pub fn uninstall() -> Outcome {
    let _ = run("systemctl", &["disable", "--now", "desireeia-server"]);
    let _ = std::fs::remove_file(SUDO);
    std::fs::remove_file(UNIT).map_err(|e| format!("{UNIT}: {e}"))?;
    run("systemctl", &["daemon-reload"])?;
    println!("The service was removed. Models, users and chats are still in {DATA}.");
    Ok(())
}

/// Told to the server by the process that watches it: when its standard input ends, that process is gone.
#[cfg(windows)]
const WATCHED: &str = "DESIREEIA_WATCHED";

/// Windows starts a task again only when it could not be started, not when it ends: this process stays, and starts the
/// server again after an update, a restart asked by a developer, or a crash.
#[cfg(windows)]
pub fn watch() -> ! {
    use std::time::{Duration, Instant};
    let mut fast = 0;
    loop {
        let start = Instant::now();
        let child = Command::new(crate::update::exe()).args(std::env::args_os().skip(1)).env(WATCHED, "1").stdin(std::process::Stdio::piped()).spawn();
        let code = match child {
            Ok(mut c) => {
                // Kept open until the server ends: `wait` would close it.
                let _pipe = c.stdin.take();
                c.wait().ok().and_then(|s| s.code())
            }
            Err(_) => None,
        };
        match code {
            Some(0) => std::process::exit(0),
            Some(crate::update::RESTART_CODE) => fast = 0,
            _ => {
                // It cannot even start: more and more time between the attempts, up to five minutes.
                fast = if start.elapsed() > Duration::from_secs(60) { 0 } else { (fast + 1).min(6) };
                std::thread::sleep(Duration::from_secs((5u64 << fast).min(300)));
            }
        }
    }
}

#[cfg(windows)]
pub fn is_watched() -> bool {
    std::env::var_os(WATCHED).is_some()
}

/// Returns when the process that watches this one has ended.
#[cfg(windows)]
pub fn wait_for_the_end() {
    let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
}

#[cfg(windows)]
const TASK: &str = "DesireeIA server";

/// The program as a task of the machine: it starts before anybody signs in, and again if it stops.
#[cfg(any(windows, test))]
fn task(exe: &str, data: &str, args: &[String]) -> String {
    let xml = |s: &str| s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
    let list: String = args.iter().map(|a| format!(" \"{a}\"")).collect();
    format!(
        r#"<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <Triggers><BootTrigger><Enabled>true</Enabled></BootTrigger></Triggers>
  <Principals><Principal id="Author"><UserId>S-1-5-18</UserId><RunLevel>HighestAvailable</RunLevel></Principal></Principals>
  <Settings><MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy><DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries><StopIfGoingOnBatteries>false</StopIfGoingOnBatteries><ExecutionTimeLimit>PT0S</ExecutionTimeLimit><RestartOnFailure><Interval>PT1M</Interval><Count>99</Count></RestartOnFailure></Settings>
  <Actions Context="Author"><Exec><Command>{}</Command><Arguments>{}</Arguments></Exec></Actions>
</Task>
"#,
        xml(exe),
        xml(&format!("--service --data-dir \"{data}\" --log-file \"{data}\\server.log\"{list}"))
    )
}

#[cfg(windows)]
fn data() -> String {
    let base = std::env::var("ProgramData").unwrap_or_else(|_| r"C:\ProgramData".into());
    format!(r"{base}\DesireeIA")
}

/// The task already runs as the system: `root_shell` changes nothing here.
#[cfg(windows)]
pub fn install(args: &[String], _root_shell: bool) -> Outcome {
    checked(args)?;
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let data = data();
    std::fs::create_dir_all(&data).map_err(|e| format!("{data}: {e}"))?;
    // Users, keys and chats: administrators and the system only.
    run("icacls.exe", &[&data, "/inheritance:r", "/grant:r", "*S-1-5-18:(OI)(CI)F", "*S-1-5-32-544:(OI)(CI)F"])?;
    // The task runs as the system: its program must not stay where a normal user could replace it.
    let (bin, own) = (format!(r"{data}\bin"), format!(r"{data}\bin\desireeia-server.exe"));
    if exe != Path::new(&own) {
        let _ = run("schtasks.exe", &["/End", "/TN", TASK]);
        std::fs::create_dir_all(&bin).map_err(|e| format!("{bin}: {e}"))?;
        // Windows takes a moment to let go of a program that was just stopped.
        let mut copied = std::fs::copy(&exe, &own);
        for _ in 0..20 {
            if copied.is_ok() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
            copied = std::fs::copy(&exe, &own);
        }
        copied.map_err(|e| format!("{own}: {e}"))?;
    }
    let file = std::env::temp_dir().join(format!("desireeia-{}.xml", crate::access::random_hex(8)));
    let utf16: Vec<u8> = std::iter::once(0xfeff).chain(task(&own, &data, args).encode_utf16()).flat_map(u16::to_le_bytes).collect();
    std::fs::write(&file, utf16).map_err(|e| e.to_string())?;
    let made = run("schtasks.exe", &["/Create", "/F", "/TN", TASK, "/XML", &file.display().to_string()]);
    let _ = std::fs::remove_file(&file);
    made.map_err(|e| format!("{e}\nOpen the terminal as administrator."))?;
    run("schtasks.exe", &["/Run", "/TN", TASK])?;
    println!("DesireeIA server starts with this machine. Data and log: {data}");
    Ok(())
}

#[cfg(windows)]
pub fn uninstall() -> Outcome {
    let _ = run("schtasks.exe", &["/End", "/TN", TASK]);
    run("schtasks.exe", &["/Delete", "/F", "/TN", TASK])?;
    println!("The service was removed. Models, users and chats are still in {}.", data());
    Ok(())
}

#[cfg(target_os = "macos")]
fn agent_file() -> std::path::PathBuf {
    crate::config::home().join("Library/LaunchAgents/com.desireeia.server.plist")
}

#[cfg(any(target_os = "macos", test))]
fn plist(exe: &str, data: &str, args: &[String]) -> String {
    let xml = |s: &str| s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
    let own = [exe, "--service", "--data-dir", data].map(String::from);
    let words: String = own.iter().chain(args).map(|a| format!("<string>{}</string>", xml(a))).collect();
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict><key>Label</key><string>com.desireeia.server</string>
<key>ProgramArguments</key><array>{words}</array>
<key>RunAtLoad</key><true/><key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
<key>StandardErrorPath</key><string>{0}/server.log</string></dict></plist>
"#,
        xml(data)
    )
}

/// Starts when this person signs in: a Mac keeps the graphics card for who is in front of it.
#[cfg(target_os = "macos")]
pub fn install(args: &[String], _root_shell: bool) -> Outcome {
    checked(args)?;
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let data = crate::config::home().join(".desireeia");
    let (own, file) = (data.join("bin/desireeia-server"), agent_file());
    let failed = |e: std::io::Error| e.to_string();
    std::fs::create_dir_all(data.join("bin")).map_err(failed)?;
    std::fs::create_dir_all(file.parent().unwrap_or(&data)).map_err(failed)?;
    if exe != own {
        let _ = std::fs::remove_file(&own);
        std::fs::copy(&exe, &own).map_err(failed)?;
    }
    std::fs::write(&file, plist(&own.display().to_string(), &data.display().to_string(), args)).map_err(failed)?;
    let file = file.display().to_string();
    let _ = run("launchctl", &["unload", &file]);
    run("launchctl", &["load", "-w", &file])?;
    println!("DesireeIA server starts when you sign in. Data and log: {}", data.display());
    Ok(())
}

#[cfg(target_os = "macos")]
pub fn uninstall() -> Outcome {
    let file = agent_file();
    let _ = run("launchctl", &["unload", "-w", &file.display().to_string()]);
    std::fs::remove_file(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    println!("The automatic start was removed. Models, users and chats stay in ~/.desireeia.");
    Ok(())
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
pub fn install(_: &[String]) -> Outcome {
    Err("automatic start is available on Windows, Linux and macOS".into())
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
pub fn uninstall() -> Outcome {
    install(&[])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn definitions() {
        let args = ["--host".to_string(), "0.0.0.0".into(), "--alias".into(), "a & b".into()];
        assert!(unit("/opt/d/s", "/var/lib/desireeia", &args, false).contains("ExecStart=\"/opt/d/s\" --service --data-dir /var/lib/desireeia \"--host\" \"0.0.0.0\" \"--alias\" \"a & b\"\n"));
        assert!(unit("/x", "/d", &args, false).contains("NoNewPrivileges=yes\n") && !unit("/x", "/d", &args, true).contains("NoNewPrivileges"));
        assert!(task(r"C:\D\s.exe", r"C:\P", &args).contains(r#""--alias" "a &amp; b"</Arguments>"#));
        assert!(plist("/s", "/d", &args).contains("<string>--alias</string><string>a &amp; b</string></array>"));
        assert!(checked(&["a\nExecStartPre=x".into()]).is_err() && checked(&args).is_ok());
    }
}
