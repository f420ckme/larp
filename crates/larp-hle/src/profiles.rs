//! Who plays (`LARP_PLAYER_NAME`, `LARP_PROFILE_PICKER`). The launcher gives each person a data
//! folder of their own (`LARP_DATA_DIR`), so saves and settings are apart by themselves. Here is
//! the name the title shows, and what its start page's account button does: it runs the picker the
//! launcher names. If another person is chosen there, this process ends and the launcher starts the
//! title again as them, since settings are read once, at the start.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// The longest classic gamertag in bytes: titles give it a buffer of 16.
const LONGEST: usize = 15;
/// The picker's exit code for "another person, start again".
const ANOTHER: i32 = 10;

/// The gamertag: `LARP_PLAYER_NAME`, else `Player`.
pub fn name() -> &'static str {
    static NAME: OnceLock<String> = OnceLock::new();
    NAME.get_or_init(|| shown(&std::env::var("LARP_PLAYER_NAME").unwrap_or_default()))
}

fn shown(asked: &str) -> String {
    let mut name = String::new();
    for c in asked.trim().chars().filter(|c| !c.is_control()) {
        if name.len() + c.len_utf8() > LONGEST {
            break;
        }
        name.push(c);
    }
    let name = name.trim_end();
    if name.is_empty() { "Player".to_owned() } else { name.to_owned() }
}

/// The script that asks who plays, if the launcher named one.
pub fn picker() -> Option<PathBuf> {
    larp_core::config::env_path("LARP_PROFILE_PICKER").filter(|p| p.is_file())
}

/// Runs `picker` and waits for it. Returns when the person stays the same; ends the process when
/// another was chosen. A second call while the first one's window is open returns at once.
pub fn choose(picker: &Path) {
    static OPEN: AtomicBool = AtomicBool::new(false);
    if OPEN.swap(true, Ordering::AcqRel) {
        return;
    }
    let code = run(picker);
    OPEN.store(false, Ordering::Release);
    match code {
        Ok(Some(ANOTHER)) => {
            tracing::info!("profiles: another person was chosen, the title ends and the launcher starts it as them");
            crate::modules::lifecycle::leave();
        }
        Ok(code) => tracing::info!(?code, "profiles: the person stays"),
        Err(e) => tracing::warn!(%e, picker = %picker.display(), "profiles: the picker did not run"),
    }
}

#[cfg(windows)]
fn run(picker: &Path) -> std::io::Result<Option<i32>> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let windows = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
    let mut command = std::process::Command::new(Path::new(&windows).join(r"System32\WindowsPowerShell\v1.0\powershell.exe"));
    command
        .args(["-NoProfile", "-STA", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(picker)
        .arg("-InGame")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .creation_flags(CREATE_NO_WINDOW);
    // The save was split in this run: the picker is to know who plays now.
    if let Some(person) = crate::shopsave::person() {
        command.env("LARP_PLAYER", person);
    }
    let mut child = command.spawn()?;
    // The title's window is in front: only it can let the picker's come there.
    // SAFETY: a plain call with the id of a process of ours.
    unsafe { windows_sys::Win32::UI::WindowsAndMessaging::AllowSetForegroundWindow(child.id()) };
    Ok(child.wait()?.code())
}

#[cfg(not(windows))]
fn run(_: &Path) -> std::io::Result<Option<i32>> {
    Err(std::io::ErrorKind::Unsupported.into())
}

#[cfg(test)]
mod tests {
    use super::shown;

    #[test]
    fn a_name_fits_the_titles_buffer_and_is_never_empty() {
        assert_eq!(shown(""), "Player");
        assert_eq!(shown(" \t\n "), "Player");
        assert_eq!(shown("  Alex "), "Alex");
        assert_eq!(shown("J\u{fc}rgen"), "J\u{fc}rgen");
        assert_eq!(shown("abcdefghijklmnopqrst"), "abcdefghijklmno");
        // Never cut inside a character.
        assert_eq!(shown(&"\u{fc}".repeat(12)), "\u{fc}".repeat(7));
    }
}
