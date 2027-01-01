//! A save of its own for the shop (the in-game menu that gives money, items, vehicles and the like).
//!
//! The title saves by itself, so the save has to be apart BEFORE the first gift takes effect. The
//! menu asks through [`Api`] before anything it does; [`begin`] then
//!
//! 1. holds the saves lock, so no save is half written and none starts meanwhile,
//! 2. copies the person's data (saves, settings, keys) into the folder of a new person, reads the
//!    copy back and compares it, and enters it in the launcher's list (`profiles\profiles.txt`),
//! 3. sends every later read and write of the title's saves there ([`live`]).
//!
//! The person's own folder is only read. From the next start on the new person is chosen like any
//! other ("Wer spielt?"), with a data folder of their own, marked by [`MARK`]: there the shop goes on
//! without a new copy. Opening the shop again from the person a shop save was left for takes that one
//! up ([`shop_of`], [`aim`]): the title ends and the launcher starts it as the shop's person, and only
//! when none was left does a new one branch. Where any of it does not work the answer is no, and the
//! menu does nothing.
//!
//! The menu finds [`Api`] through the environment ([`ADDRESS`]): the address, after this process' id,
//! so an address inherited from another process is never used.

use std::io::{Error, ErrorKind, Write as _};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// In a person's title folder: their saves are the shop's.
const MARK: &str = "shop.txt";
/// The variable the menu reads: `<process id>:<address of Api in hex>`. Set by larp, never read by it.
const ADDRESS: &str = "LARPCITY_SHOP_API";
const MAGIC: u32 = 0x5348_4F50; // "SHOP"
const VERSION: u32 = 1;

/// Not copied: versions set aside, and the choices about them, belong to the old saves.
const LEFT_OUT: [&str; 4] = ["set-aside", "conflict-choices.txt", "playtime.lock", "temp"];
/// Copied from the title folder; whatever else is there (logs, backups) stays behind.
const TAKEN: [&str; 6] = ["saves", "storage", "settings.ini", "menu_style.ini", "achievements.txt", "playtime.txt"];

/// The longest name in bytes (`crate::profiles`), and what is put behind the person's.
const LONGEST: usize = 15;
const SUFFIX: &str = " Shop";

/// The title folder left behind and the one in use, once the save was split in this run.
struct Moved {
    from: PathBuf,
    to: PathBuf,
    id: String,
    name: String,
}
static MOVED: OnceLock<Moved> = OnceLock::new();
static BEGIN: Mutex<()> = Mutex::new(());

/// Where `path` is now: itself, or the same place in the shop's folder once the save was split.
/// For the saves, only under the saves lock: [`begin`] changes the answer while it holds that lock.
pub(crate) fn live(path: &Path) -> PathBuf {
    MOVED.get().map_or_else(|| path.to_owned(), |m| mapped(path, &m.from, &m.to))
}

fn mapped(path: &Path, from: &Path, to: &Path) -> PathBuf {
    path.strip_prefix(from).map_or_else(|_| path.to_owned(), |rest| to.join(rest))
}

/// The number of the person played, if it changed in this run (`crate::profiles` tells the picker).
pub(crate) fn person() -> Option<&'static str> {
    MOVED.get().map(|m| m.id.as_str())
}

/// The title's folder in the data folder: beside the saves.
fn title_folder() -> Option<PathBuf> {
    let saves = crate::runtime::title().saves();
    saves.parent().filter(|p| !p.as_os_str().is_empty()).map(Path::to_owned)
}

/// Whether the saves in use are the shop's own.
fn split() -> bool {
    MOVED.get().is_some() || title_folder().is_some_and(|t| t.join(MARK).is_file())
}

/// Makes sure the saves in use are the shop's own. The answer is `1` the save was split now (the new
/// person's name), `2` it already was, `3` a shop save of this person was left before and the title
/// switches to it (its name; [`DELAY`] later the title ends and the launcher starts it as that
/// person), `0` refused. After an error nothing changed and the title still uses its own saves.
fn begin() -> Result<(u32, String), String> {
    let _begin = BEGIN.lock().unwrap_or_else(|e| e.into_inner());
    if split() {
        return Ok((2, String::new()));
    }
    let from = title_folder().ok_or("no data folder")?;
    let picker = crate::profiles::picker().ok_or("this installation has no persons (bin\\profile.ps1)")?;
    let root = picker.parent().and_then(Path::parent).ok_or("no installation folder")?;
    let _saves = crate::modules::xgamesave::hold();
    let title = from.file_name().ok_or("no title folder")?;
    if let Some(id) = played_id(root, &from) {
        if let Some((person, name)) = shop_of(root, title, &id) {
            aim(root, &person).map_err(|e| e.to_string())?;
            tracing::info!(person = %person, name = %name, "shop: their save was left before, the title switches to it");
            return Ok((3, leave_soon(name)));
        }
    }
    let moved = branch(root, &from, crate::profiles::name()).map_err(|e| e.to_string())?;
    tracing::info!(person = moved.id, name = moved.name, folder = %moved.to.display(), "shop: the save was split, the title saves there from now on");
    let moved = MOVED.get_or_init(|| moved);
    crate::modules::xgamesave::conflicts::moved(|p| mapped(p, &moved.from, &moved.to));
    Ok((1, moved.name.to_owned()))
}

/// The number of the person whose data folder `from` is: `1` for the installation itself, else the
/// folder's name under `profiles`. `None`: the launcher would not find it again.
fn played_id(root: &Path, from: &Path) -> Option<String> {
    let home = from.parent().and_then(Path::parent)?;
    let people = root.join("profiles");
    if same(home, root) {
        Some("1".to_owned())
    } else if home.parent().is_some_and(|p| same(p, &people)) {
        Some(home.file_name()?.to_string_lossy().into_owned())
    } else {
        None
    }
}

/// A person whose shop save was branched from the person `id`: their number and name, the first in
/// the launcher's list whose mark in their own title folder says so. A person whose folder is gone
/// is not it, so then a new save branches as before.
fn shop_of(root: &Path, title: &std::ffi::OsStr, id: &str) -> Option<(String, String)> {
    let people = root.join("profiles");
    let list = std::fs::read_to_string(people.join("profiles.txt")).ok()?;
    let from = format!("from = {id}");
    people_in(&list).into_iter().find(|(person, _)| {
        std::fs::read_to_string(people.join(person).join("data").join(title).join(MARK))
            .is_ok_and(|said| said.lines().any(|line| line.trim_end() == from))
    })
}

/// Aims the next start at the person `id`: the launcher's first offer (`last.txt`) and the switch
/// file `bin\launch.ps1` reads after this title ends.
fn aim(root: &Path, id: &str) -> std::io::Result<()> {
    let people = root.join("profiles");
    replace(&people.join("last.txt"), id.as_bytes())?;
    replace(&people.join("switch.txt"), id.as_bytes())
}

/// How long the menu's message stays on the screen before [`leave_soon`] ends the title.
const DELAY: std::time::Duration = std::time::Duration::from_secs(3);

/// Ends this title once, [`DELAY`] from now, on a thread of its own, so the message is seen first.
fn leave_soon(name: String) -> String {
    static ASKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !ASKED.swap(true, std::sync::atomic::Ordering::AcqRel) {
        let left = std::thread::Builder::new().name("shop switch".to_owned()).spawn(|| {
            std::thread::sleep(DELAY);
            crate::modules::lifecycle::leave();
        });
        // The spawn failing would leave the switch undone: then the title ends at once, as the
        // answer said it would.
        if left.is_err() {
            crate::modules::lifecycle::leave();
        }
    }
    name
}

/// Copies the title folder `from` of the person called `name` into a new person of the installation
/// at `root` and enters them in its list. On an error nothing is left behind.
fn branch(root: &Path, from: &Path, name: &str) -> std::io::Result<Moved> {
    let people = root.join("profiles");
    let data = from.parent().ok_or_else(|| Error::other("no data folder"))?;
    let home = data.parent().ok_or_else(|| Error::other("no person's folder"))?;
    let title = from.file_name().ok_or_else(|| Error::other("no title folder"))?;
    // The launcher's rule: person 1 is the installation itself, others a numbered folder in `people`.
    // Another data folder is one the launcher would not find again.
    let old_id = if same(home, root) {
        "1".to_owned()
    } else if home.parent().is_some_and(|p| same(p, &people)) {
        home.file_name().unwrap_or_default().to_string_lossy().into_owned()
    } else {
        return Err(Error::other(format!("the data folder {} belongs to no person of this installation", data.display())));
    };
    std::fs::create_dir_all(&people)?;
    let list_file = people.join("profiles.txt");
    let mut list = match std::fs::read_to_string(&list_file) {
        Ok(text) => people_in(&text),
        Err(e) if e.kind() == ErrorKind::NotFound => Vec::new(),
        Err(e) => return Err(e),
    };
    if !list.iter().any(|(id, _)| id == "1") {
        let first = if old_id == "1" { name } else { "Player" };
        list.insert(0, ("1".to_owned(), first.to_owned()));
    }
    let id = (2..10_000_u32)
        .map(|n| n.to_string())
        .find(|id| !list.iter().any(|(known, _)| known == id) && !people.join(id).exists())
        .ok_or_else(|| Error::other("no free number for a person"))?;
    let shop = free_name(name, |n| list.iter().any(|(_, known)| known == n));
    let to = people.join(&id);
    // Under a name the launcher does not know until all of it is there.
    let stage = people.join(format!("{id}.new"));
    if stage.exists() {
        std::fs::remove_dir_all(&stage)?;
    }
    let done = fill(&stage, home, from, title, &old_id, name).and_then(|()| {
        std::fs::rename(&stage, &to)?;
        list.push((id.clone(), shop.clone()));
        let text: String = list.iter().map(|(id, name)| format!("{id}\t{name}\r\n")).collect();
        replace(&list_file, text.as_bytes())
    });
    if let Err(e) = done {
        // Ours alone, and in nobody's list.
        let _ = std::fs::remove_dir_all(&stage);
        let _ = std::fs::remove_dir_all(&to);
        return Err(e);
    }
    // Only which person the picker offers first.
    let _ = replace(&people.join("last.txt"), id.as_bytes());
    Ok(Moved { from: from.to_owned(), to: to.join("data").join(title), id, name: shop })
}

/// The new person's folder at `stage`: data, keys and the mark.
fn fill(stage: &Path, home: &Path, from: &Path, title: &std::ffi::OsStr, old_id: &str, name: &str) -> std::io::Result<()> {
    let into = stage.join("data").join(title);
    std::fs::create_dir_all(&into)?;
    for part in TAKEN {
        copy(&from.join(part), &into.join(part))?;
    }
    // Without keys of their own the title would take person 1's.
    let keys = stage.join("controls.ini");
    copy(&home.join("controls.ini"), &keys)?;
    if !keys.exists() {
        write(&keys, b"")?;
    }
    write(&into.join(MARK), format!("from = {old_id}\nname = {name}\n").as_bytes())
}

/// Copies a file or a folder with all in it, each file read back and compared. What is not there is
/// left out. The copies share nothing with the originals (no links).
fn copy(from: &Path, to: &Path) -> std::io::Result<()> {
    let kind = match std::fs::metadata(from) {
        Ok(kind) => kind,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    if kind.is_dir() {
        std::fs::create_dir_all(to)?;
        for entry in std::fs::read_dir(from)? {
            let entry = entry?;
            if LEFT_OUT.iter().any(|n| entry.file_name().eq_ignore_ascii_case(n)) {
                continue;
            }
            copy(&entry.path(), &to.join(entry.file_name()))?;
        }
        return Ok(());
    }
    let bytes = std::fs::read(from)?;
    write(to, &bytes)?;
    if std::fs::read(to)? != bytes {
        return Err(Error::new(ErrorKind::InvalidData, format!("{} was not copied whole", from.display())));
    }
    Ok(())
}

fn write(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut file = std::fs::File::create(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

/// Writes `path` anew in one step: the old file or the new one, never a part.
fn replace(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let new = path.with_extension("txt.new");
    write(&new, bytes)?;
    std::fs::rename(&new, path)
}

fn same(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

/// The launcher's list: a number, a tab and a name on each line (`bin\profile.ps1`).
fn people_in(text: &str) -> Vec<(String, String)> {
    text.trim_start_matches('\u{feff}')
        .lines()
        .filter_map(|line| line.split_once('\t'))
        .map(|(id, name)| (id.trim().to_owned(), name.trim().to_owned()))
        .filter(|(id, name)| !name.is_empty() && !id.starts_with('0') && id.parse::<u16>().is_ok_and(|n| n < 10_000))
        .collect()
}

/// `name` with [`SUFFIX`] behind it, and a number if that is taken, cut to what the title can show.
fn free_name(name: &str, taken: impl Fn(&str) -> bool) -> String {
    let name = name.strip_suffix(SUFFIX).unwrap_or(name);
    let with = |tail: &str| {
        let mut end = name.len().min(LONGEST.saturating_sub(tail.len()));
        while !name.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}{tail}", name[..end].trim_end())
    };
    std::iter::once(with(SUFFIX))
        .chain((2..10_000).map(|n| with(&format!("{SUFFIX}{n}"))))
        .find(|n| !taken(n))
        .unwrap_or_else(|| with(SUFFIX))
}

/// What the menu gets. All of it may be called from any thread.
#[repr(C)]
struct Api {
    magic: u32,
    version: u32,
    /// 1: the saves in use are the shop's own. 0: they are not.
    split: extern "system" fn() -> i32,
    /// Splits the save if it is not: 1 done now, 2 it was before, 3 an older shop save of this
    /// person exists and the title switches to it (then the title ends and the launcher starts it
    /// as that person), 0 refused. `text` gets the new person's name or the reason, UTF-8, ended
    /// by a NUL within `size` bytes.
    begin: extern "system" fn(text: *mut u8, size: usize) -> i32,
}
const _: () = assert!(size_of::<Api>() == 24);
const _: () = assert!(std::mem::offset_of!(Api, split) == 8);
const _: () = assert!(std::mem::offset_of!(Api, begin) == 16);

static API: Api = Api { magic: MAGIC, version: VERSION, split: api_split, begin: api_begin };

extern "system" fn api_split() -> i32 {
    i32::from(split())
}

extern "system" fn api_begin(text: *mut u8, size: usize) -> i32 {
    let (answer, said) = match begin() {
        Ok((answer, said)) => (answer as i32, said),
        Err(why) => {
            tracing::warn!(why, "shop: the save could not be split, nothing is given");
            (0, why)
        }
    };
    // SAFETY: the caller's buffer holds `size` bytes.
    unsafe { put(text, size, &said) };
    answer
}

/// `said`, cut between characters, and a NUL into `text`.
///
/// # Safety
/// `text` is null or holds `size` bytes.
unsafe fn put(text: *mut u8, size: usize, said: &str) {
    if text.is_null() || size == 0 {
        return;
    }
    let mut end = said.len().min(size - 1);
    while !said.is_char_boundary(end) {
        end -= 1;
    }
    // SAFETY: the caller's promise; `end` + 1 bytes are written, at most `size`.
    unsafe {
        text.copy_from_nonoverlapping(said.as_ptr(), end);
        text.add(end).write(0);
    }
}

/// Tells mods where [`Api`] is.
///
/// # Safety
/// No other thread may read or write the environment meanwhile: call it before any mod is loaded.
pub unsafe fn offer() {
    let value = format!("{}:{:x}", std::process::id(), &raw const API as usize);
    // SAFETY: the caller's promise.
    unsafe { std::env::set_var(ADDRESS, value) };
}

#[cfg(test)]
mod tests {
    use super::*;

    const TITLE: &str = "7952987A";

    /// An installation with person 1, a save of two blobs and an old version set aside.
    fn installation(name: &str) -> (PathBuf, PathBuf) {
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("larp-shop-{name}-{}-{unique}", std::process::id()));
        let title = root.join("data").join(TITLE);
        for (file, text) in [
            ("saves/user/id/SARC0015~1/v55/0", "clean"),
            ("saves/set-aside/user/old", "old"),
            ("settings.ini", "gamma = 30"),
            ("crashes.log", "not taken"),
        ] {
            let file = title.join(file);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, text).unwrap();
        }
        std::fs::write(root.join("controls.ini"), "keys").unwrap();
        std::fs::create_dir_all(root.join("profiles")).unwrap();
        std::fs::write(root.join("profiles/profiles.txt"), "1\tPlayer1\r\n").unwrap();
        (root, title)
    }

    #[test]
    fn a_branch_is_a_new_person_with_the_same_saves() {
        let (root, title) = installation("branch");
        let moved = branch(&root, &title, "Player1").unwrap();
        assert_eq!((moved.id.as_str(), moved.name.as_str()), ("2", "Player1 Shop"));
        assert_eq!(moved.to, root.join("profiles").join("2").join("data").join(TITLE));
        let text = |p: PathBuf| std::fs::read_to_string(p).unwrap();
        assert_eq!(text(moved.to.join("saves/user/id/SARC0015~1/v55/0")), "clean");
        assert_eq!(text(moved.to.join("settings.ini")), "gamma = 30");
        assert_eq!(text(root.join("profiles/2/controls.ini")), "keys");
        assert!(moved.to.join(MARK).is_file() && !title.join(MARK).exists());
        assert!(!moved.to.join("saves/set-aside").exists() && !moved.to.join("crashes.log").exists());
        assert_eq!(text(root.join("profiles/profiles.txt")), "1\tPlayer1\r\n2\tPlayer1 Shop\r\n");
        assert_eq!(text(root.join("profiles/last.txt")), "2");
        // The copy is no link: a write there does not reach the person's own save.
        std::fs::write(moved.to.join("saves/user/id/SARC0015~1/v55/0"), "bought").unwrap();
        assert_eq!(text(title.join("saves/user/id/SARC0015~1/v55/0")), "clean");
        // Once more from the clean save: another person, the first one's saves stay.
        let again = branch(&root, &title, "Player1").unwrap();
        assert_eq!((again.id.as_str(), again.name.as_str()), ("3", "Player1 Shop2"));
        assert_eq!(text(moved.to.join("saves/user/id/SARC0015~1/v55/0")), "bought");
        assert_eq!(text(again.to.join("saves/user/id/SARC0015~1/v55/0")), "clean");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_later_person_branches_too() {
        let (root, title) = installation("later");
        let theirs = root.join("profiles/2/data").join(TITLE);
        copy(&title, &theirs).unwrap();
        std::fs::write(root.join("profiles/profiles.txt"), "1\tPlayer1\r\n2\tAnna\r\n").unwrap();
        let moved = branch(&root, &theirs, "Anna").unwrap();
        assert_eq!((moved.id.as_str(), moved.name.as_str()), ("3", "Anna Shop"));
        assert!(std::fs::read_to_string(moved.to.join(MARK)).unwrap().contains("from = 2"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn the_shop_save_left_before_is_taken_up_again() {
        let (root, title) = installation("resume");
        let name = title.file_name().unwrap();
        assert_eq!(played_id(&root, &title).as_deref(), Some("1"));
        // Nothing left behind yet.
        assert!(shop_of(&root, name, "1").is_none());
        let moved = branch(&root, &title, "Player1").unwrap();
        assert_eq!(
            shop_of(&root, name, "1").as_ref().map(|(id, name)| (id.as_str(), name.as_str())),
            Some(("2", moved.name.as_str()))
        );
        // A later person of the installation is known by their folder as well.
        let theirs = root.join("profiles/2/data").join(TITLE);
        assert_eq!(played_id(&root, &theirs).as_deref(), Some("2"));
        // The shop's person is not their own shop.
        assert!(shop_of(&root, name, "2").is_none());
        // A mark pointing elsewhere does not match.
        std::fs::write(moved.to.join(MARK), "from = 9\n").unwrap();
        assert!(shop_of(&root, name, "1").is_none());
        // The person gone from the launcher's list: also nothing.
        std::fs::write(moved.to.join(MARK), format!("from = 1\nname = {}\n", moved.name)).unwrap();
        std::fs::write(root.join("profiles/profiles.txt"), "1\tPlayer1\r\n").unwrap();
        assert!(shop_of(&root, name, "1").is_none());
        // The person gone from the disk.
        std::fs::write(root.join("profiles/profiles.txt"), "1\tPlayer1\r\n2\tPlayer1 Shop\r\n").unwrap();
        std::fs::remove_dir_all(root.join("profiles/2")).unwrap();
        assert!(shop_of(&root, name, "1").is_none());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_failure_leaves_nothing_behind() {
        let (root, title) = installation("failure");
        // The list cannot be replaced: a folder stands where the new one is written.
        std::fs::create_dir_all(root.join("profiles/profiles.txt.new")).unwrap();
        assert!(branch(&root, &title, "Player1").is_err());
        assert!(!root.join("profiles/2").exists() && !root.join("profiles/2.new").exists());
        assert_eq!(std::fs::read_to_string(root.join("profiles/profiles.txt")).unwrap(), "1\tPlayer1\r\n");
        // A data folder the launcher would not find again.
        let (other, _) = installation("other");
        assert!(branch(&other, &title, "Player1").is_err());
        for root in [root, other] {
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn names_fit_and_differ() {
        assert_eq!(free_name("Player1", |_| false), "Player1 Shop");
        assert_eq!(free_name("Player1 Shop", |_| false), "Player1 Shop");
        assert_eq!(free_name("abcdefghijklmno", |_| false), "abcdefghij Shop");
        assert_eq!(free_name("abcdefghijklmno", |n| n == "abcdefghij Shop"), "abcdefghi Shop2");
        assert_eq!(free_name(&"\u{fc}".repeat(7), |_| false), format!("{} Shop", "\u{fc}".repeat(5)));
    }

    #[test]
    fn only_paths_in_the_old_folder_move() {
        let (from, to) = (Path::new("a/data/T"), Path::new("a/profiles/2/data/T"));
        assert_eq!(mapped(Path::new("a/data/T/saves/x"), from, to), Path::new("a/profiles/2/data/T/saves/x"));
        assert_eq!(mapped(Path::new("a/data/T2/x"), from, to), Path::new("a/data/T2/x"));
        assert_eq!(mapped(to, from, to), to);
    }

    #[test]
    fn a_message_is_cut_to_the_buffer() {
        let mut text = [0xff_u8; 4];
        // SAFETY: the buffer and its size; null writes nothing.
        unsafe {
            put(text.as_mut_ptr(), text.len(), "ab\u{fc}d");
            put(std::ptr::null_mut(), 8, "x");
        }
        assert_eq!(text, [b'a', b'b', 0, 0xff]);
    }

    /// The whole way through the title's calls: handles opened before the split save after it.
    #[test]
    fn handles_opened_before_the_split_save_into_the_branch() {
        let (root, title) = installation("handles");
        let moved = branch(&root, &title, "Player1").unwrap();
        let (from, to) = (moved.from.clone(), moved.to.clone());
        crate::modules::xgamesave::split_tests::saves_go_to_the_branch(&from.join("saves"), &to.join("saves"), || {
            assert!(MOVED.set(moved).is_ok(), "the only test that splits the save of this process");
        });
        std::fs::remove_dir_all(root).unwrap();
    }
}
