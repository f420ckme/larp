//! Lab build only: what a frame records (`LARP_LAB_COUNT=1`), and parts left out to find the most a
//! change could gain (`LARP_LAB_SKIP=<bits>`; the picture may be wrong with it).
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

pub(crate) const TITLE: usize = 0;
pub(crate) const CALLS: usize = 1;
pub(crate) const GLOBALS: usize = 2;
pub(crate) const BUFFERS: usize = 3;
pub(crate) const TEXTURES: usize = 4;
pub(crate) const SYNC: usize = 5;
pub(crate) const CLAMP: usize = 6;
pub(crate) const DISPATCH: usize = 7;
pub(crate) const INDIRECT: usize = 8;
pub(crate) const ORDERED: usize = 9;
pub(crate) const FIRST: usize = 10;
pub(crate) const TO_COMPUTE: usize = 11;
pub(crate) const TO_GRAPHICS: usize = 12;
pub(crate) const RATE: usize = 13;
pub(crate) const SKIPPED: usize = 14;
const NAMES: [&str; 28] = [
    "title barrier calls", "barrier calls", "globals", "buffers", "textures", "sync waits", "clamp waits",
    "direct dispatches", "indirect dispatches", "dispatches behind a barrier", "first dispatches of a list",
    "graphics to compute", "compute to graphics", "shading rate calls", "barriers left out",
    "table lists", "table copies", "table bytes",
    "root constants in place, fed", "copied, fed", "in place, other", "copied, other",
    "twin views", "twin us", "null twins", "null twin us", "table constants", "table constant us",
];
static N: [AtomicU64; 28] = [const { AtomicU64::new(0) }; 28];
pub(crate) const TWIN: usize = 22;
pub(crate) const NO_TWIN: usize = 24;
pub(crate) const TABLE_CONSTANTS: usize = 26;
/// Runs `f`, counted at `i` and timed at `i + 1` (in ns there, us in the line).
pub(crate) fn timed<R>(i: usize, f: impl FnOnce() -> R) -> R {
    if !on() {
        return f();
    }
    let since = std::time::Instant::now();
    let r = f();
    N[i].fetch_add(1, Relaxed);
    N[i + 1].fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
    r
}
/// What the variant measured now changes (`@mode=<bits>`): 1 a draw is three vertices of one instance, 2 a dispatch is
/// one group, 4 only barriers that change a layout are recorded, 8 all is bound but no draw or dispatch recorded, 16 scissors of one pixel.
static MODE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
#[inline]
pub(crate) fn mode(bit: u32) -> bool {
    MODE.load(Relaxed) & bit != 0
}
pub(crate) fn set_mode(bits: u32) {
    MODE.store(bits, Relaxed);
}
/// The idle time of the card (us) taken from its clock by the frame-rate line.
pub(crate) static IDLE: AtomicU64 = AtomicU64::new(0);
type Kind = (u8, [u32; 2], [u32; 2]);
static KINDS: Mutex<Option<HashMap<Kind, u64>>> = Mutex::new(None);
thread_local! {
    static BARRIERS: Cell<u64> = const { Cell::new(0) };
    /// The list last worked on, whether its last work was compute, and the barrier calls by then.
    static LAST: Cell<(usize, bool, u64)> = const { Cell::new((0, false, 0)) };
}

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_LAB_COUNT").is_ok_and(|v| v == "1"))
}
pub(crate) fn skip() -> u32 {
    static SKIP: OnceLock<u32> = OnceLock::new();
    *SKIP.get_or_init(|| std::env::var("LARP_LAB_SKIP").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
        | SKIP_NOW.load(Relaxed)
}
pub(crate) fn add(i: usize, n: usize) {
    if on() {
        N[i].fetch_add(n as u64, Relaxed);
    }
}
/// The barrier calls of this thread so far, told apart by thread (never 0).
pub(crate) fn barriers() -> u64 {
    thread_local!(static ME: u8 = const { 0 });
    ME.with(|me| (std::ptr::from_ref(me) as u64) << 32) ^ (BARRIERS.get() << 1) ^ 0x4000_0000_0000_0000
}
/// One `Barrier` call.
pub(crate) fn barrier(kinds: impl Iterator<Item = Kind>) {
    BARRIERS.set(BARRIERS.get() + 1);
    if on() {
        let mut map = KINDS.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::default);
        for k in kinds {
            *map.entry(k).or_default() += 1;
        }
    }
}
static PROGRAMS: Mutex<Option<HashMap<std::borrow::Cow<'static, str>, [u64; 2]>>> = Mutex::new(None);

/// A draw or a dispatch recorded into `list`.
pub(crate) fn work(list: usize, compute: bool, indirect: bool, name: impl FnOnce() -> std::borrow::Cow<'static, str>) {
    if !on() {
        return;
    }
    let (at, was, barriers) = LAST.get();
    let now = BARRIERS.get();
    if compute {
        let mut map = PROGRAMS.lock().unwrap_or_else(|e| e.into_inner());
        let n = map.get_or_insert_with(HashMap::default).entry(name()).or_default();
        n[0] += 1;
        n[1] += u64::from(at != list || !was || now != barriers);
    }
    if compute {
        add(if indirect { INDIRECT } else { DISPATCH }, 1);
        if at != list {
            add(FIRST, 1);
        } else if !was {
            add(TO_COMPUTE, 1);
        } else if now != barriers {
            add(ORDERED, 1);
        }
    } else if at == list && was {
        add(TO_GRAPHICS, 1);
    }
    LAST.set((list, compute, now));
}
/// The title's `RSSetShadingRate`.
pub(crate) fn shading_rate(rate: u32, combiners: *const [u32; 2]) {
    static SEEN: Mutex<Vec<(u32, Option<[u32; 2]>)>> = Mutex::new(Vec::new());
    if !on() {
        return;
    }
    add(RATE, 1);
    // SAFETY: the title passes two combiners or none.
    let c = (!combiners.is_null()).then(|| unsafe { combiners.read_unaligned() });
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 40 && !seen.contains(&(rate, c)) {
        seen.push((rate, c));
        tracing::info!("lab: shading rate {rate:#x} combiners {c:?}");
    }
}
/// Whether a barrier orders shader work only, not an indirect record, a structure or a copy.
pub(crate) fn shading_only(sync: [u32; 2], access: [u32; 2]) -> bool {
    const OTHER: u32 = 0x200 | 0x400 | 0x800 | 0x4000 | 0x8000 | 0x4;
    let all = sync == [1, 1] && access == [0, 0];
    (skip() & 2 != 0 && all) || (!all && (access[0] | access[1]) & OTHER == 0 && (sync[0] | sync[1]) & (0x800 | 0x80_0000 | 0x100_0000 | 0x200) == 0)
}
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let text: Vec<String> =
        NAMES.iter().zip(&N).map(|(name, n)| format!("{:.1} {name}", n.swap(0, Relaxed) as f64 / frames / if name.ends_with(" us") { 1000.0 } else { 1.0 })).collect();
    tracing::info!("lab per frame: {}", text.join(", "));
    let mut programs: Vec<_> = PROGRAMS.lock().unwrap_or_else(|e| e.into_inner()).take().into_iter().flatten().collect();
    programs.sort_by_key(|p| std::cmp::Reverse(p.1[0]));
    let text: Vec<String> = programs
        .iter()
        .take(600)
        .map(|(name, n)| format!("{name} {:.2} {:.2}", n[0] as f64 / frames, n[1] as f64 / frames))
        .collect();
    tracing::info!("lab programs per frame ({}): {}", programs.len(), text.join("; "));
    let mut kinds: Vec<_> = KINDS.lock().unwrap_or_else(|e| e.into_inner()).take().into_iter().flatten().collect();
    kinds.sort_by_key(|k| std::cmp::Reverse(k.1));
    let text: Vec<String> = kinds
        .iter()
        .take(40)
        .map(|((kind, a, b), n)| {
            format!("{}{:x}>{:x}/{:x}>{:x} {:.1}", ["G", "B", "T"][*kind as usize], a[0], a[1], b[0], b[1], *n as f64 / frames)
        })
        .collect();
    tracing::info!("lab barrier kinds per frame ({}): {}", kinds.len(), text.join("; "));
}

/// The title's program names, one line `hash<TAB>name` each (`LARP_LAB_NAMES=<file>`): what `LARP_SHADER_NAMES` reads.
pub(crate) fn name(stage: &str, hash: &str, container: &[u8]) {
    static FILE: OnceLock<Option<Mutex<std::fs::File>>> = OnceLock::new();
    let Some(file) = FILE.get_or_init(|| {
        let path = std::env::var_os("LARP_LAB_NAMES")?;
        std::fs::OpenOptions::new().create(true).append(true).open(path).ok().map(Mutex::new)
    }) else {
        return;
    };
    const END: &[u8] = b"_Wrapped";
    let end = container.windows(END.len()).position(|w| w == END);
    let name = end.map_or(String::new(), |end| {
        let start = container[..end].iter().rposition(|b| !(b.is_ascii_alphanumeric() || b"_:./- ".contains(b)));
        String::from_utf8_lossy(&container[start.map_or(0, |i| i + 1)..end]).into_owned()
    });
    KNOWN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::default).insert(hash.to_owned(), name.clone());
    // The console containers of the programs whose names hold a word of `LARP_LAB_CONTAINERS=<folder>|<word>[,<word>]`.
    static KEEP: OnceLock<Option<(std::path::PathBuf, Vec<String>)>> = OnceLock::new();
    if let Some((folder, words)) = KEEP.get_or_init(|| {
        let value = std::env::var("LARP_LAB_CONTAINERS").ok()?;
        let (folder, words) = value.split_once('|')?;
        std::fs::create_dir_all(folder).ok()?;
        Some((folder.into(), words.split(',').map(str::to_owned).collect()))
    }) && words.iter().any(|word| name.contains(word.as_str()) || hash == word)
    {
        let _ = std::fs::write(folder.join(format!("{hash}.{stage}.bin")), container);
    }
    use std::io::Write;
    let _ = writeln!(file.lock().unwrap_or_else(|e| e.into_inner()), "{hash}\t{stage}\t{name}");
}

/// The programs' names by hash.
static KNOWN: Mutex<Option<HashMap<String, String>>> = Mutex::new(None);
/// The set of programs left out now (a bit of [`VARIANTS`]), and barrier bits as [`skip`]'s.
static ACTIVE: AtomicU64 = AtomicU64::new(0);
static SKIP_NOW: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// Whether shaders read the view heaps' tables in the PC's memory, as without `LARP_TABLES_ON_CARD`.
static PC_TABLES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) fn pc_tables() -> bool {
    PC_TABLES.load(Relaxed)
}
pub(crate) fn tables(copies: usize, bytes: u64) {
    add(15, 1);
    add(16, copies);
    add(17, bytes as usize);
}
/// A table's constant view bound as a root constant buffer view.
pub(crate) fn constants(in_place: bool, fed: bool) {
    add(18 + usize::from(!in_place) + 2 * usize::from(!fed), 1);
}
static VARIANTS: OnceLock<Vec<(String, Vec<String>)>> = OnceLock::new();

/// Whether the variant measured now leaves out the work of `p`.
pub(crate) fn left_out(p: &crate::pipeline::host::HostPipeline) -> bool {
    let active = ACTIVE.load(Relaxed);
    active != 0
        && active
            & *p.lab_family.get_or_init(|| {
                let known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
                let names: Vec<&str> = p
                    .stages
                    .iter()
                    .filter_map(|s| known.as_ref()?.get(s.shader.hash.as_str()).map(String::as_str))
                    .collect();
                let mut set = 0;
                for (i, (_, words)) in VARIANTS.get().into_iter().flatten().enumerate() {
                    let hit = |w: &String| {
                        w == "@all" || names.iter().any(|n| n.contains(w.as_str())) || p.stages.iter().any(|s| s.shader.hash.as_str() == w)
                    };
                    set |= u64::from(words.iter().any(hit)) << (i as u32 % 64);
                }
                set
            })
            != 0
}

/// A frame presented, `us` after the one before: with `LARP_LAB_CYCLE=<file>` (lines `name<TAB>word,word`), once the
/// file is there, each variant is measured for a window between two windows with nothing left out.
pub(crate) fn frame(us: u32) {
    use std::time::Instant;
    struct Cycle {
        at: usize,
        since: Instant,
        took: Vec<u32>,
        idle: Option<u64>,
        asked: Instant,
    }
    static CYCLE: Mutex<Option<Cycle>> = Mutex::new(None);
    static FILE: OnceLock<Option<String>> = OnceLock::new();
    let Some(file) = FILE.get_or_init(|| std::env::var("LARP_LAB_CYCLE").ok()) else { return };
    let mut cycle = CYCLE.lock().unwrap_or_else(|e| e.into_inner());
    let c = cycle.get_or_insert_with(|| Cycle { at: 0, since: Instant::now(), took: Vec::new(), idle: None, asked: Instant::now() });
    let Some(variants) = VARIANTS.get() else {
        if c.asked.elapsed().as_secs() >= 1 {
            c.asked = Instant::now();
            if let Ok(text) = std::fs::read_to_string(file) {
                let read = text
                    .lines()
                    .filter_map(|l| l.trim_end().split_once('\t'))
                    .map(|(n, w)| (n.to_owned(), w.split(',').map(str::to_owned).collect()))
                    .collect();
                let _ = VARIANTS.set(read);
                c.since = Instant::now();
            }
        }
        return;
    };
    const SETTLE: f32 = 0.8;
    static LONG: OnceLock<f32> = OnceLock::new();
    let window = *LONG.get_or_init(|| std::env::var("LARP_LAB_WINDOW").ok().and_then(|v| v.parse().ok()).unwrap_or(3.0));
    let gone = c.since.elapsed().as_secs_f32();
    if gone > SETTLE {
        c.took.push(us);
        c.idle.get_or_insert_with(|| IDLE.load(Relaxed) + crate::host::card_idle_us());
    }
    if gone < window || variants.is_empty() {
        return;
    }
    let which = (c.at % 2 == 1).then(|| c.at / 2 % variants.len());
    c.took.sort_unstable();
    let n = c.took.len().max(1);
    let mean = c.took.iter().map(|&t| f64::from(t)).sum::<f64>() / n as f64 / 1000.0;
    // The mean of the middle four fifths: a hitch does not count.
    let cut = &c.took[n / 10..(n - n / 10).min(c.took.len()).max(n / 10)];
    let core = cut.iter().map(|&t| f64::from(t)).sum::<f64>() / cut.len().max(1) as f64 / 1000.0;
    let idle = c.idle.take().map_or(0, |i| (IDLE.load(Relaxed) + crate::host::card_idle_us()).saturating_sub(i));
    let idle = idle as f64 / n.saturating_sub(1).max(1) as f64 / 1000.0;
    tracing::info!("lab window {}: core {core:.3} mean {mean:.3} n {n} idle {idle:.3}", which.map_or("basis", |i| variants[i].0.as_str()));
    c.took.clear();
    c.at += 1;
    c.since = Instant::now();
    let next = (c.at % 2 == 1).then(|| c.at / 2 % variants.len());
    ACTIVE.store(next.map_or(0, |i| 1u64 << (i as u32 % 64)), Relaxed);
    let bits = next.and_then(|i| variants[i].1.iter().find_map(|w| w.strip_prefix("@skip=")?.parse().ok())).unwrap_or(0);
    SKIP_NOW.store(bits, Relaxed);
    let bits = next.and_then(|i| variants[i].1.iter().find_map(|w| w.strip_prefix("@mode=")?.parse().ok())).unwrap_or(0);
    MODE.store(bits, Relaxed);
    PC_TABLES.store(next.is_some_and(|i| variants[i].1.iter().any(|w| w == "@pctables")), Relaxed);
}

/// `LARP_CHECK_SHIFTS=1`: looks whether the words of tables' lists give the shift of the slot they name
/// (`LARP_PACKED_SHIFTS`) for as long as a list that named it may run: at every bind, and wherever the
/// shift of a slot changes.
pub(crate) fn check_shifts() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_CHECK_SHIFTS").is_ok_and(|v| v == "1"))
}
/// By slot, the serial of the last draw state that named it.
static NAMED: OnceLock<Box<[AtomicU64]>> = OnceLock::new();
/// Words looked at, words with another shift than their slot, slots whose shift changed, of them under a
/// live list that named them.
static SHIFTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) fn named(words: &[u32], serial: u64, shift_of: impl Fn(u32) -> u32) {
    let named = NAMED.get_or_init(|| (0..1 << 20).map(|_| AtomicU64::new(0)).collect());
    for &word in words.iter().filter(|&&w| w >> 31 == 0) {
        let slot = word & 0x0fff_ffff;
        if let Some(n) = named.get(slot as usize) {
            n.fetch_max(serial, Relaxed);
        }
        let shift = shift_of(slot);
        if shift <= 12 && (word >> 26) & 12 != shift && SHIFTS[1].fetch_add(1, Relaxed) < 16 {
            tracing::warn!(slot, word = format_args!("{word:#x}"), shift, "check: a list's word gives another shift than its slot has");
        }
    }
    let before = SHIFTS[0].fetch_add(words.len() as u64, Relaxed);
    if (before + words.len() as u64) >> 24 != before >> 24 {
        let n = SHIFTS.each_ref().map(|n| n.load(Relaxed));
        tracing::info!(words = n[0], other_shift = n[1], changed = n[2], under_a_live_list = n[3], "check: shifts of tables' lists");
    }
}

pub(crate) fn shift_changes(slot: u32, from: u32, to: u32) {
    if !check_shifts() || from > 12 {
        return;
    }
    SHIFTS[2].fetch_add(1, Relaxed);
    let serial = NAMED.get().and_then(|n| n.get(slot as usize)).map_or(0, |n| n.load(Relaxed));
    if serial != 0 && crate::descriptor::stage::lives(serial) && SHIFTS[3].fetch_add(1, Relaxed) < 16 {
        tracing::warn!(slot, from, to, serial, "check: a slot's shift changes while a list that named it is live");
    }
}
