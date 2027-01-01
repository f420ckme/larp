//! A poll of the host for each of the title's reads (`LARP_FRESH_INPUT=1`;
//! off by default).
//!
//! The poll thread reads the host every [`super::POLL`], and the title takes
//! the newest of its readings once a frame. What it gets is up to a poll old,
//! and older when a busy CPU holds the poll thread up; what reaches the layer
//! after that poll waits for the title's next read, a whole frame. That is
//! the usual case for a mouse button or a notch of the wheel: they come with
//! the window's messages, which the title takes once a frame, so one taken
//! just before the read has not been polled yet.
//!
//! With the switch a read wakes the poll thread and waits for that poll
//! ([`Fresh::before_read`]), at most [`WAIT_MOST_US`]; past that it takes the
//! newest reading there is, as without the switch. The poll thread stays the
//! only one that polls: a second poller could hand the title an older state
//! after a newer one (to `super::taps` a press of its own), and on the
//! title's thread the settings menu and the device callbacks would run under
//! whatever the title holds.
//!
//! `LARP_FRESH_INPUT=measure` changes nothing and logs the same line about
//! the reads, to compare with.

use std::ffi::OsStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread::Thread;

use super::stats::Samples;
use super::{POLL, lock, now};

/// A poll that began this shortly before a read is new enough for it: the
/// title reads its devices one after the other.
const NEW_ENOUGH_US: u64 = 1_000;
/// The longest a read waits for its poll. A poll takes a fraction of a
/// millisecond; the title's frame must not hang on one that is held up.
const WAIT_MOST_US: u64 = 2_000;
/// Reads per line in the log.
const REPORT_EVERY: u64 = 1_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off,
    Measure,
    On,
}

fn mode_of(value: Option<&OsStr>) -> Mode {
    let said = value.and_then(OsStr::to_str).unwrap_or_default();
    if larp_core::switch::match_word(said, &["measure"]).is_some() {
        Mode::Measure
    } else if larp_core::switch::value_on("LARP_FRESH_INPUT", value) {
        Mode::On
    } else {
        Mode::Off
    }
}

/// Of the reads since the last line in the log.
#[derive(Default)]
struct Reads {
    /// From the start of the poll behind a read to the read.
    age: Samples,
    waited: Samples,
    gave_up: u64,
}

pub(super) struct Fresh {
    mode: Mode,
    /// The poll thread, once it runs.
    poller: OnceLock<Thread>,
    /// When the last finished poll began, by [`now`].
    begun: AtomicU64,
    reads: Mutex<Reads>,
}

impl Fresh {
    pub(super) fn from_env() -> Self {
        Self::new(mode_of(std::env::var_os("LARP_FRESH_INPUT").as_deref()))
    }

    fn new(mode: Mode) -> Self {
        Self { mode, poller: OnceLock::new(), begun: AtomicU64::new(0), reads: Mutex::default() }
    }

    /// The calling thread polls from now on.
    pub(super) fn poll_thread(&self) {
        let _ = self.poller.set(std::thread::current());
        match self.mode {
            Mode::Off => {}
            Mode::Measure => tracing::info!("input: the age of the title's reads is measured (LARP_FRESH_INPUT=measure)"),
            Mode::On => {
                use windows_sys::Win32::System::Threading::{
                    GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
                };
                // SAFETY: this thread only; the title's frame waits for its
                // short polls, which a busy CPU should not put behind the
                // title's workers.
                unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
                tracing::info!("input: the host is polled anew for each of the title's reads (LARP_FRESH_INPUT)");
            }
        }
    }

    /// The poll thread's rest between two polls; a read ends it.
    pub(super) fn rest(&self) {
        if self.mode == Mode::On { std::thread::park_timeout(POLL) } else { std::thread::sleep(POLL) }
    }

    /// The readings of a poll that began at `begun` are there.
    pub(super) fn polled(&self, begun: u64) {
        // Release: pairs with the Acquire load in `before_read`, which then
        // takes those readings.
        self.begun.store(begun, Ordering::Release);
    }

    /// The title is about to take the newest reading.
    pub(super) fn before_read(&self) {
        if self.mode == Mode::Off {
            return;
        }
        // A device callback of the title's runs on the poll thread and may
        // read: it cannot wait for itself.
        let Some(poller) = self.poller.get().filter(|t| t.id() != std::thread::current().id()) else {
            return;
        };
        let begun = || self.begun.load(Ordering::Acquire);
        let asked = now();
        let in_time = self.mode == Mode::Measure
            || wait_for_poll(asked, begun, now, || poller.unpark(), std::thread::yield_now);
        self.note(asked, now(), begun(), in_time);
    }

    fn note(&self, asked: u64, read: u64, begun: u64, in_time: bool) {
        let mut reads = lock(&self.reads);
        reads.age.add(read.saturating_sub(begun));
        reads.waited.add(read.saturating_sub(asked));
        reads.gave_up += u64::from(!in_time);
        if reads.age.count() < REPORT_EVERY {
            return;
        }
        let Reads { mut age, mut waited, gave_up } = std::mem::take(&mut *reads);
        drop(reads);
        tracing::info!(
            mode = ?self.mode,
            age_ms = age.ms(),
            waited_ms = waited.ms(),
            gave_up,
            "input: how old the host's state was at the title's last {REPORT_EVERY} reads (median/worst)"
        );
    }
}

/// Waits for a poll new enough for a read at `asked`: `begun` is when the
/// last finished poll began, `wake` has one made if that is too long ago.
/// False: it took longer than [`WAIT_MOST_US`].
fn wait_for_poll(
    asked: u64,
    begun: impl Fn() -> u64,
    now: impl Fn() -> u64,
    wake: impl FnOnce(),
    mut pause: impl FnMut(),
) -> bool {
    let new_enough = || begun().saturating_add(NEW_ENOUGH_US) >= asked;
    if new_enough() {
        return true;
    }
    wake();
    while !new_enough() {
        if now() >= asked.saturating_add(WAIT_MOST_US) {
            return false;
        }
        pause();
    }
    true
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    /// A read at `asked` with the last poll begun at `begun`; the poll that
    /// `wake` starts begins `delay` later and takes `takes`. Gives whether
    /// the read got its poll, when it went on, and the wakes.
    fn read(asked: u64, begun: u64, delay: u64, takes: u64) -> (bool, u64, u32) {
        let (clock, last, wakes) = (Cell::new(asked), Cell::new(begun), Cell::new(0));
        let next = Cell::new(None);
        let ok = wait_for_poll(
            asked,
            || last.get(),
            || clock.get(),
            || {
                wakes.set(wakes.get() + 1);
                next.set(Some(clock.get() + delay));
            },
            || {
                clock.set(clock.get() + 10);
                if let Some(at) = next.get()
                    && clock.get() >= at + takes
                {
                    last.set(at);
                }
            },
        );
        (ok, clock.get(), wakes.get())
    }

    #[test]
    fn a_read_takes_a_poll_that_just_began_and_wakes_nobody() {
        assert_eq!(read(50_000, 50_000, 0, 0), (true, 50_000, 0));
        assert_eq!(read(50_000, 50_000 - NEW_ENOUGH_US, 0, 0), (true, 50_000, 0));
    }

    #[test]
    fn a_read_after_an_older_poll_waits_for_one_made_for_it() {
        // 5 ms after the last poll: 60 us to wake the thread, 200 us to poll.
        assert_eq!(read(50_000, 45_000, 60, 200), (true, 50_260, 1));
        assert_eq!(read(50_000, 50_000 - NEW_ENOUGH_US - 1, 0, 50), (true, 50_050, 1));
    }

    #[test]
    fn a_held_up_poll_costs_the_title_at_most_the_limit() {
        assert_eq!(read(50_000, 41_000, 30_000, 200), (false, 50_000 + WAIT_MOST_US, 1));
    }

    #[test]
    fn a_read_on_the_poll_thread_or_without_one_does_not_wait() {
        let fresh = Fresh::new(Mode::On);
        fresh.before_read();
        fresh.poller.set(std::thread::current()).expect("no poll thread yet");
        fresh.before_read();
        assert_eq!(lock(&fresh.reads).age.count(), 0);
    }

    #[test]
    fn the_switch_is_off_unless_asked_and_can_only_measure() {
        assert_eq!(mode_of(None), Mode::Off);
        for (value, mode) in [
            ("", Mode::Off),
            ("0", Mode::Off),
            ("off ", Mode::Off),
            ("1", Mode::On),
            ("on", Mode::On),
            (" Measure ", Mode::Measure),
        ] {
            assert_eq!(mode_of(Some(OsStr::new(value))), mode, "{value:?}");
        }
    }
}
