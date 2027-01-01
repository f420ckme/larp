//! The title's wait inside a game tick, moved in front of it
//! (`LARP_TICK_PACING=1`), and the log's line of how old a frame's input is
//! when its picture is done (always).
//!
//! The title reads its pads where a tick starts ([`crate::reflex`]). Then it
//! works, waits for its render thread to be through with the frame before
//! (`crate::framewaits`), flips the frame heaps and builds the frame. Where
//! the card or the render thread is the limit, the input grows old in that
//! wait. The driver's sleep before the tick is there to take it, but it does
//! not sleep while the layer's frame generation ([`crate::dlssfg`]) presents
//! two pictures to each tick.
//!
//! How long a tick was held back and how long it then waited for the render
//! thread are together what the next one may be held, less a margin: a
//! later start then shortens the wait and moves nothing behind it. The margin
//! grows with each held tick that found nothing left to wait for, and shrinks
//! slowly while there is something.
//!
//! A tick waits for the title's own jobs too, which a later start does not
//! shorten. The waits are told apart by the object waited for: the one that
//! ticks not held back wait for longest is the render thread's. Were that
//! wrong, the holds would grow without end, so one that reaches the most
//! there can be ends the pacing for a while. Nor is a tick held while the
//! card stands idle for long, as the processor is the limit then.
//!
//! The frames' numbers are Reflex's, so there is neither pacing nor a line
//! without its markers, nor through Streamline, which paces for itself.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

/// The most frames kept whose tick has started and whose work is not done.
const FRAMES: usize = 8;
/// The finished frames the card's time for a frame is a mean of, those of
/// them that show a shorter one first, and how many it takes at least.
const WORKS: usize = 8;
const NEWEST: usize = 3;
const LEAST: usize = 4;
/// A frame that took longer is a load or a hitch: what was learned before it
/// says nothing of the frames after it.
const HITCH_US: u64 = 150_000;
/// The longest a tick is held, and that as a share of the card's time for a
/// frame.
const MOST_US: u64 = 40_000;
const MOST_PERCENT: u64 = 75;
/// A shorter rest is not slept.
const REST_US: u64 = 300;
/// The ticks in turn that show which object the render thread's wait is at.
const SEEN: usize = 8;
/// The margin: at least, at first and at most.
const MARGIN_US: [i64; 3] = [2_500, 5_000, 20_000];
/// A held tick that waited for less came too late. One in fifty such keeps
/// the margin where it is.
const LATE_US: u64 = 1_000;
const LATE_STEP_US: i64 = 1_000;
const CALM_US: i64 = 20;
/// The ticks without a hold after one that reached the most.
const RESTING: u64 = 600;
/// The processor is the limit where the card is idle for more than this
/// share of a frame.
const IDLE_PERCENT: u64 = 20;
/// The most samples of a kind kept for the log's line.
const SAMPLES: usize = 2_048;

/// `LARP_TICK_PACING`: `1` holds ticks back, `measure` only looks at their
/// waits.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Off,
    Measure,
    On,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var("LARP_TICK_PACING").unwrap_or_default();
        if larp_core::switch::match_word(&value, &["measure"]).is_some() {
            return Mode::Measure;
        }
        if !larp_core::switch::on("LARP_TICK_PACING") {
            return Mode::Off;
        }
        tracing::info!("tick pacing: on, a game tick starts later by what it would wait for the render thread (LARP_TICK_PACING=1)");
        Mode::On
    })
}

/// Whether the title's waits are to go through [`title_wait`].
pub(crate) fn watches_waits() -> bool {
    mode() != Mode::Off
}

/// How long a tick has waited so far, by the object waited for.
#[derive(Clone, Copy, Debug, Default)]
struct Waits([(usize, u64); 12]);

impl Waits {
    /// (A tick waits for more objects than there is room for, most of them
    /// for no time to speak of: the shortest makes way.)
    fn add(&mut self, object: usize, us: u64) {
        if let Some(of) = self.0.iter_mut().find(|w| w.0 == object) {
            of.1 += us;
        } else if let Some(least) = self.0.iter_mut().min_by_key(|w| w.1)
            && least.1 < us
        {
            *least = (object, us);
        }
    }

    fn of(&self, object: usize) -> u64 {
        self.0.iter().find(|w| w.0 == object).map_or(0, |w| w.1)
    }

    fn longest(&self) -> (usize, u64) {
        self.0.into_iter().max_by_key(|w| w.1).unwrap_or_default()
    }

    /// The waits of a tenth of a millisecond and more, for the log.
    fn text(&self) -> String {
        let of = |w: &(usize, u64)| format!("{:x}: {:.1}", w.0, w.1 as f64 / 1e3);
        self.0.iter().filter(|w| w.1 >= 100).map(of).collect::<Vec<_>>().join(", ")
    }
}

/// A frame from the start of its tick on. Times are [`micros`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Frame {
    id: u64,
    tick: u64,
    /// How long the tick was held back before that.
    held: u64,
    /// When its tick flipped the frame heaps: only then is there a frame.
    flip: Option<u64>,
    /// How long the tick waited for the render thread before that.
    stood: u64,
    /// The lead of its first submission, and the least of all of them.
    first: Option<i64>,
    lead: Option<i64>,
}

/// What a submission to the graphics queue is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum What {
    /// Work of the frame the submit thread is in.
    Part,
    /// The last of it; `true`: with the title's own picture into the window.
    Last(bool),
    /// No frame's work; `true`: the own picture of the frame presented last.
    Other(bool),
}

#[derive(Clone, Copy, Debug)]
struct Sent {
    number: u64,
    at: u64,
    /// The frame whose work it is, 0 for none.
    frame: u64,
    last: bool,
    /// The start of the tick whose own picture it brings into the window.
    shows: Option<u64>,
}

/// The newest finished frame, when the card was done with it, and how long
/// the card had stood idle by then in all.
#[derive(Clone, Copy, Debug)]
struct Done {
    frame: Frame,
    at: u64,
    idle: u64,
}

/// Since the last line, in microseconds.
#[derive(Default)]
struct Counts {
    /// From a tick's start to the end of its frame's work on the card, and
    /// to the title's own picture in the window.
    done: Vec<i64>,
    shown: Vec<i64>,
    /// From a tick's start to its flip of the frame heaps.
    built: Vec<i64>,
    /// The wait for the render thread in that.
    stood: Vec<i64>,
    /// The last tick's waits by object, and the render thread's.
    waits: (Waits, usize),
    /// The lead of a frame's first submission, and its least lead.
    first: Vec<i64>,
    lead: Vec<i64>,
    ticks: u64,
    /// Frames built and not finished, summed over the ticks.
    under_way: u64,
    held: u64,
    held_us: u64,
    longest_us: u64,
    idle_us: u64,
}

struct Pacer {
    /// Frames whose tick has started since [`Pacer::done`]'s, oldest first.
    frames: VecDeque<Frame>,
    /// Submissions the card is not known to be done with, by number.
    flying: VecDeque<Sent>,
    /// The frame the submit thread is in (0: none), and the start of the
    /// tick of the one it presented last.
    current: u64,
    presented: Option<u64>,
    /// When the card was done with the last submission that landed.
    free: Option<u64>,
    done: Option<Done>,
    /// The card's time for each of the last frames, idle time taken out.
    works: VecDeque<u64>,
    /// How long it stood idle in each of those.
    idles: VecDeque<u64>,
    /// The object the update thread waits at for the render thread, 0 while
    /// not known, and how many ticks in turn waited longest for it, or for
    /// another.
    object: usize,
    seen: (usize, usize),
    /// How long each of the last ticks was held and waited.
    spare: VecDeque<u64>,
    /// Ticks still to go without a hold.
    resting: u64,
    margin: i64,
    counts: Counts,
}

impl Pacer {
    const fn new() -> Self {
        Self {
            frames: VecDeque::new(),
            flying: VecDeque::new(),
            current: 0,
            presented: None,
            free: None,
            done: None,
            works: VecDeque::new(),
            idles: VecDeque::new(),
            object: 0,
            seen: (0, 0),
            spare: VecDeque::new(),
            resting: 0,
            margin: MARGIN_US[1],
            counts: Counts {
                done: Vec::new(),
                shown: Vec::new(),
                built: Vec::new(),
                stood: Vec::new(),
                waits: (Waits([(0, 0); 12]), 0),
                first: Vec::new(),
                lead: Vec::new(),
                ticks: 0,
                under_way: 0,
                held: 0,
                held_us: 0,
                longest_us: 0,
                idle_us: 0,
            },
        }
    }

    /// The tick of frame `id` starts now, held back for `held` before.
    fn tick_begins(&mut self, id: u64, now: u64, held: u64) {
        self.counts.ticks += 1;
        self.resting = self.resting.saturating_sub(1);
        self.counts.under_way += self.under_way();
        if held != 0 {
            self.counts.held += 1;
            self.counts.held_us += held;
            self.counts.longest_us = self.counts.longest_us.max(held);
        }
        if self.frames.len() >= FRAMES {
            self.frames.pop_front();
        }
        self.frames.push_back(Frame { id, tick: now, held, ..Frame::default() });
    }

    /// Frames that were built and are not finished.
    fn under_way(&self) -> u64 {
        self.frames.iter().filter(|f| f.flip.is_some()).count() as u64
    }

    /// The tick of frame `id` flips the frame heaps, with `waits` behind it.
    fn flipped(&mut self, id: u64, now: u64, waits: &Waits) {
        let Some(frame) = self.frames.iter_mut().find(|f| f.id == id && f.flip.is_none()) else { return };
        frame.flip = Some(now);
        if frame.held == 0 {
            let (object, us) = waits.longest();
            if us >= LATE_US {
                self.seen = (object, if self.seen.0 == object { self.seen.1 + 1 } else { 1 });
                if self.seen.1 >= SEEN && self.object != object {
                    self.object = object;
                    self.spare.clear();
                }
            }
        }
        self.counts.waits = (*waits, self.object);
        if self.object == 0 {
            return;
        }
        let stood = waits.of(self.object);
        frame.stood = stood;
        if self.spare.len() >= WORKS {
            self.spare.pop_front();
        }
        self.spare.push_back(frame.held + stood);
        if frame.held != 0 {
            let change = if stood < LATE_US { LATE_STEP_US } else { -CALM_US };
            self.margin = (self.margin + change).clamp(MARGIN_US[0], MARGIN_US[2]);
        }
    }

    /// Submission `number` is sent now.
    fn sent(&mut self, number: u64, now: u64, what: What) {
        let tick_of = |id: u64| self.frames.iter().find(|f| f.id == id && id != 0).map(|f| f.tick);
        let (frame, last, shows) = match what {
            What::Part => (self.current, false, None),
            What::Last(own) => {
                self.presented = tick_of(self.current);
                (std::mem::take(&mut self.current), true, self.presented.filter(|_| own))
            }
            What::Other(own) => (0, false, self.presented.filter(|_| own)),
        };
        // Two threads send, so a number can come behind a higher one.
        let at = self.flying.iter().rposition(|s| s.number < number).map_or(0, |i| i + 1);
        self.flying.insert(at, Sent { number, at: now, frame, last, shows });
        // (Never reached while submissions land: each takes those before it.)
        if self.flying.len() > SAMPLES {
            self.flying.pop_front();
        }
    }

    /// The card is done with every submission up to `number`; `idle`: how
    /// long it has stood idle so far in all.
    fn landed(&mut self, number: u64, now: u64, idle: u64) {
        while self.flying.front().is_some_and(|s| s.number <= number)
            && let Some(sent) = self.flying.pop_front()
        {
            if let Some(free) = self.free.replace(now)
                && let Some(frame) = self.frames.iter_mut().find(|f| f.id == sent.frame)
            {
                let lead = free as i64 - sent.at as i64;
                frame.first.get_or_insert(lead);
                frame.lead = Some(frame.lead.map_or(lead, |least| least.min(lead)));
            }
            if let Some(tick) = sent.shows {
                sample(&mut self.counts.shown, now.saturating_sub(tick) as i64);
            }
            if sent.last {
                self.finished(sent.frame, now, idle);
            }
        }
    }

    /// The card is done with the last of frame `id`'s work.
    fn finished(&mut self, id: u64, now: u64, idle: u64) {
        let Some(place) = self.frames.iter().position(|f| f.id == id) else {
            // A frame no tick made (a loading screen): the ticks after it
            // follow other times.
            self.done = None;
            self.forget();
            return;
        };
        let frame = self.frames[place];
        self.frames.drain(..=place);
        let counts = &mut self.counts;
        sample(&mut counts.done, now.saturating_sub(frame.tick) as i64);
        if let Some(flip) = frame.flip {
            sample(&mut counts.built, flip.saturating_sub(frame.tick) as i64);
            sample(&mut counts.stood, frame.stood as i64);
        }
        for (samples, lead) in [(&mut counts.first, frame.first), (&mut counts.lead, frame.lead)] {
            if let Some(lead) = lead {
                sample(samples, lead);
            }
        }
        let Some(before) = self.done.replace(Done { frame, at: now, idle }) else { return };
        let took = now.saturating_sub(before.at);
        let stood = idle.saturating_sub(before.idle).min(took);
        counts.idle_us += stood;
        if took > HITCH_US {
            self.forget();
            return;
        }
        if self.works.len() >= WORKS {
            self.works.pop_front();
            self.idles.pop_front();
        }
        self.works.push_back(took - stood);
        self.idles.push_back(stood);
    }

    /// What was learned says nothing of the frames to come.
    fn forget(&mut self) {
        self.works.clear();
        self.idles.clear();
        self.spare.clear();
    }

    /// The card's time for a frame: the mean of the last ones, or of the
    /// newest where those are shorter, since a start that is too late costs
    /// a gap and one that is too early only some of the gain.
    fn period(&self) -> Option<u64> {
        let mean = |n: usize| self.works.iter().rev().take(n).sum::<u64>() / n as u64;
        (self.works.len() >= LEAST).then(|| mean(self.works.len()).min(mean(NEWEST)))
    }

    /// The longest the next tick may be held.
    fn most(&self) -> u64 {
        self.period().map_or(0, |period| (period * MOST_PERCENT / 100).min(MOST_US))
    }

    /// How long a tick that could start `now` is held back; 0 where the
    /// processor is the limit or too little is known.
    fn wait(&mut self, now: u64) -> u64 {
        let (Some(done), Some(period)) = (self.done, self.period()) else { return 0 };
        // Nothing finished for a while: the title is not at its usual pace.
        if self.resting != 0 || self.spare.len() < LEAST || now.saturating_sub(done.at) > 2 * period {
            return 0;
        }
        let idle = self.idles.iter().sum::<u64>() / self.idles.len().max(1) as u64;
        if idle * 100 > (period + idle) * IDLE_PERCENT {
            return 0;
        }
        let least = self.spare.iter().min().map_or(0, |&us| us as i64);
        let wait = u64::try_from(least - self.margin).unwrap_or(0);
        if wait >= self.most() {
            // Not the wait for the render thread: the holds do not shorten it.
            self.resting = RESTING;
            self.spare.clear();
            (self.object, self.seen) = (0, (0, 0));
            return 0;
        }
        if wait < REST_US { 0 } else { wait }
    }
}

fn sample(samples: &mut Vec<i64>, us: i64) {
    if samples.len() < SAMPLES {
        samples.push(us);
    }
}

/// The median and the 95th percentile in milliseconds, 0 without samples.
fn spread(samples: &mut [i64]) -> [f64; 2] {
    samples.sort_unstable();
    [50, 95].map(|share| samples.get((samples.len() * share / 100).min(samples.len().saturating_sub(1))).map_or(0.0, |&us| us as f64 / 1e3))
}

impl Counts {
    /// The log's line; `margin` while ticks are paced. None without a
    /// finished frame.
    fn text(&mut self, margin: Option<i64>) -> Option<String> {
        if self.done.is_empty() || self.ticks == 0 {
            return None;
        }
        let frames = self.done.len();
        let [done, shown, built, stood, first, lead] =
            [&mut self.done, &mut self.shown, &mut self.built, &mut self.stood, &mut self.first, &mut self.lead].map(|s| spread(s));
        let ticks = self.ticks as f64;
        let paced = match margin {
            None => "tick pacing off".to_owned(),
            Some(margin) => format!(
                "tick pacing held {} of {} ticks, {:.1} ms a tick, the longest {:.1} ms, margin {:.1} ms",
                self.held,
                self.ticks,
                self.held_us as f64 / 1e3 / ticks,
                self.longest_us as f64 / 1e3,
                margin as f64 / 1e3,
            ),
        };
        Some(format!(
            "tick latency: {frames} frames; from a tick's start to the end of its frame's work on the card {:.1} ms (median; 95th percentile {:.1}), \
             to the title's own picture in the window {:.1} ms ({:.1}), to its flip of the frame heaps {:.1} ms ({:.1}), the longest wait in that {:.1} ms (by object in the last tick: {}; the render thread's: {:x}); \
             in the card's queue: a frame's first work {:.1} ms, the least of its work {:.1} ms (medians); {:.1} frames under way at a tick's start; \
             the card idle {:.1} ms a frame; {paced}",
            done[0], done[1], shown[0], shown[1], built[0], built[1], stood[0], self.waits.0.text(), self.waits.1, first[0], lead[0],
            self.under_way as f64 / ticks,
            self.idle_us as f64 / 1e3 / frames as f64,
        ))
    }
}

static PACER: Mutex<Pacer> = Mutex::new(Pacer::new());

/// Held for a few loads and stores only, never across a host call or a wait.
fn pacer() -> MutexGuard<'static, Pacer> {
    PACER.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `at` in microseconds since a time of this process, never 0.
fn micros(at: Instant) -> u64 {
    static FIRST: OnceLock<Instant> = OnceLock::new();
    at.saturating_duration_since(*FIRST.get_or_init(Instant::now)).as_micros() as u64 + 1
}

thread_local! {
    /// On the update thread between a tick's start and its flip: its waits.
    static WAITS: Cell<Option<Waits>> = const { Cell::new(None) };
}

/// A wait of the title's for `object`, made by `wait`.
#[inline]
pub(crate) fn title_wait<R>(object: usize, wait: impl FnOnce() -> R) -> R {
    if WAITS.get().is_none() {
        return wait();
    }
    let from = Instant::now();
    let result = wait();
    if let Some(mut waits) = WAITS.get() {
        waits.add(object, from.elapsed().as_micros() as u64);
        WAITS.set(Some(waits));
    }
    result
}

/// The update thread is about to start a tick, behind the driver's sleep:
/// holds it back for what it would wait inside. How long it did, in
/// microseconds.
pub(crate) fn hold() -> u64 {
    if mode() != Mode::On {
        return 0;
    }
    let from = Instant::now();
    let wait = pacer().wait(micros(from));
    if wait == 0 {
        return 0;
    }
    let _zone = larp_tracy::zone!("tick pacing: hold the game tick");
    std::thread::sleep(Duration::from_micros(wait));
    from.elapsed().as_micros() as u64
}

/// The tick that makes frame `id` starts, held back for `held` microseconds.
pub(crate) fn tick_begins(id: u64, held: u64) {
    if watches_waits() {
        WAITS.set(Some(Waits::default()));
    }
    pacer().tick_begins(id, micros(Instant::now()), held);
}

/// The tick flipped the frame heaps: frame `id` is built.
pub(crate) fn flipped(id: u64) {
    let waits = WAITS.take().unwrap_or_default();
    pacer().flipped(id, micros(Instant::now()), &waits);
}

/// The submit thread begins frame `id` (0: one no tick made).
pub(crate) fn submission_begins(id: u64) {
    pacer().current = id;
}

/// Submission `number` of the title's went to the graphics queue. Called, as
/// the two below, before the thread that lands submissions can see it.
pub(crate) fn sent(number: u64) {
    pacer().sent(number, micros(Instant::now()), What::Part);
}

/// Submission `number` copies the title's picture into the window, with no
/// frame generation: the last of the frame's.
pub(crate) fn sent_present(number: u64) {
    pacer().sent(number, micros(Instant::now()), What::Last(true));
}

thread_local! {
    static OWN_PICTURE: Cell<bool> = const { Cell::new(false) };
}

/// Frame generation sends the title's own picture into the window with this
/// thread's next [`sent_generation`].
pub(crate) fn own_picture_next() {
    OWN_PICTURE.set(true);
}

/// Submission `number` is one of frame generation's; `work`: what it is to
/// the title's frame.
pub(crate) fn sent_generation(number: u64, work: Option<&crate::reflex::FrameWork<'_, '_>>) {
    use crate::reflex::FrameWork;
    let own = OWN_PICTURE.take();
    let what = match work {
        Some(FrameWork::Start(_)) => What::Part,
        Some(FrameWork::Finish(_)) => What::Last(own),
        None => What::Other(own),
    };
    pacer().sent(number, micros(Instant::now()), what);
}

/// The card is done with the graphics queue's submissions up to `number`, as
/// of `at`; `idle`: how long it has stood idle so far in all.
pub(crate) fn landed(number: u64, at: Instant, idle: Option<Duration>) {
    pacer().landed(number, micros(at), idle.map_or(0, |idle| idle.as_micros() as u64));
}

/// The log's line of the frames finished since the last.
pub(crate) fn line() {
    let (mut counts, margin) = {
        let mut pacer = pacer();
        (std::mem::take(&mut pacer.counts), pacer.margin)
    };
    if let Some(text) = counts.text((mode() == Mode::On).then_some(margin)) {
        tracing::info!("  {text}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000;
    /// Submissions of a frame.
    const SENDS: u64 = 8;

    /// A frame's work in microseconds: the update thread's until its wait for
    /// the render thread, the render thread's, the card's.
    #[derive(Clone, Copy)]
    struct Work {
        update: u64,
        /// The longest wait for the title's own jobs in `update`.
        jobs: u64,
        record: u64,
        card: u64,
    }

    /// The update thread's work behind the flip of the frame heaps.
    const BUILD: u64 = 3 * MS;

    /// For the render thread (object 1) and for the title's jobs (2).
    fn waits(render: u64, jobs: u64) -> Waits {
        let mut waits = Waits::default();
        waits.add(2, jobs / 2);
        waits.add(1, render);
        waits.add(2, jobs - jobs / 2);
        waits
    }

    enum Event {
        Begins(u64),
        Sent(u64, bool),
        Landed(u64, u64),
    }

    #[derive(Debug)]
    struct Run {
        /// Of the second half: the mean time of a frame, the median time from
        /// a tick's start to the end of its frame's work on the card, the
        /// longest hold and the mean one.
        frame: u64,
        latency: u64,
        longest: u64,
        held: u64,
    }

    /// The title's chain of threads (`crate::framewaits`) in front of a card
    /// that runs submissions in order: a tick works, waits for the render
    /// thread to be through with the frame before, flips and builds; the
    /// render thread records and sends, then waits for the card to finish the
    /// frame before its own.
    fn title(paced: bool, frames: u64, mut work: impl FnMut(u64) -> Work) -> Run {
        let mut pacer = Pacer::new();
        let mut events: Vec<(u64, Event)> = Vec::new();
        let (mut now, mut rendered, mut card, mut idle, mut number) = (1u64, 0u64, 0u64, 0u64, 0u64);
        let mut ends = vec![0u64];
        let (mut latency, mut holds) = (Vec::new(), Vec::new());
        for id in 1..=frames {
            let mut tell = |pacer: &mut Pacer, now: u64| {
                events.sort_by_key(|e| e.0);
                let later = events.partition_point(|e| e.0 <= now);
                for (at, event) in events.drain(..later) {
                    match event {
                        Event::Begins(id) => pacer.current = id,
                        Event::Sent(n, last) => pacer.sent(n, at, if last { What::Last(true) } else { What::Part }),
                        Event::Landed(n, idle) => pacer.landed(n, at, idle),
                    }
                }
            };
            tell(&mut pacer, now);
            let from = now;
            if paced {
                now += pacer.wait(now);
                tell(&mut pacer, now);
            }
            holds.push(now - from);
            pacer.tick_begins(id, now, now - from);
            let (tick, w) = (now, work(id));
            let flip = (tick + w.update).max(rendered);
            pacer.flipped(id, flip, &waits(flip - tick - w.update, w.jobs));
            now = flip + BUILD;
            events.push((flip, Event::Begins(id)));
            for n in 1..=SENDS {
                let sent = flip + w.record * n / SENDS;
                number += 1;
                events.push((sent, Event::Sent(number, n == SENDS)));
                idle += sent.saturating_sub(card);
                card = card.max(sent) + w.card / SENDS;
                events.push((card, Event::Landed(number, idle)));
            }
            rendered = (flip + w.record).max(ends[ends.len() - 1]);
            ends.push(card);
            latency.push(card - tick);
        }
        let half = frames as usize / 2;
        let (mut latency, holds) = (latency.split_off(half), holds.split_off(half));
        latency.sort_unstable();
        Run {
            frame: (ends[frames as usize] - ends[half]) / (frames - half as u64),
            latency: latency[latency.len() / 2],
            longest: *holds.iter().max().unwrap(),
            held: holds.iter().sum::<u64>() / holds.len() as u64,
        }
    }

    /// Numbers between 0 and `most`, the same in each run.
    fn noise() -> impl FnMut(u64) -> u64 {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        move |most| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % (most + 1)
        }
    }

    #[test]
    fn a_card_at_its_limit_gets_its_frames_later_and_none_too_late() {
        let work = |_: u64| Work { update: 15 * MS, jobs: 2 * MS, record: 25 * MS, card: 40 * MS };
        let (plain, paced) = (title(false, 400, work), title(true, 400, work));
        println!("even: {plain:?} -> {paced:?}");
        assert_eq!(plain.frame, 40 * MS);
        // Three of the card's frames less what the update thread builds.
        assert_eq!(plain.latency, 117 * MS);
        assert!(paced.frame <= 40 * MS + 200, "{paced:?}");
        assert!(paced.latency + 15 * MS < plain.latency, "{paced:?}");
        assert!(paced.held > 15 * MS, "{paced:?}");
    }

    #[test]
    fn uneven_frames_cost_the_card_next_to_nothing() {
        let work = || {
            let mut noise = noise();
            move |_: u64| Work {
                update: 13 * MS + noise(5 * MS),
                jobs: 2 * MS,
                record: 22 * MS + noise(7 * MS),
                card: 37 * MS + noise(7 * MS),
            }
        };
        let (plain, paced) = (title(false, 3_000, work()), title(true, 3_000, work()));
        println!("uneven: {plain:?} -> {paced:?}");
        assert!(paced.frame * 1_000 <= plain.frame * 1_010, "{plain:?} {paced:?}");
        assert!(paced.latency + 9 * MS < plain.latency, "{plain:?} {paced:?}");
    }

    #[test]
    fn a_processor_at_its_limit_is_not_held() {
        let mut noise = noise();
        let work = move |_: u64| Work { update: 28 * MS + noise(4 * MS), jobs: 9 * MS, record: 20 * MS, card: 18 * MS + noise(4 * MS) };
        let run = title(true, 600, work);
        println!("processor: {run:?}");
        assert!(run.held < 300, "{run:?}");
        assert!(run.frame <= 33 * MS + 200, "{run:?}");
    }

    #[test]
    fn a_hitch_and_a_change_of_load_hold_no_tick_past_the_most() {
        let work = |id: u64| Work {
            update: 15 * MS,
            jobs: 2 * MS,
            record: 25 * MS,
            card: match id {
                300 => 700 * MS,
                301.. => 24 * MS,
                _ => 48 * MS,
            },
        };
        let run = title(true, 600, work);
        println!("hitch: {run:?}");
        assert!(run.longest <= 36 * MS, "{run:?}");
        // The render thread's 25 ms are the limit from there on.
        assert!(run.frame <= 28 * MS, "{run:?}");
    }

    #[test]
    fn a_lead_is_measured_from_the_end_of_what_was_ahead() {
        let mut pacer = Pacer::new();
        pacer.tick_begins(7, 1_000, 0);
        pacer.flipped(7, 5_000, &Waits::default());
        pacer.current = 7;
        pacer.sent(1, 6_000, What::Other(false));
        // The pacer's thread and the submit thread, in the wrong order.
        pacer.sent(3, 8_000, What::Part);
        pacer.sent(2, 7_000, What::Part);
        pacer.landed(1, 20_000, 0);
        pacer.landed(2, 21_000, 0);
        assert_eq!(pacer.frames[0].first, Some(13_000));
        pacer.sent(4, 30_000, What::Last(false));
        pacer.landed(4, 32_000, 6_000);
        let done = pacer.done.expect("finished");
        // The third was there 13 ms early, the fourth came with it done.
        assert_eq!((done.frame.first, done.frame.lead, done.at), (Some(13_000), Some(2_000), 32_000));
        assert_eq!(pacer.counts.done, [31_000]);
        assert!(pacer.counts.shown.is_empty(), "a generated picture is not the title's own");
        pacer.sent(5, 40_000, What::Other(true));
        pacer.landed(5, 41_000, 6_000);
        assert_eq!(pacer.counts.shown, [40_000]);
    }

    /// Ticks of 40 ms that waited for `stood` of them for the render thread
    /// and 5 ms for jobs, one after the other.
    fn ticks(pacer: &mut Pacer, from: u64, to: u64, held: u64, stood: u64) {
        let jobs = 5 * MS;
        for id in from..=to {
            let tick = id * 40 * MS;
            pacer.tick_begins(id, tick, held);
            pacer.flipped(id, tick + 5 * MS, &waits(stood, jobs));
            pacer.current = id;
            pacer.sent(id, tick + 10 * MS, What::Last(true));
            pacer.landed(id, tick + 39 * MS, 0);
        }
    }

    #[test]
    fn a_tick_is_held_for_the_least_of_the_last_waits_less_the_margin() {
        let mut pacer = Pacer::new();
        ticks(&mut pacer, 1, 12, 0, 20 * MS);
        assert_eq!((pacer.object, pacer.wait(520 * MS)), (1, 15 * MS));
        ticks(&mut pacer, 13, 13, 0, 14 * MS);
        assert_eq!(pacer.wait(560 * MS), 9 * MS);
        // One that came too late takes the margin up by a millisecond.
        ticks(&mut pacer, 14, 14, 9 * MS, 200);
        assert_eq!(pacer.wait(600 * MS), 9_200 - 6_000);
        // A frame of no tick (a loading screen), then nothing known.
        pacer.current = 0;
        pacer.sent(99, 610 * MS, What::Last(true));
        pacer.landed(99, 620 * MS, 0);
        assert_eq!(pacer.wait(620 * MS), 0);
    }

    #[test]
    fn a_long_wait_is_kept_among_many_short_ones() {
        let mut waits = Waits::default();
        for object in 1..=30 {
            waits.add(object, 3);
        }
        waits.add(77, 16 * MS);
        for object in 31..=60 {
            waits.add(object, 5);
        }
        waits.add(77, MS);
        assert_eq!((waits.longest(), waits.of(77), waits.of(500)), ((77, 17 * MS), 17 * MS, 0));
    }

    #[test]
    fn a_wait_that_holding_does_not_shorten_ends_the_holds() {
        let mut pacer = Pacer::new();
        ticks(&mut pacer, 1, 12, 0, 12 * MS);
        let (mut id, mut held) = (13, 0);
        while pacer.resting == 0 {
            held = pacer.wait(id * 40 * MS);
            ticks(&mut pacer, id, id, held, 12 * MS);
            id += 1;
            assert!(id < 60 && held <= 30 * MS, "{held}");
        }
        assert_eq!(held, 0);
        ticks(&mut pacer, id, id + 20, 0, 12 * MS);
        assert_eq!(pacer.wait((id + 21) * 40 * MS), 0);
    }

    #[test]
    fn the_line_names_the_median_and_the_95th_percentile() {
        let mut counts = Counts { ticks: 100, under_way: 250, held: 90, held_us: 1_800_000, longest_us: 27_000, idle_us: 40_000, ..Counts::default() };
        assert!(counts.text(None).is_none(), "no frame finished");
        counts.done = (1..=100).rev().map(|n| n * 1_000).collect();
        counts.lead = vec![-500; 3];
        let line = counts.text(Some(6_200)).unwrap();
        for part in [
            "tick latency: 100 frames;",
            "on the card 51.0 ms (median; 95th percentile 96.0)",
            "the least of its work -0.5 ms",
            "2.5 frames under way",
            "the card idle 0.4 ms a frame",
            "held 90 of 100 ticks, 18.0 ms a tick, the longest 27.0 ms, margin 6.2 ms",
        ] {
            assert!(line.contains(part), "{part:?} is not in {line:?}");
        }
        assert!(counts.text(None).unwrap().ends_with("tick pacing off"));
    }
}
