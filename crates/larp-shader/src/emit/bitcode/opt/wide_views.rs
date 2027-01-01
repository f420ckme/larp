//! `LARP_WIDE_VIEWS`: raw loads through a table's buffer view, read through the view's twin.
//!
//! NVIDIA's compiler splits a load of several dwords through a raw view into one memory access a
//! dword, whatever alignment the load states; the same bytes through a structured view of 16-byte
//! elements are one access. 32 loads of four dwords a pixel at 1280x720 on an RTX 2060 take
//! 1.22 ms raw and 0.31 ms so. The host makes every raw buffer view a table's list can name twice:
//! raw at slot `s`, and as elements of 16 bytes from the same first byte at slot
//! `s + WIDE_VIEW_STEP` (`crate::emit::shader`). (A raw read through a structured view gives zeros
//! on NVIDIA, so one view cannot serve both.)
//!
//! Runs last, when nothing widens or moves a load any more. A load is changed where its slot is
//! proven to come from a table's list ([`Module::listed_slot`]) and fewer accesses serve it:
//! - its place in the element is known: the element's number is worked out apart from the
//!   instructions that make the offset ([`Sym`]), so all loads of one element between two writes
//!   take their dwords from one access;
//! - it is not (the view of a structure whose size is no multiple of 16 bytes): the element and,
//!   where the dwords can reach it, the next one, and the dwords picked by the offset's bits 2 and 3.
//!
//! The values are the ones the raw loads give: an element past the view reads zeros as its dwords
//! do, and a raw load takes no notice of its offset's bits 0 and 1.

use super::*;

/// What is proven of a value's low four bits: the known ones, and their values.
type Low = (u32, u32);

const UNKNOWN: Low = (0, 0);

/// The byte offset the translator keeps raw loads at or below (`Lower::raw_load_address`), past every
/// view.
const CAP: u32 = 0x7fff_ffc0;

/// What a memory access costs beside an instruction that picks between two dwords, twelve to one: on an
/// RTX 2060 a load takes some twenty cycles of a wave's unit whatever its width, a select two.
const ACCESS: u32 = 120;
const PICK: u32 = 12;

/// The loads changed, and the memory accesses (dwords of raw loads) before and after.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct WideLoads {
    pub(crate) loads: u32,
    pub(crate) before: u32,
    pub(crate) after: u32,
}

/// The number of a 16-byte element (a byte offset over 16, rounded down, signed), said apart from
/// the instructions that make it. Numbers refer to [`Syms::list`].
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum Sym {
    /// The offset over 16.
    Over16(V),
    /// The low 28 bits: a list's dword that names a place in the heap view in units of 16 bytes.
    Low28(V),
    /// The value itself, times this, shifted left by this.
    Times(V, u32),
    Up(V, u32),
    Choice(V, u32, u32),
    /// Terms in order, and a constant.
    Sum(Vec<u32>, i32),
    /// The first bounded so that with the second (the units the view begins at) it stays at or below
    /// [`CAP`], and the second added.
    Bounded(u32, Option<u32>),
}

#[derive(Default)]
struct Syms {
    list: Vec<Sym>,
    ids: FxHashMap<Sym, u32>,
    of: FxHashMap<V, u32>,
}

impl Syms {
    fn id(&mut self, s: Sym) -> u32 {
        if let Some(&id) = self.ids.get(&s) {
            return id;
        }
        let id = self.list.len() as u32;
        self.list.push(s.clone());
        self.ids.insert(s, id);
        id
    }

    fn number(&mut self, k: i32) -> u32 {
        self.id(Sym::Sum(Vec::new(), k))
    }

    fn term(&mut self, s: Sym) -> u32 {
        let t = self.id(s);
        self.id(Sym::Sum(vec![t], 0))
    }

    fn add(&mut self, a: u32, b: u32) -> u32 {
        match (self.list[a as usize].clone(), self.list[b as usize].clone()) {
            (Sym::Sum(mut x, j), Sym::Sum(y, k)) => {
                x.extend(y);
                x.sort_unstable();
                self.id(Sym::Sum(x, j.wrapping_add(k)))
            }
            // A constant goes inside: past the bound both are past every view.
            (Sym::Bounded(inner, by), Sym::Sum(none, k)) | (Sym::Sum(none, k), Sym::Bounded(inner, by))
                if none.is_empty() =>
            {
                let k = self.number(k);
                let inner = self.add(inner, k);
                self.id(Sym::Bounded(inner, by))
            }
            (Sym::Sum(mut x, k), _) => {
                x.push(b);
                x.sort_unstable();
                self.id(Sym::Sum(x, k))
            }
            (_, Sym::Sum(mut x, k)) => {
                x.push(a);
                x.sort_unstable();
                self.id(Sym::Sum(x, k))
            }
            _ => self.id(Sym::Sum(vec![a.min(b), a.max(b)], 0)),
        }
    }

    fn plus(&mut self, a: u32, k: i32) -> u32 {
        if k == 0 {
            return a;
        }
        let k = self.number(k);
        self.add(a, k)
    }
}

/// One access: the element of a view, between two writes of a block, by the function that loads it.
type Element = (usize, u32, u32, u32, u32);

/// What raw loads whose place in an element is not known have in common, if they differ by a constant
/// alone: where they lie (block, stretch between two writes, raw view, function), and their offsets
/// apart from the constant.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Family {
    at: (usize, u32, u32, u32),
    /// The terms that are no constant, in order, and the constant's bits 0 and 1.
    terms: Vec<V>,
    odd: u32,
    /// Added after the bound of the offset ([`CAP`]); whether it has one.
    by: Option<V>,
    bounded: bool,
    /// The offsets may wrap around 2^32 between two loads: element numbers are taken modulo 2^28, which
    /// is what the raw loads' own wrapped offsets come to.
    wraps: bool,
}

/// A family's loads are read from the elements around its least offset, whose place in the first of
/// them bits 2 and 3 say.
#[derive(Default)]
struct Kin {
    /// The least constant's place in an element: the offset all others are said from.
    least: u32,
    /// Bit 2 is not known (bit 3 never is); the known part of the first dword's place.
    by1: bool,
    from: i32,
    /// The least offset, its element's number, bit 3 and bit 2 of it, once made.
    made: Option<(V, V, V)>,
    reads: FxHashMap<i32, V>,
    dwords: FxHashMap<i32, V>,
    picked: FxHashMap<i32, V>,
}

impl Kin {
    /// The elements the dword `d` from the least offset on can lie in.
    fn reach(&self, d: i32) -> std::ops::RangeInclusive<i32> {
        let most = if self.by1 { 3 } else { self.from + 2 };
        (d + self.from).div_euclid(4)..=(d + most).div_euclid(4)
    }
}

/// A raw load that can be read through a twin.
struct Load {
    block: usize,
    id: u32,
    raw: u32,
    /// The instructions that take its dwords, each with the dword's number.
    readers: Vec<(u32, u32)>,
    /// The dwords read.
    lanes: Vec<u32>,
    place: Place,
}

enum Place {
    /// Its element, and the first dword's place there.
    Known(Element, u32),
    /// Its family, and its first dword's number from the family's least offset on.
    Among(usize, i32),
}

/// Of loads that read `dwords` each from the accesses they touch and pick `picks` times, those that are
/// cheaper so than raw when the accesses they share are split between them.
fn worth<T: std::hash::Hash + Eq>(loads: &[(u32, Vec<T>, u32)]) -> Vec<bool> {
    let mut keep = vec![true; loads.len()];
    loop {
        let mut sharers: FxHashMap<&T, u32> = FxHashMap::default();
        for (_, touched, _) in loads.iter().zip(&keep).filter(|(_, k)| **k).map(|(l, _)| l) {
            for t in touched {
                *sharers.entry(t).or_default() += 1;
            }
        }
        let mut changed = false;
        for ((dwords, touched, picks), keep) in loads.iter().zip(&mut keep) {
            let cost = touched.iter().map(|t| ACCESS / sharers.get(t).copied().unwrap_or(1).max(1)).sum::<u32>();
            if *keep && cost + PICK * picks >= ACCESS * dwords {
                *keep = false;
                changed = true;
            }
        }
        if !changed {
            return keep;
        }
    }
}

impl Module {
    /// See the module notes. `heap_view`: the slot of the view of the title's memory a list's dword
    /// can name an offset in; `last`: the slot indices are clamped to (0: they are not).
    pub(crate) fn wide_view_loads(&mut self, heap_view: u32, last: u32) -> WideLoads {
        let mut done = WideLoads::default();
        let (Some(&annotate), Some(&from_heap)) =
            (self.func_ids.get("dx.op.annotateHandle"), self.func_ids.get("dx.op.createHandleFromHeap"))
        else {
            return done;
        };
        // The raw loads of whole vectors, each with the stretch between two writes it lies in.
        let effects = self.effects();
        let mut found = Vec::new();
        // Who reads each load's result: its dwords alone, or more of it (the status, all of it).
        let mut readers: FxHashMap<u32, Option<Vec<(u32, u32)>>> = FxHashMap::default();
        for (b, block) in self.blocks.iter().enumerate() {
            let mut stretch = 0;
            for &i in &block.body {
                if self.cuts_segment(i, &effects)
                    || matches!(self.insts[i as usize].op, Op::AtomicRmw(..) | Op::CmpXchg(..))
                {
                    stretch += 1;
                }
                if let Op::Call(f, a) = &self.insts[i as usize].op
                    && matches!(self.funcs[*f as usize].name.as_str(), "dx.op.rawBufferLoad.i32" | "dx.op.rawBufferLoad.f32")
                    && let Some(n) = self.raw_load_mask(a).and_then(|m| match m {
                        1 => Some(1),
                        3 => Some(2),
                        7 => Some(3),
                        15 => Some(4),
                        _ => None,
                    })
                    && self.is_undef(a[3])
                    && let V::Inst(raw) = a[1]
                {
                    found.push((b, stretch, i, *f, n, raw));
                    readers.insert(i, Some(Vec::new()));
                }
            }
        }
        if found.is_empty() {
            return done;
        }
        for block in &self.blocks {
            for &i in block.phis.iter().chain(&block.body) {
                match &self.insts[i as usize].op {
                    Op::Extract(V::Inst(load), lane) if *lane < 4 => {
                        if let Some(Some(r)) = readers.get_mut(load) {
                            r.push((i, *lane));
                        }
                    }
                    op => for_each_operand(op, |v| {
                        if let V::Inst(load) = v
                            && let Some(r) = readers.get_mut(&load)
                        {
                            *r = None;
                        }
                    }),
                }
            }
        }
        // Which slots a table's list names, and where each load's dwords lie.
        let mut slots: FxHashMap<u32, Option<(V, V)>> = FxHashMap::default();
        let mut syms = Syms::default();
        let mut loads: Vec<Load> = Vec::new();
        let mut families: FxHashMap<Family, usize> = FxHashMap::default();
        let mut kin: Vec<Kin> = Vec::new();
        // (Each load of a family with the constant of its offset.)
        let mut members: Vec<Vec<(usize, u32)>> = Vec::new();
        for (b, stretch, i, f, n, raw) in found {
            let Some(readers) = readers.remove(&i).flatten() else { continue };
            let mut lanes: Vec<u32> = readers.iter().map(|r| r.1).collect();
            lanes.sort_unstable();
            lanes.dedup();
            if lanes.last().is_none_or(|&lane| lane >= n) {
                continue;
            }
            let slot = *slots.entry(raw).or_insert_with(|| self.raw_list_view(raw, annotate, from_heap, heap_view));
            if slot.is_none() {
                continue;
            }
            let Op::Call(_, a) = &self.insts[i as usize].op else { continue };
            let off = a[2];
            let low = self.low_bits(off);
            let place = if low.0 & 12 == 12 {
                let element = self.element_number(&mut syms, off, 12);
                Place::Known((b, stretch, raw, f, element), (low.1 & 12) >> 2)
            } else {
                let (terms, by, bounded, wraps, k) = self.offset_parts(off);
                let family = Family { at: (b, stretch, raw, f), terms, odd: k & 3, by, bounded, wraps };
                let which = *families.entry(family).or_insert_with(|| {
                    kin.push(Kin { least: k, by1: low.0 & 4 == 0, from: (low.1 >> 2 & 1) as i32, ..Default::default() });
                    members.push(Vec::new());
                    kin.len() - 1
                });
                // (What is known of bit 2 is said of the constant's place too: undone below.)
                kin[which].by1 |= low.0 & 4 == 0;
                members[which].push((loads.len(), k));
                Place::Among(which, 0)
            };
            loads.push(Load { block: b, id: i, raw, readers, lanes, place });
        }
        for (kin, members) in kin.iter_mut().zip(&members) {
            // (The place of bit 2 was the first member's, at its constant.)
            let first = members[0].1;
            let least = members.iter().map(|m| m.1).min().unwrap_or(first) & 15;
            kin.from = if kin.by1 { 0 } else { (kin.from ^ ((first - least) >> 2 & 1) as i32) & 1 };
            kin.least = least;
            for &(load, k) in members {
                if let Place::Among(_, at) = &mut loads[load].place {
                    *at = ((k - least) / 4) as i32;
                }
            }
        }
        // What is worth it, among those that can share accesses.
        #[derive(PartialEq, Eq, Hash)]
        enum Access {
            Known(Element),
            Among(usize, i32),
        }
        let costs: Vec<(u32, Vec<Access>, u32)> = loads
            .iter()
            .map(|load| {
                let n = load.lanes.len() as u32;
                match load.place {
                    Place::Known(at, from) => {
                        let mut touched: Vec<u32> = load.lanes.iter().map(|lane| (from + lane) / 4).collect();
                        touched.dedup();
                        let touched = touched
                            .into_iter()
                            .map(|k| Access::Known((at.0, at.1, at.2, at.3, syms.plus(at.4, k as i32))))
                            .collect();
                        (n, touched, 0)
                    }
                    Place::Among(which, d) => {
                        let mut touched: Vec<i32> =
                            load.lanes.iter().flat_map(|&lane| kin[which].reach(d + lane as i32)).collect();
                        touched.sort_unstable();
                        touched.dedup();
                        let picks = if kin[which].by1 { 2 * n + 1 } else { n };
                        (n, touched.into_iter().map(|k| Access::Among(which, k)).collect(), picks)
                    }
                }
            })
            .collect();
        let mut keep = worth(&costs).into_iter();
        drop(costs);
        loads.retain(|_| keep.next().unwrap_or(false));
        if loads.is_empty() {
            return done;
        }
        // The dwords read of each element at a known place, up to the last.
        let mut reach: FxHashMap<Element, u32> = FxHashMap::default();
        for load in &loads {
            let Place::Known(at, from) = load.place else { continue };
            for lane in &load.lanes {
                let k = from + lane;
                let r = reach.entry((at.0, at.1, at.2, at.3, syms.plus(at.4, (k / 4) as i32))).or_default();
                *r = (*r).max(k % 4 + 1);
            }
        }
        // Each twin's handle, right after the raw one.
        let i32t = self.int(32);
        let i1 = self.int(1);
        let mut after: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut twins: FxHashMap<u32, V> = FxHashMap::default();
        let step = self.i32(crate::emit::shader::WIDE_VIEW_STEP);
        let umin = self.func_ids.get("dx.op.binary.i32").copied();
        for load in &loads {
            let raw = load.raw;
            if twins.contains_key(&raw) {
                continue;
            }
            let Some(Some((slot, per_lane))) = slots.get(&raw).copied() else { continue };
            let (handle_ty, Op::Call(_, args)) = (self.insts[raw as usize].ty, self.insts[raw as usize].op.clone()) else {
                continue;
            };
            let props_ty = self.type_of(args[2]);
            let mut made = Vec::new();
            let mut index = self.loose(&mut made, i32t, Op::Bin(Bin::Add, slot, step));
            if last != 0
                && let Some(umin) = umin
            {
                let (op, last) = (self.i32(40), self.i32(last));
                index = self.loose(&mut made, i32t, Op::Call(umin, vec![op, index, last]));
            }
            let (op, no) = (self.i32(218), self.bool(false));
            let h = self.loose(&mut made, handle_ty, Op::Call(from_heap, vec![op, index, no, per_lane]));
            // (Resource kind 12, a structured buffer, of 16 bytes.)
            let fields = [self.i32(12), self.i32(16)];
            let props = self.aggregate(props_ty, &fields);
            let op = self.i32(216);
            let twin = self.loose(&mut made, handle_ty, Op::Call(annotate, vec![op, h, props]));
            after.insert(raw, made);
            twins.insert(raw, twin);
        }
        let mut before: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut read: FxHashMap<Element, V> = FxHashMap::default();
        let families: FxHashMap<usize, Family> = families.into_iter().map(|(f, which)| (which, f)).collect();
        // (Element numbers made in the block at hand.)
        let mut numbers: (usize, FxHashMap<u32, V>) = (usize::MAX, FxHashMap::default());
        for load in loads {
            let Some(&twin) = twins.get(&load.raw) else { continue };
            let Op::Call(f, a) = self.insts[load.id as usize].op.clone() else { continue };
            let (ty, off) = (self.insts[load.id as usize].ty, a[2]);
            let word = self.type_of_lane(ty);
            let (op, align) = (a[0], a[5]);
            let zero = self.i32(0);
            let call = |m: &mut Self, element: V, count: u32| {
                Op::Call(f, vec![op, twin, element, zero, m.i8((1u8 << count) - 1), align])
            };
            let mut head = Vec::new();
            done.loads += 1;
            done.before += load.lanes.len() as u32;
            match load.place {
                Place::Known(at, from) => {
                    if numbers.0 != load.block {
                        numbers = (load.block, FxHashMap::default());
                    }
                    for (x, lane) in load.readers {
                        let k = from + lane;
                        let at = (at.0, at.1, at.2, at.3, syms.plus(at.4, (k / 4) as i32));
                        let v = match read.get(&at) {
                            Some(&v) => v,
                            None => {
                                done.after += 1;
                                let element = self.make_number(&syms, at.4, &mut head, &mut numbers.1);
                                let call = call(self, element, reach.get(&at).copied().unwrap_or(4));
                                let v = self.loose(&mut head, ty, call);
                                read.insert(at, v);
                                v
                            }
                        };
                        self.insts[x as usize].op = Op::Extract(v, k % 4);
                    }
                }
                Place::Among(which, d) => {
                    let (family, kin) = (&families[&which], &mut kin[which]);
                    let (element, far, odd) = match kin.made {
                        Some(made) => made,
                        None => {
                            // The least offset: this load's own if its constant is the least one's.
                            let least = if d == 0 {
                                off
                            } else {
                                self.offset_of(family, kin.least, umin, &mut head)
                            };
                            let four = self.i32(4);
                            let element = self.loose(&mut head, i32t, Op::Bin(Bin::LShr, least, four));
                            let mut bit = |m: &mut Self, mask: u32| {
                                let mask = m.i32(mask);
                                let x = m.loose(&mut head, i32t, Op::Bin(Bin::And, least, mask));
                                m.loose(&mut head, i1, Op::Cmp(pred::NE, x, zero))
                            };
                            let far = bit(self, 8);
                            let odd = if kin.by1 { bit(self, 4) } else { far };
                            *kin.made.insert((element, far, odd))
                        }
                    };
                    for (x, lane) in load.readers {
                        let first = d + lane as i32 + kin.from;
                        for k in first..=first + i32::from(kin.by1) {
                            if kin.picked.contains_key(&k) {
                                continue;
                            }
                            // The dword there if bit 3 is clear, and the one two on if it is set.
                            let two = [k, k + 2].map(|k| {
                                if let Some(&v) = kin.dwords.get(&k) {
                                    return v;
                                }
                                let e = k.div_euclid(4);
                                let v = match kin.reads.get(&e) {
                                    Some(&v) => v,
                                    None => {
                                        done.after += 1;
                                        let mut number = element;
                                        if e != 0 {
                                            let e = self.i32(e as u32);
                                            number = self.loose(&mut head, i32t, Op::Bin(Bin::Add, element, e));
                                            if family.wraps {
                                                let mask = self.i32(0x0fff_ffff);
                                                number = self.loose(&mut head, i32t, Op::Bin(Bin::And, number, mask));
                                            }
                                        }
                                        let call = call(self, number, 4);
                                        let v = self.loose(&mut head, ty, call);
                                        kin.reads.insert(e, v);
                                        v
                                    }
                                };
                                let v = self.loose(&mut head, word, Op::Extract(v, k.rem_euclid(4) as u32));
                                kin.dwords.insert(k, v);
                                v
                            });
                            let v = self.loose(&mut head, word, Op::Select(far, two[1], two[0]));
                            kin.picked.insert(k, v);
                        }
                        let near = kin.picked[&first];
                        self.insts[x as usize].op = if kin.by1 {
                            Op::Select(odd, kin.picked[&(first + 1)], near)
                        } else {
                            // (The same choice again: an instruction cannot stand for another.)
                            let V::Inst(near) = near else { continue };
                            self.insts[near as usize].op.clone()
                        };
                    }
                }
            }
            before.insert(load.id, head);
        }
        for block in &mut self.blocks {
            if block.body.iter().any(|i| before.contains_key(i) || after.contains_key(i)) {
                let mut body = Vec::with_capacity(block.body.len() + 16);
                for &i in &block.body {
                    body.extend(before.get(&i).into_iter().flatten());
                    body.push(i);
                    body.extend(after.get(&i).into_iter().flatten());
                }
                block.body = body;
            }
        }
        done
    }

    /// The offset with the constant `k` of the family's loads, bounded as theirs are.
    fn offset_of(&mut self, family: &Family, k: u32, umin: Option<u32>, to: &mut Vec<u32>) -> V {
        let t = self.int(32);
        let mut sum = None;
        for &term in &family.terms {
            sum = Some(match sum {
                Some(sum) => self.loose(to, t, Op::Bin(Bin::Add, sum, term)),
                None => term,
            });
        }
        let constant = self.i32(k);
        let mut at = match sum {
            None => constant,
            Some(sum) if k == 0 => sum,
            Some(sum) => self.loose(to, t, Op::Bin(Bin::Add, sum, constant)),
        };
        if family.bounded
            && let Some(umin) = umin
        {
            let mut cap = self.i32(CAP);
            if let Some(by) = family.by {
                cap = self.loose(to, t, Op::Bin(Bin::Sub, cap, by));
            }
            let op = self.i32(40);
            at = self.loose(to, t, Op::Call(umin, vec![op, at, cap]));
        }
        match family.by {
            Some(by) => self.loose(to, t, Op::Bin(Bin::Add, at, by)),
            None => at,
        }
    }

    /// The value the bound of a raw load's offset is put on, if `v` is one: [`CAP`], or that less the
    /// bytes `by` that are added after it (`Lower::raw_load_address`).
    fn bounded_offset(&self, v: V, by: Option<V>) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else { return None };
        let (x, cap) = self.umin_args(*f, args)?;
        let is = |v: V| self.int_k(v) == Some((32, u64::from(CAP)));
        let mine = match (by, cap) {
            (None, cap) => is(cap),
            (Some(by), V::Inst(c)) => {
                matches!(self.insts[c as usize].op, Op::Bin(Bin::Sub, k, less) if less == by && is(k))
            }
            _ => false,
        };
        mine.then_some(x)
    }

    /// The parts of a raw load's offset: its terms that are no constant, in order, what is added after
    /// the bound, whether it has one, and the constant. Apart only where the bound stops the terms with
    /// a lesser constant whenever it stops them with this one: terms that are not negative, or a
    /// record's number times its size with a constant inside the record. An offset without a bound is
    /// always apart, but may wrap (the fourth value). Else the whole is one term.
    fn offset_parts(&self, off: V) -> (Vec<V>, Option<V>, bool, bool, u32) {
        let (mut inner, mut by, mut bounded) = (off, None, false);
        if let Some(x) = self.bounded_offset(off, None) {
            (inner, bounded) = (x, true);
        } else if let V::Inst(i) = off
            && let Op::Bin(Bin::Add, a, b) = self.insts[i as usize].op
        {
            for (x, s) in [(a, b), (b, a)] {
                if let Some(x) = self.bounded_offset(x, Some(s)) {
                    (inner, by, bounded) = (x, Some(s), true);
                    break;
                }
            }
        }
        let (mut terms, mut k) = (Vec::new(), 0u32);
        let mut left = vec![(inner, 8u32)];
        while let Some((v, depth)) = left.pop() {
            if let Some((_, c)) = self.int_k(v) {
                k = k.wrapping_add(c as u32);
                continue;
            }
            match v {
                V::Inst(i) if depth != 0 => match self.insts[i as usize].op {
                    Op::Bin(op, a, b) if op.opcode() == Bin::Add => left.extend([(a, depth - 1), (b, depth - 1)]),
                    Op::Bin(Bin::Or, a, b) if self.int_k(b).is_some_and(|(_, c)| c < u64::from(self.known_align(a, 12))) => {
                        left.extend([(a, depth - 1), (b, depth - 1)]);
                    }
                    _ => terms.push(v),
                },
                _ => terms.push(v),
            }
        }
        terms.sort_unstable();
        // A dword read from memory is taken as an offset, not negative, like the bound takes it.
        let positive = |v: V| {
            self.known_u32_max(v, 12) <= 0x7fff_ffff
                || matches!(v, V::Inst(i) if matches!(self.insts[i as usize].op, Op::Extract(..)))
        };
        let size = |v: V| {
            let V::Inst(i) = v else { return 0 };
            match self.insts[i as usize].op {
                Op::Bin(op, a, b) if op.opcode() == Bin::Mul => self.int_k(b).or(self.int_k(a)).map_or(0, |(_, k)| k),
                Op::Bin(Bin::Shl, _, b) => self.int_k(b).filter(|&(_, s)| s < 31).map_or(0, |(_, s)| 1 << s),
                _ => 0,
            }
        };
        let apart = k <= 0x7fff_ffff
            && (terms.iter().all(|&t| positive(t)) || matches!(terms[..], [t] if u64::from(k) < size(t)));
        if apart || !bounded {
            (terms, by, bounded, !apart, k)
        } else {
            (vec![inner], by, bounded, false, 0)
        }
    }

    /// A new instruction in no block yet, noted in `to`.
    pub(super) fn loose(&mut self, to: &mut Vec<u32>, ty: Ty, op: Op) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        to.push(i);
        V::Inst(i)
    }

    /// The type of a load result's dwords.
    fn type_of_lane(&self, result: Ty) -> Ty {
        match &self.types[result.0 as usize] {
            TypeDef::Struct(_, fields) => fields[0],
            _ => result,
        }
    }

    /// The number of the element the byte offset `v` lies in. Exact for every offset below 2 GiB;
    /// one at or past [`CAP`], or below 0, stays past every view.
    fn element_number(&self, syms: &mut Syms, v: V, depth: u32) -> u32 {
        if let Some((_, k)) = self.int_k(v) {
            return syms.number((k as u32 as i32) >> 4);
        }
        if let Some(&id) = syms.of.get(&v) {
            return id;
        }
        let id = match self.element_parts(syms, v, depth) {
            Some(id) => id,
            None => syms.term(Sym::Over16(v)),
        };
        syms.of.insert(v, id);
        id
    }

    fn element_parts(&self, syms: &mut Syms, v: V, depth: u32) -> Option<u32> {
        let V::Inst(i) = v else { return None };
        if depth == 0 {
            return None;
        }
        // The place in an element of `x`, where all of it is known.
        let place = |x: V| Some(self.low_bits(x)).filter(|low| low.0 == 15).map(|low| low.1);
        place(v)?;
        let next = depth - 1;
        let sum = |syms: &mut Syms, a: V, b: V| {
            let carry = (place(a)? + place(b)?) >> 4;
            let (a, b) = (self.element_number(syms, a, next), self.element_number(syms, b, next));
            let both = syms.add(a, b);
            Some(syms.plus(both, carry as i32))
        };
        let times = |a: V, b: V| {
            let (x, k) = match (self.int_k(a), self.int_k(b)) {
                (None, Some((32, k))) => (a, k),
                (Some((32, k)), None) => (b, k),
                _ => return None,
            };
            (k != 0 && k % 16 == 0).then_some(Sym::Times(x, k as u32 / 16))
        };
        match &self.insts[i as usize].op {
            &Op::Bin(op, a, b) => match op.opcode() {
                Bin::Add => {
                    // The bound of a raw load's offset, then the bytes the view begins early by.
                    for (bounded, by) in [(a, b), (b, a)] {
                        if let Some(x) = self.bounded_offset(bounded, Some(by))
                            && place(by) == Some(0)
                            && place(x).is_some()
                        {
                            let (x, by) = (self.element_number(syms, x, next), self.element_number(syms, by, next));
                            return Some(syms.id(Sym::Bounded(x, Some(by))));
                        }
                    }
                    sum(syms, a, b)
                }
                Bin::Sub => {
                    let (_, k) = self.int_k(b)?;
                    let k = (k as u32).wrapping_neg();
                    let carry = (place(a)? + (k & 15)) >> 4;
                    let a = self.element_number(syms, a, next);
                    Some(syms.plus(a, ((k as i32) >> 4) + carry as i32))
                }
                Bin::Or => {
                    // Bits put into the place of an offset that has none there.
                    let (x, k) = match (self.int_k(a), self.int_k(b)) {
                        (None, Some((_, k))) => (a, k),
                        (Some((_, k)), None) => (b, k),
                        _ => return None,
                    };
                    (k < 16 && place(x)? & k as u32 == 0).then(|| self.element_number(syms, x, next))
                }
                Bin::Mul => times(a, b).map(|s| syms.term(s)),
                Bin::Shl => {
                    let (_, by) = self.int_k(b)?;
                    let fits = (4..31).contains(&by) && u64::from(self.known_u32_max(a, 12)) <= 0x7fff_ffff >> by;
                    fits.then(|| syms.term(Sym::Up(a, by as u32 - 4)))
                }
                _ => None,
            },
            &Op::Select(cond, a, b) => {
                // A list's dword that names a place in the heap view, by its top bit; else none.
                if self.int_k(b) == Some((32, 0))
                    && let V::Inst(c) = cond
                    && let Op::Cmp(pred::SLT, word, none) = self.insts[c as usize].op
                    && self.int_k(none) == Some((32, 0))
                    && let V::Inst(u) = a
                    && let Op::Bin(Bin::Shl, units, four) = self.insts[u as usize].op
                    && units == word
                    && self.int_k(four) == Some((32, 4))
                {
                    let (units, none) = (syms.term(Sym::Low28(word)), syms.number(0));
                    return Some(syms.term(Sym::Choice(cond, units, none)));
                }
                if place(a)? != place(b)? {
                    return None;
                }
                let (a, b) = (self.element_number(syms, a, next), self.element_number(syms, b, next));
                Some(syms.term(Sym::Choice(cond, a, b)))
            }
            Op::Call(f, args) => match self.umin_args(*f, args) {
                Some((x, cap)) if self.int_k(cap) == Some((32, u64::from(CAP))) => {
                    place(x)?;
                    let x = self.element_number(syms, x, next);
                    Some(syms.id(Sym::Bounded(x, None)))
                }
                Some(_) => None,
                None => {
                    let (x, y, z) = self.multiply_add(*f, args)?;
                    let product = times(x, y)?;
                    place(z)?;
                    let (product, z) = (syms.term(product), self.element_number(syms, z, next));
                    Some(syms.add(product, z))
                }
            },
            _ => None,
        }
    }

    /// The factors and the addend of an integer multiply-add (signed 48, unsigned 49).
    fn multiply_add(&self, f: u32, args: &[V]) -> Option<(V, V, V)> {
        (args.len() == 4
            && self.funcs[f as usize].name == "dx.op.tertiary.i32"
            && matches!(self.int_value(args[0]), Some(48 | 49)))
        .then(|| (args[1], args[2], args[3]))
    }

    /// The instructions of the element number `id` into `to`; `had`: those of the block made before.
    fn make_number(&mut self, syms: &Syms, id: u32, to: &mut Vec<u32>, had: &mut FxHashMap<u32, V>) -> V {
        if let Some(&v) = had.get(&id) {
            return v;
        }
        let t = self.int(32);
        let v = match syms.list[id as usize].clone() {
            Sym::Over16(v) => {
                let four = self.i32(4);
                self.loose(to, t, Op::Bin(Bin::AShr, v, four))
            }
            Sym::Low28(v) => {
                let mask = self.i32(0x0fff_ffff);
                self.loose(to, t, Op::Bin(Bin::And, v, mask))
            }
            Sym::Times(v, 1) | Sym::Up(v, 0) => v,
            Sym::Times(v, k) => {
                let k = self.i32(k);
                self.loose(to, t, Op::Bin(Bin::Mul, v, k))
            }
            Sym::Up(v, by) => {
                let by = self.i32(by);
                self.loose(to, t, Op::Bin(Bin::Shl, v, by))
            }
            Sym::Choice(cond, a, b) => {
                let (a, b) = (self.make_number(syms, a, to, had), self.make_number(syms, b, to, had));
                self.loose(to, t, Op::Select(cond, a, b))
            }
            Sym::Sum(terms, k) => {
                let mut sum = None;
                for term in terms {
                    let x = self.make_number(syms, term, to, had);
                    sum = Some(match sum {
                        Some(sum) => self.loose(to, t, Op::Bin(Bin::Add, sum, x)),
                        None => x,
                    });
                }
                match (sum, k) {
                    (Some(sum), 0) => sum,
                    (sum, k) => {
                        let k = self.i32(k as u32);
                        sum.map_or(k, |sum| self.loose(to, t, Op::Bin(Bin::Add, sum, k)))
                    }
                }
            }
            Sym::Bounded(x, by) => {
                let x = self.make_number(syms, x, to, had);
                let by = by.map(|by| self.make_number(syms, by, to, had));
                let mut cap = self.i32(CAP >> 4);
                if let Some(by) = by {
                    cap = self.loose(to, t, Op::Bin(Bin::Sub, cap, by));
                }
                // (The offset it is made of has a bound of its own: the function is there.)
                let x = match self.func_ids.get("dx.op.binary.i32").copied() {
                    Some(umin) => {
                        let op = self.i32(40);
                        self.loose(to, t, Op::Call(umin, vec![op, x, cap]))
                    }
                    None => x,
                };
                by.map_or(x, |by| self.loose(to, t, Op::Bin(Bin::Add, x, by)))
            }
        };
        had.insert(id, v);
        v
    }

    /// The slot of the raw shader view the annotated handle `raw` shows and whether it is taken per
    /// lane, if the handle is made from the view heap at a slot a table's list names.
    fn raw_list_view(&self, raw: u32, annotate: u32, from_heap: u32, heap_view: u32) -> Option<(V, V)> {
        let Op::Call(f, a) = &self.insts[raw as usize].op else { return None };
        if *f != annotate {
            return None;
        }
        let (V::Inst(h), V::Const(props)) = (*a.get(1)?, *a.get(2)?) else { return None };
        let Const::Aggregate(fields) = &self.consts[props as usize].1 else { return None };
        if !fields.iter().map(|&x| self.int_value(V::Const(x))).eq([Some(11), Some(0)]) {
            return None;
        }
        let Op::Call(g, made) = &self.insts[h as usize].op else { return None };
        if *g != from_heap || made.len() != 4 || self.int_value(made[2]) != Some(0) {
            return None;
        }
        let slot = match made[1] {
            V::Inst(i) => match &self.insts[i as usize].op {
                Op::Call(f, args) => match self.umin_args(*f, args) {
                    Some((slot, last)) if self.int_k(last).is_some() => slot,
                    _ => return None,
                },
                _ => made[1],
            },
            _ => return None,
        };
        self.listed_slot(slot, heap_view, &mut Vec::new()).then_some((slot, made[3]))
    }

    /// Whether `v` is a slot a table's list names (`Lower::in_heap`): the heap view's where the
    /// dword's top bit is set, else the dword's low 28 bits; or a choice between such slots. The
    /// host's lists name no slot of the title's, whose views have no twin.
    fn listed_slot(&self, v: V, heap_view: u32, seen: &mut Vec<u32>) -> bool {
        let V::Inst(i) = v else { return false };
        if seen.contains(&i) {
            return true;
        }
        let is = |v: V, k: u32| self.int_k(v) == Some((32, u64::from(k)));
        let word = |v: V| {
            matches!(v, V::Inst(i) if matches!(self.insts[i as usize].op, Op::Bin(Bin::And, a, b)
                if is(a, 0x0fff_ffff) || is(b, 0x0fff_ffff)))
        };
        match &self.insts[i as usize].op {
            &Op::Select(_, a, b) if is(a, heap_view) && word(b) || is(b, heap_view) && word(a) => true,
            &Op::Select(_, a, b) => {
                seen.push(i);
                self.listed_slot(a, heap_view, seen) && self.listed_slot(b, heap_view, seen)
            }
            Op::Phi(from) => {
                seen.push(i);
                !from.is_empty() && from.iter().all(|x| self.listed_slot(x.0, heap_view, seen))
            }
            _ => false,
        }
    }

    /// Whether `cap` bounds the byte offsets of raw loads: [`CAP`], or that less the bytes a view
    /// begins early by, which are added after the bound.
    fn past_views(&self, cap: V) -> bool {
        let is = |v: V| self.int_k(v) == Some((32, u64::from(CAP)));
        is(cap) || matches!(cap, V::Inst(i) if matches!(self.insts[i as usize].op, Op::Bin(Bin::Sub, k, _) if is(k)))
    }

    /// What is proven of the low four bits of `v`.
    fn low_bits(&self, v: V) -> Low {
        self.low_bits_in(v, 14, &mut Vec::new(), &mut 600)
    }

    fn low_bits_in(&self, v: V, depth: u32, phis: &mut Vec<(u32, Low)>, steps: &mut u32) -> Low {
        if let Some((_, k)) = self.int_k(v) {
            return (15, k as u32 & 15);
        }
        let V::Inst(i) = v else { return UNKNOWN };
        if depth == 0 || *steps == 0 {
            return UNKNOWN;
        }
        *steps -= 1;
        let either = |a: Low, b: Low| {
            let known = a.0 & b.0 & !(a.1 ^ b.1);
            (known, a.1 & known)
        };
        // Bits known from bit 0 up.
        let run = |x: Low| x.0.trailing_ones().min(4);
        let add = |a: Low, b: Low, minus: bool| {
            let known = (1u32 << run((a.0 & b.0, 0))) - 1;
            let sum = if minus { a.1.wrapping_sub(b.1) } else { a.1.wrapping_add(b.1) };
            (known, sum & known)
        };
        let mul = |a: Low, b: Low| {
            let (ka, kb) = (run(a), run(b));
            let (ra, rb) = (a.1 & ((1 << ka) - 1), b.1 & ((1 << kb) - 1));
            let zeros = |r: u32| if r == 0 { 8 } else { r.trailing_zeros() };
            let known = (ka + kb).min(kb + zeros(ra)).min(ka + zeros(rb)).min(4);
            let known = (1u32 << known) - 1;
            (known, ra * rb & known)
        };
        if let Op::Phi(from) = &self.insts[i as usize].op {
            if let Some(&(_, low)) = phis.iter().find(|p| p.0 == i) {
                return low;
            }
            // What the edges leave of what was held so far, until nothing changes: true of the first
            // value, and of each next one if it was of the one before.
            let mut low: Option<Low> = None;
            for _ in 0..5 {
                let mut now = low;
                for &(v, _) in from.iter().filter(|x| x.0 != V::Inst(i)) {
                    phis.push((i, now.unwrap_or(UNKNOWN)));
                    let x = self.low_bits_in(v, depth - 1, phis, steps);
                    phis.pop();
                    now = Some(now.map_or(x, |low| either(low, x)));
                }
                if now == low {
                    return low.unwrap_or(UNKNOWN);
                }
                low = now;
            }
            return UNKNOWN;
        }
        let mut of = |v: V| self.low_bits_in(v, depth - 1, phis, steps);
        match &self.insts[i as usize].op {
            &Op::Bin(op, a, b) => match op.opcode() {
                Bin::Add => add(of(a), of(b), false),
                Bin::Sub => add(of(a), of(b), true),
                Bin::Mul => mul(of(a), of(b)),
                Bin::And => {
                    let (x, y) = (of(a), of(b));
                    let known = x.0 & y.0 | x.0 & !x.1 | y.0 & !y.1;
                    (known & 15, x.1 & y.1 & known)
                }
                Bin::Or => {
                    let (x, y) = (of(a), of(b));
                    let known = x.0 & y.0 | x.0 & x.1 | y.0 & y.1;
                    (known & 15, (x.1 | y.1) & known)
                }
                Bin::Xor => {
                    let (x, y) = (of(a), of(b));
                    (x.0 & y.0, (x.1 ^ y.1) & x.0 & y.0)
                }
                Bin::Shl => match self.int_k(b) {
                    Some((32, s)) if s < 32 => {
                        let (x, s) = (of(a), s.min(4));
                        (((x.0 << s) | ((1 << s) - 1)) & 15, (x.1 << s) & 15)
                    }
                    _ => UNKNOWN,
                },
                Bin::LShr => match self.int_k(b) {
                    Some((32, s)) if s < 4 => {
                        let x = of(a);
                        (x.0 >> s, x.1 >> s)
                    }
                    _ => UNKNOWN,
                },
                _ => UNKNOWN,
            },
            &Op::Select(_, a, b) => either(of(a), of(b)),
            Op::Call(f, args) => match self.umin_args(*f, args) {
                // A bound past every view: what it stops reads zeros at any place.
                Some((x, cap)) if self.past_views(cap) => of(x),
                Some((x, y)) => either(of(x), of(y)),
                None => match self.multiply_add(*f, args) {
                    Some((x, y, z)) => add(mul(of(x), of(y)), of(z), false),
                    None => UNKNOWN,
                },
            },
            _ => UNKNOWN,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::Shader;

    #[test]
    fn a_family_reaches_every_place_its_dwords_can_have() {
        for (by1, from) in [(true, 0), (false, 0), (false, 1)] {
            let kin = Kin { by1, from, ..Default::default() };
            for d in -5..12 {
                let reach = kin.reach(d);
                for place in (0..4).filter(|p| by1 || p & 1 == from) {
                    assert!(reach.contains(&(d + place as i32).div_euclid(4)), "{by1} {from} {d} {place}");
                }
            }
        }
    }

    #[test]
    fn loads_are_kept_where_they_share_enough() {
        // A whole vector alone; a dword alone; two dwords of one element; two dwords of two elements,
        // one of which a vector reads.
        assert_eq!(worth(&[(4, vec![1], 0)]), [true]);
        assert_eq!(worth(&[(1, vec![1], 0)]), [false]);
        assert_eq!(worth(&[(1, vec![1], 0), (1, vec![1], 0)]), [true, true]);
        assert_eq!(worth(&[(2, vec![1, 2], 0), (4, vec![1], 0)]), [true, true]);
        assert_eq!(worth(&[(2, vec![1, 2], 0)]), [false]);
        // Four dwords at a place not known: two accesses and nine picks. Two of them: no.
        assert_eq!(worth(&[(4, vec![1, 2], 9)]), [true]);
        assert_eq!(worth(&[(2, vec![1, 2], 5)]), [false]);
    }

    #[test]
    fn low_bits_hold_for_every_value() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let i32t = s.t.i32;
        let x = s.m.phi(b, i32t);
        let k = |s: &mut Shader, k: u32| s.m.i32(k);
        let (four, five, twelve, sixteen, eighty) =
            (k(&mut s, 4), k(&mut s, 5), k(&mut s, 12), k(&mut s, 16), k(&mut s, 80));
        let by16 = s.m.bin(b, Bin::Shl, x, four);
        assert_eq!(s.m.low_bits(by16), (15, 0));
        let row = s.m.bin(b, Bin::Add, by16, twelve);
        assert_eq!(s.m.low_bits(row), (15, 12));
        let by80 = s.m.bin(b, Bin::Mul, x, eighty);
        assert_eq!(s.m.low_bits(by80), (15, 0));
        let by12 = s.m.bin(b, Bin::Mul, x, twelve);
        assert_eq!(s.m.low_bits(by12), (3, 0));
        let by5 = s.m.bin(b, Bin::Mul, x, five);
        assert_eq!(s.m.low_bits(by5), (0, 0));
        let or = s.m.bin(b, Bin::Or, by12, five);
        assert_eq!(s.m.low_bits(or), (7, 5));
        let less = s.m.bin(b, Bin::Sub, by16, four);
        assert_eq!(s.m.low_bits(less), (15, 12));
        let and = s.m.bin(b, Bin::And, x, twelve);
        assert_eq!(s.m.low_bits(and), (3, 0));
        // A loop's offset that goes up by whole elements keeps its place in one; by a dword, not.
        for (step, low) in [(sixteen, (15, 12)), (four, (3, 0))] {
            let at = s.m.phi(b, i32t);
            let next = s.m.bin(b, Bin::Add, at, step);
            s.m.set_phi(at, vec![(twelve, b), (next, b)]);
            assert_eq!(s.m.low_bits(at), low);
        }
    }

    /// Loads a constant apart share a family also where nothing says that their offsets stay below
    /// 2 GiB: then the offsets may wrap, and so do the elements' numbers.
    #[test]
    fn offsets_without_a_bound_are_apart_and_may_wrap() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let i32t = s.t.i32;
        let x = s.m.phi(b, i32t);
        for k in [140, 156] {
            let by = s.m.i32(k);
            let off = s.m.bin(b, Bin::Add, x, by);
            assert_eq!(s.m.offset_parts(off), (vec![x], None, false, true, k));
        }
        let four = s.m.i32(4);
        let small = s.m.bin(b, Bin::LShr, x, four);
        let off = s.m.bin(b, Bin::Add, small, four);
        assert_eq!(s.m.offset_parts(off), (vec![small], None, false, false, 4));
        // The dword `d` past the least offset `y`, by its element modulo 2^28, is the one at `y + 4 * d`.
        for y in [0u32, 8, 0x7fff_fffc, 0xffff_ffc0, 0xffff_fff8, 0xffff_fffc] {
            for d in 0..24u32 {
                let at = (y >> 2 & 3) + d;
                let element = ((y >> 4) + at / 4) & 0x0fff_ffff;
                assert_eq!(element << 4 | at % 4 << 2, y.wrapping_add(4 * d), "{y:x} {d}");
            }
        }
    }

    #[test]
    fn offsets_of_one_element_have_one_number() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let i32t = s.t.i32;
        let x = s.m.phi(b, i32t);
        let eighty = s.m.i32(80);
        let first = s.m.bin(b, Bin::Mul, x, eighty);
        let mut syms = Syms::default();
        let mut number = |s: &mut Shader, at: u32| {
            let at = s.m.i32(at);
            let v = s.m.bin(b, Bin::Add, first, at);
            s.m.element_number(&mut syms, v, 12)
        };
        let (a, c, d) = (number(&mut s, 16), number(&mut s, 28), number(&mut s, 32));
        assert_eq!(a, c);
        assert_ne!(a, d);
        assert_eq!(number(&mut s, 0u32.wrapping_sub(4)), number(&mut s, 0u32.wrapping_sub(16)));
        assert_eq!(syms.plus(a, 1), d);
        // The element is the record's number times five, and its place there.
        let mut to = Vec::new();
        s.m.make_number(&syms, d, &mut to, &mut FxHashMap::default());
        let ops: Vec<_> = to.iter().map(|&i| s.m.insts[i as usize].op.clone()).collect();
        assert!(matches!(ops[..], [Op::Bin(Bin::Mul, v, five), Op::Bin(Bin::Add, _, two)]
            if v == x && s.m.int_value(five) == Some(5) && s.m.int_value(two) == Some(2)));
    }
}
