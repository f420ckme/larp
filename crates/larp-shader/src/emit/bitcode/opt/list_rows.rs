//! `LARP_LIST_CBV`: the stage's table lists (`t<SLOT_TABLES>`) read as rows of a constant buffer.
//!
//! A list's dword names a view, or where a view's bytes lie. NVIDIA's compiler knows a value to be the
//! same in every lane where it is made of root constants and rows of constant buffers, and then works
//! out what it addresses once for the wave; a value loaded from a raw buffer it takes for one of each
//! lane, whatever the place it was loaded from, and with it every address made of it. 64 rows of four
//! dwords a pixel through eight views at 1280x720 on an RTX 2060: 0.98 ms with the lists in a raw
//! buffer, 0.07 ms with them in a constant buffer.
//!
//! The host shows the window of its scratch memory that holds the lists of a bind as `b<SLOT_TABLES>`
//! too, and begins each list on a row, so the dword of a row that a fixed entry is in is known here.
//! At another place all four are loaded and one is picked. (An indexed read of a row's dwords, as HLSL
//! writes it, makes a copy of the row in memory: as slow as the raw buffer.) A place that is not the
//! same in every lane stays a raw load: a row of each lane's own is far slower.

use super::*;
use crate::emit::shader::USER_DATA_SPACE;

/// A load of the lists that can be one of rows.
pub(crate) struct ListLoad {
    block: usize,
    id: u32,
    /// The instructions that take its dwords, and which.
    readers: Vec<(u32, u32)>,
    place: Place,
}

#[derive(Clone, Copy)]
enum Place {
    /// A dword of the list a table's user-data dword gives the place of (eight times its byte, on a
    /// row).
    Entry(V, u32),
    /// A byte offset that is the same in every lane.
    Alike(V),
}

impl Module {
    /// The loads of the lists whose place is the same in every lane.
    pub(crate) fn list_loads(&self) -> Vec<ListLoad> {
        let ff = self.fixed_funcs();
        let mut found = Vec::new();
        let mut readers: FxHashMap<u32, Option<Vec<(u32, u32)>>> = FxHashMap::default();
        for (block, b) in self.blocks.iter().enumerate() {
            for &id in &b.body {
                if self.raw_table_slot(id, &ff) != Some(u64::from(SLOT_TABLES)) {
                    continue;
                }
                let Op::Call(_, a) = &self.insts[id as usize].op else { continue };
                let whole = self.raw_load_mask(a).is_some_and(|m| matches!(m, 1 | 3 | 7 | 15));
                if whole
                    && self.is_undef(a[3])
                    && let Some(place) = self.list_place(a[2], &ff)
                {
                    found.push((block, id, place));
                    readers.insert(id, Some(Vec::new()));
                }
            }
        }
        if found.is_empty() {
            return Vec::new();
        }
        for b in &self.blocks {
            for &i in b.phis.iter().chain(&b.body) {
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
        found
            .into_iter()
            .filter_map(|(block, id, place)| {
                let readers = readers.remove(&id).flatten().filter(|r| !r.is_empty())?;
                Some(ListLoad { block, id, readers, place })
            })
            .collect()
    }

    /// Where a load of the lists at byte `off` reads, if every lane reads there.
    fn list_place(&self, off: V, ff: &FixedFuncs) -> Option<Place> {
        let bin = |v: V, op: Bin| match v {
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Bin(o, a, b) if o.opcode() == op => Some((a, b)),
                _ => None,
            },
            _ => None,
        };
        let k = |v: V| self.int_k(v).filter(|x| x.0 == 32).map(|x| x.1);
        // ((the table's dword + 32 times the entry) >> 5) << 2 (`Lower::heap_slot`).
        if let Some((dword, two)) = bin(off, Bin::Shl)
            && k(two) == Some(2)
            && let Some((at, five)) = bin(dword, Bin::LShr)
            && k(five) == Some(5)
        {
            let (table, more) = match bin(at, Bin::Add) {
                Some((a, b)) => match (k(a), k(b)) {
                    (None, Some(more)) => (a, more),
                    (Some(more), None) => (b, more),
                    _ => (at, 0),
                },
                None => (at, 0),
            };
            if more < 1 << 20 && self.table_dword(table, ff) {
                return Some(Place::Entry(table, more as u32 / 32));
            }
        }
        self.alike(off, 10).then_some(Place::Alike(off))
    }

    /// The dword of the user data `v` is, if it is one at a place known here (a graphics stage adds the
    /// host's zero to its rows, `shader.rs` `USER_ZERO`).
    fn user_dword(&self, v: V, ff: &FixedFuncs) -> Option<u32> {
        let V::Inst(i) = v else { return None };
        let Op::Extract(V::Inst(load), lane @ 0..=3) = self.insts[i as usize].op else { return None };
        let Op::Call(f, a) = &self.insts[load as usize].op else { return None };
        if self.funcs[*f as usize].name != "dx.op.cbufferLoadLegacy.i32" {
            return None;
        }
        let &[_, V::Inst(annotated), at] = a.as_slice() else { return None };
        let Op::Call(g, args) = &self.insts[annotated as usize].op else { return None };
        let Some(&V::Inst(binding)) = args.get(1) else { return None };
        let Op::Call(h, made) = &self.insts[binding as usize].op else { return None };
        if Some(*g) != ff.annotate || Some(*h) != ff.binding || self.binding_slot(made, USER_DATA_SPACE, 2) != Some(0) {
            return None;
        }
        let zero = |v: V| self.int_k(v).is_none() && self.user_zero.is_some() && self.user_dword(v, ff) == self.user_zero;
        let row = match (self.int_k(at), at) {
            (Some((32, row)), _) => row as u32,
            (None, V::Inst(i)) => match self.insts[i as usize].op {
                Op::Bin(op, a, b) if op.opcode() == Bin::Add => match (self.int_k(a), self.int_k(b)) {
                    (Some((32, row)), None) if zero(b) => row as u32,
                    (None, Some((32, row))) if zero(a) => row as u32,
                    _ => return None,
                },
                _ if zero(at) => 0,
                _ => return None,
            },
            _ => return None,
        };
        Some(row * 4 + lane)
    }

    /// Whether `v` is a view table's user-data dword: eight times the byte its list begins at.
    fn table_dword(&self, v: V, ff: &FixedFuncs) -> bool {
        self.user_dword(v, ff).is_some_and(|at| self.table_offsets.contains(&at))
    }

    /// Whether `v` is made of constants and rows of constant buffers alone.
    fn alike(&self, v: V, depth: u32) -> bool {
        let V::Inst(i) = v else { return matches!(v, V::Const(_)) };
        if depth == 0 {
            return false;
        }
        match &self.insts[i as usize].op {
            &Op::Bin(_, a, b) => self.alike(a, depth - 1) && self.alike(b, depth - 1),
            &Op::Extract(V::Inst(load), 0..=3) => match &self.insts[load as usize].op {
                Op::Call(f, a) => {
                    self.funcs[*f as usize].name == "dx.op.cbufferLoadLegacy.i32"
                        && a.get(2).is_some_and(|&row| self.alike(row, depth - 1))
                }
                _ => false,
            },
            Op::Call(f, a) => {
                self.funcs[*f as usize].name == "dx.op.binary.i32" && a[1..].iter().all(|&v| self.alike(v, depth - 1))
            }
            _ => false,
        }
    }

    /// `loads` read rows of the constant buffer `lists`, by the function `row` with the result `ret`.
    pub(crate) fn list_rows(&mut self, loads: Vec<ListLoad>, lists: V, row: V, ret: Ty) {
        let V::Func(row) = row else { return };
        let (i32t, i1) = (self.int(32), self.int(1));
        let op = self.i32(59);
        let mut before: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        // (What was made in the block at hand: each table's first row's number, the rows read.)
        let mut at = usize::MAX;
        let mut firsts: FxHashMap<V, V> = FxHashMap::default();
        let mut rows: FxHashMap<(V, u32), V> = FxHashMap::default();
        for load in loads {
            if at != load.block {
                at = load.block;
                firsts.clear();
                rows.clear();
            }
            let mut head = Vec::new();
            for (reader, lane) in load.readers {
                let picked = match load.place {
                    Place::Entry(table, dword) => {
                        let dword = dword + lane;
                        let made = match rows.get(&(table, dword / 4)) {
                            Some(&made) => made,
                            None => {
                                let first = match firsts.get(&table) {
                                    Some(&first) => first,
                                    None => {
                                        let seven = self.i32(7);
                                        let first = self.loose(&mut head, i32t, Op::Bin(Bin::LShr, table, seven));
                                        firsts.insert(table, first);
                                        first
                                    }
                                };
                                let number = if dword < 4 {
                                    first
                                } else {
                                    let more = self.i32(dword / 4);
                                    self.loose(&mut head, i32t, Op::Bin(Bin::Add, first, more))
                                };
                                let made = self.loose(&mut head, ret, Op::Call(row, vec![op, lists, number]));
                                rows.insert((table, dword / 4), made);
                                made
                            }
                        };
                        Op::Extract(made, dword % 4)
                    }
                    Place::Alike(off) => {
                        let mut byte = off;
                        if lane != 0 {
                            let more = self.i32(4 * lane);
                            byte = self.loose(&mut head, i32t, Op::Bin(Bin::Add, off, more));
                        }
                        let four = self.i32(4);
                        let number = self.loose(&mut head, i32t, Op::Bin(Bin::LShr, byte, four));
                        let made = self.loose(&mut head, ret, Op::Call(row, vec![op, lists, number]));
                        let zero = self.i32(0);
                        let [odd, far] = [4, 8].map(|bit| {
                            let bit = self.i32(bit);
                            let x = self.loose(&mut head, i32t, Op::Bin(Bin::And, byte, bit));
                            self.loose(&mut head, i1, Op::Cmp(pred::NE, x, zero))
                        });
                        let [near, next] = [0, 2].map(|k| {
                            let [a, b] = [k, k + 1].map(|k| self.loose(&mut head, i32t, Op::Extract(made, k)));
                            self.loose(&mut head, i32t, Op::Select(odd, b, a))
                        });
                        Op::Select(far, next, near)
                    }
                };
                self.insts[reader as usize].op = picked;
            }
            before.insert(load.id, head);
        }
        for block in &mut self.blocks {
            if block.body.iter().any(|i| before.contains_key(i)) {
                let mut body = Vec::with_capacity(block.body.len() + 16);
                for &i in &block.body {
                    body.extend(before.get(&i).into_iter().flatten());
                    body.push(i);
                }
                block.body = body;
            }
        }
        // (The raw loads nothing reads any more, and what only they used.)
        let effects = self.effects();
        self.drop_dead_insts(&effects);
        self.drop_unused_functions();
    }

    /// The instructions of the entry block from the `from`th on, just made, moved before all others.
    pub(crate) fn entry_to_front(&mut self, entry: usize, from: usize) {
        let body = &mut self.blocks[entry].body;
        let made = body.split_off(from);
        body.splice(0..0, made);
    }

    pub(crate) fn body_len(&self, block: usize) -> usize {
        self.blocks[block].body.len()
    }
}
