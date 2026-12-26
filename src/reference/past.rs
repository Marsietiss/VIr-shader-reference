//! Buffer accesses by index whose byte lies past 32 bits: the console counts index times stride in full and finds them past the view, a
//! 32-bit byte offset wraps back into it. Counted a lane and access, zero with its reach.

use std::cell::RefCell;
use std::collections::BTreeMap;

/// What the accesses by index of one view asked for.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Asked {
    /// Looked at.
    pub all: u64,
    /// The byte (index times stride and the offset in the record) is 2^32 or more.
    pub past_32: u64,
    /// The index is over `0x7fffffff / stride`: where the changed translation gives "past the end".
    pub past_31: u64,
    /// Of those: the byte without what is over 32 bits lies in the view, a record the console leaves alone.
    pub inside: u64,
    /// The greatest index.
    pub most: u32,
}

thread_local! {
    static ASKED: RefCell<BTreeMap<(u64, u64), Asked>> = const { RefCell::new(BTreeMap::new()) };
}

/// One lane's access by `index` into the view at `base` of `records` of `stride` bytes, `inner` bytes into one.
pub(super) fn note(base: u64, stride: u64, records: u64, index: u32, inner: u64) {
    if stride < 4 {
        return;
    }
    ASKED.with_borrow_mut(|a| {
        let n = a.entry((base, stride)).or_default();
        n.all += 1;
        n.past_32 += u64::from(u64::from(index) * stride + inner > u64::from(u32::MAX));
        let far = u64::from(index) > 0x7fff_ffff / stride;
        n.past_31 += u64::from(far);
        n.inside += u64::from(far && (u64::from(index) * stride + inner) & 0xffff_ffff < records * stride);
        n.most = n.most.max(index);
    });
}

/// What was asked since the last call, by (address, stride); empties it.
pub fn taken() -> BTreeMap<(u64, u64), Asked> {
    ASKED.take()
}

/// What the first-lane reads at one place met.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct First {
    /// Waves that read there with more than one lane on.
    pub waves: u64,
    /// Of those: the lanes did not all hold the same value, so the first lane's answer is a decision.
    pub parted: u64,
}

thread_local! {
    static FIRST: RefCell<BTreeMap<usize, First>> = const { RefCell::new(BTreeMap::new()) };
}

/// One wave's `v_readfirstlane_b32` that ends at `pc`, of what its lanes hold.
pub fn first(pc: usize, held: impl Iterator<Item = u32>) {
    let mut held = held.peekable();
    let Some(one) = held.next() else { return };
    if held.peek().is_none() {
        return;
    }
    let parted = held.any(|x| x != one);
    FIRST.with_borrow_mut(|f| {
        let n = f.entry(pc).or_default();
        n.waves += 1;
        n.parted += u64::from(parted);
    });
}

/// The first-lane reads since the last call, by the place their instruction ends at; empties it.
pub fn firsts() -> BTreeMap<usize, First> {
    FIRST.take()
}

/// What one piece of work counted here ([`apart`]).
#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct Counts {
    asked: BTreeMap<(u64, u64), Asked>,
    first: BTreeMap<usize, First>,
}

/// What `f` gives and what it counted, which this thread's own counts do not get.
pub fn apart<T>(f: impl FnOnce() -> T) -> (T, Counts) {
    let was = (taken(), firsts());
    let x = f();
    let counts = Counts { asked: taken(), first: firsts() };
    ASKED.set(was.0);
    FIRST.set(was.1);
    (x, counts)
}

/// Adds what a piece of work counted to this thread's counts, as if it had run here.
pub fn add(counts: &Counts) {
    ASKED.with_borrow_mut(|a| {
        for (&at, x) in &counts.asked {
            let n = a.entry(at).or_default();
            n.all += x.all;
            n.past_32 += x.past_32;
            n.past_31 += x.past_31;
            n.inside += x.inside;
            n.most = n.most.max(x.most);
        }
    });
    FIRST.with_borrow_mut(|f| {
        for (&at, x) in &counts.first {
            let n = f.entry(at).or_default();
            n.waves += x.waves;
            n.parted += x.parted;
        }
    });
}
