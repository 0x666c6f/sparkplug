//! A pool of KV pages that slots share (ADR-017): who holds which page, and nothing of the bytes.
//!
//! Today a slot has an arena for the longest context there can be (`arena`), and a prefix that
//! two slots have is in both, and in the RAM tier a third time. Here the KV rows and indexer keys of
//! `page_tokens` consecutive positions, in every KV layer, are one *physical page*, and a slot is a
//! *page table*: entry `i` names the physical page of its positions `[i·page_tokens, (i+1)·page_tokens)`.
//! Position `p` is row `table[p >> shift] << shift | p & mask` of each layer's part of the pool; that
//! is all a kernel needs to know, and what `reference::paged` reads through.
//!
//! **Sharing.** A page has a count of who names it: slots, and *published prefixes*, which are page
//! tables nobody writes through. A fork, and a slot that takes up a published prefix, name the same
//! pages and copy nothing.
//!
//! **Writing.** A slot writes at its end, never before it, and only into pages that it alone names.
//! Of the pages it shares, the only one it can come to write into is the one its end lies in, when
//! that is not a page boundary. [`PagedPool::cow_page`] gives the slot a page of its own for it and
//! says which page to copy from: the copy is the caller's, who has the bytes. So no page that
//! anybody else can read is ever written, and [`PagedPool::append`] refuses a slot that would.
//!
//! **Drafts.** The rows of a window lie behind the slot's end as any others do.
//! [`PagedPool::rollback_slot_to`] sets the end back and lets go of the pages that are then wholly
//! behind it.
//!
//! **Running out.** Every operation that needs pages takes all of them or changes nothing. A slot
//! can be promised pages ahead ([`PagedPool::reserve`]); what is promised to one is not given to
//! another.
//!
//! Everything is allocated in [`PagedPool::new`]. No other operation touches the heap, and errors are
//! values without text. `super::shared` has the bytes, and gives a published conversation a slot's table
//! that nobody leases; the prefix handles here are for a caller without conversations to keep.
use std::fmt;
use std::ops::Range;

use crate::ids::{Position, SlotId};

/// A page-table entry that names no page.
pub const UNMAPPED: u32 = u32::MAX;

/// Entries of a 128-byte line: the stride of the page tables is a multiple of it, so that two slots'
/// tables never share a line.
const LINE_ENTRIES: u32 = 32;

/// The shape of a pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedPoolConfig {
    /// Positions of a page, a power of two.
    pub page_tokens: u32,
    /// Physical pages of the pool.
    pub total_pages: u32,
    /// Slots, each with a page table.
    pub max_slots: u32,
    /// Entries of a page table: the longest context, in pages.
    pub max_pages_per_slot: u32,
    /// Published prefixes there can be at a time.
    pub max_prefixes: u32,
}

impl PagedPoolConfig {
    /// A pool of at least `pool_tokens` positions for `max_slots` slots of up to `max_context` positions.
    pub fn for_context(page_tokens: u32, pool_tokens: u64, max_slots: u32, max_context: u64, max_prefixes: u32) -> PagedPoolConfig {
        let per = page_tokens.max(1) as u64;
        let pages = |tokens: u64| tokens.div_ceil(per).min(u32::MAX as u64) as u32;
        PagedPoolConfig { page_tokens, total_pages: pages(pool_tokens), max_slots, max_pages_per_slot: pages(max_context), max_prefixes }
    }

    /// Bytes of the slots' page tables as the kernels read them.
    pub fn table_bytes(&self) -> u64 {
        self.max_slots as u64 * (self.max_pages_per_slot as u64).next_multiple_of(LINE_ENTRIES as u64) * 4
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PagedPoolError {
    /// The configuration is not a pool; the text says which field.
    InvalidConfig(&'static str),
    /// Fewer pages are left for the caller than the operation needs. Nothing was changed.
    OutOfPages {
        needed: u32,
        available: u32,
    },
    SlotOutOfRange {
        slot: SlotId,
        max_slots: u32,
    },
    /// The slot would need more pages than a page table has entries.
    CapacityExceeded {
        slot: SlotId,
        pages: u64,
        max_pages: u32,
    },
    /// A position, a length or a page beyond `limit`: what the slot holds, or what it has mapped.
    InvalidPosition {
        slot: SlotId,
        pos: Position,
        limit: Position,
    },
    /// The slot would write into a page that others name too: [`PagedPool::cow_page`] comes first.
    PageShared {
        slot: SlotId,
        logical_page: u32,
        phys: u32,
    },
    /// A fork or a published prefix goes into an empty slot only.
    SlotNotEmpty {
        slot: SlotId,
    },
    /// Every prefix handle is taken.
    OutOfPrefixes {
        max_prefixes: u32,
    },
    /// A handle that was given back, or never given out.
    StalePrefix {
        index: u32,
    },
}

impl fmt::Display for PagedPoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

impl std::error::Error for PagedPoolError {}

/// What a slot has to do before it writes into one of its pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CowAction {
    /// The page is the slot's alone: write.
    Unchanged(u32),
    /// The slot's table names `dst_phys` now, a page of its own. Copy the page `src_phys` there, in
    /// every layer, before anything reads through the table; `src_phys` stays what it was.
    Copy { src_phys: u32, dst_phys: u32 },
}

impl CowAction {
    /// The page the slot writes into.
    pub fn page(&self) -> u32 {
        match *self {
            CowAction::Unchanged(phys) => phys,
            CowAction::Copy { dst_phys, .. } => dst_phys,
        }
    }
}

/// Where a position lies in the pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysLoc {
    pub page: u32,
    /// Its place in the page, in positions.
    pub offset: u32,
}

impl PhysLoc {
    /// The row of a layer's part of the pool, as a kernel computes it.
    pub fn row(&self, page_shift: u32) -> u64 {
        ((self.page as u64) << page_shift) | self.offset as u64
    }
}

/// What [`PagedPool::prepare_append`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prepared {
    /// The logical pages that were mapped: the entries of the table that are new.
    pub mapped: Range<u32>,
    /// What to do about the page the slot's end lies in; `None` when the append starts a page.
    pub cow: Option<CowAction>,
}

/// What a slot or a published prefix let go of.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Trimmed {
    /// Entries of its table that name nothing any more.
    pub unmapped: u32,
    /// Of their pages, those nobody else named: they are free again.
    pub freed: u32,
}

/// A published prefix: pages that stay as they are until it is given back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrefixHandle {
    index: u32,
    generation: u32,
}

impl PrefixHandle {
    pub fn index(&self) -> u32 {
        self.index
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PagedPoolStats {
    pub total_pages: u32,
    pub free_pages: u32,
    /// Free pages that are promised to slots.
    pub reserved_pages: u32,
    /// The most pages that were in use at a time.
    pub peak_used_pages: u32,
    /// Pages a slot took because it shared the one it was about to write into.
    pub cow_copies: u64,
    pub prefixes: u32,
}

pub struct PagedPool {
    cfg: PagedPoolConfig,
    shift: u32,
    /// Entries from one slot's table to the next.
    stride: u32,
    /// Per physical page: the tables that name it.
    refcount: Box<[u32]>,
    /// The free pages, a stack: `free[..free_len]`.
    free: Box<[u32]>,
    free_len: u32,
    /// `[max_slots][stride]`, as a kernel sees it: [`UNMAPPED`] from a slot's `pages` on.
    tables: Box<[u32]>,
    slot_pages: Box<[u32]>,
    slot_len: Box<[Position]>,
    /// Free pages promised to each slot, and their sum.
    slot_reserved: Box<[u32]>,
    reserved: u32,
    /// `[max_prefixes][max_pages_per_slot]`.
    prefix_tables: Box<[u32]>,
    prefix_pages: Box<[u32]>,
    prefix_len: Box<[Position]>,
    prefix_generation: Box<[u32]>,
    prefix_live: Box<[bool]>,
    /// The free handles, a stack.
    prefix_free: Box<[u32]>,
    prefix_free_len: u32,
    peak_used: u32,
    cow_copies: u64,
}

impl PagedPool {
    /// Allocates the tables of a pool: every byte it will ever use.
    pub fn new(cfg: PagedPoolConfig) -> Result<PagedPool, PagedPoolError> {
        if !cfg.page_tokens.is_power_of_two() {
            return Err(PagedPoolError::InvalidConfig("page_tokens is not a power of two"));
        }
        if cfg.total_pages == 0 || cfg.total_pages == UNMAPPED {
            return Err(PagedPoolError::InvalidConfig("total_pages is 0 or the entry that names no page"));
        }
        if cfg.max_slots == 0 || cfg.max_pages_per_slot == 0 {
            return Err(PagedPoolError::InvalidConfig("max_slots or max_pages_per_slot is 0"));
        }
        let shift = cfg.page_tokens.trailing_zeros();
        // A kernel keeps the row of a selected position in an i32 (K12).
        if (cfg.total_pages as u64) << shift > i32::MAX as u64 + 1 {
            return Err(PagedPoolError::InvalidConfig("the pool has more than 2^31 positions"));
        }
        let stride = cfg.max_pages_per_slot.checked_next_multiple_of(LINE_ENTRIES).ok_or(PagedPoolError::InvalidConfig("max_pages_per_slot is too large"))?;
        let entries = |rows: u32, per: u32| {
            (rows as usize).checked_mul(per as usize).ok_or(PagedPoolError::InvalidConfig("the page tables do not fit the address space"))
        };
        let (total, slots, prefixes) = (cfg.total_pages as usize, cfg.max_slots as usize, cfg.max_prefixes as usize);
        Ok(PagedPool {
            cfg,
            shift,
            stride,
            refcount: vec![0; total].into_boxed_slice(),
            // The lowest page is on top.
            free: (0..cfg.total_pages).rev().collect(),
            free_len: cfg.total_pages,
            tables: vec![UNMAPPED; entries(cfg.max_slots, stride)?].into_boxed_slice(),
            slot_pages: vec![0; slots].into_boxed_slice(),
            slot_len: vec![0; slots].into_boxed_slice(),
            slot_reserved: vec![0; slots].into_boxed_slice(),
            reserved: 0,
            prefix_tables: vec![UNMAPPED; entries(cfg.max_prefixes, cfg.max_pages_per_slot)?].into_boxed_slice(),
            prefix_pages: vec![0; prefixes].into_boxed_slice(),
            prefix_len: vec![0; prefixes].into_boxed_slice(),
            prefix_generation: vec![0; prefixes].into_boxed_slice(),
            prefix_live: vec![false; prefixes].into_boxed_slice(),
            prefix_free: (0..cfg.max_prefixes).rev().collect(),
            prefix_free_len: cfg.max_prefixes,
            peak_used: 0,
            cow_copies: 0,
        })
    }

    pub fn config(&self) -> &PagedPoolConfig {
        &self.cfg
    }

    pub fn page_tokens(&self) -> u32 {
        self.cfg.page_tokens
    }

    /// `page = pos >> page_shift()`.
    pub fn page_shift(&self) -> u32 {
        self.shift
    }

    /// `offset = pos & page_mask()`.
    pub fn page_mask(&self) -> u64 {
        self.cfg.page_tokens as u64 - 1
    }

    /// Entries from one slot's page table to the next in [`Self::slot_tables`].
    pub fn table_stride(&self) -> u32 {
        self.stride
    }

    pub fn total_pages(&self) -> u32 {
        self.cfg.total_pages
    }

    pub fn free_pages(&self) -> u32 {
        self.free_len
    }

    pub fn used_pages(&self) -> u32 {
        self.cfg.total_pages - self.free_len
    }

    /// Free pages that are promised to slots.
    pub fn reserved_pages(&self) -> u32 {
        self.reserved
    }

    /// Free pages that are promised to nobody.
    pub fn available_pages(&self) -> u32 {
        self.free_len - self.reserved
    }

    /// The tables that name a physical page; 0 for a free one and for one the pool does not have.
    pub fn refcount(&self, phys: u32) -> u32 {
        self.refcount.get(phys as usize).copied().unwrap_or(0)
    }

    /// [`Self::refcount`] of every page.
    pub fn refcounts(&self) -> &[u32] {
        &self.refcount
    }

    pub fn stats(&self) -> PagedPoolStats {
        PagedPoolStats {
            total_pages: self.cfg.total_pages,
            free_pages: self.free_len,
            reserved_pages: self.reserved,
            peak_used_pages: self.peak_used,
            cow_copies: self.cow_copies,
            prefixes: self.cfg.max_prefixes - self.prefix_free_len,
        }
    }

    fn slot(&self, slot: SlotId) -> Result<usize, PagedPoolError> {
        if slot < self.cfg.max_slots {
            Ok(slot as usize)
        } else {
            Err(PagedPoolError::SlotOutOfRange { slot, max_slots: self.cfg.max_slots })
        }
    }

    fn prefix(&self, handle: PrefixHandle) -> Result<usize, PagedPoolError> {
        let i = handle.index as usize;
        if self.prefix_live.get(i) == Some(&true) && self.prefix_generation[i] == handle.generation {
            Ok(i)
        } else {
            Err(PagedPoolError::StalePrefix { index: handle.index })
        }
    }

    /// Pages that hold `tokens` positions.
    fn pages_for(&self, tokens: Position) -> u64 {
        tokens.div_ceil(self.cfg.page_tokens as u64)
    }

    fn row_of(&self, s: usize) -> Range<usize> {
        let start = s * self.stride as usize;
        start..start + self.stride as usize
    }

    fn prefix_row(&self, i: usize) -> Range<usize> {
        let start = i * self.cfg.max_pages_per_slot as usize;
        start..start + self.cfg.max_pages_per_slot as usize
    }

    /// The positions a slot holds: those before its end.
    pub fn slot_len(&self, slot: SlotId) -> Result<Position, PagedPoolError> {
        Ok(self.slot_len[self.slot(slot)?])
    }

    /// The logical pages a slot has mapped.
    pub fn slot_pages(&self, slot: SlotId) -> Result<u32, PagedPoolError> {
        Ok(self.slot_pages[self.slot(slot)?])
    }

    /// The free pages that are promised to a slot.
    pub fn slot_reserved(&self, slot: SlotId) -> Result<u32, PagedPoolError> {
        Ok(self.slot_reserved[self.slot(slot)?])
    }

    /// A slot's page table, as far as it is mapped: entry `i` is the physical page of logical page `i`.
    pub fn page_table_slice(&self, slot: SlotId) -> Result<&[u32], PagedPoolError> {
        let s = self.slot(slot)?;
        let row = self.row_of(s);
        Ok(&self.tables[row.start..row.start + self.slot_pages[s] as usize])
    }

    /// A slot's whole page table, [`Self::table_stride`] entries: what a device has a copy of.
    pub fn page_table_row(&self, slot: SlotId) -> Result<&[u32], PagedPoolError> {
        let s = self.slot(slot)?;
        Ok(&self.tables[self.row_of(s)])
    }

    /// The page tables of all slots, `[max_slots][table_stride]`.
    pub fn slot_tables(&self) -> &[u32] {
        &self.tables
    }

    /// Where position `pos` of a slot lies. It has to be mapped; it need not be before the slot's end,
    /// because that is where a slot writes.
    pub fn physical_location(&self, slot: SlotId, pos: Position) -> Result<PhysLoc, PagedPoolError> {
        let s = self.slot(slot)?;
        let mapped = (self.slot_pages[s] as u64) << self.shift;
        if pos >= mapped {
            return Err(PagedPoolError::InvalidPosition { slot, pos, limit: mapped });
        }
        let page = self.tables[self.row_of(s).start + (pos >> self.shift) as usize];
        Ok(PhysLoc { page, offset: (pos & self.page_mask()) as u32 })
    }

    /// Whether others name logical page `logical_page` of a slot too.
    pub fn is_shared(&self, slot: SlotId, logical_page: u32) -> Result<bool, PagedPoolError> {
        Ok(self.refcount[self.mapped_page(slot, logical_page)? as usize] > 1)
    }

    fn mapped_page(&self, slot: SlotId, logical_page: u32) -> Result<u32, PagedPoolError> {
        let s = self.slot(slot)?;
        if logical_page >= self.slot_pages[s] {
            let (pos, limit) = ((logical_page as u64) << self.shift, (self.slot_pages[s] as u64) << self.shift);
            return Err(PagedPoolError::InvalidPosition { slot, pos, limit });
        }
        Ok(self.tables[self.row_of(s).start + logical_page as usize])
    }

    /// The pages slot `s` can still take: those promised to it and those promised to nobody.
    fn within_reach(&self, s: usize) -> u32 {
        self.slot_reserved[s] + self.available_pages()
    }

    /// Takes a free page for slot `s`, one of those promised to it first. The caller has seen to it
    /// that there is one ([`Self::within_reach`]).
    fn take(&mut self, s: usize) -> u32 {
        if self.slot_reserved[s] > 0 {
            self.slot_reserved[s] -= 1;
            self.reserved -= 1;
        }
        self.free_len -= 1;
        let phys = self.free[self.free_len as usize];
        debug_assert_eq!(self.refcount[phys as usize], 0, "a page on the free list that somebody names");
        self.refcount[phys as usize] = 1;
        self.peak_used = self.peak_used.max(self.used_pages());
        phys
    }

    /// One table names `phys` no longer. Returns whether that was the last.
    fn drop_ref(&mut self, phys: u32) -> bool {
        let count = &mut self.refcount[phys as usize];
        debug_assert!(*count > 0, "a page given back twice");
        *count -= 1;
        if *count > 0 {
            return false;
        }
        self.free[self.free_len as usize] = phys;
        self.free_len += 1;
        true
    }

    /// Promises `pages` more free pages to a slot: nobody else gets them, whatever comes.
    pub fn reserve(&mut self, slot: SlotId, pages: u32) -> Result<(), PagedPoolError> {
        let s = self.slot(slot)?;
        if pages > self.available_pages() {
            return Err(PagedPoolError::OutOfPages { needed: pages, available: self.available_pages() });
        }
        self.slot_reserved[s] += pages;
        self.reserved += pages;
        Ok(())
    }

    /// Takes back what a slot was promised and has not used. Returns how many pages that was.
    pub fn unreserve(&mut self, slot: SlotId) -> Result<u32, PagedPoolError> {
        let s = self.slot(slot)?;
        let pages = std::mem::take(&mut self.slot_reserved[s]);
        self.reserved -= pages;
        Ok(pages)
    }

    /// Maps one more logical page of a slot, behind those it has. Returns its physical page.
    pub fn alloc_page(&mut self, slot: SlotId) -> Result<u32, PagedPoolError> {
        let s = self.slot(slot)?;
        let at = self.slot_pages[s];
        let mapped = self.map(slot, s, at as u64 + 1)?;
        debug_assert_eq!(mapped, at..at + 1);
        Ok(self.tables[self.row_of(s).start + at as usize])
    }

    /// Maps logical pages of slot `s` until it has `pages`, all of them or none.
    fn map(&mut self, slot: SlotId, s: usize, pages: u64) -> Result<Range<u32>, PagedPoolError> {
        let have = self.slot_pages[s];
        if pages > self.cfg.max_pages_per_slot as u64 {
            return Err(PagedPoolError::CapacityExceeded { slot, pages, max_pages: self.cfg.max_pages_per_slot });
        }
        let pages = pages as u32;
        if pages <= have {
            return Ok(have..have);
        }
        let (needed, available) = (pages - have, self.within_reach(s));
        if needed > available {
            return Err(PagedPoolError::OutOfPages { needed, available });
        }
        let row = self.row_of(s).start;
        for at in have..pages {
            let phys = self.take(s);
            self.tables[row + at as usize] = phys;
        }
        self.slot_pages[s] = pages;
        Ok(have..pages)
    }

    /// Maps what a slot needs to hold position `pos`, all of it or nothing. Returns the logical pages that
    /// are new. The slot's end stays where it is.
    pub fn ensure_capacity_for_pos(&mut self, slot: SlotId, pos: Position) -> Result<Range<u32>, PagedPoolError> {
        let s = self.slot(slot)?;
        self.map(slot, s, (pos >> self.shift) + 1)
    }

    /// Makes logical page `logical_page` of a slot one that it alone names. If others name it too, the
    /// slot's table gets a free page in its place, and the caller copies the old page's bytes there.
    pub fn cow_page(&mut self, slot: SlotId, logical_page: u32) -> Result<CowAction, PagedPoolError> {
        let src_phys = self.mapped_page(slot, logical_page)?;
        if self.refcount[src_phys as usize] == 1 {
            return Ok(CowAction::Unchanged(src_phys));
        }
        let s = slot as usize;
        if self.within_reach(s) == 0 {
            return Err(PagedPoolError::OutOfPages { needed: 1, available: 0 });
        }
        let dst_phys = self.take(s);
        self.tables[self.row_of(s).start + logical_page as usize] = dst_phys;
        // Others name it still: it does not become free.
        self.drop_ref(src_phys);
        self.cow_copies += 1;
        Ok(CowAction::Copy { src_phys, dst_phys })
    }

    /// Everything a slot needs before it writes `tokens` positions at its end, all of it or nothing: the
    /// pages they lie in are mapped, and the one the end lies in is the slot's alone. The end itself moves
    /// with [`Self::append`], once the rows are there.
    pub fn prepare_append(&mut self, slot: SlotId, tokens: u64) -> Result<Prepared, PagedPoolError> {
        let s = self.slot(slot)?;
        let (len, have) = (self.slot_len[s], self.slot_pages[s]);
        if tokens == 0 {
            return Ok(Prepared { mapped: have..have, cow: None });
        }
        let pages = self.pages_for(len.saturating_add(tokens));
        if pages > self.cfg.max_pages_per_slot as u64 {
            return Err(PagedPoolError::CapacityExceeded { slot, pages, max_pages: self.cfg.max_pages_per_slot });
        }
        // The page the end lies in, if rows of the slot are in it already.
        let tail = (len & self.page_mask() != 0).then_some((len >> self.shift) as u32);
        let copies = match tail {
            Some(page) => self.is_shared(slot, page)? as u32,
            None => 0,
        };
        let (needed, available) = ((pages as u32).saturating_sub(have) + copies, self.within_reach(s));
        if needed > available {
            return Err(PagedPoolError::OutOfPages { needed, available });
        }
        let cow = match tail {
            Some(page) => Some(self.cow_page(slot, page)?),
            None => None,
        };
        let mapped = self.map(slot, s, pages)?;
        Ok(Prepared { mapped, cow })
    }

    /// Moves a slot's end `tokens` positions on: their rows are written, or about to be. They have to be
    /// mapped, in pages that the slot alone names.
    pub fn append(&mut self, slot: SlotId, tokens: u64) -> Result<(), PagedPoolError> {
        let s = self.slot(slot)?;
        let (len, mapped) = (self.slot_len[s], (self.slot_pages[s] as u64) << self.shift);
        let end = len.checked_add(tokens).filter(|&end| end <= mapped).ok_or(PagedPoolError::InvalidPosition {
            slot,
            pos: len.saturating_add(tokens),
            limit: mapped,
        })?;
        if tokens == 0 {
            return Ok(());
        }
        let row = self.row_of(s).start;
        for logical_page in (len >> self.shift) as u32..=((end - 1) >> self.shift) as u32 {
            let phys = self.tables[row + logical_page as usize];
            if self.refcount[phys as usize] != 1 {
                return Err(PagedPoolError::PageShared { slot, logical_page, phys });
            }
        }
        self.slot_len[s] = end;
        Ok(())
    }

    /// Unmaps the logical pages of slot `s` from `keep` on.
    fn unmap(&mut self, s: usize, keep: u32) -> Trimmed {
        let (row, have) = (self.row_of(s).start, self.slot_pages[s]);
        let mut out = Trimmed::default();
        for at in (keep..have).rev() {
            let phys = std::mem::replace(&mut self.tables[row + at as usize], UNMAPPED);
            out.unmapped += 1;
            out.freed += self.drop_ref(phys) as u32;
        }
        self.slot_pages[s] = keep.min(have);
        out
    }

    /// Sets a slot's end back to `committed_tokens` and lets go of every page that lies wholly behind
    /// it: refused drafts, and what was mapped ahead. A page others name too stays theirs.
    pub fn rollback_slot_to(&mut self, slot: SlotId, committed_tokens: Position) -> Result<Trimmed, PagedPoolError> {
        let s = self.slot(slot)?;
        if committed_tokens > self.slot_len[s] {
            return Err(PagedPoolError::InvalidPosition { slot, pos: committed_tokens, limit: self.slot_len[s] });
        }
        self.slot_len[s] = committed_tokens;
        Ok(self.unmap(s, self.pages_for(committed_tokens) as u32))
    }

    /// [`Self::rollback_slot_to`], by the first position that is not kept.
    pub fn rollback_to_pos(&mut self, slot: SlotId, pos: Position) -> Result<Trimmed, PagedPoolError> {
        self.rollback_slot_to(slot, pos)
    }

    /// Empties a slot: its pages, and what it was promised.
    pub fn release_slot(&mut self, slot: SlotId) -> Result<Trimmed, PagedPoolError> {
        let s = self.slot(slot)?;
        self.unreserve(slot)?;
        self.slot_len[s] = 0;
        Ok(self.unmap(s, 0))
    }

    fn empty(&self, slot: SlotId) -> Result<usize, PagedPoolError> {
        let s = self.slot(slot)?;
        if self.slot_pages[s] != 0 || self.slot_len[s] != 0 {
            return Err(PagedPoolError::SlotNotEmpty { slot });
        }
        Ok(s)
    }

    /// Gives the empty slot `dst` the first `tokens` positions of `src`: the same pages, and no copy. The
    /// page `dst` ends in is `src`'s too, so `dst` writes after [`Self::cow_page`] or
    /// [`Self::prepare_append`] only.
    pub fn fork_slot(&mut self, src: SlotId, dst: SlotId, tokens: Position) -> Result<(), PagedPoolError> {
        let (from, to) = (self.slot(src)?, self.empty(dst)?);
        if tokens > self.slot_len[from] {
            return Err(PagedPoolError::InvalidPosition { slot: src, pos: tokens, limit: self.slot_len[from] });
        }
        let (pages, a, b) = (self.pages_for(tokens) as usize, self.row_of(from).start, self.row_of(to).start);
        for at in 0..pages {
            let phys = self.tables[a + at];
            self.refcount[phys as usize] += 1;
            self.tables[b + at] = phys;
        }
        self.slot_pages[to] = pages as u32;
        self.slot_len[to] = tokens;
        Ok(())
    }

    /// Publishes the first `tokens` positions of a slot: their pages stay as they are for as long as the
    /// handle lives, whatever becomes of the slot.
    pub fn publish_prefix(&mut self, slot: SlotId, tokens: Position) -> Result<PrefixHandle, PagedPoolError> {
        let s = self.slot(slot)?;
        if tokens == 0 || tokens > self.slot_len[s] {
            return Err(PagedPoolError::InvalidPosition { slot, pos: tokens, limit: self.slot_len[s] });
        }
        if self.prefix_free_len == 0 {
            return Err(PagedPoolError::OutOfPrefixes { max_prefixes: self.cfg.max_prefixes });
        }
        self.prefix_free_len -= 1;
        let i = self.prefix_free[self.prefix_free_len as usize] as usize;
        let (pages, a, b) = (self.pages_for(tokens) as usize, self.row_of(s).start, self.prefix_row(i).start);
        for at in 0..pages {
            let phys = self.tables[a + at];
            self.refcount[phys as usize] += 1;
            self.prefix_tables[b + at] = phys;
        }
        self.prefix_pages[i] = pages as u32;
        self.prefix_len[i] = tokens;
        self.prefix_live[i] = true;
        Ok(PrefixHandle { index: i as u32, generation: self.prefix_generation[i] })
    }

    /// Gives the empty slot `dst` a published prefix: the same pages, and no copy. As after
    /// [`Self::fork_slot`], the page it ends in is not `dst`'s to write.
    pub fn share_prefix(&mut self, handle: PrefixHandle, dst: SlotId) -> Result<(), PagedPoolError> {
        let (i, to) = (self.prefix(handle)?, self.empty(dst)?);
        let (pages, a, b) = (self.prefix_pages[i] as usize, self.prefix_row(i).start, self.row_of(to).start);
        for at in 0..pages {
            let phys = self.prefix_tables[a + at];
            self.refcount[phys as usize] += 1;
            self.tables[b + at] = phys;
        }
        self.slot_pages[to] = pages as u32;
        self.slot_len[to] = self.prefix_len[i];
        Ok(())
    }

    /// Gives a published prefix back. Its pages are free again where no slot and no other prefix names them.
    pub fn unpublish_prefix(&mut self, handle: PrefixHandle) -> Result<Trimmed, PagedPoolError> {
        let i = self.prefix(handle)?;
        let row = self.prefix_row(i).start;
        let mut out = Trimmed::default();
        for at in (0..self.prefix_pages[i] as usize).rev() {
            let phys = std::mem::replace(&mut self.prefix_tables[row + at], UNMAPPED);
            out.unmapped += 1;
            out.freed += self.drop_ref(phys) as u32;
        }
        self.prefix_pages[i] = 0;
        self.prefix_len[i] = 0;
        self.prefix_live[i] = false;
        self.prefix_generation[i] = self.prefix_generation[i].wrapping_add(1);
        self.prefix_free[self.prefix_free_len as usize] = i as u32;
        self.prefix_free_len += 1;
        Ok(out)
    }

    /// The positions of a published prefix.
    pub fn prefix_len(&self, handle: PrefixHandle) -> Result<Position, PagedPoolError> {
        Ok(self.prefix_len[self.prefix(handle)?])
    }

    /// The page table of a published prefix.
    pub fn prefix_pages(&self, handle: PrefixHandle) -> Result<&[u32], PagedPoolError> {
        let i = self.prefix(handle)?;
        let row = self.prefix_row(i).start;
        Ok(&self.prefix_tables[row..row + self.prefix_pages[i] as usize])
    }

    /// The pages that would be free if a published prefix were given back now: those only it names.
    pub fn prefix_exclusive_pages(&self, handle: PrefixHandle) -> Result<u32, PagedPoolError> {
        Ok(self.prefix_pages(handle)?.iter().filter(|&&phys| self.refcount[phys as usize] == 1).count() as u32)
    }
}

#[cfg(test)]
impl PagedPool {
    /// The published prefixes there are.
    pub(crate) fn live_prefixes(&self) -> Vec<PrefixHandle> {
        let live = |i: usize| self.prefix_live[i].then(|| PrefixHandle { index: i as u32, generation: self.prefix_generation[i] });
        (0..self.cfg.max_prefixes as usize).filter_map(live).collect()
    }

    /// Every page is free or named, and by exactly as many tables as its count says; nothing is free
    /// twice; a table names nothing behind its pages; only a slot's own rows are in pages it shares; and
    /// what is promised is there.
    pub(crate) fn check(&self) {
        let total = self.cfg.total_pages as usize;
        let mut named = vec![0u32; total];
        for s in 0..self.cfg.max_slots as usize {
            let (row, pages, len) = (&self.tables[self.row_of(s)], self.slot_pages[s] as usize, self.slot_len[s]);
            assert!(pages <= self.cfg.max_pages_per_slot as usize && len <= (pages as u64) << self.shift, "slot {s}: {len} positions in {pages} pages");
            assert!(row[pages..].iter().all(|&e| e == UNMAPPED), "slot {s} names a page behind its last");
            for (at, &phys) in row[..pages].iter().enumerate() {
                assert!((phys as usize) < total, "slot {s} page {at} names {phys}");
                named[phys as usize] += 1;
                let held = (at as u64) < self.pages_for(len);
                assert!(held || self.refcount[phys as usize] == 1, "slot {s} shares page {at}, which lies behind its end");
            }
        }
        for i in 0..self.cfg.max_prefixes as usize {
            let (row, pages) = (&self.prefix_tables[self.prefix_row(i)], self.prefix_pages[i] as usize);
            assert!(row[pages..].iter().all(|&e| e == UNMAPPED), "prefix {i} names a page behind its last");
            assert_eq!(self.prefix_live[i], pages > 0, "prefix {i}");
            assert_eq!(pages as u64, self.pages_for(self.prefix_len[i]), "prefix {i}");
            for &phys in &row[..pages] {
                named[phys as usize] += 1;
            }
        }
        assert_eq!(&named[..], &self.refcount[..], "the tables that name each page");
        let free = &self.free[..self.free_len as usize];
        let mut seen = vec![false; total];
        for &phys in free {
            assert!(!std::mem::replace(&mut seen[phys as usize], true), "page {phys} is free twice");
            assert_eq!(named[phys as usize], 0, "page {phys} is free and named");
        }
        let live = named.iter().filter(|&&n| n > 0).count();
        assert_eq!(free.len() + live, total, "free and named pages");
        assert_eq!(self.slot_reserved.iter().sum::<u32>(), self.reserved);
        assert!(self.reserved <= self.free_len, "{} pages promised, {} free", self.reserved, self.free_len);
        let handles = &self.prefix_free[..self.prefix_free_len as usize];
        assert_eq!(handles.len() + self.prefix_live.iter().filter(|&&l| l).count(), self.cfg.max_prefixes as usize);
        assert!(handles.iter().all(|&i| !self.prefix_live[i as usize]), "a live prefix among the free handles");
    }
}

#[cfg(test)]
mod tests {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    use super::*;

    /// Counts what a thread asks the heap for, in this crate's unit tests only.
    struct Counting;

    thread_local! {
        static ASKED: Cell<u64> = const { Cell::new(0) };
    }

    fn asked() -> u64 {
        ASKED.with(Cell::get)
    }

    fn count() {
        let _ = ASKED.try_with(|n| n.set(n.get() + 1));
    }

    // SAFETY: every call goes to the system's allocator as it came.
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            count();
            System.alloc(l)
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            System.dealloc(p, l)
        }
        unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
            count();
            System.alloc_zeroed(l)
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, size: usize) -> *mut u8 {
            count();
            System.realloc(p, l, size)
        }
    }

    #[global_allocator]
    static ALLOCATOR: Counting = Counting;

    /// Runs an operation of the pool, which must not ask the heap for anything.
    fn quiet<T>(op: impl FnOnce() -> T) -> T {
        let before = asked();
        let out = op();
        assert_eq!(asked(), before, "an operation of the pool allocated");
        out
    }

    fn cfg(page_tokens: u32, total_pages: u32, max_slots: u32, max_pages_per_slot: u32, max_prefixes: u32) -> PagedPoolConfig {
        PagedPoolConfig { page_tokens, total_pages, max_slots, max_pages_per_slot, max_prefixes }
    }

    fn pool(page_tokens: u32, total_pages: u32, max_slots: u32, max_pages_per_slot: u32, max_prefixes: u32) -> PagedPool {
        PagedPool::new(cfg(page_tokens, total_pages, max_slots, max_pages_per_slot, max_prefixes)).unwrap()
    }

    /// Where each of the pool's buffers lies and how long it is: none of them can move or grow.
    fn footprint(p: &PagedPool) -> [(usize, usize); 12] {
        fn at<T>(b: &[T]) -> (usize, usize) {
            (b.as_ptr() as usize, b.len())
        }
        [
            at(&p.refcount),
            at(&p.free),
            at(&p.tables),
            at(&p.slot_pages),
            at(&p.slot_len),
            at(&p.slot_reserved),
            at(&p.prefix_tables),
            at(&p.prefix_pages),
            at(&p.prefix_len),
            at(&p.prefix_generation),
            at(&p.prefix_live),
            at(&p.prefix_free),
        ]
    }

    #[test]
    fn the_counter_sees_an_allocation() {
        let before = asked();
        let v = std::hint::black_box(vec![1u8; 100]);
        assert!(asked() > before, "{}", v.len());
    }

    #[test]
    fn a_configuration_that_is_no_pool_is_refused() {
        let bad = |c: PagedPoolConfig| matches!(PagedPool::new(c), Err(PagedPoolError::InvalidConfig(_)));
        for page_tokens in [0, 3, 6, 96, 255, 257, u32::MAX] {
            assert!(bad(cfg(page_tokens, 8, 2, 4, 1)), "{page_tokens}");
        }
        assert!(bad(cfg(64, 0, 2, 4, 1)) && bad(cfg(64, u32::MAX, 2, 4, 1)));
        assert!(bad(cfg(64, 8, 0, 4, 1)) && bad(cfg(64, 8, 2, 0, 1)));
        assert!(bad(cfg(64, 8, 1, u32::MAX, 0)), "a stride that does not fit");
        // A selected position's row is an i32 in K12: 2^31 positions at most.
        assert!(bad(cfg(256, (1 << 23) + 1, 2, 4, 1)));
        assert!(PagedPool::new(cfg(256, 1 << 23, 1, 1, 0)).is_ok());
        for page_tokens in [1, 2, 64, 256, 1 << 20] {
            let p = pool(page_tokens, 8, 2, 4, 0);
            assert_eq!((1u64 << p.page_shift(), p.page_mask()), (page_tokens as u64, page_tokens as u64 - 1));
        }
    }

    #[test]
    fn the_pools_of_the_decision_have_the_tables_it_names() {
        // 4,194,304 positions in pages of 256, 8 slots of up to 1,048,576.
        let c = PagedPoolConfig::for_context(256, 4 << 20, 8, 1 << 20, 64);
        assert_eq!((c.total_pages, c.max_pages_per_slot), (16_384, 4_096));
        let p = PagedPool::new(c).unwrap();
        assert_eq!((p.table_stride(), p.slot_tables().len() * 4), (4_096, 131_072));
        // A context that is no whole number of pages or lines of entries.
        let c = PagedPoolConfig::for_context(256, 1_000, 3, 2_561, 0);
        assert_eq!((c.total_pages, c.max_pages_per_slot), (4, 11));
        let p = PagedPool::new(c).unwrap();
        assert_eq!((p.table_stride(), p.slot_tables().len(), p.page_table_row(2).unwrap().len()), (32, 96, 32));
        assert!(p.slot_tables().iter().all(|&e| e == UNMAPPED));
    }

    #[test]
    fn interleaved_pages_reach_the_last_row_of_a_native_window() {
        for limit in [524_288u64, 524_352, 1_048_576] {
            let c = PagedPoolConfig::for_context(256, 2 * limit.next_multiple_of(256), 2, limit, 0);
            let mut p = PagedPool::new(c).unwrap();
            for page in 0..limit.div_ceil(256) {
                for slot in 0..2 {
                    assert_eq!(p.alloc_page(slot).unwrap() as u64, 2 * page + slot as u64);
                }
            }
            for pos in [524_287, 524_288, 524_543, 524_544, limit - 1].into_iter().filter(|&i| i < limit) {
                let row = p.physical_location(1, pos).unwrap().row(p.page_shift());
                assert_eq!(row, (pos / 256 * 2 + 1) * 256 + pos % 256);
                assert!(i32::try_from(row).is_ok());
            }
            let rows = 2 * limit.next_multiple_of(256);
            assert!(p.ensure_capacity_for_pos(1, rows / 2).is_err());
            assert_eq!(p.free_pages(), 0);
            if limit == 1_048_576 {
                let last = p.physical_location(1, limit - 1).unwrap().row(p.page_shift());
                assert_eq!((last + 1) * 9 * (528 + 132), 12_457_082_880);
            }
            p.check();
        }
    }

    #[test]
    fn pages_come_lowest_first_and_a_position_is_a_page_and_an_offset() {
        let mut p = pool(64, 6, 2, 4, 1);
        assert_eq!(p.ensure_capacity_for_pos(0, 0), Ok(0..1));
        assert_eq!(p.ensure_capacity_for_pos(1, 130), Ok(0..3));
        assert_eq!(p.ensure_capacity_for_pos(0, 64), Ok(1..2));
        assert_eq!(p.ensure_capacity_for_pos(0, 127), Ok(2..2), "mapped already");
        assert_eq!((p.page_table_slice(0).unwrap(), p.page_table_slice(1).unwrap()), (&[0, 4][..], &[1, 2, 3][..]));
        assert_eq!(p.page_table_row(0).unwrap()[..3], [0, 4, UNMAPPED]);
        assert_eq!(p.physical_location(0, 65), Ok(PhysLoc { page: 4, offset: 1 }));
        assert_eq!(p.physical_location(1, 191).map(|l| l.row(p.page_shift())), Ok(3 * 64 + 63));
        assert_eq!(p.physical_location(0, 128), Err(PagedPoolError::InvalidPosition { slot: 0, pos: 128, limit: 128 }));
        assert_eq!(p.alloc_page(1), Ok(5));
        assert_eq!((p.free_pages(), p.used_pages(), p.stats().peak_used_pages), (0, 6, 6));
        assert_eq!(p.alloc_page(0), Err(PagedPoolError::OutOfPages { needed: 1, available: 0 }));
        assert_eq!(p.alloc_page(1), Err(PagedPoolError::CapacityExceeded { slot: 1, pages: 5, max_pages: 4 }));
        assert_eq!(p.ensure_capacity_for_pos(1, 256), Err(PagedPoolError::CapacityExceeded { slot: 1, pages: 5, max_pages: 4 }));
        assert_eq!(p.slot_len(2), Err(PagedPoolError::SlotOutOfRange { slot: 2, max_slots: 2 }));
        // The page that was given back last is taken first.
        assert_eq!(p.release_slot(1), Ok(Trimmed { unmapped: 4, freed: 4 }));
        assert_eq!((p.alloc_page(0), p.alloc_page(0)), (Ok(1), Ok(2)));
        p.check();
    }

    #[test]
    fn mapping_takes_all_the_pages_it_needs_or_none() {
        let mut p = pool(16, 5, 2, 8, 1);
        p.ensure_capacity_for_pos(0, 47).unwrap();
        assert_eq!(p.ensure_capacity_for_pos(1, 16 * 3 - 1), Err(PagedPoolError::OutOfPages { needed: 3, available: 2 }));
        assert_eq!((p.slot_pages(1), p.free_pages()), (Ok(0), 2));
        assert_eq!(p.prepare_append(1, 33), Err(PagedPoolError::OutOfPages { needed: 3, available: 2 }));
        assert_eq!(p.prepare_append(1, 32), Ok(Prepared { mapped: 0..2, cow: None }));
        assert_eq!(p.prepare_append(1, 129), Err(PagedPoolError::CapacityExceeded { slot: 1, pages: 9, max_pages: 8 }));
        p.append(1, 1).unwrap();
        for endless in [u64::MAX, u64::MAX - 1, u64::MAX - 64] {
            assert!(matches!(p.prepare_append(1, endless), Err(PagedPoolError::CapacityExceeded { slot: 1, .. })), "{endless} tokens");
        }
        p.check();
    }

    #[test]
    fn a_slot_ends_where_its_rows_end_and_never_in_a_page_it_shares() {
        let mut p = pool(8, 8, 3, 4, 2);
        assert_eq!(p.append(0, 1), Err(PagedPoolError::InvalidPosition { slot: 0, pos: 1, limit: 0 }));
        assert_eq!(p.prepare_append(0, 0), Ok(Prepared { mapped: 0..0, cow: None }));
        assert_eq!(p.prepare_append(0, 12), Ok(Prepared { mapped: 0..2, cow: None }));
        p.append(0, 12).unwrap();
        assert_eq!(p.append(0, 5), Err(PagedPoolError::InvalidPosition { slot: 0, pos: 17, limit: 16 }));
        assert_eq!(p.append(0, u64::MAX), Err(PagedPoolError::InvalidPosition { slot: 0, pos: u64::MAX, limit: 16 }));
        // Another slot takes the first 10 positions: both pages are shared now.
        p.fork_slot(0, 1, 10).unwrap();
        assert_eq!((p.slot_len(1), p.page_table_slice(1).unwrap()), (Ok(10), &[0, 1][..]));
        assert_eq!((p.is_shared(0, 0), p.is_shared(0, 1), p.refcount(0), p.refcount(1)), (Ok(true), Ok(true), 2, 2));
        // Neither may write into the page both end in.
        assert_eq!(p.append(1, 1), Err(PagedPoolError::PageShared { slot: 1, logical_page: 1, phys: 1 }));
        assert_eq!(p.append(0, 4), Err(PagedPoolError::PageShared { slot: 0, logical_page: 1, phys: 1 }));
        // The fork takes a page of its own; then the first has its page to itself again.
        assert_eq!(p.prepare_append(1, 3), Ok(Prepared { mapped: 2..2, cow: Some(CowAction::Copy { src_phys: 1, dst_phys: 2 }) }));
        assert_eq!((p.append(1, 3), p.append(0, 4)), (Ok(()), Ok(())));
        assert_eq!((p.page_table_slice(0).unwrap(), p.page_table_slice(1).unwrap()), (&[0, 1][..], &[0, 2][..]));
        assert_eq!(p.prepare_append(0, 1), Ok(Prepared { mapped: 2..3, cow: None }), "an append that starts a page copies nothing");
        assert_eq!(p.stats().cow_copies, 1);
        p.check();
    }

    #[test]
    fn copy_on_write_gives_the_writer_a_page_and_leaves_the_others_theirs() {
        let mut p = pool(4, 6, 3, 4, 2);
        p.prepare_append(0, 6).unwrap();
        p.append(0, 6).unwrap();
        assert_eq!(p.cow_page(0, 1), Ok(CowAction::Unchanged(1)));
        let prefix = p.publish_prefix(0, 6).unwrap();
        p.fork_slot(0, 1, 5).unwrap();
        assert_eq!((p.refcount(0), p.refcount(1)), (3, 3));
        let a = p.cow_page(1, 1).unwrap();
        assert_eq!((a, a.page()), (CowAction::Copy { src_phys: 1, dst_phys: 2 }, 2));
        assert_eq!(p.cow_page(1, 1), Ok(CowAction::Unchanged(2)), "once is enough");
        assert_eq!((p.refcount(1), p.refcount(2), p.page_table_slice(1).unwrap()), (2, 1, &[0, 2][..]));
        assert_eq!((p.page_table_slice(0).unwrap(), p.prefix_pages(prefix).unwrap()), (&[0, 1][..], &[0, 1][..]));
        assert_eq!(p.cow_page(1, 2), Err(PagedPoolError::InvalidPosition { slot: 1, pos: 8, limit: 8 }));
        assert_eq!(p.cow_page(3, 0), Err(PagedPoolError::SlotOutOfRange { slot: 3, max_slots: 3 }));
        // Without a free page the table stays as it is.
        p.ensure_capacity_for_pos(2, 11).unwrap();
        assert_eq!((p.free_pages(), p.cow_page(0, 0)), (0, Err(PagedPoolError::OutOfPages { needed: 1, available: 0 })));
        assert_eq!((p.page_table_slice(0).unwrap(), p.refcount(0)), (&[0, 1][..], 3));
        p.check();
    }

    #[test]
    fn a_published_prefix_outlives_its_slot_and_goes_into_empty_slots() {
        let mut p = pool(4, 8, 3, 4, 2);
        p.prepare_append(0, 9).unwrap();
        p.append(0, 9).unwrap();
        assert_eq!(p.publish_prefix(0, 0), Err(PagedPoolError::InvalidPosition { slot: 0, pos: 0, limit: 9 }));
        assert_eq!(p.publish_prefix(0, 10), Err(PagedPoolError::InvalidPosition { slot: 0, pos: 10, limit: 9 }));
        let short = p.publish_prefix(0, 4).unwrap();
        let long = p.publish_prefix(0, 9).unwrap();
        assert_eq!(p.publish_prefix(0, 1), Err(PagedPoolError::OutOfPrefixes { max_prefixes: 2 }));
        assert_eq!((p.prefix_len(short), p.prefix_pages(short).unwrap(), p.prefix_pages(long).unwrap()), (Ok(4), &[0][..], &[0, 1, 2][..]));
        assert_eq!((p.prefix_exclusive_pages(long), p.stats().prefixes), (Ok(0), 2));
        // The slot goes; the pages stay for the prefixes.
        assert_eq!(p.release_slot(0), Ok(Trimmed { unmapped: 3, freed: 0 }));
        assert_eq!((p.free_pages(), p.prefix_exclusive_pages(long), p.prefix_exclusive_pages(short)), (5, Ok(2), Ok(0)));
        assert_eq!(p.share_prefix(long, 1), Ok(()));
        assert_eq!((p.slot_len(1), p.page_table_slice(1).unwrap()), (Ok(9), &[0, 1, 2][..]));
        assert_eq!(p.share_prefix(short, 1), Err(PagedPoolError::SlotNotEmpty { slot: 1 }));
        assert_eq!(p.fork_slot(1, 1, 1), Err(PagedPoolError::SlotNotEmpty { slot: 1 }));
        assert_eq!(p.fork_slot(1, 2, 10), Err(PagedPoolError::InvalidPosition { slot: 1, pos: 10, limit: 9 }));
        // A handle is good until it is given back, and not for the prefix that takes its place.
        assert_eq!(p.unpublish_prefix(long), Ok(Trimmed { unmapped: 3, freed: 0 }));
        assert_eq!(p.unpublish_prefix(long), Err(PagedPoolError::StalePrefix { index: long.index() }));
        let next = p.publish_prefix(1, 2).unwrap();
        assert_eq!((next.index(), p.prefix_len(long), p.prefix_len(next)), (long.index(), Err(PagedPoolError::StalePrefix { index: long.index() }), Ok(2)));
        assert_eq!(p.release_slot(1), Ok(Trimmed { unmapped: 3, freed: 2 }));
        assert_eq!((p.unpublish_prefix(short), p.unpublish_prefix(next)), (Ok(Trimmed { unmapped: 1, freed: 0 }), Ok(Trimmed { unmapped: 1, freed: 1 })));
        assert_eq!((p.free_pages(), p.stats().prefixes), (8, 0));
        p.check();
    }

    #[test]
    fn refused_drafts_give_back_the_pages_they_started() {
        let mut p = pool(8, 6, 2, 4, 1);
        p.prepare_append(0, 14).unwrap();
        p.append(0, 14).unwrap();
        let before = (p.slot_len(0), p.slot_pages(0), p.free_pages(), p.page_table_row(0).unwrap().to_vec(), (0..6).map(|i| p.refcount(i)).collect::<Vec<_>>());
        // A window of five rows: two in the slot's last page, three in a new one.
        assert_eq!(p.prepare_append(0, 5), Ok(Prepared { mapped: 2..3, cow: Some(CowAction::Unchanged(1)) }));
        p.append(0, 5).unwrap();
        assert_eq!((p.slot_len(0), p.slot_pages(0), p.free_pages()), (Ok(19), Ok(3), 3));
        // All drafts refused: one row stays.
        assert_eq!(p.rollback_slot_to(0, 15), Ok(Trimmed { unmapped: 1, freed: 1 }));
        assert_eq!(p.rollback_to_pos(0, 14), Ok(Trimmed::default()));
        let after = (p.slot_len(0), p.slot_pages(0), p.free_pages(), p.page_table_row(0).unwrap().to_vec(), (0..6).map(|i| p.refcount(i)).collect::<Vec<_>>());
        assert_eq!(before, after);
        assert_eq!(p.rollback_slot_to(0, 15), Err(PagedPoolError::InvalidPosition { slot: 0, pos: 15, limit: 14 }));
        // What was mapped ahead goes too; a boundary keeps the page before it and nothing after.
        p.ensure_capacity_for_pos(0, 31).unwrap();
        assert_eq!(p.rollback_slot_to(0, 8), Ok(Trimmed { unmapped: 3, freed: 3 }));
        assert_eq!((p.slot_pages(0), p.rollback_slot_to(0, 0)), (Ok(1), Ok(Trimmed { unmapped: 1, freed: 1 })));
        p.check();
    }

    #[test]
    fn a_rollback_into_a_shared_prefix_leaves_its_pages_to_the_others() {
        let mut p = pool(8, 6, 2, 4, 1);
        p.prepare_append(0, 20).unwrap();
        p.append(0, 20).unwrap();
        let prefix = p.publish_prefix(0, 20).unwrap();
        assert_eq!(p.rollback_slot_to(0, 9), Ok(Trimmed { unmapped: 1, freed: 0 }));
        assert_eq!((p.prefix_pages(prefix).unwrap(), p.page_table_slice(0).unwrap(), p.refcount(2)), (&[0, 1, 2][..], &[0, 1][..], 1));
        // The slot goes on another way: in a page of its own.
        assert_eq!(p.prepare_append(0, 3).unwrap().cow, Some(CowAction::Copy { src_phys: 1, dst_phys: 3 }));
        p.append(0, 3).unwrap();
        assert_eq!(p.prefix_pages(prefix).unwrap(), &[0, 1, 2][..]);
        p.check();
    }

    #[test]
    fn what_is_promised_to_a_slot_is_nobody_elses() {
        let mut p = pool(4, 6, 3, 6, 1);
        assert_eq!(p.reserve(0, 4), Ok(()));
        assert_eq!(p.reserve(1, 3), Err(PagedPoolError::OutOfPages { needed: 3, available: 2 }));
        assert_eq!((p.reserved_pages(), p.available_pages(), p.free_pages()), (4, 2, 6));
        // The others have two pages between them.
        assert_eq!(p.ensure_capacity_for_pos(1, 11), Err(PagedPoolError::OutOfPages { needed: 3, available: 2 }));
        assert_eq!(p.ensure_capacity_for_pos(1, 7), Ok(0..2));
        assert_eq!(p.alloc_page(2), Err(PagedPoolError::OutOfPages { needed: 1, available: 0 }));
        // The slot takes its own first, and is out of pages only when the pool is.
        assert_eq!(p.ensure_capacity_for_pos(0, 11), Ok(0..3));
        assert_eq!((p.slot_reserved(0), p.reserved_pages(), p.free_pages()), (Ok(1), 1, 1));
        assert_eq!(p.ensure_capacity_for_pos(0, 19), Err(PagedPoolError::OutOfPages { needed: 2, available: 1 }));
        // A copy for a write is a page like any other.
        p.append(1, 6).unwrap();
        p.fork_slot(1, 2, 6).unwrap();
        assert_eq!(p.cow_page(2, 1), Err(PagedPoolError::OutOfPages { needed: 1, available: 0 }));
        assert_eq!(p.unreserve(0), Ok(1));
        assert_eq!(p.cow_page(2, 1), Ok(CowAction::Copy { src_phys: 1, dst_phys: 5 }));
        // A slot that goes gives up what it had left.
        p.reserve(0, 0).unwrap();
        p.release_slot(1).unwrap();
        p.reserve(1, 1).unwrap();
        assert_eq!((p.release_slot(1), p.reserved_pages()), (Ok(Trimmed::default()), 0));
        p.check();
    }

    /// Everything a pool is.
    #[derive(Debug, Clone, PartialEq)]
    struct Snapshot {
        refcount: Vec<u32>,
        /// Sorted: which pages are free, not in which order they will be taken.
        free: Vec<u32>,
        tables: Vec<u32>,
        len: Vec<u64>,
        reserved: Vec<u32>,
        prefix_tables: Vec<u32>,
    }

    /// The pool against a model that knows nothing of pages: what every slot and every published prefix
    /// holds, position by position, and one value per row ever written, in a memory of
    /// `total_pages × page_tokens` cells that the test copies and writes as the pool says.
    struct Model {
        pool: PagedPool,
        cells: Vec<u64>,
        slots: Vec<Vec<u64>>,
        prefixes: Vec<(PrefixHandle, Vec<u64>)>,
        written: u64,
        rng: u64,
        footprint: [(usize, usize); 12],
        done: [u32; 12],
        refused: u32,
    }

    impl Model {
        fn new(c: PagedPoolConfig, seed: u64) -> Model {
            let pool = PagedPool::new(c).unwrap();
            let footprint = footprint(&pool);
            Model {
                cells: vec![0; (c.total_pages * c.page_tokens) as usize],
                slots: vec![vec![]; c.max_slots as usize],
                prefixes: vec![],
                written: 0,
                rng: seed,
                footprint,
                done: [0; 12],
                refused: 0,
                pool,
            }
        }

        fn next(&mut self, n: u64) -> u64 {
            self.rng = self.rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (self.rng >> 33) % n
        }

        fn page(&self, phys: u32) -> std::ops::Range<usize> {
            let pt = self.pool.page_tokens() as usize;
            phys as usize * pt..(phys as usize + 1) * pt
        }

        /// What the caller of `cow_page` owes: the bytes.
        fn copy(&mut self, action: Option<CowAction>) {
            if let Some(CowAction::Copy { src_phys, dst_phys }) = action {
                let (src, dst) = (self.page(src_phys), self.page(dst_phys));
                self.cells.copy_within(src, dst.start);
            }
        }

        /// An operation that fails leaves the pool as it was.
        fn state(&self) -> Snapshot {
            let p = &self.pool;
            let mut free = p.free[..p.free_len as usize].to_vec();
            free.sort_unstable();
            Snapshot {
                refcount: p.refcount.to_vec(),
                free,
                tables: p.tables.to_vec(),
                len: p.slot_len.to_vec(),
                reserved: p.slot_reserved.to_vec(),
                prefix_tables: p.prefix_tables.to_vec(),
            }
        }

        /// Writes `n` rows at the end of slot `s`, each with a value nobody has written before.
        fn write(&mut self, s: u32, n: u64) -> Result<(), PagedPoolError> {
            let prepared = quiet(|| self.pool.prepare_append(s, n))?;
            self.copy(prepared.cow);
            let len = self.pool.slot_len(s).unwrap();
            for pos in len..len + n {
                let at = quiet(|| self.pool.physical_location(s, pos)).unwrap();
                self.written += 1;
                self.cells[at.row(self.pool.page_shift()) as usize] = self.written;
                self.slots[s as usize].push(self.written);
            }
            quiet(|| self.pool.append(s, n))
        }

        fn step(&mut self) {
            let c = *self.pool.config();
            let (s, other) = (self.next(c.max_slots as u64) as u32, self.next(c.max_slots as u64) as u32);
            let len = self.slots[s as usize].len() as u64;
            let before = (self.state(), self.pool.stats());
            // Without a published prefix, or a mapped page, the operations on them are the last kind.
            let op = match self.next(12) as usize {
                7 | 8 if self.prefixes.is_empty() => 11,
                10 if self.pool.slot_pages(s) == Ok(0) => 11,
                op => op,
            };
            let outcome: Result<(), PagedPoolError> = match op {
                // Rows at the end, up to three pages of them.
                0 | 1 => {
                    let n = 1 + self.next(3 * c.page_tokens as u64);
                    self.write(s, n)
                }
                // A window: one row that stays, drafts of which some are refused.
                2 | 3 => {
                    let (drafts, accepted) = (self.next(8), self.next(8));
                    self.write(s, 1 + drafts).map(|()| {
                        let keep = len + 1 + accepted.min(drafts);
                        self.slots[s as usize].truncate(keep as usize);
                        let trimmed = quiet(|| self.pool.rollback_slot_to(s, keep)).unwrap();
                        let kept = keep.div_ceil(c.page_tokens as u64) as u32;
                        assert_eq!((self.pool.slot_len(s), self.pool.slot_pages(s)), (Ok(keep), Ok(kept)));
                        // What goes lies behind the row that stays: nobody else can have named it.
                        assert_eq!(trimmed.freed, trimmed.unmapped);
                    })
                }
                // Back to an earlier position, as an edit of a conversation does.
                4 => {
                    let keep = self.next(len + 1);
                    self.slots[s as usize].truncate(keep as usize);
                    quiet(|| self.pool.rollback_slot_to(s, keep)).map(|_| ())
                }
                // A fork of another slot's prefix into this one, which has to be empty.
                5 => {
                    let tokens = self.next(self.slots[other as usize].len() as u64 + 1);
                    if s == other {
                        let empty = len == 0 && self.pool.slot_pages(s) == Ok(0);
                        assert_eq!(quiet(|| self.pool.fork_slot(other, s, tokens)), if empty { Ok(()) } else { Err(PagedPoolError::SlotNotEmpty { slot: s }) });
                    } else {
                        quiet(|| self.pool.release_slot(s)).unwrap();
                        self.slots[s as usize] = self.slots[other as usize][..tokens as usize].to_vec();
                        quiet(|| self.pool.fork_slot(other, s, tokens)).unwrap();
                    }
                    Ok(())
                }
                6 if len == 0 => {
                    assert_eq!(quiet(|| self.pool.publish_prefix(s, 1)), Err(PagedPoolError::InvalidPosition { slot: s, pos: 1, limit: 0 }));
                    Ok(())
                }
                6 => {
                    let tokens = 1 + self.next(len);
                    quiet(|| self.pool.publish_prefix(s, tokens)).map(|handle| self.prefixes.push((handle, self.slots[s as usize][..tokens as usize].to_vec())))
                }
                // A published prefix into this slot.
                7 => {
                    let i = self.next(self.prefixes.len() as u64) as usize;
                    quiet(|| self.pool.release_slot(s)).unwrap();
                    self.slots[s as usize] = self.prefixes[i].1.clone();
                    let handle = self.prefixes[i].0;
                    quiet(|| self.pool.share_prefix(handle, s)).unwrap();
                    Ok(())
                }
                8 => {
                    let i = self.next(self.prefixes.len() as u64) as usize;
                    let (handle, _) = self.prefixes.swap_remove(i);
                    let exclusive = self.pool.prefix_exclusive_pages(handle).unwrap();
                    let trimmed = quiet(|| self.pool.unpublish_prefix(handle)).unwrap();
                    assert_eq!(trimmed.freed, exclusive);
                    assert_eq!(self.pool.prefix_len(handle), Err(PagedPoolError::StalePrefix { index: handle.index() }));
                    Ok(())
                }
                9 => {
                    self.slots[s as usize].clear();
                    quiet(|| self.pool.release_slot(s)).map(|_| ())
                }
                // A copy before a write that may never come, of any mapped page.
                10 => {
                    let page = self.next(self.pool.slot_pages(s).unwrap() as u64) as u32;
                    let shared = self.pool.is_shared(s, page).unwrap();
                    quiet(|| self.pool.cow_page(s, page)).map(|action| {
                        assert_eq!(matches!(action, CowAction::Copy { .. }), shared);
                        self.copy(Some(action));
                    })
                }
                // Pages ahead, promised or mapped.
                _ => {
                    let pages = self.next(4) as u32;
                    match self.next(3) {
                        0 => quiet(|| self.pool.reserve(s, pages)),
                        1 => quiet(|| self.pool.unreserve(s)).map(|_| ()),
                        _ => quiet(|| self.pool.ensure_capacity_for_pos(s, len + pages as u64 * c.page_tokens as u64)).map(|_| ()),
                    }
                }
            };
            match outcome {
                Ok(()) => self.done[op] += 1,
                Err(e) => {
                    let short = matches!(e, PagedPoolError::OutOfPages { .. } | PagedPoolError::CapacityExceeded { .. } | PagedPoolError::OutOfPrefixes { .. });
                    assert!(short, "{e:?}");
                    assert!(before == (self.state(), self.pool.stats()), "{e:?} changed the pool");
                    self.refused += 1;
                }
            }
        }

        /// Every slot and every published prefix reads, through its table, exactly what it wrote or was
        /// given: no write of anybody else has reached it.
        fn check(&self) {
            self.pool.check();
            assert_eq!(footprint(&self.pool), self.footprint, "a buffer of the pool moved or grew");
            let shift = self.pool.page_shift();
            for (s, want) in self.slots.iter().enumerate() {
                assert_eq!(self.pool.slot_len(s as u32), Ok(want.len() as u64));
                assert_eq!(self.pool.page_table_slice(s as u32).unwrap().len() as u32, self.pool.slot_pages(s as u32).unwrap());
                for (pos, &value) in want.iter().enumerate() {
                    let at = self.pool.physical_location(s as u32, pos as u64).unwrap();
                    assert_eq!(self.cells[at.row(shift) as usize], value, "slot {s} position {pos}");
                }
            }
            assert_eq!(self.pool.live_prefixes().len(), self.prefixes.len());
            for (handle, want) in &self.prefixes {
                assert_eq!(self.pool.prefix_len(*handle), Ok(want.len() as u64));
                let pages = self.pool.prefix_pages(*handle).unwrap();
                for (pos, &value) in want.iter().enumerate() {
                    let row = ((pages[pos >> shift] as usize) << shift) | (pos & self.pool.page_mask() as usize);
                    assert_eq!(self.cells[row], value, "prefix {} position {pos}", handle.index());
                }
            }
        }
    }

    #[test]
    fn any_order_of_appends_forks_copies_rollbacks_and_releases_keeps_every_page_and_every_row() {
        let steps: usize = std::env::var("SPARKPLUG_PAGED_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(30_000);
        // Pages of one row, pools that are always short, tables that are too short, a pool that is roomy.
        let (mut refused, mut full) = (0, 0);
        for (seed, c) in
            [(7, cfg(4, 24, 4, 8, 4)), (11, cfg(1, 16, 3, 16, 3)), (13, cfg(8, 64, 6, 6, 6)), (17, cfg(64, 12, 5, 4, 2)), (19, cfg(16, 40, 2, 32, 8))]
        {
            let mut m = Model::new(c, seed);
            for _ in 0..steps {
                m.step();
                m.check();
            }
            // Every kind of operation took place, with copies for writes among them.
            let stats = m.pool.stats();
            assert!(
                steps < 30_000 || (m.done.iter().all(|&n| n as usize > steps / 100) && stats.cow_copies as usize > steps / 100),
                "{c:?}: {:?}, {stats:?}",
                m.done
            );
            refused += m.refused as usize;
            full += (stats.peak_used_pages == c.total_pages) as usize;
            // When everybody has gone, every page is free and none is named.
            for s in 0..c.max_slots {
                m.pool.release_slot(s).unwrap();
            }
            for (handle, _) in std::mem::take(&mut m.prefixes) {
                m.pool.unpublish_prefix(handle).unwrap();
            }
            m.pool.check();
            assert_eq!((m.pool.free_pages(), m.pool.reserved_pages(), (0..c.total_pages).map(|i| m.pool.refcount(i)).max()), (c.total_pages, 0, Some(0)));
            let mut free = m.pool.free[..].to_vec();
            free.sort_unstable();
            assert_eq!(free, (0..c.total_pages).collect::<Vec<_>>());
        }
        // The pools were out of pages, of table entries and of handles often, and three of them were full.
        assert!(steps < 30_000 || (refused > steps / 10 && full >= 3), "{refused} refused, {full} full");
    }

    /// A window whose drafts are all refused leaves the pool as it found it, page for page, whatever the
    /// slot shares: after the one copy that gives it its last page to itself.
    #[test]
    fn a_refused_window_leaves_every_count_as_it_was() {
        let mut m = Model::new(cfg(8, 48, 4, 10, 4), 23);
        let mut windows = 0;
        for _ in 0..4_000 {
            m.step();
            let s = m.next(4) as u32;
            let len = m.pool.slot_len(s).unwrap();
            // The slot's own page to write into, nothing mapped ahead and nothing promised: a page that a
            // slot takes of those promised to it is not promised again when it gives the page back.
            m.pool.rollback_slot_to(s, len).unwrap();
            m.pool.unreserve(s).unwrap();
            if len % 8 != 0 {
                let Ok(action) = m.pool.cow_page(s, (len / 8) as u32) else { continue };
                m.copy(Some(action));
            }
            let before = m.state();
            let rows = 1 + m.next(8);
            if m.write(s, rows).is_ok() {
                m.slots[s as usize].truncate(len as usize);
                let trimmed = quiet(|| m.pool.rollback_slot_to(s, len)).unwrap();
                assert_eq!(trimmed.unmapped as u64, (len + rows).div_ceil(8) - len.div_ceil(8));
                assert_eq!(trimmed.freed, trimmed.unmapped);
                windows += 1;
            }
            assert_eq!(before, m.state());
            m.check();
        }
        assert!(windows > 1_000, "{windows}");
    }
}
