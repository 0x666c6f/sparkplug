//! The KV rows of all slots in one pool of pages (ADR-017, stage 2): the bytes behind [`PagedPool`].
//!
//! [`PagedPool`] knows who names which page. Here are the pages, one array per KV layer and part, and the
//! page tables as the kernels read them. A slot's record names the arrays and its own table, and both stay
//! where they are for as long as the pool lives; what changes is what the table says.
//!
//! Behind the page tables of the slots come those of *published* conversations. Nobody leases them and no
//! kernel sees them: they name the pages of what a slot held before another conversation needed the slot.
use crate::arch::StateGeometry;
use crate::backend::{Backend, Buf, Dev, MemClass, SPK_KV_PAGE_SHIFT};
use crate::error::{BackendError, StateError};
use crate::ids::{Position, SlotId};

use super::arena::{Arena, Rows};
use super::paged::{CowAction, PagedPool, PagedPoolConfig, PagedPoolError, UNMAPPED};

/// Positions of a page.
pub(super) const PAGE: Position = 1 << SPK_KV_PAGE_SHIFT;

/// What a request takes over from a conversation the pool has: its first `at` positions.
#[derive(Clone, Copy)]
pub(super) struct Source {
    pub slot: SlotId,
    pub at: Position,
    /// The conversation ends there from now on, and what lies behind goes. Otherwise it stays as it is.
    pub in_place: bool,
}

pub(super) struct SharedKv {
    pub pages: PagedPool,
    /// The rows of every page: page `p` is positions `[p · 256, (p + 1) · 256)`.
    rows: Arena,
    /// `[slots][stride]`, what the kernels read, and what was last written there.
    tables: Buf,
    written: Box<[u32]>,
}

/// A refusal of the allocator, as the pool's callers know it.
pub(super) fn refused(e: PagedPoolError) -> StateError {
    match e {
        PagedPoolError::OutOfPages { needed, available } => StateError::NoPages { needed, available },
        e => StateError::Exhausted(format!("KV pool: {e}")),
    }
}

impl SharedKv {
    /// `positions` positions, rounded up to whole pages, for `slots` slots of up to `capacity` positions and
    /// `published` conversations besides.
    pub fn new(geom: &StateGeometry, positions: u64, capacity: u64, slots: u32, published: u32, backend: &mut dyn Backend) -> Result<SharedKv, StateError> {
        let cfg = PagedPoolConfig::for_context(PAGE as u32, positions, slots + published, capacity, 0);
        let pages = PagedPool::new(cfg).map_err(refused)?;
        let rows = Arena::fixed(geom, pages.total_pages() as u64 * PAGE, backend)?;
        let entries = slots as usize * pages.table_stride() as usize;
        let tables = backend.alloc(entries as u64 * 4, MemClass::Control)?;
        backend.write(tables.dev, &vec![0xFF; entries * 4])?;
        Ok(SharedKv { pages, rows, tables, written: vec![UNMAPPED; entries].into_boxed_slice() })
    }

    /// Pages that hold `positions` positions.
    pub fn pages_of(positions: Position) -> u32 {
        positions.div_ceil(PAGE).min(u32::MAX as u64) as u32
    }

    /// The rows of a slot or of a published conversation, by position.
    pub fn rows(&self, slot: SlotId) -> Rows<'_> {
        Rows::paged(&self.rows, self.named(slot))
    }

    pub fn arena(&self) -> &Arena {
        &self.rows
    }

    /// Bytes of one page in all layers.
    pub fn page_bytes(&self) -> u64 {
        PAGE * self.rows.position_bytes()
    }

    /// The page table of a slot as a kernel finds it.
    pub fn table(&self, slot: SlotId) -> Dev {
        self.tables.dev + slot as u64 * self.pages.table_stride() as u64 * 4
    }

    fn named(&self, slot: SlotId) -> &[u32] {
        self.pages.page_table_slice(slot).unwrap_or_default()
    }

    /// How many of the tables that name each page would not any more, if the conversations of `idle` were given
    /// up, and of a `source` that is used in place what lies behind.
    pub fn going(&self, source: Option<Source>, idle: &[SlotId]) -> Vec<u32> {
        let mut going = vec![0; self.pages.total_pages() as usize];
        let behind = source.filter(|s| s.in_place).map_or(&[][..], |s| self.named(s.slot).get(Self::pages_of(s.at) as usize..).unwrap_or_default());
        for &page in idle.iter().flat_map(|&slot| self.named(slot)).chain(behind) {
            going[page as usize] += 1;
        }
        going
    }

    /// The pages that are missing for a slot that is to have `pages` and takes over `source`, if all that is
    /// `going` goes ([`Self::going`]).
    pub fn lacking(&self, pages: u32, source: Option<Source>, going: &[u32]) -> u32 {
        let freed = going.iter().zip(0..).filter(|&(&n, page)| n > 0 && n == self.pages.refcount(page)).count() as u32;
        let end = self.end(source).is_some_and(|page| self.pages.refcount(page) == going[page as usize] + 1);
        let kept = source.map_or(0, |s| (s.at / PAGE) as u32) + end as u32;
        pages.saturating_sub(kept).saturating_sub(self.pages.available_pages() + freed)
    }

    /// The page in the middle of which a `source` that is used in place ends. The slot keeps it if it comes to be
    /// alone in naming it, and has to copy it otherwise.
    fn end(&self, source: Option<Source>) -> Option<u32> {
        source.filter(|s| s.in_place && s.at % PAGE != 0).and_then(|s| self.named(s.slot).get((s.at / PAGE) as usize).copied())
    }

    /// Whether giving up a conversation frees a page, or saves `source` the copy of one: together with the others
    /// that may go, and by itself.
    pub fn frees(&self, slot: SlotId, source: Option<Source>, going: &[u32]) -> (bool, bool) {
        let end = self.end(source);
        // The names that have to go before a page is free, or the source's alone.
        let names = |page: u32| self.pages.refcount(page) - (end == Some(page)) as u32;
        let any = |f: &dyn Fn(u32) -> bool| self.named(slot).iter().any(|&page| f(page));
        (any(&|page| going[page as usize] == names(page)), any(&|page| names(page) == 1))
    }

    /// Makes the page the slot's end lies in one it alone names, and copies there what it has of it: the slot
    /// writes behind its end from now on.
    pub fn own_end(&mut self, slot: SlotId, backend: &mut dyn Backend) -> Result<(), StateError> {
        let len = self.pages.slot_len(slot).map_err(refused)?;
        if len % PAGE == 0 {
            return Ok(());
        }
        let cow = self.pages.cow_page(slot, (len / PAGE) as u32).map_err(refused)?;
        self.copy_page(cow, len % PAGE, backend)
    }

    /// Copies the first `positions` positions of a page the allocator has replaced.
    pub fn copy_page(&self, cow: CowAction, positions: u64, backend: &mut dyn Backend) -> Result<(), StateError> {
        if let CowAction::Copy { src_phys, dst_phys } = cow {
            self.rows.copy(dst_phys as u64 * PAGE, &self.rows, src_phys as u64 * PAGE, positions, backend)?;
        }
        Ok(())
    }

    /// Tells the kernels what a slot's table says now: the entries that changed since the last time.
    pub fn publish_table(&mut self, slot: SlotId, backend: &mut dyn Backend) -> Result<(), BackendError> {
        backend.pages_named(self.rows.layers.as_flattened(), self.pages.refcounts());
        let (stride, table) = (self.pages.table_stride() as usize, self.table(slot));
        let at = slot as usize * stride;
        let (Ok(row), Some(written)) = (self.pages.page_table_row(slot), self.written.get_mut(at..at + stride)) else { return Ok(()) };
        let differs = |i: &usize| row[*i] != written[*i];
        let (Some(first), Some(last)) = ((0..stride).find(differs), (0..stride).rfind(differs)) else { return Ok(()) };
        let bytes: Vec<u8> = row[first..=last].iter().flat_map(|e| e.to_le_bytes()).collect();
        backend.write(table + first as u64 * 4, &bytes)?;
        written[first..=last].copy_from_slice(&row[first..=last]);
        Ok(())
    }
}
