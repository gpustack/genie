//! Page identity and payload.
//!
//! The cache never fills a page and never copies one. It owns the **identity**,
//! the **ownership** and the **accounting**; the bytes belong to the caller that
//! produced them, and the device layer later maps a [`PageId`] onto a resident
//! buffer.
//!
//! Sharing is the point. A split of one segment into two hands the same
//! [`PageRef`] to both halves, so a page is one allocation no matter how many
//! nodes name it.

use std::any::Any;
use std::fmt;
use std::sync::Arc;

/// A key-value page's identity.
///
/// Distinct pages have distinct identities. The identity survives a split,
/// because the payload does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PageId(u64);

impl PageId {
    /// The page numbered `index`.
    pub const fn new(index: u64) -> Self {
        Self(index)
    }

    /// This page's number.
    pub const fn index(self) -> u64 {
        self.0
    }
}

impl fmt::Display for PageId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "page {}", self.0)
    }
}

/// Abstract read-only byte backing for a cached KV page.
///
/// The cache crate remains `#![forbid(unsafe_code)]` and device-agnostic:
/// synthetic/CPU callers store a `Vec<u8>`, while the Metal runtime wraps a
/// zero-copy `PhysicalPage` handle from `KvPagePool` so radix-tree hits share
/// the exact same GPU memory without copying bytes and dropping an evicted
/// page automatically returns its physical slot to the pool's free list.
pub trait PageBacking: fmt::Debug + Send + Sync {
    /// Byte length of this page.
    fn len(&self) -> usize;

    /// Whether the backing holds zero bytes.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrowed view of the page's bytes (used directly by Cold Tier SSD writes).
    fn as_bytes(&self) -> &[u8];

    /// Physical GPU page slot index when backed by a device page pool, or
    /// `None` for host-only byte payloads.
    fn slot_id(&self) -> Option<u32> {
        None
    }

    /// Type-erased reference for safe downcasting by the owning runtime.
    fn as_any(&self) -> &dyn Any;
}

#[derive(Debug)]
enum Payload {
    Bytes(Vec<u8>),
    Backing(Arc<dyn PageBacking>),
}

/// One key-value page: an identity and the bytes behind it.
///
/// The payload is shared, never duplicated. Two handles onto one page are two
/// [`Arc`] references to **one** `Page`, so a split cannot have copied it.
#[derive(Debug)]
pub struct Page {
    id: PageId,
    payload: Payload,
}

impl Page {
    /// A page of `payload` bytes, identified by `index`.
    ///
    /// This is the caller's constructor, reached directly: the cache takes the
    /// finished handle rather than filling one itself.
    pub fn new(index: u64, payload: impl Into<Vec<u8>>) -> PageRef {
        Arc::new(Self {
            id: PageId::new(index),
            payload: Payload::Bytes(payload.into()),
        })
    }

    /// A page backed by a zero-copy external storage handle (e.g. a Metal
    /// `PhysicalPage` from `KvPagePool`).
    pub fn from_backing(index: u64, backing: Arc<dyn PageBacking>) -> PageRef {
        Arc::new(Self {
            id: PageId::new(index),
            payload: Payload::Backing(backing),
        })
    }

    /// This page's identity.
    pub fn id(&self) -> PageId {
        self.id
    }

    /// Physical GPU slot index when this page is backed by a device page pool.
    pub fn slot_id(&self) -> Option<u32> {
        match &self.payload {
            Payload::Bytes(_) => None,
            Payload::Backing(backing) => backing.slot_id(),
        }
    }

    /// Underlying external storage backing, when this page was created with
    /// [`Page::from_backing`].
    pub fn backing(&self) -> Option<&dyn PageBacking> {
        match &self.payload {
            Payload::Bytes(_) => None,
            Payload::Backing(backing) => Some(backing.as_ref()),
        }
    }

    /// How many bytes this page holds. This is the number the cache budgets.
    pub fn bytes(&self) -> usize {
        match &self.payload {
            Payload::Bytes(bytes) => bytes.len(),
            Payload::Backing(backing) => backing.len(),
        }
    }

    /// A borrowed view of the bytes behind this page.
    ///
    /// Borrowed rather than copied on purpose: persisting a point writes these
    /// bytes straight to a file, so a copy here would be a second payload the
    /// cache never budgeted for.
    pub fn as_bytes(&self) -> &[u8] {
        match &self.payload {
            Payload::Bytes(bytes) => bytes,
            Payload::Backing(backing) => backing.as_bytes(),
        }
    }
}

/// A shared handle onto one page. Cloning it shares the page; it never copies
/// the payload.
pub type PageRef = Arc<Page>;

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{Page, PageId};

    #[test]
    fn a_page_carries_its_identity_and_its_byte_length() {
        let page = Page::new(7, vec![0u8; 64]);
        assert_eq!(page.id(), PageId::new(7));
        assert_eq!(page.bytes(), 64);
        assert_eq!(page.id().index(), 7);
    }

    #[test]
    fn two_handles_onto_one_page_share_one_payload_allocation() {
        // This is the contract a split rests on. If a clone of the handle
        // produced a second allocation, the strong count would stay at one and
        // the two halves of a split would each own a copy.
        let first = Page::new(3, vec![9u8; 128]);
        let second = Arc::clone(&first);

        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(Arc::strong_count(&first), 2);
        assert_eq!(second.bytes(), 128);
        assert_eq!(first.id(), second.id());
    }

    #[test]
    fn two_pages_with_the_same_bytes_are_still_two_pages() {
        // Sharing is by handle, never by content. Equal payloads must not merge
        // into one allocation, or a split could hand a caller back the wrong
        // page.
        let first = Page::new(1, vec![5u8; 32]);
        let second = Page::new(2, vec![5u8; 32]);

        assert!(!Arc::ptr_eq(&first, &second));
        assert_eq!(first.bytes(), second.bytes());
        assert_ne!(first.id(), second.id());
    }

    #[test]
    fn a_page_of_no_bytes_is_still_a_page() {
        let page = Page::new(0, Vec::new());
        assert_eq!(page.bytes(), 0);
        assert_eq!(page.id(), PageId::new(0));
    }

    #[test]
    fn a_page_id_prints_as_a_page() {
        assert_eq!(PageId::new(12).to_string(), "page 12");
    }

    #[test]
    fn page_ids_order_by_index() {
        // Collection walks page identities in order, so the order has to be
        // the numeric one rather than an accident of declaration.
        assert!(PageId::new(3) < PageId::new(4));
        assert_eq!(PageId::new(3), PageId::new(3));
    }
}
