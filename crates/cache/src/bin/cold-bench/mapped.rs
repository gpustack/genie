//! The mapped read.
//!
//! The specification leaves the tier's read method open: a direct read into
//! a staging buffer, or a mapped read. This is the mapped one, and it lives
//! here rather than in the library because mapping a file needs `unsafe` and
//! the library forbids it.
//!
//! **Why it is behind a feature.** The library must not take a dependency
//! and must not map anything. `memmap2` is an optional dependency of the
//! `cache` package and the `cold-bench` feature is what turns it on; the
//! library never enables that feature and never names this module. A build
//! without the feature has no mapped reader at all, and the harness says so
//! in its report rather than measuring the direct method twice.
//!
//! **What it measures.** The mapping is made per read, so the cost the
//! report carries is the whole cost a production read would pay: the
//! `mmap` call, the page faults that bring the file in, and the copy out
//! of the mapping. That is the number a decision between the two methods
//! needs, and it is not the number a reader that keeps its mapping alive
//! would report.

use std::fs::File;
use std::io;
use std::path::Path;

use memmap2::Mmap;

use super::harness::PayloadReader;

/// The read method that maps the payload into this process's address space.
#[derive(Debug, Default, Clone, Copy)]
pub struct MappedReader;

impl PayloadReader for MappedReader {
    fn name(&self) -> &'static str {
        "mapped"
    }

    fn read_at(&mut self, path: &Path, offset: u64, length: u64) -> io::Result<Vec<u8>> {
        let file = File::open(path)?;
        // SAFETY: the mapping is read-only, and the file is not modified or
        // truncated while it lives. The tier wrote the payload before the
        // measurement began, and the harness only reads it afterwards.
        let map = unsafe { Mmap::map(&file)? };
        let start = usize::try_from(offset).unwrap_or(usize::MAX).min(map.len());
        let end = start
            .saturating_add(usize::try_from(length).unwrap_or(usize::MAX))
            .min(map.len());
        Ok(map[start..end].to_vec())
    }

    fn read_all(&mut self, path: &Path) -> io::Result<Vec<u8>> {
        let file = File::open(path)?;
        // SAFETY: the mapping is read-only, and the file is not modified or
        // truncated while it lives. The tier wrote the payload before the
        // measurement began, and the harness only reads it afterwards.
        let map = unsafe { Mmap::map(&file)? };
        Ok(map.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::MappedReader;
    use crate::harness::PayloadReader;

    /// A file with bytes the harness can find.
    fn fixture(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let mut path = std::env::temp_dir();
        path.push(format!("cache-mapped-{}-{name}", std::process::id()));
        std::fs::write(&path, bytes).expect("a file this test owns");
        path
    }

    #[test]
    fn the_mapped_reader_reads_the_bytes_the_file_holds() {
        let path = fixture("all", b"the payload bytes");
        let mut reader = MappedReader;
        let read = reader.read_all(&path).expect("the file reads");
        assert_eq!(read, b"the payload bytes");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn the_mapped_reader_reads_a_range_from_an_offset() {
        let path = fixture("range", b"0123456789");
        let mut reader = MappedReader;
        let read = reader.read_at(&path, 3, 4).expect("the file reads");
        assert_eq!(read, b"3456");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_range_past_the_end_of_the_file_reads_what_is_there() {
        let path = fixture("short", b"0123");
        let mut reader = MappedReader;
        let read = reader.read_at(&path, 2, 100).expect("the file reads");
        assert_eq!(read, b"23");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn the_mapped_reader_names_its_method() {
        assert_eq!(MappedReader.name(), "mapped");
    }
}
