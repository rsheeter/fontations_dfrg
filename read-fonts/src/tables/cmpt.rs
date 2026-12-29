//! Experimental `CMPT` (zero-copy character map) table.
//!
//! Supports both ICU4X `CodePointTrie` layouts (`Fast`/`Small`, `u16`/`u32`)
//! and a non-trie Directory-Indexed Range Table (`IndexedRange`) so runtime
//! benchmarks can compare trie and non-trie `mmap`-able structures directly.

use crate::{FontData, FontRead, ReadArgs, ReadError, TopLevelTable};
use icu_collections::codepointtrie::{CodePointTrie, CodePointTrieHeader, TrieType};
use types::{GlyphId, Tag};
use yoke::Yokeable;
use zerovec::ZeroVec;

/// Table version supported by this reader.
pub const CMPT_VERSION: u16 = 1;

/// Flag for `IndexedRange` indicating 32-bit `bmp_dir` entries instead of 16-bit.
pub const INDEXED_RANGE_FLAG_U32_DIR: u8 = 1;

/// Format discriminator byte stored at offset 2 of the `CMPT` header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CmptFormat {
    /// ICU `CodePointTrie` with `TrieType::Fast` and `u16` glyph IDs.
    FastU16 = 1,
    /// ICU `CodePointTrie` with `TrieType::Fast` and `u32` glyph IDs.
    FastU32 = 2,
    /// ICU `CodePointTrie` with `TrieType::Small` and `u16` glyph IDs.
    SmallU16 = 3,
    /// ICU `CodePointTrie` with `TrieType::Small` and `u32` glyph IDs.
    SmallU32 = 4,
    /// Directory-indexed sorted range table (256-bucket BMP directory + 16-plane supplementary directory).
    IndexedRange = 5,
    /// Fixed 128-entry LE u16 ASCII array (`U+0000..=U+007F`) + `CodePointTrie::Fast` (`u16`) for `cp >= 128`.
    Flat128FastU16 = 6,
    /// Fixed 256-entry LE u16 BMP page-0 array (`U+0000..=U+00FF`) + `IndexedRange` for `cp >= 256`.
    Flat256IndexedRange = 7,
}

impl CmptFormat {
    /// Parses the on-disk format discriminator byte.
    pub const fn from_u8(val: u8) -> Option<Self> {
        match val {
            1 => Some(Self::FastU16),
            2 => Some(Self::FastU32),
            3 => Some(Self::SmallU16),
            4 => Some(Self::SmallU32),
            5 => Some(Self::IndexedRange),
            6 => Some(Self::Flat128FastU16),
            7 => Some(Self::Flat256IndexedRange),
            _ => None,
        }
    }
}

/// Validated zero-copy `CMPT` table.
#[derive(Clone, Debug, Yokeable)]
pub struct Cmpt<'a> {
    /// Optional direct-indexed LE `u16` prefix (`256` B for `Flat128FastU16`,
    /// `512` B for `Flat256IndexedRange`, empty otherwise), checked before enum dispatch.
    flat_prefix: &'a [u8],
    inner: CmptInner<'a>,
}

#[derive(Clone, Debug, Yokeable)]
enum CmptInner<'a> {
    FastU16(CodePointTrie<'a, u16>),
    FastU32(CodePointTrie<'a, u32>),
    SmallU16(CodePointTrie<'a, u16>),
    SmallU32(CodePointTrie<'a, u32>),
    IndexedRange(IndexedRangeTable<'a>),
    Flat128FastU16(Flat128FastU16Table<'a>),
    Flat256IndexedRange(Flat256IndexedRangeTable<'a>),
}

/// Zero-copy flat 128-entry ASCII `u16` prefix (`U+0000..=U+007F`) + `CodePointTrie::Fast` (`u16`).
#[derive(Clone, Debug, Yokeable)]
pub struct Flat128FastU16Table<'a> {
    flat_ascii: &'a [u8; 256],
    trie: CodePointTrie<'a, u16>,
}

/// Zero-copy flat 256-entry BMP page-0 `u16` prefix (`U+0000..=U+00FF`) + Directory-Indexed Range Table (`cp >= 256`).
#[derive(Clone, Copy, Debug, Yokeable)]
pub struct Flat256IndexedRangeTable<'a> {
    flat_page0: &'a [u8; 512],
    bmp_dir_bytes: &'a [u8],
    plane_dir_bytes: &'a [u8],
    runs_bytes: &'a [u8],
    num_runs: u32,
    dir_is_u32: bool,
}

/// Zero-copy Directory-Indexed Range Table.
#[derive(Clone, Copy, Debug, Yokeable)]
pub struct IndexedRangeTable<'a> {
    bmp_dir_bytes: &'a [u8],
    plane_dir_bytes: &'a [u8],
    runs_bytes: &'a [u8],
    num_runs: u32,
    dir_is_u32: bool,
}

impl TopLevelTable for Cmpt<'_> {
    const TAG: Tag = Tag::new(b"CMPT");
}

impl ReadArgs for Cmpt<'_> {
    type Args = ();
}

impl<'a> FontRead<'a> for Cmpt<'a> {
    fn read_with_args(data: FontData<'a>, _args: ()) -> Result<Self, ReadError> {
        Self::read(data)
    }

    fn read(data: FontData<'a>) -> Result<Self, ReadError> {
        let bytes = data.as_bytes();
        if bytes.len() < 16 {
            return Err(ReadError::OutOfBounds);
        }
        let version = read_u16_le(bytes, 0)?;
        if version != CMPT_VERSION {
            return Err(ReadError::InvalidFormat(i64::from(version)));
        }
        let format_byte = bytes[2];
        let flags = bytes[3];
        let format = CmptFormat::from_u8(format_byte)
            .ok_or(ReadError::InvalidFormat(i64::from(format_byte)))?;

        let inner = match format {
            CmptFormat::FastU16
            | CmptFormat::FastU32
            | CmptFormat::SmallU16
            | CmptFormat::SmallU32 => {
                if flags != 0 {
                    return Err(ReadError::MalformedData("CMPT trie flags must be 0"));
                }
                parse_trie(bytes, format)?
            }
            CmptFormat::IndexedRange => {
                CmptInner::IndexedRange(IndexedRangeTable::parse(bytes, flags)?)
            }
            CmptFormat::Flat128FastU16 => {
                if flags != 0 {
                    return Err(ReadError::MalformedData(
                        "CMPT Flat128FastU16 flags must be 0",
                    ));
                }
                CmptInner::Flat128FastU16(Flat128FastU16Table::parse(bytes)?)
            }
            CmptFormat::Flat256IndexedRange => {
                CmptInner::Flat256IndexedRange(Flat256IndexedRangeTable::parse(bytes, flags)?)
            }
        };

        let flat_prefix: &'a [u8] = match &inner {
            CmptInner::Flat128FastU16(t) => &t.flat_ascii[..],
            CmptInner::Flat256IndexedRange(t) => &t.flat_page0[..],
            _ => &[],
        };

        Ok(Self { flat_prefix, inner })
    }
}

impl<'a> Cmpt<'a> {
    /// Returns the format variant of this `CMPT` table.
    #[inline]
    pub fn format(&self) -> CmptFormat {
        match &self.inner {
            CmptInner::FastU16(_) => CmptFormat::FastU16,
            CmptInner::FastU32(_) => CmptFormat::FastU32,
            CmptInner::SmallU16(_) => CmptFormat::SmallU16,
            CmptInner::SmallU32(_) => CmptFormat::SmallU32,
            CmptInner::IndexedRange(_) => CmptFormat::IndexedRange,
            CmptInner::Flat128FastU16(_) => CmptFormat::Flat128FastU16,
            CmptInner::Flat256IndexedRange(_) => CmptFormat::Flat256IndexedRange,
        }
    }

    /// Returns the direct-indexed little-endian `u16` prefix slice (`256` B for
    /// `Flat128FastU16`, `512` B for `Flat256IndexedRange`, empty otherwise).
    #[inline]
    pub fn flat_prefix(&self) -> &'a [u8] {
        self.flat_prefix
    }

    /// Maps a Unicode codepoint to its nominal glyph ID.
    ///
    /// Glyph ID 0 (`NOTDEF`) is treated as unmapped (`None`).
    #[inline(always)]
    pub fn map_codepoint(&self, codepoint: u32) -> Option<GlyphId> {
        let off = (codepoint as usize).wrapping_mul(2);
        if let Some(pair) = self.flat_prefix.get(off..off + 2) {
            let gid = u32::from(u16::from_le_bytes([pair[0], pair[1]]));
            return (gid != 0).then(|| GlyphId::new(gid));
        }
        self.map_codepoint_inner(codepoint)
    }

    #[inline]
    fn map_codepoint_inner(&self, codepoint: u32) -> Option<GlyphId> {
        let gid = match &self.inner {
            CmptInner::FastU16(trie) | CmptInner::SmallU16(trie) => u32::from(trie.get32(codepoint)),
            CmptInner::FastU32(trie) | CmptInner::SmallU32(trie) => trie.get32(codepoint),
            CmptInner::IndexedRange(table) => return table.map_codepoint(codepoint),
            CmptInner::Flat128FastU16(table) => u32::from(table.trie.get32(codepoint)),
            CmptInner::Flat256IndexedRange(table) => {
                return table.map_codepoint_non_page0(codepoint)
            }
        };
        (gid != 0).then(|| GlyphId::new(gid))
    }

    /// Maps a batch of codepoints, writing each result to its output slot and
    /// returning the number of initial consecutive mapped codepoints.
    #[inline]
    pub fn map_batched<'o>(
        &self,
        codepoints: impl Iterator<Item = (u32, &'o mut GlyphId)>,
    ) -> usize {
        let mut done = 0;
        match &self.inner {
            CmptInner::FastU16(trie) | CmptInner::SmallU16(trie) => {
                for (cp, out) in codepoints {
                    let gid = u32::from(trie.get32(cp));
                    if gid == 0 {
                        break;
                    }
                    *out = GlyphId::new(gid);
                    done += 1;
                }
            }
            CmptInner::FastU32(trie) | CmptInner::SmallU32(trie) => {
                for (cp, out) in codepoints {
                    let gid = trie.get32(cp);
                    if gid == 0 {
                        break;
                    }
                    *out = GlyphId::new(gid);
                    done += 1;
                }
            }
            CmptInner::IndexedRange(table) => {
                for (cp, out) in codepoints {
                    match table.map_codepoint(cp) {
                        Some(gid) => {
                            *out = gid;
                            done += 1;
                        }
                        None => break,
                    }
                }
            }
            CmptInner::Flat128FastU16(table) => {
                for (cp, out) in codepoints {
                    let gid = u32::from(table.get_u16(cp));
                    if gid == 0 {
                        break;
                    }
                    *out = GlyphId::new(gid);
                    done += 1;
                }
            }
            CmptInner::Flat256IndexedRange(table) => {
                for (cp, out) in codepoints {
                    match table.map_codepoint(cp) {
                        Some(gid) => {
                            *out = gid;
                            done += 1;
                        }
                        None => break,
                    }
                }
            }
        }
        done
    }
}

fn parse_trie<'a>(bytes: &'a [u8], format: CmptFormat) -> Result<CmptInner<'a>, ReadError> {
    if bytes.len() < 28 {
        return Err(ReadError::OutOfBounds);
    }
    let high_start = read_u32_le(bytes, 4)?;
    let shifted12_high_start = read_u16_le(bytes, 8)?;
    let index3_null_offset = read_u16_le(bytes, 10)?;
    let data_null_offset = read_u32_le(bytes, 12)?;
    let null_value = read_u32_le(bytes, 16)?;
    if null_value != 0 {
        return Err(ReadError::MalformedData(
            "CMPT trie null_value must be 0 (NOTDEF)",
        ));
    }
    let index_len = read_u32_le(bytes, 20)? as usize;
    let data_len = read_u32_le(bytes, 24)? as usize;

    let index_bytes_len = index_len
        .checked_mul(2)
        .ok_or(ReadError::MalformedData("CMPT index_len overflow"))?;
    let index_end = 28usize
        .checked_add(index_bytes_len)
        .ok_or(ReadError::OutOfBounds)?;
    let data_offset = (index_end + 3) & !3;

    let elem_size = match format {
        CmptFormat::FastU16 | CmptFormat::SmallU16 => 2usize,
        CmptFormat::FastU32 | CmptFormat::SmallU32 => 4usize,
        CmptFormat::IndexedRange
        | CmptFormat::Flat128FastU16
        | CmptFormat::Flat256IndexedRange => unreachable!(),
    };
    let data_bytes_len = data_len
        .checked_mul(elem_size)
        .ok_or(ReadError::MalformedData("CMPT data_len overflow"))?;
    let total_len = data_offset
        .checked_add(data_bytes_len)
        .ok_or(ReadError::OutOfBounds)?;
    if bytes.len() != total_len {
        return Err(ReadError::MalformedData("CMPT trie byte length mismatch"));
    }

    let index_slice = &bytes[28..index_end];
    let data_slice = &bytes[data_offset..total_len];

    let index = ZeroVec::<u16>::parse_bytes(index_slice)
        .map_err(|_| ReadError::MalformedData("CMPT invalid index ZeroVec"))?;

    let trie_type = match format {
        CmptFormat::FastU16 | CmptFormat::FastU32 => TrieType::Fast,
        CmptFormat::SmallU16 | CmptFormat::SmallU32 => TrieType::Small,
        CmptFormat::IndexedRange
        | CmptFormat::Flat128FastU16
        | CmptFormat::Flat256IndexedRange => unreachable!(),
    };

    let header = CodePointTrieHeader {
        high_start,
        shifted12_high_start,
        index3_null_offset,
        data_null_offset,
        null_value,
        trie_type,
    };

    match format {
        CmptFormat::FastU16 => {
            let data = ZeroVec::<u16>::parse_bytes(data_slice)
                .map_err(|_| ReadError::MalformedData("CMPT invalid u16 data ZeroVec"))?;
            let trie = CodePointTrie::try_new(header, index, data)
                .map_err(|_| ReadError::MalformedData("CMPT CodePointTrie::try_new failed"))?;
            Ok(CmptInner::FastU16(trie))
        }
        CmptFormat::FastU32 => {
            let data = ZeroVec::<u32>::parse_bytes(data_slice)
                .map_err(|_| ReadError::MalformedData("CMPT invalid u32 data ZeroVec"))?;
            let trie = CodePointTrie::try_new(header, index, data)
                .map_err(|_| ReadError::MalformedData("CMPT CodePointTrie::try_new failed"))?;
            Ok(CmptInner::FastU32(trie))
        }
        CmptFormat::SmallU16 => {
            let data = ZeroVec::<u16>::parse_bytes(data_slice)
                .map_err(|_| ReadError::MalformedData("CMPT invalid u16 data ZeroVec"))?;
            let trie = CodePointTrie::try_new(header, index, data)
                .map_err(|_| ReadError::MalformedData("CMPT CodePointTrie::try_new failed"))?;
            Ok(CmptInner::SmallU16(trie))
        }
        CmptFormat::SmallU32 => {
            let data = ZeroVec::<u32>::parse_bytes(data_slice)
                .map_err(|_| ReadError::MalformedData("CMPT invalid u32 data ZeroVec"))?;
            let trie = CodePointTrie::try_new(header, index, data)
                .map_err(|_| ReadError::MalformedData("CMPT CodePointTrie::try_new failed"))?;
            Ok(CmptInner::SmallU32(trie))
        }
        CmptFormat::IndexedRange
        | CmptFormat::Flat128FastU16
        | CmptFormat::Flat256IndexedRange => unreachable!(),
    }
}

impl<'a> Flat128FastU16Table<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self, ReadError> {
        // Header (4 B) + flat_ascii (256 B) + trie header (24 B) = 284 B minimum.
        if bytes.len() < 284 {
            return Err(ReadError::OutOfBounds);
        }
        // O(1) validation of the 128-entry LE u16 ASCII prefix: slice length check only.
        let flat_ascii: &'a [u8; 256] = bytes[4..260]
            .try_into()
            .map_err(|_| ReadError::OutOfBounds)?;

        let high_start = read_u32_le(bytes, 260)?;
        let shifted12_high_start = read_u16_le(bytes, 264)?;
        let index3_null_offset = read_u16_le(bytes, 266)?;
        let data_null_offset = read_u32_le(bytes, 268)?;
        let null_value = read_u32_le(bytes, 272)?;
        if null_value != 0 {
            return Err(ReadError::MalformedData(
                "CMPT Flat128FastU16 trie null_value must be 0 (NOTDEF)",
            ));
        }
        let index_len = read_u32_le(bytes, 276)? as usize;
        let data_len = read_u32_le(bytes, 280)? as usize;

        let index_bytes_len = index_len
            .checked_mul(2)
            .ok_or(ReadError::MalformedData("CMPT index_len overflow"))?;
        let index_end = 284usize
            .checked_add(index_bytes_len)
            .ok_or(ReadError::OutOfBounds)?;
        let data_offset = (index_end + 3) & !3;

        let data_bytes_len = data_len
            .checked_mul(2)
            .ok_or(ReadError::MalformedData("CMPT data_len overflow"))?;
        let total_len = data_offset
            .checked_add(data_bytes_len)
            .ok_or(ReadError::OutOfBounds)?;
        if bytes.len() != total_len {
            return Err(ReadError::MalformedData(
                "CMPT Flat128FastU16 byte length mismatch",
            ));
        }

        let index = ZeroVec::<u16>::parse_bytes(&bytes[284..index_end])
            .map_err(|_| ReadError::MalformedData("CMPT invalid index ZeroVec"))?;
        let data = ZeroVec::<u16>::parse_bytes(&bytes[data_offset..total_len])
            .map_err(|_| ReadError::MalformedData("CMPT invalid u16 data ZeroVec"))?;
        let header = CodePointTrieHeader {
            high_start,
            shifted12_high_start,
            index3_null_offset,
            data_null_offset,
            null_value,
            trie_type: TrieType::Fast,
        };
        let trie = CodePointTrie::try_new(header, index, data)
            .map_err(|_| ReadError::MalformedData("CMPT CodePointTrie::try_new failed"))?;
        Ok(Self { flat_ascii, trie })
    }

    #[inline(always)]
    pub fn get_u16(&self, codepoint: u32) -> u16 {
        if codepoint < 128 {
            let off = (codepoint as usize) * 2;
            u16::from_le_bytes([self.flat_ascii[off], self.flat_ascii[off + 1]])
        } else {
            self.trie.get32(codepoint)
        }
    }
}

impl<'a> Flat256IndexedRangeTable<'a> {
    fn parse(bytes: &'a [u8], flags: u8) -> Result<Self, ReadError> {
        if flags & !INDEXED_RANGE_FLAG_U32_DIR != 0 {
            return Err(ReadError::MalformedData(
                "CMPT Flat256IndexedRange unknown flags",
            ));
        }
        let dir_is_u32 = (flags & INDEXED_RANGE_FLAG_U32_DIR) != 0;
        let num_runs = read_u32_le(bytes, 4)?;
        let reserved0 = read_u32_le(bytes, 8)?;
        let reserved1 = read_u32_le(bytes, 12)?;
        if reserved0 != 0 || reserved1 != 0 {
            return Err(ReadError::MalformedData(
                "CMPT Flat256IndexedRange reserved fields must be 0",
            ));
        }

        // 16 B header + 512 B flat_page0 = 528 B (4-byte aligned).
        let flat_end = 16usize + 512;
        // BMP directory covers pages 1..=255 (255 pages -> 256 entries).
        // 256 * 2 = 512 B (4-byte aligned) or 256 * 4 = 1024 B (4-byte aligned).
        let bmp_dir_bytes_len = if dir_is_u32 { 256 * 4 } else { 256 * 2 };
        let bmp_dir_end = flat_end + bmp_dir_bytes_len;
        let plane_dir_start = bmp_dir_end;
        let plane_dir_end = plane_dir_start + 17 * 4;
        let runs_bytes_len = (num_runs as usize)
            .checked_mul(12)
            .ok_or(ReadError::MalformedData("CMPT num_runs overflow"))?;
        let total_len = plane_dir_end
            .checked_add(runs_bytes_len)
            .ok_or(ReadError::OutOfBounds)?;
        if bytes.len() != total_len {
            return Err(ReadError::MalformedData(
                "CMPT Flat256IndexedRange byte length mismatch",
            ));
        }

        // O(1) validation of the 256-entry LE u16 page-0 prefix: slice length check only.
        let flat_page0: &'a [u8; 512] = bytes[16..flat_end]
            .try_into()
            .map_err(|_| ReadError::OutOfBounds)?;

        let table = Self {
            flat_page0,
            bmp_dir_bytes: &bytes[flat_end..bmp_dir_end],
            plane_dir_bytes: &bytes[plane_dir_start..plane_dir_end],
            runs_bytes: &bytes[plane_dir_end..total_len],
            num_runs,
            dir_is_u32,
        };

        // Full load-time validation of directory monotonicity, bounds, and run invariants for cp >= 256.
        if table.bmp_dir(0) != 0 {
            return Err(ReadError::MalformedData(
                "CMPT Flat256IndexedRange bmp_dir[0] must be 0",
            ));
        }
        let mut prev_run_end: Option<u32> = None;
        for page_idx in 0..255usize {
            let expected_page = page_idx + 1;
            let lo = table.bmp_dir(page_idx);
            let hi = table.bmp_dir(page_idx + 1);
            if lo > hi || hi > num_runs {
                return Err(ReadError::MalformedData(
                    "CMPT Flat256IndexedRange bmp_dir out of order or bounds",
                ));
            }
            for idx in lo..hi {
                let (start_cp, end_cp, base_gid) = table.run(idx);
                if start_cp > end_cp
                    || (start_cp >> 8) as usize != expected_page
                    || (end_cp >> 8) as usize != expected_page
                    || base_gid == 0
                    || base_gid.checked_add(end_cp - start_cp).is_none()
                {
                    return Err(ReadError::MalformedData(
                        "CMPT Flat256IndexedRange invalid BMP run",
                    ));
                }
                if let Some(prev) = prev_run_end {
                    if start_cp <= prev {
                        return Err(ReadError::MalformedData(
                            "CMPT Flat256IndexedRange unsorted or overlapping BMP runs",
                        ));
                    }
                }
                prev_run_end = Some(end_cp);
            }
        }

        let bmp_total = table.bmp_dir(255);
        if table.plane_dir(0) != bmp_total {
            return Err(ReadError::MalformedData(
                "CMPT Flat256IndexedRange plane_dir[0] must equal bmp_dir[255]",
            ));
        }
        for pl in 0..16usize {
            let lo = table.plane_dir(pl);
            let hi = table.plane_dir(pl + 1);
            if lo > hi || hi > num_runs {
                return Err(ReadError::MalformedData(
                    "CMPT Flat256IndexedRange plane_dir out of order or bounds",
                ));
            }
            let expected_plane = (pl + 1) as u32;
            for idx in lo..hi {
                let (start_cp, end_cp, base_gid) = table.run(idx);
                if start_cp > end_cp
                    || end_cp > 0x10_FFFF
                    || (start_cp >> 16) != expected_plane
                    || (end_cp >> 16) != expected_plane
                    || base_gid == 0
                    || base_gid.checked_add(end_cp - start_cp).is_none()
                {
                    return Err(ReadError::MalformedData(
                        "CMPT Flat256IndexedRange invalid supplementary run",
                    ));
                }
                if let Some(prev) = prev_run_end {
                    if start_cp <= prev {
                        return Err(ReadError::MalformedData(
                            "CMPT Flat256IndexedRange unsorted or overlapping supplementary runs",
                        ));
                    }
                }
                prev_run_end = Some(end_cp);
            }
        }
        if table.plane_dir(16) != num_runs {
            return Err(ReadError::MalformedData(
                "CMPT Flat256IndexedRange plane_dir[16] must equal num_runs",
            ));
        }

        Ok(table)
    }

    #[inline]
    fn bmp_dir(&self, idx: usize) -> u32 {
        if self.dir_is_u32 {
            let off = idx * 4;
            u32::from_le_bytes([
                self.bmp_dir_bytes[off],
                self.bmp_dir_bytes[off + 1],
                self.bmp_dir_bytes[off + 2],
                self.bmp_dir_bytes[off + 3],
            ])
        } else {
            let off = idx * 2;
            u32::from(u16::from_le_bytes([
                self.bmp_dir_bytes[off],
                self.bmp_dir_bytes[off + 1],
            ]))
        }
    }

    #[inline]
    fn plane_dir(&self, idx: usize) -> u32 {
        let off = idx * 4;
        u32::from_le_bytes([
            self.plane_dir_bytes[off],
            self.plane_dir_bytes[off + 1],
            self.plane_dir_bytes[off + 2],
            self.plane_dir_bytes[off + 3],
        ])
    }

    #[inline]
    fn run(&self, idx: u32) -> (u32, u32, u32) {
        let off = (idx as usize) * 12;
        let b = &self.runs_bytes[off..off + 12];
        let start_cp = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let end_cp = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        let base_gid = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
        (start_cp, end_cp, base_gid)
    }

    /// Maps a Unicode codepoint to its nominal glyph ID.
    #[inline(always)]
    pub fn map_codepoint(&self, codepoint: u32) -> Option<GlyphId> {
        if codepoint < 256 {
            let off = (codepoint as usize) * 2;
            let gid = u32::from(u16::from_le_bytes([
                self.flat_page0[off],
                self.flat_page0[off + 1],
            ]));
            return (gid != 0).then(|| GlyphId::new(gid));
        }
        self.map_codepoint_non_page0(codepoint)
    }

    #[inline(never)]
    fn map_codepoint_non_page0(&self, codepoint: u32) -> Option<GlyphId> {
        let (mut lo, mut hi) = if codepoint < 0x10000 {
            let page_idx = ((codepoint >> 8) - 1) as usize;
            (self.bmp_dir(page_idx), self.bmp_dir(page_idx + 1))
        } else if codepoint <= 0x10_FFFF {
            let plane = ((codepoint >> 16) - 1) as usize;
            (self.plane_dir(plane), self.plane_dir(plane + 1))
        } else {
            return None;
        };

        if lo == hi {
            return None;
        }

        if hi - lo <= 8 {
            for idx in lo..hi {
                let (start_cp, end_cp, base_gid) = self.run(idx);
                if codepoint < start_cp {
                    return None;
                }
                if codepoint <= end_cp {
                    return Some(GlyphId::new(base_gid + (codepoint - start_cp)));
                }
            }
            return None;
        }

        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            let (start_cp, end_cp, base_gid) = self.run(mid);
            if codepoint < start_cp {
                hi = mid;
            } else if codepoint > end_cp {
                lo = mid + 1;
            } else {
                return Some(GlyphId::new(base_gid + (codepoint - start_cp)));
            }
        }
        None
    }

    /// Returns the number of runs stored in this table (covering `cp >= 256`).
    #[inline]
    pub fn num_runs(&self) -> u32 {
        self.num_runs
    }
}

impl<'a> IndexedRangeTable<'a> {
    fn parse(bytes: &'a [u8], flags: u8) -> Result<Self, ReadError> {
        if flags & !INDEXED_RANGE_FLAG_U32_DIR != 0 {
            return Err(ReadError::MalformedData(
                "CMPT IndexedRange unknown flags",
            ));
        }
        let dir_is_u32 = (flags & INDEXED_RANGE_FLAG_U32_DIR) != 0;
        let num_runs = read_u32_le(bytes, 4)?;
        let reserved0 = read_u32_le(bytes, 8)?;
        let reserved1 = read_u32_le(bytes, 12)?;
        if reserved0 != 0 || reserved1 != 0 {
            return Err(ReadError::MalformedData(
                "CMPT IndexedRange reserved fields must be 0",
            ));
        }

        let (bmp_dir_end, plane_dir_start): (usize, usize) = if dir_is_u32 {
            (16 + 257 * 4, 16 + 257 * 4)
        } else {
            // 16 + 257*2 = 530, plus 2 bytes alignment padding -> 532
            (16 + 257 * 2, 16 + 257 * 2 + 2)
        };
        let plane_dir_end: usize = plane_dir_start + 17 * 4;
        let runs_bytes_len = (num_runs as usize)
            .checked_mul(12)
            .ok_or(ReadError::MalformedData("CMPT num_runs overflow"))?;
        let total_len = plane_dir_end
            .checked_add(runs_bytes_len)
            .ok_or(ReadError::OutOfBounds)?;
        if bytes.len() != total_len {
            return Err(ReadError::MalformedData(
                "CMPT IndexedRange byte length mismatch",
            ));
        }

        let table = Self {
            bmp_dir_bytes: &bytes[16..bmp_dir_end],
            plane_dir_bytes: &bytes[plane_dir_start..plane_dir_end],
            runs_bytes: &bytes[plane_dir_end..total_len],
            num_runs,
            dir_is_u32,
        };

        // Full load-time validation of directory monotonicity, bounds, and run invariants.
        if table.bmp_dir(0) != 0 {
            return Err(ReadError::MalformedData(
                "CMPT IndexedRange bmp_dir[0] must be 0",
            ));
        }
        let mut prev_run_end: Option<u32> = None;
        for page in 0..256usize {
            let lo = table.bmp_dir(page);
            let hi = table.bmp_dir(page + 1);
            if lo > hi || hi > num_runs {
                return Err(ReadError::MalformedData(
                    "CMPT IndexedRange bmp_dir out of order or bounds",
                ));
            }
            for idx in lo..hi {
                let (start_cp, end_cp, base_gid) = table.run(idx);
                if start_cp > end_cp
                    || (start_cp >> 8) as usize != page
                    || (end_cp >> 8) as usize != page
                    || base_gid == 0
                    || base_gid.checked_add(end_cp - start_cp).is_none()
                {
                    return Err(ReadError::MalformedData(
                        "CMPT IndexedRange invalid BMP run",
                    ));
                }
                if let Some(prev) = prev_run_end {
                    if start_cp <= prev {
                        return Err(ReadError::MalformedData(
                            "CMPT IndexedRange unsorted or overlapping BMP runs",
                        ));
                    }
                }
                prev_run_end = Some(end_cp);
            }
        }

        let bmp_total = table.bmp_dir(256);
        if table.plane_dir(0) != bmp_total {
            return Err(ReadError::MalformedData(
                "CMPT IndexedRange plane_dir[0] must equal bmp_dir[256]",
            ));
        }
        for pl in 0..16usize {
            let lo = table.plane_dir(pl);
            let hi = table.plane_dir(pl + 1);
            if lo > hi || hi > num_runs {
                return Err(ReadError::MalformedData(
                    "CMPT IndexedRange plane_dir out of order or bounds",
                ));
            }
            let expected_plane = (pl + 1) as u32;
            for idx in lo..hi {
                let (start_cp, end_cp, base_gid) = table.run(idx);
                if start_cp > end_cp
                    || end_cp > 0x10_FFFF
                    || (start_cp >> 16) != expected_plane
                    || (end_cp >> 16) != expected_plane
                    || base_gid == 0
                    || base_gid.checked_add(end_cp - start_cp).is_none()
                {
                    return Err(ReadError::MalformedData(
                        "CMPT IndexedRange invalid supplementary run",
                    ));
                }
                if let Some(prev) = prev_run_end {
                    if start_cp <= prev {
                        return Err(ReadError::MalformedData(
                            "CMPT IndexedRange unsorted or overlapping supplementary runs",
                        ));
                    }
                }
                prev_run_end = Some(end_cp);
            }
        }
        if table.plane_dir(16) != num_runs {
            return Err(ReadError::MalformedData(
                "CMPT IndexedRange plane_dir[16] must equal num_runs",
            ));
        }

        Ok(table)
    }

    #[inline]
    fn bmp_dir(&self, idx: usize) -> u32 {
        if self.dir_is_u32 {
            let off = idx * 4;
            u32::from_le_bytes([
                self.bmp_dir_bytes[off],
                self.bmp_dir_bytes[off + 1],
                self.bmp_dir_bytes[off + 2],
                self.bmp_dir_bytes[off + 3],
            ])
        } else {
            let off = idx * 2;
            u32::from(u16::from_le_bytes([
                self.bmp_dir_bytes[off],
                self.bmp_dir_bytes[off + 1],
            ]))
        }
    }

    #[inline]
    fn plane_dir(&self, idx: usize) -> u32 {
        let off = idx * 4;
        u32::from_le_bytes([
            self.plane_dir_bytes[off],
            self.plane_dir_bytes[off + 1],
            self.plane_dir_bytes[off + 2],
            self.plane_dir_bytes[off + 3],
        ])
    }

    #[inline]
    fn run(&self, idx: u32) -> (u32, u32, u32) {
        let off = (idx as usize) * 12;
        let b = &self.runs_bytes[off..off + 12];
        let start_cp = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let end_cp = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        let base_gid = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
        (start_cp, end_cp, base_gid)
    }

    /// Maps a Unicode codepoint to its nominal glyph ID.
    #[inline]
    pub fn map_codepoint(&self, codepoint: u32) -> Option<GlyphId> {
        let (mut lo, mut hi) = if codepoint < 0x10000 {
            let page = (codepoint >> 8) as usize;
            (self.bmp_dir(page), self.bmp_dir(page + 1))
        } else if codepoint <= 0x10_FFFF {
            let plane = ((codepoint >> 16) - 1) as usize;
            (self.plane_dir(plane), self.plane_dir(plane + 1))
        } else {
            return None;
        };

        if lo == hi {
            return None;
        }

        if hi - lo <= 8 {
            for idx in lo..hi {
                let (start_cp, end_cp, base_gid) = self.run(idx);
                if codepoint < start_cp {
                    return None;
                }
                if codepoint <= end_cp {
                    return Some(GlyphId::new(base_gid + (codepoint - start_cp)));
                }
            }
            return None;
        }

        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            let (start_cp, end_cp, base_gid) = self.run(mid);
            if codepoint < start_cp {
                hi = mid;
            } else if codepoint > end_cp {
                lo = mid + 1;
            } else {
                return Some(GlyphId::new(base_gid + (codepoint - start_cp)));
            }
        }
        None
    }

    /// Returns the number of runs stored in this table.
    #[inline]
    pub fn num_runs(&self) -> u32 {
        self.num_runs
    }
}

#[inline]
fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16, ReadError> {
    let slice = bytes.get(offset..offset + 2).ok_or(ReadError::OutOfBounds)?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, ReadError> {
    let slice = bytes.get(offset..offset + 4).ok_or(ReadError::OutOfBounds)?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    fn build_indexed_range(runs: &[(u32, u32, u32)]) -> Vec<u8> {
        let mut bmp_dir = [0u16; 257];
        let mut plane_dir = [0u32; 17];
        let mut ordered = Vec::new();
        for &(s, e, g) in runs {
            ordered.push((s, e, g));
        }
        ordered.sort_by_key(|r| r.0);

        let mut bmp_idx = 0usize;
        for page in 0..256usize {
            bmp_dir[page] = bmp_idx as u16;
            while bmp_idx < ordered.len() && ordered[bmp_idx].0 < 0x10000 && (ordered[bmp_idx].0 >> 8) as usize == page {
                bmp_idx += 1;
            }
        }
        bmp_dir[256] = bmp_idx as u16;

        let mut supp_idx = bmp_idx;
        for pl in 0..16usize {
            plane_dir[pl] = supp_idx as u32;
            let expected_plane = (pl + 1) as u32;
            while supp_idx < ordered.len() && (ordered[supp_idx].0 >> 16) == expected_plane {
                supp_idx += 1;
            }
        }
        plane_dir[16] = supp_idx as u32;

        let mut out = Vec::new();
        out.extend_from_slice(&CMPT_VERSION.to_le_bytes());
        out.push(CmptFormat::IndexedRange as u8);
        out.push(0); // u16 dir
        out.extend_from_slice(&(ordered.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for d in bmp_dir {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u16.to_le_bytes()); // pad
        for d in plane_dir {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for (s, e, g) in ordered {
            out.extend_from_slice(&s.to_le_bytes());
            out.extend_from_slice(&e.to_le_bytes());
            out.extend_from_slice(&g.to_le_bytes());
        }
        out
    }

    #[test]
    fn indexed_range_roundtrip_and_validation() {
        let bytes = build_indexed_range(&[
            (0x0041, 0x005A, 10),
            (0x0061, 0x007A, 40),
            (0x4E00, 0x4E05, 500),
            (0x1F600, 0x1F602, 900),
        ]);
        let cmpt = Cmpt::read(FontData::new(&bytes)).unwrap();
        assert_eq!(cmpt.format(), CmptFormat::IndexedRange);
        assert_eq!(cmpt.map_codepoint(0x0041), Some(GlyphId::new(10)));
        assert_eq!(cmpt.map_codepoint(0x005A), Some(GlyphId::new(35)));
        assert_eq!(cmpt.map_codepoint(0x005B), None);
        assert_eq!(cmpt.map_codepoint(0x0061), Some(GlyphId::new(40)));
        assert_eq!(cmpt.map_codepoint(0x4E03), Some(GlyphId::new(503)));
        assert_eq!(cmpt.map_codepoint(0x1F601), Some(GlyphId::new(901)));
        assert_eq!(cmpt.map_codepoint(0x20000), None);
        assert_eq!(cmpt.map_codepoint(0x11_0000), None);

        // Truncated table must fail load-time validation.
        assert!(Cmpt::read(FontData::new(&bytes[..bytes.len() - 1])).is_err());
        // Corrupt base_gid == 0 must fail validation.
        let mut bad = bytes.clone();
        let last_gid_off = bad.len() - 4;
        bad[last_gid_off..].copy_from_slice(&0u32.to_le_bytes());
        assert!(Cmpt::read(FontData::new(&bad)).is_err());
    }

    fn build_flat256_indexed_range(flat: &[u16; 256], runs: &[(u32, u32, u32)]) -> Vec<u8> {
        let mut bmp_dir = [0u16; 256];
        let mut plane_dir = [0u32; 17];
        let mut ordered: Vec<(u32, u32, u32)> = runs.to_vec();
        ordered.sort_by_key(|r| r.0);

        let mut bmp_idx = 0usize;
        for page_idx in 0..255usize {
            let page = page_idx + 1;
            bmp_dir[page_idx] = bmp_idx as u16;
            while bmp_idx < ordered.len()
                && ordered[bmp_idx].0 < 0x10000
                && (ordered[bmp_idx].0 >> 8) as usize == page
            {
                bmp_idx += 1;
            }
        }
        bmp_dir[255] = bmp_idx as u16;

        let mut supp_idx = bmp_idx;
        for pl in 0..16usize {
            plane_dir[pl] = supp_idx as u32;
            let expected_plane = (pl + 1) as u32;
            while supp_idx < ordered.len() && (ordered[supp_idx].0 >> 16) == expected_plane {
                supp_idx += 1;
            }
        }
        plane_dir[16] = supp_idx as u32;

        let mut out = Vec::new();
        out.extend_from_slice(&CMPT_VERSION.to_le_bytes());
        out.push(CmptFormat::Flat256IndexedRange as u8);
        out.push(0); // u16 dir
        out.extend_from_slice(&(ordered.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for &g in flat {
            out.extend_from_slice(&g.to_le_bytes());
        }
        for d in bmp_dir {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for d in plane_dir {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for (s, e, g) in ordered {
            out.extend_from_slice(&s.to_le_bytes());
            out.extend_from_slice(&e.to_le_bytes());
            out.extend_from_slice(&g.to_le_bytes());
        }
        out
    }

    #[test]
    fn flat256_indexed_range_roundtrip_and_validation() {
        let mut flat = [0u16; 256];
        flat[0x0041] = 10;
        flat[0x007F] = 127;
        flat[0x00FF] = 255;
        let bytes = build_flat256_indexed_range(
            &flat,
            &[(0x0100, 0x0105, 300), (0x4E00, 0x4E05, 500), (0x1F600, 0x1F602, 900)],
        );
        let cmpt = Cmpt::read(FontData::new(&bytes)).unwrap();
        assert_eq!(cmpt.format(), CmptFormat::Flat256IndexedRange);
        assert_eq!(cmpt.map_codepoint(0x0000), None);
        assert_eq!(cmpt.map_codepoint(0x0041), Some(GlyphId::new(10)));
        assert_eq!(cmpt.map_codepoint(0x007F), Some(GlyphId::new(127)));
        assert_eq!(cmpt.map_codepoint(0x00FF), Some(GlyphId::new(255)));
        assert_eq!(cmpt.map_codepoint(0x0100), Some(GlyphId::new(300)));
        assert_eq!(cmpt.map_codepoint(0x0105), Some(GlyphId::new(305)));
        assert_eq!(cmpt.map_codepoint(0x0106), None);
        assert_eq!(cmpt.map_codepoint(0x4E03), Some(GlyphId::new(503)));
        assert_eq!(cmpt.map_codepoint(0x1F601), Some(GlyphId::new(901)));
        assert_eq!(cmpt.map_codepoint(0x11_0000), None);

        // Truncated table must fail load-time validation.
        assert!(Cmpt::read(FontData::new(&bytes[..bytes.len() - 1])).is_err());
        // Run with page 0 codepoint inside bmp_dir[0] must fail validation.
        let bad_page0 = build_flat256_indexed_range(&flat, &[(0x0041, 0x0042, 10)]);
        assert!(Cmpt::read(FontData::new(&bad_page0)).is_err());
    }

    #[test]
    fn flat128_fast_u16_rejects_short_or_bad_flags() {
        let mut short = vec![0u8; 283];
        short[0..2].copy_from_slice(&CMPT_VERSION.to_le_bytes());
        short[2] = CmptFormat::Flat128FastU16 as u8;
        assert!(Cmpt::read(FontData::new(&short)).is_err());

        let mut bad_flags = vec![0u8; 300];
        bad_flags[0..2].copy_from_slice(&CMPT_VERSION.to_le_bytes());
        bad_flags[2] = CmptFormat::Flat128FastU16 as u8;
        bad_flags[3] = 1;
        assert!(Cmpt::read(FontData::new(&bad_flags)).is_err());
    }
}
