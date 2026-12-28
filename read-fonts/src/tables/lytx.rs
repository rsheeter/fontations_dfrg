//! Experimental `LYTX` (zero-copy baked OpenType layout accelerator) table.
//!
//! Stores little-endian, 8-byte-aligned, bounds-checked layout accelerators so
//! shapers can `mmap` and share them across processes with zero heap allocation
//! on load:
//! - Section 1a: prefix-trimmed `GDEF` glyph properties (`[u16]`).
//! - Section 1b: baked `GDEF` `MarkSet` bitmaps / digests (`[BakedMarkSet]`).
//! - Section 2a/2b: `GSUB`/`GPOS` lookup and subtable `SetDigest` / `digest_second`
//!   directories (`[BakedLookup]` + `[BakedSubtable]`).
//! - Section 3: deduplicated flat `ClassDef` arrays (`[u8]` / `[u16]`) indexed
//!   by `(is_gpos, table_offset)` for `O(log N)` subtable-build lookup.

use crate::{FontData, FontRead, ReadArgs, ReadError, TopLevelTable};
use types::Tag;
use yoke::Yokeable;

/// Magic number stored at offset 0 of the `LYTX` header (`"LYTX"`).
pub const LYTX_MAGIC: u32 = 0x4C59_5458;

/// Table version supported by this reader.
pub const LYTX_VERSION: u16 = 1;

/// Byte length of the fixed `LYTX` header (8-byte aligned).
pub const LYTX_HEADER_LEN: usize = 48;

/// Header flag: `GDEF` glyph properties and/or mark sets are present.
pub const LYTX_FLAG_HAS_GDEF: u16 = 1 << 0;
/// Header flag: `GSUB` lookup/subtable digest directory is present.
pub const LYTX_FLAG_HAS_GSUB_DIGESTS: u16 = 1 << 1;
/// Header flag: `GPOS` lookup/subtable digest directory is present.
pub const LYTX_FLAG_HAS_GPOS_DIGESTS: u16 = 1 << 2;
/// Header flag: deduplicated flat `ClassDef` section is present.
pub const LYTX_FLAG_HAS_CLASS_DEFS: u16 = 1 << 3;

const LYTX_ALL_FLAGS: u16 = LYTX_FLAG_HAS_GDEF
    | LYTX_FLAG_HAS_GSUB_DIGESTS
    | LYTX_FLAG_HAS_GPOS_DIGESTS
    | LYTX_FLAG_HAS_CLASS_DEFS;

/// `gdef_flags` bit 0: font has a `GDEF` glyph class definition table.
pub const LYTX_GDEF_FLAG_HAS_GLYPH_CLASSES: u32 = 1 << 0;

/// `BakedLookup::lookup_flags_ext` bit 0: reverse chain lookup.
pub const LYTX_LOOKUP_FLAG_IS_REVERSED: u8 = 1 << 0;
/// `BakedLookup::lookup_flags_ext` bit 1: all subtables share the second glyph search.
pub const LYTX_LOOKUP_FLAG_ALL_SHARE_SECOND_GLYPH: u8 = 1 << 1;
/// `BakedLookup::lookup_flags_ext` bit 2: hot subtable uses glyph-info class cache.
pub const LYTX_LOOKUP_FLAG_USES_CLASS_CACHE: u8 = 1 << 2;

/// `BakedMarkSet` kind: exact 512-bit bitmap page starting at `bias`.
pub const LYTX_MARK_SET_KIND_PAGE: u8 = 1;
/// `BakedMarkSet` kind: 3x64-bit `SetDigest` filter (negative hits are exact; positive hits fall back to `GDEF`).
pub const LYTX_MARK_SET_KIND_DIGEST: u8 = 2;

/// High bit of `BakedClassDefEntry::table_offset` indicating `GPOS` (0 = `GSUB`, 1 = `GPOS`).
pub const LYTX_CLASS_DEF_GPOS_BIT: u32 = 1 << 31;

/// Byte length of one `BakedMarkSet` record (8-byte aligned).
pub const BAKED_MARK_SET_LEN: usize = 80;
/// Byte length of one `BakedLookup` record (8-byte aligned).
pub const BAKED_LOOKUP_LEN: usize = 64;
/// Byte length of one `BakedSubtable` record (8-byte aligned).
pub const BAKED_SUBTABLE_LEN: usize = 32;
/// Byte length of one `BakedClassDefEntry` record (8-byte aligned).
pub const BAKED_CLASS_DEF_ENTRY_LEN: usize = 16;

const HB_SET_DIGEST_SHIFTS: [u32; 3] = [4, 0, 6];
const MARK_GLYPH_SET_PAGE_BITS: u32 = 512;

/// Pre-baked lookup metadata and digests from Section 2a/2b.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BakedLookup {
    /// Exact HarfRust `[4, 0, 6]` `SetDigest` masks for first glyph.
    pub digest: [u64; 3],
    /// Exact HarfRust `[4, 0, 6]` `SetDigest` masks for second glyph.
    pub digest_second: [u64; 3],
    /// Lookup flag (low 16 bits) and mark filtering set (high 16 bits).
    pub props: u32,
    /// First index in the corresponding `BakedSubtable` array.
    pub subtable_start: u32,
    /// Number of valid subtables in this lookup.
    pub subtable_count: u16,
    /// Bitflags (`LYTX_LOOKUP_FLAG_*`).
    pub lookup_flags_ext: u8,
    /// Hot subtable index, or `-1` if none.
    pub hot_subtable: i32,
}

impl BakedLookup {
    /// Whether this lookup is applied backward (reverse chain).
    #[inline]
    pub const fn is_reversed(self) -> bool {
        (self.lookup_flags_ext & LYTX_LOOKUP_FLAG_IS_REVERSED) != 0
    }

    /// Whether all subtables in this lookup share the second glyph lookup.
    #[inline]
    pub const fn all_share_second_glyph(self) -> bool {
        (self.lookup_flags_ext & LYTX_LOOKUP_FLAG_ALL_SHARE_SECOND_GLYPH) != 0
    }

    /// Whether the hot subtable uses the buffer's glyph-info class cache.
    #[inline]
    pub const fn uses_class_cache(self) -> bool {
        (self.lookup_flags_ext & LYTX_LOOKUP_FLAG_USES_CLASS_CACHE) != 0
    }

    /// Returns the hot subtable index, if any.
    #[inline]
    pub const fn hot_subtable_index(self) -> Option<usize> {
        if self.hot_subtable >= 0 {
            Some(self.hot_subtable as usize)
        } else {
            None
        }
    }
}

/// Pre-baked subtable digest and resolved offset from Section 2a/2b.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BakedSubtable {
    /// Exact HarfRust `[4, 0, 6]` `SetDigest` masks for the subtable's primary coverage.
    pub digest: [u64; 3],
    /// Byte offset relative to `LookupList::offset_data()` with Extension indirection resolved.
    pub resolved_offset: u32,
    /// Resolved OpenType lookup type (post-Extension).
    pub lookup_type: u8,
    /// Subtable format number (informational).
    pub subtable_format: u8,
}

/// Zero-copy flat `ClassDef` array view from Section 3.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BakedClassDef<'a> {
    /// Flat `u8` class values starting at `start_gid`.
    Flat8 { start_gid: u16, classes: &'a [u8] },
    /// Flat little-endian `u16` class values starting at `start_gid`.
    Flat16 { start_gid: u16, bytes: &'a [u8] },
}

impl<'a> BakedClassDef<'a> {
    /// Looks up the class of `gid` in `O(1)` (1 load).
    #[inline(always)]
    pub fn get(&self, gid: u32) -> u32 {
        match self {
            Self::Flat8 { start_gid, classes } => gid
                .checked_sub(u32::from(*start_gid))
                .and_then(|idx| classes.get(idx as usize))
                .map_or(0, |&c| u32::from(c)),
            Self::Flat16 { start_gid, bytes } => gid
                .checked_sub(u32::from(*start_gid))
                .and_then(|idx| {
                    let off = (idx as usize).checked_mul(2)?;
                    let b = bytes.get(off..off + 2)?;
                    Some(u32::from(u16::from_le_bytes([b[0], b[1]])))
                })
                .unwrap_or(0),
        }
    }
}

/// Validated zero-copy `LYTX` table.
#[derive(Clone, Copy, Debug, Yokeable)]
pub struct Lytx<'a> {
    flags: u16,
    num_glyphs: u32,
    gdef_flags: u32,
    gdef_props_bytes: Option<&'a [u8]>,
    gdef_props_len: u32,
    gdef_mark_sets_bytes: Option<&'a [u8]>,
    gdef_mark_sets_count: u32,
    gsub_lookups_bytes: Option<&'a [u8]>,
    gsub_lookup_count: u32,
    gsub_subtables_bytes: Option<&'a [u8]>,
    gsub_subtable_count: u32,
    gpos_lookups_bytes: Option<&'a [u8]>,
    gpos_lookup_count: u32,
    gpos_subtables_bytes: Option<&'a [u8]>,
    gpos_subtable_count: u32,
    class_def_entries_bytes: Option<&'a [u8]>,
    class_def_count: u32,
    class_def_data_bytes: Option<&'a [u8]>,
}

impl TopLevelTable for Lytx<'_> {
    const TAG: Tag = Tag::new(b"LYTX");
}

impl ReadArgs for Lytx<'_> {
    type Args = ();
}

impl<'a> FontRead<'a> for Lytx<'a> {
    fn read_with_args(data: FontData<'a>, _args: ()) -> Result<Self, ReadError> {
        Self::read(data)
    }

    fn read(data: FontData<'a>) -> Result<Self, ReadError> {
        let bytes = data.as_bytes();
        if bytes.len() < LYTX_HEADER_LEN {
            return Err(ReadError::OutOfBounds);
        }

        let magic = read_u32_le(bytes, 0)?;
        if magic != LYTX_MAGIC {
            return Err(ReadError::MalformedData("LYTX invalid magic"));
        }
        let version = read_u16_le(bytes, 4)?;
        if version != LYTX_VERSION {
            return Err(ReadError::InvalidFormat(i64::from(version)));
        }
        let flags = read_u16_le(bytes, 6)?;
        if flags & !LYTX_ALL_FLAGS != 0 {
            return Err(ReadError::MalformedData("LYTX unknown flags"));
        }
        let num_glyphs = read_u32_le(bytes, 8)?;
        let gdef_props_off = read_u32_le(bytes, 12)? as usize;
        let gdef_mark_sets_off = read_u32_le(bytes, 16)? as usize;
        let gsub_lookups_off = read_u32_le(bytes, 20)? as usize;
        let gpos_lookups_off = read_u32_le(bytes, 24)? as usize;
        let class_defs_off = read_u32_le(bytes, 28)? as usize;
        let gdef_flags = read_u32_le(bytes, 32)?;
        let reserved0 = read_u32_le(bytes, 36)?;
        let reserved1 = read_u32_le(bytes, 40)?;
        let reserved2 = read_u32_le(bytes, 44)?;
        if reserved0 != 0 || reserved1 != 0 || reserved2 != 0 {
            return Err(ReadError::MalformedData("LYTX reserved header fields must be 0"));
        }

        // Section 1a: GDEF glyph_props
        let (gdef_props_bytes, gdef_props_len) = if gdef_props_off != 0 {
            validate_section_offset(gdef_props_off, bytes.len())?;
            let len = read_u32_le(bytes, gdef_props_off)?;
            let pad = read_u32_le(bytes, gdef_props_off + 4)?;
            if pad != 0 {
                return Err(ReadError::MalformedData("LYTX gdef_props pad must be 0"));
            }
            let payload_len = (len as usize)
                .checked_mul(2)
                .ok_or(ReadError::MalformedData("LYTX gdef_props len overflow"))?;
            let start = gdef_props_off
                .checked_add(8)
                .ok_or(ReadError::OutOfBounds)?;
            let end = start
                .checked_add(payload_len)
                .ok_or(ReadError::OutOfBounds)?;
            let slice = bytes.get(start..end).ok_or(ReadError::OutOfBounds)?;
            (Some(slice), len)
        } else {
            (None, 0)
        };

        // Section 1b: GDEF mark_sets
        let (gdef_mark_sets_bytes, gdef_mark_sets_count) = if gdef_mark_sets_off != 0 {
            validate_section_offset(gdef_mark_sets_off, bytes.len())?;
            let count = read_u32_le(bytes, gdef_mark_sets_off)?;
            let pad = read_u32_le(bytes, gdef_mark_sets_off + 4)?;
            if pad != 0 {
                return Err(ReadError::MalformedData("LYTX gdef_mark_sets pad must be 0"));
            }
            let payload_len = (count as usize)
                .checked_mul(BAKED_MARK_SET_LEN)
                .ok_or(ReadError::MalformedData("LYTX mark_sets count overflow"))?;
            let start = gdef_mark_sets_off
                .checked_add(8)
                .ok_or(ReadError::OutOfBounds)?;
            let end = start
                .checked_add(payload_len)
                .ok_or(ReadError::OutOfBounds)?;
            let slice = bytes.get(start..end).ok_or(ReadError::OutOfBounds)?;
            (Some(slice), count)
        } else {
            (None, 0)
        };

        // Section 2a: GSUB lookups + subtables
        let (gsub_lookups_bytes, gsub_lookup_count, gsub_subtables_bytes, gsub_subtable_count) =
            parse_lookup_section(bytes, gsub_lookups_off)?;
        if (flags & LYTX_FLAG_HAS_GSUB_DIGESTS) != 0 && gsub_lookups_bytes.is_none() {
            return Err(ReadError::MalformedData(
                "LYTX HAS_GSUB_DIGESTS set without section",
            ));
        }

        // Section 2b: GPOS lookups + subtables
        let (gpos_lookups_bytes, gpos_lookup_count, gpos_subtables_bytes, gpos_subtable_count) =
            parse_lookup_section(bytes, gpos_lookups_off)?;
        if (flags & LYTX_FLAG_HAS_GPOS_DIGESTS) != 0 && gpos_lookups_bytes.is_none() {
            return Err(ReadError::MalformedData(
                "LYTX HAS_GPOS_DIGESTS set without section",
            ));
        }

        // Section 3: deduplicated flat ClassDefs
        let (class_def_entries_bytes, class_def_count, class_def_data_bytes) =
            if class_defs_off != 0 {
                validate_section_offset(class_defs_off, bytes.len())?;
                let count = read_u32_le(bytes, class_defs_off)?;
                let data_len = read_u32_le(bytes, class_defs_off + 4)? as usize;
                let entries_len = (count as usize)
                    .checked_mul(BAKED_CLASS_DEF_ENTRY_LEN)
                    .ok_or(ReadError::MalformedData("LYTX class_defs count overflow"))?;
                let entries_start = class_defs_off
                    .checked_add(8)
                    .ok_or(ReadError::OutOfBounds)?;
                let entries_end = entries_start
                    .checked_add(entries_len)
                    .ok_or(ReadError::OutOfBounds)?;
                let data_end = entries_end
                    .checked_add(data_len)
                    .ok_or(ReadError::OutOfBounds)?;
                let entries_slice = bytes
                    .get(entries_start..entries_end)
                    .ok_or(ReadError::OutOfBounds)?;
                let data_slice = bytes
                    .get(entries_end..data_end)
                    .ok_or(ReadError::OutOfBounds)?;
                (Some(entries_slice), count, Some(data_slice))
            } else {
                (None, 0, None)
            };
        if (flags & LYTX_FLAG_HAS_CLASS_DEFS) != 0 && class_def_entries_bytes.is_none() {
            return Err(ReadError::MalformedData(
                "LYTX HAS_CLASS_DEFS set without section",
            ));
        }

        Ok(Self {
            flags,
            num_glyphs,
            gdef_flags,
            gdef_props_bytes,
            gdef_props_len,
            gdef_mark_sets_bytes,
            gdef_mark_sets_count,
            gsub_lookups_bytes,
            gsub_lookup_count,
            gsub_subtables_bytes,
            gsub_subtable_count,
            gpos_lookups_bytes,
            gpos_lookup_count,
            gpos_subtables_bytes,
            gpos_subtable_count,
            class_def_entries_bytes,
            class_def_count,
            class_def_data_bytes,
        })
    }
}

impl<'a> Lytx<'a> {
    /// Header flags bitmask (`LYTX_FLAG_*`).
    #[inline]
    pub const fn flags(&self) -> u16 {
        self.flags
    }

    /// Number of glyphs recorded in the `LYTX` header.
    #[inline]
    pub const fn num_glyphs(&self) -> u32 {
        self.num_glyphs
    }

    /// Whether baked `GDEF` data is present.
    #[inline]
    pub const fn has_gdef(&self) -> bool {
        (self.flags & LYTX_FLAG_HAS_GDEF) != 0
    }

    /// Whether the font has `GDEF` glyph classes.
    #[inline]
    pub const fn has_gdef_glyph_classes(&self) -> bool {
        (self.gdef_flags & LYTX_GDEF_FLAG_HAS_GLYPH_CLASSES) != 0
    }

    /// Whether baked `GDEF` glyph properties are present.
    #[inline]
    pub const fn has_gdef_props(&self) -> bool {
        self.gdef_props_bytes.is_some()
    }

    /// Whether baked `GDEF` mark sets are present.
    #[inline]
    pub const fn has_gdef_mark_sets(&self) -> bool {
        self.gdef_mark_sets_bytes.is_some()
    }

    /// Whether baked `GSUB` lookup digests are present.
    #[inline]
    pub const fn has_gsub_digests(&self) -> bool {
        (self.flags & LYTX_FLAG_HAS_GSUB_DIGESTS) != 0 && self.gsub_lookups_bytes.is_some()
    }

    /// Whether baked `GPOS` lookup digests are present.
    #[inline]
    pub const fn has_gpos_digests(&self) -> bool {
        (self.flags & LYTX_FLAG_HAS_GPOS_DIGESTS) != 0 && self.gpos_lookups_bytes.is_some()
    }

    /// Whether baked flat `ClassDef` arrays are present.
    #[inline]
    pub const fn has_class_defs(&self) -> bool {
        (self.flags & LYTX_FLAG_HAS_CLASS_DEFS) != 0 && self.class_def_entries_bytes.is_some()
    }

    /// Prefix-trimmed length of the baked `GDEF` glyph properties array.
    #[inline]
    pub const fn gdef_props_len(&self) -> u32 {
        self.gdef_props_len
    }

    /// Returns the baked `GDEF` `glyph_props` `u16` for `gid` in 1 load (`0` if out of range).
    #[inline(always)]
    pub fn gdef_glyph_props(&self, gid: u32) -> u16 {
        let Some(bytes) = self.gdef_props_bytes else {
            return 0;
        };
        if gid >= self.gdef_props_len {
            return 0;
        }
        let off = (gid as usize) * 2;
        u16::from_le_bytes([bytes[off], bytes[off + 1]])
    }

    /// Number of baked `GDEF` mark glyph sets.
    #[inline]
    pub const fn mark_set_count(&self) -> u32 {
        self.gdef_mark_sets_count
    }

    /// Queries the baked `GDEF` mark glyph set `set_index` for `gid`.
    ///
    /// Returns:
    /// - `Some(true)` / `Some(false)` when settled directly by a 512-bit page bitmap or a
    ///   negative `SetDigest` check (or out-of-range `set_index`).
    /// - `None` when a `Digest` mark set reports a possible hit and the caller must
    ///   fall back to the original `GDEF` coverage table.
    #[inline(always)]
    pub fn mark_set_covers(&self, set_index: u16, gid: u32) -> Option<bool> {
        let bytes = self.gdef_mark_sets_bytes?;
        let idx = u32::from(set_index);
        if idx >= self.gdef_mark_sets_count {
            return Some(false);
        }
        let off = (idx as usize) * BAKED_MARK_SET_LEN;
        let rec = &bytes[off..off + BAKED_MARK_SET_LEN];
        match rec[0] {
            LYTX_MARK_SET_KIND_PAGE => {
                let bias = u32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]);
                let biased = gid.wrapping_sub(bias);
                if biased >= MARK_GLYPH_SET_PAGE_BITS {
                    return Some(false);
                }
                let word_idx = (biased / 64) as usize;
                let w_off = 8 + word_idx * 8;
                let word = u64::from_le_bytes([
                    rec[w_off],
                    rec[w_off + 1],
                    rec[w_off + 2],
                    rec[w_off + 3],
                    rec[w_off + 4],
                    rec[w_off + 5],
                    rec[w_off + 6],
                    rec[w_off + 7],
                ]);
                Some((word & (1u64 << (biased & 63))) != 0)
            }
            LYTX_MARK_SET_KIND_DIGEST => {
                let m0 = read_u64_le_unchecked(rec, 8);
                let m1 = read_u64_le_unchecked(rec, 16);
                let m2 = read_u64_le_unchecked(rec, 24);
                if !digest_may_have([m0, m1, m2], gid) {
                    Some(false)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Number of baked lookups for `GSUB` (`is_subst = true`) or `GPOS` (`is_subst = false`).
    #[inline]
    pub const fn lookup_count(&self, is_subst: bool) -> u32 {
        if is_subst {
            self.gsub_lookup_count
        } else {
            self.gpos_lookup_count
        }
    }

    /// Number of baked subtables for `GSUB` or `GPOS`.
    #[inline]
    pub const fn subtable_count(&self, is_subst: bool) -> u32 {
        if is_subst {
            self.gsub_subtable_count
        } else {
            self.gpos_subtable_count
        }
    }

    /// Reads the `BakedLookup` record at `index` for `GSUB` (`is_subst = true`) or `GPOS`.
    #[inline(always)]
    pub fn lookup(&self, is_subst: bool, index: u16) -> Option<BakedLookup> {
        let (bytes, count) = if is_subst {
            (self.gsub_lookups_bytes?, self.gsub_lookup_count)
        } else {
            (self.gpos_lookups_bytes?, self.gpos_lookup_count)
        };
        let idx = u32::from(index);
        if idx >= count {
            return None;
        }
        let off = (idx as usize) * BAKED_LOOKUP_LEN;
        let rec = &bytes[off..off + BAKED_LOOKUP_LEN];
        Some(BakedLookup {
            digest: [
                read_u64_le_unchecked(rec, 0),
                read_u64_le_unchecked(rec, 8),
                read_u64_le_unchecked(rec, 16),
            ],
            digest_second: [
                read_u64_le_unchecked(rec, 24),
                read_u64_le_unchecked(rec, 32),
                read_u64_le_unchecked(rec, 40),
            ],
            props: u32::from_le_bytes([rec[48], rec[49], rec[50], rec[51]]),
            subtable_start: u32::from_le_bytes([rec[52], rec[53], rec[54], rec[55]]),
            subtable_count: u16::from_le_bytes([rec[56], rec[57]]),
            lookup_flags_ext: rec[58],
            hot_subtable: i32::from_le_bytes([rec[60], rec[61], rec[62], rec[63]]),
        })
    }

    /// Reads the `BakedSubtable` record at `index` for `GSUB` or `GPOS`.
    #[inline(always)]
    pub fn subtable(&self, is_subst: bool, index: u32) -> Option<BakedSubtable> {
        let (bytes, count) = if is_subst {
            (self.gsub_subtables_bytes?, self.gsub_subtable_count)
        } else {
            (self.gpos_subtables_bytes?, self.gpos_subtable_count)
        };
        if index >= count {
            return None;
        }
        let off = (index as usize) * BAKED_SUBTABLE_LEN;
        let rec = &bytes[off..off + BAKED_SUBTABLE_LEN];
        Some(BakedSubtable {
            digest: [
                read_u64_le_unchecked(rec, 0),
                read_u64_le_unchecked(rec, 8),
                read_u64_le_unchecked(rec, 16),
            ],
            resolved_offset: u32::from_le_bytes([rec[24], rec[25], rec[26], rec[27]]),
            lookup_type: rec[28],
            subtable_format: rec[29],
        })
    }

    /// Fast inline read of a subtable's 24-byte `SetDigest` masks.
    #[inline(always)]
    pub fn subtable_digest(&self, is_subst: bool, index: u32) -> Option<[u64; 3]> {
        let (bytes, count) = if is_subst {
            (self.gsub_subtables_bytes?, self.gsub_subtable_count)
        } else {
            (self.gpos_subtables_bytes?, self.gpos_subtable_count)
        };
        if index >= count {
            return None;
        }
        let off = (index as usize) * BAKED_SUBTABLE_LEN;
        let rec = &bytes[off..off + 24];
        Some([
            read_u64_le_unchecked(rec, 0),
            read_u64_le_unchecked(rec, 8),
            read_u64_le_unchecked(rec, 16),
        ])
    }

    /// Number of deduplicated flat `ClassDef` entries in Section 3.
    #[inline]
    pub const fn class_def_count(&self) -> u32 {
        self.class_def_count
    }

    /// Looks up a deduplicated flat `ClassDef` by `(is_gpos, table_offset)` in `O(log N)`.
    ///
    /// `table_offset` is the byte offset of the `ClassDef` relative to the start of the
    /// `GSUB` or `GPOS` table.
    #[inline]
    pub fn class_def(&self, is_gpos: bool, table_offset: u32) -> Option<BakedClassDef<'a>> {
        if table_offset >= LYTX_CLASS_DEF_GPOS_BIT {
            return None;
        }
        let entries = self.class_def_entries_bytes?;
        let data = self.class_def_data_bytes?;
        let count = self.class_def_count as usize;
        if count == 0 {
            return None;
        }
        let key = if is_gpos {
            table_offset | LYTX_CLASS_DEF_GPOS_BIT
        } else {
            table_offset
        };

        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            let off = mid * BAKED_CLASS_DEF_ENTRY_LEN;
            let entry_key = u32::from_le_bytes([
                entries[off],
                entries[off + 1],
                entries[off + 2],
                entries[off + 3],
            ]);
            if entry_key < key {
                lo = mid + 1;
            } else if entry_key > key {
                hi = mid;
            } else {
                let start_gid = u16::from_le_bytes([entries[off + 4], entries[off + 5]]);
                let len = u16::from_le_bytes([entries[off + 6], entries[off + 7]]) as usize;
                let data_offset = u32::from_le_bytes([
                    entries[off + 8],
                    entries[off + 9],
                    entries[off + 10],
                    entries[off + 11],
                ]) as usize;
                let width = entries[off + 12];
                return match width {
                    1 => {
                        let end = data_offset.checked_add(len)?;
                        let classes = data.get(data_offset..end)?;
                        Some(BakedClassDef::Flat8 { start_gid, classes })
                    }
                    2 => {
                        let byte_len = len.checked_mul(2)?;
                        let end = data_offset.checked_add(byte_len)?;
                        let bytes = data.get(data_offset..end)?;
                        Some(BakedClassDef::Flat16 { start_gid, bytes })
                    }
                    _ => None,
                };
            }
        }
        None
    }
}

#[inline]
fn validate_section_offset(offset: usize, total_len: usize) -> Result<(), ReadError> {
    if offset < LYTX_HEADER_LEN || (offset & 7) != 0 {
        return Err(ReadError::MalformedData(
            "LYTX section offset misaligned or overlaps header",
        ));
    }
    if offset.checked_add(8).is_none_or(|end| end > total_len) {
        return Err(ReadError::OutOfBounds);
    }
    Ok(())
}

type LookupSection<'a> = (Option<&'a [u8]>, u32, Option<&'a [u8]>, u32);

fn parse_lookup_section<'a>(bytes: &'a [u8], offset: usize) -> Result<LookupSection<'a>, ReadError> {
    if offset == 0 {
        return Ok((None, 0, None, 0));
    }
    validate_section_offset(offset, bytes.len())?;
    let lookup_count = read_u32_le(bytes, offset)?;
    let subtable_count = read_u32_le(bytes, offset + 4)?;
    let lookups_len = (lookup_count as usize)
        .checked_mul(BAKED_LOOKUP_LEN)
        .ok_or(ReadError::MalformedData("LYTX lookup_count overflow"))?;
    let subtables_len = (subtable_count as usize)
        .checked_mul(BAKED_SUBTABLE_LEN)
        .ok_or(ReadError::MalformedData("LYTX subtable_count overflow"))?;
    let lookups_start = offset.checked_add(8).ok_or(ReadError::OutOfBounds)?;
    let lookups_end = lookups_start
        .checked_add(lookups_len)
        .ok_or(ReadError::OutOfBounds)?;
    let subtables_end = lookups_end
        .checked_add(subtables_len)
        .ok_or(ReadError::OutOfBounds)?;
    let lookups_slice = bytes
        .get(lookups_start..lookups_end)
        .ok_or(ReadError::OutOfBounds)?;
    let subtables_slice = bytes
        .get(lookups_end..subtables_end)
        .ok_or(ReadError::OutOfBounds)?;
    Ok((
        Some(lookups_slice),
        lookup_count,
        Some(subtables_slice),
        subtable_count,
    ))
}

#[inline(always)]
fn digest_may_have(masks: [u64; 3], gid: u32) -> bool {
    let mut i = 0;
    while i < 3 {
        let shift = HB_SET_DIGEST_SHIFTS[i];
        let bit = (gid >> shift) & 63;
        if (masks[i] & (1u64 << bit)) == 0 {
            return false;
        }
        i += 1;
    }
    true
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

#[inline(always)]
fn read_u64_le_unchecked(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    fn pad8(buf: &mut Vec<u8>) {
        while buf.len() % 8 != 0 {
            buf.push(0);
        }
    }

    fn build_sample_lytx() -> Vec<u8> {
        let mut buf = vec![0u8; LYTX_HEADER_LEN];

        // Section 1a: gdef_props [0, 0x0002, 0x0004, 0x0308]
        pad8(&mut buf);
        let gdef_props_off = buf.len() as u32;
        let props: [u16; 4] = [0, 0x0002, 0x0004, 0x0308];
        buf.extend_from_slice(&(props.len() as u32).to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        for p in props {
            buf.extend_from_slice(&p.to_le_bytes());
        }

        // Section 1b: 2 mark sets (1 Page covering gid 105, 1 Digest covering gid 700)
        pad8(&mut buf);
        let gdef_mark_sets_off = buf.len() as u32;
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        // MarkSet 0: Page with bias=100, bit 5 set (gid 105)
        let mut ms0 = [0u8; BAKED_MARK_SET_LEN];
        ms0[0] = LYTX_MARK_SET_KIND_PAGE;
        ms0[4..8].copy_from_slice(&100u32.to_le_bytes());
        ms0[8..16].copy_from_slice(&(1u64 << 5).to_le_bytes());
        buf.extend_from_slice(&ms0);
        // MarkSet 1: Digest for gid 700
        let mut ms1 = [0u8; BAKED_MARK_SET_LEN];
        ms1[0] = LYTX_MARK_SET_KIND_DIGEST;
        let m0 = 1u64 << ((700u32 >> 4) & 63);
        let m1 = 1u64 << (700u32 & 63);
        let m2 = 1u64 << ((700u32 >> 6) & 63);
        ms1[8..16].copy_from_slice(&m0.to_le_bytes());
        ms1[16..24].copy_from_slice(&m1.to_le_bytes());
        ms1[24..32].copy_from_slice(&m2.to_le_bytes());
        buf.extend_from_slice(&ms1);

        // Section 2a: 1 GSUB lookup, 1 subtable
        pad8(&mut buf);
        let gsub_lookups_off = buf.len() as u32;
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        let mut l0 = [0u8; BAKED_LOOKUP_LEN];
        l0[0..8].copy_from_slice(&11u64.to_le_bytes());
        l0[8..16].copy_from_slice(&22u64.to_le_bytes());
        l0[16..24].copy_from_slice(&33u64.to_le_bytes());
        l0[24..32].copy_from_slice(&44u64.to_le_bytes());
        l0[32..40].copy_from_slice(&55u64.to_le_bytes());
        l0[40..48].copy_from_slice(&66u64.to_le_bytes());
        l0[48..52].copy_from_slice(&0x0002_0010u32.to_le_bytes());
        l0[52..56].copy_from_slice(&0u32.to_le_bytes());
        l0[56..58].copy_from_slice(&1u16.to_le_bytes());
        l0[58] = LYTX_LOOKUP_FLAG_IS_REVERSED | LYTX_LOOKUP_FLAG_USES_CLASS_CACHE;
        l0[60..64].copy_from_slice(&0i32.to_le_bytes());
        buf.extend_from_slice(&l0);
        let mut s0 = [0u8; BAKED_SUBTABLE_LEN];
        s0[0..8].copy_from_slice(&11u64.to_le_bytes());
        s0[8..16].copy_from_slice(&22u64.to_le_bytes());
        s0[16..24].copy_from_slice(&33u64.to_le_bytes());
        s0[24..28].copy_from_slice(&128u32.to_le_bytes());
        s0[28] = 8;
        s0[29] = 1;
        buf.extend_from_slice(&s0);

        // Section 3: 2 ClassDefs (GSUB offset 64 Flat8, GPOS offset 32 Flat16)
        pad8(&mut buf);
        let class_defs_off = buf.len() as u32;
        let mut payload = Vec::new();
        // Entry 0: GSUB offset 64, start=10, len=3, Flat8 [1, 2, 3]
        let off0 = payload.len() as u32;
        payload.extend_from_slice(&[1u8, 2, 3]);
        // Align payload for u16
        if payload.len() % 2 != 0 {
            payload.push(0);
        }
        // Entry 1: GPOS offset 32, start=20, len=2, Flat16 [300, 400]
        let off1 = payload.len() as u32;
        payload.extend_from_slice(&300u16.to_le_bytes());
        payload.extend_from_slice(&400u16.to_le_bytes());

        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        // Entries sorted by key: 64 < (0x8000_0000 | 32)
        buf.extend_from_slice(&64u32.to_le_bytes());
        buf.extend_from_slice(&10u16.to_le_bytes());
        buf.extend_from_slice(&3u16.to_le_bytes());
        buf.extend_from_slice(&off0.to_le_bytes());
        buf.push(1);
        buf.extend_from_slice(&[0u8; 3]);

        buf.extend_from_slice(&(LYTX_CLASS_DEF_GPOS_BIT | 32u32).to_le_bytes());
        buf.extend_from_slice(&20u16.to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&off1.to_le_bytes());
        buf.push(2);
        buf.extend_from_slice(&[0u8; 3]);

        buf.extend_from_slice(&payload);
        pad8(&mut buf);

        // Patch header
        let flags = LYTX_FLAG_HAS_GDEF | LYTX_FLAG_HAS_GSUB_DIGESTS | LYTX_FLAG_HAS_CLASS_DEFS;
        buf[0..4].copy_from_slice(&LYTX_MAGIC.to_le_bytes());
        buf[4..6].copy_from_slice(&LYTX_VERSION.to_le_bytes());
        buf[6..8].copy_from_slice(&flags.to_le_bytes());
        buf[8..12].copy_from_slice(&1000u32.to_le_bytes());
        buf[12..16].copy_from_slice(&gdef_props_off.to_le_bytes());
        buf[16..20].copy_from_slice(&gdef_mark_sets_off.to_le_bytes());
        buf[20..24].copy_from_slice(&gsub_lookups_off.to_le_bytes());
        buf[24..28].copy_from_slice(&0u32.to_le_bytes());
        buf[28..32].copy_from_slice(&class_defs_off.to_le_bytes());
        buf[32..36].copy_from_slice(&LYTX_GDEF_FLAG_HAS_GLYPH_CLASSES.to_le_bytes());
        buf
    }

    #[test]
    fn roundtrip_all_sections() {
        let bytes = build_sample_lytx();
        let lytx = Lytx::read(FontData::new(&bytes)).unwrap();
        assert!(lytx.has_gdef());
        assert!(lytx.has_gdef_glyph_classes());
        assert!(lytx.has_gsub_digests());
        assert!(!lytx.has_gpos_digests());
        assert!(lytx.has_class_defs());
        assert_eq!(lytx.num_glyphs(), 1000);

        assert_eq!(lytx.gdef_glyph_props(0), 0);
        assert_eq!(lytx.gdef_glyph_props(1), 0x0002);
        assert_eq!(lytx.gdef_glyph_props(3), 0x0308);
        assert_eq!(lytx.gdef_glyph_props(99), 0);

        assert_eq!(lytx.mark_set_covers(0, 105), Some(true));
        assert_eq!(lytx.mark_set_covers(0, 104), Some(false));
        assert_eq!(lytx.mark_set_covers(1, 700), None); // digest hit -> fallback
        assert_eq!(lytx.mark_set_covers(1, 701), Some(false));
        assert_eq!(lytx.mark_set_covers(2, 105), Some(false));

        let lookup = lytx.lookup(true, 0).unwrap();
        assert_eq!(lookup.digest, [11, 22, 33]);
        assert_eq!(lookup.digest_second, [44, 55, 66]);
        assert_eq!(lookup.props, 0x0002_0010);
        assert!(lookup.is_reversed());
        assert!(lookup.uses_class_cache());
        assert_eq!(lookup.hot_subtable_index(), Some(0));

        let sub = lytx.subtable(true, 0).unwrap();
        assert_eq!(sub.digest, [11, 22, 33]);
        assert_eq!(sub.resolved_offset, 128);
        assert_eq!(sub.lookup_type, 8);
        assert_eq!(lytx.subtable_digest(true, 0), Some([11, 22, 33]));

        let cd0 = lytx.class_def(false, 64).unwrap();
        assert_eq!(cd0.get(9), 0);
        assert_eq!(cd0.get(10), 1);
        assert_eq!(cd0.get(12), 3);
        assert_eq!(cd0.get(13), 0);

        let cd1 = lytx.class_def(true, 32).unwrap();
        assert_eq!(cd1.get(20), 300);
        assert_eq!(cd1.get(21), 400);
        assert_eq!(cd1.get(22), 0);
        assert!(lytx.class_def(true, 64).is_none());
    }

    #[test]
    fn rejects_malformed_tables() {
        let valid = build_sample_lytx();
        assert!(Lytx::read(FontData::new(&valid[..16])).is_err());

        // Bad magic
        let mut bad = valid.clone();
        bad[0] ^= 0xFF;
        assert!(Lytx::read(FontData::new(&bad)).is_err());

        // Bad version
        let mut bad = valid.clone();
        bad[4..6].copy_from_slice(&2u16.to_le_bytes());
        assert!(Lytx::read(FontData::new(&bad)).is_err());

        // Unknown flag
        let mut bad = valid.clone();
        bad[6..8].copy_from_slice(&0x0080u16.to_le_bytes());
        assert!(Lytx::read(FontData::new(&bad)).is_err());

        // Misaligned section offset
        let mut bad = valid.clone();
        bad[12..16].copy_from_slice(&52u32.to_le_bytes());
        assert!(Lytx::read(FontData::new(&bad)).is_err());

        // Truncated payload
        let truncated = &valid[..valid.len() - 12];
        assert!(Lytx::read(FontData::new(truncated)).is_err());
    }
}
