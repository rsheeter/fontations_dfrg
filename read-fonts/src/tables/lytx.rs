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

/// Table version 1 supported by this reader (digests + GDEF + flat ClassDefs).
pub const LYTX_VERSION: u16 = 1;
/// Table version 2 supported by this reader (adds zero-copy subtable aux + flat coverages).
pub const LYTX_VERSION_2: u16 = 2;
/// Table version 3 supported by this reader (adds native-LE fast subtable descriptors + compact LE coverages).
pub const LYTX_VERSION_3: u16 = 3;

/// Byte length of the fixed `LYTX` v1 header (8-byte aligned).
pub const LYTX_HEADER_LEN: usize = 48;
/// Byte length of the fixed `LYTX` v2 header (8-byte aligned).
pub const LYTX_HEADER_V2_LEN: usize = 64;
/// Byte length of the fixed `LYTX` v3 header (8-byte aligned).
pub const LYTX_HEADER_V3_LEN: usize = 72;

/// Header flag: `GDEF` glyph properties and/or mark sets are present.
pub const LYTX_FLAG_HAS_GDEF: u16 = 1 << 0;
/// Header flag: `GSUB` lookup/subtable digest directory is present.
pub const LYTX_FLAG_HAS_GSUB_DIGESTS: u16 = 1 << 1;
/// Header flag: `GPOS` lookup/subtable digest directory is present.
pub const LYTX_FLAG_HAS_GPOS_DIGESTS: u16 = 1 << 2;
/// Header flag: deduplicated flat `ClassDef` section is present.
pub const LYTX_FLAG_HAS_CLASS_DEFS: u16 = 1 << 3;
/// Header flag (v2): zero-copy subtable auxiliary data and flat primary coverages are present.
pub const LYTX_FLAG_HAS_SUBTABLE_V2: u16 = 1 << 4;
/// Header flag (v3): native little-endian fast subtable descriptors are present.
pub const LYTX_FLAG_HAS_FAST_SUBTABLES_V3: u16 = 1 << 5;

const LYTX_ALL_FLAGS_V1: u16 = LYTX_FLAG_HAS_GDEF
    | LYTX_FLAG_HAS_GSUB_DIGESTS
    | LYTX_FLAG_HAS_GPOS_DIGESTS
    | LYTX_FLAG_HAS_CLASS_DEFS;

const LYTX_ALL_FLAGS_V2: u16 = LYTX_ALL_FLAGS_V1 | LYTX_FLAG_HAS_SUBTABLE_V2;
const LYTX_ALL_FLAGS_V3: u16 = LYTX_ALL_FLAGS_V2 | LYTX_FLAG_HAS_FAST_SUBTABLES_V3;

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
/// Byte length of one `BakedSubtableAux` record (8-byte aligned).
pub const BAKED_SUBTABLE_AUX_LEN: usize = 16;
/// Byte length of one `BakedCoverageEntry` record (8-byte aligned).
pub const BAKED_COVERAGE_ENTRY_LEN: usize = 16;
/// Byte length of one `BakedFastSubtable` record (8-byte aligned).
pub const BAKED_FAST_SUBTABLE_LEN: usize = 32;

/// `BakedCoverageEntry::kind`: flat little-endian `u16` coverage index array (`0xFFFF` = uncovered).
pub const LYTX_COVERAGE_KIND_FLAT16: u8 = 1;
/// `BakedCoverageEntry::kind`: 1-bit-per-glyph membership bitmap (for binary-membership coverages).
pub const LYTX_COVERAGE_KIND_BITMAP: u8 = 2;
/// `BakedCoverageEntry::kind` (v3): sorted little-endian `[u16]` glyph ID list (`span` = count).
pub const LYTX_COVERAGE_KIND_LIST16: u8 = 3;
/// `BakedCoverageEntry::kind` (v3): sorted little-endian `(start: u16, end: u16, start_cov_idx: u16)` ranges (`span` = range count).
pub const LYTX_COVERAGE_KIND_RANGE16: u8 = 4;

/// `BakedFastSubtable::kind`: fall back to `LYTX` v2 / raw OpenType subtable execution.
pub const FAST_KIND_FALLBACK: u8 = 0;
/// `SingleSubstFormat1`: `aux0 = delta as u32`.
pub const FAST_KIND_SINGLE_SUBST1: u8 = 1;
/// `SingleSubstFormat2`: `aux0 = payload_off` (`[u16]` LE), `aux1 = count`.
pub const FAST_KIND_SINGLE_SUBST2: u8 = 2;
/// `MultipleSubstFormat1`: `aux0 = seq_offsets_start`, `aux1 = seq_offsets_len`, `aux2 = subtable_base_off`.
pub const FAST_KIND_MULTIPLE_SUBST1: u8 = 3;
/// `LigatureSubstFormat1`: `aux0 = lig_offsets_start`, `aux1 = lig_offsets_len`, `aux2 = subtable_base_off`.
pub const FAST_KIND_LIGATURE_SUBST1: u8 = 4;
/// `ReverseChainSingleSubstFormat1`: `a = back_count`, `b = look_count`, `c = subst_count`,
/// `aux0 = cov_indices_off` (`[u16]` LE of `back + look`), `aux1 = subst_off` (`[u16]` LE).
pub const FAST_KIND_REVERSE_CHAIN_SUBST1: u8 = 5;
/// `SinglePosFormat1` (no device/var tables): `a = value_format`, `b = x_pos`, `c = y_pos`, `d = x_adv`, `aux0 = y_adv`.
pub const FAST_KIND_SINGLE_POS1: u8 = 6;
/// `SinglePosFormat2` (no device/var tables): `a = value_format`, `b = stride_i16s`, `aux0 = payload_off`, `aux1 = count`.
pub const FAST_KIND_SINGLE_POS2: u8 = 7;
/// `PairPosFormat1` kerning-only: `aux0 = pair_set_index_off` (`[(start: u32, len: u16, pad: u16)]`),
/// `aux1 = pair_records_off` (`[(second_gid: u16, x_adv: i16)]`), `aux2 = pair_set_count`.
pub const FAST_KIND_PAIR_KERN1: u8 = 8;
/// `PairPosFormat2` kerning-only: `a = class_def_0`, `b = class_def_1`, `c = class1_count`, `d = class2_count`, `aux0 = matrix_off` (`[i16]` LE).
pub const FAST_KIND_PAIR_KERN2: u8 = 9;
/// `SequenceContextFormat2` / `ChainedSequenceContextFormat2`: `flags = chained_bit`,
/// `a = class_def_0`, `b = class_def_1`, `c = class_def_2`, `aux0 = rule_sets_start`, `aux1 = rule_sets_len`, `aux2 = subtable_base_off`.
pub const FAST_KIND_CHAIN_CONTEXT2: u8 = 10;
/// `SequenceContextFormat3` / `ChainedSequenceContextFormat3`: `flags = chained_bit`,
/// `a = back_count`, `b = input_after_first_count`, `c = look_count`, `d = records_count`,
/// `aux0 = cov_indices_off` (`[u16]` LE of `back + input_after_first + look`), `aux1 = records_off_in_list_data`.
pub const FAST_KIND_CHAIN_CONTEXT3: u8 = 11;
/// `MarkBasePosFormat1`: `c = class_count`, `d = base_cov`, `aux0 = subtable_base_off`, `aux1 = mark_array_off`, `aux2 = base_array_off`.
pub const FAST_KIND_MARK_BASE_POS1: u8 = 12;
/// `MarkMarkPosFormat1`: `c = class_count`, `d = mark2_cov`, `aux0 = subtable_base_off`, `aux1 = mark1_array_off`, `aux2 = mark2_array_off`.
pub const FAST_KIND_MARK_MARK_POS1: u8 = 13;
/// `CursivePosFormat1`: `aux0 = subtable_base_off`, `aux1 = anchors_start`, `aux2 = anchors_len`.
pub const FAST_KIND_CURSIVE_POS1: u8 = 14;

/// Sentinel index meaning "none / not baked" for `u16` indices in `BakedSubtableAux`.
pub const LYTX_NO_INDEX: u16 = u16::MAX;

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

/// Per-subtable auxiliary indices and payload slice coordinates from `LYTX` v2 Section 4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BakedSubtableAux {
    /// Direct O(1) index into Section 5 `FlatCoverages` for primary coverage, or `LYTX_NO_INDEX`.
    pub primary_cov_idx: u16,
    /// Direct O(1) index into Section 3 `ClassDefs` #0 (`PairPos2/Kern2` class1, or `ChainCtx2` backtrack), or `LYTX_NO_INDEX`.
    pub class_def_0: u16,
    /// Direct O(1) index into Section 3 `ClassDefs` #1 (`PairPos2/Kern2` class2, or `ChainCtx2` input), or `LYTX_NO_INDEX`.
    pub class_def_1: u16,
    /// Direct O(1) index into Section 3 `ClassDefs` #2 (`ChainCtx2` lookahead), or `LYTX_NO_INDEX`.
    pub class_def_2: u16,
    /// Byte offset into Section 4 payload blob (8-byte aligned).
    pub payload_offset: u32,
    /// Number of payload items (`1` for `LigatureSubst1` seconds digest, `pair_sets.len()` for
    /// `PairPos1/Kern1` `pair_set_digests`, `rule_sets.len()` for `ChainContext2` `rule_set_digests`, `0` otherwise).
    pub payload_count: u32,
}

/// Zero-copy flat primary `Coverage` array view from `LYTX` v2 Section 5.
/// Native little-endian 32-byte fast subtable descriptor from `LYTX` v3 Section 6.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BakedFastSubtable {
    pub kind: u8,
    pub flags: u8,
    pub primary_cov: u16,
    pub a: u16,
    pub b: u16,
    pub c: u16,
    pub d: u16,
    pub aux0: u32,
    pub aux1: u32,
    pub aux2: u32,
    pub aux3: u32,
}

/// Zero-copy flat or compact native-LE `Coverage` view from `LYTX` v2/v3 Section 5.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BakedCoverage<'a> {
    /// Flat little-endian `u16` coverage indices starting at `start_gid` (`0xFFFF` = uncovered).
    Flat16 { start_gid: u32, bytes: &'a [u8] },
    /// 1-bit-per-glyph membership bitmap starting at `start_gid` for `span` glyphs.
    Bitmap {
        start_gid: u32,
        span: u32,
        bytes: &'a [u8],
    },
    /// Sorted little-endian `[u16]` glyph ID list (`count = bytes.len() / 2`).
    List16 { bytes: &'a [u8] },
    /// Sorted little-endian `(start: u16, end: u16, start_cov_idx: u16)` ranges (`count = bytes.len() / 6`).
    Range16 { bytes: &'a [u8] },
}

impl<'a> BakedCoverage<'a> {
    /// Returns the coverage index of `gid`.
    /// For `Bitmap`, returns `Some(0)` if covered (matching `CoverageCache::Binary`).
    #[inline(always)]
    pub fn get(&self, gid: u32) -> Option<u32> {
        match *self {
            Self::Flat16 { start_gid, bytes } => {
                let idx = gid.checked_sub(start_gid)? as usize;
                let off = idx.checked_mul(2)?;
                let b = bytes.get(off..off + 2)?;
                let v = u16::from_le_bytes([b[0], b[1]]);
                (v != u16::MAX).then_some(u32::from(v))
            }
            Self::Bitmap {
                start_gid,
                span,
                bytes,
            } => {
                let idx = gid.checked_sub(start_gid)?;
                if idx >= span {
                    return None;
                }
                let byte = *bytes.get((idx >> 3) as usize)?;
                ((byte & (1u8 << (idx & 7))) != 0).then_some(0)
            }
            Self::List16 { bytes } => {
                let target = u16::try_from(gid).ok()?;
                let count = bytes.len() / 2;
                if count <= 8 {
                    let mut i = 0;
                    while i < count {
                        let off = i * 2;
                        let g = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                        if g >= target {
                            return (g == target).then_some(i as u32);
                        }
                        i += 1;
                    }
                    return None;
                }
                let mut lo = 0usize;
                let mut hi = count;
                while lo < hi {
                    let mid = lo + ((hi - lo) >> 1);
                    let off = mid * 2;
                    let g = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                    if g < target {
                        lo = mid + 1;
                    } else if g > target {
                        hi = mid;
                    } else {
                        return Some(mid as u32);
                    }
                }
                None
            }
            Self::Range16 { bytes } => {
                let target = u16::try_from(gid).ok()?;
                let count = bytes.len() / 6;
                if count <= 4 {
                    let mut i = 0;
                    while i < count {
                        let off = i * 6;
                        let start = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                        if target < start {
                            return None;
                        }
                        let end = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]);
                        if target <= end {
                            let start_cov = u16::from_le_bytes([bytes[off + 4], bytes[off + 5]]);
                            return Some(u32::from(start_cov) + u32::from(target - start));
                        }
                        i += 1;
                    }
                    return None;
                }
                let mut lo = 0usize;
                let mut hi = count;
                while lo < hi {
                    let mid = lo + ((hi - lo) >> 1);
                    let off = mid * 6;
                    let start = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                    let end = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]);
                    if target < start {
                        hi = mid;
                    } else if target > end {
                        lo = mid + 1;
                    } else {
                        let start_cov = u16::from_le_bytes([bytes[off + 4], bytes[off + 5]]);
                        return Some(u32::from(start_cov) + u32::from(target - start));
                    }
                }
                None
            }
        }
    }

    /// Returns whether `gid` is covered.
    #[inline(always)]
    pub fn covers(&self, gid: u32) -> bool {
        self.get(gid).is_some()
    }
}

/// Validated zero-copy `LYTX` table.
#[derive(Clone, Copy, Debug, Yokeable)]
pub struct Lytx<'a> {
    version: u16,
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
    gsub_aux_bytes: Option<&'a [u8]>,
    gpos_aux_bytes: Option<&'a [u8]>,
    aux_payload_bytes: Option<&'a [u8]>,
    flat_cov_entries_bytes: Option<&'a [u8]>,
    flat_cov_count: u32,
    flat_cov_data_bytes: Option<&'a [u8]>,
    gsub_fast_bytes: Option<&'a [u8]>,
    gpos_fast_bytes: Option<&'a [u8]>,
    fast_payload_bytes: Option<&'a [u8]>,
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
        let header_len = match version {
            LYTX_VERSION => LYTX_HEADER_LEN,
            LYTX_VERSION_2 => LYTX_HEADER_V2_LEN,
            LYTX_VERSION_3 => LYTX_HEADER_V3_LEN,
            _ => return Err(ReadError::InvalidFormat(i64::from(version))),
        };
        if bytes.len() < header_len {
            return Err(ReadError::OutOfBounds);
        }
        let flags = read_u16_le(bytes, 6)?;
        let allowed_flags = match version {
            LYTX_VERSION => LYTX_ALL_FLAGS_V1,
            LYTX_VERSION_2 => LYTX_ALL_FLAGS_V2,
            LYTX_VERSION_3 => LYTX_ALL_FLAGS_V3,
            _ => unreachable!(),
        };
        if flags & !allowed_flags != 0 {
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
            return Err(ReadError::MalformedData(
                "LYTX reserved header fields must be 0",
            ));
        }
        let (subtable_aux_off, flat_coverages_off, fast_subtables_off) = if version >= LYTX_VERSION_2
        {
            let aux_off = read_u32_le(bytes, 48)? as usize;
            let cov_off = read_u32_le(bytes, 52)? as usize;
            let reserved3 = read_u32_le(bytes, 56)?;
            let reserved4 = read_u32_le(bytes, 60)?;
            if reserved3 != 0 || reserved4 != 0 {
                return Err(ReadError::MalformedData(
                    "LYTX v2 reserved header fields must be 0",
                ));
            }
            let fast_off = if version >= LYTX_VERSION_3 {
                let f = read_u32_le(bytes, 64)? as usize;
                let reserved5 = read_u32_le(bytes, 68)?;
                if reserved5 != 0 {
                    return Err(ReadError::MalformedData(
                        "LYTX v3 reserved header field must be 0",
                    ));
                }
                f
            } else {
                0
            };
            (aux_off, cov_off, fast_off)
        } else {
            (0, 0, 0)
        };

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

        // Section 4 (v2): per-subtable auxiliary data + payloads
        let (gsub_aux_bytes, gpos_aux_bytes, aux_payload_bytes) = if subtable_aux_off != 0 {
            validate_section_offset_with_header(subtable_aux_off, header_len, bytes.len())?;
            let gsub_aux_count = read_u32_le(bytes, subtable_aux_off)?;
            let gpos_aux_count = read_u32_le(bytes, subtable_aux_off + 4)?;
            let payload_len = read_u32_le(bytes, subtable_aux_off + 8)? as usize;
            let pad = read_u32_le(bytes, subtable_aux_off + 12)?;
            if pad != 0 {
                return Err(ReadError::MalformedData("LYTX subtable_aux pad must be 0"));
            }
            if gsub_aux_count != gsub_subtable_count || gpos_aux_count != gpos_subtable_count {
                return Err(ReadError::MalformedData(
                    "LYTX subtable_aux counts must match subtable counts",
                ));
            }
            let gsub_len = (gsub_aux_count as usize)
                .checked_mul(BAKED_SUBTABLE_AUX_LEN)
                .ok_or(ReadError::MalformedData("LYTX gsub_aux overflow"))?;
            let gpos_len = (gpos_aux_count as usize)
                .checked_mul(BAKED_SUBTABLE_AUX_LEN)
                .ok_or(ReadError::MalformedData("LYTX gpos_aux overflow"))?;
            let gsub_start = subtable_aux_off
                .checked_add(16)
                .ok_or(ReadError::OutOfBounds)?;
            let gsub_end = gsub_start
                .checked_add(gsub_len)
                .ok_or(ReadError::OutOfBounds)?;
            let gpos_end = gsub_end
                .checked_add(gpos_len)
                .ok_or(ReadError::OutOfBounds)?;
            let payload_end = gpos_end
                .checked_add(payload_len)
                .ok_or(ReadError::OutOfBounds)?;
            let gsub_slice = bytes
                .get(gsub_start..gsub_end)
                .ok_or(ReadError::OutOfBounds)?;
            let gpos_slice = bytes
                .get(gsub_end..gpos_end)
                .ok_or(ReadError::OutOfBounds)?;
            let payload_slice = bytes
                .get(gpos_end..payload_end)
                .ok_or(ReadError::OutOfBounds)?;
            (Some(gsub_slice), Some(gpos_slice), Some(payload_slice))
        } else {
            (None, None, None)
        };

        // Section 5 (v2): deduplicated flat primary Coverages
        let (flat_cov_entries_bytes, flat_cov_count, flat_cov_data_bytes) =
            if flat_coverages_off != 0 {
                validate_section_offset_with_header(flat_coverages_off, header_len, bytes.len())?;
                let count = read_u32_le(bytes, flat_coverages_off)?;
                let data_len = read_u32_le(bytes, flat_coverages_off + 4)? as usize;
                let entries_len = (count as usize)
                    .checked_mul(BAKED_COVERAGE_ENTRY_LEN)
                    .ok_or(ReadError::MalformedData("LYTX flat_cov count overflow"))?;
                let entries_start = flat_coverages_off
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
                // Validate each coverage entry's kind and payload bounds at load time.
                for i in 0..(count as usize) {
                    let off = i * BAKED_COVERAGE_ENTRY_LEN;
                    let data_offset = u32::from_le_bytes([
                        entries_slice[off],
                        entries_slice[off + 1],
                        entries_slice[off + 2],
                        entries_slice[off + 3],
                    ]) as usize;
                    let span = u32::from_le_bytes([
                        entries_slice[off + 8],
                        entries_slice[off + 9],
                        entries_slice[off + 10],
                        entries_slice[off + 11],
                    ]) as usize;
                    let kind = entries_slice[off + 12];
                    if entries_slice[off + 13] != 0
                        || entries_slice[off + 14] != 0
                        || entries_slice[off + 15] != 0
                    {
                        return Err(ReadError::MalformedData("LYTX flat_cov entry pad must be 0"));
                    }
                    let byte_len = match kind {
                        LYTX_COVERAGE_KIND_FLAT16 => span
                            .checked_mul(2)
                            .ok_or(ReadError::MalformedData("LYTX flat_cov16 len overflow"))?,
                        LYTX_COVERAGE_KIND_BITMAP => span.div_ceil(8),
                        LYTX_COVERAGE_KIND_LIST16 if version >= LYTX_VERSION_3 => span
                            .checked_mul(2)
                            .ok_or(ReadError::MalformedData("LYTX list16 len overflow"))?,
                        LYTX_COVERAGE_KIND_RANGE16 if version >= LYTX_VERSION_3 => span
                            .checked_mul(6)
                            .ok_or(ReadError::MalformedData("LYTX range16 len overflow"))?,
                        _ => {
                            return Err(ReadError::MalformedData("LYTX flat_cov unknown kind"));
                        }
                    };
                    let end = data_offset
                        .checked_add(byte_len)
                        .ok_or(ReadError::OutOfBounds)?;
                    if end > data_len {
                        return Err(ReadError::OutOfBounds);
                    }
                }
                (Some(entries_slice), count, Some(data_slice))
            } else {
                (None, 0, None)
            };

        if (flags & LYTX_FLAG_HAS_SUBTABLE_V2) != 0 && gsub_aux_bytes.is_none() {
            return Err(ReadError::MalformedData(
                "LYTX HAS_SUBTABLE_V2 set without section",
            ));
        }

        // Section 6 (v3): native-LE fast subtable descriptors + payload blob
        let (gsub_fast_bytes, gpos_fast_bytes, fast_payload_bytes) = if fast_subtables_off != 0 {
            validate_section_offset_with_header(fast_subtables_off, header_len, bytes.len())?;
            let gsub_fast_count = read_u32_le(bytes, fast_subtables_off)?;
            let gpos_fast_count = read_u32_le(bytes, fast_subtables_off + 4)?;
            let payload_len = read_u32_le(bytes, fast_subtables_off + 8)? as usize;
            let pad = read_u32_le(bytes, fast_subtables_off + 12)?;
            if pad != 0 {
                return Err(ReadError::MalformedData("LYTX fast_subtables pad must be 0"));
            }
            if gsub_fast_count != gsub_subtable_count || gpos_fast_count != gpos_subtable_count {
                return Err(ReadError::MalformedData(
                    "LYTX fast_subtables counts must match subtable counts",
                ));
            }
            let gsub_len = (gsub_fast_count as usize)
                .checked_mul(BAKED_FAST_SUBTABLE_LEN)
                .ok_or(ReadError::MalformedData("LYTX gsub_fast overflow"))?;
            let gpos_len = (gpos_fast_count as usize)
                .checked_mul(BAKED_FAST_SUBTABLE_LEN)
                .ok_or(ReadError::MalformedData("LYTX gpos_fast overflow"))?;
            let gsub_start = fast_subtables_off
                .checked_add(16)
                .ok_or(ReadError::OutOfBounds)?;
            let gsub_end = gsub_start
                .checked_add(gsub_len)
                .ok_or(ReadError::OutOfBounds)?;
            let gpos_end = gsub_end
                .checked_add(gpos_len)
                .ok_or(ReadError::OutOfBounds)?;
            let payload_end = gpos_end
                .checked_add(payload_len)
                .ok_or(ReadError::OutOfBounds)?;
            let gsub_slice = bytes
                .get(gsub_start..gsub_end)
                .ok_or(ReadError::OutOfBounds)?;
            let gpos_slice = bytes
                .get(gsub_end..gpos_end)
                .ok_or(ReadError::OutOfBounds)?;
            let payload_slice = bytes
                .get(gpos_end..payload_end)
                .ok_or(ReadError::OutOfBounds)?;
            (Some(gsub_slice), Some(gpos_slice), Some(payload_slice))
        } else {
            (None, None, None)
        };
        if (flags & LYTX_FLAG_HAS_FAST_SUBTABLES_V3) != 0 && gsub_fast_bytes.is_none() {
            return Err(ReadError::MalformedData(
                "LYTX HAS_FAST_SUBTABLES_V3 set without section",
            ));
        }

        Ok(Self {
            version,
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
            gsub_aux_bytes,
            gpos_aux_bytes,
            aux_payload_bytes,
            flat_cov_entries_bytes,
            flat_cov_count,
            flat_cov_data_bytes,
            gsub_fast_bytes,
            gpos_fast_bytes,
            fast_payload_bytes,
        })
    }
}

impl<'a> Lytx<'a> {
    /// Table version (`1` or `2`).
    #[inline]
    pub const fn version(&self) -> u16 {
        self.version
    }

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

    /// Whether `LYTX` v2 zero-copy subtable auxiliary sections are present.
    #[inline]
    pub const fn has_subtable_v2(&self) -> bool {
        (self.flags & LYTX_FLAG_HAS_SUBTABLE_V2) != 0
            && self.gsub_aux_bytes.is_some()
            && self.gpos_aux_bytes.is_some()
            && self.aux_payload_bytes.is_some()
    }

    /// Whether `LYTX` v3 native-LE fast subtable descriptors are present.
    #[inline]
    pub const fn has_fast_subtables_v3(&self) -> bool {
        (self.flags & LYTX_FLAG_HAS_FAST_SUBTABLES_V3) != 0
            && self.gsub_fast_bytes.is_some()
            && self.gpos_fast_bytes.is_some()
            && self.fast_payload_bytes.is_some()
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

    /// Fast inline read of a lookup's 24-byte `SetDigest` masks (first glyph).
    #[inline(always)]
    pub fn lookup_digest(&self, is_subst: bool, index: u16) -> Option<[u64; 3]> {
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
        let rec = &bytes[off..off + 24];
        Some([
            read_u64_le_unchecked(rec, 0),
            read_u64_le_unchecked(rec, 8),
            read_u64_le_unchecked(rec, 16),
        ])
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
    /// Direct `O(1)` lookup of a baked flat `ClassDef` by its Section 3 index.
    #[inline(always)]
    pub fn class_def_by_index(&self, index: u16) -> Option<BakedClassDef<'a>> {
        if index == LYTX_NO_INDEX || u32::from(index) >= self.class_def_count {
            return None;
        }
        let entries = self.class_def_entries_bytes?;
        let data = self.class_def_data_bytes?;
        let off = (index as usize) * BAKED_CLASS_DEF_ENTRY_LEN;
        let start_gid = u16::from_le_bytes([entries[off + 4], entries[off + 5]]);
        let len = u16::from_le_bytes([entries[off + 6], entries[off + 7]]) as usize;
        let data_offset = u32::from_le_bytes([
            entries[off + 8],
            entries[off + 9],
            entries[off + 10],
            entries[off + 11],
        ]) as usize;
        let width = entries[off + 12];
        match width {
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
        }
    }

    /// Reads the `LYTX` v2 `BakedSubtableAux` record at `index` for `GSUB` or `GPOS`.
    #[inline(always)]
    pub fn subtable_aux(&self, is_subst: bool, index: u32) -> Option<BakedSubtableAux> {
        let (bytes, count) = if is_subst {
            (self.gsub_aux_bytes?, self.gsub_subtable_count)
        } else {
            (self.gpos_aux_bytes?, self.gpos_subtable_count)
        };
        if index >= count {
            return None;
        }
        let off = (index as usize) * BAKED_SUBTABLE_AUX_LEN;
        let rec = &bytes[off..off + BAKED_SUBTABLE_AUX_LEN];
        Some(BakedSubtableAux {
            primary_cov_idx: u16::from_le_bytes([rec[0], rec[1]]),
            class_def_0: u16::from_le_bytes([rec[2], rec[3]]),
            class_def_1: u16::from_le_bytes([rec[4], rec[5]]),
            class_def_2: u16::from_le_bytes([rec[6], rec[7]]),
            payload_offset: u32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]),
            payload_count: u32::from_le_bytes([rec[12], rec[13], rec[14], rec[15]]),
        })
    }

    /// Returns a bounds-checked slice from Section 4's auxiliary payload blob.
    #[inline(always)]
    pub fn subtable_aux_payload(&self, offset: u32, byte_len: usize) -> Option<&'a [u8]> {
        let payload = self.aux_payload_bytes?;
        let start = offset as usize;
        let end = start.checked_add(byte_len)?;
        payload.get(start..end)
    }

    /// Number of deduplicated flat primary `Coverage` entries in Section 5.
    #[inline]
    pub const fn flat_coverage_count(&self) -> u32 {
        self.flat_cov_count
    }

    /// Direct `O(1)` lookup of a baked flat primary `Coverage` by its Section 5 index.
    #[inline(always)]
    pub fn flat_coverage(&self, index: u16) -> Option<BakedCoverage<'a>> {
        if index == LYTX_NO_INDEX || u32::from(index) >= self.flat_cov_count {
            return None;
        }
        let entries = self.flat_cov_entries_bytes?;
        let data = self.flat_cov_data_bytes?;
        let off = (index as usize) * BAKED_COVERAGE_ENTRY_LEN;
        let data_offset = u32::from_le_bytes([
            entries[off],
            entries[off + 1],
            entries[off + 2],
            entries[off + 3],
        ]) as usize;
        let start_gid = u32::from_le_bytes([
            entries[off + 4],
            entries[off + 5],
            entries[off + 6],
            entries[off + 7],
        ]);
        let span = u32::from_le_bytes([
            entries[off + 8],
            entries[off + 9],
            entries[off + 10],
            entries[off + 11],
        ]);
        let kind = entries[off + 12];
        match kind {
            LYTX_COVERAGE_KIND_FLAT16 => {
                let byte_len = (span as usize).checked_mul(2)?;
                let end = data_offset.checked_add(byte_len)?;
                Some(BakedCoverage::Flat16 {
                    start_gid,
                    bytes: data.get(data_offset..end)?,
                })
            }
            LYTX_COVERAGE_KIND_BITMAP => {
                let byte_len = (span as usize).div_ceil(8);
                let end = data_offset.checked_add(byte_len)?;
                Some(BakedCoverage::Bitmap {
                    start_gid,
                    span,
                    bytes: data.get(data_offset..end)?,
                })
            }
            LYTX_COVERAGE_KIND_LIST16 => {
                let byte_len = (span as usize).checked_mul(2)?;
                let end = data_offset.checked_add(byte_len)?;
                Some(BakedCoverage::List16 {
                    bytes: data.get(data_offset..end)?,
                })
            }
            LYTX_COVERAGE_KIND_RANGE16 => {
                let byte_len = (span as usize).checked_mul(6)?;
                let end = data_offset.checked_add(byte_len)?;
                Some(BakedCoverage::Range16 {
                    bytes: data.get(data_offset..end)?,
                })
            }
            _ => None,
        }
    }

    /// Reads the `LYTX` v3 `BakedFastSubtable` record at `index` for `GSUB` or `GPOS`.
    #[inline(always)]
    pub fn fast_subtable(&self, is_subst: bool, index: u32) -> Option<BakedFastSubtable> {
        let (bytes, count) = if is_subst {
            (self.gsub_fast_bytes?, self.gsub_subtable_count)
        } else {
            (self.gpos_fast_bytes?, self.gpos_subtable_count)
        };
        if index >= count {
            return None;
        }
        let off = (index as usize) * BAKED_FAST_SUBTABLE_LEN;
        let rec = &bytes[off..off + BAKED_FAST_SUBTABLE_LEN];
        Some(BakedFastSubtable {
            kind: rec[0],
            flags: rec[1],
            primary_cov: u16::from_le_bytes([rec[2], rec[3]]),
            a: u16::from_le_bytes([rec[4], rec[5]]),
            b: u16::from_le_bytes([rec[6], rec[7]]),
            c: u16::from_le_bytes([rec[8], rec[9]]),
            d: u16::from_le_bytes([rec[10], rec[11]]),
            aux0: u32::from_le_bytes([rec[12], rec[13], rec[14], rec[15]]),
            aux1: u32::from_le_bytes([rec[16], rec[17], rec[18], rec[19]]),
            aux2: u32::from_le_bytes([rec[20], rec[21], rec[22], rec[23]]),
            aux3: u32::from_le_bytes([rec[24], rec[25], rec[26], rec[27]]),
        })
    }

    /// Returns a bounds-checked slice from Section 6's native-LE fast subtable payload blob.
    #[inline(always)]
    pub fn fast_payload(&self, offset: u32, byte_len: usize) -> Option<&'a [u8]> {
        let payload = self.fast_payload_bytes?;
        let start = offset as usize;
        let end = start.checked_add(byte_len)?;
        payload.get(start..end)
    }
}

#[inline]
fn validate_section_offset(offset: usize, total_len: usize) -> Result<(), ReadError> {
    validate_section_offset_with_header(offset, LYTX_HEADER_LEN, total_len)
}

#[inline]
fn validate_section_offset_with_header(
    offset: usize,
    header_len: usize,
    total_len: usize,
) -> Result<(), ReadError> {
    if offset < header_len || (offset & 7) != 0 {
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
        bad[4..6].copy_from_slice(&3u16.to_le_bytes());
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

    #[test]
    fn v2_roundtrip_and_malformed_bounds() {
        let mut buf = vec![0u8; LYTX_HEADER_V2_LEN];
        buf[0..4].copy_from_slice(&LYTX_MAGIC.to_le_bytes());
        buf[4..6].copy_from_slice(&LYTX_VERSION_2.to_le_bytes());
        let flags = LYTX_FLAG_HAS_GSUB_DIGESTS | LYTX_FLAG_HAS_SUBTABLE_V2;
        buf[6..8].copy_from_slice(&flags.to_le_bytes());
        buf[8..12].copy_from_slice(&100u32.to_le_bytes());

        // Section 2a: 1 GSUB lookup, 1 GSUB subtable
        let gsub_off = buf.len() as u32;
        buf[20..24].copy_from_slice(&gsub_off.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes()); // lookup_count
        buf.extend_from_slice(&1u32.to_le_bytes()); // subtable_count
        // 1 BakedLookup (64B)
        let mut lrec = [0u8; BAKED_LOOKUP_LEN];
        lrec[56..58].copy_from_slice(&1u16.to_le_bytes()); // subtable_count=1
        lrec[60..64].copy_from_slice(&(-1i32).to_le_bytes());
        buf.extend_from_slice(&lrec);
        // 1 BakedSubtable (32B)
        let mut srec = [0u8; BAKED_SUBTABLE_LEN];
        srec[0..8].copy_from_slice(&0xAAu64.to_le_bytes());
        srec[24..28].copy_from_slice(&128u32.to_le_bytes());
        srec[28] = 4; // LigatureSubst
        buf.extend_from_slice(&srec);

        // Section 4: SubtableAux (1 GSUB aux, 0 GPOS aux, 24B payload)
        let aux_off = buf.len() as u32;
        buf[48..52].copy_from_slice(&aux_off.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes()); // gsub_aux_count
        buf.extend_from_slice(&0u32.to_le_bytes()); // gpos_aux_count
        buf.extend_from_slice(&24u32.to_le_bytes()); // payload_len
        buf.extend_from_slice(&0u32.to_le_bytes()); // pad
        // 1 BakedSubtableAux (16B)
        buf.extend_from_slice(&0u16.to_le_bytes()); // primary_cov_idx = 0
        buf.extend_from_slice(&LYTX_NO_INDEX.to_le_bytes());
        buf.extend_from_slice(&LYTX_NO_INDEX.to_le_bytes());
        buf.extend_from_slice(&LYTX_NO_INDEX.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // payload_offset
        buf.extend_from_slice(&1u32.to_le_bytes()); // payload_count
        // 24B payload ([u64; 3])
        buf.extend_from_slice(&111u64.to_le_bytes());
        buf.extend_from_slice(&222u64.to_le_bytes());
        buf.extend_from_slice(&333u64.to_le_bytes());

        // Section 5: FlatCoverages (2 entries: Flat16 and Bitmap)
        let cov_off = buf.len() as u32;
        buf[52..56].copy_from_slice(&cov_off.to_le_bytes());
        let mut cov_data = Vec::new();
        // Entry 0: Flat16, start_gid=10, span=3 -> [0, 0xFFFF, 1]
        let off0 = cov_data.len() as u32;
        cov_data.extend_from_slice(&0u16.to_le_bytes());
        cov_data.extend_from_slice(&u16::MAX.to_le_bytes());
        cov_data.extend_from_slice(&1u16.to_le_bytes());
        // Entry 1: Bitmap, start_gid=20, span=10 -> bits 0 and 9 set
        let off1 = cov_data.len() as u32;
        cov_data.push(0b0000_0001);
        cov_data.push(0b0000_0010);
        while cov_data.len() % 8 != 0 {
            cov_data.push(0);
        }
        buf.extend_from_slice(&2u32.to_le_bytes()); // count
        buf.extend_from_slice(&(cov_data.len() as u32).to_le_bytes());
        // Entry 0
        buf.extend_from_slice(&off0.to_le_bytes());
        buf.extend_from_slice(&10u32.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&[LYTX_COVERAGE_KIND_FLAT16, 0, 0, 0]);
        // Entry 1
        buf.extend_from_slice(&off1.to_le_bytes());
        buf.extend_from_slice(&20u32.to_le_bytes());
        buf.extend_from_slice(&10u32.to_le_bytes());
        buf.extend_from_slice(&[LYTX_COVERAGE_KIND_BITMAP, 0, 0, 0]);
        buf.extend_from_slice(&cov_data);

        let lytx = Lytx::read(FontData::new(&buf)).expect("valid v2 LYTX");
        assert_eq!(lytx.version(), LYTX_VERSION_2);
        assert!(lytx.has_subtable_v2());
        let aux = lytx.subtable_aux(true, 0).unwrap();
        assert_eq!(aux.primary_cov_idx, 0);
        assert_eq!(aux.payload_count, 1);
        assert_eq!(lytx.subtable_aux_payload(0, 24).unwrap().len(), 24);

        let c0 = lytx.flat_coverage(0).unwrap();
        assert_eq!(c0.get(9), None);
        assert_eq!(c0.get(10), Some(0));
        assert_eq!(c0.get(11), None);
        assert_eq!(c0.get(12), Some(1));
        assert_eq!(c0.get(13), None);

        let c1 = lytx.flat_coverage(1).unwrap();
        assert_eq!(c1.get(19), None);
        assert_eq!(c1.get(20), Some(0));
        assert_eq!(c1.get(21), None);
        assert_eq!(c1.get(29), Some(0));
        assert_eq!(c1.get(30), None);

        // Malformed: mismatched aux count
        let mut bad = buf.clone();
        bad[aux_off as usize..aux_off as usize + 4].copy_from_slice(&2u32.to_le_bytes());
        assert!(Lytx::read(FontData::new(&bad)).is_err());

        // Malformed: flat_cov out-of-bounds span
        let mut bad = buf.clone();
        let entry0_span_off = cov_off as usize + 8 + 8;
        bad[entry0_span_off..entry0_span_off + 4].copy_from_slice(&9999u32.to_le_bytes());
        assert!(Lytx::read(FontData::new(&bad)).is_err());

        // Malformed: unknown coverage kind
        let mut bad = buf.clone();
        bad[cov_off as usize + 8 + 12] = 99;
        assert!(Lytx::read(FontData::new(&bad)).is_err());
    }

    #[test]
    fn v3_roundtrip_and_malformed_bounds() {
        let mut buf = vec![0u8; LYTX_HEADER_V3_LEN];
        let flags = LYTX_FLAG_HAS_GSUB_DIGESTS
            | LYTX_FLAG_HAS_SUBTABLE_V2
            | LYTX_FLAG_HAS_FAST_SUBTABLES_V3;
        buf[0..4].copy_from_slice(&LYTX_MAGIC.to_le_bytes());
        buf[4..6].copy_from_slice(&LYTX_VERSION_3.to_le_bytes());
        buf[6..8].copy_from_slice(&flags.to_le_bytes());
        buf[8..12].copy_from_slice(&100u32.to_le_bytes());

        // Section 2a: 1 GSUB lookup, 1 subtable
        pad8(&mut buf);
        let gsub_off = buf.len() as u32;
        buf[20..24].copy_from_slice(&gsub_off.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        let mut lk = [0u8; BAKED_LOOKUP_LEN];
        lk[0..8].copy_from_slice(&0x1234_5678u64.to_le_bytes());
        lk[56..58].copy_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&lk);
        buf.extend_from_slice(&[0u8; BAKED_SUBTABLE_LEN]);

        // Section 4: SubtableAux (1 gsub, 0 gpos, 0 payload)
        pad8(&mut buf);
        let aux_off = buf.len() as u32;
        buf[48..52].copy_from_slice(&aux_off.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&[0u8; BAKED_SUBTABLE_AUX_LEN]);

        // Section 5: List16 ([5, 12, 40]) + Range16 ([(10, 12, 0), (30, 31, 3)])
        pad8(&mut buf);
        let cov_off = buf.len() as u32;
        buf[52..56].copy_from_slice(&cov_off.to_le_bytes());
        let mut cov_data = Vec::new();
        let off0 = cov_data.len() as u32;
        for g in [5u16, 12, 40] {
            cov_data.extend_from_slice(&g.to_le_bytes());
        }
        let off1 = cov_data.len() as u32;
        for &(s, e, idx) in &[(10u16, 12u16, 0u16), (30, 31, 3)] {
            cov_data.extend_from_slice(&s.to_le_bytes());
            cov_data.extend_from_slice(&e.to_le_bytes());
            cov_data.extend_from_slice(&idx.to_le_bytes());
        }
        pad8(&mut cov_data);
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&(cov_data.len() as u32).to_le_bytes());
        buf.extend_from_slice(&off0.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&[LYTX_COVERAGE_KIND_LIST16, 0, 0, 0]);
        buf.extend_from_slice(&off1.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&[LYTX_COVERAGE_KIND_RANGE16, 0, 0, 0]);
        buf.extend_from_slice(&cov_data);

        // Section 6: FastSubtables (1 gsub, 0 gpos, 8B payload)
        pad8(&mut buf);
        let fast_off = buf.len() as u32;
        buf[64..68].copy_from_slice(&fast_off.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        let mut fast = [0u8; BAKED_FAST_SUBTABLE_LEN];
        fast[0] = FAST_KIND_SINGLE_SUBST1;
        fast[2..4].copy_from_slice(&0u16.to_le_bytes());
        fast[12..16].copy_from_slice(&(-3i32 as u32).to_le_bytes());
        buf.extend_from_slice(&fast);
        buf.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);

        let lytx = Lytx::read(FontData::new(&buf)).expect("valid v3 LYTX");
        assert_eq!(lytx.version(), LYTX_VERSION_3);
        assert!(lytx.has_fast_subtables_v3());
        assert_eq!(lytx.lookup_digest(true, 0), Some([0x1234_5678, 0, 0]));

        let c0 = lytx.flat_coverage(0).unwrap();
        assert_eq!(c0.get(5), Some(0));
        assert_eq!(c0.get(12), Some(1));
        assert_eq!(c0.get(40), Some(2));
        assert_eq!(c0.get(13), None);

        let c1 = lytx.flat_coverage(1).unwrap();
        assert_eq!(c1.get(9), None);
        assert_eq!(c1.get(10), Some(0));
        assert_eq!(c1.get(12), Some(2));
        assert_eq!(c1.get(30), Some(3));
        assert_eq!(c1.get(31), Some(4));
        assert_eq!(c1.get(32), None);

        let fs = lytx.fast_subtable(true, 0).unwrap();
        assert_eq!(fs.kind, FAST_KIND_SINGLE_SUBST1);
        assert_eq!(fs.aux0 as i32, -3);
        assert_eq!(lytx.fast_payload(0, 8).unwrap(), &[1, 2, 3, 4, 5, 6, 7, 8]);

        // Malformed: mismatched fast subtable count
        let mut bad = buf.clone();
        bad[fast_off as usize..fast_off as usize + 4].copy_from_slice(&2u32.to_le_bytes());
        assert!(Lytx::read(FontData::new(&bad)).is_err());

        // Malformed: non-zero v3 reserved field
        let mut bad = buf.clone();
        bad[68..72].copy_from_slice(&1u32.to_le_bytes());
        assert!(Lytx::read(FontData::new(&bad)).is_err());
    }
}
