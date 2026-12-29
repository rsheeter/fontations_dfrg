//! Experimental `KRNX` (zero-copy flat kerning matrix & fused simple-Latin layout) table.
//!
//! Stores little-endian, 8-byte-aligned, O(1)-validated zero-copy structures so
//! shapers can `mmap` and share them across processes with zero heap allocation:
//! - Section 1: Unified flat kerning matrix (`i16[class1 * num_class2 + class2]`)
//!   with flat `u8`/`u16` class maps (merging split `PairPosFormat2` subtables).
//! - Section 2: Compact sorted `PairPosFormat1` exception overrides
//!   (`[(second_gid: u16, x_adv: i16)]` indexed by O(1) prefix-sum table).
//! - Section 3: Flat simple-Latin `liga` rules (native LE `u16` streams) + O(1)
//!   `liga_first` bitmap.
//! - Section 4: Prefix-trimmed flat `GDEF` glyph class array (`[u8]`).
//! - Section 5: `unsafe_glyphs` bitset (`[u64]`) certifying exact equivalence of
//!   the fused simple-Latin single-pass fast path.

use crate::{FontData, FontRead, ReadArgs, ReadError, TopLevelTable};
use types::Tag;
use yoke::Yokeable;

/// Magic number at offset 0 of `KRNX` (`"KRNX"`).
pub const KRNX_MAGIC: u32 = 0x4B52_4E58;
/// Table format version 1.
pub const KRNX_VERSION: u16 = 1;
/// Fixed header length in bytes (8-byte aligned).
pub const KRNX_HEADER_LEN: usize = 64;

/// Header flag: Section 1 (flat kerning class matrix) is present.
pub const KRNX_FLAG_HAS_KERN_MATRIX: u16 = 1 << 0;
/// Header flag: Section 2 (PairPosFormat1 exception overrides) is present.
pub const KRNX_FLAG_HAS_EXCEPTIONS: u16 = 1 << 1;
/// Header flag: Section 3 + 5 (fused simple-Latin fast path) is present.
pub const KRNX_FLAG_HAS_FUSED_LATIN: u16 = 1 << 2;
/// Header flag: Section 4 (flat GDEF glyph classes) is present.
pub const KRNX_FLAG_HAS_GDEF_CLASSES: u16 = 1 << 3;

const KRNX_ALL_FLAGS: u16 = KRNX_FLAG_HAS_KERN_MATRIX
    | KRNX_FLAG_HAS_EXCEPTIONS
    | KRNX_FLAG_HAS_FUSED_LATIN
    | KRNX_FLAG_HAS_GDEF_CLASSES;

/// Extended flag bit 0: underlying GPOS PairPos has `X_ADVANCE_DEVICE` / variation deltas,
/// so `KRNX` kerning is valid only at default variation coordinates (`ot.var_store().is_none()`).
pub const KRNX_EXT_HAS_VAR_DELTAS: u32 = 1 << 0;
/// Extended flag bit 1: kerning was flattened from legacy `kern` table.
pub const KRNX_EXT_FROM_LEGACY_KERN: u32 = 1 << 1;

/// Sentinel lookup index when no GPOS `kern` lookup is replaced.
pub const KRNX_NO_LOOKUP: u16 = u16::MAX;

/// Fixed length of the Section 1 (flat kern matrix) sub-header.
pub const KRNX_MATRIX_HDR_LEN: usize = 32;
/// Fixed length of the Section 2 (exception overrides) sub-header.
pub const KRNX_EXC_HDR_LEN: usize = 24;
/// Fixed length of the Section 3 (flat ligatures) sub-header.
pub const KRNX_LIGA_HDR_LEN: usize = 24;

#[inline(always)]
fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, ReadError> {
    let b = bytes.get(off..off + 2).ok_or(ReadError::OutOfBounds)?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

#[inline(always)]
fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, ReadError> {
    let b = bytes.get(off..off + 4).ok_or(ReadError::OutOfBounds)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

#[derive(Clone, Copy, Debug, Default)]
struct MatrixMeta {
    c1_start: u16,
    c1_len: u16,
    c1_is_u16: bool,
    c2_is_u16: bool,
    c2_start: u16,
    c2_len: u16,
    num_class1: u16,
    num_class2: u16,
    c1_off: usize,
    c2_off: usize,
    matrix_off: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct ExcMeta {
    start_gid: u16,
    span: u16,
    total_pairs: u32,
    index_off: usize,
    pairs_off: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct LigaMeta {
    start_gid: u16,
    span: u16,
    #[allow(dead_code)]
    max_comps: u16,
    index_off: usize,
    rules_off: usize,
    rules_bytes: usize,
}

/// Zero-copy reader for the experimental `KRNX` table.
#[derive(Clone, Copy, Debug, Yokeable)]
pub struct Krnx<'a> {
    data: &'a [u8],
    flags: u16,
    flags_ext: u32,
    num_glyphs: u32,
    kern_lookup_index: u16,
    kern_lookup_flags: u16,
    matrix: MatrixMeta,
    exc: ExcMeta,
    liga: LigaMeta,
    gdef_classes_off: usize,
    gdef_classes_len: usize,
    unsafe_glyphs_off: usize,
    unsafe_glyphs_words: usize,
    liga_first_off: usize,
    liga_first_words: usize,
}

impl TopLevelTable for Krnx<'_> {
    const TAG: Tag = Tag::new(b"KRNX");
}

impl ReadArgs for Krnx<'_> {
    type Args = ();
}

impl<'a> FontRead<'a> for Krnx<'a> {
    fn read_with_args(data: FontData<'a>, _args: ()) -> Result<Self, ReadError> {
        let bytes = data.as_bytes();
        if bytes.len() < KRNX_HEADER_LEN {
            return Err(ReadError::OutOfBounds);
        }
        let magic = read_u32_le(bytes, 0)?;
        if magic != KRNX_MAGIC {
            return Err(ReadError::MalformedData("invalid KRNX magic"));
        }
        let version = read_u16_le(bytes, 4)?;
        if version != KRNX_VERSION {
            return Err(ReadError::InvalidFormat(i64::from(version)));
        }
        let flags = read_u16_le(bytes, 6)?;
        if (flags & !KRNX_ALL_FLAGS) != 0 {
            return Err(ReadError::MalformedData("unknown KRNX flags"));
        }
        let num_glyphs = read_u32_le(bytes, 8)?;
        let kern_lookup_index = read_u16_le(bytes, 12)?;
        let kern_lookup_flags = read_u16_le(bytes, 14)?;
        let kern_section_off = read_u32_le(bytes, 16)? as usize;
        let exc_section_off = read_u32_le(bytes, 20)? as usize;
        let liga_section_off = read_u32_le(bytes, 24)? as usize;
        let gdef_classes_off = read_u32_le(bytes, 28)? as usize;
        let gdef_classes_len = read_u32_le(bytes, 32)? as usize;
        let unsafe_glyphs_off = read_u32_le(bytes, 36)? as usize;
        let unsafe_glyphs_words = read_u32_le(bytes, 40)? as usize;
        let liga_first_off = read_u32_le(bytes, 44)? as usize;
        let liga_first_words = read_u32_le(bytes, 48)? as usize;
        let flags_ext = read_u32_le(bytes, 60)?;

        let mut matrix = MatrixMeta::default();
        if (flags & KRNX_FLAG_HAS_KERN_MATRIX) != 0 {
            if kern_section_off % 8 != 0 || kern_section_off + KRNX_MATRIX_HDR_LEN > bytes.len() {
                return Err(ReadError::OutOfBounds);
            }
            let c1_start = read_u16_le(bytes, kern_section_off)?;
            let c1_len = read_u16_le(bytes, kern_section_off + 2)?;
            let c1_is_u16 = bytes[kern_section_off + 4] != 0;
            let c2_is_u16 = bytes[kern_section_off + 5] != 0;
            let c2_start = read_u16_le(bytes, kern_section_off + 8)?;
            let c2_len = read_u16_le(bytes, kern_section_off + 10)?;
            let num_class1 = read_u16_le(bytes, kern_section_off + 12)?;
            let num_class2 = read_u16_le(bytes, kern_section_off + 14)?;
            let c1_off = read_u32_le(bytes, kern_section_off + 16)? as usize;
            let c2_off = read_u32_le(bytes, kern_section_off + 20)? as usize;
            let matrix_off = read_u32_le(bytes, kern_section_off + 24)? as usize;

            let c1_bytes = (c1_len as usize) * if c1_is_u16 { 2 } else { 1 };
            let c2_bytes = (c2_len as usize) * if c2_is_u16 { 2 } else { 1 };
            let mat_bytes = (num_class1 as usize)
                .checked_mul(num_class2 as usize)
                .and_then(|n| n.checked_mul(2))
                .ok_or(ReadError::OutOfBounds)?;

            if c1_off.checked_add(c1_bytes).is_none_or(|e| e > bytes.len())
                || c2_off.checked_add(c2_bytes).is_none_or(|e| e > bytes.len())
                || matrix_off
                    .checked_add(mat_bytes)
                    .is_none_or(|e| e > bytes.len())
            {
                return Err(ReadError::OutOfBounds);
            }
            matrix = MatrixMeta {
                c1_start,
                c1_len,
                c1_is_u16,
                c2_is_u16,
                c2_start,
                c2_len,
                num_class1,
                num_class2,
                c1_off,
                c2_off,
                matrix_off,
            };
        }

        let mut exc = ExcMeta::default();
        if (flags & KRNX_FLAG_HAS_EXCEPTIONS) != 0 {
            if exc_section_off % 8 != 0 || exc_section_off + KRNX_EXC_HDR_LEN > bytes.len() {
                return Err(ReadError::OutOfBounds);
            }
            let start_gid = read_u16_le(bytes, exc_section_off)?;
            let span = read_u16_le(bytes, exc_section_off + 2)?;
            let total_pairs = read_u32_le(bytes, exc_section_off + 8)?;
            let index_off = read_u32_le(bytes, exc_section_off + 12)? as usize;
            let pairs_off = read_u32_le(bytes, exc_section_off + 16)? as usize;
            let index_bytes = (span as usize + 1)
                .checked_mul(4)
                .ok_or(ReadError::OutOfBounds)?;
            let pairs_bytes = (total_pairs as usize)
                .checked_mul(4)
                .ok_or(ReadError::OutOfBounds)?;
            if index_off
                .checked_add(index_bytes)
                .is_none_or(|e| e > bytes.len())
                || pairs_off
                    .checked_add(pairs_bytes)
                    .is_none_or(|e| e > bytes.len())
            {
                return Err(ReadError::OutOfBounds);
            }
            exc = ExcMeta {
                start_gid,
                span,
                total_pairs,
                index_off,
                pairs_off,
            };
        }

        let mut liga = LigaMeta::default();
        if (flags & KRNX_FLAG_HAS_FUSED_LATIN) != 0 {
            if liga_section_off != 0 {
                if liga_section_off % 8 != 0 || liga_section_off + KRNX_LIGA_HDR_LEN > bytes.len() {
                    return Err(ReadError::OutOfBounds);
                }
                let start_gid = read_u16_le(bytes, liga_section_off)?;
                let span = read_u16_le(bytes, liga_section_off + 2)?;
                let max_comps = read_u16_le(bytes, liga_section_off + 4)?;
                let index_off = read_u32_le(bytes, liga_section_off + 8)? as usize;
                let rules_off = read_u32_le(bytes, liga_section_off + 12)? as usize;
                let rules_bytes = read_u32_le(bytes, liga_section_off + 16)? as usize;
                let index_bytes = (span as usize + 1)
                    .checked_mul(4)
                    .ok_or(ReadError::OutOfBounds)?;
                if index_off
                    .checked_add(index_bytes)
                    .is_none_or(|e| e > bytes.len())
                    || rules_off
                        .checked_add(rules_bytes)
                        .is_none_or(|e| e > bytes.len())
                {
                    return Err(ReadError::OutOfBounds);
                }
                liga = LigaMeta {
                    start_gid,
                    span,
                    max_comps,
                    index_off,
                    rules_off,
                    rules_bytes,
                };
            }
            let unsafe_bytes = unsafe_glyphs_words
                .checked_mul(8)
                .ok_or(ReadError::OutOfBounds)?;
            if unsafe_glyphs_off % 8 != 0
                || unsafe_glyphs_off
                    .checked_add(unsafe_bytes)
                    .is_none_or(|e| e > bytes.len())
            {
                return Err(ReadError::OutOfBounds);
            }
            let lf_bytes = liga_first_words
                .checked_mul(8)
                .ok_or(ReadError::OutOfBounds)?;
            if liga_first_words > 0
                && (liga_first_off % 8 != 0
                    || liga_first_off
                        .checked_add(lf_bytes)
                        .is_none_or(|e| e > bytes.len()))
            {
                return Err(ReadError::OutOfBounds);
            }
        }

        if (flags & KRNX_FLAG_HAS_GDEF_CLASSES) != 0 {
            if gdef_classes_off
                .checked_add(gdef_classes_len)
                .is_none_or(|e| e > bytes.len())
            {
                return Err(ReadError::OutOfBounds);
            }
        }

        Ok(Self {
            data: bytes,
            flags,
            flags_ext,
            num_glyphs,
            kern_lookup_index,
            kern_lookup_flags,
            matrix,
            exc,
            liga,
            gdef_classes_off,
            gdef_classes_len,
            unsafe_glyphs_off,
            unsafe_glyphs_words,
            liga_first_off,
            liga_first_words,
        })
    }
}

impl<'a> Krnx<'a> {
    #[inline(always)]
    pub const fn has_kern(&self) -> bool {
        (self.flags & (KRNX_FLAG_HAS_KERN_MATRIX | KRNX_FLAG_HAS_EXCEPTIONS)) != 0
    }

    #[inline(always)]
    pub const fn has_kern_matrix(&self) -> bool {
        (self.flags & KRNX_FLAG_HAS_KERN_MATRIX) != 0
    }

    #[inline(always)]
    pub const fn has_exceptions(&self) -> bool {
        (self.flags & KRNX_FLAG_HAS_EXCEPTIONS) != 0
    }

    #[inline(always)]
    pub const fn has_fused_latin(&self) -> bool {
        (self.flags & KRNX_FLAG_HAS_FUSED_LATIN) != 0
    }

    #[inline(always)]
    pub const fn has_var_deltas(&self) -> bool {
        (self.flags_ext & KRNX_EXT_HAS_VAR_DELTAS) != 0
    }

    #[inline(always)]
    pub const fn kern_lookup_index(&self) -> u16 {
        self.kern_lookup_index
    }

    #[inline(always)]
    pub const fn kern_lookup_flags(&self) -> u16 {
        self.kern_lookup_flags
    }

    #[inline(always)]
    pub const fn num_glyphs(&self) -> u32 {
        self.num_glyphs
    }

    /// Returns the GDEF glyph class (0=Unclassified, 1=Base, 2=Ligature, 3=Mark, 4=Component).
    #[inline(always)]
    pub fn gdef_class(&self, gid: u32) -> u8 {
        if (self.flags & KRNX_FLAG_HAS_GDEF_CLASSES) == 0 {
            return 0;
        }
        let idx = gid as usize;
        if idx < self.gdef_classes_len {
            self.data[self.gdef_classes_off + idx]
        } else {
            0
        }
    }

    /// Returns true if `gid` MUST fall back to full OpenType shaping (cannot use fused Latin).
    #[inline(always)]
    pub fn is_unsafe_glyph(&self, gid: u32) -> bool {
        let word_idx = (gid >> 6) as usize;
        if word_idx >= self.unsafe_glyphs_words {
            return true; // out-of-range glyph safely falls back
        }
        let off = self.unsafe_glyphs_off + word_idx * 8;
        let b = &self.data[off..off + 8];
        let word = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        ((word >> (gid & 63)) & 1) != 0
    }

    /// Returns true if `gid` is the first glyph of at least one baked `liga` rule.
    #[inline(always)]
    pub fn is_liga_first(&self, gid: u32) -> bool {
        let word_idx = (gid >> 6) as usize;
        if word_idx >= self.liga_first_words {
            return false;
        }
        let off = self.liga_first_off + word_idx * 8;
        let b = &self.data[off..off + 8];
        let word = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        ((word >> (gid & 63)) & 1) != 0
    }

    /// Looks up `PairPosFormat1` exception for `(g1, g2)`.
    /// Returns `Some(x_adv)` if `(g1, g2)` is an explicit exception pair (even if `x_adv == 0`).
    #[inline(always)]
    pub fn lookup_exception(&self, g1: u32, g2: u32) -> Option<i16> {
        if !self.has_exceptions() || g2 > u32::from(u16::MAX) {
            return None;
        }
        let idx = g1.checked_sub(u32::from(self.exc.start_gid))? as usize;
        if idx >= self.exc.span as usize {
            return None;
        }
        let i_off = self.exc.index_off + idx * 4;
        let b = &self.data[i_off..i_off + 8];
        let start = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
        let end = u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as usize;
        if start >= end || end > self.exc.total_pairs as usize {
            return None;
        }
        let target = g2 as u16;
        let pairs = &self.data[self.exc.pairs_off + start * 4..self.exc.pairs_off + end * 4];
        let mut lo = 0usize;
        let mut hi = end - start;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            let off = mid * 4;
            let sg = u16::from_le_bytes([pairs[off], pairs[off + 1]]);
            if sg < target {
                lo = mid + 1;
            } else if sg > target {
                hi = mid;
            } else {
                return Some(i16::from_le_bytes([pairs[off + 2], pairs[off + 3]]));
            }
        }
        None
    }

    /// Looks up `PairPosFormat2` unified class matrix for `(g1, g2)`.
    /// Returns `None` if `g1` is uncovered by `PairPosFormat2`.
    #[inline(always)]
    pub fn lookup_matrix(&self, g1: u32, g2: u32) -> Option<i16> {
        if !self.has_kern_matrix() {
            return None;
        }
        let idx1 = g1.checked_sub(u32::from(self.matrix.c1_start))? as usize;
        if idx1 >= self.matrix.c1_len as usize {
            return None;
        }
        let c1 = if self.matrix.c1_is_u16 {
            let off = self.matrix.c1_off + idx1 * 2;
            let v = u16::from_le_bytes([self.data[off], self.data[off + 1]]);
            if v == u16::MAX {
                return None;
            }
            v as usize
        } else {
            let v = self.data[self.matrix.c1_off + idx1];
            if v == u8::MAX {
                return None;
            }
            v as usize
        };
        if c1 >= self.matrix.num_class1 as usize {
            return None;
        }
        let c2 = match g2.checked_sub(u32::from(self.matrix.c2_start)) {
            Some(idx2) if (idx2 as usize) < self.matrix.c2_len as usize => {
                let idx2 = idx2 as usize;
                if self.matrix.c2_is_u16 {
                    let off = self.matrix.c2_off + idx2 * 2;
                    u16::from_le_bytes([self.data[off], self.data[off + 1]]) as usize
                } else {
                    self.data[self.matrix.c2_off + idx2] as usize
                }
            }
            _ => 0,
        };
        if c2 >= self.matrix.num_class2 as usize {
            return None;
        }
        let off = self.matrix.matrix_off + (c1 * (self.matrix.num_class2 as usize) + c2) * 2;
        Some(i16::from_le_bytes([self.data[off], self.data[off + 1]]))
    }

    /// Unified kerning lookup: checks `PairPosFormat1` exceptions first, then falls through to
    /// the unified `PairPosFormat2` class matrix. Returns `0` if no adjustment applies.
    #[inline(always)]
    pub fn kern_pair(&self, g1: u32, g2: u32) -> i16 {
        if let Some(v) = self.lookup_exception(g1, g2) {
            return v;
        }
        self.lookup_matrix(g1, g2).unwrap_or(0)
    }

    /// Attempts to match a baked `liga` rule starting at `first_gid` followed by `rem_len` glyphs
    /// accessed via `get_gid(k)` (0-indexed after `first_gid`).
    /// Returns `Some((lig_gid, total_components_consumed))` on the first matching rule.
    #[inline(always)]
    pub fn match_ligature_with<F: Fn(usize) -> u32>(
        &self,
        first_gid: u32,
        rem_len: usize,
        get_gid: F,
    ) -> Option<(u32, usize)> {
        if self.liga.span == 0 || rem_len == 0 {
            return None;
        }
        let idx = first_gid.checked_sub(u32::from(self.liga.start_gid))? as usize;
        if idx >= self.liga.span as usize {
            return None;
        }
        let i_off = self.liga.index_off + idx * 4;
        let b = &self.data[i_off..i_off + 8];
        let start = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
        let end = u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as usize;
        if start >= end || end > self.liga.rules_bytes {
            return None;
        }
        let rules = &self.data[self.liga.rules_off + start..self.liga.rules_off + end];
        let mut pos = 0usize;
        while pos + 4 <= rules.len() {
            let tail_len = u16::from_le_bytes([rules[pos], rules[pos + 1]]) as usize;
            let lig_gid = u16::from_le_bytes([rules[pos + 2], rules[pos + 3]]) as u32;
            pos += 4;
            let need_bytes = tail_len * 2;
            if pos + need_bytes > rules.len() {
                break;
            }
            if tail_len <= rem_len {
                let mut matched = true;
                for k in 0..tail_len {
                    let expected =
                        u16::from_le_bytes([rules[pos + k * 2], rules[pos + k * 2 + 1]]) as u32;
                    if get_gid(k) != expected {
                        matched = false;
                        break;
                    }
                }
                if matched {
                    return Some((lig_gid, tail_len + 1));
                }
            }
            pos += need_bytes;
        }
        None
    }

    /// Attempts to match a baked `liga` rule starting at `first_gid` followed by `rest_gids`.
    /// Returns `Some((lig_gid, total_components_consumed))` on the first matching rule.
    #[inline(always)]
    pub fn match_ligature(&self, first_gid: u32, rest_gids: &[u32]) -> Option<(u32, usize)> {
        self.match_ligature_with(first_gid, rest_gids.len(), |k| rest_gids[k])
    }
}
