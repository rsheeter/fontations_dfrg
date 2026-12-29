//! Experimental `FMTX` (standalone flat horizontal metrics + flat `HVAR`) and
//! `FCMX` (fused flat `cmap` + `hmtx` + `GDEF` + flat `HVAR`) zero-copy tables.
//!
//! All sections are 8-byte aligned, native little-endian, and validated at load
//! time with zero heap allocation.

use crate::{FontData, FontRead, ReadArgs, ReadError, TopLevelTable};
use types::{F2Dot14, F48Dot16, Fixed, GlyphId, Tag};
use yoke::Yokeable;

/// Table version supported by both `FMTX` and `FCMX`.
pub const FLAT_METRICS_VERSION: u16 = 1;

/// `FMTX` flag: per-glyph `i16` left side bearings array is present.
pub const FMTX_FLAG_HAS_LSB: u16 = 1 << 0;
/// `FMTX` flag: flat little-endian `HVAR` variation section is present.
pub const FMTX_FLAG_HAS_VAR: u16 = 1 << 1;

/// `FCMX` flag: BMP page directory uses `u32` entries instead of `u16`.
pub const FCMX_FLAG_U32_DIR: u16 = 1 << 0;
/// `FCMX` flag: per-glyph `i16` left side bearings array is present.
pub const FCMX_FLAG_HAS_LSB: u16 = 1 << 1;
/// `FCMX` flag: flat little-endian `HVAR` variation section is present.
pub const FCMX_FLAG_HAS_VAR: u16 = 1 << 2;
/// `FCMX` flag: source font has a `GDEF` `GlyphClassDef` table.
pub const FCMX_FLAG_HAS_GDEF_CLASSES: u16 = 1 << 3;

#[inline(always)]
fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, ReadError> {
    let slice = bytes.get(off..off + 2).ok_or(ReadError::OutOfBounds)?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline(always)]
fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, ReadError> {
    let slice = bytes.get(off..off + 4).ok_or(ReadError::OutOfBounds)?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline(always)]
fn read_u64_le(bytes: &[u8], off: usize) -> Result<u64, ReadError> {
    let slice = bytes.get(off..off + 8).ok_or(ReadError::OutOfBounds)?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

/// Zero-copy little-endian flat `HVAR` delta section shared by `FMTX` and `FCMX`.
///
/// Replaces big-endian `DeltaSetIndexMap` bit-unpacking and `ItemVariationData`
/// outer/inner indirection with:
/// - `regions`: `region_count * axis_count * 6` bytes of LE `(start, peak, end)` `F2Dot14` bits
/// - `descs`: `[u32 LE; num_glyphs]` packed as `(entry_start << 8) | count`
/// - `entries`: `[(region_idx: u16 LE, delta: i16 LE); num_entries]` (deduplicated non-zero deltas)
#[derive(Clone, Copy, Debug, Yokeable)]
pub struct FlatVarSection<'a> {
    axis_count: u16,
    region_count: u16,
    num_glyphs: u32,
    num_entries: u32,
    regions_bytes: &'a [u8],
    descs_bytes: &'a [u8],
    entries_bytes: &'a [u8],
}

impl<'a> FlatVarSection<'a> {
    /// Parses and validates a `FlatVarSection` slice for `num_glyphs`.
    pub fn parse(bytes: &'a [u8], num_glyphs: u32) -> Result<Self, ReadError> {
        if bytes.len() < 24 {
            return Err(ReadError::OutOfBounds);
        }
        let axis_count = read_u16_le(bytes, 0)?;
        let region_count = read_u16_le(bytes, 2)?;
        let num_entries = read_u32_le(bytes, 4)?;
        let regions_offset = read_u32_le(bytes, 8)? as usize;
        let descs_offset = read_u32_le(bytes, 12)? as usize;
        let entries_offset = read_u32_le(bytes, 16)? as usize;
        let reserved = read_u32_le(bytes, 20)?;
        if reserved != 0 {
            return Err(ReadError::MalformedData(
                "FlatVarSection reserved field must be 0",
            ));
        }

        let regions_len = (region_count as usize)
            .checked_mul(axis_count as usize)
            .and_then(|n| n.checked_mul(6))
            .ok_or(ReadError::MalformedData("FlatVarSection regions overflow"))?;
        let descs_len = (num_glyphs as usize)
            .checked_mul(4)
            .ok_or(ReadError::MalformedData("FlatVarSection descs overflow"))?;
        let entries_len = (num_entries as usize)
            .checked_mul(4)
            .ok_or(ReadError::MalformedData("FlatVarSection entries overflow"))?;

        let regions_bytes = bytes
            .get(regions_offset..regions_offset.checked_add(regions_len).ok_or(ReadError::OutOfBounds)?)
            .ok_or(ReadError::OutOfBounds)?;
        let descs_bytes = bytes
            .get(descs_offset..descs_offset.checked_add(descs_len).ok_or(ReadError::OutOfBounds)?)
            .ok_or(ReadError::OutOfBounds)?;
        let entries_bytes = bytes
            .get(entries_offset..entries_offset.checked_add(entries_len).ok_or(ReadError::OutOfBounds)?)
            .ok_or(ReadError::OutOfBounds)?;

        // Validate every glyph descriptor is within entries bounds.
        for gid in 0..num_glyphs as usize {
            let off = gid * 4;
            let desc = u32::from_le_bytes([
                descs_bytes[off],
                descs_bytes[off + 1],
                descs_bytes[off + 2],
                descs_bytes[off + 3],
            ]);
            let count = desc & 0xFF;
            let start = desc >> 8;
            if start.checked_add(count).is_none_or(|end| end > num_entries) {
                return Err(ReadError::MalformedData(
                    "FlatVarSection glyph delta slice out of bounds",
                ));
            }
        }

        // Validate every entry region_idx is in range.
        for idx in 0..num_entries as usize {
            let off = idx * 4;
            let region_idx = u16::from_le_bytes([entries_bytes[off], entries_bytes[off + 1]]);
            if region_idx >= region_count {
                return Err(ReadError::MalformedData(
                    "FlatVarSection region_idx out of bounds",
                ));
            }
        }

        Ok(Self {
            axis_count,
            region_count,
            num_glyphs,
            num_entries,
            regions_bytes,
            descs_bytes,
            entries_bytes,
        })
    }

    /// Number of variation regions.
    #[inline]
    pub fn region_count(&self) -> usize {
        self.region_count as usize
    }

    /// Number of variation axes.
    #[inline]
    pub fn axis_count(&self) -> usize {
        self.axis_count as usize
    }

    /// Number of deduplicated delta entries.
    #[inline]
    pub fn num_entries(&self) -> u32 {
        self.num_entries
    }

    /// Computes region scalars at normalized coordinates `coords`, matching
    /// `VariationRegion::compute_scalar` bit-for-bit.
    pub fn compute_scalars(&self, coords: &[F2Dot14], out: &mut [Fixed]) -> usize {
        let count = self.region_count as usize;
        let n = count.min(out.len());
        let axis_count = self.axis_count as usize;
        let stride = axis_count * 6;
        for r in 0..n {
            let base = r * stride;
            let mut scalar = Fixed::ONE;
            for a in 0..axis_count {
                let off = base + a * 6;
                let peak_raw = F2Dot14::from_bits(i16::from_le_bytes([
                    self.regions_bytes[off + 2],
                    self.regions_bytes[off + 3],
                ]));
                if peak_raw == F2Dot14::ZERO {
                    continue;
                }
                let raw_coord = coords.get(a).copied().unwrap_or_default();
                if raw_coord == peak_raw {
                    continue;
                }
                let start_raw = F2Dot14::from_bits(i16::from_le_bytes([
                    self.regions_bytes[off],
                    self.regions_bytes[off + 1],
                ]));
                let end_raw = F2Dot14::from_bits(i16::from_le_bytes([
                    self.regions_bytes[off + 4],
                    self.regions_bytes[off + 5],
                ]));
                let peak = peak_raw.to_fixed();
                let start = start_raw.to_fixed();
                let end = end_raw.to_fixed();
                if start > peak || peak > end || (start < Fixed::ZERO && end > Fixed::ZERO) {
                    continue;
                }
                let coord = raw_coord.to_fixed();
                if coord < start || coord > end {
                    scalar = Fixed::ZERO;
                    break;
                } else if coord < peak {
                    scalar = scalar.mul_div(coord - start, peak - start);
                } else {
                    scalar = scalar.mul_div(end - coord, end - peak);
                }
            }
            out[r] = scalar;
        }
        n
    }

    /// Computes the horizontal advance delta for `glyph_id` using precomputed `scalars`.
    #[inline(always)]
    pub fn advance_delta(&self, glyph_id: GlyphId, scalars: &[Fixed]) -> F48Dot16 {
        let gid = glyph_id.to_u32();
        if gid >= self.num_glyphs {
            return F48Dot16::ZERO;
        }
        let off = (gid as usize) * 4;
        let desc = u32::from_le_bytes([
            self.descs_bytes[off],
            self.descs_bytes[off + 1],
            self.descs_bytes[off + 2],
            self.descs_bytes[off + 3],
        ]);
        let count = (desc & 0xFF) as usize;
        if count == 0 {
            return F48Dot16::ZERO;
        }
        let start = (desc >> 8) as usize;
        let mut accum = F48Dot16::ZERO;
        let mut eoff = start * 4;
        for _ in 0..count {
            let region_idx =
                u16::from_le_bytes([self.entries_bytes[eoff], self.entries_bytes[eoff + 1]])
                    as usize;
            let delta =
                i16::from_le_bytes([self.entries_bytes[eoff + 2], self.entries_bytes[eoff + 3]]);
            eoff += 4;
            if let Some(&scalar) = scalars.get(region_idx) {
                accum += scalar.mul_i32(i32::from(delta));
            }
        }
        accum
    }
}

/// Standalone zero-copy flat horizontal metrics table (`FMTX`).
#[derive(Clone, Copy, Debug, Yokeable)]
pub struct Fmtx<'a> {
    num_glyphs: u32,
    advances_bytes: &'a [u8],
    lsb_bytes: Option<&'a [u8]>,
    var: Option<FlatVarSection<'a>>,
}

impl TopLevelTable for Fmtx<'_> {
    const TAG: Tag = Tag::new(b"FMTX");
}

impl ReadArgs for Fmtx<'_> {
    type Args = ();
}

impl<'a> FontRead<'a> for Fmtx<'a> {
    fn read_with_args(data: FontData<'a>, _args: ()) -> Result<Self, ReadError> {
        Self::read(data)
    }

    fn read(data: FontData<'a>) -> Result<Self, ReadError> {
        let bytes = data.as_bytes();
        if bytes.len() < 32 {
            return Err(ReadError::OutOfBounds);
        }
        let version = read_u16_le(bytes, 0)?;
        if version != FLAT_METRICS_VERSION {
            return Err(ReadError::InvalidFormat(i64::from(version)));
        }
        let flags = read_u16_le(bytes, 2)?;
        if flags & !(FMTX_FLAG_HAS_LSB | FMTX_FLAG_HAS_VAR) != 0 {
            return Err(ReadError::MalformedData("FMTX unknown flags"));
        }
        let num_glyphs = read_u32_le(bytes, 4)?;
        let advances_offset = read_u32_le(bytes, 8)? as usize;
        let lsb_offset = read_u32_le(bytes, 12)? as usize;
        let var_offset = read_u32_le(bytes, 16)? as usize;
        let var_len = read_u32_le(bytes, 20)? as usize;
        let reserved = read_u64_le(bytes, 24)?;
        if reserved != 0 {
            return Err(ReadError::MalformedData("FMTX reserved field must be 0"));
        }

        let adv_len = (num_glyphs as usize)
            .checked_mul(2)
            .ok_or(ReadError::MalformedData("FMTX num_glyphs overflow"))?;
        let advances_bytes = bytes
            .get(
                advances_offset
                    ..advances_offset
                        .checked_add(adv_len)
                        .ok_or(ReadError::OutOfBounds)?,
            )
            .ok_or(ReadError::OutOfBounds)?;

        let lsb_bytes = if (flags & FMTX_FLAG_HAS_LSB) != 0 {
            Some(
                bytes
                    .get(
                        lsb_offset
                            ..lsb_offset
                                .checked_add(adv_len)
                                .ok_or(ReadError::OutOfBounds)?,
                    )
                    .ok_or(ReadError::OutOfBounds)?,
            )
        } else {
            None
        };

        let var = if (flags & FMTX_FLAG_HAS_VAR) != 0 {
            let var_slice = bytes
                .get(
                    var_offset
                        ..var_offset
                            .checked_add(var_len)
                            .ok_or(ReadError::OutOfBounds)?,
                )
                .ok_or(ReadError::OutOfBounds)?;
            Some(FlatVarSection::parse(var_slice, num_glyphs)?)
        } else {
            None
        };

        Ok(Self {
            num_glyphs,
            advances_bytes,
            lsb_bytes,
            var,
        })
    }
}

impl<'a> Fmtx<'a> {
    /// Total number of glyphs covered by the flat array.
    #[inline(always)]
    pub fn num_glyphs(&self) -> u32 {
        self.num_glyphs
    }

    /// Raw little-endian `u16` advances slice (`num_glyphs * 2` bytes).
    #[inline(always)]
    pub fn advances_bytes(&self) -> &'a [u8] {
        self.advances_bytes
    }

    /// Optional raw little-endian `i16` left side bearings slice.
    #[inline(always)]
    pub fn lsb_bytes(&self) -> Option<&'a [u8]> {
        self.lsb_bytes
    }

    /// Optional flat `HVAR` variation section.
    #[inline(always)]
    pub fn var_section(&self) -> Option<FlatVarSection<'a>> {
        self.var
    }

    /// Returns the unvaried horizontal advance width in font units (0 if out of range).
    #[inline(always)]
    pub fn advance(&self, glyph_id: GlyphId) -> u16 {
        let off = (glyph_id.to_u32() as usize).wrapping_mul(2);
        if let Some(pair) = self.advances_bytes.get(off..off + 2) {
            u16::from_le_bytes([pair[0], pair[1]])
        } else {
            0
        }
    }

    /// Returns the unvaried left side bearing in font units, if stored.
    #[inline(always)]
    pub fn side_bearing(&self, glyph_id: GlyphId) -> Option<i16> {
        let lsb = self.lsb_bytes?;
        let off = (glyph_id.to_u32() as usize).wrapping_mul(2);
        let pair = lsb.get(off..off + 2)?;
        Some(i16::from_le_bytes([pair[0], pair[1]]))
    }

    /// Returns the varied horizontal advance width in exact `F48Dot16` font units,
    /// clamped to `>= 0` (matching `GlyphMetricRecords::run_varied`).
    #[inline(always)]
    pub fn advance_varied(&self, glyph_id: GlyphId, scalars: &[Fixed]) -> F48Dot16 {
        let gid = glyph_id.to_u32();
        if gid >= self.num_glyphs {
            return F48Dot16::ZERO;
        }
        let off = (gid as usize) * 2;
        let base = u16::from_le_bytes([self.advances_bytes[off], self.advances_bytes[off + 1]]);
        let base_fx = F48Dot16::from_i32(i32::from(base));
        if let Some(var) = self.var {
            let delta = var.advance_delta(glyph_id, scalars);
            base_fx.saturating_add(delta).max(F48Dot16::ZERO)
        } else {
            base_fx
        }
    }
}

/// Fused zero-copy flat `cmap` + `hmtx` (+ `HVAR`) + `GDEF` table (`FCMX`).
#[derive(Clone, Copy, Debug, Yokeable)]
pub struct Fcmx<'a> {
    num_glyphs: u32,
    num_runs: u32,
    dir_is_u32: bool,
    has_gdef_classes: bool,
    /// 256-entry Latin-1 fused array: 8 bytes/entry `(gid: u16, advance: u16, gdef_props: u16, pad: u16)`.
    ascii_bytes: &'a [u8; 2048],
    /// Per-glyph 4-byte LE entries: `(advance: u16, gdef_props: u16)`.
    glyphs_bytes: &'a [u8],
    lsb_bytes: Option<&'a [u8]>,
    var: Option<FlatVarSection<'a>>,
    bmp_dir_bytes: &'a [u8],
    plane_dir_bytes: &'a [u8],
    runs_bytes: &'a [u8],
}

impl TopLevelTable for Fcmx<'_> {
    const TAG: Tag = Tag::new(b"FCMX");
}

impl ReadArgs for Fcmx<'_> {
    type Args = ();
}

impl<'a> FontRead<'a> for Fcmx<'a> {
    fn read_with_args(data: FontData<'a>, _args: ()) -> Result<Self, ReadError> {
        Self::read(data)
    }

    fn read(data: FontData<'a>) -> Result<Self, ReadError> {
        let bytes = data.as_bytes();
        if bytes.len() < 48 {
            return Err(ReadError::OutOfBounds);
        }
        let version = read_u16_le(bytes, 0)?;
        if version != FLAT_METRICS_VERSION {
            return Err(ReadError::InvalidFormat(i64::from(version)));
        }
        let flags = read_u16_le(bytes, 2)?;
        let allowed = FCMX_FLAG_U32_DIR
            | FCMX_FLAG_HAS_LSB
            | FCMX_FLAG_HAS_VAR
            | FCMX_FLAG_HAS_GDEF_CLASSES;
        if flags & !allowed != 0 {
            return Err(ReadError::MalformedData("FCMX unknown flags"));
        }
        let dir_is_u32 = (flags & FCMX_FLAG_U32_DIR) != 0;
        let has_gdef_classes = (flags & FCMX_FLAG_HAS_GDEF_CLASSES) != 0;

        let num_glyphs = read_u32_le(bytes, 4)?;
        let num_runs = read_u32_le(bytes, 8)?;
        let ascii_offset = read_u32_le(bytes, 12)? as usize;
        let glyphs_offset = read_u32_le(bytes, 16)? as usize;
        let lsb_offset = read_u32_le(bytes, 20)? as usize;
        let var_offset = read_u32_le(bytes, 24)? as usize;
        let var_len = read_u32_le(bytes, 28)? as usize;
        let cmap_tail_offset = read_u32_le(bytes, 32)? as usize;
        let cmap_tail_len = read_u32_le(bytes, 36)? as usize;
        let reserved = read_u64_le(bytes, 40)?;
        if reserved != 0 {
            return Err(ReadError::MalformedData("FCMX reserved field must be 0"));
        }

        let ascii_bytes: &'a [u8; 2048] = bytes
            .get(
                ascii_offset
                    ..ascii_offset
                        .checked_add(2048)
                        .ok_or(ReadError::OutOfBounds)?,
            )
            .ok_or(ReadError::OutOfBounds)?
            .try_into()
            .map_err(|_| ReadError::OutOfBounds)?;

        let glyphs_len = (num_glyphs as usize)
            .checked_mul(4)
            .ok_or(ReadError::MalformedData("FCMX num_glyphs overflow"))?;
        let glyphs_bytes = bytes
            .get(
                glyphs_offset
                    ..glyphs_offset
                        .checked_add(glyphs_len)
                        .ok_or(ReadError::OutOfBounds)?,
            )
            .ok_or(ReadError::OutOfBounds)?;

        let lsb_bytes = if (flags & FCMX_FLAG_HAS_LSB) != 0 {
            let lsb_len = (num_glyphs as usize)
                .checked_mul(2)
                .ok_or(ReadError::MalformedData("FCMX lsb overflow"))?;
            Some(
                bytes
                    .get(
                        lsb_offset
                            ..lsb_offset
                                .checked_add(lsb_len)
                                .ok_or(ReadError::OutOfBounds)?,
                    )
                    .ok_or(ReadError::OutOfBounds)?,
            )
        } else {
            None
        };

        let var = if (flags & FCMX_FLAG_HAS_VAR) != 0 {
            let var_slice = bytes
                .get(
                    var_offset
                        ..var_offset
                            .checked_add(var_len)
                            .ok_or(ReadError::OutOfBounds)?,
                )
                .ok_or(ReadError::OutOfBounds)?;
            Some(FlatVarSection::parse(var_slice, num_glyphs)?)
        } else {
            None
        };

        let tail = bytes
            .get(
                cmap_tail_offset
                    ..cmap_tail_offset
                        .checked_add(cmap_tail_len)
                        .ok_or(ReadError::OutOfBounds)?,
            )
            .ok_or(ReadError::OutOfBounds)?;

        let bmp_dir_len: usize = if dir_is_u32 { 256 * 4 } else { 256 * 2 };
        let plane_dir_start: usize = bmp_dir_len;
        let plane_dir_end: usize = plane_dir_start + 17 * 4;
        let runs_len = (num_runs as usize)
            .checked_mul(12)
            .ok_or(ReadError::MalformedData("FCMX num_runs overflow"))?;
        let expected_tail_len = plane_dir_end
            .checked_add(runs_len)
            .ok_or(ReadError::OutOfBounds)?;
        if tail.len() != expected_tail_len {
            return Err(ReadError::MalformedData(
                "FCMX cmap tail byte length mismatch",
            ));
        }

        let table = Self {
            num_glyphs,
            num_runs,
            dir_is_u32,
            has_gdef_classes,
            ascii_bytes,
            glyphs_bytes,
            lsb_bytes,
            var,
            bmp_dir_bytes: &tail[0..bmp_dir_len],
            plane_dir_bytes: &tail[plane_dir_start..plane_dir_end],
            runs_bytes: &tail[plane_dir_end..expected_tail_len],
        };

        // Validate non-page-0 directory and run invariants.
        if table.bmp_dir(0) != 0 {
            return Err(ReadError::MalformedData("FCMX bmp_dir[0] must be 0"));
        }
        let mut prev_run_end: Option<u32> = None;
        for page_idx in 0..255usize {
            let expected_page = page_idx + 1;
            let lo = table.bmp_dir(page_idx);
            let hi = table.bmp_dir(page_idx + 1);
            if lo > hi || hi > num_runs {
                return Err(ReadError::MalformedData("FCMX bmp_dir out of order/bounds"));
            }
            for idx in lo..hi {
                let (start_cp, end_cp, base_gid) = table.run(idx);
                if start_cp > end_cp
                    || (start_cp >> 8) as usize != expected_page
                    || (end_cp >> 8) as usize != expected_page
                    || base_gid == 0
                    || base_gid.checked_add(end_cp - start_cp).is_none()
                {
                    return Err(ReadError::MalformedData("FCMX invalid BMP run"));
                }
                if let Some(prev) = prev_run_end {
                    if start_cp <= prev {
                        return Err(ReadError::MalformedData("FCMX unsorted BMP runs"));
                    }
                }
                prev_run_end = Some(end_cp);
            }
        }
        let bmp_total = table.bmp_dir(255);
        if table.plane_dir(0) != bmp_total {
            return Err(ReadError::MalformedData(
                "FCMX plane_dir[0] must equal bmp_dir[255]",
            ));
        }
        for pl in 0..16usize {
            let lo = table.plane_dir(pl);
            let hi = table.plane_dir(pl + 1);
            if lo > hi || hi > num_runs {
                return Err(ReadError::MalformedData(
                    "FCMX plane_dir out of order/bounds",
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
                    return Err(ReadError::MalformedData("FCMX invalid supp run"));
                }
                if let Some(prev) = prev_run_end {
                    if start_cp <= prev {
                        return Err(ReadError::MalformedData("FCMX unsorted supp runs"));
                    }
                }
                prev_run_end = Some(end_cp);
            }
        }
        if table.plane_dir(16) != num_runs {
            return Err(ReadError::MalformedData(
                "FCMX plane_dir[16] must equal num_runs",
            ));
        }

        Ok(table)
    }
}

impl<'a> Fcmx<'a> {
    /// Total number of glyphs covered by the flat per-glyph array.
    #[inline(always)]
    pub fn num_glyphs(&self) -> u32 {
        self.num_glyphs
    }

    /// True if the source font had a `GDEF` glyph class definition table.
    #[inline(always)]
    pub fn has_gdef_classes(&self) -> bool {
        self.has_gdef_classes
    }

    /// Raw 256-entry Latin-1 fused slice (`2048` bytes, 8 bytes/entry).
    #[inline(always)]
    pub fn ascii_bytes(&self) -> &'a [u8; 2048] {
        self.ascii_bytes
    }

    /// Raw per-glyph 4-byte LE `(advance: u16, gdef_props: u16)` slice.
    #[inline(always)]
    pub fn glyphs_bytes(&self) -> &'a [u8] {
        self.glyphs_bytes
    }

    /// Optional raw per-glyph `i16` left side bearings slice.
    #[inline(always)]
    pub fn lsb_bytes(&self) -> Option<&'a [u8]> {
        self.lsb_bytes
    }

    /// Optional flat `HVAR` variation section.
    #[inline(always)]
    pub fn var_section(&self) -> Option<FlatVarSection<'a>> {
        self.var
    }

    /// Single 8-byte LE load resolving a Latin-1 codepoint (`cp < 256`) to
    /// `(gid, advance, gdef_props)`. Returns `None` if `cp >= 256` or unmapped.
    #[inline(always)]
    pub fn lookup_latin1(&self, codepoint: u32) -> Option<(u16, u16, u16)> {
        if codepoint >= 256 {
            return None;
        }
        let off = (codepoint as usize) * 8;
        let b = &self.ascii_bytes[off..off + 8];
        let word = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        let gid = (word & 0xFFFF) as u16;
        if gid == 0 {
            return None;
        }
        let advance = ((word >> 16) & 0xFFFF) as u16;
        let gdef_props = ((word >> 32) & 0xFFFF) as u16;
        Some((gid, advance, gdef_props))
    }

    /// Maps any Unicode codepoint to its nominal glyph ID.
    #[inline(always)]
    pub fn map_codepoint(&self, codepoint: u32) -> Option<GlyphId> {
        if codepoint < 256 {
            let off = (codepoint as usize) * 8;
            let gid = u32::from(u16::from_le_bytes([
                self.ascii_bytes[off],
                self.ascii_bytes[off + 1],
            ]));
            return (gid != 0).then(|| GlyphId::new(gid));
        }
        self.map_codepoint_non_page0(codepoint)
    }

    /// Maps a batch of codepoints, writing each result to its output slot and
    /// returning the number of initial consecutive mapped codepoints.
    #[inline]
    pub fn map_batched<'o>(
        &self,
        codepoints: impl Iterator<Item = (u32, &'o mut GlyphId)>,
    ) -> usize {
        let mut done = 0;
        for (cp, out) in codepoints {
            match self.map_codepoint(cp) {
                Some(gid) => {
                    *out = gid;
                    done += 1;
                }
                None => break,
            }
        }
        done
    }

    /// Returns `(advance, gdef_props)` for `glyph_id` in a single 4-byte LE load.
    #[inline(always)]
    pub fn advance_and_props(&self, glyph_id: GlyphId) -> (u16, u16) {
        let off = (glyph_id.to_u32() as usize).wrapping_mul(4);
        if let Some(word_bytes) = self.glyphs_bytes.get(off..off + 4) {
            let word = u32::from_le_bytes([
                word_bytes[0],
                word_bytes[1],
                word_bytes[2],
                word_bytes[3],
            ]);
            ((word & 0xFFFF) as u16, (word >> 16) as u16)
        } else {
            (0, 0)
        }
    }

    /// Returns the unvaried horizontal advance width for `glyph_id` in font units.
    #[inline(always)]
    pub fn advance(&self, glyph_id: GlyphId) -> u16 {
        let off = (glyph_id.to_u32() as usize).wrapping_mul(4);
        if let Some(pair) = self.glyphs_bytes.get(off..off + 2) {
            u16::from_le_bytes([pair[0], pair[1]])
        } else {
            0
        }
    }

    /// Returns the precomputed HarfRust `GDEF` glyph properties for `glyph_id`.
    #[inline(always)]
    pub fn glyph_props(&self, glyph_id: GlyphId) -> u16 {
        let off = (glyph_id.to_u32() as usize).wrapping_mul(4);
        if let Some(pair) = self.glyphs_bytes.get(off + 2..off + 4) {
            u16::from_le_bytes([pair[0], pair[1]])
        } else {
            0
        }
    }

    /// Returns the varied horizontal advance width in exact `F48Dot16` font units,
    /// clamped to `>= 0`.
    #[inline(always)]
    pub fn advance_varied(&self, glyph_id: GlyphId, scalars: &[Fixed]) -> F48Dot16 {
        let gid = glyph_id.to_u32();
        if gid >= self.num_glyphs {
            return F48Dot16::ZERO;
        }
        let off = (gid as usize) * 4;
        let base = u16::from_le_bytes([self.glyphs_bytes[off], self.glyphs_bytes[off + 1]]);
        let base_fx = F48Dot16::from_i32(i32::from(base));
        if let Some(var) = self.var {
            let delta = var.advance_delta(glyph_id, scalars);
            base_fx.saturating_add(delta).max(F48Dot16::ZERO)
        } else {
            base_fx
        }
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

    /// Number of non-page-0 runs stored in the cmap tail.
    #[inline]
    pub fn num_runs(&self) -> u32 {
        self.num_runs
    }
}
