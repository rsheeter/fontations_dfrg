//! Experimental `GLYX` v1 zero-copy baked variable-font outline table.
//!
//! Pre-resolves TrueType `glyf` outlines and `gvar` variation deltas (including
//! interpolated untouched points / IUP and composite/phantom deltas) into
//! little-endian, 8-byte-aligned, directly `mmap`-able arrays for fast scalar
//! and SIMD (AVX2) evaluation with zero per-load heap allocation.

use crate::tables::glyf::CompositeGlyphFlags;
use crate::{FontData, FontRead, ReadArgs, ReadError, TopLevelTable};
use font_types::{F2Dot14, Fixed, GlyphId, Tag};

/// Table magic (`"GLYX"`).
pub const GLYX_MAGIC: [u8; 4] = *b"GLYX";
/// Current format version.
pub const GLYX_VERSION_1: u16 = 1;
/// Header size in bytes (8-byte aligned).
pub const GLYX_HEADER_SIZE: usize = 64;

/// Flag: font contains variation tuples (`gvar`).
pub const GLYX_FLAG_HAS_VARIATIONS: u16 = 1 << 0;
/// Flag: font has `HVAR` (FreeType/skrifa rounds phantom point deltas to integer FUnits before scaling).
pub const GLYX_FLAG_HAS_HVAR: u16 = 1 << 1;

/// Glyph entry kind: empty (no contours/components; may still carry phantom point deltas).
pub const GLYPH_KIND_EMPTY: u8 = 0;
/// Glyph entry kind: simple outline.
pub const GLYPH_KIND_SIMPLE: u8 = 1;
/// Glyph entry kind: composite glyph.
pub const GLYPH_KIND_COMPOSITE: u8 = 2;

/// Glyph entry flag: outline has overlapping contours or compound components.
pub const GLYPH_FLAG_HAS_OVERLAPS: u8 = 1 << 0;

/// Delta array encoding: exact `i16` integer font units (SoA: `dx[m]`, `dy[m]`).
pub const DELTA_ENCODING_I16: u8 = 0;
/// Delta array encoding: `i32` 16.16 `Fixed` font units (SoA: `dx[m]`, `dy[m]`),
/// used when IUP produces fractional deltas or values outside `i16` range.
pub const DELTA_ENCODING_FIXED16_16: u8 = 1;

/// Number of phantom points appended to every glyph's point/component arrays.
pub const PHANTOM_POINT_COUNT: usize = 4;

/// Size of `RegionMeta` record in bytes.
pub const REGION_META_SIZE: usize = 8;
/// Size of `AxisTent` record in bytes.
pub const AXIS_TENT_SIZE: usize = 8;
/// Size of `GlyphEntry` record in bytes.
pub const GLYPH_ENTRY_SIZE: usize = 32;
/// Size of `GlyphTupleRef` record in bytes.
pub const GLYPH_TUPLE_REF_SIZE: usize = 8;
/// Size of `BakedComponent` record in bytes.
pub const BAKED_COMPONENT_SIZE: usize = 20;

/// Helper for reading little-endian primitives from a byte slice.
#[inline(always)]
fn read_u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

#[inline(always)]
fn read_i16_le(bytes: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([bytes[off], bytes[off + 1]])
}

#[inline(always)]
fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

/// Align `n` up to a multiple of 4.
#[inline(always)]
pub const fn align4(n: usize) -> usize {
    (n + 3) & !3
}

/// Align `n` up to a multiple of 8.
#[inline(always)]
pub const fn align8(n: usize) -> usize {
    (n + 7) & !7
}

/// Parsed `GLYX` v1 table backed directly by the font byte slice (zero heap allocation).
#[derive(Clone, Copy, Debug)]
pub struct Glyx<'a> {
    data: &'a [u8],
    flags: u16,
    num_glyphs: u32,
    axis_count: u16,
    units_per_em: u16,
    region_count: u32,
    tent_count: u32,
    total_tuple_refs: u32,
    regions_offset: usize,
    tents_offset: usize,
    glyph_dir_offset: usize,
    base_data_offset: usize,
    tuple_dir_offset: usize,
    delta_data_offset: usize,
}

impl TopLevelTable for Glyx<'_> {
    const TAG: Tag = Tag::new(b"GLYX");
}

impl ReadArgs for Glyx<'_> {
    type Args = ();
}

impl<'a> FontRead<'a> for Glyx<'a> {
    fn read_with_args(data: FontData<'a>, _args: ()) -> Result<Self, ReadError> {
        Self::read(data)
    }

    fn read(data: FontData<'a>) -> Result<Self, ReadError> {
        let bytes = data.as_bytes();
        if bytes.len() < GLYX_HEADER_SIZE {
            return Err(ReadError::OutOfBounds);
        }
        if bytes[0..4] != GLYX_MAGIC {
            return Err(ReadError::MalformedData("invalid GLYX magic"));
        }
        let version = read_u16_le(bytes, 4);
        if version != GLYX_VERSION_1 {
            return Err(ReadError::MalformedData("unsupported GLYX version"));
        }
        let flags = read_u16_le(bytes, 6);
        let num_glyphs = read_u32_le(bytes, 8);
        let axis_count = read_u16_le(bytes, 12);
        let units_per_em = read_u16_le(bytes, 14);
        let region_count = read_u32_le(bytes, 16);
        let tent_count = read_u32_le(bytes, 20);
        let total_tuple_refs = read_u32_le(bytes, 24);
        let regions_offset = read_u32_le(bytes, 28) as usize;
        let tents_offset = read_u32_le(bytes, 32) as usize;
        let glyph_dir_offset = read_u32_le(bytes, 36) as usize;
        let base_data_offset = read_u32_le(bytes, 40) as usize;
        let tuple_dir_offset = read_u32_le(bytes, 44) as usize;
        let delta_data_offset = read_u32_le(bytes, 48) as usize;

        let len = bytes.len();
        // Check 8-byte internal section alignment and bounds.
        for &off in &[
            regions_offset,
            tents_offset,
            glyph_dir_offset,
            base_data_offset,
            tuple_dir_offset,
            delta_data_offset,
        ] {
            if (off & 7) != 0 || off < GLYX_HEADER_SIZE || off > len {
                return Err(ReadError::MalformedData("misaligned or out-of-bounds GLYX section"));
            }
        }

        let check_array = |off: usize, count: u32, elem_size: usize| -> Result<(), ReadError> {
            let byte_len = (count as usize)
                .checked_mul(elem_size)
                .ok_or(ReadError::OutOfBounds)?;
            let end = off.checked_add(byte_len).ok_or(ReadError::OutOfBounds)?;
            if end > len {
                return Err(ReadError::OutOfBounds);
            }
            Ok(())
        };

        check_array(regions_offset, region_count, REGION_META_SIZE)?;
        check_array(tents_offset, tent_count, AXIS_TENT_SIZE)?;
        check_array(glyph_dir_offset, num_glyphs, GLYPH_ENTRY_SIZE)?;
        check_array(tuple_dir_offset, total_tuple_refs, GLYPH_TUPLE_REF_SIZE)?;

        Ok(Self {
            data: bytes,
            flags,
            num_glyphs,
            axis_count,
            units_per_em,
            region_count,
            tent_count,
            total_tuple_refs,
            regions_offset,
            tents_offset,
            glyph_dir_offset,
            base_data_offset,
            tuple_dir_offset,
            delta_data_offset,
        })
    }
}

/// Metadata for one deduplicated variation region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegionMeta {
    pub tent_start: u32,
    pub tent_count: u16,
}

/// One active axis tent `(axis_index, start, peak, end)` in `F2Dot14` bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AxisTent {
    pub axis_index: u16,
    pub start: F2Dot14,
    pub peak: F2Dot14,
    pub end: F2Dot14,
}

/// Fixed 32-byte directory entry for a single glyph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlyphEntry {
    pub kind: u8,
    pub flags: u8,
    pub point_or_comp_count: u16,
    pub contour_count: u16,
    pub tuple_count: u16,
    pub base_offset: u32,
    pub tuple_start: u32,
    pub phantom_x: [i16; PHANTOM_POINT_COUNT],
    pub phantom_y: [i16; PHANTOM_POINT_COUNT],
}

/// Fixed 8-byte reference to one pre-resolved dense delta tuple for a glyph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlyphTupleRef {
    pub region_index: u16,
    pub encoding: u8,
    pub delta_offset: u32,
}

/// Zero-copy view of a simple glyph's base geometry (SoA little-endian bytes).
#[derive(Clone, Copy, Debug)]
pub struct SimpleBase<'a> {
    pub point_count: usize,
    pub contour_count: usize,
    /// `(point_count + 4)` little-endian `i16` values.
    pub base_x_le: &'a [u8],
    /// `(point_count + 4)` little-endian `i16` values.
    pub base_y_le: &'a [u8],
    /// `contour_count` little-endian `u16` values.
    pub contours_le: &'a [u8],
    /// `point_count` raw `PointFlags` bytes.
    pub flags: &'a [u8],
}

/// One baked component of a composite glyph (20 bytes in table).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BakedComponent {
    pub glyph_id: GlyphId,
    pub flags: CompositeGlyphFlags,
    pub arg1: i16,
    pub arg2: i16,
    pub xx: F2Dot14,
    pub yx: F2Dot14,
    pub xy: F2Dot14,
    pub yy: F2Dot14,
}

/// Zero-copy view of a single tuple's dense SoA deltas (`m = point_or_comp_count + 4`).
#[derive(Clone, Copy, Debug)]
pub enum DeltaSlice<'a> {
    /// `m` little-endian `i16` X deltas followed by `m` little-endian `i16` Y deltas.
    I16 { dx_le: &'a [u8], dy_le: &'a [u8] },
    /// `m` little-endian `i32` (16.16 `Fixed`) X deltas followed by `m` little-endian `i32` Y deltas.
    Fixed16_16 { dx_le: &'a [u8], dy_le: &'a [u8] },
}

impl<'a> Glyx<'a> {
    #[inline]
    pub fn as_bytes(&self) -> &'a [u8] {
        self.data
    }

    #[inline]
    pub fn flags(&self) -> u16 {
        self.flags
    }

    #[inline]
    pub fn has_variations(&self) -> bool {
        (self.flags & GLYX_FLAG_HAS_VARIATIONS) != 0
    }

    #[inline]
    pub fn has_hvar_phantom_rounding(&self) -> bool {
        (self.flags & GLYX_FLAG_HAS_HVAR) != 0
    }

    #[inline]
    pub fn num_glyphs(&self) -> u32 {
        self.num_glyphs
    }

    #[inline]
    pub fn axis_count(&self) -> u16 {
        self.axis_count
    }

    #[inline]
    pub fn units_per_em(&self) -> u16 {
        self.units_per_em
    }

    #[inline]
    pub fn region_count(&self) -> u32 {
        self.region_count
    }

    #[inline]
    pub fn total_tuple_refs(&self) -> u32 {
        self.total_tuple_refs
    }

    /// Reads the `RegionMeta` at `region_index`.
    #[inline]
    pub fn region_meta(&self, region_index: u32) -> Option<RegionMeta> {
        if region_index >= self.region_count {
            return None;
        }
        let off = self.regions_offset + (region_index as usize) * REGION_META_SIZE;
        Some(RegionMeta {
            tent_start: read_u32_le(self.data, off),
            tent_count: read_u16_le(self.data, off + 4),
        })
    }

    /// Reads the `AxisTent` at `tent_index`.
    #[inline]
    pub fn axis_tent(&self, tent_index: u32) -> Option<AxisTent> {
        if tent_index >= self.tent_count {
            return None;
        }
        let off = self.tents_offset + (tent_index as usize) * AXIS_TENT_SIZE;
        Some(AxisTent {
            axis_index: read_u16_le(self.data, off),
            start: F2Dot14::from_bits(read_i16_le(self.data, off + 2)),
            peak: F2Dot14::from_bits(read_i16_le(self.data, off + 4)),
            end: F2Dot14::from_bits(read_i16_le(self.data, off + 6)),
        })
    }

    /// Computes the variation scalar for a single region at `coords`, matching
    /// `read_fonts::tables::variations::scalar_for` bit-for-bit.
    #[inline]
    pub fn compute_region_scalar(&self, region_index: u32, coords: &[F2Dot14]) -> Fixed {
        let Some(meta) = self.region_meta(region_index) else {
            return Fixed::ZERO;
        };
        if meta.tent_count == 0 {
            return Fixed::ZERO;
        }
        let tent_start = meta.tent_start as usize;
        let tent_end = tent_start + meta.tent_count as usize;
        if tent_end > self.tent_count as usize {
            return Fixed::ZERO;
        }
        let mut scalar = Fixed::ONE;
        let base = self.tents_offset;
        for idx in tent_start..tent_end {
            let off = base + idx * AXIS_TENT_SIZE;
            let axis_index = read_u16_le(self.data, off) as usize;
            let start = F2Dot14::from_bits(read_i16_le(self.data, off + 2));
            let peak = F2Dot14::from_bits(read_i16_le(self.data, off + 4));
            let end = F2Dot14::from_bits(read_i16_le(self.data, off + 6));
            let coord = coords.get(axis_index).copied().unwrap_or_default();
            if coord == F2Dot14::ZERO {
                return Fixed::ZERO;
            }
            if coord == peak {
                continue;
            }
            if start > peak || peak > end || (start < F2Dot14::ZERO && end > F2Dot14::ZERO) {
                continue;
            }
            if coord <= start || coord >= end {
                return Fixed::ZERO;
            }
            let coord_f = coord.to_fixed();
            let peak_f = peak.to_fixed();
            if coord_f < peak_f {
                let start_f = start.to_fixed();
                scalar = scalar.mul_div(coord_f - start_f, peak_f - start_f);
            } else {
                let end_f = end.to_fixed();
                scalar = scalar.mul_div(end_f - coord_f, end_f - peak_f);
            }
        }
        scalar
    }

    /// Computes scalars for all regions in the table into `out`.
    /// Returns the number of scalars written (`region_count`).
    pub fn compute_all_scalars(&self, coords: &[F2Dot14], out: &mut [Fixed]) -> usize {
        let count = (self.region_count as usize).min(out.len());
        if coords.is_empty() || coords.iter().all(|c| *c == F2Dot14::ZERO) {
            out[..count].fill(Fixed::ZERO);
            return count;
        }
        for (i, slot) in out[..count].iter_mut().enumerate() {
            *slot = self.compute_region_scalar(i as u32, coords);
        }
        count
    }

    /// O(1) lookup of a glyph's directory entry.
    #[inline]
    pub fn glyph_entry(&self, glyph_id: GlyphId) -> Option<GlyphEntry> {
        let gid = glyph_id.to_u32();
        if gid >= self.num_glyphs {
            return None;
        }
        let off = self.glyph_dir_offset + (gid as usize) * GLYPH_ENTRY_SIZE;
        let b = self.data;
        Some(GlyphEntry {
            kind: b[off],
            flags: b[off + 1],
            point_or_comp_count: read_u16_le(b, off + 2),
            contour_count: read_u16_le(b, off + 4),
            tuple_count: read_u16_le(b, off + 6),
            base_offset: read_u32_le(b, off + 8),
            tuple_start: read_u32_le(b, off + 12),
            phantom_x: [
                read_i16_le(b, off + 16),
                read_i16_le(b, off + 18),
                read_i16_le(b, off + 20),
                read_i16_le(b, off + 22),
            ],
            phantom_y: [
                read_i16_le(b, off + 24),
                read_i16_le(b, off + 26),
                read_i16_le(b, off + 28),
                read_i16_le(b, off + 30),
            ],
        })
    }

    /// Returns the zero-copy `SimpleBase` slice for a simple `GlyphEntry`.
    #[inline]
    pub fn simple_base(&self, entry: &GlyphEntry) -> Result<SimpleBase<'a>, ReadError> {
        if entry.kind != GLYPH_KIND_SIMPLE {
            return Err(ReadError::MalformedData("expected simple glyph entry"));
        }
        let n = entry.point_or_comp_count as usize;
        let c = entry.contour_count as usize;
        let m = n + PHANTOM_POINT_COUNT;
        let coords_bytes = m * 2;
        let coords_padded = align4(coords_bytes);
        let contours_bytes = c * 2;
        let contours_padded = align4(contours_bytes);
        let flags_bytes = n;

        let start = self
            .base_data_offset
            .checked_add(entry.base_offset as usize)
            .ok_or(ReadError::OutOfBounds)?;
        let y_start = start
            .checked_add(coords_padded)
            .ok_or(ReadError::OutOfBounds)?;
        let c_start = y_start
            .checked_add(coords_padded)
            .ok_or(ReadError::OutOfBounds)?;
        let f_start = c_start
            .checked_add(contours_padded)
            .ok_or(ReadError::OutOfBounds)?;
        let f_end = f_start
            .checked_add(flags_bytes)
            .ok_or(ReadError::OutOfBounds)?;
        if f_end > self.data.len() {
            return Err(ReadError::OutOfBounds);
        }
        Ok(SimpleBase {
            point_count: n,
            contour_count: c,
            base_x_le: &self.data[start..start + coords_bytes],
            base_y_le: &self.data[y_start..y_start + coords_bytes],
            contours_le: &self.data[c_start..c_start + contours_bytes],
            flags: &self.data[f_start..f_end],
        })
    }

    /// Returns the `index`-th `BakedComponent` of a composite `GlyphEntry`.
    #[inline]
    pub fn composite_component(
        &self,
        entry: &GlyphEntry,
        index: usize,
    ) -> Result<BakedComponent, ReadError> {
        if entry.kind != GLYPH_KIND_COMPOSITE || index >= entry.point_or_comp_count as usize {
            return Err(ReadError::OutOfBounds);
        }
        let off = self
            .base_data_offset
            .checked_add(entry.base_offset as usize)
            .and_then(|o| o.checked_add(index * BAKED_COMPONENT_SIZE))
            .ok_or(ReadError::OutOfBounds)?;
        let end = off
            .checked_add(BAKED_COMPONENT_SIZE)
            .ok_or(ReadError::OutOfBounds)?;
        if end > self.data.len() {
            return Err(ReadError::OutOfBounds);
        }
        let b = self.data;
        Ok(BakedComponent {
            glyph_id: GlyphId::new(read_u32_le(b, off)),
            flags: CompositeGlyphFlags::from_bits_truncate(read_u16_le(b, off + 4)),
            arg1: read_i16_le(b, off + 6),
            arg2: read_i16_le(b, off + 8),
            xx: F2Dot14::from_bits(read_i16_le(b, off + 10)),
            yx: F2Dot14::from_bits(read_i16_le(b, off + 12)),
            xy: F2Dot14::from_bits(read_i16_le(b, off + 14)),
            yy: F2Dot14::from_bits(read_i16_le(b, off + 16)),
        })
    }

    /// Reads the `i`-th `GlyphTupleRef` belonging to `entry`.
    #[inline]
    pub fn glyph_tuple_ref(
        &self,
        entry: &GlyphEntry,
        i: usize,
    ) -> Result<GlyphTupleRef, ReadError> {
        if i >= entry.tuple_count as usize {
            return Err(ReadError::OutOfBounds);
        }
        let idx = (entry.tuple_start as usize)
            .checked_add(i)
            .ok_or(ReadError::OutOfBounds)?;
        if idx >= self.total_tuple_refs as usize {
            return Err(ReadError::OutOfBounds);
        }
        let off = self.tuple_dir_offset + idx * GLYPH_TUPLE_REF_SIZE;
        let b = self.data;
        Ok(GlyphTupleRef {
            region_index: read_u16_le(b, off),
            encoding: b[off + 2],
            delta_offset: read_u32_le(b, off + 4),
        })
    }

    /// Returns the zero-copy `DeltaSlice` for a `GlyphTupleRef` covering `m` elements
    /// (`point_or_comp_count + 4`).
    #[inline]
    pub fn tuple_deltas(
        &self,
        tref: &GlyphTupleRef,
        elem_count: usize,
    ) -> Result<DeltaSlice<'a>, ReadError> {
        let start = self
            .delta_data_offset
            .checked_add(tref.delta_offset as usize)
            .ok_or(ReadError::OutOfBounds)?;
        match tref.encoding {
            DELTA_ENCODING_I16 => {
                let bytes_per_axis = elem_count
                    .checked_mul(2)
                    .ok_or(ReadError::OutOfBounds)?;
                let y_start = start
                    .checked_add(bytes_per_axis)
                    .ok_or(ReadError::OutOfBounds)?;
                let end = y_start
                    .checked_add(bytes_per_axis)
                    .ok_or(ReadError::OutOfBounds)?;
                if end > self.data.len() {
                    return Err(ReadError::OutOfBounds);
                }
                Ok(DeltaSlice::I16 {
                    dx_le: &self.data[start..y_start],
                    dy_le: &self.data[y_start..end],
                })
            }
            DELTA_ENCODING_FIXED16_16 => {
                let bytes_per_axis = elem_count
                    .checked_mul(4)
                    .ok_or(ReadError::OutOfBounds)?;
                let y_start = start
                    .checked_add(bytes_per_axis)
                    .ok_or(ReadError::OutOfBounds)?;
                let end = y_start
                    .checked_add(bytes_per_axis)
                    .ok_or(ReadError::OutOfBounds)?;
                if end > self.data.len() {
                    return Err(ReadError::OutOfBounds);
                }
                Ok(DeltaSlice::Fixed16_16 {
                    dx_le: &self.data[start..y_start],
                    dy_le: &self.data[y_start..end],
                })
            }
            _ => Err(ReadError::MalformedData("unknown GLYX delta encoding")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_minimal_glyx() -> Vec<u8> {
        let mut buf = vec![0u8; GLYX_HEADER_SIZE];
        buf[0..4].copy_from_slice(&GLYX_MAGIC);
        buf[4..6].copy_from_slice(&GLYX_VERSION_1.to_le_bytes());
        buf[6..8].copy_from_slice(&GLYX_FLAG_HAS_VARIATIONS.to_le_bytes());
        buf[8..12].copy_from_slice(&1u32.to_le_bytes()); // num_glyphs
        buf[12..14].copy_from_slice(&1u16.to_le_bytes()); // axis_count
        buf[14..16].copy_from_slice(&1000u16.to_le_bytes()); // units_per_em
        buf[16..20].copy_from_slice(&1u32.to_le_bytes()); // region_count
        buf[20..24].copy_from_slice(&1u32.to_le_bytes()); // tent_count
        buf[24..28].copy_from_slice(&1u32.to_le_bytes()); // total_tuple_refs

        let regions_offset = buf.len() as u32;
        buf.extend_from_slice(&0u32.to_le_bytes()); // tent_start
        buf.extend_from_slice(&1u16.to_le_bytes()); // tent_count
        buf.extend_from_slice(&0u16.to_le_bytes());

        let tents_offset = buf.len() as u32;
        buf.extend_from_slice(&0u16.to_le_bytes()); // axis 0
        buf.extend_from_slice(&F2Dot14::ZERO.to_bits().to_le_bytes());
        buf.extend_from_slice(&F2Dot14::ONE.to_bits().to_le_bytes());
        buf.extend_from_slice(&F2Dot14::ONE.to_bits().to_le_bytes());

        let glyph_dir_offset = buf.len() as u32;
        // 1 simple glyph with 2 points, 1 contour, 1 tuple
        buf.push(GLYPH_KIND_SIMPLE);
        buf.push(0);
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // base_offset
        buf.extend_from_slice(&0u32.to_le_bytes()); // tuple_start
        for _ in 0..8 {
            buf.extend_from_slice(&0i16.to_le_bytes()); // phantom x/y
        }

        let base_data_offset = buf.len() as u32;
        // base_x (6 i16 = 12 B), base_y (6 i16 = 12 B), contours (1 u16 = 2 B + 2 pad), flags (2 B + 2 pad)
        for v in [10i16, 20, 0, 500, 0, 0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for v in [30i16, 40, 0, 0, 800, -200] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&[0u8; 2]); // align4
        buf.extend_from_slice(&[1u8, 1u8, 0, 0]);
        while buf.len() % 8 != 0 {
            buf.push(0);
        }

        let tuple_dir_offset = buf.len() as u32;
        buf.extend_from_slice(&0u16.to_le_bytes()); // region_index
        buf.push(DELTA_ENCODING_I16);
        buf.push(0);
        buf.extend_from_slice(&0u32.to_le_bytes()); // delta_offset

        let delta_data_offset = buf.len() as u32;
        for v in [100i16, -50, 0, 20, 0, 0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for v in [10i16, 20, 0, 0, 0, 0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }

        buf[28..32].copy_from_slice(&regions_offset.to_le_bytes());
        buf[32..36].copy_from_slice(&tents_offset.to_le_bytes());
        buf[36..40].copy_from_slice(&glyph_dir_offset.to_le_bytes());
        buf[40..44].copy_from_slice(&base_data_offset.to_le_bytes());
        buf[44..48].copy_from_slice(&tuple_dir_offset.to_le_bytes());
        buf[48..52].copy_from_slice(&delta_data_offset.to_le_bytes());
        buf
    }

    #[test]
    fn valid_minimal_glyx_roundtrip() {
        let bytes = make_minimal_glyx();
        let glyx = Glyx::read(FontData::new(&bytes)).unwrap();
        assert_eq!(glyx.num_glyphs(), 1);
        assert_eq!(glyx.axis_count(), 1);
        assert_eq!(glyx.units_per_em(), 1000);
        assert_eq!(glyx.region_count(), 1);
        let mut scalars = [Fixed::ZERO; 1];
        assert_eq!(
            glyx.compute_all_scalars(&[F2Dot14::from_f32(0.5)], &mut scalars),
            1
        );
        assert_eq!(scalars[0], Fixed::from_f64(0.5));

        let entry = glyx.glyph_entry(GlyphId::new(0)).unwrap();
        assert_eq!(entry.kind, GLYPH_KIND_SIMPLE);
        assert_eq!(entry.point_or_comp_count, 2);
        let base = glyx.simple_base(&entry).unwrap();
        assert_eq!(base.base_x_le.len(), 12);
        assert_eq!(base.flags, &[1, 1]);
        let tref = glyx.glyph_tuple_ref(&entry, 0).unwrap();
        let deltas = glyx.tuple_deltas(&tref, 6).unwrap();
        assert!(matches!(deltas, DeltaSlice::I16 { .. }));
    }

    #[test]
    fn rejects_malformed_glyx_tables() {
        let valid = make_minimal_glyx();
        // Truncated header
        assert!(Glyx::read(FontData::new(&valid[..16])).is_err());
        // Bad magic
        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert!(Glyx::read(FontData::new(&bad_magic)).is_err());
        // Bad version
        let mut bad_ver = valid.clone();
        bad_ver[4..6].copy_from_slice(&99u16.to_le_bytes());
        assert!(Glyx::read(FontData::new(&bad_ver)).is_err());
        // Misaligned section offset
        let mut bad_align = valid.clone();
        bad_align[28..32].copy_from_slice(&65u32.to_le_bytes());
        assert!(Glyx::read(FontData::new(&bad_align)).is_err());
        // Truncated glyph directory
        let mut trunc = valid.clone();
        trunc[8..12].copy_from_slice(&1000u32.to_le_bytes());
        assert!(Glyx::read(FontData::new(&trunc)).is_err());
        // Out-of-bounds delta slice
        let glyx = Glyx::read(FontData::new(&valid)).unwrap();
        let bad_tref = GlyphTupleRef {
            region_index: 0,
            encoding: DELTA_ENCODING_I16,
            delta_offset: 99999,
        };
        assert!(glyx.tuple_deltas(&bad_tref, 6).is_err());
        // Unknown delta encoding
        let bad_enc = GlyphTupleRef {
            region_index: 0,
            encoding: 7,
            delta_offset: 0,
        };
        assert!(glyx.tuple_deltas(&bad_enc, 6).is_err());
    }
}
