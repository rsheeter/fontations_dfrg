//! Zero-copy scalar and AVX2 SIMD evaluation for experimental `GLYX` v1
//! baked variable-font outlines.

use super::{DrawError, OutlinePen};
use read_fonts::{
    limits::{MAX_OUTLINE_POINTS, MAX_RECURSION_DEPTH},
    tables::{
        glyf::{outline::PathContourStart, CompositeGlyphFlags, PointFlags},
        glyx::{
            DeltaSlice, Glyx, PHANTOM_POINT_COUNT, GLYPH_KIND_COMPOSITE, GLYPH_KIND_EMPTY,
            GLYPH_KIND_SIMPLE,
        },
    },
    types::{F26Dot6, F2Dot14, Fixed, GlyphId, Point},
    FontRef, TableProvider,
};

/// Evaluation backend for `GLYX` v1 dense delta accumulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlyxEvalMode {
    /// Portable scalar loop.
    Scalar,
    /// Explicit x86_64 AVX2 SIMD loop (falls back to `Scalar` if AVX2 is unavailable at runtime).
    SimdAvx2,
}

/// Reusable caller-owned scratch memory for zero-allocation `GLYX` evaluation.
#[derive(Default, Debug)]
pub struct GlyxScratch {
    pub region_scalars: Vec<Fixed>,
    pub deltas_x: Vec<i32>,
    pub deltas_y: Vec<i32>,
    pub points: Vec<Point<F26Dot6>>,
    pub flags: Vec<PointFlags>,
    pub contours: Vec<u16>,
    pub comp_deltas_x: Vec<i32>,
    pub comp_deltas_y: Vec<i32>,
}

impl GlyxScratch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-allocates typical capacity so hot loops perform zero allocations.
    pub fn with_capacity(max_points: usize, region_count: usize) -> Self {
        Self {
            region_scalars: Vec::with_capacity(region_count),
            deltas_x: Vec::with_capacity(max_points + PHANTOM_POINT_COUNT),
            deltas_y: Vec::with_capacity(max_points + PHANTOM_POINT_COUNT),
            points: Vec::with_capacity(max_points + PHANTOM_POINT_COUNT),
            flags: Vec::with_capacity(max_points + PHANTOM_POINT_COUNT),
            contours: Vec::with_capacity(64),
            comp_deltas_x: Vec::with_capacity(64),
            comp_deltas_y: Vec::with_capacity(64),
        }
    }
}

/// Scales from font units to 26.6 fixed point (matching `skrifa`'s `Scale26Dot6`).
#[derive(Copy, Clone)]
struct Scale26Dot6 {
    scale: Fixed,
    is_scaled: bool,
}

impl Scale26Dot6 {
    #[inline]
    fn new(ppem: Option<f32>, units_per_em: u16) -> Self {
        if let Some(ppem) = ppem {
            if units_per_em > 0 {
                return Self {
                    scale: Fixed::from_bits((ppem * 64.) as i32)
                        / Fixed::from_bits(units_per_em as i32),
                    is_scaled: true,
                };
            }
        }
        Self {
            scale: Fixed::from_bits(0x10000),
            is_scaled: false,
        }
    }

    #[inline(always)]
    fn apply(&self, value: i32) -> F26Dot6 {
        F26Dot6::from_bits((Fixed::from_bits(value) * self.scale).to_bits())
    }

    #[inline(always)]
    fn apply_point(&self, value: Point<i32>) -> Point<F26Dot6> {
        Point::new(self.apply(value.x), self.apply(value.y))
    }

    #[inline(always)]
    fn mul(&self, value: F26Dot6) -> F26Dot6 {
        F26Dot6::from_bits((Fixed::from_bits(value.to_bits()) * self.scale).to_bits())
    }

    #[inline(always)]
    fn mul_point(&self, value: Point<F26Dot6>) -> Point<F26Dot6> {
        Point::new(self.mul(value.x), self.mul(value.y))
    }
}

/// Zero-copy `GLYX` v1 outline evaluator (zero heap allocations on construction).
#[derive(Clone, Copy, Debug)]
pub struct GlyxOutlines<'a> {
    glyx: Glyx<'a>,
}

impl<'a> GlyxOutlines<'a> {
    /// Constructs a zero-copy `GlyxOutlines` directly from a `FontRef`.
    pub fn new(font: &FontRef<'a>) -> Option<Self> {
        let glyx = font.glyx().ok()?;
        Some(Self { glyx })
    }

    /// Constructs directly from a parsed `Glyx` table.
    pub fn from_glyx(glyx: Glyx<'a>) -> Self {
        Self { glyx }
    }

    #[inline]
    pub fn glyx(&self) -> Glyx<'a> {
        self.glyx
    }

    /// Precomputes all region scalars for `coords` into `out` (call once per axis location).
    pub fn compute_scalars(&self, coords: &[F2Dot14], out: &mut Vec<Fixed>) {
        let n = self.glyx.region_count() as usize;
        out.resize(n, Fixed::ZERO);
        self.glyx.compute_all_scalars(coords, out);
    }

    /// Evaluates a glyph's outline and emits its quadratic Bezier path to `pen`.
    ///
    /// If `precomputed_scalars` is `Some`, uses those region scalars directly;
    /// otherwise computes them per-glyph (useful for measuring cold uncached cost).
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &self,
        glyph_id: GlyphId,
        ppem: Option<f32>,
        coords: &[F2Dot14],
        precomputed_scalars: Option<&[Fixed]>,
        mode: GlyxEvalMode,
        scratch: &mut GlyxScratch,
        pen: &mut impl OutlinePen,
    ) -> Result<(), DrawError> {
        scratch.points.clear();
        scratch.flags.clear();
        scratch.contours.clear();
        scratch.comp_deltas_x.clear();
        scratch.comp_deltas_y.clear();

        let scale = Scale26Dot6::new(ppem, self.glyx.units_per_em());
        let use_avx2 = matches!(mode, GlyxEvalMode::SimdAvx2) && has_avx2();
        let mut phantom = [Point::<F26Dot6>::default(); PHANTOM_POINT_COUNT];

        self.load_glyph(
            glyph_id,
            scale,
            coords,
            precomputed_scalars,
            use_avx2,
            0,
            &mut phantom,
            scratch,
        )?;

        let x_shift = phantom[0].x;
        if x_shift != F26Dot6::ZERO {
            for pt in &mut scratch.points {
                pt.x -= x_shift;
            }
        }

        read_fonts::tables::glyf::outline::outline_to_path(
            &scratch.points,
            &scratch.flags,
            &scratch.contours,
            PathContourStart::ScanBackward,
            pen,
        )
        .then_some(())
        .ok_or(DrawError::Malformed)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_glyph(
        &self,
        glyph_id: GlyphId,
        scale: Scale26Dot6,
        coords: &[F2Dot14],
        precomputed_scalars: Option<&[Fixed]>,
        use_avx2: bool,
        recurse_depth: usize,
        phantom: &mut [Point<F26Dot6>; PHANTOM_POINT_COUNT],
        scratch: &mut GlyxScratch,
    ) -> Result<(), DrawError> {
        if recurse_depth > MAX_RECURSION_DEPTH {
            return Err(DrawError::RecursionLimitExceeded(glyph_id));
        }
        let entry = self
            .glyx
            .glyph_entry(glyph_id)
            .ok_or(DrawError::Malformed)?;

        for i in 0..PHANTOM_POINT_COUNT {
            phantom[i] = Point::new(
                F26Dot6::from_bits(entry.phantom_x[i] as i32),
                F26Dot6::from_bits(entry.phantom_y[i] as i32),
            );
        }

        match entry.kind {
            GLYPH_KIND_EMPTY => self.load_empty(&entry, scale, coords, precomputed_scalars, use_avx2, phantom, scratch),
            GLYPH_KIND_SIMPLE => self.load_simple(&entry, glyph_id, scale, coords, precomputed_scalars, use_avx2, phantom, scratch),
            GLYPH_KIND_COMPOSITE => self.load_composite(&entry, glyph_id, scale, coords, precomputed_scalars, use_avx2, recurse_depth, phantom, scratch),
            _ => Err(DrawError::Malformed),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn load_empty(
        &self,
        entry: &read_fonts::tables::glyx::GlyphEntry,
        scale: Scale26Dot6,
        coords: &[F2Dot14],
        precomputed_scalars: Option<&[Fixed]>,
        use_avx2: bool,
        phantom: &mut [Point<F26Dot6>; PHANTOM_POINT_COUNT],
        scratch: &mut GlyxScratch,
    ) -> Result<(), DrawError> {
        let mut unscaled = [Point::<i32>::default(); PHANTOM_POINT_COUNT];
        for i in 0..PHANTOM_POINT_COUNT {
            unscaled[i] = Point::new(entry.phantom_x[i] as i32, entry.phantom_y[i] as i32);
        }
        if self.glyx.has_variations() && !coords.is_empty() && entry.tuple_count > 0 {
            scratch.deltas_x.clear();
            scratch.deltas_x.resize(PHANTOM_POINT_COUNT, 0);
            scratch.deltas_y.clear();
            scratch.deltas_y.resize(PHANTOM_POINT_COUNT, 0);
            self.accumulate_glyph_deltas(
                entry,
                PHANTOM_POINT_COUNT,
                coords,
                precomputed_scalars,
                use_avx2,
                &mut scratch.deltas_x,
                &mut scratch.deltas_y,
            )?;
            unscaled[0].x += Fixed::from_bits(scratch.deltas_x[0]).to_i32();
            unscaled[0].y += Fixed::from_bits(scratch.deltas_y[0]).to_i32();
            unscaled[1].x += Fixed::from_bits(scratch.deltas_x[1]).to_i32();
            unscaled[1].y += Fixed::from_bits(scratch.deltas_y[1]).to_i32();
        }
        if scale.is_scaled {
            for (ph, un) in phantom.iter_mut().zip(&unscaled) {
                *ph = scale.apply_point(*un);
            }
        } else {
            for (ph, un) in phantom.iter_mut().zip(&unscaled) {
                *ph = un.map(F26Dot6::from_i32);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn load_simple(
        &self,
        entry: &read_fonts::tables::glyx::GlyphEntry,
        glyph_id: GlyphId,
        scale: Scale26Dot6,
        coords: &[F2Dot14],
        precomputed_scalars: Option<&[Fixed]>,
        use_avx2: bool,
        phantom: &mut [Point<F26Dot6>; PHANTOM_POINT_COUNT],
        scratch: &mut GlyxScratch,
    ) -> Result<(), DrawError> {
        let base = self.glyx.simple_base(entry).map_err(|_| DrawError::Malformed)?;
        let n = base.point_count;
        let m = n + PHANTOM_POINT_COUNT;
        let points_start = scratch.points.len();
        if points_start + n > MAX_OUTLINE_POINTS {
            return Err(DrawError::TooManyPoints(glyph_id));
        }

        // Contours
        for i in 0..base.contour_count {
            let end_pt = u16::from_le_bytes([base.contours_le[2 * i], base.contours_le[2 * i + 1]]);
            scratch.contours.push(end_pt.wrapping_add(points_start as u16));
        }
        // Flags
        for &f in base.flags {
            scratch.flags.push(PointFlags::from_bits(f));
        }

        let have_deltas = self.glyx.has_variations() && !coords.is_empty();
        if have_deltas {
            scratch.deltas_x.clear();
            scratch.deltas_x.resize(m, 0);
            scratch.deltas_y.clear();
            scratch.deltas_y.resize(m, 0);
            if entry.tuple_count > 0 {
                self.accumulate_glyph_deltas(
                    entry,
                    m,
                    coords,
                    precomputed_scalars,
                    use_avx2,
                    &mut scratch.deltas_x,
                    &mut scratch.deltas_y,
                )?;
            }
        }

        // Convert base + deltas into F26Dot6 scaled/unscaled points.
        let bx = base.base_x_le;
        let by = base.base_y_le;
        scratch.points.reserve(n);
        if scale.is_scaled {
            if have_deltas {
                for i in 0..n {
                    let ux = i16::from_le_bytes([bx[2 * i], bx[2 * i + 1]]) as i32;
                    let uy = i16::from_le_bytes([by[2 * i], by[2 * i + 1]]) as i32;
                    let dx = Fixed::from_bits(scratch.deltas_x[i]).to_f26dot6();
                    let dy = Fixed::from_bits(scratch.deltas_y[i]).to_f26dot6();
                    let sx = scale.mul(F26Dot6::from_i32(ux) + dx);
                    let sy = scale.mul(F26Dot6::from_i32(uy) + dy);
                    scratch.points.push(Point::new(
                        F26Dot6::from_bits(sx.to_i32()),
                        F26Dot6::from_bits(sy.to_i32()),
                    ));
                }
                let hvar_round = self.glyx.has_hvar_phantom_rounding();
                for p in 0..PHANTOM_POINT_COUNT {
                    let i = n + p;
                    let ux = i16::from_le_bytes([bx[2 * i], bx[2 * i + 1]]) as i32;
                    let uy = i16::from_le_bytes([by[2 * i], by[2 * i + 1]]) as i32;
                    let (dx, dy) = if hvar_round {
                        (
                            F26Dot6::from_i32(Fixed::from_bits(scratch.deltas_x[i]).to_i32()),
                            F26Dot6::from_i32(Fixed::from_bits(scratch.deltas_y[i]).to_i32()),
                        )
                    } else {
                        (
                            Fixed::from_bits(scratch.deltas_x[i]).to_f26dot6(),
                            Fixed::from_bits(scratch.deltas_y[i]).to_f26dot6(),
                        )
                    };
                    let sx = scale.mul(F26Dot6::from_i32(ux) + dx);
                    let sy = scale.mul(F26Dot6::from_i32(uy) + dy);
                    phantom[p] = Point::new(
                        F26Dot6::from_bits(sx.to_i32()),
                        F26Dot6::from_bits(sy.to_i32()),
                    );
                }
            } else {
                for i in 0..n {
                    let ux = i16::from_le_bytes([bx[2 * i], bx[2 * i + 1]]) as i32;
                    let uy = i16::from_le_bytes([by[2 * i], by[2 * i + 1]]) as i32;
                    scratch.points.push(scale.apply_point(Point::new(ux, uy)));
                }
                for p in 0..PHANTOM_POINT_COUNT {
                    let i = n + p;
                    let ux = i16::from_le_bytes([bx[2 * i], bx[2 * i + 1]]) as i32;
                    let uy = i16::from_le_bytes([by[2 * i], by[2 * i + 1]]) as i32;
                    phantom[p] = scale.apply_point(Point::new(ux, uy));
                }
            }
        } else if have_deltas {
            for i in 0..n {
                let ux = i16::from_le_bytes([bx[2 * i], bx[2 * i + 1]]) as i32
                    + Fixed::from_bits(scratch.deltas_x[i]).to_i32();
                let uy = i16::from_le_bytes([by[2 * i], by[2 * i + 1]]) as i32
                    + Fixed::from_bits(scratch.deltas_y[i]).to_i32();
                scratch.points.push(Point::new(F26Dot6::from_i32(ux), F26Dot6::from_i32(uy)));
            }
            for p in 0..PHANTOM_POINT_COUNT {
                let i = n + p;
                let ux = i16::from_le_bytes([bx[2 * i], bx[2 * i + 1]]) as i32
                    + Fixed::from_bits(scratch.deltas_x[i]).to_i32();
                let uy = i16::from_le_bytes([by[2 * i], by[2 * i + 1]]) as i32
                    + Fixed::from_bits(scratch.deltas_y[i]).to_i32();
                phantom[p] = Point::new(F26Dot6::from_i32(ux), F26Dot6::from_i32(uy));
            }
        } else {
            for i in 0..n {
                let ux = i16::from_le_bytes([bx[2 * i], bx[2 * i + 1]]) as i32;
                let uy = i16::from_le_bytes([by[2 * i], by[2 * i + 1]]) as i32;
                scratch.points.push(Point::new(F26Dot6::from_i32(ux), F26Dot6::from_i32(uy)));
            }
            for p in 0..PHANTOM_POINT_COUNT {
                let i = n + p;
                let ux = i16::from_le_bytes([bx[2 * i], bx[2 * i + 1]]) as i32;
                let uy = i16::from_le_bytes([by[2 * i], by[2 * i + 1]]) as i32;
                phantom[p] = Point::new(F26Dot6::from_i32(ux), F26Dot6::from_i32(uy));
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn load_composite(
        &self,
        entry: &read_fonts::tables::glyx::GlyphEntry,
        glyph_id: GlyphId,
        scale: Scale26Dot6,
        coords: &[F2Dot14],
        precomputed_scalars: Option<&[Fixed]>,
        use_avx2: bool,
        recurse_depth: usize,
        phantom: &mut [Point<F26Dot6>; PHANTOM_POINT_COUNT],
        scratch: &mut GlyxScratch,
    ) -> Result<(), DrawError> {
        let point_base = scratch.points.len();
        let comp_count = entry.point_or_comp_count as usize;
        let m = comp_count + PHANTOM_POINT_COUNT;

        let delta_base = scratch.comp_deltas_x.len();
        let mut have_deltas = false;
        if self.glyx.has_variations() && !coords.is_empty() {
            scratch.comp_deltas_x.resize(delta_base + m, 0);
            scratch.comp_deltas_y.resize(delta_base + m, 0);
            if entry.tuple_count > 0 {
                self.accumulate_glyph_deltas(
                    entry,
                    m,
                    coords,
                    precomputed_scalars,
                    use_avx2,
                    &mut scratch.comp_deltas_x[delta_base..delta_base + m],
                    &mut scratch.comp_deltas_y[delta_base..delta_base + m],
                )?;
            }
            for p in 0..PHANTOM_POINT_COUNT {
                let dx = Fixed::from_bits(scratch.comp_deltas_x[delta_base + comp_count + p]).to_i32();
                let dy = Fixed::from_bits(scratch.comp_deltas_y[delta_base + comp_count + p]).to_i32();
                phantom[p] += Point::new(F26Dot6::from_bits(dx), F26Dot6::from_bits(dy));
            }
            have_deltas = true;
        }
        if scale.is_scaled {
            for pt in phantom.iter_mut() {
                *pt = scale.mul_point(*pt);
            }
        } else {
            for pt in phantom.iter_mut() {
                *pt = pt.map(|x| F26Dot6::from_i32(x.to_bits()));
            }
        }

        for i in 0..comp_count {
            let comp = self
                .glyx
                .composite_component(entry, i)
                .map_err(|_| DrawError::Malformed)?;
            let saved_phantom = *phantom;
            let start_point = scratch.points.len();
            self.load_glyph(
                comp.glyph_id,
                scale,
                coords,
                precomputed_scalars,
                use_avx2,
                recurse_depth + 1,
                phantom,
                scratch,
            )?;
            let end_point = scratch.points.len();
            if !comp.flags.contains(CompositeGlyphFlags::USE_MY_METRICS) {
                *phantom = saved_phantom;
            }

            #[inline(always)]
            fn scale_component(x: F2Dot14) -> Fixed {
                Fixed::from_bits(x.to_bits() as i32 * 4)
            }
            let xx = scale_component(comp.xx);
            let yx = scale_component(comp.yx);
            let xy = scale_component(comp.xy);
            let yy = scale_component(comp.yy);
            let have_xform = comp.flags.intersects(
                CompositeGlyphFlags::WE_HAVE_A_SCALE
                    | CompositeGlyphFlags::WE_HAVE_AN_X_AND_Y_SCALE
                    | CompositeGlyphFlags::WE_HAVE_A_TWO_BY_TWO,
            );
            if have_xform {
                let slice = &mut scratch.points[start_point..end_point];
                if scale.is_scaled {
                    for pt in slice {
                        let p = pt.map(|c| Fixed::from_bits(c.to_bits()));
                        let x = p.x * xx + p.y * xy;
                        let y = p.x * yx + p.y * yy;
                        pt.x = F26Dot6::from_bits(x.to_bits());
                        pt.y = F26Dot6::from_bits(y.to_bits());
                    }
                } else {
                    for pt in slice {
                        let u = pt.map(|c| Fixed::from_bits(c.to_i32()));
                        let x = u.x * xx + u.y * xy;
                        let y = u.x * yx + u.y * yy;
                        *pt = Point::new(x, y).map(|c| F26Dot6::from_i32(c.to_bits()));
                    }
                }
            }

            let anchor_offset = if comp.flags.contains(CompositeGlyphFlags::ARGS_ARE_XY_VALUES) {
                let (mut x, mut y) = (comp.arg1 as i32, comp.arg2 as i32);
                if have_xform
                    && comp.flags
                        & (CompositeGlyphFlags::SCALED_COMPONENT_OFFSET
                            | CompositeGlyphFlags::UNSCALED_COMPONENT_OFFSET)
                        == CompositeGlyphFlags::SCALED_COMPONENT_OFFSET
                {
                    fn hypot(a: Fixed, b: Fixed) -> Fixed {
                        let a = a.to_bits().abs();
                        let b = b.to_bits().abs();
                        Fixed::from_bits(if a > b {
                            a + ((3 * b) >> 3)
                        } else {
                            b + ((3 * a) >> 3)
                        })
                    }
                    x = (Fixed::from_bits(x) * hypot(xx, xy)).to_bits();
                    y = (Fixed::from_bits(y) * hypot(yy, yx)).to_bits();
                }
                if have_deltas {
                    x += Fixed::from_bits(scratch.comp_deltas_x[delta_base + i]).to_i32();
                    y += Fixed::from_bits(scratch.comp_deltas_y[delta_base + i]).to_i32();
                }
                if scale.is_scaled {
                    scale.apply_point(Point::new(x, y))
                } else {
                    Point::new(x, y).map(F26Dot6::from_i32)
                }
            } else {
                let base_idx = comp.arg1 as u16 as usize;
                let comp_idx = comp.arg2 as u16 as usize;
                let base_pt = scratch
                    .points
                    .get(point_base + base_idx)
                    .copied()
                    .ok_or(DrawError::InvalidAnchorPoint(glyph_id, base_idx as u16))?;
                let comp_pt = scratch
                    .points
                    .get(start_point + comp_idx)
                    .copied()
                    .ok_or(DrawError::InvalidAnchorPoint(glyph_id, comp_idx as u16))?;
                base_pt - comp_pt
            };

            if anchor_offset.x != F26Dot6::ZERO || anchor_offset.y != F26Dot6::ZERO {
                for pt in &mut scratch.points[start_point..end_point] {
                    *pt += anchor_offset;
                }
            }
        }

        if have_deltas {
            scratch.comp_deltas_x.truncate(delta_base);
            scratch.comp_deltas_y.truncate(delta_base);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_glyph_deltas(
        &self,
        entry: &read_fonts::tables::glyx::GlyphEntry,
        elem_count: usize,
        coords: &[F2Dot14],
        precomputed_scalars: Option<&[Fixed]>,
        use_avx2: bool,
        acc_x: &mut [i32],
        acc_y: &mut [i32],
    ) -> Result<(), DrawError> {
        let tcount = entry.tuple_count as usize;
        for ti in 0..tcount {
            let tref = self
                .glyx
                .glyph_tuple_ref(entry, ti)
                .map_err(|_| DrawError::Malformed)?;
            let scalar = match precomputed_scalars {
                Some(scalars) => scalars
                    .get(tref.region_index as usize)
                    .copied()
                    .unwrap_or(Fixed::ZERO),
                None => self
                    .glyx
                    .compute_region_scalar(tref.region_index as u32, coords),
            };
            if scalar == Fixed::ZERO {
                continue;
            }
            let scalar_bits = scalar.to_bits();
            let deltas = self
                .glyx
                .tuple_deltas(&tref, elem_count)
                .map_err(|_| DrawError::Malformed)?;
            match deltas {
                DeltaSlice::I16 { dx_le, dy_le } => {
                    if use_avx2 {
                        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                        #[allow(unsafe_code)]
                        unsafe {
                            accum_i16_avx2(dx_le, scalar_bits, acc_x);
                            accum_i16_avx2(dy_le, scalar_bits, acc_y);
                        }
                        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                        {
                            accum_i16_scalar(dx_le, scalar_bits, acc_x);
                            accum_i16_scalar(dy_le, scalar_bits, acc_y);
                        }
                    } else {
                        accum_i16_scalar(dx_le, scalar_bits, acc_x);
                        accum_i16_scalar(dy_le, scalar_bits, acc_y);
                    }
                }
                DeltaSlice::Fixed16_16 { dx_le, dy_le } => {
                    if use_avx2 {
                        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                        #[allow(unsafe_code)]
                        unsafe {
                            accum_fixed_avx2(dx_le, scalar_bits, acc_x);
                            accum_fixed_avx2(dy_le, scalar_bits, acc_y);
                        }
                        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                        {
                            accum_fixed_scalar(dx_le, scalar_bits, acc_x);
                            accum_fixed_scalar(dy_le, scalar_bits, acc_y);
                        }
                    } else {
                        accum_fixed_scalar(dx_le, scalar_bits, acc_x);
                        accum_fixed_scalar(dy_le, scalar_bits, acc_y);
                    }
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn has_avx2() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

#[inline]
fn accum_i16_scalar(d_le: &[u8], scalar_bits: i32, acc: &mut [i32]) {
    for (i, slot) in acc.iter_mut().enumerate() {
        let d = i16::from_le_bytes([d_le[2 * i], d_le[2 * i + 1]]) as i32;
        *slot = slot.wrapping_add(d.wrapping_mul(scalar_bits));
    }
}

#[inline]
fn accum_fixed_scalar(d_le: &[u8], scalar_bits: i32, acc: &mut [i32]) {
    let sb = scalar_bits as i64;
    for (i, slot) in acc.iter_mut().enumerate() {
        let d = i32::from_le_bytes([
            d_le[4 * i],
            d_le[4 * i + 1],
            d_le[4 * i + 2],
            d_le[4 * i + 3],
        ]) as i64;
        let ab = d * sb;
        let prod = ((ab + 0x8000 - i64::from(ab < 0)) >> 16) as i32;
        *slot = slot.wrapping_add(prod);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn accum_i16_avx2(d_le: &[u8], scalar_bits: i32, acc: &mut [i32]) {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    let n = acc.len();
    let v_scalar = _mm256_set1_epi32(scalar_bits);
    let d_ptr = d_le.as_ptr();
    let a_ptr = acc.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let raw = _mm_loadu_si128(d_ptr.add(i * 2) as *const __m128i);
        let d32 = _mm256_cvtepi16_epi32(raw);
        let prod = _mm256_mullo_epi32(d32, v_scalar);
        let cur = _mm256_loadu_si256(a_ptr.add(i) as *const __m256i);
        let sum = _mm256_add_epi32(cur, prod);
        _mm256_storeu_si256(a_ptr.add(i) as *mut __m256i, sum);
        i += 8;
    }
    while i < n {
        let d = i16::from_le_bytes([*d_ptr.add(2 * i), *d_ptr.add(2 * i + 1)]) as i32;
        *a_ptr.add(i) = (*a_ptr.add(i)).wrapping_add(d.wrapping_mul(scalar_bits));
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn accum_fixed_avx2(d_le: &[u8], scalar_bits: i32, acc: &mut [i32]) {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    let n = acc.len();
    let v_scalar = _mm256_set1_epi32(scalar_bits);
    let v_half = _mm256_set1_epi64x(0x8000);
    let v_zero = _mm256_setzero_si256();
    let d_ptr = d_le.as_ptr();
    let a_ptr = acc.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let d_vec = _mm256_loadu_si256(d_ptr.add(i * 4) as *const __m256i);
        // Even lanes (0, 2, 4, 6)
        let ab_even = _mm256_mul_epi32(d_vec, v_scalar);
        let neg_even = _mm256_cmpgt_epi64(v_zero, ab_even);
        let rounded_even = _mm256_add_epi64(_mm256_add_epi64(ab_even, v_half), neg_even);
        let q_even = _mm256_srli_epi64(rounded_even, 16);

        // Odd lanes (1, 3, 5, 7) shifted into even slots before mul_epi32
        let d_odd = _mm256_srli_epi64(d_vec, 32);
        let ab_odd = _mm256_mul_epi32(d_odd, v_scalar);
        let neg_odd = _mm256_cmpgt_epi64(v_zero, ab_odd);
        let rounded_odd = _mm256_add_epi64(_mm256_add_epi64(ab_odd, v_half), neg_odd);
        let q_odd = _mm256_slli_epi64(_mm256_srli_epi64(rounded_odd, 16), 32);

        let prod = _mm256_blend_epi32(q_even, q_odd, 0b10101010);
        let cur = _mm256_loadu_si256(a_ptr.add(i) as *const __m256i);
        let sum = _mm256_add_epi32(cur, prod);
        _mm256_storeu_si256(a_ptr.add(i) as *mut __m256i, sum);
        i += 8;
    }
    let sb = scalar_bits as i64;
    while i < n {
        let d = i32::from_le_bytes([
            *d_ptr.add(4 * i),
            *d_ptr.add(4 * i + 1),
            *d_ptr.add(4 * i + 2),
            *d_ptr.add(4 * i + 3),
        ]) as i64;
        let ab = d * sb;
        let prod = ((ab + 0x8000 - i64::from(ab < 0)) >> 16) as i32;
        *a_ptr.add(i) = (*a_ptr.add(i)).wrapping_add(prod);
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_matches_scalar_bit_exact() {
        if !has_avx2() {
            return;
        }
        // Test i16 accumulation across positive, negative, boundary values, and non-multiple-of-8 len
        let deltas_i16: Vec<i16> = vec![
            0, 1, -1, 127, -128, 32767, -32768, 42, -999, 1234, -5678, 17, 0, -3, 255, -256, 77,
        ];
        let mut bytes_i16 = Vec::with_capacity(deltas_i16.len() * 2);
        for d in &deltas_i16 {
            bytes_i16.extend_from_slice(&d.to_le_bytes());
        }
        for scalar in [
            Fixed::ONE,
            Fixed::from_f64(0.5),
            Fixed::from_f64(0.333333),
            Fixed::from_f64(-0.75),
            Fixed::from_bits(1),
            Fixed::from_bits(-1),
        ] {
            let mut s_acc = vec![12345i32; deltas_i16.len()];
            let mut v_acc = vec![12345i32; deltas_i16.len()];
            accum_i16_scalar(&bytes_i16, scalar.to_bits(), &mut s_acc);
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            #[allow(unsafe_code)]
            unsafe {
                accum_i16_avx2(&bytes_i16, scalar.to_bits(), &mut v_acc);
            }
            assert_eq!(s_acc, v_acc, "i16 AVX2 mismatch at scalar={scalar:?}");
        }

        // Test Fixed16_16 accumulation across positive, negative, half-way ties, and non-multiple-of-8 len
        let deltas_fx: Vec<i32> = vec![
            0,
            65536,
            -65536,
            32768,
            -32768,
            1,
            -1,
            0x0012_3456,
            -0x0012_3456,
            0x0100_8001,
            -0x0100_8001,
            0x0000_7FFF,
            -0x0000_7FFF,
            0x7FFF_0000,
            -0x7FFF_0000,
            9876543,
            -9876543,
        ];
        let mut bytes_fx = Vec::with_capacity(deltas_fx.len() * 4);
        for d in &deltas_fx {
            bytes_fx.extend_from_slice(&d.to_le_bytes());
        }
        for scalar in [
            Fixed::ONE,
            Fixed::from_f64(0.5),
            Fixed::from_f64(0.333333),
            Fixed::from_f64(-0.75),
            Fixed::from_bits(1),
            Fixed::from_bits(-1),
            Fixed::from_bits(0x4000),
        ] {
            let mut s_acc = vec![-777i32; deltas_fx.len()];
            let mut v_acc = vec![-777i32; deltas_fx.len()];
            accum_fixed_scalar(&bytes_fx, scalar.to_bits(), &mut s_acc);
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            #[allow(unsafe_code)]
            unsafe {
                accum_fixed_avx2(&bytes_fx, scalar.to_bits(), &mut v_acc);
            }
            assert_eq!(s_acc, v_acc, "Fixed16_16 AVX2 mismatch at scalar={scalar:?}");
        }
    }
}
