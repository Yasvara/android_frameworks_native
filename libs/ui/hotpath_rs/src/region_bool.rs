//! AOSP-exact `android::Region` boolean sweep-line engine.
//!
//! Direct `#![no_std]` (`core`-only outside `#[cfg(test)]`) port of:
//! - `frameworks/native/libs/ui/include_private/ui/RegionHelper.h`
//! - `frameworks/native/libs/ui/Region.cpp` (`Region::rasterizer`)
//!
//! Rust Edition 2024 + handwritten baseline AArch64 NEON128 (zero SVE/SVE2).

use crate::UiRect;

/// Exact AOSP `region_operator<Rect>` 3-bit boolean operation masks.
/// Computed from `LHS = 0b101 (0x5)` and `RHS = 0b110 (0x6)`.
pub const OP_LHS: u32 = 0x5;
pub const OP_RHS: u32 = 0x6;
pub const OP_NAND: u32 = OP_LHS & !OP_RHS; // 0x1 (0b001) — subtract (LHS - RHS)
pub const OP_XOR: u32 = OP_LHS ^ OP_RHS; // 0x3 (0b011) — symmetric difference
pub const OP_AND: u32 = OP_LHS & OP_RHS; // 0x4 (0b100) — intersection
pub const OP_OR: u32 = OP_LHS | OP_RHS; // 0x7 (0b111) — union

const MAX_VALUE: i32 = i32::MAX;

const LHS_BEFORE_RHS: u32 = 0;
const LHS_AFTER_RHS: u32 = 1;
const LHS_COINCIDE_RHS: u32 = 2;

const STACK_SPAN_CAP: usize = 64;

#[inline(always)]
fn rects_overlap_strict(a: UiRect, b: UiRect) -> bool {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::rects_overlap_strict_neon(a, b) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        let left = if a.left > b.left { a.left } else { b.left };
        let top = if a.top > b.top { a.top } else { b.top };
        let right = if a.right < b.right { a.right } else { b.right };
        let bottom = if a.bottom < b.bottom {
            a.bottom
        } else {
            b.bottom
        };
        left < right && top < bottom
    }
}

#[inline(always)]
fn rect_intersection(a: UiRect, b: UiRect) -> UiRect {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::rect_intersection_neon(a, b) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        UiRect {
            left: if a.left > b.left { a.left } else { b.left },
            top: if a.top > b.top { a.top } else { b.top },
            right: if a.right < b.right { a.right } else { b.right },
            bottom: if a.bottom < b.bottom {
                a.bottom
            } else {
                b.bottom
            },
        }
    }
}

#[inline(always)]
fn bands_lr_equal(prev: &[UiRect], cur: &[UiRect]) -> bool {
    if prev.len() != cur.len() {
        return false;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::bands_lr_equal_neon(prev, cur) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        let mut i = 0;
        while i < prev.len() {
            if prev[i].left != cur[i].left || prev[i].right != cur[i].right {
                return false;
            }
            i += 1;
        }
        true
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use crate::UiRect;
    use core::arch::aarch64::{
        int32x4_t, vceqq_s32, vgetq_lane_s32, vgetq_lane_u32, vld1q_s32, vmaxq_s32, vminq_s32,
        vst1q_s32,
    };

    #[inline(always)]
    unsafe fn load_rect(r: UiRect) -> int32x4_t {
        unsafe { vld1q_s32(&r.left as *const i32) }
    }

    #[inline(always)]
    pub(super) unsafe fn rects_overlap_strict_neon(a: UiRect, b: UiRect) -> bool {
        unsafe {
            let va = load_rect(a);
            let vb = load_rect(b);
            let vmax = vmaxq_s32(va, vb);
            let vmin = vminq_s32(va, vb);
            let left = vgetq_lane_s32::<0>(vmax);
            let top = vgetq_lane_s32::<1>(vmax);
            let right = vgetq_lane_s32::<2>(vmin);
            let bottom = vgetq_lane_s32::<3>(vmin);
            left < right && top < bottom
        }
    }

    #[inline(always)]
    pub(super) unsafe fn rect_intersection_neon(a: UiRect, b: UiRect) -> UiRect {
        unsafe {
            let va = load_rect(a);
            let vb = load_rect(b);
            let vmax = vmaxq_s32(va, vb);
            let vmin = vminq_s32(va, vb);
            let mut out_max = [0i32; 4];
            let mut out_min = [0i32; 4];
            vst1q_s32(out_max.as_mut_ptr(), vmax);
            vst1q_s32(out_min.as_mut_ptr(), vmin);
            UiRect {
                left: out_max[0],
                top: out_max[1],
                right: out_min[2],
                bottom: out_min[3],
            }
        }
    }

    #[inline(always)]
    pub(super) unsafe fn bands_lr_equal_neon(prev: &[UiRect], cur: &[UiRect]) -> bool {
        unsafe {
            let len = prev.len();
            let mut i = 0;
            while i < len {
                let vp = load_rect(prev[i]);
                let vc = load_rect(cur[i]);
                let eq = vceqq_s32(vp, vc);
                let eq_l = vgetq_lane_u32::<0>(eq);
                let eq_r = vgetq_lane_u32::<2>(eq);
                if (eq_l & eq_r) != u32::MAX {
                    return false;
                }
                i += 1;
            }
            true
        }
    }
}

#[derive(Copy, Clone)]
struct SpanState {
    lhs_head: i32,
    lhs_tail: i32,
    rhs_head: i32,
    rhs_tail: i32,
}

impl SpanState {
    #[inline(always)]
    const fn new() -> Self {
        Self {
            lhs_head: MAX_VALUE,
            lhs_tail: MAX_VALUE,
            rhs_head: MAX_VALUE,
            rhs_tail: MAX_VALUE,
        }
    }

    #[inline(always)]
    fn next(&mut self) -> (u32, i32, i32, bool, bool) {
        let mut more_lhs = false;
        let mut more_rhs = false;
        let inside: u32;
        let head: i32;
        let mut tail: i32 = MAX_VALUE;

        if self.lhs_head < self.rhs_head {
            inside = LHS_BEFORE_RHS;
            head = self.lhs_head;
            if self.lhs_tail <= self.rhs_head {
                tail = self.lhs_tail;
                more_lhs = true;
            } else {
                self.lhs_head = self.rhs_head;
                tail = self.rhs_head;
            }
        } else if self.rhs_head < self.lhs_head {
            inside = LHS_AFTER_RHS;
            head = self.rhs_head;
            if self.rhs_tail <= self.lhs_head {
                tail = self.rhs_tail;
                more_rhs = true;
            } else {
                self.rhs_head = self.lhs_head;
                tail = self.lhs_head;
            }
        } else {
            inside = LHS_COINCIDE_RHS;
            head = self.lhs_head;
            if self.lhs_tail <= self.rhs_tail {
                tail = self.lhs_tail;
                self.rhs_head = self.lhs_tail;
                more_lhs = true;
            }
            if self.rhs_tail <= self.lhs_tail {
                tail = self.rhs_tail;
                self.lhs_head = self.rhs_tail;
                more_rhs = true;
            }
        }
        (inside, head, tail, more_lhs, more_rhs)
    }
}

struct OuterSpanner<'a> {
    base: SpanState,
    lhs: &'a [UiRect],
    rhs: &'a [UiRect],
}

impl<'a> OuterSpanner<'a> {
    #[inline(always)]
    fn new(lhs: &'a [UiRect], rhs: &'a [UiRect]) -> Self {
        let mut base = SpanState::new();
        if let Some(first) = lhs.first() {
            base.lhs_head = first.top;
            base.lhs_tail = first.bottom;
        }
        if let Some(first) = rhs.first() {
            base.rhs_head = first.top;
            base.rhs_tail = first.bottom;
        }
        Self { base, lhs, rhs }
    }

    #[inline(always)]
    fn is_done(&self) -> bool {
        self.lhs.is_empty() && self.rhs.is_empty()
    }

    #[inline(always)]
    fn advance(reg: &mut &'a [UiRect], top_out: &mut i32, bottom_out: &mut i32) {
        if let Some(first) = reg.first() {
            let cur_top = first.top;
            let mut idx = 0;
            while idx < reg.len() && reg[idx].top == cur_top {
                idx += 1;
            }
            *reg = &reg[idx..];
            if let Some(next_first) = reg.first() {
                *top_out = next_first.top;
                *bottom_out = next_first.bottom;
            } else {
                *top_out = MAX_VALUE;
                *bottom_out = MAX_VALUE;
            }
        }
    }

    #[inline(always)]
    fn next(&mut self) -> (u32, i32, i32) {
        let (inside, top, bottom, more_lhs, more_rhs) = self.base.next();
        if more_lhs {
            Self::advance(&mut self.lhs, &mut self.base.lhs_head, &mut self.base.lhs_tail);
        }
        if more_rhs {
            Self::advance(&mut self.rhs, &mut self.base.rhs_head, &mut self.base.rhs_tail);
        }
        (inside, top, bottom)
    }
}

struct InnerSpanner<'a> {
    base: SpanState,
    lhs: &'a [UiRect],
    rhs: &'a [UiRect],
}

impl<'a> InnerSpanner<'a> {
    #[inline(always)]
    fn new(lhs: &'a [UiRect], rhs: &'a [UiRect], inside: u32) -> Self {
        let mut base = SpanState::new();
        match inside {
            LHS_BEFORE_RHS => {
                if let Some(first) = lhs.first() {
                    base.lhs_head = first.left;
                    base.lhs_tail = first.right;
                }
            }
            LHS_AFTER_RHS => {
                if let Some(first) = rhs.first() {
                    base.rhs_head = first.left;
                    base.rhs_tail = first.right;
                }
            }
            _ => {
                if let Some(first) = lhs.first() {
                    base.lhs_head = first.left;
                    base.lhs_tail = first.right;
                }
                if let Some(first) = rhs.first() {
                    base.rhs_head = first.left;
                    base.rhs_tail = first.right;
                }
            }
        }
        Self { base, lhs, rhs }
    }

    #[inline(always)]
    fn is_done(&self) -> bool {
        self.base.lhs_head == MAX_VALUE && self.base.rhs_head == MAX_VALUE
    }

    #[inline(always)]
    fn advance(reg: &mut &'a [UiRect], left_out: &mut i32, right_out: &mut i32) {
        if let Some(first) = reg.first() {
            let cur_span_top = first.top;
            *reg = &reg[1..];
            if let Some(next_first) = reg.first() {
                if next_first.top != cur_span_top {
                    *left_out = MAX_VALUE;
                    *right_out = MAX_VALUE;
                } else {
                    *left_out = next_first.left;
                    *right_out = next_first.right;
                }
            } else {
                *left_out = MAX_VALUE;
                *right_out = MAX_VALUE;
            }
        }
    }

    #[inline(always)]
    fn next(&mut self) -> (u32, i32, i32) {
        let (inside, left, right, more_lhs, more_rhs) = self.base.next();
        if more_lhs {
            Self::advance(&mut self.lhs, &mut self.base.lhs_head, &mut self.base.lhs_tail);
        }
        if more_rhs {
            Self::advance(&mut self.rhs, &mut self.base.rhs_head, &mut self.base.rhs_tail);
        }
        (inside, left, right)
    }
}

struct Rasterizer<'a> {
    out: Option<&'a mut [UiRect]>,
    out_len: usize,
    prev_head: usize,
    prev_tail: usize,
    span_buf: [UiRect; STACK_SPAN_CAP],
    span_len: usize,
    bounds: UiRect,
    first_top: i32,
    last_bottom: i32,
    overflowed_span_active: bool,
    overflowed_last: UiRect,
}

impl<'a> Rasterizer<'a> {
    #[inline(always)]
    fn new(out: Option<&'a mut [UiRect]>) -> Self {
        Self {
            out,
            out_len: 0,
            prev_head: 0,
            prev_tail: 0,
            span_buf: [UiRect::EMPTY; STACK_SPAN_CAP],
            span_len: 0,
            bounds: UiRect {
                left: i32::MAX,
                top: 0,
                right: i32::MIN,
                bottom: 0,
            },
            first_top: 0,
            last_bottom: 0,
            overflowed_span_active: false,
            overflowed_last: UiRect::EMPTY,
        }
    }

    #[inline(always)]
    fn write_rect(&mut self, idx: usize, r: UiRect) {
        if let Some(buf) = self.out.as_deref_mut()
            && idx < buf.len()
        {
            buf[idx] = r;
        }
    }

    #[inline(always)]
    fn push(&mut self, rect: UiRect) {
        if self.overflowed_span_active {
            if self.overflowed_last.top != rect.top {
                self.overflowed_span_active = false;
                self.prev_head = self.out_len;
                self.prev_tail = self.out_len;
            } else if self.overflowed_last.right == rect.left {
                self.overflowed_last.right = rect.right;
                if self.out_len > 0 {
                    self.write_rect(self.out_len - 1, self.overflowed_last);
                }
                if rect.right > self.bounds.right {
                    self.bounds.right = rect.right;
                }
                self.last_bottom = rect.bottom;
                return;
            } else {
                let idx = self.out_len;
                self.write_rect(idx, rect);
                self.out_len += 1;
                self.overflowed_last = rect;
                if rect.right > self.bounds.right {
                    self.bounds.right = rect.right;
                }
                self.last_bottom = rect.bottom;
                return;
            }
        }

        if self.span_len > 0 {
            let last = &mut self.span_buf[self.span_len - 1];
            if last.top != rect.top {
                self.flush_span();
            } else if last.right == rect.left {
                last.right = rect.right;
                return;
            }
        }

        if self.span_len < STACK_SPAN_CAP {
            self.span_buf[self.span_len] = rect;
            self.span_len += 1;
        } else {
            let first_left = self.span_buf[0].left;
            if first_left < self.bounds.left {
                self.bounds.left = first_left;
            }
            if self.out_len == 0 {
                self.first_top = self.span_buf[0].top;
            }
            for i in 0..self.span_len {
                let r = self.span_buf[i];
                let idx = self.out_len;
                self.write_rect(idx, r);
                self.out_len += 1;
                if r.right > self.bounds.right {
                    self.bounds.right = r.right;
                }
                self.last_bottom = r.bottom;
            }
            self.span_len = 0;

            let idx = self.out_len;
            self.write_rect(idx, rect);
            self.out_len += 1;
            self.overflowed_span_active = true;
            self.overflowed_last = rect;
            if rect.right > self.bounds.right {
                self.bounds.right = rect.right;
            }
            self.last_bottom = rect.bottom;
            self.prev_head = self.out_len;
            self.prev_tail = self.out_len;
        }
    }

    #[inline(always)]
    fn flush_span(&mut self) {
        if self.span_len == 0 {
            return;
        }
        let span_len = self.span_len;
        let span_slice = &self.span_buf[..span_len];

        let mut merged = false;
        let prev_len = self.prev_tail.saturating_sub(self.prev_head);
        if prev_len == span_len && span_len > 0 {
            if let Some(buf) = self.out.as_deref_mut()
                && self.prev_tail <= buf.len()
            {
                let prev_band = &mut buf[self.prev_head..self.prev_tail];
                if span_slice[0].top == prev_band[0].bottom
                    && bands_lr_equal(prev_band, span_slice)
                {
                    let new_bottom = span_slice[0].bottom;
                    for r in prev_band.iter_mut() {
                        r.bottom = new_bottom;
                    }
                    self.last_bottom = new_bottom;
                    merged = true;
                }
            }
        }

        if !merged {
            let first = span_slice[0];
            let last = span_slice[span_len - 1];
            if self.out_len == 0 {
                self.first_top = first.top;
            }
            if first.left < self.bounds.left {
                self.bounds.left = first.left;
            }
            if last.right > self.bounds.right {
                self.bounds.right = last.right;
            }
            self.last_bottom = last.bottom;

            let new_head = self.out_len;
            if let Some(buf) = self.out.as_deref_mut() {
                let mut i = 0;
                while i < span_len {
                    let dst_idx = new_head + i;
                    if dst_idx < buf.len() {
                        buf[dst_idx] = span_slice[i];
                    }
                    i += 1;
                }
            }
            self.out_len += span_len;
            self.prev_head = new_head;
            self.prev_tail = self.out_len;
        }

        self.span_len = 0;
    }

    #[inline(always)]
    fn finish(mut self) -> (usize, UiRect) {
        if self.span_len > 0 {
            self.flush_span();
        }
        if self.out_len > 0 {
            self.bounds.top = self.first_top;
            self.bounds.bottom = self.last_bottom;
            (self.out_len, self.bounds)
        } else {
            (0, UiRect::EMPTY)
        }
    }
}

#[inline(always)]
fn copy_or_count(src: &[UiRect], out: Option<&mut [UiRect]>) -> (usize, UiRect) {
    if src.is_empty() {
        return (0, UiRect::EMPTY);
    }
    let mut raster = Rasterizer::new(out);
    for &r in src {
        if !r.is_empty() {
            raster.push(r);
        }
    }
    raster.finish()
}

pub fn region_boolean_op_slices(
    op_mask: u32,
    lhs: &[UiRect],
    rhs: &[UiRect],
    out: Option<&mut [UiRect]>,
) -> (usize, UiRect) {
    let op = op_mask & 0x7;

    if lhs.is_empty() && rhs.is_empty() {
        return (0, UiRect::EMPTY);
    }
    if lhs.is_empty() {
        return if ((op >> LHS_AFTER_RHS) & 1) != 0 {
            copy_or_count(rhs, out)
        } else {
            (0, UiRect::EMPTY)
        };
    }
    if rhs.is_empty() {
        return if ((op >> LHS_BEFORE_RHS) & 1) != 0 {
            copy_or_count(lhs, out)
        } else {
            (0, UiRect::EMPTY)
        };
    }

    if lhs.len() == 1 && rhs.len() == 1 {
        let a = lhs[0];
        let b = rhs[0];
        if a.is_empty() {
            return if ((op >> LHS_AFTER_RHS) & 1) != 0 && !b.is_empty() {
                if let Some(buf) = out
                    && !buf.is_empty()
                {
                    buf[0] = b;
                }
                (1, b)
            } else {
                (0, UiRect::EMPTY)
            };
        }
        if b.is_empty() {
            return if ((op >> LHS_BEFORE_RHS) & 1) != 0 {
                if let Some(buf) = out
                    && !buf.is_empty()
                {
                    buf[0] = a;
                }
                (1, a)
            } else {
                (0, UiRect::EMPTY)
            };
        }
        if !rects_overlap_strict(a, b) && op == OP_AND {
            return (0, UiRect::EMPTY);
        }
        if op == OP_AND {
            let inter = rect_intersection(a, b);
            if inter.is_empty() {
                return (0, UiRect::EMPTY);
            }
            if let Some(buf) = out
                && !buf.is_empty()
            {
                buf[0] = inter;
            }
            return (1, inter);
        }
    }

    let mut spanner = OuterSpanner::new(lhs, rhs);
    let mut raster = Rasterizer::new(out);

    while !spanner.is_done() {
        let lhs_band = spanner.lhs;
        let rhs_band = spanner.rhs;
        let (inside, top, bottom) = spanner.next();
        let mut inner = InnerSpanner::new(lhs_band, rhs_band, inside);
        while !inner.is_done() {
            let (inner_inside, left, right) = inner.next();
            if ((op >> inner_inside) & 1) != 0 && left < right && top < bottom {
                raster.push(UiRect::new(left, top, right, bottom));
            }
        }
    }

    raster.finish()
}

/// Computes `lhs <op> rhs` matching `android::Region::boolean_operation`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_region_boolean_op(
    op: u32,
    lhs: *const UiRect,
    lhs_len: usize,
    rhs: *const UiRect,
    rhs_len: usize,
    out: *mut UiRect,
    out_cap: usize,
    out_bounds: *mut UiRect,
) -> usize {
    let lhs_slice: &[UiRect] = if lhs.is_null() || lhs_len == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(lhs, lhs_len) }
    };

    let rhs_slice: &[UiRect] = if rhs.is_null() || rhs_len == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(rhs, rhs_len) }
    };

    let out_slice: Option<&mut [UiRect]> = if out.is_null() || out_cap == 0 {
        None
    } else {
        Some(unsafe { core::slice::from_raw_parts_mut(out, out_cap) })
    };

    let (needed, bounds) = region_boolean_op_slices(op, lhs_slice, rhs_slice, out_slice);
    if !out_bounds.is_null() {
        unsafe {
            out_bounds.write(bounds);
        }
    }
    needed
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn r(left: i32, top: i32, right: i32, bottom: i32) -> UiRect {
        UiRect::new(left, top, right, bottom)
    }

    #[test]
    fn test_union_touching_band_coalescing() {
        let a = [r(0, 0, 100, 50)];
        let b = [r(0, 50, 100, 100)];
        let mut out = [UiRect::EMPTY; 4];
        let mut bounds = UiRect::EMPTY;
        let n = unsafe {
            yasvara_ui_region_boolean_op(
                OP_OR,
                a.as_ptr(),
                a.len(),
                b.as_ptr(),
                b.len(),
                out.as_mut_ptr(),
                out.len(),
                &mut bounds,
            )
        };
        assert_eq!(n, 1);
        assert_eq!(out[0], r(0, 0, 100, 100));
        assert_eq!(bounds, r(0, 0, 100, 100));
    }

    #[test]
    fn test_and_disjoint_and_overlapping() {
        let a = [r(0, 0, 50, 50)];
        let b = [r(25, 25, 100, 100)];
        let mut out = [UiRect::EMPTY; 4];
        let mut bounds = UiRect::EMPTY;
        let n = unsafe {
            yasvara_ui_region_boolean_op(
                OP_AND,
                a.as_ptr(),
                a.len(),
                b.as_ptr(),
                b.len(),
                out.as_mut_ptr(),
                out.len(),
                &mut bounds,
            )
        };
        assert_eq!(n, 1);
        assert_eq!(out[0], r(25, 25, 50, 50));
        assert_eq!(bounds, r(25, 25, 50, 50));

        let c = [r(60, 60, 80, 80)];
        let n2 = unsafe {
            yasvara_ui_region_boolean_op(
                OP_AND,
                a.as_ptr(),
                a.len(),
                c.as_ptr(),
                c.len(),
                out.as_mut_ptr(),
                out.len(),
                &mut bounds,
            )
        };
        assert_eq!(n2, 0);
        assert_eq!(bounds, UiRect::EMPTY);
    }

    #[test]
    fn test_sub_and_xor_hole() {
        let outer = [r(0, 0, 100, 100)];
        let inner = [r(20, 20, 80, 80)];
        let mut out = [UiRect::EMPTY; 8];
        let mut bounds = UiRect::EMPTY;
        let n = unsafe {
            yasvara_ui_region_boolean_op(
                OP_NAND,
                outer.as_ptr(),
                outer.len(),
                inner.as_ptr(),
                inner.len(),
                out.as_mut_ptr(),
                out.len(),
                &mut bounds,
            )
        };
        assert_eq!(n, 4);
        assert_eq!(out[0], r(0, 0, 100, 20));
        assert_eq!(out[1], r(0, 20, 20, 80));
        assert_eq!(out[2], r(80, 20, 100, 80));
        assert_eq!(out[3], r(0, 80, 100, 100));
        assert_eq!(bounds, r(0, 0, 100, 100));

        let n_xor = unsafe {
            yasvara_ui_region_boolean_op(
                OP_XOR,
                outer.as_ptr(),
                outer.len(),
                outer.as_ptr(),
                outer.len(),
                out.as_mut_ptr(),
                out.len(),
                &mut bounds,
            )
        };
        assert_eq!(n_xor, 0);
        assert_eq!(bounds, UiRect::EMPTY);
    }
}
