// SPDX-License-Identifier: MIT

//! The generation grammar (`minitts::Grammar`) and the exponential-race
//! (Gumbel-max) categorical sampler (`minitts::draw`), ported from
//! `vendor/neutts/runtime/src/runtime/models/minitts/minitts.cpp`.
//!
//! The grammar constrains which event classes may be drawn at each frame so
//! that the emitted stream always parses into well-formed units:
//! START (unit onset, sub-slotted), DUR (unit duration), END (unit end,
//! sub-slotted), pause DURs, and EOS.

use super::backbone::{DUR0, DUR_MAX, EOS, END0, FRAME, F, NE, RES, START0};

/// Sub-slots per frame.
pub const STEPS: i32 = 4;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Phase {
    Free,
    Stress,
    Open,
    Gap,
    Pause,
    Trail,
}

pub struct Grammar {
    pub n_units: usize,
    pub done: usize,
    pub phase: Phase,
    pub last_end: f64,
    pub start: f64,
    pub end: f64,
    pub until: f64,
    pub has_end: bool,
}

#[inline]
fn time(frames: i32, o: i32) -> f64 {
    frames as f64 * F + o as f64 * RES
}

/// `(sub-slot, fits)`: does time `t` land exactly on sub-slot `o` of frame
/// `frames`?
fn slot(t: f64, frames: i32) -> (i32, bool) {
    let j0 = frames as f64 * F;
    let o = ((t - j0) / RES).round_ties_even() as i32;
    (o, (0..STEPS).contains(&o) && (t - (j0 + o as f64 * RES)).abs() < 1e-6)
}

impl Grammar {
    pub fn new(n_units: usize, ref_timed: bool) -> Self {
        let mut g = Self {
            n_units,
            done: 0,
            phase: Phase::Free,
            last_end: 0.0,
            start: 0.0,
            end: 0.0,
            until: 0.0,
            has_end: false,
        };
        if ref_timed && n_units != 0 {
            g.phase = Phase::Pause;
            g.until = 0.0;
        }
        g
    }

    /// Fill `al` (NE bytes) with the allowed classes and return a forced
    /// class (>= 0) or -1 to sample.
    pub fn allowed(&self, frames: i32, al: &mut [u8]) -> i32 {
        al.iter_mut().for_each(|v| *v = 0);
        let k = self.done;
        if self.phase == Phase::Gap {
            let last = self.done == self.n_units;
            let (o, _) = slot(self.last_end, frames);
            let e = (self.last_end / RES).round_ties_even() as i32;
            for g in 1..=DUR_MAX {
                al[(DUR0 + g) as usize] = (!last || (e + g) % STEPS == 0) as u8;
            }
            if last {
                al[EOS as usize] = (o == 0) as u8;
            } else if (0..STEPS).contains(&o) {
                al[(START0 + o) as usize] = 1;
            }
            return -1;
        }
        if self.phase == Phase::Pause || self.phase == Phase::Trail {
            let (o, fits) = slot(self.until, frames);
            if fits {
                return if self.phase == Phase::Trail { EOS } else { START0 + o };
            }
            al[FRAME as usize] = 1;
            return -1;
        }
        if self.phase == Phase::Stress {
            for g in 1..=DUR_MAX {
                al[(DUR0 + g) as usize] = 1;
            }
            return -1;
        }
        if self.phase == Phase::Open {
            if !self.has_end {
                al[FRAME as usize] = 1;
                for o in 0..STEPS {
                    al[(END0 + o) as usize] =
                        (time(frames, o) >= self.start + RES - 1e-6) as u8;
                }
                return -1;
            }
            let (o, fits) = slot(self.end, frames);
            if fits {
                return END0 + o;
            }
            al[FRAME as usize] = 1;
            return -1;
        }
        // Free
        al[FRAME as usize] = 1;
        if k < self.n_units {
            for o in 0..STEPS {
                al[(START0 + o) as usize] = (time(frames, o) >= self.last_end - 1e-6) as u8;
            }
            return -1;
        }
        al[EOS as usize] = 1;
        -1
    }

    pub fn advance(&mut self, c: i32, frames: i32) {
        if c >= START0 && c < END0 {
            self.start = time(frames, c - START0);
            self.phase = Phase::Stress;
        } else if self.phase == Phase::Gap && c >= DUR0 && c < NE as i32 {
            self.until = self.last_end + (c - DUR0) as f64 * RES;
            self.phase = if self.done == self.n_units {
                Phase::Trail
            } else {
                Phase::Pause
            };
        } else if c >= DUR0 && c < NE as i32 {
            self.end = self.start + (c - DUR0) as f64 * RES;
            self.has_end = true;
            self.phase = Phase::Open;
        } else if c >= END0 && c < DUR0 {
            self.last_end = if self.has_end {
                self.end
            } else {
                time(frames, c - END0)
            };
            self.done += 1;
            self.has_end = false;
            self.phase = Phase::Gap;
        }
    }
}

/// The reference's `draw`: categorical sampling via the exponential race —
/// `p = softmax(lg)` restricted to allowed classes, then `argmax p[i]/q[i]`
/// with `q` exponential(1). First index wins ties (`r > bv`).
pub fn draw(lg: &[f32], al: &[u8], q: &[f32]) -> i32 {
    let n = lg.len();
    let mut mx = f32::NEG_INFINITY;
    for i in 0..n {
        if al[i] != 0 {
            mx = mx.max(lg[i]);
        }
    }
    let mut p = vec![0.0f32; n];
    let mut sum = 0.0f32;
    for i in 0..n {
        if al[i] != 0 {
            p[i] = (lg[i] - mx).exp();
            sum += p[i];
        }
    }
    let inv = 1.0 / sum;
    let mut best = -1i32;
    let mut bv = -1.0f32;
    for i in 0..n {
        p[i] *= inv;
        let r = p[i] / q[i];
        if best < 0 || r > bv {
            best = i as i32;
            bv = r;
        }
    }
    best
}