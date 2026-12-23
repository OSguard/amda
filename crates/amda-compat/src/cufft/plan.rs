//! All lengths and strides are in elements. Only the two endpoints see
//! user layouts. Interior passes alternate between dense complex buffers.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum Table {
    None,
    Roots(u64),
    Chirp(u64),
    Spectrum(u64),
}

fn root(k: u64, n: u64) -> [f64; 2] {
    // Reduce before conversion, including the quadratic Bluestein phase.
    let j = (k % n) as i64;
    let j = if j > n as i64 / 2 { j - n as i64 } else { j };
    let (s, c) = (-std::f64::consts::TAU * (j as f64 / n as f64)).sin_cos();
    [c, s]
}
fn product([x, y]: [f64; 2], [u, v]: [f64; 2]) -> [f64; 2] {
    [x * u - y * v, x * v + y * u]
}

impl Table {
    pub fn values(self) -> Vec<[f64; 2]> {
        match self {
            Self::None => vec![],
            Self::Roots(n) => (0..n).map(|k| root(k, n)).collect(),
            Self::Chirp(n) => (0..n).map(|k| root(k * k, 2 * n)).collect(),
            Self::Spectrum(n) => {
                // Symmetric convolution kernel, pre-scaled for unnormalised inverse.
                let m = (2 * n - 1).next_power_of_two() as usize;
                let mut v = vec![[0.; 2]; m];
                for k in 0..n {
                    let [x, y] = root(k * k, 2 * n);
                    let z = [x / m as f64, -y / m as f64];
                    for i in [k as usize, (m - k as usize) % m] {
                        v[i.reverse_bits() >> (usize::BITS - m.ilog2())] = z;
                    }
                }
                let mut h = 1;
                while h < m {
                    for j in 0..h {
                        let w = root(j as u64, 2 * h as u64);
                        for i in (j..m).step_by(2 * h) {
                            let [a, b] = v[i];
                            let [c, d] = product(v[i + h], w);
                            v[i] = [a + c, b + d];
                            v[i + h] = [a - c, b - d];
                        }
                    }
                    h *= 2;
                }
                v
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Layout {
    // batch, planes, rows, columns
    pitch: [u64; 4],
    implicit: bool,
}
impl Layout {
    fn new(
        shape: [u64; 3],
        batch: u64,
        embed: Option<[u64; 3]>,
        stride: i64,
        dist: i64,
    ) -> Result<Self> {
        let [a, b, n] = embed.unwrap_or(shape);
        let implicit = embed.is_none();
        let s = if implicit { 1 } else { positive(stride)? };
        let row = s.checked_mul(n).ok_or(SIZE)?;
        let plane = row.checked_mul(b).ok_or(SIZE)?;
        let delta = if implicit {
            plane.checked_mul(a).ok_or(SIZE)?
        } else if batch == 1 {
            0
        } else {
            positive(dist)?
        };
        let pitch = [delta, plane, row, s];
        let mut last = 0u64;
        for (len, p) in [batch, shape[0], shape[1], shape[2]].into_iter().zip(pitch) {
            last = last
                .checked_add((len - 1).checked_mul(p).ok_or(SIZE)?)
                .ok_or(SIZE)?;
        }
        if last >= isize::MAX as u64 / 16 {
            return Err(SIZE);
        }
        Ok(Self { pitch, implicit })
    }
}

pub(super) struct Spec {
    pub kind: i32,
    pub bytes: u64,
    pub capacity: u64,
    shape: [u64; 3],
    batch: u64,
    input: Layout,
    output: Layout,
}
pub(super) struct Pass {
    pub op: usize,
    pub grid: u32,
    pub table: Table,
    pub args: [u64; 12],
}
#[derive(Default)]
struct Schedule(Vec<Pass>);
impl Schedule {
    fn add(&mut self, op: usize, table: Table, n: u64, count: u64, mode: u64, params: [u64; 6]) {
        let grid = if op == 3 {
            count / 256
        } else if op == 0 {
            count.div_ceil(params[0])
        } else {
            count.div_ceil(128)
        };
        let mut args = [0; 12];
        args[3..6].copy_from_slice(&[n, count, mode]);
        args[6..].copy_from_slice(&params);
        if op == 1 {
            args[11] = grid;
        }
        self.0.push(Pass {
            op,
            table,
            grid: grid as u32,
            args,
        });
    }
    fn map(&mut self, table: Table, n: u64, count: u64, mode: u64, a: u64, b: u64) {
        self.add(1, table, n, count, mode, [a, b, 0, 0, 0, 0]);
    }
    fn transpose(&mut self, count: u64, a: u64, b: u64, twiddle: bool, inverse: bool) {
        if a == 1 || b == 1 {
            return;
        }
        let n = a * b;
        let tiled = a.is_multiple_of(16) && b.is_multiple_of(16);
        self.add(
            if tiled { 3 } else { 1 },
            if twiddle {
                Table::Roots(n)
            } else {
                Table::None
            },
            n,
            count,
            4,
            [a, b, twiddle as u64, inverse as u64, 0, 0],
        );
    }
    fn fft(&mut self, n: u64, count: u64, inverse: bool) {
        if n == 1 {
            return;
        }
        let mut left = n;
        let mut a = 1;
        for r in [2, 3, 5, 7, 11, 13] {
            while left.is_multiple_of(r) {
                left /= r;
                if a * r <= 1024 {
                    a *= r;
                }
            }
        }
        if left != 1 {
            let m = (2 * n - 1).next_power_of_two();
            let padded = count / n * m;
            self.map(Table::Chirp(n), m, padded, 5, n, inverse as u64);
            self.fft(m, padded, false);
            self.map(Table::Spectrum(n), m, padded, 6, 0, 0);
            self.fft(m, padded, true);
            self.map(Table::Chirp(n), n, count, 7, m, inverse as u64);
        } else if a == n {
            let span = (1024 / n) * n;
            self.add(
                0,
                Table::Roots(n),
                n,
                count,
                inverse as u64,
                [span, 0, 0, 0, 0, 0],
            );
        } else {
            // Four-step Cooley-Tukey. The middle transpose also multiplies
            // by W_N^(frequency * column). Restore natural order at the end.
            // Keep both factors tile-friendly, especially at 2048/4096.
            if n.is_power_of_two() {
                a = 1 << n.ilog2().div_ceil(2).min(10);
            }
            let b = n / a;
            self.transpose(count, a, b, false, false);
            self.fft(a, count, inverse);
            self.transpose(count, b, a, true, inverse);
            self.fft(b, count, inverse);
            self.transpose(count, a, b, false, false);
        }
    }
    fn outer(&mut self, [a, b, n]: [u64; 3], count: u64, inverse: bool) {
        for (len, tail) in [(b, n), (a, b * n)] {
            self.transpose(count, len, tail, false, false);
            self.fft(len, count, inverse);
            self.transpose(count, tail, len, false, false);
        }
    }
}

fn positive(v: i64) -> Result<u64> {
    if v > 0 {
        Ok(v as u64)
    } else {
        Err(SIZE)
    }
}
unsafe fn dims<I: Copy + Into<i64>>(ptr: *const I, rank: i32) -> Result<[u64; 3]> {
    if ptr.is_null() || !(1..=3).contains(&rank) {
        return Err(VALUE);
    }
    let mut shape = [1; 3];
    for (i, d) in shape[3 - rank as usize..].iter_mut().enumerate() {
        *d = positive((*ptr.add(i)).into())?;
    }
    Ok(shape)
}

impl Spec {
    pub fn new<I: Copy + Into<i64>>(
        rank: i32,
        n: *const I,
        ie: *const I,
        is: i64,
        id: i64,
        oe: *const I,
        os: i64,
        od: i64,
        kind: i32,
        batch: i64,
    ) -> Result<Self> {
        let shape = unsafe { dims(n, rank)? };
        let batch = positive(batch)?;
        let bytes = match kind {
            C2C | R2C | C2R => 8,
            Z2Z | D2Z | Z2D => 16,
            _ => return Err(TYPE),
        };
        let mut total = batch;
        for d in shape {
            total = total.checked_mul(d).ok_or(SIZE)?;
        }
        if total > i32::MAX as u64 {
            return Err(SIZE);
        }
        let layout = |ptr: *const I, s, d, half| {
            let mut size = shape;
            if half {
                size[2] = shape[2] / 2 + 1;
            }
            let embed = if ptr.is_null() {
                None
            } else {
                Some(unsafe { dims(ptr, rank)? })
            };
            Layout::new(size, batch, embed, s, d)
        };
        let mut spec = Self {
            shape,
            batch,
            kind,
            bytes,
            capacity: 0,
            input: layout(ie, is, id, matches!(kind, C2R | Z2D))?,
            output: layout(oe, os, od, matches!(kind, R2C | D2Z))?,
        };
        let passes = spec.passes(false, false);
        spec.capacity = if passes.len() == 1 {
            0
        } else {
            passes.iter().map(|p| p.args[4]).max().unwrap()
        };
        if spec.capacity > i32::MAX as u64 {
            return Err(SIZE);
        }
        Ok(spec)
    }
    pub fn work(&self) -> usize {
        (self.capacity * self.bytes * 2) as usize
    }
    pub fn passes(&self, inverse: bool, inplace: bool) -> Vec<Pass> {
        let [a, b, n] = self.shape;
        let rows = self.batch * a * b;
        let real_in = matches!(self.kind, R2C | D2Z);
        let real_out = matches!(self.kind, C2R | Z2D);
        let real = real_in || real_out;
        let packed = real && n % 2 == 0;
        let m = if packed { n / 2 } else { n };
        let h = if real { n / 2 + 1 } else { n };
        let endpoint = |s: &mut Schedule, l: Layout, r: bool, out: bool| {
            let len = if r { m } else { h };
            let [mut dist, mut plane, mut row, stride] = l.pitch;
            if inplace && r && l.implicit {
                row = 2 * h;
                plane = row * b;
                dist = plane * a;
            }
            s.add(
                2,
                Table::None,
                len,
                rows * len,
                out as u64 + 2 * r as u64 + 4 * (packed && r) as u64,
                [a, b, dist, plane, row, stride],
            );
        };
        let mut s = Schedule::default();
        endpoint(&mut s, self.input, real_in, false);
        let roots = if packed { Table::Roots(n) } else { Table::None };
        if real_out {
            s.outer([a, b, h], rows * h, true);
            s.map(roots, m, rows * m, 3, n, h);
        }
        s.fft(m, rows * m, inverse);
        if real_in {
            s.map(roots, h, rows * h, 2, n, m);
        }
        if !real_out {
            s.outer([a, b, h], rows * h, inverse);
        }
        endpoint(&mut s, self.output, real_out, true);
        // Contiguous complex data can be consumed and produced directly.
        // A single Stockham pass is safe even in place: rows are disjoint
        // and all source loads finish before the first global store.
        let dense = |layout: Layout| {
            let [dist, plane, row, stride] = layout.pitch;
            stride == 1
                && (b == 1 || row == h)
                && (a == 1 || plane == b * h)
                && (self.batch == 1 || dist == a * b * h)
        };
        if !real && s.0.len() > 2 && dense(self.input) && dense(self.output) {
            s.0.pop();
            s.0.remove(0);
        } else if real && s.0.len() > 2 {
            if real_in && dense(self.output) {
                s.0.pop();
            }
            if real_out && dense(self.input) {
                s.0.remove(0);
            }
        }
        s.0
    }
}
