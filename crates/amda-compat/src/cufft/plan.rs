//! All lengths and strides are in elements. Only the two endpoints see
//! user layouts. Interior passes alternate between dense complex buffers.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum Table {
    None,
    Roots(u64),
    Split(u64, u64),
    Chirp(u64),
    Spectrum(u64),
    Convolution(u64),
    ChirpedColumns(u64, u64, u64),
    SpectralColumns(u64, u64, u64),
    ExtractColumns(u64, u64),
    Plane(u64, u64),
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
            // Contiguous twiddle reads on the transposed store.
            Self::Split(a, b) => {
                let mut table = Vec::with_capacity((a * b + a) as usize);
                for k in 0..b {
                    for j in 0..a {
                        table.push(root(j * k, a * b));
                    }
                }
                // Append the butterfly roots W_A after the A*B cross terms.
                table.extend(Self::Roots(a).values());
                table
            }
            Self::Chirp(n) => (0..n).map(|k| root(k * k, 2 * n)).collect(),
            Self::Plane(n, b) => {
                let mut v = Self::Roots(n).values();
                v.extend(Self::Roots(b).values());
                v
            }
            Self::ChirpedColumns(a, b, n) => {
                let mut v = Self::Split(a, b).values();
                v.extend(Self::Chirp(n).values());
                v
            }
            Self::SpectralColumns(a, b, n) => {
                let mut v = Self::Split(b, a).values();
                v.extend(Self::Spectrum(n).values());
                v
            }
            Self::ExtractColumns(a, n) => {
                let mut v = Self::Roots(a).values();
                v.extend(Self::Chirp(n).values());
                v
            }
            Self::Convolution(n) => {
                let mut v = Self::Roots((2 * n - 1).next_power_of_two()).values();
                v.extend(Self::Spectrum(n).values());
                v.extend(Self::Chirp(n).values());
                v
            }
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
    buffers: u64,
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
struct Schedule {
    passes: Vec<Pass>,
    mixed_limit: u64,
}
impl Schedule {
    fn add(&mut self, op: usize, table: Table, n: u64, count: u64, mode: u64, params: [u64; 6]) {
        let grid = if op == 3 {
            count / n * params[0].div_ceil(16) * params[1].div_ceil(16)
        } else if op == 0 || op >= 4 {
            count.div_ceil(params[0])
        } else {
            count.div_ceil(128)
        };
        let mut args = [0; 12];
        args[3..6].copy_from_slice(&[n, count, mode]);
        args[6..].copy_from_slice(&params);
        self.passes.push(Pass {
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
        let tiled = a >= 16 && b >= 16;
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
    fn bundle(&self, n: u64, stride: u64) -> u64 {
        let power = n.is_power_of_two() && n >= 8;
        let limit = if power { 4096 } else { self.mixed_limit };
        (1..=(limit / n).min(stride))
            .rev()
            .find(|&p| stride.is_multiple_of(p) && (!power || p.is_power_of_two()))
            .unwrap_or(1)
    }
    // A block handles either whole rows or one bundle of adjacent columns.
    // Modes 0/1 keep the layout, 2/3 pack real data, 4/5 also transpose
    // and multiply by the cross term. Odd modes implement inverse FFTs.
    fn local(&mut self, n: u64, count: u64, stride: u64, mode: u64, pitch: u64) {
        let power = n.is_power_of_two() && n >= 8;
        let short =
            power && n >= 16 && mode < 2 && (if stride == 1 { n <= 1024 } else { n <= 128 });
        let columns = if short {
            self.bundle(n, stride).min(2048 / n)
        } else {
            self.bundle(n, stride)
        };
        let span = if stride != 1 {
            columns * n
        } else if short {
            count.next_power_of_two().clamp(256, 2048)
        } else if power {
            count.next_power_of_two().clamp(1024, 4096)
        } else {
            // Fit a full radix-three stage in one iteration per lane.
            let mut limit = self.mixed_limit;
            if n.is_multiple_of(3) && n <= 3072 {
                limit = limit.min(3072);
            }
            limit / n * n
        };
        let (e, f) = if power {
            (columns.ilog2() as u64, n.ilog2() as u64)
        } else {
            // One nibble per stage, low radix first. Stockham handles
            // only smooth lengths <= 4096, hence at most 12 stages.
            let mut radices = 0;
            let mut left = n;
            let mut shift = 0;
            for r in [9, 8, 4, 2, 5, 3, 7, 11, 13] {
                while left.is_multiple_of(r) {
                    radices |= r << shift;
                    shift += 4;
                    left /= r;
                }
            }
            debug_assert_eq!(left, 1);
            // Put a fusable butterfly on the input side when possible.
            if mode != 3 && shift > 4 && radices & 15 == 2 {
                for bit in (4..shift).step_by(4) {
                    let r = (radices >> bit) & 15;
                    if matches!(r, 3..=5 | 7..=9) && (bit != shift - 4 || mode == 2 || mode >= 4) {
                        let swap = r ^ (radices & 15);
                        radices ^= swap | (swap << bit);
                        break;
                    }
                }
            }
            (radices, (1u64 << 24).div_ceil(n * columns))
        };
        self.add(
            if short {
                5
            } else if power {
                4
            } else {
                0
            },
            if mode >= 4 {
                Table::Split(n, stride)
            } else {
                Table::Roots(if mode >= 2 { 2 * n } else { n })
            },
            n,
            count,
            mode,
            [span, columns, stride, pitch, e, f],
        );
    }
    fn columns(&mut self, n: u64, count: u64, stride: u64, inverse: bool) {
        if n == 1 {
            return;
        }
        let mut left = n;
        for r in [2, 3, 5, 7, 11, 13] {
            while left.is_multiple_of(r) {
                left /= r;
            }
        }
        if left == 1 && self.bundle(n, stride) >= 4 {
            self.local(n, count, stride, inverse as u64, 0);
        } else {
            self.transpose(count, n, stride, false, false);
            self.fft(n, count, inverse);
            self.transpose(count, stride, n, false, false);
        }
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
            if m <= 4096 && padded <= i32::MAX as u64 {
                // Both transforms and the product stay in one workgroup.
                self.add(
                    4,
                    Table::Convolution(n),
                    m,
                    padded,
                    6 + inverse as u64,
                    [
                        padded.next_power_of_two().clamp(1024, 4096),
                        1,
                        1,
                        n,
                        0,
                        m.ilog2() as u64,
                    ],
                );
                return;
            }
            // Split the padded transform into two column FFTs. The inner
            // axis can do both directions and the product in one block.
            // Keep at least four adjacent columns per block on both axes.
            if m <= 1024 * 1024 && padded <= i32::MAX as u64 {
                let a = 1 << (m.ilog2() / 2);
                let b = m / a;
                for (len, stride, mode, table) in [
                    (a, b, 10 + inverse as u64, Table::ChirpedColumns(a, b, n)),
                    (b, a, 12, Table::SpectralColumns(a, b, n)),
                    (a, b, 14 + inverse as u64, Table::ExtractColumns(a, n)),
                ] {
                    let cols = self.bundle(len, stride);
                    self.add(
                        4,
                        table,
                        len,
                        padded,
                        mode,
                        [
                            len * cols,
                            cols,
                            stride,
                            n,
                            cols.ilog2() as u64,
                            len.ilog2() as u64,
                        ],
                    );
                }
                return;
            }
            self.map(Table::Chirp(n), m, padded, 5, n, inverse as u64);
            self.fft(m, padded, false);
            self.map(Table::Spectrum(n), m, padded, 6, 0, 0);
            self.fft(m, padded, true);
            self.map(Table::Chirp(n), n, count, 7, m, inverse as u64);
        } else if n <= self.mixed_limit || (n.is_power_of_two() && n <= 4096) {
            self.local(n, count, 1, inverse as u64, 0);
        } else {
            // Transform A columns, transpose with W_N^(j*k), transform B
            // columns. The final matrix [frequency B, frequency A] is dense.
            if n.is_power_of_two() {
                a = 1 << (n.ilog2() / 2).min(10);
            } else if let Some(divisor) = (2..=1024.min(n.isqrt()))
                .rev()
                .find(|&x| n.is_multiple_of(x) && n / x <= 1024)
            {
                a = divisor;
            }
            let mut b = n / a;
            if self.bundle(a, b) < 3 && self.bundle(b, a) >= 3 {
                std::mem::swap(&mut a, &mut b);
            }
            if self.bundle(a, b) >= 3 {
                // Fold the middle transpose and product into A's stores.
                self.local(a, count, b, 4 + inverse as u64, 0);
                if self.bundle(b, a) >= 3 {
                    self.local(b, count, a, inverse as u64, 0);
                } else {
                    self.columns(b, count, a, inverse);
                }
            } else {
                self.transpose(count, a, b, false, false);
                self.fft(a, count, inverse);
                self.transpose(count, b, a, true, inverse);
                self.fft(b, count, inverse);
                self.transpose(count, a, b, false, false);
            }
        }
    }
    fn outer(&mut self, [a, b, n]: [u64; 3], count: u64, inverse: bool) {
        for (len, tail) in [(b, n), (a, b * n)] {
            self.columns(len, count, tail, inverse);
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
            buffers: 0,
            input: layout(ie, is, id, matches!(kind, C2R | Z2D))?,
            output: layout(oe, os, od, matches!(kind, R2C | D2Z))?,
        };
        // Compact real batches may require staging only when aliased.
        let passes = spec.passes(false, true);
        spec.buffers = (passes.len() - 1).min(2) as u64;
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
        (self.capacity * self.bytes * self.buffers) as usize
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
        let mut s = Schedule {
            passes: Vec::new(),
            mixed_limit: 32768 / self.bytes,
        };
        let dense = |layout: Layout, h: u64| {
            let [dist, plane, row, stride] = layout.pitch;
            stride == 1
                && (b == 1 || row == h)
                && (a == 1 || plane == b * h)
                && (self.batch == 1 || dist == a * b * h)
        };
        let dense_real = packed && dense(if real_in { self.input } else { self.output }, n);
        let mut rest = m;
        for radix in [2, 3, 5, 7, 11, 13] {
            while rest.is_multiple_of(radix) {
                rest /= radix;
            }
        }
        if dense_real
            && ((m.is_power_of_two() && (8..=4096).contains(&m))
                || (m >= 2 && m <= s.mixed_limit && rest == 1))
            && dense(if real_in { self.output } else { self.input }, h)
        {
            if real_out {
                s.outer([a, b, h], rows * h, true);
            }
            let implicit = if real_in {
                self.input.implicit
            } else {
                self.output.implicit
            };
            let pitch = if inplace && implicit { h } else { m };
            // For an aliased single pass, row distances must match. Explicit
            // compact layouts cannot expand in place across block boundaries.
            let stage = inplace && !implicit && rows > 1 && a * b == 1;
            if stage && real_in {
                endpoint(&mut s, self.input, true, false);
            }
            s.local(m, rows * m, 1, if real_in { 2 } else { 3 }, pitch);
            if stage && real_out {
                endpoint(&mut s, self.output, true, true);
            }
            if real_in {
                s.outer([a, b, h], rows * h, false);
            }
            return s.passes;
        }
        endpoint(&mut s, self.input, real_in, false);
        let roots = if packed { Table::Roots(n) } else { Table::None };
        if real_out {
            s.outer([a, b, h], rows * h, true);
            s.map(roots, m, rows * m, 3, n, h);
        }
        // An entire power-of-two plane fits in one LDS buffer. The
        // second dimension then uses all columns in the same block.
        let plane = !real && b >= 8 && n >= 8 && (b * n).is_power_of_two() && b * n <= 4096;
        if plane {
            let count = rows * n;
            s.add(
                4,
                Table::Plane(n, b),
                n,
                count,
                8 + inverse as u64,
                [
                    count.next_power_of_two().clamp(1024, 4096),
                    1,
                    1,
                    b,
                    0,
                    n.ilog2() as u64,
                ],
            );
            s.columns(a, count, b * n, inverse);
        } else {
            s.fft(m, rows * m, inverse);
        }
        if real_in {
            s.map(roots, h, rows * h, 2, n, m);
        }
        if !real_out && !plane {
            s.outer([a, b, h], rows * h, inverse);
        }
        endpoint(&mut s, self.output, real_out, true);
        // Contiguous complex data can be consumed and produced directly.
        // A single Stockham pass is safe even in place: rows are disjoint
        // and all source loads finish before the first global store.
        if !real && s.passes.len() > 2 && dense(self.input, h) && dense(self.output, h) {
            s.passes.pop();
            s.passes.remove(0);
        } else if real && s.passes.len() > 2 {
            if dense_real && m > 1 && !inplace {
                if real_in {
                    s.passes.remove(0);
                } else {
                    s.passes.pop();
                }
            }
            if real_in && dense(self.output, h) {
                s.passes.pop();
            }
            if real_out && dense(self.input, h) {
                s.passes.remove(0);
            }
        }
        s.passes
    }
}
