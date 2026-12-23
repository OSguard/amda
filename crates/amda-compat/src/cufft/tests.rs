use super::*;
use std::ptr::null;

#[test]
fn mock_plan_lifecycle() {
    let (mut h, mut w) = (0, 0);
    assert_eq!(cufftCreate(&mut h), 0);
    assert_eq!(cufftGetSize(h, &mut w), INVALID);
    assert_eq!(cufftSetAutoAllocation(h, 0), 0);
    assert_eq!(cufftMakePlan1d(h, 0, C2C, 2, &mut w), SIZE);
    assert_eq!(
        cufftXtMakePlanMany(h, 1, &8, null(), 1, 8, 6, null(), 1, 8, 6, 2, &mut w, 6),
        UNSUPPORTED
    );
    assert_eq!(
        cufftXtMakePlanMany(
            h,
            1,
            &8191,
            null(),
            1,
            8191,
            4,
            null(),
            1,
            8191,
            4,
            2,
            &mut w,
            4
        ),
        0
    );
    let mut estimate = 0;
    assert_eq!(cufftEstimate1d(8191, C2C, 2, &mut estimate), 0);
    assert_eq!(w, estimate);
    assert_eq!(w, 16384 * 2 * 2 * 8);
    assert_eq!(cufftEstimate1d(17, C2C, 2, &mut estimate), 0);
    assert_eq!(estimate, 0); // Bluestein fits in LDS
    assert_eq!(cufftMakePlan2d(h, 2, 2, C2C, &mut w), INVALID);
    assert_eq!(cufftExecC2C(h, 1, 2, -1), 13);
    assert_eq!(cufftSetStream(h, 3), 0);
    assert_eq!(cufftSetWorkArea(h, 4), 0);
    assert_eq!(cufftExecZ2Z(h, 1, 2, -1), TYPE);
    assert_eq!(cufftXtExec(h, 1, 2, 0), VALUE);
    assert_eq!(cufftDestroy(h), 0);
    assert_eq!(cufftDestroy(h), INVALID);
    assert_eq!(cufftPlan3d(&mut h, i32::MAX, i32::MAX, i32::MAX, C2C), SIZE);
}

#[cfg(unix)]
mod cpu {
    use super::*;
    type Sim = unsafe extern "C" fn(u32, *const u64, u32);
    type Reference = unsafe extern "C" fn(*const f64, *mut f64, i32, i32, i32);
    type Z = [f64; 2];

    // The release library never links a CPU FFT. Build a serial version of the
    // actual device functions for tests so indexing bugs are observable without KFD.
    fn host(bytes: u64) -> (Sim, Reference) {
        static SINGLE: std::sync::OnceLock<(Sim, Reference)> = std::sync::OnceLock::new();
        static DOUBLE: std::sync::OnceLock<(Sim, Reference)> = std::sync::OnceLock::new();
        let (lock, t) = if bytes == 8 {
            (&SINGLE, "float")
        } else {
            (&DOUBLE, "double")
        };
        *lock.get_or_init(|| {
            let dir = std::env::temp_dir().join(format!("amda-fft-{}-{t}", std::process::id()));
            std::fs::create_dir(&dir).unwrap();
            let so = dir.join("host.so");
            let status = std::process::Command::new("c++")
                .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/src/cufft"))
                .args([
                    "-std=c++17",
                    "-O3",
                    "-shared",
                    "-fPIC",
                    "-DHOST",
                    "-x",
                    "c++",
                ])
                .arg(format!("-DREAL={t}"))
                .args(["kernels.cu", "reference.cpp", "-o"])
                .arg(&so)
                .status()
                .unwrap();
            assert!(status.success());
            unsafe {
                let path = std::ffi::CString::new(so.as_os_str().as_encoded_bytes()).unwrap();
                let handle = crate::dlopen(path.as_ptr(), crate::RTLD_LAZY);
                assert!(!handle.is_null());
                std::fs::remove_file(so).unwrap();
                std::fs::remove_dir(dir).unwrap();
                let sim = crate::dlsym(handle, c"simulate".as_ptr());
                let reference = crate::dlsym(handle, c"reference".as_ptr());
                assert!(!sim.is_null() && !reference.is_null());
                (
                    std::mem::transmute::<*mut std::ffi::c_void, Sim>(sim),
                    std::mem::transmute::<*mut std::ffi::c_void, Reference>(reference),
                )
            }
        })
    }
    fn run(spec: &Spec, input: usize, output: usize, inv: bool) {
        let mut work = vec![0u64; spec.work() / 8];
        let mut tables = HashMap::new();
        let mut values = vec![];
        for p in spec.passes(inv, false) {
            tables.entry(p.table).or_insert_with(|| {
                let mut v = p.table.values();
                if spec.bytes == 8 {
                    for i in 0..v.len() {
                        let [x, y] = v[i];
                        unsafe {
                            v.as_mut_ptr()
                                .cast::<[f32; 2]>()
                                .add(i)
                                .write([x as f32, y as f32])
                        }
                    }
                }
                let ptr = v.as_ptr() as usize;
                values.push(v);
                ptr
            });
        }
        let (sim, _) = host(spec.bytes);
        device::dispatch(
            spec,
            input,
            output,
            inv,
            work.as_mut_ptr() as usize,
            &tables,
            |pass| {
                unsafe { sim(pass.op as u32, pass.args.as_ptr(), pass.grid) }
                Ok(())
            },
        )
        .unwrap()
    }
    fn data(n: usize) -> Vec<Z> {
        let mut seed = 42u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as i32 as f64 / 2147483648.
        };
        (0..n).map(|_| [next(), next()]).collect()
    }
    fn dft(x: &[Z], a: i32, b: i32, n: i32) -> Vec<Z> {
        let mut y = vec![[0.; 2]; x.len()];
        unsafe { host(16).1(x.as_ptr().cast(), y.as_mut_ptr().cast(), a, b, n) }
        y
    }
    fn check(x: &[Z], y: &[Z], tol: f64) {
        assert_eq!(x.len(), y.len());
        let mut err = 0.;
        let mut norm = 0.;
        for (&u, &v) in x.iter().flatten().zip(y.iter().flatten()) {
            err += (u - v).powi(2);
            norm += v * v;
        }
        let rel = (err / norm).sqrt();
        assert!(
            rel <= tol,
            "len {} relative L2 {rel}, tolerance {tol}",
            x.len()
        );
    }
    #[test]
    fn all_small_and_random_against_long_double() {
        let mut seed = 11;
        for n in (1..=257)
            .chain((0..17).map(|_| {
                seed = (seed * 109 + 43) % 1501;
                seed + 1
            }))
            .chain([
                343, 400, 441, 480, 512, 625, 729, 1000, 1021, 1024, 1536, 2048, 3000,
            ])
        {
            let x = data(n);
            let y = dft(&x, 1, 1, n as i32);
            let mut z = x.clone();
            let ptr = z.as_mut_ptr() as usize;
            run(&simple(&[n as i32], Z2Z, 1).unwrap(), ptr, ptr, false);
            check(&z, &y, 1e-15 * (n as f64).log2());
            let mut single = x
                .iter()
                .map(|&[a, b]| [a as f32, b as f32])
                .collect::<Vec<_>>();
            let ptr = single.as_mut_ptr() as usize;
            run(&simple(&[n as i32], C2C, 1).unwrap(), ptr, ptr, false);
            let z = single
                .iter()
                .map(|&[a, b]| [a as f64, b as f64])
                .collect::<Vec<_>>();
            check(&z, &y, 5e-7 * (n as f64).log2().max(1.));
        }
    }
    // Compensated reference for individual bins of long transforms.
    fn bin(x: &[Z], k: usize, sign: f64) -> Z {
        let n = x.len();
        let mut sum = [0.; 2];
        let mut correction = [0.; 2];
        for (j, &[a, b]) in x.iter().enumerate() {
            let (s, c) = (sign * std::f64::consts::TAU * ((k * j) % n) as f64 / n as f64).sin_cos();
            for (d, v) in [a * c - b * s, b * c + a * s].into_iter().enumerate() {
                let y = v - correction[d];
                let t = sum[d] + y;
                correction[d] = (t - sum[d]) - y;
                sum[d] = t;
            }
        }
        sum
    }

    #[test]
    fn split_bluestein_batches() {
        // Cover rectangular and square factorizations. Distinct rows catch
        // confusion between the padded workspace and external row pitches.
        for n in [2053, 4099, 8209] {
            for (kind, tol) in [(C2C, 5e-7), (Z2Z, 1e-15)] {
                let spec = simple(&[n as i32], kind, 3).unwrap();
                let original = data(3 * n);
                for inverse in [false, true] {
                    let passes = spec.passes(inverse, false);
                    assert_eq!(passes.len(), 3);
                    assert_eq!(passes[1].args[5], 12);
                    let actual: Vec<Z> = if kind == C2C {
                        let mut x = original
                            .iter()
                            .map(|&[a, b]| [a as f32, b as f32])
                            .collect::<Vec<_>>();
                        let ptr = x.as_mut_ptr() as usize;
                        run(&spec, ptr, ptr, inverse);
                        x.into_iter().map(|[a, b]| [a as f64, b as f64]).collect()
                    } else {
                        let mut x = original.clone();
                        let ptr = x.as_mut_ptr() as usize;
                        run(&spec, ptr, ptr, inverse);
                        x
                    };
                    let sign = if inverse { 1. } else { -1. };
                    let mut expected = Vec::new();
                    let mut samples = Vec::new();
                    for (src, dst) in original.chunks_exact(n).zip(actual.chunks_exact(n)) {
                        for k in [0, 1, n / 3, n - 1] {
                            samples.push(dst[k]);
                            expected.push(bin(src, k, sign));
                        }
                    }
                    check(&samples, &expected, tol * (n as f64).log2());
                }
            }
        }
    }

    #[test]
    fn large_and_prime() {
        for n in [8191, 65537, 1 << 16, 1 << 22] {
            let s = simple(&[n as i32], Z2Z, 1).unwrap();
            let mut x = data(n);
            let ptr = x.as_mut_ptr() as usize;
            run(&s, ptr, ptr, false);
            let original = data(n);
            for k in [0, 1, n / 3, n - 1] {
                check(&[x[k]], &[bin(&original, k, -1.)], 1e-13);
            }
            run(&s, ptr, ptr, true);
            for v in x.iter_mut().flatten() {
                *v /= n as f64;
            }
            check(&x, &original, 1e-15 * (n as f64).log2());
        }
    }
    #[test]
    fn padded_real_in_place() {
        for n in 1..=65 {
            let h = n / 2 + 1;
            let mut buf = vec![[0.; 2]; 6 * h];
            let mut x = data(6 * n);
            for i in 0..6 * n {
                x[i][1] = 0.;
                buf[i / n * h + i % n / 2][i % n % 2] = x[i][0];
            }
            let shape = [2, 3, n as i32];
            let ptr = buf.as_mut_ptr() as usize;
            run(&simple(&shape, D2Z, 1).unwrap(), ptr, ptr, false);
            let y = dft(&x, 2, 3, n as i32);
            let expected = y
                .chunks(n)
                .flat_map(|row| row[..h].iter().copied())
                .collect::<Vec<_>>();
            check(&buf, &expected, 1e-15 * ((6 * n) as f64).log2());
            run(&simple(&shape, Z2D, 1).unwrap(), ptr, ptr, true);
            for i in 0..6 * n {
                assert!(
                    (buf[i / n * h + i % n / 2][i % n % 2] / (6 * n) as f64 - x[i][0]).abs()
                        < 2e-14
                );
            }
        }
    }
    #[test]
    fn batched_embedding() {
        let shape = [3, 5];
        let embed = [3, 7];
        let spec = Spec::new(
            2,
            shape.as_ptr(),
            embed.as_ptr(),
            2,
            1,
            embed.as_ptr(),
            3,
            72,
            Z2Z,
            2,
        )
        .unwrap();
        let mut input = vec![[0.; 2]; 42];
        let mut output = vec![[0.; 2]; 144];
        let x = data(30);
        for i in 0..30 {
            input[i / 15 + 14 * (i % 15 / 5) + 2 * (i % 5)] = x[i];
        }
        run(
            &spec,
            input.as_ptr() as usize,
            output.as_mut_ptr() as usize,
            false,
        );
        for b in 0..2 {
            let z = (0..15)
                .map(|i| output[b * 72 + 21 * (i / 5) + 3 * (i % 5)])
                .collect::<Vec<_>>();
            check(&z, &dft(&x[b * 15..b * 15 + 15], 1, 3, 5), 4e-15);
        }
    }
    #[test]
    fn bundled_columns_and_ragged_tiles() {
        for n in [3000, 4096, 8192, 10000, 19683, 44100, 262144, 1048576] {
            let spec = simple(&[n as i32], Z2Z, 1).unwrap();
            let original = data(n);
            let mut x = original.clone();
            let ptr = x.as_mut_ptr() as usize;
            run(&spec, ptr, ptr, false);
            for k in [1, n / 7, n - 1] {
                let mut expected = [0.; 2];
                for (j, &[re, im]) in original.iter().enumerate() {
                    let (s, c) =
                        (-std::f64::consts::TAU * ((j * k) % n) as f64 / n as f64).sin_cos();
                    expected[0] += re * c - im * s;
                    expected[1] += im * c + re * s;
                }
                check(&[x[k]], &[expected], 2e-12);
            }
            run(&spec, ptr, ptr, true);
            for v in x.iter_mut().flatten() {
                *v /= n as f64;
            }
            check(&x, &original, 1e-15 * (n as f64).log2());
        }
        for (a, b, n) in [
            (1, 17, 19),
            (1, 16, 24),
            (3, 9, 20),
            (1, 25, 32),
            (3, 8, 16),
            (1, 32, 8),
            (1, 128, 16),
            (1, 81, 9),
            (1, 49, 14),
        ] {
            let x = data((a * b * n) as usize);
            let mut y = x.clone();
            let ptr = y.as_mut_ptr() as usize;
            run(&simple(&[a, b, n], Z2Z, 1).unwrap(), ptr, ptr, false);
            check(&y, &dft(&x, a, b, n), 1e-15 * ((a * b * n) as f64).log2());
        }
    }

    #[test]
    fn strided_real_against_dft() {
        for n in [32i32, 54, 80, 250, 400, 512] {
            let h = n / 2 + 1;
            let forward = Spec::new(1, &n, &n, 2, 2 * n as i64, &h, 1, h as i64, D2Z, 3).unwrap();
            let inverse = Spec::new(1, &n, &h, 2, 2 * h as i64, &n, 1, n as i64, Z2D, 3).unwrap();
            let (n, h) = (n as usize, h as usize);
            let input = data(3 * n);
            let mut spectrum = vec![[0.; 2]; 3 * h];
            run(
                &forward,
                input.as_ptr() as usize,
                spectrum.as_mut_ptr() as usize,
                false,
            );
            let mut padded = vec![[1., -1.]; 6 * h];
            for row in 0..3 {
                let x = input[row * n..(row + 1) * n]
                    .iter()
                    .map(|z| [z[0], 0.])
                    .collect::<Vec<_>>();
                let expected = dft(&x, 1, 1, n as i32);
                check(
                    &spectrum[row * h..(row + 1) * h],
                    &expected[..h],
                    1e-15 * (n as f64).log2(),
                );
                for k in 0..h {
                    padded[2 * (row * h + k)] = expected[k];
                }
            }
            let mut output = vec![0f64; 3 * n];
            run(
                &inverse,
                padded.as_ptr() as usize,
                output.as_mut_ptr() as usize,
                true,
            );
            for (v, z) in output.iter().zip(input) {
                assert!((v / n as f64 - z[0]).abs() < 2e-14);
            }
        }
    }

    #[test]
    fn compact_real_batches() {
        for n in [16i32, 32, 54, 80, 250, 400, 512, 2048, 4096, 8192] {
            let h = n / 2 + 1;
            let batch = 11;
            let plan = |kind, i, o| {
                Spec::new(1, &n, &i, 1, i as i64, &o, 1, o as i64, kind, batch).unwrap()
            };
            let forward = plan(D2Z, n, h);
            let inverse = plan(Z2D, h, n);
            let original = data((batch * n as i64 / 2) as usize);
            let mut spectrum = vec![[0.; 2]; (batch * h as i64) as usize];
            let mut result = original.clone();
            let ptr = spectrum.as_mut_ptr() as usize;
            run(&forward, original.as_ptr() as usize, ptr, false);
            run(&inverse, ptr, result.as_mut_ptr() as usize, true);
            for v in result.iter_mut().flatten() {
                *v /= n as f64;
            }
            check(&result, &original, 1e-15 * (n as f64).log2());
            let expected = spectrum.clone();
            spectrum[..original.len()].copy_from_slice(&original);
            run(&forward, ptr, ptr, false);
            check(&spectrum, &expected, 0.);
            run(&inverse, ptr, ptr, true);
            for v in spectrum.iter_mut().flatten() {
                *v /= n as f64;
            }
            check(
                &spectrum[..original.len()],
                &original,
                1e-15 * (n as f64).log2(),
            );
        }
    }

    #[test]
    fn dense_planes_and_columns() {
        for (a, b, n, starts) in [
            (1, 32, 128, 1),
            (3, 64, 64, 2),
            (1, 480, 640, 2),
            (1, 128, 256, 2),
        ] {
            let plan = simple(&[a, b, n], C2C, 1).unwrap();
            assert_eq!(plan.passes(false, false).len(), starts);
            let len = (a * b * n) as usize;
            let mut x = vec![[0f32; 2]; len];
            // Off-origin impulse checks the order and sign of all axes.
            let index = ((a - 1) * b * n + 3 * n + 5) as usize;
            x[index] = [1., 0.];
            let ptr = x.as_mut_ptr() as usize;
            run(&plan, ptr, ptr, false);
            let mut error = 0.;
            for (i, &[re, im]) in x.iter().enumerate() {
                let k = i as i32;
                let phase =
                    (k / (b * n)) * (a - 1) * b * n + (k / n % b) * 3 * a * n + (k % n) * 5 * a * b;
                let (s, c) = (-std::f64::consts::TAU * phase as f64 / len as f64).sin_cos();
                error += (re as f64 - c).powi(2) + (im as f64 - s).powi(2);
            }
            let tol = 5e-7 * (len as f64).log2();
            assert!((error / len as f64).sqrt() < tol);
            run(&plan, ptr, ptr, true);
            x[index][0] -= len as f32;
            let residual = x
                .iter()
                .flatten()
                .map(|&v| (v as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(residual / (len as f64) < tol);
        }
    }

    #[test]
    fn single_precision_partial_blocks() {
        for n in [
            16, 64, 97, 243, 400, 480, 512, 625, 1000, 1021, 1024, 1536, 2048, 3000, 4096, 8192,
            10000, 19683, 44100,
        ] {
            let plan = simple(&[n as i32], C2C, 13).unwrap();
            let original = data(n * 13);
            let mut x = original
                .iter()
                .map(|&[a, b]| [a as f32, b as f32])
                .collect::<Vec<_>>();
            let ptr = x.as_mut_ptr() as usize;
            run(&plan, ptr, ptr, false);
            run(&plan, ptr, ptr, true);
            let y = x
                .iter()
                .map(|&[a, b]| [a as f64 / n as f64, b as f64 / n as f64])
                .collect::<Vec<_>>();
            check(&y, &original, 5e-7 * (n as f64).log2());
        }
    }
}

// Host simulation cannot detect PTX that merges shared and global
// addresses. AMDA can lower the resulting access to LDS on both paths.
#[test]
fn explicit_load_and_store_address_spaces() {
    for ptx in [include_str!("float.ptx"), include_str!("double.ptx")] {
        for op in ptx
            .split_whitespace()
            .filter(|s| s.starts_with("st.") || s.starts_with("ld."))
        {
            assert!(
                matches!(op.split('.').nth(1), Some("global" | "shared" | "param")),
                "{op}"
            );
        }
    }
}
