//! `wmma.{load,mma,store}` (the `nvcuda::wmma` fragment API), checked against a CPU reference for
//! every supported element type, matrix layout, stride form and state space.

use amda_cuda::{
    cuInit, cuLaunchKernel, cuMemAlloc_v2, cuMemFree_v2, cuMemcpyDtoH_v2, cuMemcpyHtoD_v2,
    cuModuleGetFunction, cuModuleLoadData, cuModuleUnload, cuStreamSynchronize, cudaSetDevice,
    CUdeviceptr, CUfunction, CUmodule, CUresult, CudaErrorT,
};
use core::ffi::c_void;

/// `(multiplicand type, accumulator type, K)`.
const TYPES: [(&str, &str, usize); 6] = [
    ("f16", "f32", 16),
    ("f16", "f16", 16),
    ("bf16", "f32", 16),
    ("s8", "s32", 16),
    ("u8", "s32", 16),
    ("tf32", "f32", 8),
];
const STRIDE: usize = 32;

#[derive(Clone, Copy)]
struct Case {
    ty: &'static str,
    acc: &'static str,
    k: usize,
    a_row: bool,
    b_row: bool,
    c_row: bool,
    /// Stride passed in a register, else as an immediate (`None`: default stride).
    stride: Option<bool>,
    space: &'static str,
}

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    for (ty, acc, k) in TYPES {
        for bits in 0..8 {
            let (a_row, b_row, c_row) = (bits & 1 == 0, bits & 2 == 0, bits & 4 == 0);
            v.push(Case {
                ty,
                acc,
                k,
                a_row,
                b_row,
                c_row,
                stride: [None, Some(true), Some(false)][bits % 3],
                space: if bits % 2 == 0 { ".global" } else { "" },
            });
        }
    }
    v
}

fn layout(row: bool) -> &'static str {
    if row {
        "row"
    } else {
        "col"
    }
}

fn regs(prefix: &str, n: usize) -> String {
    let list: Vec<String> = (0..n).map(|i| format!("%{prefix}{i}")).collect();
    format!("{{{}}}", list.join(", "))
}

fn kernel(i: usize, c: &Case) -> String {
    let shape = format!("m16n16k{}", c.k);
    let ab_n = match c.ty {
        "f16" => 8,
        "s8" | "u8" => 2,
        _ => 4,
    };
    let acc_n = if c.acc == "f16" { 4 } else { 8 };
    let stride = match c.stride {
        None => String::new(),
        Some(true) => ", %r1".to_owned(),
        Some(false) => format!(", {STRIDE}"),
    };
    let types = match c.ty {
        "f16" => format!("{0}.{0}", c.acc),
        ty => format!("{}.{ty}.{ty}.{}", c.acc, c.acc),
    };
    let (ty, acc, sp) = (c.ty, c.acc, c.space);
    let (la, lb, lc) = (layout(c.a_row), layout(c.b_row), layout(c.c_row));
    let other = layout(!c.c_row);
    let (fa, fb, fc) = (regs("a", ab_n), regs("b", ab_n), regs("c", acc_n));
    // The result takes a detour through shared memory in the other layout.
    format!(
        r#"
.visible .entry k{i}(.param .u64 pa, .param .u64 pb, .param .u64 pc, .param .u64 pd, .param .u32 ps)
{{
    .shared .align 32 .b8 tile[1024];
    .reg .b32 %r<3>;
    .reg .b32 %a<8>;
    .reg .b32 %b<8>;
    .reg .b32 %c<8>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [pa];
    ld.param.u64 %rd2, [pb];
    ld.param.u64 %rd3, [pc];
    ld.param.u64 %rd4, [pd];
    ld.param.u32 %r1, [ps];
    mov.u32 %r2, tile;
    wmma.load.a.sync.aligned.{la}.{shape}{sp}.{ty} {fa}, [%rd1]{stride};
    wmma.load.b.sync.aligned.{lb}.{shape}{sp}.{ty} {fb}, [%rd2]{stride};
    wmma.load.c.sync.aligned.{lc}.{shape}{sp}.{acc} {fc}, [%rd3]{stride};
    wmma.mma.sync.aligned.{la}.{lb}.{shape}.{types} {fc}, {fa}, {fb}, {fc};
    wmma.store.d.sync.aligned.{other}.{shape}.shared.{acc} [%r2], {fc};
    bar.sync 0;
    wmma.load.c.sync.aligned.{other}.{shape}.shared.{acc} {fc}, [%r2];
    wmma.store.d.sync.aligned.{lc}.{shape}{sp}.{acc} [%rd4], {fc}{stride};
    ret;
}}
"#
    )
}

fn f16_bits(v: i32) -> u32 {
    if v == 0 {
        return 0;
    }
    let m = v.unsigned_abs();
    let e = m.ilog2();
    (u32::from(v < 0) << 15) | ((e + 15) << 10) | ((m - (1 << e)) << (10 - e))
}

/// Little-endian bytes of the integer `v` in the given element type.
fn encode(v: i32, ty: &str) -> Vec<u8> {
    match ty {
        "f16" => (f16_bits(v) as u16).to_le_bytes().to_vec(),
        "bf16" => (((v as f32).to_bits() >> 16) as u16).to_le_bytes().to_vec(),
        "s8" | "u8" => vec![v as u8],
        "s32" => v.to_le_bytes().to_vec(),
        _ => (v as f32).to_le_bytes().to_vec(),
    }
}

/// Stores a `rows x cols` matrix; gaps left by the stride are filled with a marker byte.
fn store(m: &[Vec<i32>], ty: &str, row_major: bool, stride: usize) -> Vec<u8> {
    let (rows, cols) = (m.len(), m[0].len());
    let size = encode(0, ty).len();
    let major = if row_major { rows } else { cols };
    let mut out = vec![0xa5u8; major * stride * size];
    for (r, row) in m.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            let at = if row_major {
                r * stride + c
            } else {
                c * stride + r
            };
            out[at * size..(at + 1) * size].copy_from_slice(&encode(v, ty));
        }
    }
    out
}

fn upload(bytes: &[u8]) -> CUdeviceptr {
    let mut d: CUdeviceptr = 0;
    assert_eq!(cuMemAlloc_v2(&mut d, bytes.len()), CUresult::CUDA_SUCCESS);
    assert_eq!(
        cuMemcpyHtoD_v2(d, bytes.as_ptr() as *const c_void, bytes.len()),
        CUresult::CUDA_SUCCESS
    );
    d
}

#[test]
fn wmma_fragments_multiply_like_the_reference() {
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);
    let cases = cases();
    let mut src = String::from(".version 7.8\n.target sm_80\n.address_size 64\n");
    for (i, c) in cases.iter().enumerate() {
        src += &kernel(i, c);
    }
    src.push('\0');
    let mut module: CUmodule = core::ptr::null_mut();
    assert_eq!(
        cuModuleLoadData(&mut module, src.as_ptr() as *const c_void),
        CUresult::CUDA_SUCCESS
    );

    let mut seed = 1u32;
    let mut random = |lo: i32, hi: i32| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        lo + ((seed >> 16) % (hi - lo + 1) as u32) as i32
    };
    for (i, c) in cases.iter().enumerate() {
        // Small integers: every product sum is exact in all types.
        let (lo, hi) = match c.ty {
            "s8" => (-128, 127),
            "u8" => (0, 255),
            _ => (-6, 6),
        };
        let mut matrix = |rows: usize, cols: usize, lo: i32, hi: i32| -> Vec<Vec<i32>> {
            (0..rows)
                .map(|_| (0..cols).map(|_| random(lo, hi)).collect())
                .collect()
        };
        let a = matrix(16, c.k, lo, hi);
        let b = matrix(c.k, 16, lo, hi);
        let acc = matrix(16, 16, -100, 100);
        let mut expected = acc.clone();
        for (m, row) in expected.iter_mut().enumerate() {
            for (n, v) in row.iter_mut().enumerate() {
                *v += (0..c.k).map(|k| a[m][k] * b[k][n]).sum::<i32>();
            }
        }

        let stride = |default: usize| c.stride.map_or(default, |_| STRIDE);
        let a_stride = stride(if c.a_row { c.k } else { 16 });
        let b_stride = stride(if c.b_row { 16 } else { c.k });
        let expected = store(&expected, c.acc, c.c_row, stride(16));
        let mut out = vec![0xa5u8; expected.len()];
        let mut da = upload(&store(&a, c.ty, c.a_row, a_stride));
        let mut db = upload(&store(&b, c.ty, c.b_row, b_stride));
        let mut dc = upload(&store(&acc, c.acc, c.c_row, stride(16)));
        let mut dd = upload(&out);
        let mut stride_arg = STRIDE as u32;

        let name = std::ffi::CString::new(format!("k{i}")).expect("kernel name");
        let mut func: CUfunction = core::ptr::null_mut();
        assert_eq!(
            cuModuleGetFunction(&mut func, module, name.as_ptr()),
            CUresult::CUDA_SUCCESS
        );
        let mut params = [
            (&mut da as *mut CUdeviceptr).cast::<c_void>(),
            (&mut db as *mut CUdeviceptr).cast::<c_void>(),
            (&mut dc as *mut CUdeviceptr).cast::<c_void>(),
            (&mut dd as *mut CUdeviceptr).cast::<c_void>(),
            (&mut stride_arg as *mut u32).cast::<c_void>(),
        ];
        assert_eq!(
            cuLaunchKernel(
                func,
                1,
                1,
                1,
                32,
                1,
                1,
                0,
                core::ptr::null_mut(),
                params.as_mut_ptr(),
                core::ptr::null_mut(),
            ),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuStreamSynchronize(core::ptr::null_mut()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuMemcpyDtoH_v2(out.as_mut_ptr() as *mut c_void, dd, out.len()),
            CUresult::CUDA_SUCCESS
        );
        assert!(
            out == expected,
            "{}->{} a_row={} b_row={} c_row={} stride_reg={:?} space='{}'",
            c.ty,
            c.acc,
            c.a_row,
            c.b_row,
            c.c_row,
            c.stride,
            c.space
        );
        for d in [da, db, dc, dd] {
            assert_eq!(cuMemFree_v2(d), CUresult::CUDA_SUCCESS);
        }
    }
    assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
}
