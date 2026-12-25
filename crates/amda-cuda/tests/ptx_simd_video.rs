//! PTX dual half-word and quad byte SIMD video instructions and `griddepcontrol`, checked against a CPU reference.

use amda_cuda::{
    cuInit, cuLaunchKernel, cuMemAlloc_v2, cuMemFree_v2, cuMemcpyDtoH_v2, cuMemcpyHtoD_v2,
    cuModuleGetFunction, cuModuleLoadData, cuModuleUnload, cuStreamSynchronize, cudaSetDevice,
    CUdeviceptr, CUfunction, CUmodule, CUresult, CudaErrorT,
};
use core::ffi::c_void;

const OPS: [&str; 6] = ["vadd", "vsub", "vavrg", "vabsdiff", "vmin", "vmax"];
const TYPES: [&str; 5] = [
    "u32.u32.u32",
    "s32.s32.s32",
    "u32.s32.s32",
    "s32.u32.u32",
    "s32.s32.u32",
];
const TAILS: [&str; 3] = ["", ".sat", ".add"];

/// One kernel per (op, types, tail): `out[tid] = op(a[tid], b[tid], c[tid])`.
fn ptx() -> String {
    let mut src = String::from(".version 7.8\n.target sm_90\n.address_size 64\n");
    for (i, (op, lanes, ty, tail)) in variants().into_iter().enumerate() {
        src += &format!(
            r#"
.visible .entry k{i}(.param .u64 pin, .param .u64 pout)
{{
    .reg .b32 %r<6>;
    .reg .b64 %rd<8>;
    griddepcontrol.wait;
    ld.param.u64 %rd1, [pin];
    ld.param.u64 %rd2, [pout];
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd3, %r1, 12;
    add.s64 %rd4, %rd1, %rd3;
    mul.wide.u32 %rd5, %r1, 4;
    add.s64 %rd6, %rd2, %rd5;
    ld.global.u32 %r2, [%rd4];
    ld.global.u32 %r3, [%rd4+4];
    ld.global.u32 %r4, [%rd4+8];
    {op}{lanes}.{ty}{tail} %r4, %r2, %r3, %r4;
    st.global.u32 [%rd6], %r4;
    griddepcontrol.launch_dependents;
    ret;
}}
"#
        );
    }
    src.push('\0');
    src
}

fn variants() -> Vec<(&'static str, u32, &'static str, &'static str)> {
    let mut v = Vec::new();
    for op in OPS {
        for lanes in [2, 4] {
            for ty in TYPES {
                for tail in TAILS {
                    v.push((op, lanes, ty, tail));
                }
            }
        }
    }
    v
}

fn reference(op: &str, lanes: u32, ty: &str, tail: &str, a: u32, b: u32, c: u32) -> u32 {
    let signed: Vec<bool> = ty.split('.').map(|t| t == "s32").collect();
    let bits = 32 / lanes;
    let extract = |v: u32, lane: u32, signed: bool| {
        let top = v << (32 - bits - lane * bits);
        if signed {
            i64::from(top as i32 >> (32 - bits))
        } else {
            i64::from(top >> (32 - bits))
        }
    };
    let (mut merged, mut sum) = (0u32, c);
    for lane in 0..lanes {
        let (x, y) = (extract(a, lane, signed[1]), extract(b, lane, signed[2]));
        let mut t = match op {
            "vadd" => x + y,
            "vsub" => x - y,
            "vavrg" if x + y >= 0 => (x + y + 1) >> 1,
            "vavrg" => (x + y) >> 1,
            "vabsdiff" => (x - y).abs(),
            "vmin" => x.min(y),
            "vmax" => x.max(y),
            _ => unreachable!(),
        };
        if tail == ".sat" {
            t = if signed[0] {
                t.clamp(-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
            } else {
                t.clamp(0, (1 << bits) - 1)
            };
        }
        merged |= (t as u32 & ((1 << bits) - 1)) << (lane * bits);
        sum = sum.wrapping_add(t as u32);
    }
    if tail == ".add" {
        sum
    } else {
        merged
    }
}

#[test]
fn simd_video_instructions_match_the_ptx_isa() {
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);
    let src = ptx();
    let mut module: CUmodule = core::ptr::null_mut();
    assert_eq!(
        cuModuleLoadData(&mut module, src.as_ptr() as *const c_void),
        CUresult::CUDA_SUCCESS
    );

    // Corner cases per lane plus pseudo-random words.
    let mut input = vec![
        0x0000_0000u32,
        0xffff_ffff,
        7,
        0x7f80_ff01,
        0x807f_01ff,
        0xffff_fff0,
        0x8080_8080,
        0x7f7f_7f7f,
        0x8000_0000,
    ];
    let mut x = 0x1234_5678u32;
    while input.len() < 64 * 3 {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        input.push(x ^ (x >> 15));
    }
    let threads = input.len() / 3;
    let in_bytes = core::mem::size_of_val(input.as_slice());
    let (mut din, mut dout): (CUdeviceptr, CUdeviceptr) = (0, 0);
    assert_eq!(cuMemAlloc_v2(&mut din, in_bytes), CUresult::CUDA_SUCCESS);
    assert_eq!(
        cuMemAlloc_v2(&mut dout, threads * 4),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuMemcpyHtoD_v2(din, input.as_ptr() as *const c_void, in_bytes),
        CUresult::CUDA_SUCCESS
    );

    for (i, (op, lanes, ty, tail)) in variants().into_iter().enumerate() {
        let name = std::ffi::CString::new(format!("k{i}")).expect("kernel name");
        let mut func: CUfunction = core::ptr::null_mut();
        assert_eq!(
            cuModuleGetFunction(&mut func, module, name.as_ptr()),
            CUresult::CUDA_SUCCESS
        );
        let mut params = [
            (&mut din as *mut CUdeviceptr).cast::<c_void>(),
            (&mut dout as *mut CUdeviceptr).cast::<c_void>(),
        ];
        assert_eq!(
            cuLaunchKernel(
                func,
                1,
                1,
                1,
                threads as u32,
                1,
                1,
                0,
                core::ptr::null_mut(),
                params.as_mut_ptr(),
                core::ptr::null_mut(),
            ),
            CUresult::CUDA_SUCCESS,
            "{op}{lanes}.{ty}{tail}"
        );
        assert_eq!(
            cuStreamSynchronize(core::ptr::null_mut()),
            CUresult::CUDA_SUCCESS
        );
        let mut out = vec![0u32; threads];
        assert_eq!(
            cuMemcpyDtoH_v2(out.as_mut_ptr() as *mut c_void, dout, threads * 4),
            CUresult::CUDA_SUCCESS
        );
        for (t, abc) in input.chunks_exact(3).enumerate() {
            assert_eq!(
                out[t],
                reference(op, lanes, ty, tail, abc[0], abc[1], abc[2]),
                "{op}{lanes}.{ty}{tail} a={:#010x} b={:#010x} c={:#010x}",
                abc[0],
                abc[1],
                abc[2]
            );
        }
    }

    assert_eq!(cuMemFree_v2(din), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemFree_v2(dout), CUresult::CUDA_SUCCESS);
    assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
}
