//! Lives in its own test binary because `DisableExternalLlvmGuard` changes the
//! environment of the whole process. In the unit test binary it raced with every
//! test that compiles through LLVM at the same time.

use amda_elf::IsaTarget;
use amda_hal::MockBackend;
use amda_runtime::Runtime;
use std::sync::Arc;

#[test]
fn mock_runtime_interprets_kernel_when_native_register_allocation_fails() {
    use amda_compiler::{llvm_toolchain::DisableExternalLlvmGuard, TierPolicy};
    use std::fmt::Write as _;

    let _llvm_guard = DisableExternalLlvmGuard::new();
    let live_registers = 48u64;
    let mut ptx = format!(
        r#"
            .version 7.8
            .target sm_80
            .address_size 64
            .visible .entry mock_register_pressure(.param .u64 out_ptr) {{
                .reg .b64 %values<{live_registers}>;
                .reg .b64 %out;
                .reg .b64 %sum;
                ld.param.u64 %out, [out_ptr];
                cvta.to.global.u64 %out, %out;
        "#
    );
    // All 48 uniform 64-bit values are live together, exceeding Tier 0's physical SGPR pool.
    for i in 0..live_registers {
        writeln!(ptx, "mov.u64 %values{i}, {};", i + 1).unwrap();
    }
    ptx.push_str("mov.u64 %sum, 0;\n");
    for i in 0..live_registers {
        writeln!(ptx, "add.u64 %sum, %sum, %values{i};").unwrap();
    }
    ptx.push_str("st.global.u64 [%out], %sum;\nret;\n}\n");

    let target = IsaTarget::Gfx1100;
    let runtime = Runtime::with_backend(Arc::new(MockBackend::with_device_count(2, target)));
    runtime
        .compiler()
        .compile_ptx_with_policy(&ptx, target, TierPolicy::ForceTier0)
        .expect_err("native register allocation must fail");
    let artifact = runtime
        .compiler()
        .compile_ptx_with_policy(&ptx, target, TierPolicy::ForceTier1)
        .expect("the mock runtime must support IR-only compilation");
    let image = amda_elf::parse_hsaco(&artifact.hsaco).unwrap();
    assert!(!image.has_machine_code());

    let ctx = runtime.create_context(1).unwrap();
    let module = ctx.load_module(&artifact.hsaco).unwrap();
    let func = module.get_function("mock_register_pressure").unwrap();
    let out = ctx.alloc(8).unwrap();
    ctx.copy_htod(out, &0u64.to_le_bytes()).unwrap();
    ctx.launch_kernel(&func, [1, 1, 1], [1, 1, 1], 0, None, &[&out.to_le_bytes()])
        .unwrap();
    ctx.synchronize().unwrap();

    let mut result = [0u8; 8];
    ctx.copy_dtoh(&mut result, out).unwrap();
    let expected: u64 = (1..=live_registers).sum();
    assert_eq!(u64::from_le_bytes(result), expected);

    ctx.free(out).unwrap();
    ctx.unload_module(module).unwrap();
}
