//! Single-device cuFFT ABI. Each handle serializes its own mutations. No
//! registry lock is held while compiling or submitting device work.
#![allow(clippy::too_many_arguments)]
use plan::Spec;
use std::collections::HashMap;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
mod device;
mod plan;
#[cfg(test)]
mod tests;

type Result<T> = std::result::Result<T, i32>;
const INVALID: i32 = 1;
const ALLOC: i32 = 2;
const TYPE: i32 = 3;
const VALUE: i32 = 4;
const EXEC: i32 = 6;
const SETUP: i32 = 7;
const SIZE: i32 = 8;
const UNSUPPORTED: i32 = 16;
const C2C: i32 = 0x29;
const R2C: i32 = 0x2a;
const C2R: i32 = 0x2c;
const Z2Z: i32 = 0x69;
const D2Z: i32 = 0x6a;
const Z2D: i32 = 0x6c;

#[derive(Default)]
struct Plan {
    spec: Option<Spec>,
    stream: usize,
    work: usize,
    manual: bool,
    gpu: Option<device::Gpu>,
}
type Handle = Arc<Mutex<Plan>>;
static PLANS: LazyLock<Mutex<HashMap<i32, Handle>>> = LazyLock::new(Default::default);
fn with(h: i32, op: impl FnOnce(&mut Plan) -> Result<()>) -> i32 {
    let Some(plan) = PLANS.lock().unwrap().get(&h).cloned() else {
        return INVALID;
    };
    let status = op(&mut plan.lock().unwrap());
    status.err().unwrap_or(0)
}
fn write<T>(ptr: *mut T, x: T) -> Result<()> {
    if ptr.is_null() {
        return Err(VALUE);
    }
    unsafe { ptr.write(x) };
    Ok(())
}

#[no_mangle]
pub extern "C" fn cufftCreate(out: *mut i32) -> i32 {
    static NEXT: AtomicI32 = AtomicI32::new(1);
    let mut plans = PLANS.lock().unwrap();
    loop {
        let h = NEXT.fetch_add(1, Ordering::Relaxed);
        if h == 0 {
            continue;
        }
        if let std::collections::hash_map::Entry::Vacant(slot) = plans.entry(h) {
            if out.is_null() {
                return VALUE;
            }
            slot.insert(Handle::default());
            unsafe { *out = h };
            return 0;
        }
    }
}
#[no_mangle]
pub extern "C" fn cufftDestroy(h: i32) -> i32 {
    let plan = PLANS.lock().unwrap().remove(&h);
    if plan.is_some() {
        0
    } else {
        INVALID
    }
}
#[no_mangle]
pub extern "C" fn cufftSetAutoAllocation(h: i32, on: i32) -> i32 {
    with(h, |p| {
        p.manual = on == 0;
        Ok(())
    })
}
#[no_mangle]
pub extern "C" fn cufftSetWorkArea(h: i32, ptr: usize) -> i32 {
    with(h, |p| {
        p.work = ptr;
        Ok(())
    })
}
#[no_mangle]
pub extern "C" fn cufftSetStream(h: i32, stream: usize) -> i32 {
    with(h, |p| {
        p.stream = stream;
        Ok(())
    })
}
#[no_mangle]
pub extern "C" fn cufftGetSize(h: i32, w: *mut usize) -> i32 {
    with(h, |p| write(w, p.spec.as_ref().ok_or(INVALID)?.work()))
}
#[no_mangle]
pub extern "C" fn cufftGetVersion(v: *mut i32) -> i32 {
    write(v, 12000).err().unwrap_or(0)
}
#[no_mangle]
pub extern "C" fn cufftGetProperty(prop: i32, v: *mut i32) -> i32 {
    match prop {
        0..=2 => write(v, if prop == 0 { 12 } else { 0 }).err().unwrap_or(0),
        _ => VALUE,
    }
}
#[no_mangle]
pub extern "C" fn cufftXtExecDescriptor(_: i32, _: usize, _: usize, _: i32) -> i32 {
    UNSUPPORTED
}

fn configure(h: i32, s: Result<Spec>, w: *mut usize, make: bool) -> i32 {
    with(h, |p| {
        if make && p.spec.is_some() {
            return Err(INVALID);
        }
        let s = s?;
        write(w, s.work())?;
        if make {
            p.spec = Some(s);
        }
        Ok(())
    })
}
fn estimate(s: Result<Spec>, w: *mut usize) -> i32 {
    s.and_then(|x| write(w, x.work())).err().unwrap_or(0)
}
fn create(out: *mut i32, s: Result<Spec>) -> i32 {
    let s = match s {
        Ok(s) => s,
        Err(e) => return e,
    };
    if out.is_null() {
        return VALUE;
    }
    let mut h = 0;
    let rc = cufftCreate(&mut h);
    if rc != 0 {
        return rc;
    }
    with(h, |p| {
        p.spec = Some(s);
        write(out, h)
    })
}
fn simple(n: &[i32], kind: i32, batch: i32) -> Result<Spec> {
    Spec::new(
        n.len() as i32,
        n.as_ptr(),
        std::ptr::null(),
        1,
        0,
        std::ptr::null(),
        1,
        0,
        kind,
        batch.into(),
    )
}
// The 1D interface alone takes an explicit batch count.
macro_rules! fixed {
    ($plan:ident, $make:ident, $get:ident, $est:ident, [$($x:ident),+], $batch:expr $(, $b:ident)?) => {
        #[no_mangle]
        pub extern "C" fn $plan(out: *mut i32, $($x: i32,)+ kind: i32 $(, $b: i32)?) -> i32 {
            create(out, simple(&[$($x),+], kind, $batch))
        }
        #[no_mangle]
        pub extern "C" fn $make(h: i32, $($x: i32,)+ kind: i32 $(, $b: i32)?, w: *mut usize) -> i32 {
            configure(h, simple(&[$($x),+], kind, $batch), w, true)
        }
        #[no_mangle]
        pub extern "C" fn $get(h: i32, $($x: i32,)+ kind: i32 $(, $b: i32)?, w: *mut usize) -> i32 {
            configure(h, simple(&[$($x),+], kind, $batch), w, false)
        }
        #[no_mangle]
        pub extern "C" fn $est($($x: i32,)+ kind: i32 $(, $b: i32)?, w: *mut usize) -> i32 {
            estimate(simple(&[$($x),+], kind, $batch), w)
        }
    };
}
fixed!(
    cufftPlan1d,
    cufftMakePlan1d,
    cufftGetSize1d,
    cufftEstimate1d,
    [x],
    batch,
    batch
);
fixed!(
    cufftPlan2d,
    cufftMakePlan2d,
    cufftGetSize2d,
    cufftEstimate2d,
    [x, y],
    1
);
fixed!(
    cufftPlan3d,
    cufftMakePlan3d,
    cufftGetSize3d,
    cufftEstimate3d,
    [x, y, z],
    1
);

#[no_mangle]
pub extern "C" fn cufftPlanMany(
    out: *mut i32,
    r: i32,
    n: *const i32,
    ie: *const i32,
    is: i32,
    id: i32,
    oe: *const i32,
    os: i32,
    od: i32,
    k: i32,
    b: i32,
) -> i32 {
    create(
        out,
        Spec::new(
            r,
            n,
            ie,
            is.into(),
            id.into(),
            oe,
            os.into(),
            od.into(),
            k,
            b.into(),
        ),
    )
}
#[no_mangle]
pub extern "C" fn cufftEstimateMany(
    r: i32,
    n: *const i32,
    ie: *const i32,
    is: i32,
    id: i32,
    oe: *const i32,
    os: i32,
    od: i32,
    k: i32,
    b: i32,
    w: *mut usize,
) -> i32 {
    estimate(
        Spec::new(
            r,
            n,
            ie,
            is.into(),
            id.into(),
            oe,
            os.into(),
            od.into(),
            k,
            b.into(),
        ),
        w,
    )
}
macro_rules! many {
    ($name:ident,$i:ty,$make:expr) => {
        #[no_mangle]
        pub extern "C" fn $name(
            h: i32,
            r: i32,
            n: *const $i,
            ie: *const $i,
            is: $i,
            id: $i,
            oe: *const $i,
            os: $i,
            od: $i,
            k: i32,
            b: $i,
            w: *mut usize,
        ) -> i32 {
            configure(
                h,
                Spec::new(
                    r,
                    n,
                    ie,
                    is.into(),
                    id.into(),
                    oe,
                    os.into(),
                    od.into(),
                    k,
                    b.into(),
                ),
                w,
                $make,
            )
        }
    };
}
many!(cufftMakePlanMany, i32, true);
many!(cufftMakePlanMany64, i64, true);
many!(cufftGetSizeMany, i32, false);
many!(cufftGetSizeMany64, i64, false);
macro_rules! xt {
    ($name:ident,$make:expr) => {
        #[no_mangle]
        pub extern "C" fn $name(
            h: i32,
            r: i32,
            n: *const i64,
            ie: *const i64,
            is: i64,
            id: i64,
            input: i32,
            oe: *const i64,
            os: i64,
            od: i64,
            output: i32,
            b: i64,
            w: *mut usize,
            execution: i32,
        ) -> i32 {
            let k = match (input, output, execution) {
                (4, 4, 4) => C2C,
                (0, 4, 4) => R2C,
                (4, 0, 4) => C2R,
                (5, 5, 5) => Z2Z,
                (1, 5, 5) => D2Z,
                (5, 1, 5) => Z2D,
                _ => return UNSUPPORTED,
            };
            configure(h, Spec::new(r, n, ie, is, id, oe, os, od, k, b), w, $make)
        }
    };
}
xt!(cufftXtMakePlanMany, true);
xt!(cufftXtGetSizeMany, false);

fn execute(h: i32, input: usize, output: usize, direction: i32, kind: Option<i32>) -> i32 {
    with(h, |p| {
        let spec = p.spec.as_ref().ok_or(INVALID)?;
        if kind.is_some_and(|k| k != spec.kind) {
            return Err(TYPE);
        }
        if input == 0 || output == 0 {
            return Err(VALUE);
        }
        let inv = match spec.kind {
            C2R | Z2D => true,
            R2C | D2Z => false,
            _ => match direction {
                -1 => false,
                1 => true,
                _ => return Err(VALUE),
            },
        };
        if p.manual && p.work == 0 && spec.work() != 0 {
            return Err(13);
        }
        if p.gpu.is_none() {
            p.gpu = Some(device::Gpu::new(spec)?);
        }
        p.gpu
            .as_ref()
            .unwrap()
            .run(spec, input, output, inv, p.stream, p.work)
    })
}
#[no_mangle]
pub extern "C" fn cufftXtExec(h: i32, input: usize, output: usize, dir: i32) -> i32 {
    execute(h, input, output, dir, None)
}
macro_rules! exec_pair {
    ($name:ident,$kind:ident) => {
        #[no_mangle]
        pub extern "C" fn $name(h: i32, i: usize, o: usize, d: i32) -> i32 {
            execute(h, i, o, d, Some($kind))
        }
    };
}
macro_rules! exec_real {
    ($name:ident,$kind:ident) => {
        #[no_mangle]
        pub extern "C" fn $name(h: i32, i: usize, o: usize) -> i32 {
            execute(h, i, o, 0, Some($kind))
        }
    };
}
exec_pair!(cufftExecC2C, C2C);
exec_pair!(cufftExecZ2Z, Z2Z);
exec_real!(cufftExecR2C, R2C);
exec_real!(cufftExecC2R, C2R);
exec_real!(cufftExecD2Z, D2Z);
exec_real!(cufftExecZ2D, Z2D);
