//! Driver modules are scoped to a CUDA context. Tables are immutable after
//! first use. Automatic scratch is local to a submission (also across streams).
use super::*;
use plan::{Pass, Table};
use std::ffi::CStr;

type Launch = unsafe extern "C" fn(
    usize,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    usize,
    *mut *mut u64,
    usize,
) -> i32;
struct Driver {
    current: unsafe extern "C" fn(*mut usize) -> i32,
    load: unsafe extern "C" fn(*mut usize, *const u8) -> i32,
    lookup: unsafe extern "C" fn(*mut usize, usize, *const i8) -> i32,
    unload: unsafe extern "C" fn(usize) -> i32,
    launch: Launch,
    alloc: unsafe extern "C" fn(*mut usize, usize) -> i32,
    copy: unsafe extern "C" fn(usize, *const u8, usize, i32) -> i32,
    free: unsafe extern "C" fn(usize) -> i32,
    scratch: unsafe extern "C" fn(*mut usize, usize, usize) -> i32,
    release: unsafe extern "C" fn(usize, usize) -> i32,
}
fn symbol<T: Copy>(name: &CStr) -> Result<T> {
    unsafe { crate::resolve_dyn_symbol(name) }.ok_or(SETUP)
}
impl Driver {
    fn open() -> Result<Self> {
        Ok(Self {
            current: symbol(c"cuCtxGetCurrent")?,
            load: symbol(c"cuModuleLoadData")?,
            lookup: symbol(c"cuModuleGetFunction")?,
            unload: symbol(c"cuModuleUnload")?,
            launch: symbol(c"cuLaunchKernel")?,
            alloc: symbol(c"cudaMalloc")?,
            copy: symbol(c"cudaMemcpy")?,
            free: symbol(c"cudaFree")?,
            scratch: symbol(c"cudaMallocAsync")?,
            release: symbol(c"cudaFreeAsync")?,
        })
    }
    fn context(&self) -> Result<usize> {
        let mut ctx = 0;
        if unsafe { (self.current)(&mut ctx) } != 0 || ctx == 0 {
            return Err(11);
        }
        Ok(ctx)
    }
    fn kernels(&self, ctx: usize, bytes: u64) -> Result<[usize; 6]> {
        type Cache = Mutex<HashMap<(usize, u64), [usize; 6]>>;
        static CACHE: LazyLock<Cache> = LazyLock::new(Default::default);
        let mut cache = CACHE.lock().unwrap();
        if let Some(&ids) = cache.get(&(ctx, bytes)) {
            return Ok(ids);
        }
        let ptx = if bytes == 8 {
            concat!(include_str!("float.ptx"), "\0")
        } else {
            concat!(include_str!("double.ptx"), "\0")
        };
        let mut module = 0;
        let mut ids = [0; 6];
        unsafe {
            if (self.load)(&mut module, ptx.as_ptr()) != 0 {
                return Err(SETUP);
            }
            for (id, name) in ids.iter_mut().zip([
                c"stock",
                c"map_fft",
                c"layout_fft",
                c"transpose_fft",
                c"power_fft",
                c"short_fft",
            ]) {
                if (self.lookup)(id, module, name.as_ptr()) != 0 {
                    (self.unload)(module);
                    return Err(SETUP);
                }
            }
        }
        cache.insert((ctx, bytes), ids);
        Ok(ids)
    }
}

pub(super) struct Gpu {
    driver: Driver,
    ctx: usize,
    kernels: [usize; 6],
    tables: HashMap<Table, usize>,
}
impl Drop for Gpu {
    fn drop(&mut self) {
        for &ptr in self.tables.values() {
            unsafe {
                (self.driver.free)(ptr);
            }
        }
    }
}

pub(super) fn dispatch(
    spec: &Spec,
    input: usize,
    output: usize,
    inv: bool,
    work: usize,
    tables: &HashMap<Table, usize>,
    mut submit: impl FnMut(Pass) -> Result<()>,
) -> Result<()> {
    let passes = spec.passes(inv, input == output);
    let last = passes.len() - 1;
    let mut src = input;
    for (i, mut pass) in passes.into_iter().enumerate() {
        let dst = if i == last {
            output
        } else {
            work.wrapping_add(i % 2 * (spec.capacity * spec.bytes) as usize)
        };
        pass.args[0] = src as u64;
        pass.args[1] = dst as u64;
        pass.args[2] = tables.get(&pass.table).copied().unwrap_or_default() as u64;
        submit(pass)?;
        src = dst;
    }
    Ok(())
}

impl Gpu {
    pub fn new(s: &Spec) -> Result<Self> {
        let driver = Driver::open()?;
        let ctx = driver.context()?;
        let kernels = driver.kernels(ctx, s.bytes)?;
        let mut gpu = Self {
            driver,
            ctx,
            kernels,
            tables: HashMap::new(),
        };
        for pass in s.passes(false, false) {
            let t = pass.table;
            if t == Table::None || gpu.tables.contains_key(&t) {
                continue;
            }
            let values = t.values();
            let size = values.len() * s.bytes as usize;
            let mut addr = 0;
            unsafe {
                if (gpu.driver.alloc)(&mut addr, size) != 0 {
                    return Err(ALLOC);
                }
                gpu.tables.insert(t, addr);
                let single;
                let data = if s.bytes == 8 {
                    single = values
                        .iter()
                        .map(|&[x, y]| [x as f32, y as f32])
                        .collect::<Vec<_>>();
                    single.as_ptr().cast()
                } else {
                    values.as_ptr().cast()
                };
                if (gpu.driver.copy)(addr, data, size, 1) != 0 {
                    return Err(SETUP);
                }
            }
        }
        Ok(gpu)
    }

    pub fn run(
        &self,
        s: &Spec,
        input: usize,
        output: usize,
        inv: bool,
        stream: usize,
        mut work: usize,
    ) -> Result<()> {
        if self.driver.context()? != self.ctx {
            return Err(11);
        }
        let owned = work == 0 && s.work() != 0;
        if owned && unsafe { (self.driver.scratch)(&mut work, s.work(), stream) } != 0 {
            return Err(ALLOC);
        }
        let result = dispatch(s, input, output, inv, work, &self.tables, |mut pass| {
            let mut params = pass.args.each_mut().map(std::ptr::from_mut);
            let rc = unsafe {
                (self.driver.launch)(
                    self.kernels[pass.op],
                    pass.grid,
                    1,
                    1,
                    if pass.op == 4 {
                        pass.args[6] as u32 / 8
                    } else if pass.op == 0 || pass.op == 5 {
                        // Round the butterfly count up to 32 lanes, capped at 1024.
                        let points = if pass.args[3].is_multiple_of(3) { 3 } else { 4 };
                        (pass.args[6] as u32).div_ceil(32 * points).clamp(1, 32) * 32
                    } else {
                        128
                    },
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    0,
                )
            };
            if rc == 0 { Ok(()) } else { Err(EXEC) }
        });
        if owned && unsafe { (self.driver.release)(work, stream) } != 0 {
            return Err(EXEC);
        }
        result
    }
}
