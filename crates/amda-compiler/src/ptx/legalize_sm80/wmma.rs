//! Expansion of the `wmma.{load,store,mma}` fragment API (`nvcuda::wmma`) into plain memory
//! accesses and `mma.sync`.
//!
//! The PTX ISA leaves the element-to-thread mapping of a `wmma` fragment unspecified, so it is
//! chosen to be the documented `mma.sync` layout. With `g = lane >> 2` and `t = lane & 3`:
//!
//! * A (`M x K`): registers hold row `g`, row `g + 8`, then the same rows for the upper half of K,
//! * B (`K x N`): registers hold column `g` for the lower and upper half of K,
//! * C/D (`M x N`): registers hold rows `g` and `g + 8` of columns `2t` and `2t + 1`.
//!
//! B, C and D cover `N = 16` as two consecutive `N = 8` halves, so one `wmma.mma` is two
//! `mma.sync`. The row/column layout only matters for `wmma.load` and `wmma.store`.
use super::*;

/// One element of a fragment: `major` and `minor` are `(register, constant)` sums, `major`
/// being the index that is multiplied by the stride.
#[derive(Clone)]
struct Element {
    major: i64,
    minor: i64,
}

/// Fragment of one lane: `regs[i]` lists the elements packed into register `i`, low bits first.
struct Fragment {
    regs: Vec<Vec<Element>>,
    /// Lane-dependent parts shared by all elements.
    major_reg: String,
    minor_reg: String,
    default_stride: i64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Matrix {
    A,
    B,
    Accumulator,
}

fn unsupported(inst: &PtxInstruction) -> CompileError {
    err(format!(
        "unsupported wmma instruction: wmma.{}",
        inst.modifiers.join(".")
    ))
}

fn registers(op: Option<&PtxOperand>, inst: &PtxInstruction) -> Result<Vec<String>, CompileError> {
    let Some(PtxOperand::Tuple(items)) = op else {
        return Err(unsupported(inst));
    };
    items
        .iter()
        .map(|o| match o {
            PtxOperand::Reg(r) => Ok(r.clone()),
            _ => Err(unsupported(inst)),
        })
        .collect()
}

/// `(K, element types)` of a supported shape; the types are the ones after the shape modifier.
fn shape_and_types(inst: &PtxInstruction) -> Result<(i64, Vec<&str>), CompileError> {
    let pos = inst
        .modifiers
        .iter()
        .position(|m| matches!(m.as_str(), "m16n16k16" | "m16n16k8"))
        .ok_or_else(|| unsupported(inst))?;
    let k = if inst.modifiers[pos] == "m16n16k8" {
        8
    } else {
        16
    };
    let types = inst.modifiers[pos + 1..]
        .iter()
        .map(String::as_str)
        .filter(|m| !matches!(*m, "global" | "shared" | "shared::cta"))
        .collect();
    Ok((k, types))
}

impl Builder<'_> {
    pub(super) fn expand_wmma(&mut self, inst: &PtxInstruction) -> Result<(), CompileError> {
        match inst.modifiers.first().map(String::as_str) {
            Some("load") => self.expand_wmma_access(inst, false),
            Some("store") => self.expand_wmma_access(inst, true),
            Some("mma") => self.expand_wmma_mma(inst),
            _ => Err(unsupported(inst)),
        }
    }

    fn wmma_fragment(
        &mut self,
        inst: &PtxInstruction,
        matrix: Matrix,
        ty: &str,
        k: i64,
        row_major: bool,
    ) -> Result<Fragment, CompileError> {
        let (_lane, g, t) = self.lane_parts();
        // `across`: index along M (A, C, D) or N (B); `along`: the packed index, K or N.
        let per_reg: i64 = match (matrix, ty, k) {
            (Matrix::Accumulator, "f32", _) | (Matrix::Accumulator, "s32", 16) => 1,
            (Matrix::Accumulator, "f16", 16) => 2,
            (Matrix::A | Matrix::B, "f16" | "bf16", 16) => 2,
            (Matrix::A | Matrix::B, "s8" | "u8", 16) => 4,
            (Matrix::A | Matrix::B, "tf32", 8) => 1,
            _ => return Err(unsupported(inst)),
        };
        let element = |across: i64, along: i64| {
            // Rows are the major index of A, C and D, columns the one of B.
            if (matrix != Matrix::B) == row_major {
                Element {
                    major: across,
                    minor: along,
                }
            } else {
                Element {
                    major: along,
                    minor: across,
                }
            }
        };
        let mut regs = Vec::new();
        let along_step = if matrix == Matrix::Accumulator {
            for n_half in [0, 8] {
                for m_half in [0, 8] {
                    for r in 0..2 / per_reg {
                        regs.push(
                            (0..per_reg)
                                .map(|e| element(m_half, n_half + r + e))
                                .collect(),
                        );
                    }
                }
            }
            2
        } else {
            let k_halves: &[i64] = match per_reg {
                4 => &[0],
                _ if k == 8 => &[0, 4],
                _ => &[0, 8],
            };
            if matrix == Matrix::A {
                for &k_half in k_halves {
                    for m_half in [0, 8] {
                        regs.push((0..per_reg).map(|e| element(m_half, k_half + e)).collect());
                    }
                }
            } else {
                for n_half in [0, 8] {
                    for &k_half in k_halves {
                        regs.push((0..per_reg).map(|e| element(n_half, k_half + e)).collect());
                    }
                }
            }
            per_reg
        };
        let along_reg = if along_step == 1 {
            t
        } else {
            let scaled = self.tmp(PtxType::U32);
            let shift = i128::from(along_step.trailing_zeros());
            self.emit("shl", &["b32"], vec![reg(&scaled), reg(&t), imm(shift)]);
            scaled
        };
        let across_is_major = (matrix != Matrix::B) == row_major;
        let (major_reg, minor_reg) = if across_is_major {
            (g, along_reg)
        } else {
            (along_reg, g)
        };
        // Length of one row (row-major) or column (column-major).
        let default_stride = match (matrix, row_major) {
            (Matrix::A, true) | (Matrix::B, false) => k,
            _ => 16,
        };
        Ok(Fragment {
            regs,
            major_reg,
            minor_reg,
            default_stride,
        })
    }

    /// Expands `wmma.load.{a,b,c}` (`store == false`) and `wmma.store.d`.
    fn expand_wmma_access(
        &mut self,
        inst: &PtxInstruction,
        store: bool,
    ) -> Result<(), CompileError> {
        let mods: Vec<&str> = inst.modifiers.iter().map(String::as_str).collect();
        let matrix = match (store, mods.get(1).copied()) {
            (false, Some("a")) => Matrix::A,
            (false, Some("b")) => Matrix::B,
            (false, Some("c")) | (true, Some("d")) => Matrix::Accumulator,
            _ => return Err(unsupported(inst)),
        };
        let row_major = match (mods.contains(&"row"), mods.contains(&"col")) {
            (true, false) => true,
            (false, true) => false,
            _ => return Err(unsupported(inst)),
        };
        let (k, types) = shape_and_types(inst)?;
        let [ty] = types.as_slice() else {
            return Err(unsupported(inst));
        };
        let size: i64 = match *ty {
            "f16" | "bf16" => 2,
            "s8" | "u8" => 1,
            _ => 4,
        };
        let shared = mods.iter().any(|m| m.starts_with("shared"));
        let space: &[&str] = if shared {
            &["shared"]
        } else if mods.contains(&"global") {
            &["global"]
        } else {
            &[]
        };
        let (addr_op, frag_op) = if store { (0, 1) } else { (1, 0) };
        let Some(PtxOperand::Mem { base, offset }) = inst.operands.get(addr_op) else {
            return Err(unsupported(inst));
        };
        let regs = registers(inst.operands.get(frag_op), inst)?;
        let frag = self.wmma_fragment(inst, matrix, ty, k, row_major)?;
        // `.f16` A and B fragments have eight registers for 128 bits of data; the rest repeats.
        let padded = matrix != Matrix::Accumulator && *ty == "f16" && regs.len() == 8;
        if regs.len() != frag.regs.len() && !padded {
            return Err(unsupported(inst));
        }

        let stride = match inst.operands.get(2) {
            None => Ok(frag.default_stride * size),
            Some(PtxOperand::ImmInt(v)) => {
                Ok(i64::try_from(*v).map_err(|_| unsupported(inst))? * size)
            }
            Some(PtxOperand::Reg(r)) => Err(r.clone()),
            Some(_) => return Err(unsupported(inst)),
        };
        let mut addr = WmmaAddress::new(self, base, *offset, shared, stride, size);
        addr.add_lane_part(self, &frag);

        if store {
            for (r, elems) in regs.iter().zip(&frag.regs) {
                if let [e] = elems.as_slice() {
                    let to = addr.of(self, e);
                    self.emit("st", &[space, &["b32"]].concat(), vec![to, reg(r)]);
                    continue;
                }
                let halves = [self.tmp(PtxType::B16), self.tmp(PtxType::B16)];
                let tuple = PtxOperand::Tuple(halves.iter().map(|h| reg(h)).collect());
                self.emit("mov", &["b32"], vec![tuple, reg(r)]);
                for (half, e) in halves.iter().zip(elems) {
                    let to = addr.of(self, e);
                    self.emit("st", &[space, &["b16"]].concat(), vec![to, reg(half)]);
                }
            }
            return Ok(());
        }

        // Loaded into temporaries first: a destination may also hold the address or stride.
        let mut loaded = Vec::with_capacity(frag.regs.len());
        for elems in &frag.regs {
            let value = self.tmp(PtxType::B32);
            let contiguous = elems.windows(2).all(|w| w[0].major == w[1].major);
            if contiguous {
                let from = addr.of(self, &elems[0]);
                self.emit("ld", &[space, &["b32"]].concat(), vec![reg(&value), from]);
            } else if size == 2 {
                let halves = [self.tmp(PtxType::B16), self.tmp(PtxType::B16)];
                for (half, e) in halves.iter().zip(elems) {
                    let from = addr.of(self, e);
                    self.emit("ld", &[space, &["b16"]].concat(), vec![reg(half), from]);
                }
                let tuple = PtxOperand::Tuple(halves.iter().map(|h| reg(h)).collect());
                self.emit("mov", &["b32"], vec![reg(&value), tuple]);
            } else {
                self.emit("mov", &["b32"], vec![reg(&value), imm(0)]);
                for (i, e) in elems.iter().enumerate() {
                    let byte = self.tmp(PtxType::U32);
                    let from = addr.of(self, e);
                    self.emit("ld", &[space, &["u8"]].concat(), vec![reg(&byte), from]);
                    self.emit(
                        "shl",
                        &["b32"],
                        vec![reg(&byte), reg(&byte), imm(8 * i as i128)],
                    );
                    self.emit("or", &["b32"], vec![reg(&value), reg(&value), reg(&byte)]);
                }
            }
            loaded.push(value);
        }
        for (i, dst) in regs.iter().enumerate() {
            self.emit(
                "mov",
                &["b32"],
                vec![reg(dst), reg(&loaded[i % loaded.len()])],
            );
        }
        Ok(())
    }

    /// Expands `wmma.mma` into one `mma.sync` per `N = 8` half.
    fn expand_wmma_mma(&mut self, inst: &PtxInstruction) -> Result<(), CompileError> {
        let (k, types) = shape_and_types(inst)?;
        let (types, ab_n, acc_n): ([&str; 4], [usize; 2], usize) = match (k, types.as_slice()) {
            (16, ["f32", "f32"]) => (["f32", "f16", "f16", "f32"], [8, 8], 8),
            (16, ["f16", "f16"]) => (["f16", "f16", "f16", "f16"], [8, 8], 4),
            (16, ["f32", "bf16", "bf16", "f32"]) => (["f32", "bf16", "bf16", "f32"], [4, 4], 8),
            (16, ["s32", a @ ("s8" | "u8"), b @ ("s8" | "u8"), "s32"]) => {
                (["s32", *a, *b, "s32"], [2, 2], 8)
            }
            (8, ["f32", "tf32", "tf32", "f32"]) => (["f32", "tf32", "tf32", "f32"], [4, 4], 8),
            _ => return Err(unsupported(inst)),
        };
        let d = registers(inst.operands.first(), inst)?;
        let a = registers(inst.operands.get(1), inst)?;
        let b = registers(inst.operands.get(2), inst)?;
        let c = registers(inst.operands.get(3), inst)?;
        if a.len() != ab_n[0] || b.len() != ab_n[1] || c.len() != acc_n || d.len() != acc_n {
            return Err(unsupported(inst));
        }
        // Registers that carry data (see the `.f16` padding in `expand_wmma_access`).
        let (a_n, b_half) = if types[1] == "s8" || types[1] == "u8" {
            (2, 1)
        } else {
            (4, 2)
        };
        let acc_half = acc_n / 2;
        let acc_ty = match types[0] {
            "f32" => PtxType::F32,
            _ => PtxType::B32,
        };
        let results: Vec<String> = (0..acc_n).map(|_| self.tmp(acc_ty)).collect();
        let shape = if k == 8 { "m16n8k8" } else { "m16n8k16" };
        let tuple = |regs: &[String]| PtxOperand::Tuple(regs.iter().map(|r| reg(r)).collect());
        for half in 0..2 {
            let acc = half * acc_half..(half + 1) * acc_half;
            let mma = PtxInstruction {
                pred: inst.pred.clone(),
                opcode: "mma".to_owned(),
                modifiers: ["sync", "aligned", shape, "row", "col"]
                    .iter()
                    .chain(&types)
                    .map(|m| (*m).to_owned())
                    .collect(),
                operands: vec![
                    tuple(&results[acc.clone()]),
                    tuple(&a[..a_n]),
                    tuple(&b[half * b_half..(half + 1) * b_half]),
                    tuple(&c[acc]),
                ],
            };
            if self.keep_hw_mma_sync && classify_hw_mma_sync(&mma).is_some() {
                self.out.push(PtxStatement::Instruction(mma));
            } else {
                self.expand_mma(&mma)?;
            }
        }
        for (dst, src) in d.iter().zip(&results) {
            self.emit("mov", &["b32"], vec![reg(dst), reg(src)]);
        }
        Ok(())
    }
}

/// Address computation in the width of the state space: 32 bits for shared, else 64 bits.
struct WmmaAddress {
    base: String,
    offset: i64,
    wide: bool,
    /// Stride in bytes, constant or in a register of the address width.
    stride: Result<i64, String>,
    size: i64,
    /// `base + constant * stride` for each constant used with a register stride.
    rows: Vec<(i64, String)>,
}

impl WmmaAddress {
    fn new(
        b: &mut Builder<'_>,
        base: &str,
        offset: i64,
        shared: bool,
        stride: Result<i64, String>,
        size: i64,
    ) -> Self {
        let wide = !shared
            && b.reg_tys
                .get(base)
                .is_none_or(|ty| matches!(ty, PtxType::U64 | PtxType::B64 | PtxType::S64));
        let base = if wide {
            let r = b.tmp(PtxType::U64);
            let src = if base.starts_with('%') || b.reg_tys.contains_key(base) {
                reg(base)
            } else {
                PtxOperand::Ident(base.to_owned())
            };
            b.emit("mov", &["u64"], vec![reg(&r), src]);
            r
        } else {
            b.addr32(base, 0)
        };
        let stride = stride.map_err(|elements| {
            let bytes = b.tmp(if wide { PtxType::U64 } else { PtxType::U32 });
            if wide {
                b.emit(
                    "mul",
                    &["wide", "u32"],
                    vec![reg(&bytes), reg(&elements), imm(size.into())],
                );
            } else {
                b.emit(
                    "mul",
                    &["lo", "u32"],
                    vec![reg(&bytes), reg(&elements), imm(size.into())],
                );
            }
            bytes
        });
        Self {
            base,
            offset,
            wide,
            stride,
            size,
            rows: Vec::new(),
        }
    }

    /// `out = base + index * factor` with a 32-bit `index` register.
    fn add_scaled(
        &self,
        b: &mut Builder<'_>,
        base: &str,
        index: &str,
        factor: &Result<i64, String>,
    ) -> String {
        let (ty, add) = if self.wide {
            (PtxType::U64, "s64")
        } else {
            (PtxType::U32, "u32")
        };
        let product = b.tmp(ty);
        let sum = b.tmp(ty);
        match (factor, self.wide) {
            (Ok(v), true) if u32::try_from(*v).is_ok() => {
                b.emit(
                    "mul",
                    &["wide", "u32"],
                    vec![reg(&product), reg(index), imm((*v).into())],
                );
            }
            (factor, wide) => {
                let factor = match factor {
                    Ok(v) => imm((*v).into()),
                    Err(r) => reg(r),
                };
                if wide {
                    let index64 = b.tmp(PtxType::U64);
                    b.emit("cvt", &["u64", "u32"], vec![reg(&index64), reg(index)]);
                    b.emit(
                        "mul",
                        &["lo", "s64"],
                        vec![reg(&product), reg(&index64), factor],
                    );
                } else {
                    b.emit(
                        "mul",
                        &["lo", "u32"],
                        vec![reg(&product), reg(index), factor],
                    );
                }
            }
        }
        b.emit("add", &[add], vec![reg(&sum), reg(base), reg(&product)]);
        sum
    }

    fn add_lane_part(&mut self, b: &mut Builder<'_>, frag: &Fragment) {
        let stride = self.stride.clone();
        let base = self.add_scaled(b, &self.base, &frag.major_reg, &stride);
        self.base = self.add_scaled(b, &base, &frag.minor_reg, &Ok(self.size));
        self.rows.push((0, self.base.clone()));
    }

    fn of(&mut self, b: &mut Builder<'_>, e: &Element) -> PtxOperand {
        let minor = self.offset + e.minor * self.size;
        let stride = match &self.stride {
            Ok(bytes) => {
                return PtxOperand::Mem {
                    base: self.base.clone(),
                    offset: minor + e.major * bytes,
                }
            }
            Err(r) => r.clone(),
        };
        let row = match self.rows.iter().find(|(major, _)| *major == e.major) {
            Some((_, row)) => row.clone(),
            None => {
                let major = b.tmp(PtxType::U32);
                b.emit("mov", &["u32"], vec![reg(&major), imm(e.major.into())]);
                let row = self.add_scaled(b, &self.base, &major, &Err(stride));
                self.rows.push((e.major, row.clone()));
                row
            }
        };
        PtxOperand::Mem {
            base: row,
            offset: minor,
        }
    }
}
