//! PTX SIMD video instructions `v{add,sub,avrg,absdiff,min,max}{2,4}`, expanded into 32-bit
//! integer operations shared by both backends (PTX ISA, "SIMD Video Instructions").
use super::*;

struct Builder<'a, 'b> {
    ctx: &'a mut LowerCtx<'b>,
    out: &'a mut Vec<IrInst>,
    pred: Option<IrPredGuard>,
}

impl Builder<'_, '_> {
    fn emit(&mut self, op: impl FnOnce(u32) -> IrOp) -> IrOperand {
        let dst = alloc_anon_reg(self.ctx, IrType::I32);
        self.out.push(IrInst {
            pred: self.pred,
            op: op(dst),
        });
        IrOperand::Reg(dst)
    }

    fn bin(&mut self, op: BinOp, lhs: IrOperand, rhs: IrOperand) -> IrOperand {
        self.emit(|dst| IrOp::Bin {
            op,
            dst,
            ty: IrType::I32,
            lhs,
            rhs,
        })
    }

    fn lane(&mut self, src: &IrOperand, lane: u64, bits: u64, signed: bool) -> IrOperand {
        self.emit(|dst| IrOp::Bfe {
            dst,
            signed,
            src: src.clone(),
            pos: IrOperand::ImmU64(lane * bits),
            len: IrOperand::ImmU64(bits),
        })
    }
}

/// Splits a dual half-word or quad byte opcode into its operation and lane count.
pub(super) fn parse_opcode(opcode: &str) -> Option<(&str, u64)> {
    let (op, lanes) = match opcode.strip_suffix('4') {
        Some(op) => (op, 4),
        None => (opcode.strip_suffix('2')?, 2),
    };
    matches!(op, "vadd" | "vsub" | "vavrg" | "vabsdiff" | "vmin" | "vmax").then_some((op, lanes))
}

pub(super) fn lower_simd_video(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    use IrOperand::ImmI64;
    let (op, lanes) = parse_opcode(&inst.opcode).ok_or_else(|| {
        CompileError::LoweringError(format!("unsupported PTX instruction '{}'", inst.opcode))
    })?;
    let bits = 32 / lanes;
    let unsupported = |what: &str| {
        CompileError::LoweringError(format!(
            "unsupported {what} in '{}.{}'",
            inst.opcode,
            inst.modifiers.join(".")
        ))
    };
    let mods: Vec<&str> = inst.modifiers.iter().map(String::as_str).collect();
    let (dtype, atype, btype, tail) = match mods.as_slice() {
        [d, a, b, tail @ ..] => (*d, *a, *b, tail),
        _ => return Err(unsupported("type list")),
    };
    let signed = |ty: &str| match ty {
        "s32" => Ok(true),
        "u32" => Ok(false),
        _ => Err(unsupported("type")),
    };
    let (d_signed, a_signed, b_signed) = (signed(dtype)?, signed(atype)?, signed(btype)?);
    // Saturation cannot be combined with the accumulate form.
    let (saturate, accumulate) = match tail {
        [] => (false, false),
        ["sat"] => (true, false),
        ["add"] => (false, true),
        _ => return Err(unsupported("modifier")),
    };
    if inst.operands.len() != 4 {
        return Err(unsupported("operand count"));
    }
    // Lane masks and selectors (`%r1.b0`, `%r2.h10`) are rejected instead of being ignored.
    let plain = |op: &PtxOperand| match op {
        PtxOperand::Reg(name) => !name.contains('.'),
        PtxOperand::ImmInt(_) => true,
        _ => false,
    };
    if !inst.operands.iter().all(plain) {
        return Err(unsupported("lane selector or operand"));
    }

    let dst_name = expect_reg_operand(&inst.operands, 0, "SIMD video dst")?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::U32);
    let a = lower_op_ctx(&inst.operands[1], pred, ctx, out, IrType::U32)?;
    let b = lower_op_ctx(&inst.operands[2], pred, ctx, out, IrType::U32)?;
    // Without a lane mask the merge form replaces all of `c`; only `.add` reads it.
    let mut acc = if accumulate {
        lower_op_ctx(&inst.operands[3], pred, ctx, out, IrType::I32)?
    } else {
        ImmI64(0)
    };

    let mut g = Builder { ctx, out, pred };
    for lane in 0..lanes {
        let va = g.lane(&a, lane, bits, a_signed);
        let vb = g.lane(&b, lane, bits, b_signed);
        let mut t = match op {
            "vadd" => g.bin(BinOp::Add, va, vb),
            "vsub" => g.bin(BinOp::Sub, va, vb),
            "vmin" => g.bin(BinOp::Min, va, vb),
            "vmax" => g.bin(BinOp::Max, va, vb),
            "vabsdiff" => {
                let hi = g.bin(BinOp::Max, va.clone(), vb.clone());
                let lo = g.bin(BinOp::Min, va, vb);
                g.bin(BinOp::Sub, hi, lo)
            }
            "vavrg" => {
                // (s + 1) >> 1 for s >= 0, s >> 1 otherwise.
                let sum = g.bin(BinOp::Add, va, vb);
                let sign = g.bin(BinOp::Shr, sum.clone(), ImmI64(31));
                let sum = g.bin(BinOp::Add, sum, sign);
                let sum = g.bin(BinOp::Add, sum, ImmI64(1));
                g.bin(BinOp::Shr, sum, ImmI64(1))
            }
            _ => return Err(unsupported("opcode")),
        };
        if saturate {
            let (lo, hi) = if d_signed {
                (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
            } else {
                (0, (1 << bits) - 1)
            };
            t = g.bin(BinOp::Max, t, ImmI64(lo));
            t = g.bin(BinOp::Min, t, ImmI64(hi));
        }
        acc = if accumulate {
            g.bin(BinOp::Add, acc, t)
        } else {
            let part = g.bin(BinOp::And, t, ImmI64((1 << bits) - 1));
            let part = g.bin(BinOp::Shl, part, ImmI64((lane * bits) as i64));
            if lane == 0 {
                part
            } else {
                g.bin(BinOp::Or, acc, part)
            }
        };
    }
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst,
            ty: IrType::U32,
            src: acc,
        },
    });
    Ok(())
}
