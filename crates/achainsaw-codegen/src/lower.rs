use achainsaw_ir::ast::{
    AtomicOp, BinaryOp, CastOp, Constant, Function, Index, Instruction, Terminator, UnaryOp,
    VBinOp, VCmpOp, VShiftOp, VUnaryOp, VZipOp, VectorReduceOp, MISALIGNED_FAULT,
};
use achainsaw_ir::cfg::{Cfg, UNDEF};
use achainsaw_ir::types::Type;
use achainsaw_ir::validator::vnarrow_source_lane;
use anyhow::{anyhow, Result};
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::instructions::BlockArg;
use cranelift_codegen::ir::types;
use cranelift_codegen::ir::{
    AbiParam, AtomicRmwOp, Block as ClifBlock, ConstantData, FuncRef, InstBuilder, MemFlagsData,
    StackSlotData, StackSlotKind, Value as ClifValue,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Switch, Variable};
use cranelift_module::{DataDescription, DataId, FuncId, Module as ClifModule};
use std::collections::{HashMap, HashSet};

/// Width of the vectors Cranelift generates code for.
pub const VECTOR_PART_BITS: u32 = 128;

/// Canonical Cranelift type of one 128-bit vector part. AIR vectors are untyped, so parts
/// are kept as F32X4 and bitcast to the lane type each op names (a no-op on x86 and ARM).
const VEC_PART: types::Type = types::F32X4;

/// Cranelift values making up one AIR register: one for scalars, `v128`, and `vx` (which is
/// 128 bits on this backend), two for `v256`, four for `v512`.
type Parts = Vec<ClifValue>;
type Values = HashMap<String, (Parts, Type)>;

/// Number of 128-bit parts an AIR value occupies.
pub fn part_count(ty: Type) -> usize {
    match ty {
        Type::V256 => 2,
        Type::V512 => 4,
        _ => 1,
    }
}

/// Cranelift type of an AIR scalar, or of each 128-bit part of an AIR vector.
pub fn to_clif_type(ty: Type) -> types::Type {
    match ty {
        Type::I8 => types::I8,
        Type::I16 => types::I16,
        Type::I32 => types::I32,
        Type::I64 => types::I64,
        Type::F32 => types::F32,
        Type::F64 => types::F64,
        // Storage-only half types are carried as their raw bits.
        Type::F16 | Type::BF16 => types::I16,
        Type::Ptr => types::I64,
        Type::V128 | Type::V256 | Type::V512 | Type::Vx => VEC_PART,
    }
}

/// Appends the ABI parameters for an AIR type (one per part) to a signature list.
pub fn push_abi_params(params: &mut Vec<AbiParam>, ty: Type) {
    for _ in 0..part_count(ty) {
        params.push(AbiParam::new(to_clif_type(ty)));
    }
}

/// Cranelift vector type of one 128-bit part viewed with `lane` lanes.
fn lane_vec_type(lane: Type) -> types::Type {
    match lane {
        Type::I8 => types::I8X16,
        // f16/bf16 lanes are carried as their bits, as scalars are.
        Type::I16 | Type::F16 | Type::BF16 => types::I16X8,
        Type::I32 => types::I32X4,
        Type::I64 | Type::Ptr => types::I64X2,
        Type::F64 => types::F64X2,
        _ => types::F32X4,
    }
}

fn as_lanes(builder: &mut FunctionBuilder, part: ClifValue, lane: Type) -> ClifValue {
    let ty = lane_vec_type(lane);
    if builder.func.dfg.value_type(part) == ty {
        part
    } else {
        builder.ins().bitcast(ty, bitcast_flags(), part)
    }
}

fn to_part(builder: &mut FunctionBuilder, v: ClifValue) -> ClifValue {
    if builder.func.dfg.value_type(v) == VEC_PART {
        v
    } else {
        builder.ins().bitcast(VEC_PART, bitcast_flags(), v)
    }
}

/// Memory flags for vector and bulk (`ldm`/`stm`/`mm`) accesses. Unlike `trusted()`, these
/// do not claim alignment: AIR pointers into user buffers can be arbitrarily aligned, and
/// an aligned load may be folded into an SSE instruction that faults on unaligned addresses.
fn user_mem_flags() -> MemFlagsData {
    MemFlagsData::new().with_notrap()
}

fn c32(builder: &mut FunctionBuilder, v: u32) -> ClifValue {
    builder.ins().iconst(types::I32, v as i64)
}

fn c64(builder: &mut FunctionBuilder, v: i64) -> ClifValue {
    builder.ins().iconst(types::I64, v)
}

/// The integer lane type as wide as `lane` (for reading lanes as bits).
fn int_lane(lane: Type) -> Type {
    match lane.byte_size() {
        1 => Type::I8,
        2 => Type::I16,
        4 => Type::I32,
        _ => Type::I64,
    }
}

/// Integer type with the same width as `lane` (for copying lanes as raw bits).
fn lane_int_type(lane: Type) -> types::Type {
    match lane.byte_size() {
        1 => types::I8,
        2 => types::I16,
        4 => types::I32,
        _ => types::I64,
    }
}

/// binary16 bits (I16) -> f32. Exact; NaN payloads are preserved.
fn f16_to_f32(builder: &mut FunctionBuilder, h: ClifValue) -> ClifValue {
    let x = builder.ins().uextend(types::I32, h);
    let k8000 = c32(builder, 0x8000);
    let sign = builder.ins().band(x, k8000);
    let sign = builder.ins().ishl_imm_u(sign, 16);
    let exp = builder.ins().ushr_imm_u(x, 10);
    let k1f = c32(builder, 0x1f);
    let exp = builder.ins().band(exp, k1f);
    let k3ff = c32(builder, 0x3ff);
    let mant = builder.ins().band(x, k3ff);
    let mant13 = builder.ins().ishl_imm_u(mant, 13);
    // Normal: rebias the exponent from 15 to 127.
    let k112 = c32(builder, 112);
    let exp32 = builder.ins().iadd(exp, k112);
    let exp32 = builder.ins().ishl_imm_u(exp32, 23);
    let normal = builder.ins().bor(exp32, mant13);
    // Inf/NaN.
    let kinf = c32(builder, 0x7f80_0000);
    let infnan = builder.ins().bor(mant13, kinf);
    // Zero/subnormal: mant * 2^-24, exact in f32.
    let mant_f = builder.ins().fcvt_from_uint(types::F32, mant);
    let scale = builder.ins().f32const(f32::from_bits(0x3380_0000)); // 2^-24
    let sub_f = builder.ins().fmul(mant_f, scale);
    let sub = builder.ins().bitcast(types::I32, bitcast_flags(), sub_f);
    let is_sub = builder.ins().icmp_imm_u(IntCC::Equal, exp, 0);
    let is_max = builder.ins().icmp_imm_u(IntCC::Equal, exp, 31);
    let mag = builder.ins().select(is_max, infnan, normal);
    let mag = builder.ins().select(is_sub, sub, mag);
    let bits = builder.ins().bor(mag, sign);
    builder.ins().bitcast(types::F32, bitcast_flags(), bits)
}

/// f32 -> binary16 bits (I16), rounding to nearest-even (F. Giesen's
/// `float_to_half_fast3_rtne`). NaNs become the canonical quiet NaN 0x7e00.
fn f32_to_f16(builder: &mut FunctionBuilder, f: ClifValue) -> ClifValue {
    let x = builder.ins().bitcast(types::I32, bitcast_flags(), f);
    let ksign = c32(builder, 0x8000_0000);
    let sign = builder.ins().band(x, ksign);
    let a = builder.ins().bxor(x, sign);
    // |f| >= 65536.0 (2^16): Inf, or NaN when above the f32 Inf pattern.
    let is_big = builder
        .ins()
        .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, a, 0x4780_0000);
    let is_nan = builder
        .ins()
        .icmp_imm_u(IntCC::UnsignedGreaterThan, a, 0x7f80_0000);
    let qnan = c32(builder, 0x7e00);
    let inf = c32(builder, 0x7c00);
    let big = builder.ins().select(is_nan, qnan, inf);
    // Result is subnormal or zero: let the FPU round by adding 0.5 (denorm magic).
    let is_sub = builder
        .ins()
        .icmp_imm_u(IntCC::UnsignedLessThan, a, 0x3880_0000);
    let af = builder.ins().bitcast(types::F32, bitcast_flags(), a);
    let magic = builder.ins().f32const(f32::from_bits(0x3f00_0000));
    let sum = builder.ins().fadd(af, magic);
    let sum_bits = builder.ins().bitcast(types::I32, bitcast_flags(), sum);
    let kmagic = c32(builder, 0x3f00_0000);
    let sub = builder.ins().isub(sum_bits, kmagic);
    // Normal: rebias and round to nearest-even on the 13 dropped mantissa bits.
    let odd = builder.ins().ushr_imm_u(a, 13);
    let k1 = c32(builder, 1);
    let odd = builder.ins().band(odd, k1);
    let bias = c32(builder, (((15i32 - 127) << 23) + 0xfff) as u32);
    let t = builder.ins().iadd(a, bias);
    let t = builder.ins().iadd(t, odd);
    let normal = builder.ins().ushr_imm_u(t, 13);
    let mag = builder.ins().select(is_sub, sub, normal);
    let mag = builder.ins().select(is_big, big, mag);
    let sign16 = builder.ins().ushr_imm_u(sign, 16);
    let bits = builder.ins().bor(mag, sign16);
    builder.ins().ireduce(types::I16, bits)
}

/// bfloat16 bits (I16) -> f32. Exact.
fn bf16_to_f32(builder: &mut FunctionBuilder, h: ClifValue) -> ClifValue {
    let x = builder.ins().uextend(types::I32, h);
    let x = builder.ins().ishl_imm_u(x, 16);
    builder.ins().bitcast(types::F32, bitcast_flags(), x)
}

/// f32 -> bfloat16 bits (I16), rounding to nearest-even; NaNs are quieted.
fn f32_to_bf16(builder: &mut FunctionBuilder, f: ClifValue) -> ClifValue {
    let x = builder.ins().bitcast(types::I32, bitcast_flags(), f);
    let hi = builder.ins().ushr_imm_u(x, 16);
    let k1 = c32(builder, 1);
    let lsb = builder.ins().band(hi, k1);
    let k7fff = c32(builder, 0x7fff);
    let r = builder.ins().iadd(x, k7fff);
    let r = builder.ins().iadd(r, lsb);
    let rounded = builder.ins().ushr_imm_u(r, 16);
    let k40 = c32(builder, 0x40);
    let quiet = builder.ins().bor(hi, k40);
    let kabs = c32(builder, 0x7fff_ffff);
    let abs = builder.ins().band(x, kabs);
    let is_nan = builder
        .ins()
        .icmp_imm_u(IntCC::UnsignedGreaterThan, abs, 0x7f80_0000);
    let bits = builder.ins().select(is_nan, quiet, rounded);
    builder.ins().ireduce(types::I16, bits)
}

/// Converts a loaded `mm` element (`dtype`) to the accumulator type (f32, or i32 for i8).
fn mm_widen(builder: &mut FunctionBuilder, dtype: Type, v: ClifValue) -> ClifValue {
    match dtype {
        Type::BF16 => bf16_to_f32(builder, v),
        Type::F16 => f16_to_f32(builder, v),
        Type::I8 => builder.ins().sextend(types::I32, v),
        _ => v,
    }
}

/// Bytes a plain `ld`/`st` of `ty` touches.
fn access_bytes(ty: Type) -> usize {
    if ty.is_vector() {
        part_count(ty) * 16
    } else {
        ty.byte_size()
    }
}

/// Number of `lane` lanes in a vector of type `ty` on this backend.
fn lanes_of(ty: Type, lane: Type) -> i64 {
    (part_count(ty) * 16 / lane.byte_size()) as i64
}

/// `min(max(count, 0), lanes)`.
fn clamp_count(builder: &mut FunctionBuilder, count: ClifValue, lanes: i64) -> ClifValue {
    let zero = c64(builder, 0);
    let lanes_v = c64(builder, lanes);
    let n = builder.ins().smax(count, zero);
    builder.ins().smin(n, lanes_v)
}

/// Emits `for i in 0..n { *(dst + i*size) = *(src + i*size) }` with `size`-byte lanes,
/// leaving the builder in the block after the loop.
fn emit_lane_copy(
    builder: &mut FunctionBuilder,
    src: ClifValue,
    dst: ClifValue,
    n: ClifValue,
    lane: Type,
) {
    let header = builder.create_block();
    builder.append_block_param(header, types::I64);
    let body = builder.create_block();
    let exit = builder.create_block();
    let zero = c64(builder, 0);
    builder.ins().jump(header, &[BlockArg::Value(zero)]);

    builder.switch_to_block(header);
    let i = builder.block_params(header)[0];
    let more = builder.ins().icmp(IntCC::SignedLessThan, i, n);
    builder.ins().brif(more, body, &[], exit, &[]);

    builder.switch_to_block(body);
    let size = c64(builder, lane.byte_size() as i64);
    let off = builder.ins().imul(i, size);
    let from = builder.ins().iadd(src, off);
    let to = builder.ins().iadd(dst, off);
    let v = builder
        .ins()
        .load(lane_int_type(lane), user_mem_flags(), from, 0);
    builder.ins().store(user_mem_flags(), v, to, 0);
    let one = c64(builder, 1);
    let next = builder.ins().iadd(i, one);
    builder.ins().jump(header, &[BlockArg::Value(next)]);

    builder.switch_to_block(exit);
}

/// Stack slot big enough for a vector of type `ty`, and its address.
fn vector_scratch(builder: &mut FunctionBuilder, ty: Type) -> ClifValue {
    let bytes = (part_count(ty) * 16) as u32;
    let slot = builder.create_sized_stack_slot(StackSlotData::new(
        StackSlotKind::ExplicitSlot,
        bytes,
        4, // 16-byte alignment
    ));
    builder.ins().stack_addr(types::I64, slot, 0)
}

fn load_parts(builder: &mut FunctionBuilder, ptr: ClifValue, ty: Type) -> Parts {
    (0..part_count(ty))
        .map(|k| {
            builder
                .ins()
                .load(VEC_PART, user_mem_flags(), ptr, (k * 16) as i32)
        })
        .collect()
}

fn store_parts(builder: &mut FunctionBuilder, ptr: ClifValue, parts: &[ClifValue]) {
    for (k, part) in parts.iter().enumerate() {
        builder
            .ins()
            .store(user_mem_flags(), *part, ptr, (k * 16) as i32);
    }
}

/// `v = ldm p:ty, n:lane`. Full vectors use a plain load; partial ones copy the first
/// `n` lanes into a zeroed stack slot, so memory past them is never touched.
fn emit_masked_load(
    builder: &mut FunctionBuilder,
    guard: Option<Guard>,
    ptr: ClifValue,
    count: ClifValue,
    ty: Type,
    lane: Type,
) -> Parts {
    let lanes = lanes_of(ty, lane);
    let n = clamp_count(builder, count, lanes);
    if guard.is_some() {
        let bytes = builder.ins().imul_imm_s(n, lane.byte_size() as i64);
        emit_bounds_check(builder, guard, ptr, bytes);
    }
    let full_blk = builder.create_block();
    let part_blk = builder.create_block();
    let merge = builder.create_block();
    for _ in 0..part_count(ty) {
        builder.append_block_param(merge, VEC_PART);
    }
    let is_full = builder.ins().icmp_imm_u(IntCC::Equal, n, lanes);
    builder.ins().brif(is_full, full_blk, &[], part_blk, &[]);

    builder.switch_to_block(full_blk);
    let parts = load_parts(builder, ptr, ty);
    jump_with(builder, merge, &parts);

    builder.switch_to_block(part_blk);
    let scratch = vector_scratch(builder, ty);
    let zero_f = builder.ins().f32const(0.0);
    let zero = builder.ins().splat(VEC_PART, zero_f);
    store_parts(builder, scratch, &vec![zero; part_count(ty)]);
    emit_lane_copy(builder, ptr, scratch, n, lane);
    let parts = load_parts(builder, scratch, ty);
    jump_with(builder, merge, &parts);

    builder.switch_to_block(merge);
    builder.block_params(merge).to_vec()
}

/// `vgather p, idx[, n]:lane`, lane by lane (Cranelift has no gather instruction): each
/// lane's read is bounds-checked in the sandbox, in lane order. With a count, lanes from `n`
/// on are neither read nor checked, and are zero.
fn emit_gather(
    builder: &mut FunctionBuilder,
    guard: Option<Guard>,
    ptr: ClifValue,
    idx_parts: &[ClifValue],
    count: Option<ClifValue>,
    lane: Type,
) -> Parts {
    let size = lane.byte_size();
    let per_part = 16 / size;
    let idx_lane = if size == 4 { Type::I32 } else { Type::I64 };
    let n = count.map(|c| clamp_count(builder, c, (per_part * idx_parts.len()) as i64));
    let zero_f = builder.ins().f32const(0.0);
    let zero = builder.ins().splat(VEC_PART, zero_f);
    let mut out = Vec::with_capacity(idx_parts.len());
    for (k, &part) in idx_parts.iter().enumerate() {
        let iv = as_lanes(builder, part, idx_lane);
        let mut acc = as_lanes(builder, zero, lane);
        for i in 0..per_part {
            let x = builder.ins().extractlane(iv, i as u8);
            let x = if idx_lane == Type::I32 {
                builder.ins().sextend(types::I64, x)
            } else {
                x
            };
            let off = builder.ins().ishl_imm_u(x, size.trailing_zeros() as i64);
            let addr = builder.ins().iadd(ptr, off);
            let load = |builder: &mut FunctionBuilder, acc: ClifValue| {
                emit_bounds_check_const(builder, guard, addr, size);
                let v = builder
                    .ins()
                    .load(to_clif_type(lane), MemFlagsData::trusted(), addr, 0);
                builder.ins().insertlane(acc, v, i as u8)
            };
            acc = match n {
                None => load(builder, acc),
                Some(n) => {
                    let live = builder.create_block();
                    let merge = builder.create_block();
                    let acc_ty = builder.func.dfg.value_type(acc);
                    builder.append_block_param(merge, acc_ty);
                    let read = builder.ins().icmp_imm_u(
                        IntCC::UnsignedGreaterThan,
                        n,
                        (k * per_part + i) as i64,
                    );
                    builder
                        .ins()
                        .brif(read, live, &[], merge, &[BlockArg::Value(acc)]);
                    builder.switch_to_block(live);
                    let loaded = load(builder, acc);
                    builder.ins().jump(merge, &[BlockArg::Value(loaded)]);
                    builder.switch_to_block(merge);
                    builder.block_params(merge)[0]
                }
            };
        }
        out.push(to_part(builder, acc));
    }
    out
}

/// `vscatter p, idx, v[, n]:lane`: stores lane `i` of `v` to `p[idx[i]]`, in lane order (the
/// highest of several lanes with one index stays), only the first `n` lanes with a count.
/// Every stored lane is checked before any is written, so a failed check leaves memory as it
/// was, as on LLVM, which checks the lanes at once.
fn emit_scatter(
    builder: &mut FunctionBuilder,
    guard: Option<Guard>,
    ptr: ClifValue,
    idx_parts: &[ClifValue],
    val_parts: &[ClifValue],
    count: Option<ClifValue>,
    lane: Type,
) {
    let size = lane.byte_size();
    let per_part = 16 / size;
    let idx_lane = if size == 4 { Type::I32 } else { Type::I64 };
    let n = count.map(|c| clamp_count(builder, c, (per_part * idx_parts.len()) as i64));
    let mut addrs = Vec::with_capacity(per_part * idx_parts.len());
    for &part in idx_parts {
        let iv = as_lanes(builder, part, idx_lane);
        for i in 0..per_part {
            let x = builder.ins().extractlane(iv, i as u8);
            let x = if idx_lane == Type::I32 {
                builder.ins().sextend(types::I64, x)
            } else {
                x
            };
            let off = builder.ins().ishl_imm_u(x, size.trailing_zeros() as i64);
            addrs.push(builder.ins().iadd(ptr, off));
        }
    }
    // Runs `f` for lane `j`, only when `j < n` with a count.
    let for_lane = |builder: &mut FunctionBuilder, j: usize, f: &dyn Fn(&mut FunctionBuilder)| {
        let Some(n) = n else {
            return f(builder);
        };
        let live = builder.create_block();
        let next = builder.create_block();
        let stored = builder
            .ins()
            .icmp_imm_u(IntCC::UnsignedGreaterThan, n, j as i64);
        builder.ins().brif(stored, live, &[], next, &[]);
        builder.switch_to_block(live);
        f(builder);
        builder.ins().jump(next, &[]);
        builder.switch_to_block(next);
    };
    if guard.is_some() {
        for (j, &addr) in addrs.iter().enumerate() {
            for_lane(builder, j, &|b| {
                emit_bounds_check_const(b, guard, addr, size)
            });
        }
    }
    let vals: Vec<ClifValue> = val_parts
        .iter()
        .map(|&p| as_lanes(builder, p, lane))
        .collect();
    for (j, &addr) in addrs.iter().enumerate() {
        let v = vals[j / per_part];
        for_lane(builder, j, &|b| {
            let x = b.ins().extractlane(v, (j % per_part) as u8);
            b.ins().store(MemFlagsData::trusted(), x, addr, 0);
        });
    }
}

/// The `swizzle` controls of `vcompress` on a 128-bit part of `size`-byte lanes, one 16-byte
/// row per mask (bit `i` set for lane `i`): the bytes of the set lanes in order, then 0x80,
/// which `swizzle` (`pshufb`, `tbl`) reads as zero.
fn compress_controls(size: usize) -> Vec<u8> {
    let lanes = 16 / size;
    let mut rows = Vec::with_capacity(16 << lanes);
    for bits in 0..1usize << lanes {
        let mut row = [0x80u8; 16];
        let set = (0..lanes).filter(|i| bits >> i & 1 == 1);
        for (q, i) in set.enumerate() {
            for b in 0..size {
                row[q * size + b] = (i * size + b) as u8;
            }
        }
        rows.extend_from_slice(&row);
    }
    rows
}

/// `vcompress v, m:lane`. Cranelift has no compress instruction. With `swizzle` (AArch64 `tbl`,
/// x86 SSSE3 `pshufb`) each 128-bit part takes its control from `table`
/// (`compress_controls`), indexed by the part's mask bits (`vhigh_bits`). Otherwise each lane
/// is stored to a zeroed frame buffer at the count of set lanes before it, unconditionally:
/// a lane whose mask lane is clear is overwritten by the next set one, and the last such
/// store, at the final count, is cleared again. Parts after the first go through a buffer
/// too, each stored where the previous ones' set lanes end (its zero tail overwritten by the
/// next).
fn emit_compress(
    builder: &mut FunctionBuilder,
    table: Option<ClifValue>,
    src: &[ClifValue],
    mask: &[ClifValue],
    lane: Type,
) -> Parts {
    let size = lane.byte_size();
    let per_part = 16 / size;
    let int = int_lane(lane);
    let buffer = |builder: &mut FunctionBuilder, extra: usize| {
        let slot = builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            (src.len() * 16 + extra) as u32,
            4, // 16-byte alignment
        ));
        let buf = builder.ins().stack_addr(types::I64, slot, 0);
        let zero_f = builder.ins().f32const(0.0);
        let zero = builder.ins().splat(VEC_PART, zero_f);
        for k in 0..src.len() {
            builder
                .ins()
                .store(MemFlagsData::trusted(), zero, buf, (k * 16) as i32);
        }
        buf
    };
    let load_all = |builder: &mut FunctionBuilder, buf: ClifValue| -> Parts {
        (0..src.len())
            .map(|k| {
                builder
                    .ins()
                    .load(VEC_PART, MemFlagsData::trusted(), buf, (k * 16) as i32)
            })
            .collect()
    };
    if let Some(table) = table {
        let mut out = Vec::with_capacity(src.len());
        let mut counts = Vec::with_capacity(src.len());
        for (&v, &m) in src.iter().zip(mask) {
            let m = as_lanes(builder, m, int);
            let zero = builder.ins().iconst(lane_int_type(lane), 0);
            let zero = builder.ins().splat(lane_vec_type(int), zero);
            let set = builder.ins().icmp(IntCC::NotEqual, m, zero);
            let bits = builder.ins().vhigh_bits(types::I64, set);
            let row = builder.ins().ishl_imm_u(bits, 4);
            let at = builder.ins().iadd(table, row);
            let control = builder
                .ins()
                .load(types::I8X16, MemFlagsData::trusted(), at, 0);
            let bytes = as_lanes(builder, v, Type::I8);
            let packed = builder.ins().swizzle(bytes, control);
            out.push(to_part(builder, packed));
            counts.push(builder.ins().popcnt(bits));
        }
        if out.len() == 1 {
            return out;
        }
        let buf = buffer(builder, 0);
        let mut off = c64(builder, 0);
        for (part, n) in out.iter().zip(counts) {
            // At the running count, so aligned only to the lane size.
            let addr = builder.ins().iadd(buf, off);
            builder.ins().store(user_mem_flags(), *part, addr, 0);
            let bytes = builder.ins().ishl_imm_u(n, size.trailing_zeros() as i64);
            off = builder.ins().iadd(off, bytes);
        }
        return load_all(builder, buf);
    }
    let buf = buffer(builder, size);
    let mut at = c64(builder, 0);
    for (&v, &m) in src.iter().zip(mask) {
        let v = as_lanes(builder, v, lane);
        let m = as_lanes(builder, m, int);
        for i in 0..per_part {
            let x = builder.ins().extractlane(v, i as u8);
            let off = builder.ins().ishl_imm_u(at, size.trailing_zeros() as i64);
            let addr = builder.ins().iadd(buf, off);
            builder.ins().store(MemFlagsData::trusted(), x, addr, 0);
            let bit = builder.ins().extractlane(m, i as u8);
            let set = builder.ins().icmp_imm_u(IntCC::NotEqual, bit, 0);
            let set = builder.ins().uextend(types::I64, set);
            at = builder.ins().iadd(at, set);
        }
    }
    let off = builder.ins().ishl_imm_u(at, size.trailing_zeros() as i64);
    let addr = builder.ins().iadd(buf, off);
    let none = builder.ins().iconst(lane_int_type(lane), 0);
    builder.ins().store(MemFlagsData::trusted(), none, addr, 0);
    load_all(builder, buf)
}

/// `vcount m:lane`: the set (non-zero) lanes of each 128-bit part as a bit mask
/// (`vhigh_bits` of a compare: `movmskps`, AArch64's narrowing sequence), counted.
fn emit_count(builder: &mut FunctionBuilder, mask: &[ClifValue], lane: Type) -> ClifValue {
    let int = int_lane(lane);
    let mut n = c64(builder, 0);
    for &m in mask {
        let m = as_lanes(builder, m, int);
        let zero = builder.ins().iconst(lane_int_type(lane), 0);
        let zero = builder.ins().splat(lane_vec_type(int), zero);
        let set = builder.ins().icmp(IntCC::NotEqual, m, zero);
        let bits = builder.ins().vhigh_bits(types::I64, set);
        let c = builder.ins().popcnt(bits);
        n = builder.ins().iadd(n, c);
    }
    n
}

/// `stm p, v, n:lane`: writes only the first `n` lanes.
fn emit_masked_store(
    builder: &mut FunctionBuilder,
    guard: Option<Guard>,
    ptr: ClifValue,
    parts: &[ClifValue],
    count: ClifValue,
    ty: Type,
    lane: Type,
) {
    let lanes = lanes_of(ty, lane);
    let n = clamp_count(builder, count, lanes);
    if guard.is_some() {
        let bytes = builder.ins().imul_imm_s(n, lane.byte_size() as i64);
        emit_bounds_check(builder, guard, ptr, bytes);
    }
    let full_blk = builder.create_block();
    let part_blk = builder.create_block();
    let done = builder.create_block();
    let is_full = builder.ins().icmp_imm_u(IntCC::Equal, n, lanes);
    builder.ins().brif(is_full, full_blk, &[], part_blk, &[]);

    builder.switch_to_block(full_blk);
    store_parts(builder, ptr, parts);
    builder.ins().jump(done, &[]);

    builder.switch_to_block(part_blk);
    let scratch = vector_scratch(builder, ty);
    store_parts(builder, scratch, parts);
    emit_lane_copy(builder, scratch, ptr, n, lane);
    builder.ins().jump(done, &[]);

    builder.switch_to_block(done);
}

fn jump_with(builder: &mut FunctionBuilder, target: ClifBlock, vals: &[ClifValue]) {
    let args: Vec<BlockArg> = vals.iter().copied().map(BlockArg::Value).collect();
    builder.ins().jump(target, &args);
}

/// Sandbox arena bounds, and the block that reports a violation `(addr, size)` and unwinds.
#[derive(Clone, Copy)]
struct Guard {
    base: i64,
    len: i64,
    /// Bytes at the start of the arena that hold `data`: reads only.
    readonly: i64,
    fault: ClifBlock,
}

/// The guard of a write: the arena past its read-only `data`.
fn writes(guard: Option<Guard>) -> Option<Guard> {
    guard.map(|g| Guard {
        base: g.base + g.readonly,
        len: g.len - g.readonly,
        readonly: 0,
        fault: g.fault,
    })
}

/// Where a module's `data` lives: a data object of the Cranelift module, or (sandboxed) a
/// fixed address in the arena's read-only part.
#[derive(Debug, Clone, Copy)]
pub enum DataPlace {
    Object(DataId),
    Fixed(i64),
}

/// Defines each of `ir_mod`'s `data` as a read-only object of `module`, `DATA_ALIGN`-aligned.
pub fn define_data<M: ClifModule>(
    module: &mut M,
    ir_mod: &achainsaw_ir::ast::Module,
) -> Result<HashMap<String, DataPlace>> {
    let mut places = HashMap::new();
    for d in &ir_mod.data {
        let id = module.declare_anonymous_data(false, false)?;
        let mut desc = DataDescription::new();
        desc.define(d.bytes.clone().into_boxed_slice());
        desc.set_align(achainsaw_ir::ast::DATA_ALIGN as u64);
        module.define_data(id, &desc)?;
        places.insert(d.name.clone(), DataPlace::Object(id));
    }
    Ok(places)
}

/// Bytes per entry of a handle table: the function's address, its signature id, and its
/// scalar trampoline's address (0 without one), which `par` through a handle runs.
pub const HANDLE_ENTRY_BYTES: i64 = 24;

/// Defines `ir_mod`'s function handle table, when it uses handles: an entry per function in
/// handle order (`HANDLE_ENTRY_BYTES`; signature ids from `achainsaw_ir::indirect`). The
/// table is the runtime's, not the program's: sandboxed code reaches it only through the
/// checked loads of `call_indirect` and `par`. `trampolines` (JIT) gives the functions'
/// trampolines.
pub fn define_handle_table<M: ClifModule>(
    module: &mut M,
    ir_mod: &achainsaw_ir::ast::Module,
    func_ids: &HashMap<String, FuncId>,
    trampolines: Option<&HashMap<String, FuncId>>,
) -> Result<Option<(DataId, achainsaw_ir::indirect::HandleTable)>> {
    if !achainsaw_ir::indirect::uses_handles(ir_mod) {
        return Ok(None);
    }
    let entries = achainsaw_ir::indirect::HandleTable::new(ir_mod);
    let size = HANDLE_ENTRY_BYTES as usize;
    let mut bytes = vec![0u8; size * entries.entries.len().max(1)];
    for (i, (_, sig)) in entries.entries.iter().enumerate() {
        bytes[size * i + 8..size * i + 16].copy_from_slice(&(*sig as u64).to_le_bytes());
    }
    let id = module.declare_anonymous_data(false, false)?;
    let mut desc = DataDescription::new();
    desc.define(bytes.into_boxed_slice());
    desc.set_align(16);
    for (i, (name, _)) in entries.entries.iter().enumerate() {
        let f = module.declare_func_in_data(func_ids[name], &mut desc);
        desc.write_function_addr((size * i) as u32, f);
        if let Some(t) = trampolines.and_then(|t| t.get(name)) {
            let tr = module.declare_func_in_data(*t, &mut desc);
            desc.write_function_addr((size * i + 16) as u32, tr);
        }
    }
    module.define_data(id, &desc)?;
    Ok(Some((id, entries)))
}

/// Checks handle `h` against signature id `want`: leaves the builder in a block where
/// they pass, with the address of `h`'s table entry, and returns the block where they fail
/// (empty, for the caller to fill).
fn emit_handle_check<M: ClifModule>(
    builder: &mut FunctionBuilder,
    module: &mut M,
    hc: &HandleConfig,
    h: ClifValue,
    want: u32,
) -> (ClifValue, cranelift_codegen::ir::Block) {
    let n = hc.entries.entries.len() as i64;
    let check = builder.create_block();
    let pass = builder.create_block();
    let bad = builder.create_block();
    let idx = builder.ins().iadd_imm_s(h, -1);
    let in_range = builder.ins().icmp_imm_u(IntCC::UnsignedLessThan, idx, n);
    builder.ins().brif(in_range, check, &[], bad, &[]);
    builder.switch_to_block(check);
    let gv = module.declare_data_in_func(hc.table, builder.func);
    let base = builder.ins().symbol_value(types::I64, gv);
    let off = builder.ins().imul_imm_s(idx, HANDLE_ENTRY_BYTES);
    let entry = builder.ins().iadd(base, off);
    let sig = builder.ins().load(
        types::I64,
        MemFlagsData::trusted().with_readonly(true),
        entry,
        8,
    );
    let ok = builder.ins().icmp_imm_u(IntCC::Equal, sig, want as i64);
    builder.ins().brif(ok, pass, &[], bad, &[]);
    builder.switch_to_block(pass);
    (entry, bad)
}

/// Zero of each part of a value of type `ty`.
fn zero_parts(builder: &mut FunctionBuilder, ty: Type) -> Vec<ClifValue> {
    let v = match ty {
        Type::F32 => builder.ins().f32const(0.0),
        Type::F64 => builder.ins().f64const(0.0),
        Type::I64 | Type::Ptr => builder.ins().iconst(types::I64, 0),
        Type::I32 => builder.ins().iconst(types::I32, 0),
        Type::I16 | Type::F16 | Type::BF16 => builder.ins().iconst(types::I16, 0),
        Type::I8 => builder.ins().iconst(types::I8, 0),
        Type::V128 | Type::V256 | Type::V512 | Type::Vx => {
            let zero_f = builder.ins().f32const(0.0);
            builder.ins().splat(VEC_PART, zero_f)
        }
    };
    vec![v; part_count(ty)]
}

/// Branches to the fault block unless `[ptr, ptr + size)` lies inside the arena or
/// `size` is 0, leaving the builder in the passing block. `size` must not exceed
/// `MIN_SANDBOX_ARENA_BYTES`.
fn emit_bounds_check(
    builder: &mut FunctionBuilder,
    guard: Option<Guard>,
    ptr: ClifValue,
    size: ClifValue,
) {
    let Some(g) = guard else { return };
    let base = c64(builder, g.base);
    let off = builder.ins().isub(ptr, base);
    let len = c64(builder, g.len);
    let room = builder.ins().isub(len, size);
    let fits = builder
        .ins()
        .icmp(IntCC::UnsignedLessThanOrEqual, off, room);
    let empty = builder.ins().icmp_imm_u(IntCC::Equal, size, 0);
    let ok = builder.ins().bor(fits, empty);
    let pass = builder.create_block();
    builder.ins().brif(
        ok,
        pass,
        &[],
        g.fault,
        &[BlockArg::Value(ptr), BlockArg::Value(size)],
    );
    builder.switch_to_block(pass);
}

/// Sandbox checks of an atomic access of `size` bytes at `ptr`: in bounds, and aligned to
/// `size` (a misaligned one reports its size with `MISALIGNED_FAULT` set).
fn emit_atomic_checks(
    builder: &mut FunctionBuilder,
    guard: Option<Guard>,
    ptr: ClifValue,
    size: usize,
) {
    let Some(g) = guard else { return };
    emit_bounds_check_const(builder, guard, ptr, size);
    if size == 1 {
        return;
    }
    let low = builder.ins().band_imm_u(ptr, size as i64 - 1);
    let aligned = builder.ins().icmp_imm_u(IntCC::Equal, low, 0);
    let flagged = c64(builder, (size as u64 | MISALIGNED_FAULT) as i64);
    let pass = builder.create_block();
    builder.ins().brif(
        aligned,
        pass,
        &[],
        g.fault,
        &[BlockArg::Value(ptr), BlockArg::Value(flagged)],
    );
    builder.switch_to_block(pass);
}

fn emit_bounds_check_const(
    builder: &mut FunctionBuilder,
    guard: Option<Guard>,
    ptr: ClifValue,
    size: usize,
) {
    if guard.is_some() {
        let size = c64(builder, size as i64);
        emit_bounds_check(builder, guard, ptr, size);
    }
}

/// Pointer to element `row * cols + col` of a row-major matrix with `esize`-byte elements.
fn elem_ptr(
    builder: &mut FunctionBuilder,
    base: ClifValue,
    row: ClifValue,
    cols: ClifValue,
    col: ClifValue,
    esize: i64,
) -> ClifValue {
    let idx = builder.ins().imul(row, cols);
    let idx = builder.ins().iadd(idx, col);
    let size = c64(builder, esize);
    let off = builder.ins().imul(idx, size);
    builder.ins().iadd(base, off)
}

/// Element type loaded for an `mm` operand.
fn mm_elem_type(dtype: Type) -> types::Type {
    match dtype {
        Type::BF16 | Type::F16 => types::I16,
        Type::I8 => types::I8,
        _ => types::F32,
    }
}

fn scalar(values: &Values, name: &str) -> (ClifValue, Type) {
    let (parts, ty) = &values[name];
    (parts[0], *ty)
}

/// Address of a memory operand: `ptr`, or `ptr + i * size` for `ptr[i]`, the size being the
/// index's unit or `implied` (a power of two, so a shift that folds into x86 addressing).
fn mem_addr(
    builder: &mut FunctionBuilder,
    values: &Values,
    ptr: &str,
    index: Option<&Index>,
    implied: Type,
) -> ClifValue {
    let (p, _) = scalar(values, ptr);
    let Some(ix) = index else {
        return p;
    };
    let (i, _) = scalar(values, &ix.reg);
    let size = ix.unit_or(implied).byte_size() as i64;
    let off = builder.ins().ishl_imm_u(i, size.trailing_zeros() as i64);
    builder.ins().iadd(p, off)
}

fn parts(values: &Values, name: &str) -> (Parts, Type) {
    values[name].clone()
}

/// All parts of the named registers, flattened in order (call and branch arguments).
fn flat_args(values: &Values, names: &[String]) -> Vec<ClifValue> {
    names
        .iter()
        .flat_map(|n| values[n].0.iter().copied())
        .collect()
}

/// `VUnary` on the 128-bit parts of a vector. Conversions work part by part;
/// widening reads the low or high half of the parts, each source part giving two results.
fn vunary_parts(
    builder: &mut FunctionBuilder,
    op: VUnaryOp,
    lane: Type,
    src: &[ClifValue],
) -> Parts {
    match op {
        VUnaryOp::Exp | VUnaryOp::Log | VUnaryOp::Tanh | VUnaryOp::Sin | VUnaryOp::Cos => {
            unreachable!("{op:?} is expanded by achainsaw_ir::math before code generation")
        }
        VUnaryOp::Itof | VUnaryOp::Uitof | VUnaryOp::Ftoi | VUnaryOp::Ftoui => src
            .iter()
            .map(|&p| {
                let x = as_lanes(builder, p, op.source_lane(lane));
                let to = lane_vec_type(lane);
                let r = match op {
                    VUnaryOp::Itof => builder.ins().fcvt_from_sint(to, x),
                    VUnaryOp::Uitof => builder.ins().fcvt_from_uint(to, x),
                    // x86 has no packed f64 -> i64 conversion, which Cranelift lowers only
                    // inside a narrowing, so i64 lanes convert one by one (two per part).
                    VUnaryOp::Ftoi | VUnaryOp::Ftoui if lane == Type::I64 => {
                        let mut r = builder.ins().iconst(types::I64, 0);
                        r = builder.ins().splat(types::I64X2, r);
                        for i in 0..2u8 {
                            let f = builder.ins().extractlane(x, i);
                            let v = if op == VUnaryOp::Ftoi {
                                builder.ins().fcvt_to_sint_sat(types::I64, f)
                            } else {
                                builder.ins().fcvt_to_uint_sat(types::I64, f)
                            };
                            r = builder.ins().insertlane(r, v, i);
                        }
                        r
                    }
                    VUnaryOp::Ftoi => builder.ins().fcvt_to_sint_sat(to, x),
                    _ => builder.ins().fcvt_to_uint_sat(to, x),
                };
                to_part(builder, r)
            })
            .collect(),
        VUnaryOp::Abs | VUnaryOp::Neg | VUnaryOp::Sqrt | VUnaryOp::Rsqrt => src
            .iter()
            .map(|&p| {
                let x = as_lanes(builder, p, lane);
                let r = match (op, lane.is_float()) {
                    (VUnaryOp::Abs, true) => builder.ins().fabs(x),
                    (VUnaryOp::Abs, false) => builder.ins().iabs(x),
                    (VUnaryOp::Neg, true) => builder.ins().fneg(x),
                    (VUnaryOp::Neg, false) => builder.ins().ineg(x),
                    (VUnaryOp::Sqrt, _) => builder.ins().sqrt(x),
                    // 1 / sqrt(x), correctly rounded twice (never an estimate).
                    _ => {
                        let one = if lane == Type::F32 {
                            builder.ins().f32const(1.0)
                        } else {
                            builder.ins().f64const(1.0)
                        };
                        let one = builder.ins().splat(lane_vec_type(lane), one);
                        let root = builder.ins().sqrt(x);
                        builder.ins().fdiv(one, root)
                    }
                };
                to_part(builder, r)
            })
            .collect(),
        VUnaryOp::Floor
        | VUnaryOp::Ceil
        | VUnaryOp::Round
        | VUnaryOp::RoundEven
        | VUnaryOp::RoundZ => src
            .iter()
            .map(|&p| {
                let x = as_lanes(builder, p, lane);
                let r = match op {
                    VUnaryOp::Floor => builder.ins().floor(x),
                    VUnaryOp::Ceil => builder.ins().ceil(x),
                    VUnaryOp::Round => round_away(builder, x),
                    VUnaryOp::RoundEven => builder.ins().nearest(x),
                    _ => builder.ins().trunc(x),
                };
                to_part(builder, r)
            })
            .collect(),
        VUnaryOp::Popcnt | VUnaryOp::Clz | VUnaryOp::Ctz => src
            .iter()
            .map(|&p| vbitcount_part(builder, op, lane, p))
            .collect(),
        VUnaryOp::Rev => {
            let m = 16 / lane.byte_size();
            src.iter()
                .rev()
                .map(|&p| shuffle_lanes(builder, p, p, lane, |j| m - 1 - j))
                .collect()
        }
        VUnaryOp::WidenLo
        | VUnaryOp::WidenHi
        | VUnaryOp::UWidenLo
        | VUnaryOp::UWidenHi
        | VUnaryOp::FWidenLo
        | VUnaryOp::FWidenHi => {
            let narrow = op.source_lane(lane);
            let lo = op.is_low_half();
            let unsigned = matches!(op, VUnaryOp::UWidenLo | VUnaryOp::UWidenHi);
            // One half of a part's lanes, widened: sign- or zero-extended integers, f32 to
            // f64, or f16/bf16 bits zero-extended to i32 and converted to f32.
            let widen = |b: &mut FunctionBuilder, x: ClifValue, low: bool| -> ClifValue {
                let r = match narrow {
                    Type::F32 => {
                        let x = if low {
                            x
                        } else {
                            let hi = shuffle_lanes(b, x, x, Type::F32, |j| 2 + j % 2);
                            as_lanes(b, hi, Type::F32)
                        };
                        b.ins().fvpromote_low(x)
                    }
                    Type::F16 | Type::BF16 => {
                        let bits = if low {
                            b.ins().uwiden_low(x)
                        } else {
                            b.ins().uwiden_high(x)
                        };
                        if narrow == Type::F16 {
                            f16x4_to_f32x4(b, bits)
                        } else {
                            let bits = b.ins().ishl_imm_u(bits, 16);
                            b.ins().bitcast(types::F32X4, bitcast_flags(), bits)
                        }
                    }
                    _ if unsigned && low => b.ins().uwiden_low(x),
                    _ if unsigned => b.ins().uwiden_high(x),
                    _ if low => b.ins().swiden_low(x),
                    _ => b.ins().swiden_high(x),
                };
                to_part(b, r)
            };
            if src.len() == 1 {
                let x = as_lanes(builder, src[0], narrow);
                return vec![widen(builder, x, lo)];
            }
            let half = src.len() / 2;
            let range = if lo { 0..half } else { half..src.len() };
            let mut out = Vec::with_capacity(src.len());
            for &p in &src[range] {
                let x = as_lanes(builder, p, narrow);
                out.push(widen(builder, x, true));
                out.push(widen(builder, x, false));
            }
            out
        }
    }
}

/// `mag` with the sign bit of `sgn`, for floats or float vectors.
fn copysign(builder: &mut FunctionBuilder, mag: ClifValue, sgn: ClifValue) -> ClifValue {
    let ty = builder.func.dfg.value_type(mag);
    if !ty.is_vector() {
        return builder.ins().fcopysign(mag, sgn);
    }
    let (int_lane, bit) = if ty.lane_type() == types::F32 {
        (types::I32, 1i64 << 31)
    } else {
        (types::I64, i64::MIN)
    };
    let m = builder.ins().iconst(int_lane, bit);
    let m = builder.ins().splat(ty.as_int(), m);
    let m = builder.ins().bitcast(ty, bitcast_flags(), m);
    builder.ins().bitselect(m, sgn, mag)
}

/// Rounds floats (scalar or vector) to the nearest integral value, halfway cases away from
/// zero (C's `round`): t = trunc(x), plus copysign(1, x) when |x - t| >= 0.5. Every step is
/// exact, so it matches LLVM's `llvm.round` bit for bit.
fn round_away(builder: &mut FunctionBuilder, x: ClifValue) -> ClifValue {
    let ty = builder.func.dfg.value_type(x);
    let t = builder.ins().trunc(x);
    let d = builder.ins().fsub(x, t);
    let ad = builder.ins().fabs(d);
    let (half, one) = if ty.lane_type() == types::F32 {
        (builder.ins().f32const(0.5), builder.ins().f32const(1.0))
    } else {
        (builder.ins().f64const(0.5), builder.ins().f64const(1.0))
    };
    let (half, one) = if ty.is_vector() {
        (builder.ins().splat(ty, half), builder.ins().splat(ty, one))
    } else {
        (half, one)
    };
    let one = copysign(builder, one, x);
    let up = builder.ins().fadd(t, one);
    let c = builder.ins().fcmp(FloatCC::GreaterThanOrEqual, ad, half);
    if ty.is_vector() {
        let m = builder.ins().bitcast(ty, bitcast_flags(), c);
        builder.ins().bitselect(m, up, t)
    } else {
        builder.ins().select(c, up, t)
    }
}

/// `vpopcnt`, `vclz` and `vctz` on a 128-bit part. Cranelift counts bits only in i8x16
/// lanes (AVX512-BITALG `vpopcntb`, SSSE3 `pshufb` lookups, AArch64 `cnt`), so wider lanes
/// add their bytes' counts with shifts. Leading zeros are the zero bits of `x` smeared right
/// (each bit below its top set bit set), trailing zeros the set bits of `!x & (x - 1)`.
fn vbitcount_part(
    builder: &mut FunctionBuilder,
    op: VUnaryOp,
    lane: Type,
    p: ClifValue,
) -> ClifValue {
    let bits = lane.bit_width().unwrap() as i64;
    let x = as_lanes(builder, p, lane);
    let x = match op {
        VUnaryOp::Clz => {
            let mut s = x;
            let mut k = 1;
            while k < bits {
                let t = builder.ins().ushr_imm_u(s, k);
                s = builder.ins().bor(s, t);
                k *= 2;
            }
            builder.ins().bnot(s)
        }
        VUnaryOp::Ctz => {
            let m1 = builder.ins().iconst(lane_int_type(lane), -1);
            let m1 = builder.ins().splat(lane_vec_type(lane), m1);
            let below = builder.ins().iadd(x, m1);
            builder.ins().band_not(below, x)
        }
        _ => x,
    };
    let bytes = as_lanes(builder, x, Type::I8);
    let counts = builder.ins().popcnt(bytes);
    let mut s = as_lanes(builder, counts, lane);
    if bits > 8 {
        // The low byte of each lane accumulates the counts of all its bytes.
        let mut k = 8;
        while k < bits {
            let t = builder.ins().ushr_imm_u(s, k);
            s = builder.ins().iadd(s, t);
            k *= 2;
        }
        let m = builder.ins().iconst(lane_int_type(lane), 0xff);
        let m = builder.ins().splat(lane_vec_type(lane), m);
        s = builder.ins().band(s, m);
    }
    to_part(builder, s)
}

/// `vmulhi`/`vumulhi` on a 128-bit part: the high half of each lane's double-width product.
/// Cranelift has no vector multiply-high, so the products are formed in widened lanes. An
/// i16 product shifted down by 16 fits i16 (u16 when unsigned), so narrowing it saturates
/// nothing; the high words of i32 products (i64 lanes) are picked by a shuffle.
fn vmulhi_part(
    builder: &mut FunctionBuilder,
    unsigned: bool,
    lane: Type,
    a: ClifValue,
    b: ClifValue,
) -> ClifValue {
    let wide = |builder: &mut FunctionBuilder, high: bool| {
        let (x, y) = match (unsigned, high) {
            (false, false) => (builder.ins().swiden_low(a), builder.ins().swiden_low(b)),
            (false, true) => (builder.ins().swiden_high(a), builder.ins().swiden_high(b)),
            (true, false) => (builder.ins().uwiden_low(a), builder.ins().uwiden_low(b)),
            (true, true) => (builder.ins().uwiden_high(a), builder.ins().uwiden_high(b)),
        };
        builder.ins().imul(x, y)
    };
    let lo = wide(builder, false);
    let hi = wide(builder, true);
    if lane == Type::I32 {
        return shuffle_lanes(builder, lo, hi, Type::I32, |j| 2 * j + 1);
    }
    let r = if unsigned {
        let lo = builder.ins().ushr_imm_u(lo, 16);
        let hi = builder.ins().ushr_imm_u(hi, 16);
        builder.ins().unarrow(lo, hi)
    } else {
        let lo = builder.ins().sshr_imm_u(lo, 16);
        let hi = builder.ins().sshr_imm_u(hi, 16);
        builder.ins().snarrow(lo, hi)
    };
    to_part(builder, r)
}

/// Permutes the `lane` lanes of two 128-bit parts: lane `j` of the result is lane `pick(j)`
/// of `a` followed by `b` (indices from `16 / lane bytes` on select from `b`).
fn shuffle_lanes(
    builder: &mut FunctionBuilder,
    a: ClifValue,
    b: ClifValue,
    lane: Type,
    pick: impl Fn(usize) -> usize,
) -> ClifValue {
    let s = lane.byte_size();
    let mask: Vec<u8> = (0..16).map(|i| (pick(i / s) * s + i % s) as u8).collect();
    let mask = builder.func.dfg.immediates.push(ConstantData::from(mask));
    let x = as_lanes(builder, a, Type::I8);
    let y = as_lanes(builder, b, Type::I8);
    let r = builder.ins().shuffle(x, y, mask);
    to_part(builder, r)
}

/// `VZip` on the 128-bit parts of two vectors. A zip of the low (high) halves reads the low
/// (high) half of each operand's parts, and each of those part pairs gives two result parts;
/// an unzip reads `a`'s parts followed by `b`'s, each consecutive pair giving one result part.
fn vzip_parts(
    builder: &mut FunctionBuilder,
    op: VZipOp,
    lane: Type,
    a: &[ClifValue],
    b: &[ClifValue],
) -> Parts {
    let m = 16 / lane.byte_size();
    // Interleaves the low or high half of two parts' lanes.
    let zip = |builder: &mut FunctionBuilder, x, y, high: bool| {
        let base = if high { m / 2 } else { 0 };
        shuffle_lanes(builder, x, y, lane, |j| base + j / 2 + (j % 2) * m)
    };
    if op.is_zip() {
        if a.len() == 1 {
            return vec![zip(builder, a[0], b[0], !op.is_lo())];
        }
        let half = a.len() / 2;
        let start = if op.is_lo() { 0 } else { half };
        let mut out = Vec::with_capacity(a.len());
        for k in start..start + half {
            out.push(zip(builder, a[k], b[k], false));
            out.push(zip(builder, a[k], b[k], true));
        }
        return out;
    }
    let odd = usize::from(!op.is_lo());
    let all: Vec<ClifValue> = a.iter().chain(b).copied().collect();
    all.chunks(2)
        .map(|pair| shuffle_lanes(builder, pair[0], pair[1], lane, |j| 2 * j + odd))
        .collect()
}

/// Combines two lane values for a horizontal reduction.
/// Float min/max, scalar or vector: AIR's default semantics (`fmin`/`fmax`: NaN if either
/// operand is NaN, -0.0 below +0.0), or with `fast_math` compare and select
/// (`a > b ? a : b` for max, `a < b ? a : b` for min).
fn float_minmax(
    builder: &mut FunctionBuilder,
    is_max: bool,
    fast: bool,
    a: ClifValue,
    b: ClifValue,
) -> ClifValue {
    if !fast {
        return if is_max {
            builder.ins().fmax(a, b)
        } else {
            builder.ins().fmin(a, b)
        };
    }
    let cc = if is_max {
        FloatCC::GreaterThan
    } else {
        FloatCC::LessThan
    };
    let c = builder.ins().fcmp(cc, a, b);
    let ty = builder.func.dfg.value_type(a);
    if ty.is_vector() {
        let m = builder.ins().bitcast(ty, bitcast_flags(), c);
        builder.ins().bitselect(m, a, b)
    } else {
        builder.ins().select(c, a, b)
    }
}

fn reduce_pair(
    builder: &mut FunctionBuilder,
    op: VectorReduceOp,
    lane: Type,
    fast: bool,
    a: ClifValue,
    b: ClifValue,
) -> ClifValue {
    match (op, lane.is_float()) {
        (VectorReduceOp::Sum, true) => builder.ins().fadd(a, b),
        (VectorReduceOp::Sum, false) => builder.ins().iadd(a, b),
        (VectorReduceOp::Max, true) => float_minmax(builder, true, fast, a, b),
        (VectorReduceOp::Max, false) => builder.ins().smax(a, b),
        (VectorReduceOp::Min, true) => float_minmax(builder, false, fast, a, b),
        (VectorReduceOp::Min, false) => builder.ins().smin(a, b),
    }
}

/// Reduces values with the canonical recursive-halves tree:
/// `reduce(v) = op(reduce(lo half), reduce(hi half))`.
fn reduce_tree(
    builder: &mut FunctionBuilder,
    op: VectorReduceOp,
    lane: Type,
    fast: bool,
    vals: &[ClifValue],
) -> ClifValue {
    if vals.len() == 1 {
        return vals[0];
    }
    let (lo, hi) = vals.split_at(vals.len() / 2);
    let a = reduce_tree(builder, op, lane, fast, lo);
    let b = reduce_tree(builder, op, lane, fast, hi);
    reduce_pair(builder, op, lane, fast, a, b)
}

fn vbinary_part(
    builder: &mut FunctionBuilder,
    op: VBinOp,
    lane: Type,
    fast: bool,
    l: ClifValue,
    r: ClifValue,
) -> ClifValue {
    if op.is_bitwise() {
        let a = as_lanes(builder, l, Type::I32);
        let b = as_lanes(builder, r, Type::I32);
        let res = match op {
            VBinOp::And => builder.ins().band(a, b),
            VBinOp::Or => builder.ins().bor(a, b),
            _ => builder.ins().bxor(a, b),
        };
        return to_part(builder, res);
    }
    let a = as_lanes(builder, l, lane);
    let b = as_lanes(builder, r, lane);
    let res = match (op, lane.is_float()) {
        (VBinOp::Add, true) => builder.ins().fadd(a, b),
        (VBinOp::Add, false) => builder.ins().iadd(a, b),
        (VBinOp::Sub, true) => builder.ins().fsub(a, b),
        (VBinOp::Sub, false) => builder.ins().isub(a, b),
        (VBinOp::Mul, true) => builder.ins().fmul(a, b),
        (VBinOp::Mul, false) => builder.ins().imul(a, b),
        (VBinOp::Min, true) => float_minmax(builder, false, fast, a, b),
        (VBinOp::Min, false) => builder.ins().smin(a, b),
        (VBinOp::Max, true) => float_minmax(builder, true, fast, a, b),
        (VBinOp::Max, false) => builder.ins().smax(a, b),
        // The validator only allows integer lanes for vumin/vumax.
        (VBinOp::Umin, _) => builder.ins().umin(a, b),
        (VBinOp::Umax, _) => builder.ins().umax(a, b),
        // The validator only allows float lanes for vdiv.
        (VBinOp::Div, _) => builder.ins().fdiv(a, b),
        (VBinOp::Copysign, _) => copysign(builder, a, b),
        // The validator only allows i8 and i16 lanes for the saturating ops.
        (VBinOp::AddSat, _) => builder.ins().sadd_sat(a, b),
        (VBinOp::SubSat, _) => builder.ins().ssub_sat(a, b),
        (VBinOp::UAddSat, _) => builder.ins().uadd_sat(a, b),
        (VBinOp::USubSat, _) => builder.ins().usub_sat(a, b),
        (VBinOp::MulHi | VBinOp::UMulHi, _) => {
            return vmulhi_part(builder, op == VBinOp::UMulHi, lane, a, b)
        }
        (VBinOp::And | VBinOp::Or | VBinOp::Xor, _) => unreachable!(),
        // Takes the table from the first part (`vtbl_part`).
        (VBinOp::Tbl, _) => unreachable!(),
    };
    to_part(builder, res)
}

/// Whether `vtbl` can use Cranelift's `swizzle`: AArch64 `tbl`, x86 `pshufb` (SSSE3).
fn native_swizzle(isa: &dyn cranelift_codegen::isa::TargetIsa) -> bool {
    match isa.triple().architecture {
        target_lexicon::Architecture::Aarch64(_) => true,
        target_lexicon::Architecture::X86_64 => isa
            .isa_flags()
            .iter()
            .any(|f| f.name == "has_ssse3" && f.as_bool() == Some(true)),
        _ => false,
    }
}

/// `vtbl` on a 128-bit part: byte i is byte `idx[i] & 15` of the table part `t`. With
/// `swizzle` one instruction after the mask; without it (x86 before SSSE3), each of the 16
/// table bytes is selected where the index equals its position.
fn vtbl_part(
    builder: &mut FunctionBuilder,
    native: bool,
    t: ClifValue,
    idx: ClifValue,
) -> ClifValue {
    let t = as_lanes(builder, t, Type::I8);
    let x = as_lanes(builder, idx, Type::I8);
    let ty = builder.func.dfg.value_type(x);
    let k15 = builder.ins().iconst(types::I8, 15);
    let m15 = builder.ins().splat(ty, k15);
    let x = builder.ins().band(x, m15);
    let res = if native {
        builder.ins().swizzle(t, x)
    } else {
        let zero = builder.ins().iconst(types::I8, 0);
        let mut acc = builder.ins().splat(ty, zero);
        for j in 0..16u8 {
            let kj = builder.ins().iconst(types::I8, j as i64);
            let sj = builder.ins().splat(ty, kj);
            let hit = builder.ins().icmp(IntCC::Equal, x, sj);
            let tj = builder.ins().extractlane(t, j);
            let vj = builder.ins().splat(ty, tj);
            let pick = builder.ins().band(hit, vj);
            acc = builder.ins().bor(acc, pick);
        }
        acc
    };
    to_part(builder, res)
}

fn vcmp_part(
    builder: &mut FunctionBuilder,
    op: VCmpOp,
    lane: Type,
    l: ClifValue,
    r: ClifValue,
) -> ClifValue {
    let a = as_lanes(builder, l, lane);
    let b = as_lanes(builder, r, lane);
    let res = if lane.is_float() {
        let cc = match op {
            VCmpOp::Eq => FloatCC::Equal,
            VCmpOp::Ne => FloatCC::NotEqual,
            VCmpOp::Lt => FloatCC::LessThan,
            VCmpOp::Gt => FloatCC::GreaterThan,
            VCmpOp::Le => FloatCC::LessThanOrEqual,
            VCmpOp::Ge => FloatCC::GreaterThanOrEqual,
            // The validator only allows integer lanes for unsigned compares.
            VCmpOp::Ult | VCmpOp::Ugt | VCmpOp::Ule | VCmpOp::Uge => unreachable!(),
        };
        builder.ins().fcmp(cc, a, b)
    } else {
        let cc = match op {
            VCmpOp::Eq => IntCC::Equal,
            VCmpOp::Ne => IntCC::NotEqual,
            VCmpOp::Lt => IntCC::SignedLessThan,
            VCmpOp::Gt => IntCC::SignedGreaterThan,
            VCmpOp::Le => IntCC::SignedLessThanOrEqual,
            VCmpOp::Ge => IntCC::SignedGreaterThanOrEqual,
            VCmpOp::Ult => IntCC::UnsignedLessThan,
            VCmpOp::Ugt => IntCC::UnsignedGreaterThan,
            VCmpOp::Ule => IntCC::UnsignedLessThanOrEqual,
            VCmpOp::Uge => IntCC::UnsignedGreaterThanOrEqual,
        };
        builder.ins().icmp(cc, a, b)
    };
    to_part(builder, res)
}

fn bitcast_flags() -> MemFlagsData {
    let mut flags = MemFlagsData::new();
    flags.set_endianness(cranelift_codegen::ir::Endianness::Little);
    flags
}

/// `mm pc, pa, pb, m, n, k:dtype`: `C[m x n] += A[m x k] * B[k x n]` as inline loops
/// accumulating in f32 (i32 for i8), each element over `k` in order. Tiles of 4 rows by 2
/// vectors of 4 columns keep 8 independent accumulators, so the loop is not bound by the
/// latency of one add chain; narrower tiles and scalar loops cover the edges, and no load
/// reaches past a matrix. `fused` uses `fma` (one rounding per step), else `fmul` + `fadd`.
/// Non-positive dimensions are a no-op. With `bounds`, `rt_sandbox_check_mm` validates all
/// three matrices first. With `fuel`, charges one unit per 1024 multiply-adds before
/// starting. Either one failing branches to its block and leaves C untouched.
fn emit_matmul(
    builder: &mut FunctionBuilder,
    regs: &[ClifValue],
    dtype: Type,
    fused: bool,
    bounds: Option<(cranelift_codegen::ir::FuncRef, ClifBlock)>,
    fuel: Option<(cranelift_codegen::ir::FuncRef, ClifBlock)>,
) {
    let (pc, pa, pb, m, n, k) = (regs[0], regs[1], regs[2], regs[3], regs[4], regs[5]);
    let esize = dtype.byte_size() as i64;
    let start = builder.create_block();
    let run = builder.create_block();
    let done = builder.create_block();

    let m_pos = builder.ins().icmp_imm_s(IntCC::SignedGreaterThan, m, 0);
    let n_pos = builder.ins().icmp_imm_s(IntCC::SignedGreaterThan, n, 0);
    let k_pos = builder.ins().icmp_imm_s(IntCC::SignedGreaterThan, k, 0);
    let mn = builder.ins().band(m_pos, n_pos);
    let any = builder.ins().band(mn, k_pos);
    builder.ins().brif(any, start, &[], done, &[]);

    builder.switch_to_block(start);
    if let Some((check, trap)) = bounds {
        let es = c64(builder, esize);
        let call = builder.ins().call(check, &[pc, pa, pb, m, n, k, es]);
        let bad = builder.inst_results(call)[0];
        let checked = builder.create_block();
        builder.ins().brif(bad, trap, &[], checked, &[]);
        builder.switch_to_block(checked);
    }
    if let Some((consume, trap)) = fuel {
        // units = m*n*k / 1024 + 1, computed in f64 and saturated so huge shapes cannot wrap.
        let mf = builder.ins().fcvt_from_sint(types::F64, m);
        let nf = builder.ins().fcvt_from_sint(types::F64, n);
        let kf = builder.ins().fcvt_from_sint(types::F64, k);
        let work = builder.ins().fmul(mf, nf);
        let work = builder.ins().fmul(work, kf);
        let per_unit = builder.ins().f64const(1024.0);
        let units_f = builder.ins().fdiv(work, per_unit);
        let units = builder.ins().fcvt_to_sint_sat(types::I64, units_f);
        let units = builder.ins().iadd_imm_s(units, 1);
        let call = builder.ins().call(consume, &[units]);
        let exhausted = builder.inst_results(call)[0];
        builder.ins().brif(exhausted, trap, &[], run, &[]);
    } else {
        builder.ins().jump(run, &[]);
    }

    builder.switch_to_block(run);
    let mm = Mm {
        pc,
        pa,
        pb,
        n,
        k,
        dtype,
        esize,
        fused,
        a_stride: builder.ins().imul_imm_s(k, esize),
        b_stride: builder.ins().imul_imm_s(n, esize),
        c_stride: builder.ins().imul_imm_s(n, 4),
    };
    let zero = c64(builder, 0);
    // Blocks of 4 rows, then single rows.
    let i4 = emit_mm_rows(builder, &mm, zero, m, 4);
    emit_mm_rows(builder, &mm, i4, m, 1);
    builder.ins().jump(done, &[]);
    builder.switch_to_block(done);
}

/// True when the target has fused multiply-add instructions, so `fma` is one instruction
/// rather than a library call (AArch64 always; x86_64 with FMA3).
fn native_fma(isa: &dyn cranelift_codegen::isa::TargetIsa) -> bool {
    match isa.triple().architecture {
        target_lexicon::Architecture::Aarch64(_) => true,
        target_lexicon::Architecture::X86_64 => isa
            .isa_flags()
            .iter()
            .any(|f| f.name == "has_fma" && f.as_bool() == Some(true)),
        _ => false,
    }
}

/// How `vdot` reaches the hardware's int8 dot product. Cranelift folds fixed trees of
/// widening ops into one instruction: the signed tree into AArch64 `sdot` (with FEAT_DotProd)
/// and the unsigned-by-signed tree into x86 VNNI `vpdpbusd`.
#[derive(Clone, Copy, PartialEq)]
enum DotKind {
    /// x86 with AVX-VNNI or AVX512-VNNI: `vpdpbusd` with the sign bias.
    X86Vnni,
    /// Other x86: two `pmaddwd`s and a pairwise add.
    X86,
    /// AArch64: the `sdot` tree.
    Arm,
}

fn dot_kind(isa: &dyn cranelift_codegen::isa::TargetIsa) -> DotKind {
    let flag = |name: &str| {
        isa.isa_flags()
            .iter()
            .any(|f| f.name == name && f.as_bool() == Some(true))
    };
    match isa.triple().architecture {
        target_lexicon::Architecture::X86_64 if flag("has_avx_vnni") || flag("has_avx512vnni") => {
            DotKind::X86Vnni
        }
        target_lexicon::Architecture::X86_64 => DotKind::X86,
        _ => DotKind::Arm,
    }
}

/// `c + sum of the four products a[4i+q] * b[4i+q]` per i32 lane of a 128-bit part, for i8
/// lanes `a` and `b`: exact, with i32 wrapping.
fn vdot_part(
    builder: &mut FunctionBuilder,
    kind: DotKind,
    unsigned: bool,
    c: ClifValue,
    a: ClifValue,
    b: ClifValue,
) -> ClifValue {
    let c = as_lanes(builder, c, Type::I32);
    let a = as_lanes(builder, a, Type::I8);
    let b = as_lanes(builder, b, Type::I8);
    // The tree Cranelift folds into one instruction: signed x by signed y into `sdot c, x, y`
    // (Arm, FEAT_DotProd), unsigned x by signed y into `usdot c, x, y` (Arm, FEAT_I8MM), and
    // signed x by unsigned y into `vpdpbusd c, y, x` (x86 VNNI). Each i16 product of two bytes
    // is exact, and so is every sum in i32.
    let tree = |builder: &mut FunctionBuilder, c, x, x_unsigned: bool, y, y_unsigned: bool| {
        let mut halves = [ClifValue::from_u32(0); 2];
        for (half, high) in halves.iter_mut().zip([false, true]) {
            let mut widen = |v, uns: bool| match (uns, high) {
                (false, false) => builder.ins().swiden_low(v),
                (false, true) => builder.ins().swiden_high(v),
                (true, false) => builder.ins().uwiden_low(v),
                (true, true) => builder.ins().uwiden_high(v),
            };
            let xw = widen(x, x_unsigned);
            let yw = widen(y, y_unsigned);
            let p = builder.ins().imul(xw, yw);
            let lo = builder.ins().swiden_low(p);
            let hi = builder.ins().swiden_high(p);
            *half = builder.ins().iadd_pairwise(lo, hi);
        }
        let sums = builder.ins().iadd_pairwise(halves[0], halves[1]);
        builder.ins().iadd(sums, c)
    };
    let r = match (kind, unsigned) {
        (DotKind::Arm, _) => tree(builder, c, a, unsigned, b, false),
        (DotKind::X86Vnni, true) => tree(builder, c, b, false, a, true),
        // vpdpbusd multiplies unsigned bytes by signed ones: with a' = a ^ 0x80 = a + 128 as
        // u8, sum(a' * b) = sum(a * b) + 128 * sum(b), and the correction depends only on b.
        // The correction is the sum of each lane's four bytes of b (two pairwise adds,
        // `pmaddubsw` and `pmaddwd` by ones) times 128.
        (DotKind::X86Vnni, false) => {
            let m = builder.ins().iconst(types::I8, -128);
            let bias = builder.ins().splat(types::I8X16, m);
            let (bl, bh) = (builder.ins().swiden_low(b), builder.ins().swiden_high(b));
            let pairs = builder.ins().iadd_pairwise(bl, bh);
            let (pl, ph) = (
                builder.ins().swiden_low(pairs),
                builder.ins().swiden_high(pairs),
            );
            let sums = builder.ins().iadd_pairwise(pl, ph);
            let corr = builder.ins().ishl_imm_u(sums, 7);
            let c = builder.ins().isub(c, corr);
            let au = builder.ins().bxor(a, bias);
            tree(builder, c, b, false, au, true)
        }
        // Each pair of i16 products summed in i32 (`pmaddwd`), then adjacent pairs; unsigned
        // bytes of a widen to i16 values 0..255, which pmaddwd reads as signed exactly.
        (DotKind::X86, _) => {
            let mut pairs = [ClifValue::from_u32(0); 2];
            for (pair, high) in pairs.iter_mut().zip([false, true]) {
                let x = match (unsigned, high) {
                    (false, false) => builder.ins().swiden_low(a),
                    (false, true) => builder.ins().swiden_high(a),
                    (true, false) => builder.ins().uwiden_low(a),
                    (true, true) => builder.ins().uwiden_high(a),
                };
                let y = if high {
                    builder.ins().swiden_high(b)
                } else {
                    builder.ins().swiden_low(b)
                };
                let (xl, yl) = (builder.ins().swiden_low(x), builder.ins().swiden_low(y));
                let (xh, yh) = (builder.ins().swiden_high(x), builder.ins().swiden_high(y));
                let pl = builder.ins().imul(xl, yl);
                let ph = builder.ins().imul(xh, yh);
                *pair = builder.ins().iadd_pairwise(pl, ph);
            }
            let sums = builder.ins().iadd_pairwise(pairs[0], pairs[1]);
            builder.ins().iadd(sums, c)
        }
    };
    to_part(builder, r)
}

/// Operands and strides of one `mm`.
struct Mm {
    pc: ClifValue,
    pa: ClifValue,
    pb: ClifValue,
    n: ClifValue,
    k: ClifValue,
    dtype: Type,
    esize: i64,
    fused: bool,
    /// Row strides of A, B and C in bytes.
    a_stride: ClifValue,
    b_stride: ClifValue,
    c_stride: ClifValue,
}

impl Mm {
    fn acc_scalar(&self) -> types::Type {
        if self.dtype == Type::I8 {
            types::I32
        } else {
            types::F32
        }
    }

    fn acc_vec(&self) -> types::Type {
        if self.dtype == Type::I8 {
            types::I32X4
        } else {
            types::F32X4
        }
    }

    /// `acc + a * b` in the accumulator type.
    fn madd(
        &self,
        b: &mut FunctionBuilder,
        a: ClifValue,
        x: ClifValue,
        acc: ClifValue,
    ) -> ClifValue {
        if self.dtype == Type::I8 {
            let prod = b.ins().imul(a, x);
            b.ins().iadd(acc, prod)
        } else if self.fused {
            b.ins().fma(a, x, acc)
        } else {
            let prod = b.ins().fmul(a, x);
            b.ins().fadd(acc, prod)
        }
    }

    /// Four consecutive B elements at `ptr + offset`, widened to the accumulator lanes.
    fn load_b4(&self, b: &mut FunctionBuilder, ptr: ClifValue, offset: i32) -> ClifValue {
        let flags = user_mem_flags();
        match self.dtype {
            Type::F32 => b.ins().load(types::F32X4, flags, ptr, offset),
            Type::BF16 => {
                let bits = b.ins().uload16x4(flags, ptr, offset);
                let bits = b.ins().ishl_imm_u(bits, 16);
                b.ins().bitcast(types::F32X4, bitcast_flags(), bits)
            }
            Type::F16 => {
                let bits = b.ins().uload16x4(flags, ptr, offset);
                f16x4_to_f32x4(b, bits)
            }
            Type::I8 => {
                let word = b.ins().load(types::I32, flags, ptr, offset);
                let v = b.ins().scalar_to_vector(types::I32X4, word);
                let v = b.ins().bitcast(types::I8X16, bitcast_flags(), v);
                let v = b.ins().swiden_low(v);
                b.ins().swiden_low(v)
            }
            other => unreachable!("mm element type {other}"),
        }
    }
}

/// Rows `[i0, i0 + rows * t)` of C for the largest `t` with `i0 + rows * t <= m`, `rows`
/// at a time. Returns the first row not done.
fn emit_mm_rows(
    b: &mut FunctionBuilder,
    mm: &Mm,
    i0: ClifValue,
    m: ClifValue,
    rows: i64,
) -> ClifValue {
    let hdr = b.create_block();
    let body = b.create_block();
    let exit = b.create_block();
    b.append_block_param(hdr, types::I64);
    b.append_block_param(exit, types::I64);
    b.ins().jump(hdr, &[BlockArg::Value(i0)]);

    b.switch_to_block(hdr);
    let i = b.block_params(hdr)[0];
    let last = b.ins().iadd_imm_s(i, rows);
    let fits = b.ins().icmp(IntCC::SignedLessThanOrEqual, last, m);
    b.ins().brif(fits, body, &[], exit, &[BlockArg::Value(i)]);

    b.switch_to_block(body);
    let zero = c64(b, 0);
    let j8 = emit_mm_cols(b, mm, i, rows, zero, 2);
    let j4 = emit_mm_cols(b, mm, i, rows, j8, 1);
    emit_mm_scalar(b, mm, i, last, j4);
    b.ins().jump(hdr, &[BlockArg::Value(last)]);

    b.switch_to_block(exit);
    b.block_params(exit)[0]
}

/// Tiles of `rows` x `vecs` vectors of C at row `i`, from column `j0` while a whole tile
/// fits. Returns the first column not done.
fn emit_mm_cols(
    b: &mut FunctionBuilder,
    mm: &Mm,
    i: ClifValue,
    rows: i64,
    j0: ClifValue,
    vecs: i64,
) -> ClifValue {
    let width = 4 * vecs;
    let hdr = b.create_block();
    let body = b.create_block();
    let exit = b.create_block();
    b.append_block_param(hdr, types::I64);
    b.append_block_param(exit, types::I64);
    b.ins().jump(hdr, &[BlockArg::Value(j0)]);

    b.switch_to_block(hdr);
    let j = b.block_params(hdr)[0];
    let end = b.ins().iadd_imm_s(j, width);
    let fits = b.ins().icmp(IntCC::SignedLessThanOrEqual, end, mm.n);
    b.ins().brif(fits, body, &[], exit, &[BlockArg::Value(j)]);

    b.switch_to_block(body);
    emit_mm_tile(b, mm, i, j, rows, vecs);
    b.ins().jump(hdr, &[BlockArg::Value(end)]);

    b.switch_to_block(exit);
    b.block_params(exit)[0]
}

/// `C[i..i+rows][j..j+4*vecs] += A[i..i+rows][..] * B[..][j..j+4*vecs]`, with the tile's
/// accumulators and the A and B pointers carried through the `k` loop.
fn emit_mm_tile(
    b: &mut FunctionBuilder,
    mm: &Mm,
    i: ClifValue,
    j: ClifValue,
    rows: i64,
    vecs: i64,
) {
    let flags = user_mem_flags();
    let acc_vec = mm.acc_vec();
    let c_row = b.ins().imul(i, mm.c_stride);
    let c_col = b.ins().imul_imm_s(j, 4);
    let c0 = b.ins().iadd(mm.pc, c_row);
    let c0 = b.ins().iadd(c0, c_col);
    let mut c_ptrs = Vec::new();
    let mut accs = Vec::new();
    for r in 0..rows {
        let c_r = if r == 0 {
            c0
        } else {
            let off = b.ins().imul_imm_s(mm.c_stride, r);
            b.ins().iadd(c0, off)
        };
        for v in 0..vecs {
            accs.push(b.ins().load(acc_vec, flags, c_r, (16 * v) as i32));
        }
        c_ptrs.push(c_r);
    }
    let a_row = b.ins().imul(i, mm.a_stride);
    let a0 = b.ins().iadd(mm.pa, a_row);
    let b_col = b.ins().imul_imm_s(j, mm.esize);
    let b0 = b.ins().iadd(mm.pb, b_col);

    // Loop state: kk, A pointer of the first row, B pointer, accumulators.
    let hdr = b.create_block();
    let body = b.create_block();
    let exit = b.create_block();
    for _ in 0..3 {
        b.append_block_param(hdr, types::I64);
    }
    for _ in &accs {
        b.append_block_param(hdr, acc_vec);
    }
    let zero = c64(b, 0);
    let mut init = vec![zero, a0, b0];
    init.extend(&accs);
    jump_with(b, hdr, &init);

    b.switch_to_block(hdr);
    let p = b.block_params(hdr).to_vec();
    let (kk, a_ptr, b_ptr, accs) = (p[0], p[1], p[2], &p[3..]);
    let more = b.ins().icmp(IntCC::SignedLessThan, kk, mm.k);
    b.ins().brif(more, body, &[], exit, &[]);

    b.switch_to_block(body);
    let bv: Vec<ClifValue> = (0..vecs)
        .map(|v| mm.load_b4(b, b_ptr, (4 * mm.esize * v) as i32))
        .collect();
    let mut next = Vec::with_capacity(accs.len());
    for r in 0..rows {
        let a_r = if r == 0 {
            a_ptr
        } else {
            let off = b.ins().imul_imm_s(mm.a_stride, r);
            b.ins().iadd(a_ptr, off)
        };
        let raw = b.ins().load(mm_elem_type(mm.dtype), flags, a_r, 0);
        let a = mm_widen(b, mm.dtype, raw);
        let a = b.ins().splat(acc_vec, a);
        for (v, x) in bv.iter().enumerate() {
            next.push(mm.madd(b, a, *x, accs[r as usize * vecs as usize + v]));
        }
    }
    let kk2 = b.ins().iadd_imm_s(kk, 1);
    let a2 = b.ins().iadd_imm_s(a_ptr, mm.esize);
    let b2 = b.ins().iadd(b_ptr, mm.b_stride);
    let mut state = vec![kk2, a2, b2];
    state.extend(next);
    jump_with(b, hdr, &state);

    b.switch_to_block(exit);
    for (r, c_r) in c_ptrs.iter().enumerate() {
        for v in 0..vecs {
            let acc = accs[r * vecs as usize + v as usize];
            b.ins().store(flags, acc, *c_r, (16 * v) as i32);
        }
    }
}

/// Rows `[i0, i1)`, columns `[j0, n)` of C one element at a time.
fn emit_mm_scalar(b: &mut FunctionBuilder, mm: &Mm, i0: ClifValue, i1: ClifValue, j0: ClifValue) {
    let flags = user_mem_flags();
    let acc_ty = mm.acc_scalar();
    let i_hdr = b.create_block();
    let j_hdr = b.create_block();
    let k_init = b.create_block();
    let k_hdr = b.create_block();
    let k_body = b.create_block();
    let k_done = b.create_block();
    let i_next = b.create_block();
    let exit = b.create_block();
    b.append_block_param(i_hdr, types::I64); // i
    b.append_block_param(j_hdr, types::I64); // i
    b.append_block_param(j_hdr, types::I64); // j
    for _ in 0..3 {
        b.append_block_param(k_hdr, types::I64); // i, j, kk
    }
    b.append_block_param(k_hdr, acc_ty); // acc
    b.ins().jump(i_hdr, &[BlockArg::Value(i0)]);

    b.switch_to_block(i_hdr);
    let i = b.block_params(i_hdr)[0];
    let more_i = b.ins().icmp(IntCC::SignedLessThan, i, i1);
    b.ins().brif(
        more_i,
        j_hdr,
        &[BlockArg::Value(i), BlockArg::Value(j0)],
        exit,
        &[],
    );

    b.switch_to_block(j_hdr);
    let (ji, j) = (b.block_params(j_hdr)[0], b.block_params(j_hdr)[1]);
    let more_j = b.ins().icmp(IntCC::SignedLessThan, j, mm.n);
    b.ins().brif(more_j, k_init, &[], i_next, &[]);

    b.switch_to_block(i_next);
    let i2 = b.ins().iadd_imm_s(ji, 1);
    b.ins().jump(i_hdr, &[BlockArg::Value(i2)]);

    b.switch_to_block(k_init);
    let c_ptr = elem_ptr(b, mm.pc, ji, mm.n, j, 4);
    let acc0 = b.ins().load(acc_ty, flags, c_ptr, 0);
    let zero = c64(b, 0);
    jump_with(b, k_hdr, &[ji, j, zero, acc0]);

    b.switch_to_block(k_hdr);
    let p = b.block_params(k_hdr).to_vec();
    let (ki, kj, kk, acc) = (p[0], p[1], p[2], p[3]);
    let more_k = b.ins().icmp(IntCC::SignedLessThan, kk, mm.k);
    b.ins().brif(more_k, k_body, &[], k_done, &[]);

    b.switch_to_block(k_body);
    let a_ptr = elem_ptr(b, mm.pa, ki, mm.k, kk, mm.esize);
    let b_ptr = elem_ptr(b, mm.pb, kk, mm.n, kj, mm.esize);
    let a_raw = b.ins().load(mm_elem_type(mm.dtype), flags, a_ptr, 0);
    let b_raw = b.ins().load(mm_elem_type(mm.dtype), flags, b_ptr, 0);
    let a = mm_widen(b, mm.dtype, a_raw);
    let x = mm_widen(b, mm.dtype, b_raw);
    let acc2 = mm.madd(b, a, x, acc);
    let kk2 = b.ins().iadd_imm_s(kk, 1);
    jump_with(b, k_hdr, &[ki, kj, kk2, acc2]);

    b.switch_to_block(k_done);
    let c_out = elem_ptr(b, mm.pc, ki, mm.n, kj, 4);
    b.ins().store(flags, acc, c_out, 0);
    let j2 = b.ins().iadd_imm_s(kj, 1);
    jump_with(b, j_hdr, &[ki, j2]);

    b.switch_to_block(exit);
}

/// Four binary16 values (zero-extended into I32X4 lanes) -> F32X4, lane by lane as
/// `f16_to_f32`. Exact; NaN payloads are preserved.
fn f16x4_to_f32x4(b: &mut FunctionBuilder, x: ClifValue) -> ClifValue {
    let k = |b: &mut FunctionBuilder, v: u32| {
        let s = c32(b, v);
        b.ins().splat(types::I32X4, s)
    };
    let k8000 = k(b, 0x8000);
    let sign = b.ins().band(x, k8000);
    let sign = b.ins().ishl_imm_u(sign, 16);
    let exp = b.ins().ushr_imm_u(x, 10);
    let k1f = k(b, 0x1f);
    let exp = b.ins().band(exp, k1f);
    let k3ff = k(b, 0x3ff);
    let mant = b.ins().band(x, k3ff);
    let mant13 = b.ins().ishl_imm_u(mant, 13);
    // Normal: rebias the exponent from 15 to 127.
    let k112 = k(b, 112);
    let exp32 = b.ins().iadd(exp, k112);
    let exp32 = b.ins().ishl_imm_u(exp32, 23);
    let normal = b.ins().bor(exp32, mant13);
    // Inf/NaN.
    let kinf = k(b, 0x7f80_0000);
    let infnan = b.ins().bor(mant13, kinf);
    // Zero/subnormal: mant * 2^-24, exact in f32 (mant < 2^10 converts exactly as signed).
    let mant_f = b.ins().fcvt_from_sint(types::F32X4, mant);
    let scale = b.ins().f32const(f32::from_bits(0x3380_0000)); // 2^-24
    let scale = b.ins().splat(types::F32X4, scale);
    let sub_f = b.ins().fmul(mant_f, scale);
    let sub = b.ins().bitcast(types::I32X4, bitcast_flags(), sub_f);
    let zero = k(b, 0);
    let k31 = k(b, 31);
    let is_sub = b.ins().icmp(IntCC::Equal, exp, zero);
    let is_max = b.ins().icmp(IntCC::Equal, exp, k31);
    let mag = b.ins().bitselect(is_max, infnan, normal);
    let mag = b.ins().bitselect(is_sub, sub, mag);
    let bits = b.ins().bor(mag, sign);
    b.ins().bitcast(types::F32X4, bitcast_flags(), bits)
}

/// Four f32 lanes -> binary16 bits in I32X4 lanes, lane by lane as `f32_to_f16` (rounding to
/// nearest-even; NaNs become the quiet NaN 0x7e00).
fn f32x4_to_f16x4(b: &mut FunctionBuilder, f: ClifValue) -> ClifValue {
    let k = |b: &mut FunctionBuilder, v: u32| {
        let s = c32(b, v);
        b.ins().splat(types::I32X4, s)
    };
    let x = b.ins().bitcast(types::I32X4, bitcast_flags(), f);
    let ksign = k(b, 0x8000_0000);
    let sign = b.ins().band(x, ksign);
    let a = b.ins().bxor(x, sign);
    // |f| >= 65536.0 (2^16): Inf, or NaN when above the f32 Inf pattern.
    let kbig = k(b, 0x4780_0000);
    let is_big = b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, a, kbig);
    let kinf32 = k(b, 0x7f80_0000);
    let is_nan = b.ins().icmp(IntCC::UnsignedGreaterThan, a, kinf32);
    let qnan = k(b, 0x7e00);
    let inf = k(b, 0x7c00);
    let big = b.ins().bitselect(is_nan, qnan, inf);
    // Result is subnormal or zero: let the FPU round by adding 0.5 (denorm magic).
    let ksub = k(b, 0x3880_0000);
    let is_sub = b.ins().icmp(IntCC::UnsignedLessThan, a, ksub);
    let af = b.ins().bitcast(types::F32X4, bitcast_flags(), a);
    let magic = b.ins().f32const(f32::from_bits(0x3f00_0000));
    let magic = b.ins().splat(types::F32X4, magic);
    let sum = b.ins().fadd(af, magic);
    let sum_bits = b.ins().bitcast(types::I32X4, bitcast_flags(), sum);
    let kmagic = k(b, 0x3f00_0000);
    let sub = b.ins().isub(sum_bits, kmagic);
    // Normal: rebias and round to nearest-even on the 13 dropped mantissa bits.
    let odd = b.ins().ushr_imm_u(a, 13);
    let k1 = k(b, 1);
    let odd = b.ins().band(odd, k1);
    let bias = k(b, (((15i32 - 127) << 23) + 0xfff) as u32);
    let t = b.ins().iadd(a, bias);
    let t = b.ins().iadd(t, odd);
    let normal = b.ins().ushr_imm_u(t, 13);
    let mag = b.ins().bitselect(is_sub, sub, normal);
    let mag = b.ins().bitselect(is_big, big, mag);
    let sign16 = b.ins().ushr_imm_u(sign, 16);
    b.ins().bor(mag, sign16)
}

/// Four f32 lanes -> bfloat16 bits in I32X4 lanes, lane by lane as `f32_to_bf16` (rounding
/// to nearest-even; NaNs are quieted).
fn f32x4_to_bf16x4(b: &mut FunctionBuilder, f: ClifValue) -> ClifValue {
    let k = |b: &mut FunctionBuilder, v: u32| {
        let s = c32(b, v);
        b.ins().splat(types::I32X4, s)
    };
    let x = b.ins().bitcast(types::I32X4, bitcast_flags(), f);
    let hi = b.ins().ushr_imm_u(x, 16);
    let k1 = k(b, 1);
    let lsb = b.ins().band(hi, k1);
    let k7fff = k(b, 0x7fff);
    let r = b.ins().iadd(x, k7fff);
    let r = b.ins().iadd(r, lsb);
    let rounded = b.ins().ushr_imm_u(r, 16);
    let k40 = k(b, 0x40);
    let quiet = b.ins().bor(hi, k40);
    let kabs = k(b, 0x7fff_ffff);
    let abs = b.ins().band(x, kabs);
    let kinf = k(b, 0x7f80_0000);
    let is_nan = b.ins().icmp(IntCC::UnsignedGreaterThan, abs, kinf);
    b.ins().bitselect(is_nan, quiet, rounded)
}

/// Fuel counter of a function: kept in a variable (a register) between checks, and in memory
/// at `addr` whenever code outside the function may read or change it (see `spill`/`reload`).
#[derive(Clone, Copy)]
struct FuelVar {
    var: Variable,
    addr: ClifValue,
}

impl FuelVar {
    /// Loads the counter into a new variable at function entry.
    fn load(builder: &mut FunctionBuilder, addr: ClifValue) -> Self {
        let var = builder.declare_var(types::I64);
        let fuel = Self { var, addr };
        fuel.reload(builder);
        fuel
    }

    /// Writes the counter back to memory, before a call or a return.
    fn spill(self, builder: &mut FunctionBuilder) {
        let v = builder.use_var(self.var);
        builder
            .ins()
            .store(MemFlagsData::trusted(), v, self.addr, 0);
    }

    /// Reads the counter from memory, after a call that may have used or reset it.
    fn reload(self, builder: &mut FunctionBuilder) {
        let v = builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), self.addr, 0);
        builder.def_var(self.var, v);
    }
}

/// Inline fuel check before a branch: decrements the counter (in a register) and, only when
/// it reaches zero, writes it back and calls `rt_fuel_exhausted`, which records why it ran out
/// (budget spent, or a failure) or refills it (a `par` worker); execution continues while the
/// reloaded counter is positive and unwinds otherwise. Leaves the builder in the block where
/// execution continues. The hook preserves every register (`PreserveAll`), so loop values are
/// not spilled around this cold call.
fn emit_fuel_check<M: ClifModule>(
    builder: &mut FunctionBuilder,
    module: &mut M,
    fuel: FuelVar,
    exhausted: FuncId,
    trap_block: ClifBlock,
) {
    let left = builder.use_var(fuel.var);
    let left = builder.ins().iadd_imm_s(left, -1);
    builder.def_var(fuel.var, left);
    let out = builder
        .ins()
        .icmp_imm_s(IntCC::SignedLessThanOrEqual, left, 0);
    let slow = builder.create_block();
    let cont = builder.create_block();
    builder.set_cold_block(slow);
    builder.ins().brif(out, slow, &[], cont, &[]);

    builder.switch_to_block(slow);
    fuel.spill(builder);
    let callee = module.declare_func_in_func(exhausted, builder.func);
    builder.ins().call(callee, &[]);
    fuel.reload(builder);
    let refilled = builder.use_var(fuel.var);
    let stop = builder
        .ins()
        .icmp_imm_s(IntCC::SignedLessThanOrEqual, refilled, 0);
    builder.ins().brif(stop, trap_block, &[], cont, &[]);

    builder.switch_to_block(cont);
}

/// The condition of a loop dispatch block (`achainsaw_ir::checks::Dispatch`): whether every
/// range lies in the sandbox and the loop's fuel could be charged, in which case it is. The
/// charge comes off the counter in its register; when that would empty it, the counter less
/// the charge goes to memory for `rt_draw_fuel`, which draws on the shared budget (a `par`
/// worker) to make it positive, and otherwise the counter keeps its value and nothing is
/// charged. The hook preserves every register, so values live across the loop are not
/// spilled around it.
fn emit_dispatch<M: ClifModule>(
    builder: &mut FunctionBuilder,
    module: &mut M,
    values: &Values,
    dispatch: &achainsaw_ir::checks::Dispatch,
    guard: Option<Guard>,
    fuel: Option<(FuelVar, FuncId)>,
) -> ClifValue {
    let mut ok = builder.ins().iconst(types::I8, 1);
    if guard.is_some() {
        for r in &dispatch.ranges {
            let g = if r.writes { writes(guard) } else { guard }.expect("a guard");
            let base = c64(builder, g.base);
            let len = c64(builder, g.len);
            let (lo, _) = scalar(values, &r.lo);
            let (span, _) = scalar(values, &r.span);
            let off = builder.ins().isub(lo, base);
            let room = builder.ins().isub(len, span);
            let small = builder
                .ins()
                .icmp(IntCC::UnsignedLessThanOrEqual, span, len);
            let inside = builder
                .ins()
                .icmp(IntCC::UnsignedLessThanOrEqual, off, room);
            let fits = builder.ins().band(small, inside);
            let empty = builder.ins().icmp_imm_u(IntCC::Equal, span, 0);
            let this = builder.ins().bor(fits, empty);
            ok = builder.ins().band(ok, this);
        }
    }
    let Some((fuel, draw_fuel)) = fuel else {
        return ok;
    };
    let (units, _) = scalar(values, &dispatch.units);
    let charge = builder.create_block();
    let commit = builder.create_block();
    let slow = builder.create_block();
    let done = builder.create_block();
    builder.append_block_param(done, types::I8);
    builder.set_cold_block(slow);
    let no = builder.ins().iconst(types::I8, 0);
    builder
        .ins()
        .brif(ok, charge, &[], done, &[BlockArg::Value(no)]);

    builder.switch_to_block(charge);
    let counter = builder.use_var(fuel.var);
    let left = builder.ins().isub(counter, units);
    let covers = builder.ins().icmp_imm_s(IntCC::SignedGreaterThan, left, 0);
    builder.ins().brif(covers, commit, &[], slow, &[]);

    builder.switch_to_block(commit);
    builder.def_var(fuel.var, left);
    let yes = builder.ins().iconst(types::I8, 1);
    builder.ins().jump(done, &[BlockArg::Value(yes)]);

    builder.switch_to_block(slow);
    builder
        .ins()
        .store(MemFlagsData::trusted(), left, fuel.addr, 0);
    let callee = module.declare_func_in_func(draw_fuel, builder.func);
    builder.ins().call(callee, &[]);
    let drawn = builder
        .ins()
        .load(types::I64, MemFlagsData::trusted(), fuel.addr, 0);
    let charged = builder.ins().icmp_imm_s(IntCC::SignedGreaterThan, drawn, 0);
    let after = builder.ins().select(charged, drawn, counter);
    builder.def_var(fuel.var, after);
    builder.ins().jump(done, &[BlockArg::Value(charged)]);

    builder.switch_to_block(done);
    builder.block_params(done)[0]
}

/// Packs a scalar into the u64 slot layout of scalar trampolines (`lower_trampoline`).
fn pack_u64(builder: &mut FunctionBuilder, v: ClifValue, ty: Type) -> ClifValue {
    match ty {
        Type::I32 | Type::I16 | Type::I8 => builder.ins().uextend(types::I64, v),
        Type::F64 => builder.ins().bitcast(types::I64, bitcast_flags(), v),
        Type::F32 => {
            let bits = builder.ins().bitcast(types::I32, bitcast_flags(), v);
            builder.ins().uextend(types::I64, bits)
        }
        _ => v,
    }
}

/// `par n, f(args)` as a counted loop calling `f(i, args)` in order (AOT code, which has
/// no runtime to run it in parallel; any order is a valid execution of `par`).
fn emit_serial_par(
    builder: &mut FunctionBuilder,
    callee: FuncRef,
    n: ClifValue,
    args: &[ClifValue],
) {
    let header = builder.create_block();
    builder.append_block_param(header, types::I64);
    let body = builder.create_block();
    let done = builder.create_block();
    let zero = builder.ins().iconst(types::I64, 0);
    builder.ins().jump(header, &[BlockArg::Value(zero)]);

    builder.switch_to_block(header);
    let i = builder.block_params(header)[0];
    let more = builder.ins().icmp(IntCC::SignedLessThan, i, n);
    builder.ins().brif(more, body, &[], done, &[]);

    builder.switch_to_block(body);
    let mut call_args = vec![i];
    call_args.extend_from_slice(args);
    builder.ins().call(callee, &call_args);
    let next = builder.ins().iadd_imm_s(i, 1);
    builder.ins().jump(header, &[BlockArg::Value(next)]);

    builder.switch_to_block(done);
}

/// `emit_serial_par` through a function address: `fp(i, args)` for `i` in `0..n`.
fn emit_serial_par_indirect(
    builder: &mut FunctionBuilder,
    sig: cranelift_codegen::ir::SigRef,
    fp: ClifValue,
    n: ClifValue,
    args: &[ClifValue],
) {
    let header = builder.create_block();
    builder.append_block_param(header, types::I64);
    let body = builder.create_block();
    let done = builder.create_block();
    let zero = builder.ins().iconst(types::I64, 0);
    builder.ins().jump(header, &[BlockArg::Value(zero)]);

    builder.switch_to_block(header);
    let i = builder.block_params(header)[0];
    let more = builder.ins().icmp(IntCC::SignedLessThan, i, n);
    builder.ins().brif(more, body, &[], done, &[]);

    builder.switch_to_block(body);
    let mut call_args = vec![i];
    call_args.extend_from_slice(args);
    builder.ins().call_indirect(sig, fp, &call_args);
    let next = builder.ins().iadd_imm_s(i, 1);
    builder.ins().jump(header, &[BlockArg::Value(next)]);

    builder.switch_to_block(done);
}

pub struct LowerConfig {
    /// Inline fuel check at every branch: the address of the engine's i64 fuel counter
    /// (decremented in place) and `rt_fuel_exhausted() -> i32`, called when it reaches zero.
    pub fuel_check: Option<(i64, FuncId)>,
    /// `rt_consume_fuel(units: i64) -> i32`, charged up front by bulk ops (`mm`).
    pub fuel_consume_func_id: Option<FuncId>,
    /// `rt_draw_fuel()` (`PreserveAll`), the slow path of a loop dispatch's fuel charge.
    pub fuel_draw_func_id: Option<FuncId>,
    /// Loops that pay for their checks on entry (`achainsaw_ir::checks`).
    pub loop_checks: achainsaw_ir::checks::LoopChecks,
    pub rt_malloc_id: FuncId,
    pub rt_free_id: FuncId,
    /// Bounds-check memory accesses and cap stack depth (JIT only; see `JitEngine::enable_sandbox`).
    pub sandbox: Option<SandboxConfig>,
    /// Runtime support for `par` (JIT only); without it, `par` runs serially.
    pub par: Option<ParConfig>,
    /// Float min/max compare and select instead of propagating NaN and ordering signed
    /// zeros (see `CodegenOptions::fast_math`).
    pub fast_math: bool,
    /// Where each `data` of the module lives (`define_data`, or the sandbox's arena).
    pub data: HashMap<String, DataPlace>,
    /// The module's function handle table, when it uses `fnref` or `call_indirect`.
    pub handles: Option<HandleConfig>,
}

/// A module's handle table (`define_handle_table`) as the lowering uses it.
#[derive(Debug, Clone)]
pub struct HandleConfig {
    pub table: DataId,
    pub entries: achainsaw_ir::indirect::HandleTable,
    /// `rt_bad_indirect_call(handle)`, which records the failure (JIT); without it a bad
    /// call traps (AOT objects).
    pub bad_call_id: Option<FuncId>,
}

#[derive(Debug, Clone)]
pub struct ParConfig {
    /// `rt_par_for(tramp, args, slots, n) -> i32`.
    pub par_for_id: FuncId,
    /// Scalar trampoline of each function `par` can run (see `declare_trampoline`).
    pub trampolines: HashMap<String, FuncId>,
    /// `rt_fuel_counter() -> ptr`, called on entry to find this thread's fuel counter (null:
    /// use the engine's). Set for modules that use `par`, whose workers count fuel apart.
    pub fuel_counter_id: Option<FuncId>,
}

#[derive(Debug, Clone, Copy)]
pub struct SandboxConfig {
    pub arena_base: i64,
    pub arena_len: i64,
    /// Bytes at the start of the arena holding the modules' `data`, which only reads may
    /// touch.
    pub readonly_len: i64,
    /// `rt_sandbox_fault(addr: i64, size: i64)`.
    pub fault_id: FuncId,
    /// `rt_stack_check() -> i32`, called on function entry.
    pub stack_check_id: FuncId,
    /// `rt_sandbox_check_mm(pc, pa, pb, m, n, k, esize) -> i32`.
    pub mm_check_id: FuncId,
}

/// Returns the function's CFG and the set of natural loop headers whose immediate dominator
/// lies inside a different natural loop (one whose body does not contain the header).
///
/// Cranelift's e-graph elaborator sets each loop's LICM hoist target to `idom(header)`. When
/// one loop's header exits directly into a second loop's header — as produced by masked loop
/// splitting (`__ts1_guard -> loop`) or sequential loops (`quads -> singles` in `gemv_f32`) —
/// `idom(second_header)` is inside the first loop, so `vconst`s (hoisted one loop level up)
/// and invariants derived from the first header get hoisted out of the second loop directly
/// into the first loop's header. Routing non-backedge entries of such headers through a
/// dedicated preheader block moves `idom(header)` outside the preceding loop without altering
/// semantics or fuel accounting.
fn headers_needing_preheader(func: &Function) -> (Cfg, HashSet<usize>) {
    let cfg = Cfg::build(func);
    if cfg.retreating.is_empty() {
        return (cfg, HashSet::new());
    }
    let mut loop_bodies: Vec<(usize, HashSet<usize>)> = Vec::new();
    for h in 0..func.blocks.len() {
        if !cfg.reachable[h] {
            continue;
        }
        let tails: Vec<usize> = cfg.preds[h]
            .iter()
            .copied()
            .filter(|&t| cfg.reachable[t] && cfg.dominates(h, t))
            .collect();
        if tails.is_empty() {
            continue;
        }
        let mut body = HashSet::from([h]);
        let mut stack = tails;
        while let Some(b) = stack.pop() {
            if body.insert(b) {
                stack.extend(cfg.preds[b].iter().copied().filter(|&p| cfg.reachable[p]));
            }
        }
        loop_bodies.push((h, body));
    }
    let mut need = HashSet::new();
    for &(h, _) in &loop_bodies {
        let idom = cfg.idom[h];
        if idom != UNDEF
            && loop_bodies.iter().any(|&(other_h, ref body)| {
                other_h != h && body.contains(&idom) && !body.contains(&h)
            })
        {
            need.insert(h);
        }
    }
    (cfg, need)
}

pub fn lower_function<M: ClifModule>(
    module: &mut M,
    ctx: &mut cranelift_codegen::Context,
    builder_context: &mut FunctionBuilderContext,
    func: &Function,
    func_ids: &HashMap<String, FuncId>,
    func_returns: &HashMap<String, Vec<Type>>,
    config: &LowerConfig,
) -> Result<()> {
    ctx.func
        .signature
        .clear(module.target_config().default_call_conv);
    for (_, p_ty) in &func.params {
        push_abi_params(&mut ctx.func.signature.params, *p_ty);
    }
    for r_ty in &func.rets {
        push_abi_params(&mut ctx.func.signature.returns, *r_ty);
    }

    let mut builder = FunctionBuilder::new(&mut ctx.func, builder_context);

    // Create a synthetic entry block so entry never has loop back-edges
    let synth_entry = builder.create_block();
    builder.append_block_params_for_function_params(synth_entry);

    // Create blocks for each AIR block, plus dedicated preheaders for sequential loop headers
    // whose immediate dominator sits inside a preceding loop.
    let (cfg, need_preheader) = headers_needing_preheader(func);
    let mut block_index: HashMap<&str, usize> = HashMap::with_capacity(func.blocks.len());
    let mut clif_blocks = HashMap::with_capacity(func.blocks.len());
    let mut preheaders: HashMap<usize, ClifBlock> = HashMap::with_capacity(need_preheader.len());
    let mut preheader_order: Vec<(usize, ClifBlock)> = Vec::with_capacity(need_preheader.len());
    for (bi, block) in func.blocks.iter().enumerate() {
        block_index.insert(block.label.as_str(), bi);
        let clif_block = builder.create_block();
        clif_blocks.insert(block.label.clone(), clif_block);

        for (_, p_ty) in &block.params {
            for _ in 0..part_count(*p_ty) {
                builder.append_block_param(clif_block, to_clif_type(*p_ty));
            }
        }

        if need_preheader.contains(&bi) {
            let ph = builder.create_block();
            for (_, p_ty) in &block.params {
                for _ in 0..part_count(*p_ty) {
                    builder.append_block_param(ph, to_clif_type(*p_ty));
                }
            }
            preheaders.insert(bi, ph);
            preheader_order.push((bi, ph));
        }
    }
    let resolve_target = |from_idx: usize, target: &str| -> ClifBlock {
        if let Some(&to_idx) = block_index.get(target) {
            if let Some(&ph) = preheaders.get(&to_idx) {
                if !cfg.dominates(to_idx, from_idx) {
                    return ph;
                }
            }
        }
        *clif_blocks.get(target).unwrap()
    };

    // Returns zeroes once a runtime check fails; `call_typed` then reports the status.
    let fuel_trap_block =
        (config.fuel_check.is_some() || config.sandbox.is_some()).then(|| builder.create_block());

    let guard = config.sandbox.map(|sb| {
        let fault = builder.create_block();
        builder.append_block_param(fault, types::I64); // addr
        builder.append_block_param(fault, types::I64); // size
        Guard {
            base: sb.arena_base,
            len: sb.arena_len,
            readonly: sb.readonly_len,
            fault,
        }
    });

    // Values map: SSA register name -> (Cranelift parts, Type)
    let mut values: Values = HashMap::new();
    // The `vcompress` control tables this function defined, by lane size.
    let mut compress_tables: HashMap<usize, DataId> = HashMap::new();

    // Loops that pay for their checks on entry.
    let loop_checks = config.loop_checks.function(&func.name);
    let free = |label: &str| loop_checks.is_some_and(|c| c.free.contains(label));

    // Map function parameters in synthetic entry
    builder.switch_to_block(synth_entry);
    let entry_params = builder.block_params(synth_entry).to_vec();
    let mut next_param = 0;
    for (p_name, p_ty) in &func.params {
        let n = part_count(*p_ty);
        values.insert(
            p_name.clone(),
            (entry_params[next_param..next_param + n].to_vec(), *p_ty),
        );
        next_param += n;
    }

    // Fuel counter decremented at branches: this thread's (`par` workers count their own)
    // or the engine's.
    let has_branches = func
        .blocks
        .iter()
        .any(|b| !matches!(b.terminator, Terminator::Ret { .. }));
    let fuel_counter = match (config.fuel_check, &config.par) {
        (
            Some((counter, _)),
            Some(ParConfig {
                fuel_counter_id: Some(id),
                ..
            }),
        ) if has_branches => {
            let callee = module.declare_func_in_func(*id, builder.func);
            let call_inst = builder.ins().call(callee, &[]);
            let active = builder.inst_results(call_inst)[0];
            let engine = c64(&mut builder, counter);
            let none = builder.ins().icmp_imm_u(IntCC::Equal, active, 0);
            Some(builder.ins().select(none, engine, active))
        }
        _ => None,
    };

    let fuel = match config.fuel_check {
        Some((counter, _)) if has_branches => {
            let addr = fuel_counter.unwrap_or_else(|| c64(&mut builder, counter));
            Some(FuelVar::load(&mut builder, addr))
        }
        _ => None,
    };

    // Jump from synthetic entry to function's first block
    let first_block_label = &func.blocks[0].label;
    let first_block = *clif_blocks.get(first_block_label).unwrap();
    // `stack` buffers: one frame slot, or in the sandbox (whose checks admit only the
    // arena) one arena allocation, freed on return.
    let (stack_offsets, stack_bytes) = func.stack_layout();
    let mut stack_base: Option<ClifValue> = None;
    let mut stack_slot = None;
    if let (Some(sb), Some(trap_block)) = (config.sandbox, fuel_trap_block) {
        let callee = module.declare_func_in_func(sb.stack_check_id, builder.func);
        let call_inst = builder.ins().call(callee, &[]);
        let overflow = builder.inst_results(call_inst)[0];
        if stack_bytes > 0 {
            let alloc = builder.create_block();
            builder.ins().brif(overflow, trap_block, &[], alloc, &[]);
            builder.switch_to_block(alloc);
            if let Some(f) = fuel {
                f.spill(&mut builder);
            }
            let callee = module.declare_func_in_func(config.rt_malloc_id, builder.func);
            let size = c64(&mut builder, stack_bytes as i64);
            let call_inst = builder.ins().call(callee, &[size]);
            let base = builder.inst_results(call_inst)[0];
            if let Some(f) = fuel {
                f.reload(&mut builder);
            }
            stack_base = Some(base);
            builder.ins().brif(base, first_block, &[], trap_block, &[]);
        } else {
            builder
                .ins()
                .brif(overflow, trap_block, &[], first_block, &[]);
        }
    } else {
        if stack_bytes > 0 {
            stack_slot = Some(builder.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                stack_bytes,
                4,
            )));
        }
        builder.ins().jump(first_block, &[]);
    }
    let mut next_stack = stack_offsets.into_iter();

    // Translate each AIR block
    for (bi, block) in func.blocks.iter().enumerate() {
        let clif_block = *clif_blocks.get(&block.label).unwrap();
        builder.switch_to_block(clif_block);

        // Bind block parameters to SSA registers
        let block_vals = builder.block_params(clif_block).to_vec();
        let mut next_val = 0;
        for (bp_name, bp_ty) in &block.params {
            let n = part_count(*bp_ty);
            values.insert(
                bp_name.clone(),
                (block_vals[next_val..next_val + n].to_vec(), *bp_ty),
            );
            next_val += n;
        }

        // Translate instructions
        let outer_guard = guard;
        for (k, inst) in block.instructions.iter().enumerate() {
            // Accesses a loop dispatch checked as a range.
            let guard = match loop_checks {
                Some(c) if c.covered.contains(&(block.label.clone(), k)) => None,
                _ => outer_guard,
            };
            // Calls (AIR, runtime hooks, `mm` and `par` charging fuel) see the counter in
            // memory and may change it.
            let calls_out = matches!(
                inst,
                Instruction::Call { .. }
                    | Instruction::CallIndirect { .. }
                    | Instruction::Alloc { .. }
                    | Instruction::Free { .. }
                    | Instruction::MatMul { .. }
                    | Instruction::Par { .. }
                    | Instruction::ParIndirect { .. }
            );
            if let (true, Some(f)) = (calls_out, fuel) {
                f.spill(&mut builder);
            }
            match inst {
                Instruction::AssignConst { dst, val, ty, .. } => {
                    let clif_ty = to_clif_type(*ty);
                    let v = match val {
                        Constant::Int(n) => builder.ins().iconst(clif_ty, *n),
                        Constant::Float(f) => match ty {
                            Type::F32 => builder.ins().f32const(*f as f32),
                            Type::F64 => builder.ins().f64const(*f),
                            _ => unreachable!(),
                        },
                    };
                    values.insert(dst.clone(), (vec![v], *ty));
                }
                Instruction::Binary {
                    op, dst, lhs, rhs, ..
                } => {
                    let (lhs_val, lhs_ty) = scalar(&values, lhs);
                    let (rhs_val, rhs_ty) = scalar(&values, rhs);

                    let (res_val, res_ty) = match lhs_ty {
                        Type::F32 | Type::F64 => match op {
                            BinaryOp::Add => (builder.ins().fadd(lhs_val, rhs_val), lhs_ty),
                            BinaryOp::Sub => (builder.ins().fsub(lhs_val, rhs_val), lhs_ty),
                            BinaryOp::Mul => (builder.ins().fmul(lhs_val, rhs_val), lhs_ty),
                            BinaryOp::Div => (builder.ins().fdiv(lhs_val, rhs_val), lhs_ty),
                            BinaryOp::Eq => {
                                let cmp = builder.ins().fcmp(FloatCC::Equal, lhs_val, rhs_val);
                                let ext = builder.ins().uextend(types::I32, cmp);
                                (ext, Type::I32)
                            }
                            BinaryOp::Ne => {
                                let cmp = builder.ins().fcmp(FloatCC::NotEqual, lhs_val, rhs_val);
                                let ext = builder.ins().uextend(types::I32, cmp);
                                (ext, Type::I32)
                            }
                            BinaryOp::Lt => {
                                let cmp = builder.ins().fcmp(FloatCC::LessThan, lhs_val, rhs_val);
                                let ext = builder.ins().uextend(types::I32, cmp);
                                (ext, Type::I32)
                            }
                            BinaryOp::Gt => {
                                let cmp =
                                    builder.ins().fcmp(FloatCC::GreaterThan, lhs_val, rhs_val);
                                let ext = builder.ins().uextend(types::I32, cmp);
                                (ext, Type::I32)
                            }
                            BinaryOp::Le => {
                                let cmp =
                                    builder
                                        .ins()
                                        .fcmp(FloatCC::LessThanOrEqual, lhs_val, rhs_val);
                                let ext = builder.ins().uextend(types::I32, cmp);
                                (ext, Type::I32)
                            }
                            BinaryOp::Ge => {
                                let cmp = builder.ins().fcmp(
                                    FloatCC::GreaterThanOrEqual,
                                    lhs_val,
                                    rhs_val,
                                );
                                let ext = builder.ins().uextend(types::I32, cmp);
                                (ext, Type::I32)
                            }
                            BinaryOp::Min => (
                                float_minmax(
                                    &mut builder,
                                    false,
                                    config.fast_math,
                                    lhs_val,
                                    rhs_val,
                                ),
                                lhs_ty,
                            ),
                            BinaryOp::Max => (
                                float_minmax(
                                    &mut builder,
                                    true,
                                    config.fast_math,
                                    lhs_val,
                                    rhs_val,
                                ),
                                lhs_ty,
                            ),
                            BinaryOp::Copysign => {
                                (builder.ins().fcopysign(lhs_val, rhs_val), lhs_ty)
                            }
                            _ => return Err(anyhow!("Unsupported float op {:?}", op)),
                        },
                        _ => {
                            let default_res_ty = if lhs_ty == Type::Ptr || rhs_ty == Type::Ptr {
                                Type::Ptr
                            } else {
                                lhs_ty
                            };
                            let clif_ty = to_clif_type(lhs_ty);

                            match op {
                                BinaryOp::Add => {
                                    (builder.ins().iadd(lhs_val, rhs_val), default_res_ty)
                                }
                                BinaryOp::Sub => {
                                    (builder.ins().isub(lhs_val, rhs_val), default_res_ty)
                                }
                                BinaryOp::Mul => (builder.ins().imul(lhs_val, rhs_val), lhs_ty),
                                BinaryOp::Div | BinaryOp::Rem => {
                                    // Safe division and remainder: guard against division by zero and INT_MIN / -1
                                    let is_zero =
                                        builder.ins().icmp_imm_s(IntCC::Equal, rhs_val, 0);
                                    let is_neg_one =
                                        builder.ins().icmp_imm_s(IntCC::Equal, rhs_val, -1);
                                    let min_val = match lhs_ty {
                                        Type::I8 => -128i64,
                                        Type::I16 => -32768i64,
                                        Type::I32 => i32::MIN as i64,
                                        Type::I64 | Type::Ptr => i64::MIN,
                                        _ => 0i64,
                                    };
                                    let is_min =
                                        builder.ins().icmp_imm_s(IntCC::Equal, lhs_val, min_val);
                                    let is_ovf = builder.ins().band(is_neg_one, is_min);
                                    let is_bad = builder.ins().bor(is_zero, is_ovf);

                                    let safe_block = builder.create_block();
                                    let bad_block = builder.create_block();
                                    let merge_block = builder.create_block();
                                    builder.append_block_param(merge_block, clif_ty);

                                    builder.ins().brif(is_bad, bad_block, &[], safe_block, &[]);

                                    builder.switch_to_block(safe_block);
                                    let op_res = match op {
                                        BinaryOp::Div => builder.ins().sdiv(lhs_val, rhs_val),
                                        BinaryOp::Rem => builder.ins().srem(lhs_val, rhs_val),
                                        _ => unreachable!(),
                                    };
                                    builder.ins().jump(merge_block, &[BlockArg::Value(op_res)]);

                                    builder.switch_to_block(bad_block);
                                    let zero_res = builder.ins().iconst(clif_ty, 0);
                                    builder
                                        .ins()
                                        .jump(merge_block, &[BlockArg::Value(zero_res)]);

                                    builder.switch_to_block(merge_block);
                                    let res = builder.block_params(merge_block)[0];
                                    (res, lhs_ty)
                                }
                                BinaryOp::And => (builder.ins().band(lhs_val, rhs_val), lhs_ty),
                                BinaryOp::Or => (builder.ins().bor(lhs_val, rhs_val), lhs_ty),
                                BinaryOp::Xor => (builder.ins().bxor(lhs_val, rhs_val), lhs_ty),
                                BinaryOp::Shl => (builder.ins().ishl(lhs_val, rhs_val), lhs_ty),
                                BinaryOp::Shr => (builder.ins().sshr(lhs_val, rhs_val), lhs_ty),
                                BinaryOp::Eq => {
                                    let cmp = builder.ins().icmp(IntCC::Equal, lhs_val, rhs_val);
                                    let ext = builder.ins().uextend(types::I32, cmp);
                                    (ext, Type::I32)
                                }
                                BinaryOp::Ne => {
                                    let cmp = builder.ins().icmp(IntCC::NotEqual, lhs_val, rhs_val);
                                    let ext = builder.ins().uextend(types::I32, cmp);
                                    (ext, Type::I32)
                                }
                                BinaryOp::Lt => {
                                    let cmp =
                                        builder.ins().icmp(IntCC::SignedLessThan, lhs_val, rhs_val);
                                    let ext = builder.ins().uextend(types::I32, cmp);
                                    (ext, Type::I32)
                                }
                                BinaryOp::Gt => {
                                    let cmp = builder.ins().icmp(
                                        IntCC::SignedGreaterThan,
                                        lhs_val,
                                        rhs_val,
                                    );
                                    let ext = builder.ins().uextend(types::I32, cmp);
                                    (ext, Type::I32)
                                }
                                BinaryOp::Le => {
                                    let cmp = builder.ins().icmp(
                                        IntCC::SignedLessThanOrEqual,
                                        lhs_val,
                                        rhs_val,
                                    );
                                    let ext = builder.ins().uextend(types::I32, cmp);
                                    (ext, Type::I32)
                                }
                                BinaryOp::Ge => {
                                    let cmp = builder.ins().icmp(
                                        IntCC::SignedGreaterThanOrEqual,
                                        lhs_val,
                                        rhs_val,
                                    );
                                    let ext = builder.ins().uextend(types::I32, cmp);
                                    (ext, Type::I32)
                                }
                                BinaryOp::Min => (builder.ins().smin(lhs_val, rhs_val), lhs_ty),
                                BinaryOp::Max => (builder.ins().smax(lhs_val, rhs_val), lhs_ty),
                                BinaryOp::Umin => (builder.ins().umin(lhs_val, rhs_val), lhs_ty),
                                BinaryOp::Umax => (builder.ins().umax(lhs_val, rhs_val), lhs_ty),
                                // Rotation amounts are taken modulo the bit width.
                                BinaryOp::Rotl => (builder.ins().rotl(lhs_val, rhs_val), lhs_ty),
                                BinaryOp::Rotr => (builder.ins().rotr(lhs_val, rhs_val), lhs_ty),
                                BinaryOp::Copysign => {
                                    unreachable!("the validator allows copysign on floats only")
                                }
                                BinaryOp::Ushr => (builder.ins().ushr(lhs_val, rhs_val), lhs_ty),
                                BinaryOp::Ult => {
                                    let cmp = builder.ins().icmp(
                                        IntCC::UnsignedLessThan,
                                        lhs_val,
                                        rhs_val,
                                    );
                                    let ext = builder.ins().uextend(types::I32, cmp);
                                    (ext, Type::I32)
                                }
                                BinaryOp::Ugt => {
                                    let cmp = builder.ins().icmp(
                                        IntCC::UnsignedGreaterThan,
                                        lhs_val,
                                        rhs_val,
                                    );
                                    let ext = builder.ins().uextend(types::I32, cmp);
                                    (ext, Type::I32)
                                }
                                BinaryOp::Ule => {
                                    let cmp = builder.ins().icmp(
                                        IntCC::UnsignedLessThanOrEqual,
                                        lhs_val,
                                        rhs_val,
                                    );
                                    let ext = builder.ins().uextend(types::I32, cmp);
                                    (ext, Type::I32)
                                }
                                BinaryOp::Uge => {
                                    let cmp = builder.ins().icmp(
                                        IntCC::UnsignedGreaterThanOrEqual,
                                        lhs_val,
                                        rhs_val,
                                    );
                                    let ext = builder.ins().uextend(types::I32, cmp);
                                    (ext, Type::I32)
                                }
                                BinaryOp::Udiv | BinaryOp::Urem => {
                                    let is_zero =
                                        builder.ins().icmp_imm_s(IntCC::Equal, rhs_val, 0);
                                    let safe_block = builder.create_block();
                                    let bad_block = builder.create_block();
                                    let merge_block = builder.create_block();
                                    builder.append_block_param(merge_block, clif_ty);

                                    builder.ins().brif(is_zero, bad_block, &[], safe_block, &[]);

                                    builder.switch_to_block(safe_block);
                                    let op_res = match op {
                                        BinaryOp::Udiv => builder.ins().udiv(lhs_val, rhs_val),
                                        BinaryOp::Urem => builder.ins().urem(lhs_val, rhs_val),
                                        _ => unreachable!(),
                                    };
                                    builder.ins().jump(merge_block, &[BlockArg::Value(op_res)]);

                                    builder.switch_to_block(bad_block);
                                    let zero_res = builder.ins().iconst(clif_ty, 0);
                                    builder
                                        .ins()
                                        .jump(merge_block, &[BlockArg::Value(zero_res)]);

                                    builder.switch_to_block(merge_block);
                                    let res = builder.block_params(merge_block)[0];
                                    (res, lhs_ty)
                                }
                            }
                        }
                    };
                    values.insert(dst.clone(), (vec![res_val], res_ty));
                }
                Instruction::Load {
                    dst,
                    ptr,
                    index,
                    ty,
                    ..
                } => {
                    let ptr_val = mem_addr(&mut builder, &values, ptr, index.as_ref(), *ty);
                    emit_bounds_check_const(&mut builder, guard, ptr_val, access_bytes(*ty));
                    let mut loaded = Vec::with_capacity(part_count(*ty));
                    if ty.is_vector() {
                        for k in 0..part_count(*ty) {
                            let offset = (k * 16) as i32;
                            loaded.push(builder.ins().load(
                                VEC_PART,
                                user_mem_flags(),
                                ptr_val,
                                offset,
                            ));
                        }
                    } else {
                        loaded.push(builder.ins().load(
                            to_clif_type(*ty),
                            MemFlagsData::trusted(),
                            ptr_val,
                            0,
                        ));
                    }
                    values.insert(dst.clone(), (loaded, *ty));
                }
                Instruction::AtomicRmw {
                    op,
                    dst,
                    ptr,
                    index,
                    val,
                    ..
                } => {
                    let (v, ty) = scalar(&values, val);
                    let addr = mem_addr(&mut builder, &values, ptr, index.as_ref(), ty);
                    emit_atomic_checks(&mut builder, writes(guard), addr, ty.byte_size());
                    let op = match op {
                        AtomicOp::Add => AtomicRmwOp::Add,
                        AtomicOp::Sub => AtomicRmwOp::Sub,
                        AtomicOp::And => AtomicRmwOp::And,
                        AtomicOp::Or => AtomicRmwOp::Or,
                        AtomicOp::Xor => AtomicRmwOp::Xor,
                        AtomicOp::Xchg => AtomicRmwOp::Xchg,
                        AtomicOp::Min => AtomicRmwOp::Smin,
                        AtomicOp::Max => AtomicRmwOp::Smax,
                        AtomicOp::Umin => AtomicRmwOp::Umin,
                        AtomicOp::Umax => AtomicRmwOp::Umax,
                    };
                    let old = builder.ins().atomic_rmw(
                        to_clif_type(ty),
                        MemFlagsData::trusted(),
                        op,
                        addr,
                        v,
                    );
                    values.insert(dst.clone(), (vec![old], ty));
                }
                Instruction::AtomicCas {
                    dst,
                    ptr,
                    index,
                    expected,
                    new,
                    ..
                } => {
                    let (e, ty) = scalar(&values, expected);
                    let (n, _) = scalar(&values, new);
                    let addr = mem_addr(&mut builder, &values, ptr, index.as_ref(), ty);
                    emit_atomic_checks(&mut builder, writes(guard), addr, ty.byte_size());
                    let old = builder
                        .ins()
                        .atomic_cas(MemFlagsData::trusted(), addr, e, n);
                    values.insert(dst.clone(), (vec![old], ty));
                }
                Instruction::AtomicLoad {
                    dst,
                    ptr,
                    index,
                    ty,
                    ..
                } => {
                    let addr = mem_addr(&mut builder, &values, ptr, index.as_ref(), *ty);
                    emit_atomic_checks(&mut builder, guard, addr, ty.byte_size());
                    let v =
                        builder
                            .ins()
                            .atomic_load(to_clif_type(*ty), MemFlagsData::trusted(), addr);
                    values.insert(dst.clone(), (vec![v], *ty));
                }
                Instruction::AtomicStore {
                    ptr, index, val, ..
                } => {
                    let (v, ty) = scalar(&values, val);
                    let addr = mem_addr(&mut builder, &values, ptr, index.as_ref(), ty);
                    emit_atomic_checks(&mut builder, writes(guard), addr, ty.byte_size());
                    builder.ins().atomic_store(MemFlagsData::trusted(), v, addr);
                }
                Instruction::Store {
                    ptr, index, val, ..
                } => {
                    let (val_parts, val_ty) = parts(&values, val);
                    let ptr_val = mem_addr(&mut builder, &values, ptr, index.as_ref(), val_ty);
                    let guard = writes(guard);
                    emit_bounds_check_const(&mut builder, guard, ptr_val, access_bytes(val_ty));
                    let flags = if val_ty.is_vector() {
                        user_mem_flags()
                    } else {
                        MemFlagsData::trusted()
                    };
                    for (k, part) in val_parts.iter().enumerate() {
                        builder.ins().store(flags, *part, ptr_val, (k * 16) as i32);
                    }
                }
                Instruction::Call {
                    dsts,
                    func: callee_name,
                    args,
                    ..
                } => {
                    let target_func_id = *func_ids
                        .get(callee_name)
                        .ok_or_else(|| anyhow!("Unknown function '{callee_name}' in call"))?;
                    let callee = module.declare_func_in_func(target_func_id, builder.func);
                    let arg_vals = flat_args(&values, args);
                    let call_inst = builder.ins().call(callee, &arg_vals);
                    // The results' parts in order: one per scalar, one per 128-bit part.
                    let results = builder.inst_results(call_inst).to_vec();
                    let mut at = 0;
                    for (d, ty) in dsts.iter().zip(&func_returns[callee_name]) {
                        let n = part_count(*ty);
                        values.insert(d.clone(), (results[at..at + n].to_vec(), *ty));
                        at += n;
                    }
                }
                Instruction::Splat { dst, src, ty, .. } => {
                    let (src_val, src_ty) = scalar(&values, src);
                    let splat = builder.ins().splat(lane_vec_type(src_ty), src_val);
                    let part = to_part(&mut builder, splat);
                    values.insert(dst.clone(), (vec![part; part_count(*ty)], *ty));
                }
                Instruction::ExtractLane {
                    dst, vec, lane, ty, ..
                } => {
                    let (vec_parts, _) = parts(&values, vec);
                    let lane_bytes = ty.byte_size() as u32;
                    let byte = lane * lane_bytes;
                    let part = vec_parts[(byte / 16) as usize];
                    let index = ((byte % 16) / lane_bytes) as u8;
                    let lanes = as_lanes(&mut builder, part, *ty);
                    let scalar_val = builder.ins().extractlane(lanes, index);
                    values.insert(dst.clone(), (vec![scalar_val], *ty));
                }
                Instruction::InsertLane {
                    dst,
                    vec,
                    val,
                    lane,
                    ty,
                    ..
                } => {
                    let (mut vec_parts, vec_ty) = parts(&values, vec);
                    let (x, _) = scalar(&values, val);
                    let lane_bytes = ty.byte_size() as u32;
                    let byte = lane * lane_bytes;
                    let k = (byte / 16) as usize;
                    let index = ((byte % 16) / lane_bytes) as u8;
                    let lanes = as_lanes(&mut builder, vec_parts[k], *ty);
                    let r = builder.ins().insertlane(lanes, x, index);
                    vec_parts[k] = to_part(&mut builder, r);
                    values.insert(dst.clone(), (vec_parts, vec_ty));
                }
                Instruction::VDup {
                    dst, vec, lane, ty, ..
                } => {
                    let (vec_parts, vec_ty) = parts(&values, vec);
                    let lane_bytes = ty.byte_size() as u32;
                    let byte = lane * lane_bytes;
                    let part = vec_parts[(byte / 16) as usize];
                    let index = ((byte % 16) / lane_bytes) as usize;
                    let r = shuffle_lanes(&mut builder, part, part, *ty, |_| index);
                    values.insert(dst.clone(), (vec![r; part_count(vec_ty)], vec_ty));
                }
                Instruction::VDot {
                    dst,
                    acc,
                    a,
                    b,
                    unsigned,
                    ..
                } => {
                    let (c_parts, vec_ty) = parts(&values, acc);
                    let (a_parts, _) = parts(&values, a);
                    let (b_parts, _) = parts(&values, b);
                    let kind = dot_kind(module.isa());
                    let out = (0..c_parts.len())
                        .map(|k| {
                            vdot_part(
                                &mut builder,
                                kind,
                                *unsigned,
                                c_parts[k],
                                a_parts[k],
                                b_parts[k],
                            )
                        })
                        .collect();
                    values.insert(dst.clone(), (out, vec_ty));
                }
                Instruction::VZip {
                    op,
                    dst,
                    lhs,
                    rhs,
                    lane,
                    ..
                } => {
                    let (l_parts, vec_ty) = parts(&values, lhs);
                    let (r_parts, _) = parts(&values, rhs);
                    let out = vzip_parts(&mut builder, *op, *lane, &l_parts, &r_parts);
                    values.insert(dst.clone(), (out, vec_ty));
                }
                Instruction::Alloc { dst, size, .. } => {
                    let (size_val, size_ty) = scalar(&values, size);
                    let size_i64 = if size_ty == Type::I64 || size_ty == Type::Ptr {
                        size_val
                    } else {
                        builder.ins().uextend(types::I64, size_val)
                    };
                    let callee = module.declare_func_in_func(config.rt_malloc_id, builder.func);
                    let call_inst = builder.ins().call(callee, &[size_i64]);
                    let ptr_val = builder.inst_results(call_inst)[0];
                    values.insert(dst.clone(), (vec![ptr_val], Type::Ptr));
                }
                Instruction::Free { ptr, .. } => {
                    let (ptr_val, _) = scalar(&values, ptr);
                    let callee = module.declare_func_in_func(config.rt_free_id, builder.func);
                    builder.ins().call(callee, &[ptr_val]);
                }
                Instruction::Stack { dst, .. } => {
                    let offset = next_stack.next().expect("a stack offset") as i64;
                    let p = match (stack_base, stack_slot) {
                        (Some(base), _) => builder.ins().iadd_imm_u(base, offset),
                        (None, Some(slot)) => {
                            builder.ins().stack_addr(types::I64, slot, offset as i32)
                        }
                        (None, None) => unreachable!("a function with stack has its buffers"),
                    };
                    values.insert(dst.clone(), (vec![p], Type::Ptr));
                }
                Instruction::FnRef {
                    dst, func: target, ..
                } => {
                    let h = config
                        .handles
                        .as_ref()
                        .and_then(|t| t.entries.handle(target))
                        .ok_or_else(|| anyhow!("fnref of '{target}' without its handle"))?;
                    let v = builder.ins().iconst(types::I64, h);
                    values.insert(dst.clone(), (vec![v], Type::I64));
                }
                Instruction::CallIndirect {
                    dsts,
                    handle,
                    args,
                    rets,
                    ..
                } => {
                    let hc = config
                        .handles
                        .as_ref()
                        .ok_or_else(|| anyhow!("call_indirect without a handle table"))?;
                    let (h, _) = scalar(&values, handle);
                    let arg_types: Vec<Type> = args.iter().map(|a| values[a].1).collect();
                    let want = hc.entries.signature_id(&arg_types, rets);
                    let merge = builder.create_block();
                    let mut ret_parts = Vec::new();
                    for &t in rets.iter() {
                        let clif = if t.is_vector() {
                            VEC_PART
                        } else {
                            to_clif_type(t)
                        };
                        for _ in 0..part_count(t) {
                            ret_parts.push(builder.append_block_param(merge, clif));
                        }
                    }
                    let (entry, bad) = emit_handle_check(&mut builder, module, hc, h, want);
                    let flags = MemFlagsData::trusted().with_readonly(true);
                    let fp = builder.ins().load(types::I64, flags, entry, 0);
                    let mut csig = module.make_signature();
                    for &t in &arg_types {
                        push_abi_params(&mut csig.params, t);
                    }
                    for &t in rets.iter() {
                        push_abi_params(&mut csig.returns, t);
                    }
                    let sigref = builder.import_signature(csig);
                    let arg_vals = flat_args(&values, args);
                    let inst = builder.ins().call_indirect(sigref, fp, &arg_vals);
                    let results: Vec<BlockArg> = builder
                        .inst_results(inst)
                        .iter()
                        .map(|&v| BlockArg::Value(v))
                        .collect();
                    builder.ins().jump(merge, &results);
                    builder.switch_to_block(bad);
                    match hc.bad_call_id {
                        Some(id) => {
                            let hook = module.declare_func_in_func(id, builder.func);
                            builder.ins().call(hook, &[h]);
                            let mut zeros = Vec::new();
                            for &t in rets.iter() {
                                zeros.extend(zero_parts(&mut builder, t));
                            }
                            let zeros: Vec<BlockArg> =
                                zeros.into_iter().map(BlockArg::Value).collect();
                            builder.ins().jump(merge, &zeros);
                        }
                        None => {
                            builder
                                .ins()
                                .trap(cranelift_codegen::ir::TrapCode::unwrap_user(1));
                        }
                    }
                    builder.switch_to_block(merge);
                    let mut at = 0;
                    for (d, &t) in dsts.iter().zip(rets.iter()) {
                        let k = part_count(t);
                        values.insert(d.clone(), (ret_parts[at..at + k].to_vec(), t));
                        at += k;
                    }
                }
                Instruction::ParIndirect {
                    count,
                    handle,
                    args,
                    ..
                } => {
                    let hc = config
                        .handles
                        .as_ref()
                        .ok_or_else(|| anyhow!("par through a handle without a handle table"))?;
                    let (n, _) = scalar(&values, count);
                    let (h, _) = scalar(&values, handle);
                    let arg_types: Vec<Type> = args.iter().map(|a| values[a].1).collect();
                    let want = hc.entries.par_signature_id(&arg_types);
                    let done = builder.create_block();
                    let (entry, bad) = emit_handle_check(&mut builder, module, hc, h, want);
                    let flags = MemFlagsData::trusted().with_readonly(true);
                    match &config.par {
                        // AOT: a serial loop of calls through the address.
                        None => {
                            let fp = builder.ins().load(types::I64, flags, entry, 0);
                            let mut csig = module.make_signature();
                            csig.params.push(AbiParam::new(types::I64));
                            for &t in &arg_types {
                                push_abi_params(&mut csig.params, t);
                            }
                            let sigref = builder.import_signature(csig);
                            let arg_vals = flat_args(&values, args);
                            emit_serial_par_indirect(&mut builder, sigref, fp, n, &arg_vals);
                        }
                        // JIT: the runtime runs the entry's trampoline, as for `par`.
                        Some(par) => {
                            let tramp = builder.ins().load(types::I64, flags, entry, 16);
                            let slots = 1 + args.len();
                            let buf = builder.create_sized_stack_slot(StackSlotData::new(
                                StackSlotKind::ExplicitSlot,
                                (slots * 8) as u32,
                                3,
                            ));
                            for (j, arg) in args.iter().enumerate() {
                                let (v, ty) = scalar(&values, arg);
                                let raw = pack_u64(&mut builder, v, ty);
                                builder.ins().stack_store(
                                    types::I64,
                                    raw,
                                    buf,
                                    ((j + 1) * 8) as i32,
                                );
                            }
                            let buf_addr = builder.ins().stack_addr(types::I64, buf, 0);
                            let slots = builder.ins().iconst(types::I64, slots as i64);
                            let callee = module.declare_func_in_func(par.par_for_id, builder.func);
                            let call_inst =
                                builder.ins().call(callee, &[tramp, buf_addr, slots, n]);
                            if let Some(trap) = fuel_trap_block {
                                let failed = builder.inst_results(call_inst)[0];
                                let cont = builder.create_block();
                                builder.ins().brif(failed, trap, &[], cont, &[]);
                                builder.switch_to_block(cont);
                            }
                        }
                    }
                    builder.ins().jump(done, &[]);
                    builder.switch_to_block(bad);
                    match hc.bad_call_id {
                        Some(id) => {
                            let hook = module.declare_func_in_func(id, builder.func);
                            builder.ins().call(hook, &[h]);
                            builder.ins().jump(done, &[]);
                        }
                        None => {
                            builder
                                .ins()
                                .trap(cranelift_codegen::ir::TrapCode::unwrap_user(1));
                        }
                    }
                    builder.switch_to_block(done);
                }
                Instruction::Addr { dst, name, .. } => {
                    let p = match config.data.get(name) {
                        Some(DataPlace::Fixed(addr)) => c64(&mut builder, *addr),
                        Some(DataPlace::Object(id)) => {
                            let gv = module.declare_data_in_func(*id, builder.func);
                            builder.ins().symbol_value(types::I64, gv)
                        }
                        None => return Err(anyhow!("[ERR_UNDEFINED_DATA] No data '{name}'")),
                    };
                    values.insert(dst.clone(), (vec![p], Type::Ptr));
                }
                Instruction::Select {
                    dst,
                    cond,
                    then_val,
                    else_val,
                    ..
                } => {
                    let (cond_val, _) = scalar(&values, cond);
                    let (then_parts, then_ty) = parts(&values, then_val);
                    let (else_parts, _) = parts(&values, else_val);
                    let cmp = builder.ins().icmp_imm_s(IntCC::NotEqual, cond_val, 0);
                    let res: Parts = then_parts
                        .iter()
                        .zip(&else_parts)
                        .map(|(t, e)| builder.ins().select(cmp, *t, *e))
                        .collect();
                    values.insert(dst.clone(), (res, then_ty));
                }
                Instruction::Unary { op, dst, src, .. } => {
                    let (src_val, src_ty) = scalar(&values, src);
                    let res = match op {
                        UnaryOp::Neg => {
                            if src_ty.is_float() {
                                builder.ins().fneg(src_val)
                            } else {
                                builder.ins().ineg(src_val)
                            }
                        }
                        UnaryOp::Abs => {
                            if src_ty.is_float() {
                                builder.ins().fabs(src_val)
                            } else {
                                let neg = builder.ins().ineg(src_val);
                                builder.ins().smax(src_val, neg)
                            }
                        }
                        UnaryOp::Sqrt => builder.ins().sqrt(src_val),
                        UnaryOp::Floor => builder.ins().floor(src_val),
                        UnaryOp::Ceil => builder.ins().ceil(src_val),
                        UnaryOp::Round => round_away(&mut builder, src_val),
                        UnaryOp::RoundEven => builder.ins().nearest(src_val),
                        UnaryOp::RoundZ => builder.ins().trunc(src_val),
                        UnaryOp::Popcnt => builder.ins().popcnt(src_val),
                        UnaryOp::Clz => builder.ins().clz(src_val),
                        UnaryOp::Ctz => builder.ins().ctz(src_val),
                        UnaryOp::Exp
                        | UnaryOp::Log
                        | UnaryOp::Tanh
                        | UnaryOp::Sin
                        | UnaryOp::Cos => {
                            unreachable!(
                                "{op:?} is expanded by achainsaw_ir::math before code generation"
                            )
                        }
                    };
                    values.insert(dst.clone(), (vec![res], src_ty));
                }
                Instruction::Fma { dst, a, b, c, .. } => {
                    let (x, ty) = scalar(&values, a);
                    let (y, _) = scalar(&values, b);
                    let (z, _) = scalar(&values, c);
                    let r = builder.ins().fma(x, y, z);
                    values.insert(dst.clone(), (vec![r], ty));
                }
                Instruction::Cast {
                    op, dst, src, ty, ..
                } if ty.is_vector() => {
                    // Only same-type bitcasts are valid for vectors: a no-op.
                    debug_assert_eq!(*op, CastOp::Bitcast);
                    let (src_parts, _) = parts(&values, src);
                    values.insert(dst.clone(), (src_parts, *ty));
                }
                Instruction::Cast {
                    op, dst, src, ty, ..
                } => {
                    let (src_val, src_ty) = scalar(&values, src);
                    let clif_target_ty = to_clif_type(*ty);
                    let res = match op {
                        CastOp::Fext if src_ty == Type::F16 => f16_to_f32(&mut builder, src_val),
                        CastOp::Fext if src_ty == Type::BF16 => bf16_to_f32(&mut builder, src_val),
                        CastOp::Ftrunc if *ty == Type::F16 => f32_to_f16(&mut builder, src_val),
                        CastOp::Ftrunc if *ty == Type::BF16 => f32_to_bf16(&mut builder, src_val),
                        // f16/bf16 <-> i16 bitcasts: both are carried as I16 already.
                        CastOp::Bitcast if to_clif_type(src_ty) == clif_target_ty => src_val,
                        CastOp::Itof => builder.ins().fcvt_from_sint(clif_target_ty, src_val),
                        CastOp::Uitof => {
                            let v = if matches!(src_ty, Type::I8 | Type::I16) {
                                builder.ins().uextend(types::I32, src_val)
                            } else {
                                src_val
                            };
                            builder.ins().fcvt_from_uint(clif_target_ty, v)
                        }
                        CastOp::Ftoui => builder.ins().fcvt_to_uint_sat(clif_target_ty, src_val),
                        CastOp::Ftoi => {
                            if *ty == Type::I8 || *ty == Type::I16 {
                                let i32_val = builder.ins().fcvt_to_sint_sat(types::I32, src_val);
                                builder.ins().ireduce(clif_target_ty, i32_val)
                            } else {
                                builder.ins().fcvt_to_sint_sat(clif_target_ty, src_val)
                            }
                        }
                        CastOp::Sext => builder.ins().sextend(clif_target_ty, src_val),
                        CastOp::Zext => builder.ins().uextend(clif_target_ty, src_val),
                        CastOp::Trunc => builder.ins().ireduce(clif_target_ty, src_val),
                        CastOp::Fext => builder.ins().fpromote(types::F64, src_val),
                        CastOp::Ftrunc => builder.ins().fdemote(types::F32, src_val),
                        CastOp::Bitcast => {
                            builder
                                .ins()
                                .bitcast(clif_target_ty, bitcast_flags(), src_val)
                        }
                    };
                    values.insert(dst.clone(), (vec![res], *ty));
                }
                Instruction::VectorReduce {
                    op, dst, src, ty, ..
                } => {
                    let (src_parts, _) = parts(&values, src);
                    let lanes_per_part = 16 / ty.byte_size();
                    let mut part_results = Vec::with_capacity(src_parts.len());
                    for part in src_parts {
                        let v = as_lanes(&mut builder, part, *ty);
                        let lanes: Vec<ClifValue> = (0..lanes_per_part)
                            .map(|i| builder.ins().extractlane(v, i as u8))
                            .collect();
                        part_results.push(reduce_tree(
                            &mut builder,
                            *op,
                            *ty,
                            config.fast_math,
                            &lanes,
                        ));
                    }
                    let res = reduce_tree(&mut builder, *op, *ty, config.fast_math, &part_results);
                    values.insert(dst.clone(), (vec![res], *ty));
                }
                Instruction::VBinary {
                    op,
                    dst,
                    lhs,
                    rhs,
                    lane,
                    ..
                } => {
                    let (l_parts, vec_ty) = parts(&values, lhs);
                    let (r_parts, _) = parts(&values, rhs);
                    let mut out = Vec::with_capacity(l_parts.len());
                    if *op == VBinOp::Tbl {
                        // The table is the first 16 bytes, for every part.
                        let native = native_swizzle(module.isa());
                        for r in r_parts {
                            out.push(vtbl_part(&mut builder, native, l_parts[0], r));
                        }
                    } else {
                        for (l, r) in l_parts.into_iter().zip(r_parts) {
                            out.push(vbinary_part(
                                &mut builder,
                                *op,
                                *lane,
                                config.fast_math,
                                l,
                                r,
                            ));
                        }
                    }
                    values.insert(dst.clone(), (out, vec_ty));
                }
                Instruction::VFma {
                    dst, a, b, c, lane, ..
                } => {
                    let (a_parts, vec_ty) = parts(&values, a);
                    let (b_parts, _) = parts(&values, b);
                    let (c_parts, _) = parts(&values, c);
                    let mut out = Vec::with_capacity(a_parts.len());
                    for k in 0..a_parts.len() {
                        let x = as_lanes(&mut builder, a_parts[k], *lane);
                        let y = as_lanes(&mut builder, b_parts[k], *lane);
                        let z = as_lanes(&mut builder, c_parts[k], *lane);
                        let res = builder.ins().fma(x, y, z);
                        out.push(to_part(&mut builder, res));
                    }
                    values.insert(dst.clone(), (out, vec_ty));
                }
                Instruction::VCmp {
                    op,
                    dst,
                    lhs,
                    rhs,
                    lane,
                    ..
                } => {
                    let (l_parts, vec_ty) = parts(&values, lhs);
                    let (r_parts, _) = parts(&values, rhs);
                    let mut out = Vec::with_capacity(l_parts.len());
                    for (l, r) in l_parts.into_iter().zip(r_parts) {
                        out.push(vcmp_part(&mut builder, *op, *lane, l, r));
                    }
                    values.insert(dst.clone(), (out, vec_ty));
                }
                Instruction::VSelect {
                    dst,
                    mask,
                    then_val,
                    else_val,
                    ..
                } => {
                    let (m_parts, vec_ty) = parts(&values, mask);
                    let (t_parts, _) = parts(&values, then_val);
                    let (e_parts, _) = parts(&values, else_val);
                    let mut out = Vec::with_capacity(m_parts.len());
                    for k in 0..m_parts.len() {
                        let m = as_lanes(&mut builder, m_parts[k], Type::I32);
                        let t = as_lanes(&mut builder, t_parts[k], Type::I32);
                        let e = as_lanes(&mut builder, e_parts[k], Type::I32);
                        let res = builder.ins().bitselect(m, t, e);
                        out.push(to_part(&mut builder, res));
                    }
                    values.insert(dst.clone(), (out, vec_ty));
                }
                Instruction::MaskedLoad {
                    dst,
                    ptr,
                    index,
                    count,
                    ty,
                    lane,
                    ..
                } => {
                    let ptr_val = mem_addr(&mut builder, &values, ptr, index.as_ref(), *lane);
                    let (count_val, _) = scalar(&values, count);
                    let parts =
                        emit_masked_load(&mut builder, guard, ptr_val, count_val, *ty, *lane);
                    values.insert(dst.clone(), (parts, *ty));
                }
                Instruction::VGather {
                    dst,
                    ptr,
                    idx,
                    count,
                    lane,
                    ..
                } => {
                    let (p, _) = scalar(&values, ptr);
                    let (idx_parts, vec_ty) = parts(&values, idx);
                    let n = count.as_ref().map(|c| scalar(&values, c).0);
                    let out = emit_gather(&mut builder, guard, p, &idx_parts, n, *lane);
                    values.insert(dst.clone(), (out, vec_ty));
                }
                Instruction::VCompress {
                    dst,
                    src,
                    mask,
                    lane,
                    ..
                } => {
                    let (src_parts, vec_ty) = parts(&values, src);
                    let (mask_parts, _) = parts(&values, mask);
                    let table = if native_swizzle(module.isa()) {
                        let size = lane.byte_size();
                        let id = match compress_tables.get(&size) {
                            Some(&id) => id,
                            None => {
                                let id = module.declare_anonymous_data(false, false)?;
                                let mut desc = DataDescription::new();
                                desc.define(compress_controls(size).into_boxed_slice());
                                desc.set_align(16);
                                module.define_data(id, &desc)?;
                                compress_tables.insert(size, id);
                                id
                            }
                        };
                        let gv = module.declare_data_in_func(id, builder.func);
                        Some(builder.ins().symbol_value(types::I64, gv))
                    } else {
                        None
                    };
                    let out = emit_compress(&mut builder, table, &src_parts, &mask_parts, *lane);
                    values.insert(dst.clone(), (out, vec_ty));
                }
                Instruction::VCount {
                    dst, mask, lane, ..
                } => {
                    let (mask_parts, _) = parts(&values, mask);
                    let n = emit_count(&mut builder, &mask_parts, *lane);
                    values.insert(dst.clone(), (vec![n], Type::I64));
                }
                Instruction::VScatter {
                    ptr,
                    idx,
                    val,
                    count,
                    lane,
                    ..
                } => {
                    let (p, _) = scalar(&values, ptr);
                    let (idx_parts, _) = parts(&values, idx);
                    let (val_parts, _) = parts(&values, val);
                    let n = count.as_ref().map(|c| scalar(&values, c).0);
                    let guard = writes(guard);
                    emit_scatter(&mut builder, guard, p, &idx_parts, &val_parts, n, *lane);
                }
                Instruction::MaskedStore {
                    ptr,
                    index,
                    val,
                    count,
                    lane,
                    ..
                } => {
                    let ptr_val = mem_addr(&mut builder, &values, ptr, index.as_ref(), *lane);
                    let (count_val, _) = scalar(&values, count);
                    let (val_parts, val_ty) = parts(&values, val);
                    emit_masked_store(
                        &mut builder,
                        writes(guard),
                        ptr_val,
                        &val_parts,
                        count_val,
                        val_ty,
                        *lane,
                    );
                }
                Instruction::MatMul {
                    pc,
                    pa,
                    pb,
                    m,
                    n,
                    k,
                    dtype,
                    ..
                } => {
                    let regs: Vec<ClifValue> = [pc, pa, pb, m, n, k]
                        .iter()
                        .map(|r| scalar(&values, r).0)
                        .collect();
                    let fuel = match (config.fuel_consume_func_id, fuel_trap_block) {
                        (Some(id), Some(trap)) => {
                            Some((module.declare_func_in_func(id, builder.func), trap))
                        }
                        _ => None,
                    };
                    let bounds = match (config.sandbox, fuel_trap_block) {
                        (Some(sb), Some(trap)) => Some((
                            module.declare_func_in_func(sb.mm_check_id, builder.func),
                            trap,
                        )),
                        _ => None,
                    };
                    let fused = native_fma(module.isa());
                    emit_matmul(&mut builder, &regs, *dtype, fused, bounds, fuel);
                }
                Instruction::Par {
                    count, func, args, ..
                } => {
                    let (n, _) = scalar(&values, count);
                    let Some(par) = &config.par else {
                        let target = *func_ids
                            .get(func)
                            .ok_or_else(|| anyhow!("Unknown function '{func}' in par"))?;
                        let callee = module.declare_func_in_func(target, builder.func);
                        let arg_vals = flat_args(&values, args);
                        emit_serial_par(&mut builder, callee, n, &arg_vals);
                        if let Some(f) = fuel {
                            f.reload(&mut builder);
                        }
                        continue;
                    };
                    // Arguments in trampoline layout; slot 0 is the index, set by the runtime.
                    let slots = 1 + args.len();
                    let buf = builder.create_sized_stack_slot(StackSlotData::new(
                        StackSlotKind::ExplicitSlot,
                        (slots * 8) as u32,
                        3,
                    ));
                    for (j, arg) in args.iter().enumerate() {
                        let (v, ty) = scalar(&values, arg);
                        let raw = pack_u64(&mut builder, v, ty);
                        builder
                            .ins()
                            .stack_store(types::I64, raw, buf, ((j + 1) * 8) as i32);
                    }
                    let buf_addr = builder.ins().stack_addr(types::I64, buf, 0);
                    let tramp_id = *par
                        .trampolines
                        .get(func)
                        .ok_or_else(|| anyhow!("par body '{func}' has no scalar trampoline"))?;
                    let tramp_ref = module.declare_func_in_func(tramp_id, builder.func);
                    let tramp = builder.ins().func_addr(types::I64, tramp_ref);
                    let slots = builder.ins().iconst(types::I64, slots as i64);
                    let callee = module.declare_func_in_func(par.par_for_id, builder.func);
                    let call_inst = builder.ins().call(callee, &[tramp, buf_addr, slots, n]);
                    if let Some(trap) = fuel_trap_block {
                        let failed = builder.inst_results(call_inst)[0];
                        let cont = builder.create_block();
                        builder.ins().brif(failed, trap, &[], cont, &[]);
                        builder.switch_to_block(cont);
                    }
                }
                Instruction::VUnary {
                    op, dst, src, lane, ..
                } => {
                    let (src_parts, vec_ty) = parts(&values, src);
                    let out = vunary_parts(&mut builder, *op, *lane, &src_parts);
                    values.insert(dst.clone(), (out, vec_ty));
                }
                Instruction::VNarrow {
                    dst, lo, hi, lane, ..
                } => {
                    let (lo_parts, vec_ty) = parts(&values, lo);
                    let (hi_parts, _) = parts(&values, hi);
                    let wide = vnarrow_source_lane(*lane);
                    // lo's lanes, then hi's, two narrowed parts packed into each result part.
                    let all: Vec<ClifValue> = lo_parts.into_iter().chain(hi_parts).collect();
                    let out = all
                        .chunks(2)
                        .map(|pair| {
                            let x = as_lanes(&mut builder, pair[0], wide);
                            let y = as_lanes(&mut builder, pair[1], wide);
                            let r = match *lane {
                                // f32 lanes to f16/bf16 bits in i32 lanes (all below 2^16,
                                // so the unsigned saturating narrow is exact).
                                Type::F16 | Type::BF16 => {
                                    let f = if *lane == Type::F16 {
                                        f32x4_to_f16x4
                                    } else {
                                        f32x4_to_bf16x4
                                    };
                                    let xb = f(&mut builder, x);
                                    let yb = f(&mut builder, y);
                                    builder.ins().unarrow(xb, yb)
                                }
                                // Each f64 pair to the low two f32 lanes (the rest zero).
                                Type::F32 => {
                                    let xd = builder.ins().fvdemote(x);
                                    let yd = builder.ins().fvdemote(y);
                                    let xd = to_part(&mut builder, xd);
                                    let yd = to_part(&mut builder, yd);
                                    let r = shuffle_lanes(&mut builder, xd, yd, Type::F32, |j| {
                                        (j / 2) * 4 + j % 2
                                    });
                                    as_lanes(&mut builder, r, Type::F32)
                                }
                                _ => builder.ins().snarrow(x, y),
                            };
                            to_part(&mut builder, r)
                        })
                        .collect();
                    values.insert(dst.clone(), (out, vec_ty));
                }
                Instruction::VShift {
                    op,
                    dst,
                    src,
                    amount,
                    lane,
                    ..
                } => {
                    let (src_parts, vec_ty) = parts(&values, src);
                    let (amount_parts, amount_ty) = parts(&values, amount);
                    // Shifts take the amount modulo the lane width, as AIR defines. Cranelift
                    // vector shifts take one amount, so per-lane amounts shift lane by lane.
                    let shift = |b: &mut FunctionBuilder, x: ClifValue, n: ClifValue| match op {
                        VShiftOp::Shl => b.ins().ishl(x, n),
                        VShiftOp::Shr => b.ins().sshr(x, n),
                        VShiftOp::Ushr => b.ins().ushr(x, n),
                    };
                    let out = src_parts
                        .into_iter()
                        .enumerate()
                        .map(|(k, p)| {
                            let mut x = as_lanes(&mut builder, p, *lane);
                            if !amount_ty.is_vector() {
                                let r = shift(&mut builder, x, amount_parts[0]);
                                return to_part(&mut builder, r);
                            }
                            let n = as_lanes(&mut builder, amount_parts[k], *lane);
                            for i in 0..(16 / lane.byte_size()) as u8 {
                                let xi = builder.ins().extractlane(x, i);
                                let ni = builder.ins().extractlane(n, i);
                                let r = shift(&mut builder, xi, ni);
                                x = builder.ins().insertlane(x, r, i);
                            }
                            to_part(&mut builder, x)
                        })
                        .collect();
                    values.insert(dst.clone(), (out, vec_ty));
                }
                Instruction::VLen { dst, lane, .. } => {
                    let lanes = VECTOR_PART_BITS / lane.bit_width().unwrap_or(32);
                    let v = builder.ins().iconst(types::I64, lanes as i64);
                    values.insert(dst.clone(), (vec![v], Type::I64));
                }
            }
            if let (true, Some(f)) = (calls_out, fuel) {
                f.reload(&mut builder);
            }
        }

        // Translate terminators
        match &block.terminator {
            Terminator::Jmp { target, args, .. } => {
                let target_block = resolve_target(bi, target);
                let arg_vals: Vec<BlockArg> = flat_args(&values, args)
                    .into_iter()
                    .map(BlockArg::Value)
                    .collect();

                if let (Some((_, exhausted)), Some(f), Some(trap_block), false) =
                    (config.fuel_check, fuel, fuel_trap_block, free(&block.label))
                {
                    emit_fuel_check(&mut builder, module, f, exhausted, trap_block);
                }
                builder.ins().jump(target_block, &arg_vals);
            }
            Terminator::Br {
                cond,
                then_block,
                then_args,
                else_block,
                else_args,
                ..
            } => {
                let dispatch = loop_checks.and_then(|c| c.dispatch.get(&block.label));
                let cond_val = match dispatch {
                    Some(d) => {
                        let fuel = fuel.zip(config.fuel_draw_func_id);
                        emit_dispatch(&mut builder, module, &values, d, outer_guard, fuel)
                    }
                    None => scalar(&values, cond).0,
                };
                let then_target = resolve_target(bi, then_block);
                let then_vals: Vec<BlockArg> = flat_args(&values, then_args)
                    .into_iter()
                    .map(BlockArg::Value)
                    .collect();
                let else_target = resolve_target(bi, else_block);
                let else_vals: Vec<BlockArg> = flat_args(&values, else_args)
                    .into_iter()
                    .map(BlockArg::Value)
                    .collect();

                if let (Some((_, exhausted)), Some(f), Some(trap_block), false) =
                    (config.fuel_check, fuel, fuel_trap_block, free(&block.label))
                {
                    emit_fuel_check(&mut builder, module, f, exhausted, trap_block);
                }
                builder
                    .ins()
                    .brif(cond_val, then_target, &then_vals, else_target, &else_vals);
            }
            Terminator::Switch {
                val,
                default,
                cases,
                ..
            } => {
                if let (Some((_, exhausted)), Some(f), Some(trap_block), false) =
                    (config.fuel_check, fuel, fuel_trap_block, free(&block.label))
                {
                    emit_fuel_check(&mut builder, module, f, exhausted, trap_block);
                }
                // One block per edge, which passes its arguments; `Switch` picks jump tables
                // or compare trees for the case values (unsigned keys of the value's width).
                let (v, ty) = scalar(&values, val);
                let bits = ty.int_bits().unwrap_or(64);
                let mask = if bits >= 64 {
                    u64::MAX
                } else {
                    (1u64 << bits) - 1
                };
                let edges: Vec<(cranelift_codegen::ir::Block, &String, &Vec<String>)> = block
                    .terminator
                    .edges()
                    .into_iter()
                    .map(|(t, a)| (builder.create_block(), t, a))
                    .collect();
                let mut sw = Switch::new();
                for (c, (b, _, _)) in cases.iter().zip(&edges[1..]) {
                    sw.set_entry((c.value as u64 & mask) as u128, *b);
                }
                sw.emit(&mut builder, v, edges[0].0);
                debug_assert_eq!(edges[0].1, default);
                for (b, target, args) in edges {
                    builder.switch_to_block(b);
                    let target_block = resolve_target(bi, target);
                    let arg_vals: Vec<BlockArg> = flat_args(&values, args)
                        .into_iter()
                        .map(BlockArg::Value)
                        .collect();
                    builder.ins().jump(target_block, &arg_vals);
                }
            }
            Terminator::Ret { vals, .. } => {
                if let Some(f) = fuel {
                    f.spill(&mut builder);
                }
                if let Some(base) = stack_base {
                    let callee = module.declare_func_in_func(config.rt_free_id, builder.func);
                    builder.ins().call(callee, &[base]);
                }
                let ret_parts = flat_args(&values, vals);
                builder.ins().return_(&ret_parts);
            }
        }
    }

    for (h, ph) in preheader_order {
        builder.switch_to_block(ph);
        let args: Vec<BlockArg> = builder
            .block_params(ph)
            .iter()
            .copied()
            .map(BlockArg::Value)
            .collect();
        let target_block = *clif_blocks.get(&func.blocks[h].label).unwrap();
        builder.ins().jump(target_block, &args);
    }

    if let (Some(g), Some(sb), Some(trap_block)) = (guard, config.sandbox, fuel_trap_block) {
        builder.switch_to_block(g.fault);
        let fault_args = builder.block_params(g.fault).to_vec();
        let callee = module.declare_func_in_func(sb.fault_id, builder.func);
        builder.ins().call(callee, &fault_args);
        builder.ins().jump(trap_block, &[]);
    }

    if let Some(trap_block) = fuel_trap_block {
        builder.switch_to_block(trap_block);
        let mut zeros = Vec::new();
        for &r_ty in &func.rets {
            zeros.extend(zero_parts(&mut builder, r_ty));
        }
        builder.ins().return_(&zeros);
    }

    builder.seal_all_blocks();
    builder.finalize(module.target_config());
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RtValue {
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
    Ptr(usize),
}

impl RtValue {
    pub fn to_u64(&self, expected: Type) -> Result<u64> {
        match (*self, expected) {
            (RtValue::I8(n), Type::I8) => Ok((n as u8) as u64),
            (RtValue::I16(n), Type::I16) => Ok((n as u16) as u64),
            (RtValue::I32(n), Type::I32) => Ok((n as u32) as u64),
            (RtValue::I64(n), Type::I64) => Ok(n as u64),
            (RtValue::Ptr(p), Type::Ptr) => Ok(p as u64),
            (RtValue::F32(f), Type::F32) => Ok(f.to_bits() as u64),
            (RtValue::F64(f), Type::F64) => Ok(f.to_bits()),
            // Allow loose integer conversions if within range
            (RtValue::I64(n), Type::I32) if (i32::MIN as i64..=i32::MAX as i64).contains(&n) => {
                Ok((n as i32 as u32) as u64)
            }
            (RtValue::I64(n), Type::I16) if (i16::MIN as i64..=i16::MAX as i64).contains(&n) => {
                Ok((n as i16 as u16) as u64)
            }
            (RtValue::I64(n), Type::I8) if (i8::MIN as i64..=i8::MAX as i64).contains(&n) => {
                Ok((n as i8 as u8) as u64)
            }
            (RtValue::I64(n), Type::Ptr) => Ok(n as u64),
            (RtValue::I32(n), Type::I64) => Ok(n as i64 as u64),
            (RtValue::I32(n), Type::Ptr) => Ok(n as usize as u64),
            (RtValue::Ptr(p), Type::I64) => Ok(p as u64),
            (other, exp) => Err(anyhow!(
                "Type mismatch: argument {:?} cannot be passed to parameter of type {:?}",
                other,
                exp
            )),
        }
    }

    pub fn from_u64(raw: u64, ty: Type) -> Self {
        match ty {
            Type::I8 => RtValue::I8(raw as u8 as i8),
            Type::I16 => RtValue::I16(raw as u16 as i16),
            Type::I32 => RtValue::I32(raw as u32 as i32),
            Type::I64 => RtValue::I64(raw as i64),
            Type::Ptr => RtValue::Ptr(raw as usize),
            Type::F32 => RtValue::F32(f32::from_bits(raw as u32)),
            Type::F64 => RtValue::F64(f64::from_bits(raw)),
            Type::V128 | Type::V256 | Type::V512 | Type::Vx | Type::F16 | Type::BF16 => {
                panic!("{ty} cannot be decoded from scalar u64")
            }
        }
    }
}

/// `void tramp(u64 *args, u64 *ret)`.
fn trampoline_signature<M: ClifModule>(module: &M) -> cranelift_codegen::ir::Signature {
    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(types::I64)); // args_ptr
    sig.params.push(AbiParam::new(types::I64)); // ret_ptr
    sig
}

/// Declares the scalar host-call trampoline of `func_name` (defined by `lower_trampoline`).
pub fn declare_trampoline<M: ClifModule>(module: &mut M, func_name: &str) -> Result<FuncId> {
    let sig = trampoline_signature(module);
    Ok(module.declare_function(
        &format!("__achainsaw_trampoline_{func_name}"),
        cranelift_module::Linkage::Export,
        &sig,
    )?)
}

pub fn lower_trampoline<M: ClifModule>(
    module: &mut M,
    ctx: &mut cranelift_codegen::Context,
    builder_context: &mut FunctionBuilderContext,
    func_name: &str,
    target_func_id: FuncId,
    param_types: &[Type],
    ret_type: Option<Type>,
) -> Result<FuncId> {
    let tramp_id = declare_trampoline(module, func_name)?;
    ctx.func.signature = trampoline_signature(module);
    let mut builder = FunctionBuilder::new(&mut ctx.func, builder_context);
    let entry = builder.create_block();
    builder.append_block_params_for_function_params(entry);
    builder.switch_to_block(entry);

    let args_ptr = builder.block_params(entry)[0];
    let ret_ptr = builder.block_params(entry)[1];

    let mut arg_vals = Vec::with_capacity(param_types.len());
    for (i, &ty) in param_types.iter().enumerate() {
        let offset = (i * 8) as i32;
        let raw_val = builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), args_ptr, offset);
        let arg_val = match ty {
            Type::I64 | Type::Ptr => raw_val,
            Type::I32 => builder.ins().ireduce(types::I32, raw_val),
            Type::I16 => builder.ins().ireduce(types::I16, raw_val),
            Type::I8 => builder.ins().ireduce(types::I8, raw_val),
            Type::F64 => builder.ins().bitcast(types::F64, bitcast_flags(), raw_val),
            Type::F32 => {
                let r32 = builder.ins().ireduce(types::I32, raw_val);
                builder.ins().bitcast(types::F32, bitcast_flags(), r32)
            }
            Type::V128 | Type::V256 | Type::V512 | Type::Vx | Type::F16 | Type::BF16 => {
                return Err(anyhow!("Cannot pass {ty} directly in scalar trampoline"))
            }
        };
        arg_vals.push(arg_val);
    }

    let callee = module.declare_func_in_func(target_func_id, builder.func);
    let call_inst = builder.ins().call(callee, &arg_vals);

    if let Some(r_ty) = ret_type {
        let res = builder.inst_results(call_inst)[0];
        let res_i64 = match r_ty {
            Type::I64 | Type::Ptr => res,
            Type::I32 | Type::I16 | Type::I8 => builder.ins().uextend(types::I64, res),
            Type::F64 => builder.ins().bitcast(types::I64, bitcast_flags(), res),
            Type::F32 => {
                let b = builder.ins().bitcast(types::I32, bitcast_flags(), res);
                builder.ins().uextend(types::I64, b)
            }
            Type::V128 | Type::V256 | Type::V512 | Type::Vx | Type::F16 | Type::BF16 => {
                return Err(anyhow!(
                    "Cannot return {r_ty} directly in scalar trampoline"
                ))
            }
        };
        builder
            .ins()
            .store(MemFlagsData::trusted(), res_i64, ret_ptr, 0);
    }

    builder.ins().return_(&[]);
    builder.seal_all_blocks();
    builder.finalize(module.target_config());

    module.define_function(tramp_id, ctx)?;
    module.clear_context(ctx);

    Ok(tramp_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use achainsaw_ir::{parse_and_validate, prepare_for_codegen};
    use cranelift_codegen::ir::Opcode;
    use cranelift_codegen::settings::{self, Configurable};
    use cranelift_module::{default_libcall_names, Linkage};
    use cranelift_object::{ObjectBuilder, ObjectModule};

    fn preheader_labels(src: &str, prepare: bool) -> Vec<String> {
        let m = parse_and_validate(src).expect("valid AIR");
        let m = if prepare {
            prepare_for_codegen(&m)
        } else {
            std::borrow::Cow::Borrowed(&m)
        };
        let f = &m.functions[0];
        let (_, need) = headers_needing_preheader(f);
        let mut labels: Vec<String> = need
            .into_iter()
            .map(|i| f.blocks[i].label.clone())
            .collect();
        labels.sort();
        labels
    }

    #[test]
    fn preheaders_inserted_only_for_sequential_loop_headers() {
        // Sequential loops (`loop_a` exits directly to `loop_b`): `loop_b` needs a preheader.
        let seq = r#"
fn seq(n:i64)->i64
  b0:
    jmp loop_a(0:i64)
  loop_a(i:i64):
    c1 = lt i, n
    br c1, body_a, loop_b(i)
  body_a:
    i2 = add i, 4:i64
    jmp loop_a(i2)
  loop_b(j:i64):
    c2 = lt j, n
    br c2, body_b, done(j)
  body_b:
    j2 = add j, 1:i64
    jmp loop_b(j2)
  done(r:i64):
    ret r
"#;
        assert_eq!(preheader_labels(seq, false), vec!["loop_b"]);

        // Single loop entered from entry block: no preheader needed.
        let single = r#"
fn single(n:i64)->i64
  b0:
    jmp lp(0:i64)
  lp(i:i64):
    c = lt i, n
    br c, body, done(i)
  body:
    i2 = add i, 1:i64
    jmp lp(i2)
  done(r:i64):
    ret r
"#;
        assert!(preheader_labels(single, false).is_empty());

        // Nested loop (`outer` contains `inner`): `inner` does not get a preheader.
        let nested = r#"
fn nested(n:i64)->i64
  b0:
    jmp outer(0:i64)
  outer(i:i64):
    co = lt i, n
    br co, inner(0:i64), done(i)
  inner(j:i64):
    ci = lt j, n
    br ci, inner_body, outer_next
  inner_body:
    j2 = add j, 1:i64
    jmp inner(j2)
  outer_next:
    i2 = add i, 1:i64
    jmp outer(i2)
  done(r:i64):
    ret r
"#;
        assert!(preheader_labels(nested, false).is_empty());

        // Split masked loop: `prepare_for_codegen` puts `__ts1_guard` in front of `loop`,
        // so `loop` gets a preheader outside the fast guard loop.
        let masked = r#"
fn masked(a:ptr, out:ptr, n:i64)
  b0:
    w = vl f32
    jmp loop(0:i64)
  loop(i:i64):
    more = lt i, n
    br more, body, done
  body:
    rest = sub n, i
    off = mul i, 4:i64
    pa = add a, off
    po = add out, off
    v = ldm pa:vx, rest:f32
    e = vexp v:f32
    stm po, e, rest:f32
    i2 = add i, w
    jmp loop(i2)
  done:
    ret
"#;
        assert_eq!(preheader_labels(masked, true), vec!["loop"]);

        // Two sequential inner loops inside an outer loop: only `inner_b` needs a preheader
        // (sitting inside `outer` and outside `inner_a`).
        let seq_inner = r#"
fn seq_inner(n:i64)->i64
  b0:
    jmp outer(0:i64)
  outer(o:i64):
    co = lt o, n
    br co, inner_a(0:i64), done(o)
  inner_a(a:i64):
    ca = lt a, n
    br ca, body_a, inner_b(a)
  body_a:
    a2 = add a, 1:i64
    jmp inner_a(a2)
  inner_b(b:i64):
    cb = lt b, n
    br cb, body_b, outer_next
  body_b:
    b2 = add b, 1:i64
    jmp inner_b(b2)
  outer_next:
    o2 = add o, 1:i64
    jmp outer(o2)
  done(r:i64):
    ret r
"#;
        assert_eq!(preheader_labels(seq_inner, false), vec!["inner_b"]);

        // Sequential loop entered via `switch` from `loop_a`: `loop_b` still gets a preheader.
        let via_switch = r#"
fn via_switch(n:i64)->i64
  b0:
    jmp loop_a(0:i64)
  loop_a(i:i64):
    switch i, loop_b(i), 0: body_a
  body_a:
    i2 = add i, 1:i64
    jmp loop_a(i2)
  loop_b(j:i64):
    c = lt j, n
    br c, body_b, done(j)
  body_b:
    j2 = add j, 1:i64
    jmp loop_b(j2)
  done(r:i64):
    ret r
"#;
        assert_eq!(preheader_labels(via_switch, false), vec!["loop_b"]);

        // Loop `loop_b` also reachable directly from `b0`: `idom(loop_b) == b0` (outside
        // `loop_a`), so no preheader is needed.
        let extra_entry = r#"
fn extra_entry(flag:i64, n:i64)->i64
  b0:
    c0 = gt flag, 0:i64
    br c0, loop_a(0:i64), loop_b(0:i64)
  loop_a(i:i64):
    c1 = lt i, n
    br c1, body_a, loop_b(i)
  body_a:
    i2 = add i, 1:i64
    jmp loop_a(i2)
  loop_b(j:i64):
    c2 = lt j, n
    br c2, body_b, done(j)
  body_b:
    j2 = add j, 1:i64
    jmp loop_b(j2)
  done(r:i64):
    ret r
"#;
        assert!(preheader_labels(extra_entry, false).is_empty());

        // Irreducible cycle (`a` and `b` both entered from `b0`): neither dominates the other,
        // so neither is a natural loop header and nothing panics or triggers.
        let irreducible = r#"
fn irreducible(flag:i64, n:i64)->i64
  b0:
    c0 = gt flag, 0:i64
    br c0, a(0:i64), b(0:i64)
  a(x:i64):
    ca = lt x, n
    x2 = add x, 1:i64
    br ca, b(x2), done(x)
  b(y:i64):
    cb = lt y, n
    y2 = add y, 1:i64
    br cb, a(y2), done(y)
  done(r:i64):
    ret r
"#;
        assert!(preheader_labels(irreducible, false).is_empty());

        // Unreachable predecessor into `loop_b` is harmless.
        let with_dead = r#"
fn with_dead(n:i64)->i64
  b0:
    jmp loop_a(0:i64)
  loop_a(i:i64):
    c1 = lt i, n
    br c1, body_a, loop_b(i)
  body_a:
    i2 = add i, 1:i64
    jmp loop_a(i2)
  dead:
    jmp loop_b(0:i64)
  loop_b(j:i64):
    c2 = lt j, n
    br c2, body_b, done(j)
  body_b:
    j2 = add j, 1:i64
    jmp loop_b(j2)
  done(r:i64):
    ret r
"#;
        assert_eq!(preheader_labels(with_dead, false), vec!["loop_b"]);
    }

    #[test]
    fn sequential_loops_with_v256_param_and_fuel_run_correctly() {
        // Sequential loops forwarding a multi-part `v256` parameter through a Cranelift
        // preheader under fuel metering and sandbox checks.
        let src = r#"
fn sum_v256(n:i64)->f32
  b0:
    one = cst 1.0:f32
    vone = splat one:v256
    zero = cst 0.0:f32
    vzero = splat zero:v256
    jmp loop_a(0:i64, vzero)
  loop_a(i:i64, acc_a:v256):
    i2 = add i, 2:i64
    c1 = le i2, n
    br c1, body_a, loop_b(i, acc_a)
  body_a:
    a1 = vadd acc_a, vone:f32
    a2 = vadd a1, vone:f32
    jmp loop_a(i2, a2)
  loop_b(j:i64, acc_b:v256):
    c2 = lt j, n
    br c2, body_b, done(acc_b)
  body_b:
    b1 = vadd acc_b, vone:f32
    j2 = add j, 1:i64
    jmp loop_b(j2, b1)
  done(final_v:v256):
    s = vsum final_v:f32
    ret s
"#;
        let m = parse_and_validate(src).expect("valid AIR");
        assert_eq!(preheader_labels(src, false), vec!["loop_b"]);

        let mut jit = crate::jit::JitEngine::for_backend(Some("cranelift")).expect("cranelift JIT");
        jit.set_fuel(Some(10_000));
        jit.enable_sandbox(1024 * 1024).expect("sandbox");
        jit.compile_module(&m).expect("compile");
        // 7 iterations * 8 f32 lanes in v256 = 56.0
        let res = unsafe { jit.call_typed("sum_v256", &[RtValue::I64(7)]) }.expect("run");
        assert_eq!(res, Some(RtValue::F32(56.0)));
        assert!(crate::jit::get_remaining_fuel().unwrap() < 10_000);
    }

    #[test]
    fn split_masked_vexp_loop_does_not_hoist_vconst_into_fast_header() {
        let src = r#"
fn swiglu(gate:ptr, up:ptr, out:ptr, n:i64)
  b0:
    w = vl f32
    one = cst 1.0:f32
    v_one = splat one:vx
    zf = cst 0.0:f32
    v_zero = splat zf:vx
    jmp loop(0:i64)
  loop(i:i64):
    more = lt i, n
    br more, body, done
  body:
    rest = sub n, i
    off = mul i, 4:i64
    pg = add gate, off
    pu = add up, off
    po = add out, off
    g = ldm pg:vx, rest:f32
    u = ldm pu:vx, rest:f32
    ng = vsub v_zero, g:f32
    e = vexp ng:f32
    den = vadd e, v_one:f32
    gu = vmul g, u:f32
    y = vdiv gu, den:f32
    stm po, y, rest:f32
    i2 = add i, w
    jmp loop(i2)
  done:
    ret
"#;
        let parsed = parse_and_validate(src).expect("valid AIR");
        let prepared = prepare_for_codegen(&parsed);

        let mut flags = settings::builder();
        flags.set("opt_level", "speed").unwrap();
        let (isa_builder, _) = crate::cpu::target_isa_builder(None, None, None).unwrap();
        let isa = isa_builder.finish(settings::Flags::new(flags)).unwrap();
        let mut module = ObjectModule::new(
            ObjectBuilder::new(isa.clone(), "preheader_test", default_libcall_names()).unwrap(),
        );

        let mut alloc_sig = module.make_signature();
        alloc_sig.params.push(AbiParam::new(types::I64));
        alloc_sig.returns.push(AbiParam::new(types::I64));
        let rt_malloc_id = module
            .declare_function("malloc", Linkage::Import, &alloc_sig)
            .unwrap();
        let mut free_sig = module.make_signature();
        free_sig.params.push(AbiParam::new(types::I64));
        let rt_free_id = module
            .declare_function("free", Linkage::Import, &free_sig)
            .unwrap();

        let func = &prepared.functions[0];
        let mut sig = module.make_signature();
        for (_, t) in &func.params {
            push_abi_params(&mut sig.params, *t);
        }
        let func_id = module
            .declare_function(&func.name, Linkage::Export, &sig)
            .unwrap();
        let func_ids = HashMap::from([(func.name.clone(), func_id)]);
        let func_returns = HashMap::from([(func.name.clone(), func.rets.clone())]);
        let config = LowerConfig {
            fuel_check: None,
            fuel_consume_func_id: None,
            fuel_draw_func_id: None,
            loop_checks: Default::default(),
            rt_malloc_id,
            rt_free_id,
            sandbox: None,
            par: None,
            fast_math: false,
            data: HashMap::new(),
            handles: None,
        };

        let mut ctx = module.make_context();
        let mut bctx = FunctionBuilderContext::new();
        lower_function(
            &mut module,
            &mut ctx,
            &mut bctx,
            func,
            &func_ids,
            &func_returns,
            &config,
        )
        .unwrap();
        ctx.optimize(&*isa, &mut Default::default()).unwrap();

        // After Cranelift's e-graph optimization, no loop block should contain `vconst`:
        // fast-loop constants hoist to entry (`b0`) and tail-loop constants hoist to the
        // tail preheader (outside the fast loop).
        let cfg = cranelift_codegen::flowgraph::ControlFlowGraph::with_function(&ctx.func);
        let dom = cranelift_codegen::dominator_tree::DominatorTree::with_function(&ctx.func, &cfg);
        let mut loops = cranelift_codegen::loop_analysis::LoopAnalysis::new();
        loops.compute(&ctx.func, &cfg, &dom);
        for block in ctx.func.layout.blocks() {
            if loops.loop_level(block).level() > 0 {
                let vconsts = ctx
                    .func
                    .layout
                    .block_insts(block)
                    .filter(|&inst| ctx.func.dfg.insts[inst].opcode() == Opcode::Vconst)
                    .count();
                assert_eq!(
                    vconsts, 0,
                    "expected no vconst inside loop block {block}, found {vconsts}:\n{}",
                    ctx.func
                );
            }
        }
    }
}
