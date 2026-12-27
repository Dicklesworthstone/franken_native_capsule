//! Lowers frame-region plans to machine code with the pinned Cranelift.

use crate::{
    CodeIdentity, CompiledMachineCode, WorkerError, compile_function, host_isa, seal_compilation,
    validate_authorization, validate_compiler_target,
};
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::immediates::{Ieee32, Ieee64};
use cranelift_codegen::ir::{
    AbiParam, Block, Function, InstBuilder, MemFlagsData, Signature, Type, UserFuncName, Value,
    types,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use frankenengine_native_capsule_api::frame_region::{
    BUFFER_ENTRY_BYTES, BUFFER_LENGTH_OFFSET, BlockId, Buffer, CANONICAL_NAN_BITS,
    CANONICAL_NAN_BITS_32, Comparison, Element, FloatFunction, FloatOp, FrameRegionPlanV2, IntOp,
    RegionOp, Slot, Terminator, Var, VarKind,
};
use frankenengine_native_capsule_api::{
    CompilationReceiptV1, CompileAuthorizationV1, Hash32, SealedFixedProbeRcoV0, SignatureId,
};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

/// Name of the only entrypoint of a compiled frame region.
pub const FRAME_REGION_ENTRYPOINT: &str = "frame_region";
/// Metadata classes a frame region does without, and why it can.
pub const FRAME_REGION_UNSUPPORTED_METADATA: [&str; 2] = [
    "system-v-unwind-not-emitted-region-calls-nothing-v1",
    "stackmaps-not-needed-region-holds-no-references-v1",
];
/// Most native stack a compiled region may use. Below the size of a page, it
/// cannot step over a guard page.
const MAX_REGION_STACK_BYTES: u32 = 3 * 1024;

const COMPILER_SETTINGS: [(&str, &str); 3] = [
    ("opt_level", "speed"),
    ("is_pic", "false"),
    ("machine_code_cfg_info", "true"),
];
const COMPILER_IDENTITY: &[u8] = b"cranelift-codegen=0.134.2;cranelift-frontend=0.134.2;triple=x86_64-unknown-linux-gnu;target=x86-64-v3;opt=speed;pic=false;cfg-info=true;frame-region-lowering=2";

/// Returns the exact compiler identity digest sealed into frame-region RCOs.
#[must_use]
pub fn frame_region_compiler_sha256() -> Hash32 {
    Hash32::of(COMPILER_IDENTITY)
}

/// Successful output of [`compile_frame_region`]. Only that function makes one.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FrameRegionCompilation {
    rco: SealedFixedProbeRcoV0,
    receipt: CompilationReceiptV1,
    plan: FrameRegionPlanV2,
}

impl FrameRegionCompilation {
    /// Returns the plan the code was compiled from.
    #[must_use]
    pub fn plan(&self) -> &FrameRegionPlanV2 {
        &self.plan
    }

    /// Returns the sealed, address-free output.
    #[must_use]
    pub fn rco(&self) -> &SealedFixedProbeRcoV0 {
        &self.rco
    }

    /// Returns the worker's receipt proposal.
    #[must_use]
    pub fn receipt(&self) -> &CompilationReceiptV1 {
        &self.receipt
    }
}

/// Compiles a plan to one function
/// `extern "C" fn(*mut u64, *const Entry) -> u64`.
///
/// The function reads and writes only the plan's slots behind the first
/// pointer, and the bytes of the buffers whose entries it reads behind the
/// second one. It calls nothing, and returns the number of the exit it took.
/// This function neither maps nor invokes it. The authorization is an input
/// that the caller has verified, as for the fixed probe.
///
/// # Errors
///
/// Returns a typed worker error when the plan, the authorization, the target,
/// a resource bound or the backend's output is not admissible.
pub fn compile_frame_region(
    plan: &FrameRegionPlanV2,
    authorization: &CompileAuthorizationV1,
    now_unix_ns: u64,
) -> Result<FrameRegionCompilation, WorkerError> {
    let plan_sha256 = plan.canonical_hash()?;
    validate_authorization(plan.target, plan_sha256, authorization, now_unix_ns)?;
    validate_compiler_target(plan.target)?;

    let started = Instant::now();
    let compiled = lower(plan)?;
    if compiled.stack_bytes > MAX_REGION_STACK_BYTES {
        return Err(WorkerError::ResourceLimit);
    }
    let (rco, receipt) = seal_compilation(
        compiled,
        CodeIdentity {
            plan_sha256,
            target: plan.target,
            compiler: COMPILER_IDENTITY,
            entrypoint: FRAME_REGION_ENTRYPOINT,
            signature: SignatureId::FrameAndBuffersToU64,
            unsupported: FRAME_REGION_UNSUPPORTED_METADATA,
        },
        authorization,
        started,
    )?;
    Ok(FrameRegionCompilation {
        rco,
        receipt,
        plan: plan.clone(),
    })
}

const fn machine_type(kind: VarKind) -> Type {
    match kind {
        VarKind::Int => types::I64,
        VarKind::Float => types::F64,
    }
}

const fn int_condition(cond: Comparison) -> IntCC {
    match cond {
        Comparison::Equal => IntCC::Equal,
        Comparison::NotEqual => IntCC::NotEqual,
        Comparison::Less => IntCC::SignedLessThan,
        Comparison::LessOrEqual => IntCC::SignedLessThanOrEqual,
        Comparison::Greater => IntCC::SignedGreaterThan,
        Comparison::GreaterOrEqual => IntCC::SignedGreaterThanOrEqual,
    }
}

/// Cranelift's `NotEqual` includes unordered operands; the others do not.
const fn float_condition(cond: Comparison) -> FloatCC {
    match cond {
        Comparison::Equal => FloatCC::Equal,
        Comparison::NotEqual => FloatCC::NotEqual,
        Comparison::Less => FloatCC::LessThan,
        Comparison::LessOrEqual => FloatCC::LessThanOrEqual,
        Comparison::Greater => FloatCC::GreaterThan,
        Comparison::GreaterOrEqual => FloatCC::GreaterThanOrEqual,
    }
}

/// The type of an element in memory.
const fn element_type(element: Element) -> Type {
    match element {
        Element::Int8 | Element::Uint8 => types::I8,
        Element::Int16 | Element::Uint16 => types::I16,
        Element::Int32 | Element::Uint32 => types::I32,
        Element::Float32 => types::F32,
        Element::Float64 => types::F64,
    }
}

/// Lowers a plan that [`FrameRegionPlanV2::validate`] accepts.
fn lower(plan: &FrameRegionPlanV2) -> Result<CompiledMachineCode, WorkerError> {
    let isa = host_isa(&COMPILER_SETTINGS)?;
    let mut signature = Signature::new(isa.default_call_conv());
    signature.params.extend([AbiParam::new(types::I64); 2]);
    signature.returns.push(AbiParam::new(types::I64));
    let mut function = Function::with_name_signature(UserFuncName::user(0, 0), signature);
    let mut context = FunctionBuilderContext::new();
    let mut builder = FunctionBuilder::new(&mut function, &mut context);

    // The entry of the machine function is a block of its own: a plan may jump
    // back to its first block.
    let entry = builder.create_block();
    builder.append_block_params_for_function_params(entry);
    builder.switch_to_block(entry);
    let (frame, table) = (
        builder.block_params(entry)[0],
        builder.block_params(entry)[1],
    );
    let vars = plan
        .variables
        .iter()
        .map(|kind| builder.declare_var(machine_type(*kind)))
        .collect();
    let fuel = builder.declare_var(types::I64);
    let blocks: Vec<Block> = plan.blocks.iter().map(|_| builder.create_block()).collect();

    let mut lowering = Lowering {
        plan,
        builder,
        frame,
        starts: BTreeMap::new(),
        limits: BTreeMap::new(),
        vars,
        fuel,
        blocks,
    };
    lowering.find_buffers(table)?;
    lowering.start()?;
    for (index, block) in plan.blocks.iter().enumerate() {
        let target = lowering.blocks[index];
        if index != 0 && matches!(block.end, Terminator::Exit(_)) {
            lowering.builder.set_cold_block(target);
        }
        lowering.builder.switch_to_block(target);
        for op in &block.ops {
            lowering.operation(op)?;
        }
        lowering.end(block.end)?;
    }
    lowering.builder.seal_all_blocks();
    lowering.builder.finalize(isa.frontend_config());
    compile_function(function, isa.as_ref())
}

struct Lowering<'a> {
    plan: &'a FrameRegionPlanV2,
    builder: FunctionBuilder<'a>,
    frame: Value,
    /// The address of each buffer in use.
    starts: BTreeMap<Buffer, Value>,
    /// The first position at which an element of a width does not fit a buffer.
    limits: BTreeMap<(Buffer, u8), Value>,
    vars: Vec<Variable>,
    fuel: Variable,
    blocks: Vec<Block>,
}

impl Lowering<'_> {
    /// Reads the entries of all buffers in use, in the first block, so that
    /// their addresses and limits are there in every other one.
    fn find_buffers(&mut self, table: Value) -> Result<(), WorkerError> {
        let ops = self.plan.blocks.iter().flat_map(|block| &block.ops);
        let used: BTreeSet<(Buffer, u8)> = ops
            .filter_map(|op| match op {
                RegionOp::LoadElement {
                    buffer, element, ..
                }
                | RegionOp::StoreElement {
                    buffer, element, ..
                } => Some((*buffer, element.width())),
                _ => None,
            })
            .collect();
        for (buffer, width) in used {
            if buffer >= self.plan.buffers {
                return Err(WorkerError::ResourceOverflow);
            }
            let entry = usize::from(buffer) * BUFFER_ENTRY_BYTES;
            let mut field = |offset: usize| {
                let offset =
                    i32::try_from(entry + offset).map_err(|_| WorkerError::ResourceOverflow)?;
                let flags = MemFlagsData::trusted();
                Ok::<_, WorkerError>(self.builder.ins().load(types::I64, flags, table, offset))
            };
            let (start, length) = (field(0)?, field(BUFFER_LENGTH_OFFSET)?);
            self.starts.insert(buffer, start);
            // Zero for a buffer that is shorter than the element. No slice has
            // more bytes than a signed number can count.
            let more = self.constant(i64::from(width) - 1);
            let limit = self.builder.ins().isub(length, more);
            let none = self.constant(0);
            let limit = self.builder.ins().smax(limit, none);
            self.limits.insert((buffer, width), limit);
        }
        Ok(())
    }

    /// The address of an element, behind the test that all of it is in the
    /// buffer. This is the only place that makes an address in a buffer.
    fn element(
        &mut self,
        buffer: Buffer,
        element: Element,
        position: Var,
        exit: BlockId,
    ) -> Result<Value, WorkerError> {
        let (Some(&start), Some(&limit)) = (
            self.starts.get(&buffer),
            self.limits.get(&(buffer, element.width())),
        ) else {
            return Err(WorkerError::ResourceOverflow);
        };
        // As an unsigned number, a position below zero is far above.
        let position = self.read(position);
        let outside = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, position, limit);
        self.leave_if(outside, exit);
        Ok(self.builder.ins().iadd(start, position))
    }

    /// Sets every variable to zero, loads the fuel and enters the first block.
    fn start(&mut self) -> Result<(), WorkerError> {
        let int = self.constant(0);
        let float = self.builder.ins().f64const(Ieee64::with_bits(0));
        for (kind, var) in self.plan.variables.iter().zip(&self.vars) {
            let zero = match kind {
                VarKind::Int => int,
                VarKind::Float => float,
            };
            self.builder.def_var(*var, zero);
        }
        let fuel = self.load(types::I64, self.plan.fuel_slot)?;
        self.builder.def_var(self.fuel, fuel);
        self.builder.ins().jump(self.blocks[0], &[]);
        Ok(())
    }

    fn constant(&mut self, value: i64) -> Value {
        self.builder.ins().iconst(types::I64, value)
    }

    fn read(&mut self, var: Var) -> Value {
        self.builder.use_var(self.vars[usize::from(var)])
    }

    fn write(&mut self, var: Var, value: Value) {
        self.builder.def_var(self.vars[usize::from(var)], value);
    }

    /// Byte offset of a slot. This is the only place that makes an address in
    /// the frame.
    fn offset(&self, slot: Slot) -> Result<i32, WorkerError> {
        if slot >= self.plan.slots {
            return Err(WorkerError::ResourceOverflow);
        }
        Ok(i32::from(slot) * 8)
    }

    fn load(&mut self, kind: Type, slot: Slot) -> Result<Value, WorkerError> {
        let offset = self.offset(slot)?;
        let flags = MemFlagsData::trusted();
        Ok(self.builder.ins().load(kind, flags, self.frame, offset))
    }

    fn store(&mut self, slot: Slot, value: Value) -> Result<(), WorkerError> {
        let offset = self.offset(slot)?;
        let flags = MemFlagsData::trusted();
        self.builder.ins().store(flags, value, self.frame, offset);
        Ok(())
    }

    /// Continues in `exit` if `condition` is not zero, else right here.
    fn leave_if(&mut self, condition: Value, exit: BlockId) {
        let next = self.builder.create_block();
        let exit = self.blocks[usize::from(exit)];
        self.builder.ins().brif(condition, exit, &[], next, &[]);
        self.builder.switch_to_block(next);
    }

    /// Leaves for the two divisors with which a division could trap.
    fn leave_if_undivisible(&mut self, divisor: Value, exit: BlockId) {
        let one = self.constant(1);
        let above = self.builder.ins().iadd(divisor, one);
        let bad = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, above, one);
        self.leave_if(bad, exit);
    }

    fn int_op(&mut self, op: IntOp, lhs: Var, rhs: Var) -> Value {
        let (a, b) = (self.read(lhs), self.read(rhs));
        let ins = self.builder.ins();
        // Cranelift masks a shift amount to the size of the shifted value.
        match op {
            IntOp::Add => ins.iadd(a, b),
            IntOp::Sub => ins.isub(a, b),
            IntOp::Mul => ins.imul(a, b),
            IntOp::And => ins.band(a, b),
            IntOp::Or => ins.bor(a, b),
            IntOp::Xor => ins.bxor(a, b),
            IntOp::ShiftLeft => ins.ishl(a, b),
            IntOp::ShiftRight => ins.sshr(a, b),
            IntOp::ShiftRightUnsigned => ins.ushr(a, b),
        }
    }

    fn float_op(&mut self, op: FloatOp, lhs: Var, rhs: Var) -> Value {
        let (a, b) = (self.read(lhs), self.read(rhs));
        let ins = self.builder.ins();
        match op {
            FloatOp::Add => ins.fadd(a, b),
            FloatOp::Sub => ins.fsub(a, b),
            FloatOp::Mul => ins.fmul(a, b),
            FloatOp::Div => ins.fdiv(a, b),
        }
    }

    /// The target has instructions for each of these. A function that would
    /// need a call is refused when the code is finished.
    fn float_function(&mut self, function: FloatFunction, src: Var) -> Value {
        let value = self.read(src);
        let ins = self.builder.ins();
        match function {
            FloatFunction::SquareRoot => ins.sqrt(value),
            FloatFunction::Absolute => ins.fabs(value),
            FloatFunction::Negate => ins.fneg(value),
            FloatFunction::Floor => ins.floor(value),
            FloatFunction::Ceiling => ins.ceil(value),
            FloatFunction::Truncate => ins.trunc(value),
            FloatFunction::Nearest => ins.nearest(value),
        }
    }

    /// The number at an address, as a variable holds it.
    fn load_element(&mut self, element: Element, address: Value) -> Value {
        // Not aligned, and no test for a trap: the bytes are there.
        let flags = MemFlagsData::new().with_notrap();
        let kind = element_type(element);
        let value = self.builder.ins().load(kind, flags, address, 0);
        let ins = self.builder.ins();
        match element {
            Element::Int8 | Element::Int16 | Element::Int32 => ins.sextend(types::I64, value),
            Element::Uint8 | Element::Uint16 | Element::Uint32 => ins.uextend(types::I64, value),
            Element::Float32 => ins.fpromote(types::F64, value),
            Element::Float64 => value,
        }
    }

    /// A variable as an element holds it: every NaN has the same bits there.
    fn element_value(&mut self, element: Element, src: Var) -> Value {
        match element {
            Element::Float64 => self.stored(src),
            Element::Float32 => {
                let value = self.read(src);
                let is_nan = self.builder.ins().fcmp(FloatCC::Unordered, value, value);
                let nan = Ieee32::with_bits(CANONICAL_NAN_BITS_32);
                let nan = self.builder.ins().f32const(nan);
                let value = self.builder.ins().fdemote(types::F32, value);
                self.builder.ins().select(is_nan, nan, value)
            }
            _ => {
                let value = self.read(src);
                self.builder.ins().ireduce(element_type(element), value)
            }
        }
    }

    fn compare(&mut self, cond: Comparison, lhs: Var, rhs: Var) -> Value {
        let (a, b) = (self.read(lhs), self.read(rhs));
        let ins = self.builder.ins();
        let holds = match self.plan.variables[usize::from(lhs)] {
            VarKind::Int => ins.icmp(int_condition(cond), a, b),
            VarKind::Float => ins.fcmp(float_condition(cond), a, b),
        };
        self.builder.ins().uextend(types::I64, holds)
    }

    /// The value as a slot holds it: every NaN has the same bits there.
    fn stored(&mut self, src: Var) -> Value {
        let value = self.read(src);
        if self.plan.variables[usize::from(src)] == VarKind::Int {
            return value;
        }
        let is_nan = self.builder.ins().fcmp(FloatCC::Unordered, value, value);
        let nan = Ieee64::with_bits(CANONICAL_NAN_BITS);
        let nan = self.builder.ins().f64const(nan);
        self.builder.ins().select(is_nan, nan, value)
    }

    fn operation(&mut self, op: &RegionOp) -> Result<(), WorkerError> {
        match *op {
            RegionOp::IntConst { dst, value } => {
                let value = self.constant(value);
                self.write(dst, value);
            }
            RegionOp::FloatConst { dst, bits } => {
                let value = self.builder.ins().f64const(Ieee64::with_bits(bits));
                self.write(dst, value);
            }
            RegionOp::Copy { dst, src } => {
                let value = self.read(src);
                self.write(dst, value);
            }
            RegionOp::LoadSlot { dst, slot } => {
                let kind = machine_type(self.plan.variables[usize::from(dst)]);
                let value = self.load(kind, slot)?;
                self.write(dst, value);
            }
            RegionOp::StoreSlot { slot, src } => {
                let value = self.stored(src);
                self.store(slot, value)?;
            }
            RegionOp::Int { op, dst, lhs, rhs } => {
                let value = self.int_op(op, lhs, rhs);
                self.write(dst, value);
            }
            RegionOp::Float { op, dst, lhs, rhs } => {
                let value = self.float_op(op, lhs, rhs);
                self.write(dst, value);
            }
            RegionOp::SignExtend32 { dst, src } => {
                let value = self.read(src);
                let low = self.builder.ins().ireduce(types::I32, value);
                let value = self.builder.ins().sextend(types::I64, low);
                self.write(dst, value);
            }
            RegionOp::ZeroExtend32 { dst, src } => {
                let value = self.read(src);
                let low = self.builder.ins().ireduce(types::I32, value);
                let value = self.builder.ins().uextend(types::I64, low);
                self.write(dst, value);
            }
            RegionOp::IntToFloat { dst, src } => {
                let value = self.read(src);
                let value = self.builder.ins().fcvt_from_sint(types::F64, value);
                self.write(dst, value);
            }
            RegionOp::FloatUnary { function, dst, src } => {
                let value = self.float_function(function, src);
                self.write(dst, value);
            }
            RegionOp::LoadElement {
                dst,
                buffer,
                element,
                position,
                exit,
            } => {
                let address = self.element(buffer, element, position, exit)?;
                let value = self.load_element(element, address);
                self.write(dst, value);
            }
            RegionOp::StoreElement {
                buffer,
                element,
                position,
                src,
                exit,
            } => {
                let address = self.element(buffer, element, position, exit)?;
                let value = self.element_value(element, src);
                let flags = MemFlagsData::new().with_notrap();
                self.builder.ins().store(flags, value, address, 0);
            }
            RegionOp::FloatToInt { dst, src } => {
                let value = self.read(src);
                let value = self.builder.ins().fcvt_to_sint_sat(types::I64, value);
                self.write(dst, value);
            }
            RegionOp::Compare {
                cond,
                dst,
                lhs,
                rhs,
            } => {
                let value = self.compare(cond, lhs, rhs);
                self.write(dst, value);
            }
            RegionOp::MulOrExit { .. }
            | RegionOp::DivOrExit { .. }
            | RegionOp::RemOrExit { .. }
            | RegionOp::ExitIf { .. }
            | RegionOp::ExitOutside { .. }
            | RegionOp::SpendFuel { .. } => self.guarded(op),
        }
        Ok(())
    }

    /// Operations that can leave the block. They write after the test.
    fn guarded(&mut self, op: &RegionOp) {
        match *op {
            RegionOp::MulOrExit {
                dst,
                lhs,
                rhs,
                exit,
            } => {
                let (a, b) = (self.read(lhs), self.read(rhs));
                let (value, overflow) = self.builder.ins().smul_overflow(a, b);
                self.leave_if(overflow, exit);
                self.write(dst, value);
            }
            RegionOp::DivOrExit {
                dst,
                lhs,
                rhs,
                exit,
            } => {
                let (a, b) = (self.read(lhs), self.read(rhs));
                self.leave_if_undivisible(b, exit);
                let value = self.builder.ins().sdiv(a, b);
                self.write(dst, value);
            }
            RegionOp::RemOrExit {
                dst,
                lhs,
                rhs,
                exit,
            } => {
                let (a, b) = (self.read(lhs), self.read(rhs));
                self.leave_if_undivisible(b, exit);
                let value = self.builder.ins().srem(a, b);
                self.write(dst, value);
            }
            RegionOp::ExitIf { cond, exit } => {
                let cond = self.read(cond);
                self.leave_if(cond, exit);
            }
            RegionOp::ExitOutside {
                src,
                low,
                high,
                exit,
            } => {
                // As unsigned numbers, all values below `low` are far above.
                let value = self.read(src);
                let low_bound = self.constant(low);
                let distance = self.builder.ins().isub(value, low_bound);
                let longest = self.constant(high.wrapping_sub(low));
                let outside =
                    self.builder
                        .ins()
                        .icmp(IntCC::UnsignedGreaterThan, distance, longest);
                self.leave_if(outside, exit);
            }
            RegionOp::SpendFuel { amount, exit } => {
                let amount = self.constant(i64::from(amount));
                let fuel = self.builder.use_var(self.fuel);
                let empty = self
                    .builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, fuel, amount);
                self.leave_if(empty, exit);
                let left = self.builder.ins().isub(fuel, amount);
                self.builder.def_var(self.fuel, left);
            }
            _ => {}
        }
    }

    fn end(&mut self, end: Terminator) -> Result<(), WorkerError> {
        match end {
            Terminator::Jump(target) => {
                let target = self.blocks[usize::from(target)];
                self.builder.ins().jump(target, &[]);
            }
            Terminator::Branch {
                cond,
                then,
                otherwise,
            } => {
                let cond = self.read(cond);
                let then = self.blocks[usize::from(then)];
                let otherwise = self.blocks[usize::from(otherwise)];
                self.builder.ins().brif(cond, then, &[], otherwise, &[]);
            }
            Terminator::Exit(number) => {
                let fuel = self.builder.use_var(self.fuel);
                self.store(self.plan.fuel_slot, fuel)?;
                let number = self.constant(i64::from(number));
                self.builder.ins().return_(&[number]);
            }
        }
        Ok(())
    }
}
