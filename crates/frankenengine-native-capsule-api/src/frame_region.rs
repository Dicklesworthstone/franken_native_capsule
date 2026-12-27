//! Machine-free plans for native code over one block of 64-bit slots.
//!
//! A plan is a graph of basic blocks over typed variables. It has no
//! JavaScript semantics: the engine expresses those with explicit guards.
//! [`FrameRegionPlanV1::validate`] refuses every plan that could touch memory
//! outside the frame, trap, or run without end. [`FrameRegionPlanV1::evaluate`]
//! defines what a plan means; native code must agree with it.

use crate::{ContractError, Hash32, TargetId};
use serde::{Deserialize, Serialize};

/// Schema of [`FrameRegionPlanV1`].
pub const FRAME_REGION_SCHEMA_V1: u16 = 1;
/// Most slots a frame can have.
pub const MAX_FRAME_SLOTS: usize = 4_096;
/// Most variables a plan can declare.
pub const MAX_REGION_VARIABLES: usize = 256;
/// Most blocks a plan can have.
pub const MAX_REGION_BLOCKS: usize = 1_024;
/// Most operations in all blocks of a plan together.
pub const MAX_REGION_OPERATIONS: usize = 16_384;
/// Most fuel a run can start with, so that it ends within seconds.
pub const MAX_REGION_FUEL: u64 = 1 << 30;
/// The only NaN that a region writes to its frame from a floating-point
/// variable. An integer variable copies any bits.
pub const CANONICAL_NAN_BITS: u64 = 0x7ff8_0000_0000_0000;

/// Index of a variable.
pub type Var = u16;
/// Index of a block. Execution starts in block 0.
pub type BlockId = u16;
/// Index of a 64-bit slot of the frame.
pub type Slot = u16;

/// Type of a variable. Every variable holds zero at entry.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum VarKind {
    /// Signed 64-bit integer.
    Int,
    /// IEEE-754 binary64.
    Float,
}

/// Integer operations. They wrap; shifts use the low six bits of `rhs`.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum IntOp {
    /// Sum.
    Add,
    /// Difference.
    Sub,
    /// Bitwise and.
    And,
    /// Bitwise or.
    Or,
    /// Bitwise exclusive or.
    Xor,
    /// Left shift.
    ShiftLeft,
    /// Right shift that copies the sign.
    ShiftRight,
    /// Right shift that fills with zeros.
    ShiftRightUnsigned,
}

/// Floating-point operations, rounded to nearest, ties to even.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum FloatOp {
    /// Sum.
    Add,
    /// Difference.
    Sub,
    /// Product.
    Mul,
    /// Quotient.
    Div,
}

/// Comparisons: signed for integers. With a NaN, only `NotEqual` holds.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum Comparison {
    /// Equal.
    Equal,
    /// Not equal.
    NotEqual,
    /// Less than.
    Less,
    /// Less than or equal.
    LessOrEqual,
    /// Greater than.
    Greater,
    /// Greater than or equal.
    GreaterOrEqual,
}

/// One operation. An `exit` names the block that runs instead of the rest of
/// the current one; the operation then has written nothing.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum RegionOp {
    /// Writes an integer constant.
    IntConst {
        /// Integer variable to write.
        dst: Var,
        /// Constant.
        value: i64,
    },
    /// Writes a floating-point constant.
    FloatConst {
        /// Floating-point variable to write.
        dst: Var,
        /// Bits of the constant.
        bits: u64,
    },
    /// Copies a variable of the same type.
    Copy {
        /// Variable to write.
        dst: Var,
        /// Variable to read.
        src: Var,
    },
    /// Reads a slot as the type of `dst`.
    LoadSlot {
        /// Variable to write.
        dst: Var,
        /// Slot to read; not the fuel slot.
        slot: Slot,
    },
    /// Writes a slot. A NaN is written as [`CANONICAL_NAN_BITS`].
    StoreSlot {
        /// Slot to write; not the fuel slot.
        slot: Slot,
        /// Variable to read.
        src: Var,
    },
    /// Integer arithmetic.
    Int {
        /// Operation.
        op: IntOp,
        /// Integer variable to write.
        dst: Var,
        /// Left operand.
        lhs: Var,
        /// Right operand.
        rhs: Var,
    },
    /// Signed product. Exits if it does not fit 64 bits.
    MulOrExit {
        /// Integer variable to write.
        dst: Var,
        /// Left operand.
        lhs: Var,
        /// Right operand.
        rhs: Var,
        /// Block to continue in otherwise.
        exit: BlockId,
    },
    /// Quotient rounded towards zero. Exits if `rhs` is 0 or -1.
    DivOrExit {
        /// Integer variable to write.
        dst: Var,
        /// Dividend.
        lhs: Var,
        /// Divisor.
        rhs: Var,
        /// Block to continue in otherwise.
        exit: BlockId,
    },
    /// Remainder with the sign of `lhs`. Exits if `rhs` is 0 or -1.
    RemOrExit {
        /// Integer variable to write.
        dst: Var,
        /// Dividend.
        lhs: Var,
        /// Divisor.
        rhs: Var,
        /// Block to continue in otherwise.
        exit: BlockId,
    },
    /// Writes the low 32 bits, sign-extended.
    SignExtend32 {
        /// Integer variable to write.
        dst: Var,
        /// Integer variable to read.
        src: Var,
    },
    /// Writes the low 32 bits, zero-extended.
    ZeroExtend32 {
        /// Integer variable to write.
        dst: Var,
        /// Integer variable to read.
        src: Var,
    },
    /// Floating-point arithmetic.
    Float {
        /// Operation.
        op: FloatOp,
        /// Floating-point variable to write.
        dst: Var,
        /// Left operand.
        lhs: Var,
        /// Right operand.
        rhs: Var,
    },
    /// Nearest binary64 to an integer.
    IntToFloat {
        /// Floating-point variable to write.
        dst: Var,
        /// Integer variable to read.
        src: Var,
    },
    /// Integer part, clamped to the 64-bit range; 0 for a NaN.
    FloatToInt {
        /// Integer variable to write.
        dst: Var,
        /// Floating-point variable to read.
        src: Var,
    },
    /// Writes 1 if the comparison holds, else 0. Both operands have one type.
    Compare {
        /// Comparison.
        cond: Comparison,
        /// Integer variable to write.
        dst: Var,
        /// Left operand.
        lhs: Var,
        /// Right operand.
        rhs: Var,
    },
    /// Exits if an integer variable is not zero.
    ExitIf {
        /// Integer variable to test.
        cond: Var,
        /// Block to continue in then.
        exit: BlockId,
    },
    /// Exits unless `low <= src <= high`.
    ExitOutside {
        /// Integer variable to test.
        src: Var,
        /// Smallest value that stays.
        low: i64,
        /// Largest value that stays; not below `low`.
        high: i64,
        /// Block to continue in otherwise.
        exit: BlockId,
    },
    /// Takes `amount` from the fuel, or exits if less is left.
    SpendFuel {
        /// Units to take; not zero.
        amount: u32,
        /// Block to continue in otherwise.
        exit: BlockId,
    },
}

/// How a block ends.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum Terminator {
    /// Continues in a block.
    Jump(BlockId),
    /// Continues in `then` if an integer variable is not zero.
    Branch {
        /// Integer variable to test.
        cond: Var,
        /// Block for a value other than zero.
        then: BlockId,
        /// Block for zero.
        otherwise: BlockId,
    },
    /// Leaves the region with this exit number.
    Exit(u16),
}

/// Operations that run in order, and how they end.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct RegionBlock {
    /// Operations.
    pub ops: Vec<RegionOp>,
    /// Last step.
    pub end: Terminator,
}

/// A machine-free plan for one native function over a frame of slots.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct FrameRegionPlanV1 {
    /// Must equal [`FRAME_REGION_SCHEMA_V1`].
    pub schema_version: u16,
    /// Target the plan is compiled for.
    pub target: TargetId,
    /// Slots of the frame. The caller passes exactly this many.
    pub slots: u16,
    /// Slot with the fuel: an unsigned number up to [`MAX_REGION_FUEL`],
    /// updated at every exit.
    pub fuel_slot: Slot,
    /// Types of the variables.
    pub variables: Vec<VarKind>,
    /// Blocks; the first one is the entry.
    pub blocks: Vec<RegionBlock>,
}

const fn invalid(reason: &'static str) -> ContractError {
    ContractError::InvalidPlan(reason)
}

impl RegionOp {
    /// Returns the block of a side exit, if the operation has one.
    #[must_use]
    pub const fn exit(&self) -> Option<BlockId> {
        match *self {
            Self::MulOrExit { exit, .. }
            | Self::DivOrExit { exit, .. }
            | Self::RemOrExit { exit, .. }
            | Self::ExitIf { exit, .. }
            | Self::ExitOutside { exit, .. }
            | Self::SpendFuel { exit, .. } => Some(exit),
            _ => None,
        }
    }
}

impl FrameRegionPlanV1 {
    /// Checks every bound and type, and that every loop spends fuel.
    ///
    /// # Errors
    ///
    /// Returns a typed contract error that names the first violated rule.
    pub fn validate(&self) -> Result<(), ContractError> {
        if self.schema_version != FRAME_REGION_SCHEMA_V1 {
            return Err(ContractError::UnsupportedSchema(self.schema_version));
        }
        if self.slots == 0 || usize::from(self.slots) > MAX_FRAME_SLOTS {
            return Err(invalid("slot count is out of bounds"));
        }
        if self.fuel_slot >= self.slots {
            return Err(invalid("fuel slot is outside the frame"));
        }
        if self.variables.len() > MAX_REGION_VARIABLES {
            return Err(invalid("too many variables"));
        }
        if self.blocks.is_empty() || self.blocks.len() > MAX_REGION_BLOCKS {
            return Err(invalid("block count is out of bounds"));
        }
        let mut operations = 0_usize;
        for block in &self.blocks {
            operations = operations.saturating_add(block.ops.len());
            if operations > MAX_REGION_OPERATIONS {
                return Err(invalid("too many operations"));
            }
            for op in &block.ops {
                self.check_operation(op)?;
            }
            match block.end {
                Terminator::Jump(target) => self.check_block(target)?,
                Terminator::Branch {
                    cond,
                    then,
                    otherwise,
                } => {
                    self.check_kind(cond, VarKind::Int)?;
                    self.check_block(then)?;
                    self.check_block(otherwise)?;
                }
                Terminator::Exit(_) => {}
            }
        }
        self.check_every_loop_spends_fuel()
    }

    /// Returns the digest of the canonical encoding of a valid plan.
    ///
    /// # Errors
    ///
    /// Returns a typed error if the plan is invalid or cannot be encoded.
    pub fn canonical_hash(&self) -> Result<Hash32, ContractError> {
        self.validate()?;
        Ok(Hash32::of(&postcard::to_allocvec(self)?))
    }

    fn kind(&self, var: Var) -> Result<VarKind, ContractError> {
        self.variables
            .get(usize::from(var))
            .copied()
            .ok_or(invalid("variable is not declared"))
    }

    fn check_kind(&self, var: Var, kind: VarKind) -> Result<(), ContractError> {
        if self.kind(var)? == kind {
            Ok(())
        } else {
            Err(invalid("variable has the wrong type"))
        }
    }

    fn check_block(&self, block: BlockId) -> Result<(), ContractError> {
        if usize::from(block) < self.blocks.len() {
            Ok(())
        } else {
            Err(invalid("block does not exist"))
        }
    }

    fn check_slot(&self, slot: Slot) -> Result<(), ContractError> {
        if slot >= self.slots {
            return Err(invalid("slot is outside the frame"));
        }
        if slot == self.fuel_slot {
            return Err(invalid("the fuel slot cannot be read or written directly"));
        }
        Ok(())
    }

    fn check_operation(&self, op: &RegionOp) -> Result<(), ContractError> {
        use VarKind::{Float, Int};
        if let Some(exit) = op.exit() {
            self.check_block(exit)?;
        }
        match *op {
            RegionOp::IntConst { dst, .. } => self.check_kind(dst, Int),
            RegionOp::FloatConst { dst, .. } => self.check_kind(dst, Float),
            RegionOp::Copy { dst, src } => self.check_kind(dst, self.kind(src)?),
            RegionOp::LoadSlot { dst: var, slot } | RegionOp::StoreSlot { src: var, slot } => {
                self.kind(var)?;
                self.check_slot(slot)
            }
            RegionOp::Int { dst, lhs, rhs, .. }
            | RegionOp::MulOrExit { dst, lhs, rhs, .. }
            | RegionOp::DivOrExit { dst, lhs, rhs, .. }
            | RegionOp::RemOrExit { dst, lhs, rhs, .. } => {
                self.check_kind(dst, Int)?;
                self.check_kind(lhs, Int)?;
                self.check_kind(rhs, Int)
            }
            RegionOp::SignExtend32 { dst, src } | RegionOp::ZeroExtend32 { dst, src } => {
                self.check_kind(dst, Int)?;
                self.check_kind(src, Int)
            }
            RegionOp::Float { dst, lhs, rhs, .. } => {
                self.check_kind(dst, Float)?;
                self.check_kind(lhs, Float)?;
                self.check_kind(rhs, Float)
            }
            RegionOp::IntToFloat { dst, src } => {
                self.check_kind(dst, Float)?;
                self.check_kind(src, Int)
            }
            RegionOp::FloatToInt { dst, src } => {
                self.check_kind(dst, Int)?;
                self.check_kind(src, Float)
            }
            RegionOp::Compare { dst, lhs, rhs, .. } => {
                self.check_kind(dst, Int)?;
                self.check_kind(rhs, self.kind(lhs)?)
            }
            RegionOp::ExitIf { cond, .. } => self.check_kind(cond, Int),
            RegionOp::ExitOutside { src, low, high, .. } => {
                if low > high {
                    return Err(invalid("a range must not be empty"));
                }
                self.check_kind(src, Int)
            }
            RegionOp::SpendFuel { amount, .. } => {
                if amount == 0 {
                    return Err(invalid("a fuel step must take at least one unit"));
                }
                Ok(())
            }
        }
    }

    /// The ways to leave a block before it has spent fuel must not form a
    /// cycle. All indices were checked before.
    fn check_every_loop_spends_fuel(&self) -> Result<(), ContractError> {
        let free_edges = |block: &RegionBlock| {
            let mut targets = Vec::new();
            for op in &block.ops {
                targets.extend(op.exit());
                if matches!(op, RegionOp::SpendFuel { .. }) {
                    return targets;
                }
            }
            match block.end {
                Terminator::Jump(target) => targets.push(target),
                Terminator::Branch {
                    then, otherwise, ..
                } => targets.extend([then, otherwise]),
                Terminator::Exit(_) => {}
            }
            targets
        };
        let edges: Vec<Vec<BlockId>> = self.blocks.iter().map(free_edges).collect();
        let mut incoming = vec![0_usize; edges.len()];
        for target in edges.iter().flatten() {
            incoming[usize::from(*target)] += 1;
        }
        let mut ready: Vec<usize> = (0..edges.len()).filter(|&b| incoming[b] == 0).collect();
        let mut ordered = 0_usize;
        while let Some(block) = ready.pop() {
            ordered += 1;
            for target in &edges[block] {
                let target = usize::from(*target);
                incoming[target] -= 1;
                if incoming[target] == 0 {
                    ready.push(target);
                }
            }
        }
        if ordered == edges.len() {
            Ok(())
        } else {
            Err(invalid("a loop spends no fuel"))
        }
    }

    /// Runs the plan without native code and returns the exit number.
    ///
    /// # Errors
    ///
    /// Returns a typed contract error if the plan is invalid, the frame does
    /// not have exactly the plan's number of slots, or its fuel is above
    /// [`MAX_REGION_FUEL`].
    pub fn evaluate(&self, frame: &mut [u64]) -> Result<u16, ContractError> {
        self.validate()?;
        if frame.len() != usize::from(self.slots) {
            return Err(invalid("frame has the wrong number of slots"));
        }
        if frame[usize::from(self.fuel_slot)] > MAX_REGION_FUEL {
            return Err(invalid("frame has too much fuel"));
        }
        let mut run = Evaluation {
            plan: self,
            vars: vec![0; self.variables.len()],
            fuel: frame[usize::from(self.fuel_slot)],
            frame,
        };
        let mut block = 0_usize;
        loop {
            let current = &self.blocks[block];
            let exit = current.ops.iter().find_map(|op| run.step(op));
            block = usize::from(match (exit, current.end) {
                (Some(target), _) | (None, Terminator::Jump(target)) => target,
                (
                    None,
                    Terminator::Branch {
                        cond,
                        then,
                        otherwise,
                    },
                ) => {
                    if run.int(cond) == 0 {
                        otherwise
                    } else {
                        then
                    }
                }
                (None, Terminator::Exit(number)) => {
                    run.frame[usize::from(self.fuel_slot)] = run.fuel;
                    return Ok(number);
                }
            });
        }
    }
}

fn int_result(op: IntOp, a: i64, b: i64) -> i64 {
    // Shifts look at the low six bits only.
    let amount = u32::try_from(b & 63).unwrap_or(0);
    match op {
        IntOp::Add => a.wrapping_add(b),
        IntOp::Sub => a.wrapping_sub(b),
        IntOp::And => a & b,
        IntOp::Or => a | b,
        IntOp::Xor => a ^ b,
        IntOp::ShiftLeft => a.wrapping_shl(amount),
        IntOp::ShiftRight => a.wrapping_shr(amount),
        IntOp::ShiftRightUnsigned => a.cast_unsigned().wrapping_shr(amount).cast_signed(),
    }
}

fn float_result(op: FloatOp, a: f64, b: f64) -> f64 {
    match op {
        FloatOp::Add => a + b,
        FloatOp::Sub => a - b,
        FloatOp::Mul => a * b,
        FloatOp::Div => a / b,
    }
}

/// State of [`FrameRegionPlanV1::evaluate`]. Variables are kept as bits.
struct Evaluation<'a> {
    plan: &'a FrameRegionPlanV1,
    vars: Vec<u64>,
    fuel: u64,
    frame: &'a mut [u64],
}

impl Evaluation<'_> {
    fn int(&self, var: Var) -> i64 {
        self.vars[usize::from(var)].cast_signed()
    }

    fn float(&self, var: Var) -> f64 {
        f64::from_bits(self.vars[usize::from(var)])
    }

    fn set_int(&mut self, var: Var, value: i64) {
        self.vars[usize::from(var)] = value.cast_unsigned();
    }

    fn set_float(&mut self, var: Var, value: f64) {
        self.vars[usize::from(var)] = value.to_bits();
    }

    fn compare(&self, cond: Comparison, lhs: Var, rhs: Var) -> bool {
        let order = match self.plan.variables[usize::from(lhs)] {
            VarKind::Int => Some(self.int(lhs).cmp(&self.int(rhs))),
            VarKind::Float => self.float(lhs).partial_cmp(&self.float(rhs)),
        };
        match cond {
            Comparison::Equal => order.is_some_and(std::cmp::Ordering::is_eq),
            Comparison::NotEqual => !order.is_some_and(std::cmp::Ordering::is_eq),
            Comparison::Less => order.is_some_and(std::cmp::Ordering::is_lt),
            Comparison::LessOrEqual => order.is_some_and(std::cmp::Ordering::is_le),
            Comparison::Greater => order.is_some_and(std::cmp::Ordering::is_gt),
            Comparison::GreaterOrEqual => order.is_some_and(std::cmp::Ordering::is_ge),
        }
    }

    /// Runs one operation. Returns the block of the exit it took, if any.
    fn step(&mut self, op: &RegionOp) -> Option<BlockId> {
        match *op {
            RegionOp::IntConst { dst, value } => self.set_int(dst, value),
            RegionOp::FloatConst { dst, bits } => self.vars[usize::from(dst)] = bits,
            RegionOp::Copy { dst, src } => {
                self.vars[usize::from(dst)] = self.vars[usize::from(src)];
            }
            RegionOp::LoadSlot { dst, slot } => {
                self.vars[usize::from(dst)] = self.frame[usize::from(slot)];
            }
            RegionOp::StoreSlot { slot, src } => {
                let is_nan = self.plan.variables[usize::from(src)] == VarKind::Float
                    && self.float(src).is_nan();
                self.frame[usize::from(slot)] = if is_nan {
                    CANONICAL_NAN_BITS
                } else {
                    self.vars[usize::from(src)]
                };
            }
            RegionOp::Int { op, dst, lhs, rhs } => {
                self.set_int(dst, int_result(op, self.int(lhs), self.int(rhs)));
            }
            RegionOp::MulOrExit {
                dst,
                lhs,
                rhs,
                exit,
            } => match self.int(lhs).checked_mul(self.int(rhs)) {
                Some(value) => self.set_int(dst, value),
                None => return Some(exit),
            },
            RegionOp::DivOrExit {
                dst,
                lhs,
                rhs,
                exit,
            } => match self.int(rhs) {
                0 | -1 => return Some(exit),
                divisor => self.set_int(dst, self.int(lhs) / divisor),
            },
            RegionOp::RemOrExit {
                dst,
                lhs,
                rhs,
                exit,
            } => match self.int(rhs) {
                0 | -1 => return Some(exit),
                divisor => self.set_int(dst, self.int(lhs) % divisor),
            },
            RegionOp::SignExtend32 { dst, src } => {
                self.set_int(dst, self.int(src) << 32 >> 32);
            }
            RegionOp::ZeroExtend32 { dst, src } => {
                self.set_int(dst, self.int(src) & 0xffff_ffff);
            }
            RegionOp::Float { op, dst, lhs, rhs } => {
                self.set_float(dst, float_result(op, self.float(lhs), self.float(rhs)));
            }
            #[expect(clippy::cast_precision_loss, reason = "rounding is the operation")]
            RegionOp::IntToFloat { dst, src } => self.set_float(dst, self.int(src) as f64),
            #[expect(
                clippy::cast_possible_truncation,
                reason = "truncating and clamping is the operation"
            )]
            RegionOp::FloatToInt { dst, src } => self.set_int(dst, self.float(src) as i64),
            RegionOp::Compare {
                cond,
                dst,
                lhs,
                rhs,
            } => {
                let holds = self.compare(cond, lhs, rhs);
                self.set_int(dst, i64::from(holds));
            }
            RegionOp::ExitIf { cond, exit } => {
                if self.int(cond) != 0 {
                    return Some(exit);
                }
            }
            RegionOp::ExitOutside {
                src,
                low,
                high,
                exit,
            } => {
                if !(low..=high).contains(&self.int(src)) {
                    return Some(exit);
                }
            }
            RegionOp::SpendFuel { amount, exit } => {
                match self.fuel.checked_sub(u64::from(amount)) {
                    Some(left) => self.fuel = left,
                    None => return Some(exit),
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FUEL: Slot = 0;

    fn block(ops: Vec<RegionOp>, end: Terminator) -> RegionBlock {
        RegionBlock { ops, end }
    }

    fn plan(variables: Vec<VarKind>, blocks: Vec<RegionBlock>) -> FrameRegionPlanV1 {
        FrameRegionPlanV1 {
            schema_version: FRAME_REGION_SCHEMA_V1,
            target: TargetId::LinuxX86_64V3,
            slots: 4,
            fuel_slot: FUEL,
            variables,
            blocks,
        }
    }

    /// `sum = 0; for (i = 0; i < frame[1]; i++) sum += i; frame[2] = sum`,
    /// two units of fuel a round; exit 7 when done, 9 without fuel.
    fn sum_loop() -> FrameRegionPlanV1 {
        use VarKind::Int;
        plan(
            vec![Int; 5],
            vec![
                block(
                    vec![
                        RegionOp::LoadSlot { dst: 0, slot: 1 },
                        RegionOp::IntConst { dst: 3, value: 1 },
                    ],
                    Terminator::Jump(1),
                ),
                block(
                    vec![RegionOp::Compare {
                        cond: Comparison::Less,
                        dst: 4,
                        lhs: 1,
                        rhs: 0,
                    }],
                    Terminator::Branch {
                        cond: 4,
                        then: 2,
                        otherwise: 3,
                    },
                ),
                block(
                    vec![
                        RegionOp::SpendFuel { amount: 2, exit: 4 },
                        RegionOp::Int {
                            op: IntOp::Add,
                            dst: 2,
                            lhs: 2,
                            rhs: 1,
                        },
                        RegionOp::Int {
                            op: IntOp::Add,
                            dst: 1,
                            lhs: 1,
                            rhs: 3,
                        },
                    ],
                    Terminator::Jump(1),
                ),
                block(
                    vec![RegionOp::StoreSlot { slot: 2, src: 2 }],
                    Terminator::Exit(7),
                ),
                block(
                    vec![RegionOp::StoreSlot { slot: 2, src: 2 }],
                    Terminator::Exit(9),
                ),
            ],
        )
    }

    fn refusal(plan: &FrameRegionPlanV1) -> Option<&'static str> {
        match plan.validate() {
            Err(ContractError::InvalidPlan(reason)) => Some(reason),
            _ => None,
        }
    }

    #[test]
    fn a_loop_ends_by_its_condition_or_without_fuel() -> Result<(), ContractError> {
        let plan = sum_loop();
        let mut frame = [1_000, 10, 0, 5];
        assert_eq!(plan.evaluate(&mut frame)?, 7);
        assert_eq!(frame, [980, 10, 45, 5]);
        // Three rounds are paid for; the fourth finds one unit, which stays.
        let mut frame = [7, 10, 0, 5];
        assert_eq!(plan.evaluate(&mut frame)?, 9);
        assert_eq!(frame, [1, 10, 3, 5]);
        assert!(plan.evaluate(&mut [0; 3]).is_err());
        Ok(())
    }

    #[test]
    fn a_loop_without_fuel_is_refused_on_every_way_round() {
        let mut free = sum_loop();
        free.blocks[2].ops.remove(0);
        assert_eq!(refusal(&free), Some("a loop spends no fuel"));

        // Fuel behind a side exit that goes round again does not count.
        let mut early = sum_loop();
        early.blocks[2]
            .ops
            .insert(0, RegionOp::ExitIf { cond: 4, exit: 1 });
        assert_eq!(refusal(&early), Some("a loop spends no fuel"));

        // Nor may the fuel step itself lead back into the loop.
        let mut itself = sum_loop();
        itself.blocks[2].ops[0] = RegionOp::SpendFuel { amount: 2, exit: 1 };
        assert_eq!(refusal(&itself), Some("a loop spends no fuel"));

        let mut nothing = sum_loop();
        nothing.blocks[2].ops[0] = RegionOp::SpendFuel { amount: 0, exit: 4 };
        assert_eq!(
            refusal(&nothing),
            Some("a fuel step must take at least one unit")
        );
    }

    #[test]
    fn indices_and_types_are_checked() {
        use VarKind::{Float, Int};
        let one = |op| plan(vec![Int, Float], vec![block(vec![op], Terminator::Exit(0))]);
        for (op, reason) in [
            (
                RegionOp::LoadSlot { dst: 0, slot: 4 },
                "slot is outside the frame",
            ),
            (
                RegionOp::StoreSlot { src: 0, slot: 4 },
                "slot is outside the frame",
            ),
            (
                RegionOp::LoadSlot { dst: 0, slot: FUEL },
                "the fuel slot cannot be read or written directly",
            ),
            (
                RegionOp::StoreSlot { src: 0, slot: FUEL },
                "the fuel slot cannot be read or written directly",
            ),
            (
                RegionOp::LoadSlot { dst: 2, slot: 1 },
                "variable is not declared",
            ),
            (
                RegionOp::Copy { dst: 0, src: 1 },
                "variable has the wrong type",
            ),
            (
                RegionOp::Compare {
                    cond: Comparison::Less,
                    dst: 0,
                    lhs: 0,
                    rhs: 1,
                },
                "variable has the wrong type",
            ),
            (
                RegionOp::ExitIf { cond: 1, exit: 0 },
                "variable has the wrong type",
            ),
            (
                RegionOp::ExitIf { cond: 0, exit: 1 },
                "block does not exist",
            ),
            (
                RegionOp::ExitOutside {
                    src: 0,
                    low: 1,
                    high: 0,
                    exit: 0,
                },
                "a range must not be empty",
            ),
        ] {
            assert_eq!(refusal(&one(op)), Some(reason), "{op:?}");
        }
        let mut outside = one(RegionOp::IntConst { dst: 0, value: 1 });
        outside.fuel_slot = 4;
        assert_eq!(refusal(&outside), Some("fuel slot is outside the frame"));
        outside.fuel_slot = 0;
        outside.blocks[0].end = Terminator::Jump(1);
        assert_eq!(refusal(&outside), Some("block does not exist"));
        outside.schema_version = 2;
        assert!(matches!(
            outside.validate(),
            Err(ContractError::UnsupportedSchema(2))
        ));
    }

    #[test]
    fn the_digest_names_the_plan() -> Result<(), ContractError> {
        let plan = sum_loop();
        let mut other = plan.clone();
        other.blocks[3].end = Terminator::Exit(8);
        assert_eq!(plan.canonical_hash()?, sum_loop().canonical_hash()?);
        assert_ne!(plan.canonical_hash()?, other.canonical_hash()?);
        Ok(())
    }
}
