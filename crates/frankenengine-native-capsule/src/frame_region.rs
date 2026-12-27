//! Lifecycle of compiled frame regions: validate, map, run, retire.

use crate::arch::x86_64::raw_invoke::invoke_frame_region;
use crate::platform::linux::executable_memory::ExecutableMemory;
use crate::validator::validate_frame_region;
use crate::{ActivationNonceRegistry, CapsuleError, host_supports_x86_64_v3, retirement_receipt};
use franken_native_capsule_worker::frame_region::FrameRegionCompilation;
use frankenengine_native_capsule_api::{
    ActivationAuthorizationV1, ActivationPhase, ActivationReceiptV1, RetirementReceiptV1,
};

/// A native function over one frame of 64-bit slots, ready to run.
pub struct FrameRegionCapsule {
    image: ExecutableMemory,
    entrypoint_offset: usize,
    slots: usize,
    fuel_slot: usize,
    activation_receipt: ActivationReceiptV1,
}

impl FrameRegionCapsule {
    /// Validates, maps, and enables what the pinned worker compiled.
    ///
    /// `authorization` is an input that the caller has verified, as for the
    /// fixed probe.
    ///
    /// # Errors
    ///
    /// Returns a typed error on contract, receipt, authorization, target,
    /// feature, replay, resource, mapping, or protection failure.
    pub fn activate(
        compilation: &FrameRegionCompilation,
        authorization: &ActivationAuthorizationV1,
        now_unix_ns: u64,
        nonce_registry: &mut ActivationNonceRegistry,
    ) -> Result<Self, CapsuleError> {
        let entrypoint_offset = validate_frame_region(compilation, authorization, now_unix_ns)?;
        if !host_supports_x86_64_v3() {
            return Err(CapsuleError::TargetFeaturesUnavailable);
        }
        nonce_registry.consume(authorization.nonce)?;
        let rco = compilation.rco();
        let image = ExecutableMemory::map(&rco.payload.code, authorization.executable_byte_budget)?;
        let activation_receipt = ActivationReceiptV1 {
            activation_id: authorization.canonical_hash()?,
            authorization_id: authorization.authorization_id,
            rco_sha256: rco.payload_sha256,
            final_image_sha256: image.image_sha256(),
            phase: ActivationPhase::EntryEnabled,
            profile: authorization.profile,
        };
        Ok(Self {
            image,
            entrypoint_offset,
            slots: usize::from(compilation.plan().slots),
            fuel_slot: usize::from(compilation.plan().fuel_slot),
            activation_receipt,
        })
    }

    pub(crate) fn image(&self) -> &ExecutableMemory {
        &self.image
    }

    pub(crate) fn entrypoint_offset(&self) -> usize {
        self.entrypoint_offset
    }

    pub(crate) fn slots(&self) -> usize {
        self.slots
    }

    pub(crate) fn fuel_slot(&self) -> usize {
        self.fuel_slot
    }

    /// Returns the proposal describing the enabled image.
    #[must_use]
    pub fn activation_receipt(&self) -> &ActivationReceiptV1 {
        &self.activation_receipt
    }

    /// Runs the region over the frame and returns the number of its exit.
    ///
    /// The run ends by the fuel in the plan's fuel slot at the latest.
    ///
    /// # Errors
    ///
    /// Returns a typed error, without running anything, if the frame does not
    /// have exactly the plan's number of slots, or has more fuel than a run
    /// may have.
    pub fn execute(&self, frame: &mut [u64]) -> Result<u64, CapsuleError> {
        Ok(invoke_frame_region(self, frame)?)
    }

    /// Zeroes and unmaps the code and returns the proposal for its refund.
    ///
    /// # Errors
    ///
    /// Returns a typed error for an invalid retirement epoch or a failed
    /// executable-memory protection, zeroing, or unmap transition.
    pub fn retire(self, retirement_epoch: u64) -> Result<RetirementReceiptV1, CapsuleError> {
        retirement_receipt(self.image, &self.activation_receipt, retirement_epoch)
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use super::*;
    use crate::validator::ValidationError;
    use crate::{FixedProbeInvokeError, FixedProbeMemoryError};
    use franken_native_capsule_worker::frame_region::compile_frame_region;
    use frankenengine_native_capsule_api::frame_region::{
        Comparison, FRAME_REGION_SCHEMA_V1, FloatOp, FrameRegionPlanV1, IntOp, MAX_REGION_FUEL,
        RegionBlock, RegionOp, Terminator, VarKind,
    };
    use frankenengine_native_capsule_api::{
        AuthorityProfile, CodeMode, CompileAuthorizationV1, CompileBudgetsV1, ExecutionProfile,
        FaultDomain, Hash32, OperatorMode, SandboxProfile, TargetId,
    };

    type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

    const PROFILE: ExecutionProfile = ExecutionProfile {
        code_mode: CodeMode::Jit,
        fault_domain: FaultDomain::EmbeddedProcess,
        authority_profile: AuthorityProfile::TrustedThroughput,
        sandbox_profile: SandboxProfile::None,
        operator_mode: OperatorMode::Preferred,
    };
    const INTS: [i64; 14] = [
        0,
        1,
        -1,
        2,
        -7,
        63,
        64,
        i64::MAX,
        i64::MIN,
        i64::MIN + 1,
        0x7fff_ffff,
        -0x8000_0000,
        0xffff_ffff,
        (1 << 53) + 1,
    ];
    const TWO_TO_63: f64 = 9_223_372_036_854_775_808.0;
    const FLOATS: [f64; 19] = [
        0.0,
        -0.0,
        1.0,
        -1.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,
        f64::MAX,
        9_007_199_254_740_993.0,
        9.3e18,
        -9.3e18,
        4_294_967_295.5,
        TWO_TO_63,
        -TWO_TO_63,
        TWO_TO_63 - 1024.0,
        -TWO_TO_63 - 2048.0,
        f64::from_bits(0xfff8_0000_0000_0123),
        f64::from_bits(0x7ff0_0000_0000_0001),
    ];

    fn authorize_compilation(plan: &FrameRegionPlanV1) -> TestResult<CompileAuthorizationV1> {
        Ok(CompileAuthorizationV1 {
            authorization_id: Hash32::of(b"compile-authorization"),
            plan_sha256: plan.canonical_hash()?,
            target: plan.target,
            profile: PROFILE,
            budgets: CompileBudgetsV1 {
                elapsed_ns: 60_000_000_000,
                transient_bytes: 128 * 1024 * 1024,
                output_bytes: 1024 * 1024,
            },
            policy_epoch: 1,
            security_epoch: 1,
            not_before_unix_ns: 1,
            expires_unix_ns: 3,
            nonce: Hash32::of(b"compile-nonce"),
        })
    }

    fn compile(plan: &FrameRegionPlanV1) -> TestResult<FrameRegionCompilation> {
        Ok(compile_frame_region(
            plan,
            &authorize_compilation(plan)?,
            2,
        )?)
    }

    fn authorize(compilation: &FrameRegionCompilation) -> TestResult<ActivationAuthorizationV1> {
        Ok(ActivationAuthorizationV1 {
            authorization_id: Hash32::of(b"activation-authorization"),
            compile_authorization_id: compilation.receipt().authorization_id,
            compile_receipt_sha256: compilation.receipt().canonical_hash()?,
            rco_sha256: compilation.rco().payload_sha256,
            target: compilation.rco().payload.target,
            profile: PROFILE,
            executable_byte_budget: 1024 * 1024,
            policy_epoch: 1,
            security_epoch: 1,
            not_before_unix_ns: 1,
            expires_unix_ns: 3,
            nonce: Hash32::of(b"activation-nonce"),
        })
    }

    fn activate(plan: &FrameRegionPlanV1) -> TestResult<FrameRegionCapsule> {
        let compilation = compile(plan)?;
        Ok(FrameRegionCapsule::activate(
            &compilation,
            &authorize(&compilation)?,
            2,
            &mut ActivationNonceRegistry::default(),
        )?)
    }

    /// Runs the plan both ways, with other data around the native frame, and
    /// returns the exit both took.
    fn agree(
        capsule: &FrameRegionCapsule,
        plan: &FrameRegionPlanV1,
        frame: &[u64],
    ) -> TestResult<u64> {
        const AROUND: u64 = 0xa5a5_5a5a_0ff0_f00f;
        let mut expected = frame.to_vec();
        let exit = u64::from(plan.evaluate(&mut expected)?);
        let mut native = vec![AROUND; 2];
        native.extend_from_slice(frame);
        native.extend([AROUND; 2]);
        let end = native.len() - 2;
        assert_eq!(
            capsule.execute(&mut native[2..end])?,
            exit,
            "{plan:?} {frame:?}"
        );
        assert_eq!(&native[2..end], expected, "{plan:?} {frame:?}");
        assert_eq!([&native[..2], &native[end..]].concat(), [AROUND; 4]);
        Ok(exit)
    }

    fn plan(slots: u16, variables: Vec<VarKind>, blocks: Vec<RegionBlock>) -> FrameRegionPlanV1 {
        FrameRegionPlanV1 {
            schema_version: FRAME_REGION_SCHEMA_V1,
            target: TargetId::LinuxX86_64V3,
            slots,
            fuel_slot: 0,
            variables,
            blocks,
        }
    }

    /// Loads variables 0 to 3 (two integers, two floats) from slots 1 to 4,
    /// runs `op`, and stores the variables. Exit 1, or 2 if `op` left early.
    fn one_operation(op: RegionOp) -> FrameRegionPlanV1 {
        use VarKind::{Float, Int};
        let slots = || (0..4).map(|var| (var, var + 1));
        let mut ops: Vec<_> = slots()
            .map(|(dst, slot)| RegionOp::LoadSlot { dst, slot })
            .collect();
        ops.push(op);
        let store = |number| RegionBlock {
            ops: slots()
                .map(|(src, slot)| RegionOp::StoreSlot { src, slot })
                .collect(),
            end: Terminator::Exit(number),
        };
        plan(
            5,
            vec![Int, Int, Float, Float],
            vec![
                RegionBlock {
                    ops,
                    end: Terminator::Jump(1),
                },
                store(1),
                store(2),
            ],
        )
    }

    const COMPARISONS: [Comparison; 6] = [
        Comparison::Equal,
        Comparison::NotEqual,
        Comparison::Less,
        Comparison::LessOrEqual,
        Comparison::Greater,
        Comparison::GreaterOrEqual,
    ];
    const INT_OPS: [IntOp; 8] = [
        IntOp::Add,
        IntOp::Sub,
        IntOp::And,
        IntOp::Or,
        IntOp::Xor,
        IntOp::ShiftLeft,
        IntOp::ShiftRight,
        IntOp::ShiftRightUnsigned,
    ];
    const FLOAT_OPS: [FloatOp; 4] = [FloatOp::Add, FloatOp::Sub, FloatOp::Mul, FloatOp::Div];

    #[test]
    fn every_operation_agrees_on_edge_values() -> TestResult {
        if !host_supports_x86_64_v3() {
            return Ok(());
        }
        let (dst, lhs, rhs, exit) = (0, 0, 1, 2);
        let mut operations = vec![
            RegionOp::MulOrExit {
                dst,
                lhs,
                rhs,
                exit,
            },
            RegionOp::DivOrExit {
                dst,
                lhs,
                rhs,
                exit,
            },
            RegionOp::RemOrExit {
                dst,
                lhs,
                rhs,
                exit,
            },
            RegionOp::SignExtend32 { dst: 1, src: 0 },
            RegionOp::ZeroExtend32 { dst: 1, src: 0 },
            RegionOp::IntToFloat { dst: 3, src: 0 },
            RegionOp::FloatToInt { dst: 1, src: 2 },
            RegionOp::Copy { dst: 1, src: 0 },
            RegionOp::Copy { dst: 3, src: 2 },
            RegionOp::ExitIf { cond: 0, exit: 2 },
            RegionOp::SpendFuel { amount: 5, exit: 2 },
            RegionOp::SpendFuel {
                amount: 1 << 30,
                exit,
            },
            RegionOp::SpendFuel {
                amount: u32::MAX,
                exit,
            },
            RegionOp::ExitOutside {
                src: 0,
                low: -1,
                high: 63,
                exit,
            },
            RegionOp::ExitOutside {
                src: 0,
                low: i64::MIN,
                high: i64::MAX,
                exit,
            },
            RegionOp::ExitOutside {
                src: 0,
                low: i64::MIN + 1,
                high: i64::MAX - 1,
                exit,
            },
        ];
        operations.extend(INT_OPS.map(|op| RegionOp::Int { op, dst, lhs, rhs }));
        operations.extend(FLOAT_OPS.map(|op| RegionOp::Float {
            op,
            dst: 2,
            lhs: 2,
            rhs: 3,
        }));
        for cond in COMPARISONS {
            operations.push(RegionOp::Compare {
                cond,
                dst,
                lhs,
                rhs,
            });
            operations.push(RegionOp::Compare {
                cond,
                dst,
                lhs: 2,
                rhs: 3,
            });
        }
        let fuel = [0, 1, 4, 5, 6, MAX_REGION_FUEL - 1, MAX_REGION_FUEL];
        let mut exits = [0_usize; 3];
        for op in operations {
            let plan = one_operation(op);
            let capsule = activate(&plan)?;
            for a in 0..FLOATS.len() {
                for b in 0..FLOATS.len() {
                    let frame = [
                        fuel[b % fuel.len()],
                        INTS[a % INTS.len()].cast_unsigned(),
                        INTS[b % INTS.len()].cast_unsigned(),
                        FLOATS[a].to_bits(),
                        FLOATS[b].to_bits(),
                    ];
                    exits[usize::try_from(agree(&capsule, &plan, &frame)?)?] += 1;
                }
            }
        }
        // Both ways out were taken; otherwise the comparison shows little.
        assert!(exits[1] > 1_000 && exits[2] > 100, "{exits:?}");
        Ok(())
    }

    /// `SplitMix64`: a fixed sequence for each seed.
    struct Numbers(u64);

    impl Numbers {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn below(&mut self, end: u16) -> u16 {
            u16::try_from(self.next() % u64::from(end)).unwrap_or(0)
        }

        fn pick<T: Copy>(&mut self, from: &[T]) -> T {
            from[usize::from(self.below(u16::try_from(from.len()).unwrap_or(1)))]
        }

        fn int(&mut self) -> i64 {
            match self.below(4) {
                0 => self.next().cast_signed(),
                1 => i64::from(self.below(100)) - 50,
                _ => self.pick(&INTS),
            }
        }

        fn float(&mut self) -> f64 {
            match self.below(4) {
                0 => f64::from_bits(self.next()),
                1 => f64::from(self.below(100)) / 4.0 - 12.0,
                _ => self.pick(&FLOATS),
            }
        }
    }

    const EACH: u16 = 5;
    /// The exits store the variables in the first of these. What the rest have
    /// at the end shows which stores ran before the exit.
    const DATA_SLOTS: u16 = 2 * EACH + 8;
    const BODY_BLOCKS: u16 = 6;
    const EXIT_BLOCKS: u16 = 3;

    /// Slot `number` of the data, around the slot of the fuel.
    fn data_slot(number: u16, fuel: u16) -> u16 {
        number + u16::from(number >= fuel)
    }

    fn random_operation(numbers: &mut Numbers, fuel: u16, exits: Range<u16>) -> RegionOp {
        // Variables 0..EACH are integers, the next EACH are floats.
        let mut int = || numbers.below(EACH);
        let (dst, lhs, rhs) = (int(), int(), int());
        let float = |var| var + EACH;
        let exit = exits.start + numbers.below(exits.end - exits.start);
        match numbers.below(20) {
            0 => RegionOp::IntConst {
                dst,
                value: numbers.int(),
            },
            1 => RegionOp::FloatConst {
                dst: float(dst),
                bits: numbers.float().to_bits(),
            },
            2 => RegionOp::Copy { dst, src: lhs },
            3 => RegionOp::Copy {
                dst: float(dst),
                src: float(lhs),
            },
            4 => RegionOp::LoadSlot {
                dst: numbers.below(2 * EACH),
                slot: data_slot(numbers.below(DATA_SLOTS), fuel),
            },
            5 => RegionOp::StoreSlot {
                src: numbers.below(2 * EACH),
                slot: data_slot(numbers.below(DATA_SLOTS), fuel),
            },
            6 => RegionOp::MulOrExit {
                dst,
                lhs,
                rhs,
                exit,
            },
            7 => RegionOp::DivOrExit {
                dst,
                lhs,
                rhs,
                exit,
            },
            8 => RegionOp::RemOrExit {
                dst,
                lhs,
                rhs,
                exit,
            },
            9 => RegionOp::SignExtend32 { dst, src: lhs },
            10 => RegionOp::ZeroExtend32 { dst, src: lhs },
            11 => RegionOp::Float {
                op: numbers.pick(&FLOAT_OPS),
                dst: float(dst),
                lhs: float(lhs),
                rhs: float(rhs),
            },
            12 => RegionOp::IntToFloat {
                dst: float(dst),
                src: lhs,
            },
            13 => RegionOp::FloatToInt {
                dst,
                src: float(lhs),
            },
            14 => {
                let side = if numbers.below(2) == 0 { 0 } else { EACH };
                RegionOp::Compare {
                    cond: numbers.pick(&COMPARISONS),
                    dst,
                    lhs: lhs + side,
                    rhs: rhs + side,
                }
            }
            15 => {
                let (a, b) = (numbers.int(), numbers.int());
                RegionOp::ExitOutside {
                    src: lhs,
                    low: a.min(b),
                    high: a.max(b),
                    exit,
                }
            }
            16 => RegionOp::ExitIf { cond: lhs, exit },
            _ => RegionOp::Int {
                op: numbers.pick(&INT_OPS),
                dst,
                lhs,
                rhs,
            },
        }
    }

    /// Blocks that spend fuel first and go on anywhere, blocks that do not and
    /// only go on further down, and blocks that store every variable and exit.
    fn random_plan(numbers: &mut Numbers) -> FrameRegionPlanV1 {
        let fuel = numbers.below(DATA_SLOTS + 1);
        let mut blocks = Vec::new();
        for index in 0..BODY_BLOCKS {
            let mut ops = Vec::new();
            let mut first = index + 1;
            if index == 0 || numbers.below(2) == 0 {
                ops.push(RegionOp::SpendFuel {
                    amount: 1 + u32::from(numbers.below(3)),
                    exit: BODY_BLOCKS + numbers.below(EXIT_BLOCKS),
                });
                first = 0;
            }
            for _ in 0..numbers.below(9) {
                // Mostly out, sometimes into another block.
                let exits = if numbers.below(4) == 0 {
                    first
                } else {
                    BODY_BLOCKS
                };
                ops.push(random_operation(
                    numbers,
                    fuel,
                    exits..BODY_BLOCKS + EXIT_BLOCKS,
                ));
            }
            let mut target = || first + numbers.below(BODY_BLOCKS + 1 - first);
            let (then, otherwise) = (target(), target());
            let end = if then == otherwise {
                Terminator::Jump(then)
            } else {
                Terminator::Branch {
                    cond: numbers.below(EACH),
                    then,
                    otherwise,
                }
            };
            blocks.push(RegionBlock { ops, end });
        }
        for number in 0..EXIT_BLOCKS {
            blocks.push(RegionBlock {
                ops: (0..2 * EACH)
                    .map(|src| RegionOp::StoreSlot {
                        src,
                        slot: data_slot(src, fuel),
                    })
                    .collect(),
                end: Terminator::Exit(number + 1),
            });
        }
        let kinds = [VarKind::Int, VarKind::Float];
        let variables = kinds.map(|kind| vec![kind; usize::from(EACH)]).concat();
        FrameRegionPlanV1 {
            fuel_slot: fuel,
            ..plan(1 + DATA_SLOTS, variables, blocks)
        }
    }

    #[test]
    fn random_plans_agree_with_the_evaluator() -> TestResult {
        if !host_supports_x86_64_v3() {
            return Ok(());
        }
        let mut exits = [0_usize; 4];
        for seed in 0..400 {
            let mut numbers = Numbers(seed);
            let plan = random_plan(&mut numbers);
            let capsule = activate(&plan)?;
            for _ in 0..12 {
                let mut frame: Vec<u64> = (0..DATA_SLOTS)
                    .map(|slot| {
                        if slot % (2 * EACH) < EACH {
                            numbers.int().cast_unsigned()
                        } else {
                            numbers.float().to_bits()
                        }
                    })
                    .collect();
                frame.insert(usize::from(plan.fuel_slot), u64::from(numbers.below(200)));
                exits[usize::try_from(agree(&capsule, &plan, &frame)?)?] += 1;
            }
        }
        assert!(exits[1..].iter().all(|count| *count > 500), "{exits:?}");
        Ok(())
    }

    #[test]
    fn wrong_frames_and_authorizations_run_nothing() -> TestResult {
        if !host_supports_x86_64_v3() {
            return Ok(());
        }
        let plan = one_operation(RegionOp::IntConst { dst: 0, value: 7 });
        let compilation = compile(&plan)?;
        let authorization = authorize(&compilation)?;
        let mut nonces = ActivationNonceRegistry::default();
        let mut activate = |authorization: &ActivationAuthorizationV1, now| {
            FrameRegionCapsule::activate(&compilation, authorization, now, &mut nonces)
        };

        let mut other_code = authorization.clone();
        other_code.rco_sha256 = Hash32::of(b"other");
        for (authorization, now) in [(&other_code, 2), (&authorization, 4)] {
            assert!(matches!(
                activate(authorization, now),
                Err(CapsuleError::Validation(
                    ValidationError::AuthorizationDenied
                ))
            ));
        }
        let mut small = authorization.clone();
        small.executable_byte_budget = 1;
        small.nonce = Hash32::of(b"small");
        assert!(matches!(
            activate(&small, 2),
            Err(CapsuleError::ExecutableMemory(
                FixedProbeMemoryError::ByteBudgetExceeded
            ))
        ));

        let capsule = activate(&authorization, 2)?;
        assert!(matches!(
            activate(&authorization, 2),
            Err(CapsuleError::ActivationNonceReused)
        ));
        for slots in [0, 4, 6] {
            let mut frame = vec![9; slots];
            assert!(matches!(
                capsule.execute(&mut frame),
                Err(CapsuleError::RawInvoke(FixedProbeInvokeError::FrameLength))
            ));
            assert_eq!(frame, vec![9; slots]);
        }
        let mut frame = [9; 5];
        frame[0] = MAX_REGION_FUEL + 1;
        assert!(matches!(
            capsule.execute(&mut frame),
            Err(CapsuleError::RawInvoke(FixedProbeInvokeError::FuelLimit))
        ));
        assert_eq!(frame, [MAX_REGION_FUEL + 1, 9, 9, 9, 9]);
        frame[0] = MAX_REGION_FUEL;
        assert_eq!(capsule.execute(&mut frame)?, 1);
        assert_eq!(frame[1], 7);

        let activation_id = capsule.activation_receipt().activation_id;
        assert_eq!(capsule.retire(3)?.activation_id, activation_id);
        Ok(())
    }

    #[test]
    fn a_compilation_needs_a_valid_authorization_for_its_plan() -> TestResult {
        let plan = one_operation(RegionOp::IntConst { dst: 0, value: 7 });
        let other = one_operation(RegionOp::IntConst { dst: 0, value: 8 });
        let authorization = authorize_compilation(&plan)?;
        assert!(compile_frame_region(&plan, &authorization, 2).is_ok());
        for (plan, now) in [(&plan, 0), (&plan, 4), (&other, 2)] {
            assert!(compile_frame_region(plan, &authorization, now).is_err());
        }
        let mut small = authorization;
        small.budgets.output_bytes = 1;
        assert!(compile_frame_region(&plan, &small, 2).is_err());
        Ok(())
    }

    #[test]
    fn a_region_without_variables_spends_all_its_fuel() -> TestResult {
        if !host_supports_x86_64_v3() {
            return Ok(());
        }
        let plan = plan(
            1,
            Vec::new(),
            vec![
                RegionBlock {
                    ops: vec![RegionOp::SpendFuel { amount: 3, exit: 1 }],
                    end: Terminator::Jump(0),
                },
                RegionBlock {
                    ops: Vec::new(),
                    end: Terminator::Exit(9),
                },
            ],
        );
        let capsule = activate(&plan)?;
        let mut frame = [3_000_002];
        assert_eq!(capsule.execute(&mut frame)?, 9);
        assert_eq!(frame, [2]);
        assert_eq!(agree(&capsule, &plan, &[7])?, 9);
        Ok(())
    }

    #[test]
    fn a_region_that_keeps_variables_on_the_stack_runs() -> TestResult {
        if !host_supports_x86_64_v3() {
            return Ok(());
        }
        // 250 live variables do not fit the registers: they need the stack.
        let count = 250_u16;
        let load = (0..count).map(|var| RegionOp::LoadSlot {
            dst: var,
            slot: var + 1,
        });
        let mix = (0..count).map(|var| RegionOp::Int {
            op: IntOp::Add,
            dst: var,
            lhs: var,
            rhs: (var + 77) % count,
        });
        let store = (0..count).map(|var| RegionOp::StoreSlot {
            src: var,
            slot: var + 1,
        });
        let plan = plan(
            count + 1,
            vec![VarKind::Int; usize::from(count)],
            vec![
                RegionBlock {
                    ops: load.collect(),
                    end: Terminator::Jump(1),
                },
                RegionBlock {
                    ops: std::iter::once(RegionOp::SpendFuel { amount: 1, exit: 2 })
                        .chain(mix)
                        .collect(),
                    end: Terminator::Jump(1),
                },
                RegionBlock {
                    ops: store.collect(),
                    end: Terminator::Exit(1),
                },
            ],
        );
        let capsule = activate(&plan)?;
        let frame: Vec<u64> = (0..=u64::from(count)).map(|slot| slot * 3 + 20).collect();
        assert_eq!(agree(&capsule, &plan, &frame)?, 1);
        Ok(())
    }
}
