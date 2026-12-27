//! Address-free structural validation of what the pinned worker compiled.

#[cfg(feature = "embedded-frame-regions")]
use franken_native_capsule_worker::frame_region::{
    FRAME_REGION_ENTRYPOINT, FRAME_REGION_UNSUPPORTED_METADATA, FrameRegionCompilation,
    frame_region_compiler_sha256,
};
#[cfg(feature = "embedded-fixed-probe")]
use franken_native_capsule_worker::{
    FIXED_PROBE_CODE_SHA256, FIXED_PROBE_MACHINE_CODE_V1, FixedRegionCompilation,
    compiler_identity_sha256,
};
#[cfg(feature = "embedded-fixed-probe")]
use frankenengine_native_capsule_api::{
    ActivationAuthorizationV1, AuthorityProfile, CodeMode, CompilationReceiptV1, FaultDomain,
    FixedRegionOperation, Hash32, OperatorMode, SandboxProfile, SignatureId, TargetId,
    canonical_metadata_bytes,
};
use frankenengine_native_capsule_api::{ContractError, SealedFixedProbeRcoV0};
#[cfg(feature = "embedded-fixed-probe")]
use std::collections::BTreeSet;
#[cfg(feature = "embedded-fixed-probe")]
use thiserror::Error;

#[cfg(feature = "embedded-fixed-probe")]
const FIXED_ENTRYPOINT_NAME: &str = "sum_to_exclusive_u64";
#[cfg(feature = "embedded-fixed-probe")]
const EXPECTED_UNSUPPORTED_METADATA: [&str; 2] = [
    "safepoint-stackmap-osr-deopt-not-applicable-to-fixed-leaf-probe-v1",
    "system-v-unwind-not-emitted-for-fixed-leaf-probe-v1",
];

/// Structurally validated fixed-probe RCO tied to opaque pinned-worker output.
///
/// Fields are crate-private so platform mapping cannot be reached with a
/// caller-constructed sealed envelope.
#[cfg(feature = "embedded-fixed-probe")]
pub(crate) struct ValidatedFixedProbeRco<'a> {
    rco: &'a SealedFixedProbeRcoV0,
    entrypoint_offset: usize,
    maximum_input: u64,
}

#[cfg(feature = "embedded-fixed-probe")]
impl ValidatedFixedProbeRco<'_> {
    pub(crate) fn code(&self) -> &[u8] {
        &self.rco.payload.code
    }

    pub(crate) fn entrypoint_offset(&self) -> usize {
        self.entrypoint_offset
    }

    pub(crate) fn maximum_input(&self) -> u64 {
        self.maximum_input
    }

    pub(crate) fn rco_sha256(&self) -> Hash32 {
        self.rco.payload_sha256
    }
}

/// Revalidates the safe RCO envelope before platform-specific admission.
///
/// # Errors
///
/// Returns a typed contract error when bounds, canonical encoding, or the
/// payload seal are invalid.
pub fn validate_sealed_rco(rco: &SealedFixedProbeRcoV0) -> Result<(), ContractError> {
    rco.verify_seal()
}

#[cfg(feature = "embedded-fixed-probe")]
pub(crate) fn validate_fixed_probe<'a>(
    compilation: &'a FixedRegionCompilation,
    authorization: &ActivationAuthorizationV1,
    now_unix_ns: u64,
) -> Result<ValidatedFixedProbeRco<'a>, ValidationError> {
    let plan = compilation.plan();
    let rco = compilation.rco();
    let receipt = compilation.receipt();

    plan.validate()?;
    rco.verify_seal()?;
    if !cfg!(all(target_os = "linux", target_arch = "x86_64"))
        || plan.target != TargetId::LinuxX86_64V3
        || rco.payload.target != plan.target
        || plan.operation != FixedRegionOperation::SumToExclusiveU64
        || rco.payload.plan_sha256 != plan.canonical_hash()?
        || rco.payload.compiler_sha256 != compiler_identity_sha256()
        || Hash32::of(&rco.payload.code) != FIXED_PROBE_CODE_SHA256
        || rco.payload.code.as_slice() != FIXED_PROBE_MACHINE_CODE_V1
    {
        return Err(ValidationError::TargetOrCompilerMismatch);
    }

    validate_receipt(rco, receipt)?;
    validate_activation_authorization(rco, receipt, authorization, now_unix_ns)?;
    validate_fixed_probe_payload(rco)?;

    let entrypoint_offset = usize::try_from(rco.payload.entrypoints[0].code_offset)
        .map_err(|_| ValidationError::InvalidFixedProbe("entrypoint offset overflow"))?;
    Ok(ValidatedFixedProbeRco {
        rco,
        entrypoint_offset,
        maximum_input: plan.maximum_input,
    })
}

/// Checks that a compiled frame region is what its plan, its receipt and the
/// authorization say. Returns the offset of its entrypoint.
///
/// Nothing here proves the machine code itself: that is the pinned worker's
/// part, and only the worker can make a [`FrameRegionCompilation`].
#[cfg(feature = "embedded-frame-regions")]
pub(crate) fn validate_frame_region(
    compilation: &FrameRegionCompilation,
    authorization: &ActivationAuthorizationV1,
    now_unix_ns: u64,
) -> Result<usize, ValidationError> {
    let plan = compilation.plan();
    let rco = compilation.rco();
    let payload = &rco.payload;

    let plan_sha256 = plan.canonical_hash()?;
    rco.verify_seal()?;
    if !cfg!(all(target_os = "linux", target_arch = "x86_64"))
        || plan.target != TargetId::LinuxX86_64V3
        || payload.target != plan.target
        || payload.plan_sha256 != plan_sha256
        || payload.compiler_sha256 != frame_region_compiler_sha256()
    {
        return Err(ValidationError::TargetOrCompilerMismatch);
    }
    validate_receipt(rco, compilation.receipt())?;
    validate_activation_authorization(rco, compilation.receipt(), authorization, now_unix_ns)?;

    if !payload.rodata.is_empty()
        || !payload.relocations.is_empty()
        || !payload.metadata.leaf_without_gc_or_helpers
        || payload.metadata.unsupported_classes != FRAME_REGION_UNSUPPORTED_METADATA
    {
        return Err(ValidationError::InvalidFrameRegion(
            "code is not a leaf function without relocations",
        ));
    }
    let [entrypoint] = payload.entrypoints.as_slice() else {
        return Err(ValidationError::InvalidFrameRegion(
            "code must have one entrypoint",
        ));
    };
    if entrypoint.name != FRAME_REGION_ENTRYPOINT
        || entrypoint.code_offset != 0
        || entrypoint.signature != SignatureId::FrameAndBuffersToU64
    {
        return Err(ValidationError::InvalidFrameRegion(
            "entrypoint contract mismatch",
        ));
    }
    Ok(0)
}

#[cfg(feature = "embedded-fixed-probe")]
fn validate_receipt(
    rco: &SealedFixedProbeRcoV0,
    receipt: &CompilationReceiptV1,
) -> Result<(), ValidationError> {
    if receipt.plan_sha256 != rco.payload.plan_sha256
        || receipt.rco_sha256 != rco.payload_sha256
        || receipt.transcript_sha256 != rco.payload.transcript_sha256
        || receipt.resources != rco.payload.resources
    {
        return Err(ValidationError::ReceiptMismatch);
    }
    Ok(())
}

#[cfg(feature = "embedded-fixed-probe")]
fn validate_activation_authorization(
    rco: &SealedFixedProbeRcoV0,
    receipt: &CompilationReceiptV1,
    authorization: &ActivationAuthorizationV1,
    now_unix_ns: u64,
) -> Result<(), ValidationError> {
    if authorization.authorization_id == Hash32::default()
        || authorization.nonce == Hash32::default()
        || authorization.compile_authorization_id != receipt.authorization_id
        || authorization.compile_receipt_sha256 != receipt.canonical_hash()?
        || authorization.rco_sha256 != rco.payload_sha256
        || authorization.target != rco.payload.target
        || authorization.profile != receipt.profile
        || authorization.profile.code_mode != CodeMode::Jit
        || authorization.profile.fault_domain != FaultDomain::EmbeddedProcess
        || authorization.profile.authority_profile != AuthorityProfile::TrustedThroughput
        || authorization.profile.sandbox_profile != SandboxProfile::None
        || authorization.profile.operator_mode == OperatorMode::Disabled
        || authorization.executable_byte_budget == 0
        || authorization.policy_epoch == 0
        || authorization.security_epoch == 0
        || authorization.not_before_unix_ns > authorization.expires_unix_ns
        || now_unix_ns < authorization.not_before_unix_ns
        || now_unix_ns > authorization.expires_unix_ns
    {
        return Err(ValidationError::AuthorizationDenied);
    }
    Ok(())
}

#[cfg(feature = "embedded-fixed-probe")]
fn validate_fixed_probe_payload(rco: &SealedFixedProbeRcoV0) -> Result<(), ValidationError> {
    let payload = &rco.payload;
    if !payload.rodata.is_empty() || !payload.relocations.is_empty() {
        return Err(ValidationError::InvalidFixedProbe(
            "fixed probe must not contain rodata or relocations",
        ));
    }
    if payload.entrypoints.len() != 1
        || payload.entrypoints[0].name != FIXED_ENTRYPOINT_NAME
        || payload.entrypoints[0].code_offset != 0
        || payload.entrypoints[0].signature != SignatureId::U64ToU64
    {
        return Err(ValidationError::InvalidFixedProbe(
            "fixed probe entrypoint contract mismatch",
        ));
    }
    if !payload.metadata.leaf_without_gc_or_helpers || !payload.metadata.trap_offsets.is_empty() {
        return Err(ValidationError::InvalidFixedProbe(
            "fixed probe metadata is not leaf-only",
        ));
    }

    let expected_unsupported: BTreeSet<_> = EXPECTED_UNSUPPORTED_METADATA.into_iter().collect();
    let actual_unsupported: BTreeSet<_> = payload
        .metadata
        .unsupported_classes
        .iter()
        .map(String::as_str)
        .collect();
    if actual_unsupported != expected_unsupported
        || actual_unsupported.len() != payload.metadata.unsupported_classes.len()
    {
        return Err(ValidationError::InvalidFixedProbe(
            "fixed probe unsupported-metadata declaration mismatch",
        ));
    }

    let mut unique_branch_targets = BTreeSet::new();
    for target in &payload.metadata.branch_targets {
        let target = usize::try_from(*target)
            .map_err(|_| ValidationError::InvalidFixedProbe("branch target overflow"))?;
        if target >= payload.code.len() || !unique_branch_targets.insert(target) {
            return Err(ValidationError::InvalidFixedProbe(
                "branch target is duplicate or outside code",
            ));
        }
    }

    let executable_bytes = u64::try_from(payload.code.len())
        .map_err(|_| ValidationError::InvalidFixedProbe("code length overflow"))?;
    let metadata_bytes = canonical_metadata_bytes(&payload.entrypoints, &payload.metadata)?;
    if payload.resources.executable_bytes != executable_bytes
        || payload.resources.rodata_bytes != 0
        || payload.resources.metadata_bytes != metadata_bytes
        || payload.resources.compile_cpu_ns.is_some()
        || payload.resources.compile_peak_bytes.is_some()
    {
        return Err(ValidationError::InvalidFixedProbe(
            "fixed probe resource estimate mismatch",
        ));
    }
    Ok(())
}

/// Fail-closed fixed-probe validation errors.
#[derive(Debug, Error)]
#[cfg(feature = "embedded-fixed-probe")]
pub enum ValidationError {
    /// Safe contract or canonical encoding validation failed.
    #[error("contract validation failed: {0}")]
    Contract(#[from] ContractError),
    /// Target, plan, or pinned compiler identity did not match.
    #[error("target, plan, or pinned compiler identity mismatch")]
    TargetOrCompilerMismatch,
    /// Worker receipt did not bind the exact sealed output.
    #[error("compilation receipt mismatch")]
    ReceiptMismatch,
    /// Activation authorization was stale, incomplete, or mismatched.
    #[error("activation authorization denied")]
    AuthorizationDenied,
    /// Fixed-probe structure was outside the narrow admitted subset.
    #[error("invalid fixed probe: {0}")]
    InvalidFixedProbe(&'static str),
    /// Frame-region structure was outside the admitted subset.
    #[cfg(feature = "embedded-frame-regions")]
    #[error("invalid frame region: {0}")]
    InvalidFrameRegion(&'static str),
}

#[cfg(all(test, feature = "embedded-fixed-probe"))]
mod tests {
    use super::*;
    use franken_native_capsule_worker::compile_fixed_region;
    use frankenengine_native_capsule_api::{
        AuthorityProfile, CodeMode, CompileAuthorizationV1, CompileBudgetsV1, EntrypointV1,
        ExecutionProfile, FIXED_CRANELIFT_LOWERING_V1, FIXED_NRP_SCHEMA_V0, FaultDomain,
        FixedNativeRegionPlanV0, FixedRegionOperation, OperatorMode, RelocationKind,
        RelocationTarget, RelocationV1, SUM_TO_EXCLUSIVE_SEMANTICS_V1, SandboxProfile,
    };

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn compilation() -> Result<FixedRegionCompilation, franken_native_capsule_worker::WorkerError> {
        let plan = FixedNativeRegionPlanV0 {
            schema_version: FIXED_NRP_SCHEMA_V0,
            target: TargetId::LinuxX86_64V3,
            operation: FixedRegionOperation::SumToExclusiveU64,
            maximum_input: 1_000,
            semantics_sha256: Hash32::of(SUM_TO_EXCLUSIVE_SEMANTICS_V1),
            lowering_sha256: Hash32::of(FIXED_CRANELIFT_LOWERING_V1),
        };
        let authorization = CompileAuthorizationV1 {
            authorization_id: Hash32::of(b"validator-compile-authorization"),
            plan_sha256: plan.canonical_hash()?,
            target: plan.target,
            profile: ExecutionProfile {
                code_mode: CodeMode::Jit,
                fault_domain: FaultDomain::EmbeddedProcess,
                authority_profile: AuthorityProfile::TrustedThroughput,
                sandbox_profile: SandboxProfile::None,
                operator_mode: OperatorMode::Preferred,
            },
            budgets: CompileBudgetsV1 {
                elapsed_ns: 10_000_000_000,
                transient_bytes: 128 * 1024 * 1024,
                output_bytes: 1024 * 1024,
            },
            policy_epoch: 1,
            security_epoch: 1,
            not_before_unix_ns: 1,
            expires_unix_ns: 3,
            nonce: Hash32::of(b"validator-compile-nonce"),
        };
        compile_fixed_region(&plan, &authorization, 2)
    }

    #[test]
    fn fixed_payload_rejects_relocation_entry_metadata_and_resource_drift() -> TestResult {
        if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            return Ok(());
        }
        let compilation = compilation()?;

        let mut relocated = compilation.rco().payload.clone();
        relocated.relocations.push(RelocationV1 {
            code_offset: 0,
            kind: RelocationKind::Absolute64,
            target: RelocationTarget::CodeOffset(0),
            addend: 0,
        });
        let relocated = relocated.seal()?;
        assert!(matches!(
            validate_fixed_probe_payload(&relocated),
            Err(ValidationError::InvalidFixedProbe(_))
        ));

        let mut wrong_entry = compilation.rco().payload.clone();
        wrong_entry.entrypoints = vec![EntrypointV1 {
            name: "wrong".to_owned(),
            code_offset: 0,
            signature: SignatureId::U64ToU64,
        }];
        wrong_entry.resources.metadata_bytes =
            canonical_metadata_bytes(&wrong_entry.entrypoints, &wrong_entry.metadata)?;
        let wrong_entry = wrong_entry.seal()?;
        assert!(matches!(
            validate_fixed_probe_payload(&wrong_entry),
            Err(ValidationError::InvalidFixedProbe(_))
        ));

        let mut duplicate_branch = compilation.rco().payload.clone();
        duplicate_branch.metadata.branch_targets = vec![0, 0];
        duplicate_branch.resources.metadata_bytes =
            canonical_metadata_bytes(&duplicate_branch.entrypoints, &duplicate_branch.metadata)?;
        let duplicate_branch = duplicate_branch.seal()?;
        assert!(matches!(
            validate_fixed_probe_payload(&duplicate_branch),
            Err(ValidationError::InvalidFixedProbe(_))
        ));

        let mut wrong_resources = compilation.rco().payload.clone();
        wrong_resources.resources.executable_bytes =
            wrong_resources.resources.executable_bytes.saturating_add(1);
        assert!(matches!(
            wrong_resources.seal(),
            Err(ContractError::InvalidRco(
                "section resource accounting mismatch"
            ))
        ));
        Ok(())
    }
}
