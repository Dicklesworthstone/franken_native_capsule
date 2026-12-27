#![deny(unsafe_code)]
//! Native capsule runtime mechanisms.
//!
//! The crate denies unsafe by default. ADR-0010 permits narrowly reviewed
//! exceptions only inside the architecture raw-invocation and platform
//! mechanism modules explicitly annotated below.

#[cfg(feature = "embedded-frame-regions")]
pub mod frame_region;
pub mod validator;

#[cfg(feature = "embedded-fixed-probe")]
use franken_native_capsule_worker::FixedRegionCompilation;
#[cfg(feature = "embedded-fixed-probe")]
use frankenengine_native_capsule_api::{
    ActivationAuthorizationV1, ActivationPhase, ActivationReceiptV1, Hash32, RetirementReceiptV1,
};
#[cfg(feature = "embedded-fixed-probe")]
use std::collections::BTreeSet;
#[cfg(feature = "embedded-fixed-probe")]
use thiserror::Error;

#[cfg(feature = "embedded-fixed-probe")]
mod arch {
    pub(crate) mod x86_64 {
        #[allow(unsafe_code)]
        pub(crate) mod raw_invoke;
    }
}

#[cfg(feature = "embedded-fixed-probe")]
mod platform {
    pub(crate) mod linux {
        #[allow(unsafe_code)]
        pub(crate) mod executable_memory;
    }
}

#[cfg(feature = "embedded-fixed-probe")]
use arch::x86_64::raw_invoke::{RawInvokeError, invoke_fixed_probe};
#[cfg(feature = "embedded-fixed-probe")]
use platform::linux::executable_memory::{ExecutableMemory, ExecutableMemoryError};
#[cfg(feature = "embedded-fixed-probe")]
use validator::{ValidationError, validate_fixed_probe};

#[cfg(feature = "embedded-fixed-probe")]
pub use arch::x86_64::raw_invoke::RawInvokeError as FixedProbeInvokeError;
#[cfg(feature = "embedded-fixed-probe")]
pub use platform::linux::executable_memory::ExecutableMemoryError as FixedProbeMemoryError;

/// Caller-owned replay guard for bring-up activation nonces.
///
/// Each instance defines a separate replay domain. Production routing still
/// requires the ADR's externally owned durable nonce and signature verifier.
/// This bounded registry prevents accidental reuse within one fixed-probe
/// context without pretending to be that control plane.
#[derive(Debug, Default)]
#[cfg(feature = "embedded-fixed-probe")]
pub struct ActivationNonceRegistry {
    consumed: BTreeSet<Hash32>,
}

#[cfg(feature = "embedded-fixed-probe")]
impl ActivationNonceRegistry {
    fn consume(&mut self, nonce: Hash32) -> Result<(), CapsuleError> {
        if nonce == Hash32::default() || !self.consumed.insert(nonce) {
            return Err(CapsuleError::ActivationNonceReused);
        }
        Ok(())
    }
}

/// Activated fixed native probe produced by the opaque pinned worker path.
///
/// This is deliberately not a generic RCO loader. It admits one fixed,
/// non-JavaScript, leaf signature and carries no product routing API.
#[cfg(feature = "embedded-fixed-probe")]
pub struct FixedProbeCapsule {
    image: ExecutableMemory,
    entrypoint_offset: usize,
    maximum_input: u64,
    activation_receipt: ActivationReceiptV1,
}

#[cfg(feature = "embedded-fixed-probe")]
impl FixedProbeCapsule {
    /// Validates, maps, and enables a fixed-probe worker output.
    ///
    /// `authorization` is an externally verified proposal in this bring-up
    /// API; the capsule validates all bindings but does not own an issuer key.
    ///
    /// # Errors
    ///
    /// Returns a typed error on contract, receipt, authorization, target,
    /// feature, replay, resource, mapping, or protection failure.
    pub fn activate(
        compilation: &FixedRegionCompilation,
        authorization: &ActivationAuthorizationV1,
        now_unix_ns: u64,
        nonce_registry: &mut ActivationNonceRegistry,
    ) -> Result<Self, CapsuleError> {
        let validated = validate_fixed_probe(compilation, authorization, now_unix_ns)?;
        if !host_supports_x86_64_v3() {
            return Err(CapsuleError::TargetFeaturesUnavailable);
        }
        nonce_registry.consume(authorization.nonce)?;
        let image = ExecutableMemory::map(validated.code(), authorization.executable_byte_budget)?;
        let activation_receipt = ActivationReceiptV1 {
            activation_id: authorization.canonical_hash()?,
            authorization_id: authorization.authorization_id,
            rco_sha256: validated.rco_sha256(),
            final_image_sha256: image.image_sha256(),
            phase: ActivationPhase::EntryEnabled,
            profile: authorization.profile,
        };
        Ok(Self {
            image,
            entrypoint_offset: validated.entrypoint_offset(),
            maximum_input: validated.maximum_input(),
            activation_receipt,
        })
    }

    /// Returns the proposal describing the exact enabled fixed-probe image.
    #[must_use]
    pub fn activation_receipt(&self) -> &ActivationReceiptV1 {
        &self.activation_receipt
    }

    /// Executes the exact fixed probe after enforcing its input ceiling.
    ///
    /// # Errors
    ///
    /// Returns a typed error when input exceeds the NRP limit or the validated
    /// entrypoint is unavailable before native entry.
    pub fn execute(&self, input: u64) -> Result<u64, CapsuleError> {
        if input > self.maximum_input {
            return Err(CapsuleError::InputLimitExceeded);
        }
        Ok(invoke_fixed_probe(
            &self.image,
            self.entrypoint_offset,
            input,
        )?)
    }

    /// Removes entry, zeroes the mapping, unmaps it, and returns a proposal
    /// binding the reclaimed executable-byte reservation.
    ///
    /// # Errors
    ///
    /// Returns a typed error for an invalid retirement epoch or a failed
    /// executable-memory protection, zeroing, or unmap transition.
    pub fn retire(self, retirement_epoch: u64) -> Result<RetirementReceiptV1, CapsuleError> {
        retirement_receipt(self.image, &self.activation_receipt, retirement_epoch)
    }

    #[cfg(test)]
    fn mapping_range(&self) -> (usize, usize) {
        (self.image.executable_address(), self.image.executable_len())
    }
}

#[cfg(feature = "embedded-fixed-probe")]
fn retirement_receipt(
    image: ExecutableMemory,
    activation: &ActivationReceiptV1,
    retirement_epoch: u64,
) -> Result<RetirementReceiptV1, CapsuleError> {
    if retirement_epoch == 0 {
        return Err(CapsuleError::InvalidRetirementEpoch);
    }
    let refunded_executable_bytes = image.retire()?;
    Ok(RetirementReceiptV1 {
        activation_id: activation.activation_id,
        final_image_sha256: activation.final_image_sha256,
        retirement_epoch,
        refunded_executable_bytes,
    })
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[cfg(feature = "embedded-fixed-probe")]
fn host_supports_x86_64_v3() -> bool {
    std::is_x86_feature_detected!("sse3")
        && std::is_x86_feature_detected!("ssse3")
        && std::is_x86_feature_detected!("sse4.1")
        && std::is_x86_feature_detected!("sse4.2")
        && std::is_x86_feature_detected!("popcnt")
        && std::is_x86_feature_detected!("cmpxchg16b")
        && std::is_x86_feature_detected!("avx")
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("bmi1")
        && std::is_x86_feature_detected!("bmi2")
        && std::is_x86_feature_detected!("f16c")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("lzcnt")
        && std::is_x86_feature_detected!("movbe")
        && std::is_x86_feature_detected!("xsave")
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
#[cfg(feature = "embedded-fixed-probe")]
fn host_supports_x86_64_v3() -> bool {
    false
}

/// Typed failures for the activation lifecycle.
#[derive(Debug, Error)]
#[cfg(feature = "embedded-fixed-probe")]
pub enum CapsuleError {
    /// Structural, authorization, target, or receipt validation failed.
    #[error("validation failed: {0}")]
    Validation(#[from] ValidationError),
    /// The host lacks the complete required x86-64-v3 feature baseline.
    #[error("x86-64-v3 target features are unavailable")]
    TargetFeaturesUnavailable,
    /// The activation nonce was empty or already consumed by the supplied registry.
    #[error("activation nonce is empty or already consumed")]
    ActivationNonceReused,
    /// Executable mapping, protection, or retirement failed.
    #[error("executable-memory lifecycle failed: {0}")]
    ExecutableMemory(#[from] ExecutableMemoryError),
    /// Raw entry failed before invocation.
    #[error("raw invocation failed: {0}")]
    RawInvoke(#[from] RawInvokeError),
    /// Invocation exceeded the exact NRP input ceiling.
    #[error("fixed-probe input ceiling exceeded")]
    InputLimitExceeded,
    /// Retirement epochs are positive and externally monotonic.
    #[error("retirement epoch must be positive")]
    InvalidRetirementEpoch,
    /// Canonical receipt encoding failed.
    #[error("contract encoding failed: {0}")]
    Contract(#[from] frankenengine_native_capsule_api::ContractError),
}

#[cfg(all(test, feature = "embedded-fixed-probe"))]
mod tests {
    use super::*;
    use franken_native_capsule_worker::compile_fixed_region;
    use frankenengine_native_capsule_api::{
        AuthorityProfile, CodeMode, CompileAuthorizationV1, CompileBudgetsV1, ExecutionProfile,
        FIXED_CRANELIFT_LOWERING_V1, FIXED_NRP_SCHEMA_V0, FaultDomain, FixedNativeRegionPlanV0,
        FixedRegionOperation, OperatorMode, SUM_TO_EXCLUSIVE_SEMANTICS_V1, SandboxProfile,
        TargetId,
    };

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn profile() -> ExecutionProfile {
        ExecutionProfile {
            code_mode: CodeMode::Jit,
            fault_domain: FaultDomain::EmbeddedProcess,
            authority_profile: AuthorityProfile::TrustedThroughput,
            sandbox_profile: SandboxProfile::None,
            operator_mode: OperatorMode::Preferred,
        }
    }

    fn plan() -> FixedNativeRegionPlanV0 {
        FixedNativeRegionPlanV0 {
            schema_version: FIXED_NRP_SCHEMA_V0,
            target: TargetId::LinuxX86_64V3,
            operation: FixedRegionOperation::SumToExclusiveU64,
            maximum_input: 100_000,
            semantics_sha256: Hash32::of(SUM_TO_EXCLUSIVE_SEMANTICS_V1),
            lowering_sha256: Hash32::of(FIXED_CRANELIFT_LOWERING_V1),
        }
    }

    fn compilation() -> Result<FixedRegionCompilation, franken_native_capsule_worker::WorkerError> {
        let plan = plan();
        let compile_authorization = CompileAuthorizationV1 {
            authorization_id: Hash32::of(b"compile-authorization-v1"),
            plan_sha256: plan.canonical_hash()?,
            target: plan.target,
            profile: profile(),
            budgets: CompileBudgetsV1 {
                elapsed_ns: 10_000_000_000,
                transient_bytes: 128 * 1024 * 1024,
                output_bytes: 1024 * 1024,
            },
            policy_epoch: 7,
            security_epoch: 11,
            not_before_unix_ns: 1,
            expires_unix_ns: 3,
            nonce: Hash32::of(b"compile-nonce-v1"),
        };
        compile_fixed_region(&plan, &compile_authorization, 2)
    }

    fn activation_authorization(
        compilation: &FixedRegionCompilation,
    ) -> Result<ActivationAuthorizationV1, frankenengine_native_capsule_api::ContractError> {
        Ok(ActivationAuthorizationV1 {
            authorization_id: Hash32::of(b"activation-authorization-v1"),
            compile_authorization_id: compilation.receipt().authorization_id,
            compile_receipt_sha256: compilation.receipt().canonical_hash()?,
            rco_sha256: compilation.rco().payload_sha256,
            target: compilation.rco().payload.target,
            profile: profile(),
            executable_byte_budget: 1024 * 1024,
            policy_epoch: 7,
            security_epoch: 11,
            not_before_unix_ns: 1,
            expires_unix_ns: 3,
            nonce: Hash32::of(b"activation-nonce-v1"),
        })
    }

    fn wrapping_sum_to_exclusive(input: u64) -> u64 {
        (0..input).fold(0_u64, u64::wrapping_add)
    }

    #[test]
    fn fixed_probe_is_correct_rx_only_bounded_and_retired() -> TestResult {
        if !host_supports_x86_64_v3() {
            return Ok(());
        }
        let compilation = compilation()?;
        let authorization = activation_authorization(&compilation)?;
        let mut nonces = ActivationNonceRegistry::default();
        let capsule = FixedProbeCapsule::activate(&compilation, &authorization, 2, &mut nonces)?;

        let (address, mapped_len) = capsule.mapping_range();
        let permissions = mapping_permissions(address).unwrap_or_else(|| "missing".to_owned());
        assert!(permissions.starts_with("r-x"), "permissions={permissions}");
        assert!(!permissions.contains('w'), "permissions={permissions}");
        let leading_guard = address.saturating_sub(1);
        let trailing_guard = address.saturating_add(mapped_len);
        assert_eq!(mapping_permissions(leading_guard).as_deref(), Some("---p"));
        assert_eq!(mapping_permissions(trailing_guard).as_deref(), Some("---p"));

        for input in [0, 1, 2, 10, 1_000, compilation.plan().maximum_input] {
            let actual = capsule.execute(input)?;
            assert_eq!(actual, wrapping_sum_to_exclusive(input));
        }
        assert!(matches!(
            capsule.execute(compilation.plan().maximum_input + 1),
            Err(CapsuleError::InputLimitExceeded)
        ));

        let activation_id = capsule.activation_receipt().activation_id;
        let retirement = capsule.retire(12)?;
        assert_eq!(retirement.activation_id, activation_id);
        assert_eq!(retirement.refunded_executable_bytes, mapped_len as u64);
        assert!(mapping_permissions(address).is_none());

        let mut drop_authorization = activation_authorization(&compilation)?;
        drop_authorization.nonce = Hash32::of(b"drop-cleanup-nonce");
        let dropped =
            FixedProbeCapsule::activate(&compilation, &drop_authorization, 2, &mut nonces)?;
        let (dropped_address, _) = dropped.mapping_range();
        drop(dropped);
        assert!(mapping_permissions(dropped_address).is_none());
        Ok(())
    }

    #[test]
    fn activation_refuses_mismatch_replay_and_underbudget() -> TestResult {
        if !host_supports_x86_64_v3() {
            return Ok(());
        }
        let compilation = compilation()?;
        let authorization = activation_authorization(&compilation)?;

        let mut mismatched = authorization.clone();
        mismatched.rco_sha256 = Hash32::of(b"wrong-rco");
        assert!(matches!(
            FixedProbeCapsule::activate(
                &compilation,
                &mismatched,
                2,
                &mut ActivationNonceRegistry::default()
            ),
            Err(CapsuleError::Validation(
                ValidationError::AuthorizationDenied
            ))
        ));

        let mut nonces = ActivationNonceRegistry::default();
        let first = FixedProbeCapsule::activate(&compilation, &authorization, 2, &mut nonces)?;
        assert!(matches!(
            FixedProbeCapsule::activate(&compilation, &authorization, 2, &mut nonces),
            Err(CapsuleError::ActivationNonceReused)
        ));
        first.retire(12)?;

        let mut underbudget = activation_authorization(&compilation)?;
        underbudget.nonce = Hash32::of(b"underbudget-nonce");
        underbudget.executable_byte_budget = 1;
        assert!(matches!(
            FixedProbeCapsule::activate(
                &compilation,
                &underbudget,
                2,
                &mut ActivationNonceRegistry::default()
            ),
            Err(CapsuleError::ExecutableMemory(
                ExecutableMemoryError::ByteBudgetExceeded
            ))
        ));
        Ok(())
    }

    fn mapping_permissions(address: usize) -> Option<String> {
        let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
        for line in maps.lines() {
            let mut fields = line.split_whitespace();
            let range = fields.next()?;
            let permissions = fields.next()?;
            let (start, end) = range.split_once('-')?;
            let start = usize::from_str_radix(start, 16).ok()?;
            let end = usize::from_str_radix(end, 16).ok()?;
            if (start..end).contains(&address) {
                return Some(permissions.to_owned());
            }
        }
        None
    }
}
