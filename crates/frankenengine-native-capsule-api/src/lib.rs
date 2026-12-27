#![forbid(unsafe_code)]
//! Safe, versioned contracts shared by `FrankenEngine` and the native capsule.
//!
//! These types contain no JavaScript values or policy decisions. They describe
//! machine-free native-region input, address-free compiler output, explicit
//! execution profiles, and lifecycle receipts.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use thiserror::Error;

pub mod frame_region;

/// Current wire major version.
pub const WIRE_MAJOR_V1: u16 = 1;
/// Current wire minor version. Minor zero is the supported N-1 peer.
pub const WIRE_MINOR_CURRENT: u16 = 1;
/// Oldest supported wire minor version.
pub const WIRE_MINOR_MINIMUM: u16 = 0;
/// Provisional RCO schema of the fixed probe and of frame regions.
pub const FIXED_RCO_SCHEMA_V0: u16 = 0;
/// Provisional native-region-plan schema for the non-production fixed probe.
pub const FIXED_NRP_SCHEMA_V0: u16 = 0;
/// Maximum encoded control message, including the envelope.
pub const MAX_WIRE_MESSAGE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum code bytes admitted by the provisional v0 fixed-probe contract.
pub const MAX_RCO_CODE_BYTES: usize = 8 * 1024 * 1024;
/// Maximum read-only data bytes admitted by the provisional v0 contract.
pub const MAX_RCO_RODATA_BYTES: usize = 8 * 1024 * 1024;
/// Maximum relocation records admitted by the provisional v0 contract.
pub const MAX_RCO_RELOCATIONS: usize = 65_536;
/// Maximum entrypoints admitted by the provisional v0 contract.
pub const MAX_RCO_ENTRYPOINTS: usize = 4_096;
/// Maximum loop iterations admitted by the provisional fixed probe.
pub const MAX_FIXED_PROBE_INPUT: u64 = 1_000_000;
/// Canonical semantic contract bytes for the v1 sum probe.
pub const SUM_TO_EXCLUSIVE_SEMANTICS_V1: &[u8] = b"sum-to-exclusive-u64-v1";
/// Canonical lowering contract bytes for the v1 sum probe.
pub const FIXED_CRANELIFT_LOWERING_V1: &[u8] = b"fixed-cranelift-lowering-v1";

const WIRE_MAGIC: [u8; 8] = *b"FNCAPV1\0";
const WIRE_HEADER_BYTES: usize = 8 + 2 + 2 + 4 + 32;

/// A SHA-256 digest carried as bytes instead of ambiguous text.
#[derive(
    Clone, Copy, Debug, Default, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize,
)]
pub struct Hash32(pub [u8; 32]);

impl Hash32 {
    /// Computes a digest over the exact supplied bytes.
    #[must_use]
    pub fn of(bytes: &[u8]) -> Self {
        Self(Sha256::digest(bytes).into())
    }

    /// Returns lowercase hexadecimal without changing the wire representation.
    #[must_use]
    pub fn to_hex(self) -> String {
        let mut output = String::with_capacity(64);
        for byte in self.0 {
            use std::fmt::Write as _;
            let _ = write!(output, "{byte:02x}");
        }
        output
    }
}

/// A protocol version offered during peer negotiation.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
pub struct ApiVersion {
    /// Breaking schema generation.
    pub major: u16,
    /// Backward-compatible schema revision.
    pub minor: u16,
}

impl ApiVersion {
    /// Current API version.
    pub const CURRENT: Self = Self {
        major: WIRE_MAJOR_V1,
        minor: WIRE_MINOR_CURRENT,
    };

    /// N-1 API version accepted by the current reader.
    pub const PREVIOUS: Self = Self {
        major: WIRE_MAJOR_V1,
        minor: WIRE_MINOR_MINIMUM,
    };
}

/// Negotiation offer sent before any compilation or activation message.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ProtocolHello {
    /// Versions the sender can encode and decode.
    pub supported_versions: Vec<ApiVersion>,
}

impl ProtocolHello {
    /// Constructs the canonical current-and-N-1 offer.
    #[must_use]
    pub fn current() -> Self {
        Self {
            supported_versions: vec![ApiVersion::CURRENT, ApiVersion::PREVIOUS],
        }
    }
}

/// Chooses the highest common version after validating both offers.
///
/// # Errors
///
/// Returns a typed contract error when either offer is malformed or the peers
/// have no common supported version.
pub fn negotiate_version(
    local: &ProtocolHello,
    remote: &ProtocolHello,
) -> Result<ApiVersion, ContractError> {
    validate_version_offer(local)?;
    validate_version_offer(remote)?;
    let remote_versions: BTreeSet<_> = remote.supported_versions.iter().copied().collect();
    local
        .supported_versions
        .iter()
        .copied()
        .filter(|version| remote_versions.contains(version))
        .max()
        .ok_or(ContractError::NoCommonVersion)
}

fn validate_version_offer(hello: &ProtocolHello) -> Result<(), ContractError> {
    if hello.supported_versions.is_empty() || hello.supported_versions.len() > 2 {
        return Err(ContractError::InvalidVersionOffer);
    }
    let mut unique = BTreeSet::new();
    for version in &hello.supported_versions {
        if version.major != WIRE_MAJOR_V1
            || !(WIRE_MINOR_MINIMUM..=WIRE_MINOR_CURRENT).contains(&version.minor)
            || !unique.insert(*version)
        {
            return Err(ContractError::InvalidVersionOffer);
        }
    }
    Ok(())
}

/// Native code delivery mode.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum CodeMode {
    /// Portable interpreter execution; no native mapping or entry.
    TierI,
    /// Runtime-compiled sealed RCO.
    Jit,
    /// Precompiled sealed RCO.
    Aot,
}

/// Address-space failure domain for the native code.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum FaultDomain {
    /// Generated code shares the embedded engine process.
    EmbeddedProcess,
    /// Generated code runs in a supervised whole-execution-cell process.
    WholeExecutionCell,
}

/// Authority posture of the execution cell.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum AuthorityProfile {
    /// Native throughput only; no authority-confinement claim.
    TrustedThroughput,
    /// Parent survival only; no authority-confinement claim.
    ParentCrashContained,
    /// Least-authority cell plus an out-of-cell broker.
    BrokerConfined,
}

/// Platform sandbox posture.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum SandboxProfile {
    /// No independent platform sandbox claim.
    None,
    /// Linux namespace/Landlock/seccomp/cgroup profile.
    LinuxLeastAuthority,
    /// Apple sandboxed-service profile.
    AppleSandboxedService,
    /// Windows restricted-token/AppContainer/Job profile.
    WindowsRestrictedCell,
}

/// Administrator-owned native execution mode.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum OperatorMode {
    /// Native code is never entered.
    Disabled,
    /// Pre-entry refusal may use an independently eligible portable tier.
    Preferred,
    /// Native unavailability is a typed terminal refusal.
    Required,
}

/// Complete execution profile tuple required on decisions and receipts.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ExecutionProfile {
    /// Code delivery mode.
    pub code_mode: CodeMode,
    /// Address-space failure domain.
    pub fault_domain: FaultDomain,
    /// Authority posture.
    pub authority_profile: AuthorityProfile,
    /// Platform sandbox posture.
    pub sandbox_profile: SandboxProfile,
    /// Administrator-owned availability policy.
    pub operator_mode: OperatorMode,
}

/// Target identities are explicit and never inferred from the host at decode.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum TargetId {
    /// Linux `SysV` x86-64-v3 production baseline.
    LinuxX86_64V3,
    /// Linux `AArch64` v8.2-A production baseline.
    LinuxAarch64V82,
}

/// ABI signature understood by the v1 raw-call boundary.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum SignatureId {
    /// One unsigned 64-bit argument and one unsigned 64-bit result.
    U64ToU64,
    /// A pointer to a frame of 64-bit slots, a pointer to a table of buffers,
    /// and one unsigned 64-bit result.
    FrameAndBuffersToU64,
}

/// The initial fixed, non-JavaScript compilation operations.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum FixedRegionOperation {
    /// Return the wrapping sum of integers in `[0, n)`.
    SumToExclusiveU64,
}

/// A machine-free native region plan used by the first fixed-probe worker.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct FixedNativeRegionPlanV0 {
    /// Must equal [`FIXED_NRP_SCHEMA_V0`].
    pub schema_version: u16,
    /// Target selected by the engine-owned caller.
    pub target: TargetId,
    /// Exact operation semantics for this bounded fixed probe.
    pub operation: FixedRegionOperation,
    /// Maximum loop iterations authorized for one invocation.
    pub maximum_input: u64,
    /// Hash of the independent semantic oracle/contract.
    pub semantics_sha256: Hash32,
    /// Hash of the engine-owned lowering contract.
    pub lowering_sha256: Hash32,
}

impl FixedNativeRegionPlanV0 {
    /// Validates schema and bounded fixed-probe inputs.
    ///
    /// # Errors
    ///
    /// Returns a typed contract error for an unsupported schema, empty input
    /// range, or unrecognized semantic/lowering contract.
    pub fn validate(&self) -> Result<(), ContractError> {
        if self.schema_version != FIXED_NRP_SCHEMA_V0 {
            return Err(ContractError::UnsupportedSchema(self.schema_version));
        }
        if self.maximum_input == 0 || self.maximum_input > MAX_FIXED_PROBE_INPUT {
            return Err(ContractError::InvalidPlan(
                "maximum_input is outside the fixed-probe bound",
            ));
        }
        match self.operation {
            FixedRegionOperation::SumToExclusiveU64 => {
                if self.semantics_sha256 != Hash32::of(SUM_TO_EXCLUSIVE_SEMANTICS_V1)
                    || self.lowering_sha256 != Hash32::of(FIXED_CRANELIFT_LOWERING_V1)
                {
                    return Err(ContractError::InvalidPlan(
                        "fixed operation contract hash is not recognized",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Returns the exact canonical plan digest.
    ///
    /// # Errors
    ///
    /// Returns a typed contract or codec error when the plan is invalid or
    /// cannot be encoded canonically.
    pub fn canonical_hash(&self) -> Result<Hash32, ContractError> {
        self.validate()?;
        Ok(Hash32::of(&postcard::to_allocvec(self)?))
    }
}

/// A relocation target contains no live process address.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum RelocationTarget {
    /// Offset into this RCO's code section.
    CodeOffset(u32),
    /// Offset into this RCO's read-only data section.
    RodataOffset(u32),
    /// Typed helper ID resolved only after activation authorization.
    HelperId(u32),
}

/// An address-free relocation record.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct RelocationV1 {
    /// Code offset at which relocation bytes begin.
    pub code_offset: u32,
    /// Backend-neutral relocation kind.
    pub kind: RelocationKind,
    /// Address-free target.
    pub target: RelocationTarget,
    /// Signed addend applied after resolving the target.
    pub addend: i64,
}

/// Relocations admitted by RCO schema v1.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum RelocationKind {
    /// 32-bit PC-relative displacement.
    PcRelative32,
    /// 64-bit absolute value; helper targets remain activation-bound.
    Absolute64,
}

/// A validated entrypoint declaration.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct EntrypointV1 {
    /// Stable symbolic name used in receipts and diagnostics.
    pub name: String,
    /// Offset in the code section.
    pub code_offset: u32,
    /// Exact raw-call ABI signature.
    pub signature: SignatureId,
}

/// Resource estimates emitted before mapping or activation.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ResourceEstimateV1 {
    /// Deterministic compiler CPU estimate, absent until an independently
    /// calibrated estimator is frozen for this plan class.
    pub compile_cpu_ns: Option<u64>,
    /// Peak compiler transient memory, absent when the worker lacks a trusted
    /// process-scoped measurement.
    pub compile_peak_bytes: Option<u64>,
    /// Final executable code bytes.
    pub executable_bytes: u64,
    /// Final read-only data bytes.
    pub rodata_bytes: u64,
    /// Metadata bytes retained with the image.
    pub metadata_bytes: u64,
}

/// Explicit metadata coverage for the fixed leaf-probe compiler path.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct MetadataCoverageV1 {
    /// This fixed probe has no helper calls, GC roots, or safepoints.
    pub leaf_without_gc_or_helpers: bool,
    /// Backend-provided trap offsets.
    pub trap_offsets: Vec<u32>,
    /// Backend-provided direct branch targets.
    pub branch_targets: Vec<u32>,
    /// Explicit unsupported metadata classes; never silently omitted.
    pub unsupported_classes: Vec<String>,
}

/// Computes the canonical retained metadata bytes represented by v1 resource
/// accounting. Code, rodata, relocations, and the outer envelope are accounted
/// separately.
///
/// # Errors
///
/// Returns a typed contract error if canonical encoding or length conversion
/// fails.
pub fn canonical_metadata_bytes(
    entrypoints: &[EntrypointV1],
    metadata: &MetadataCoverageV1,
) -> Result<u64, ContractError> {
    let encoded = postcard::to_allocvec(&(entrypoints, metadata))?;
    u64::try_from(encoded.len()).map_err(|_| ContractError::InvalidRco("metadata size overflow"))
}

/// Provisional address-free fixed-probe compiler output before sealing.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct UnsignedFixedProbeRcoV0 {
    /// Must equal [`FIXED_RCO_SCHEMA_V0`].
    pub schema_version: u16,
    /// Exact canonical input-plan digest.
    pub plan_sha256: Hash32,
    /// Exact compiler/backend identity digest.
    pub compiler_sha256: Hash32,
    /// Exact compiler transcript digest.
    pub transcript_sha256: Hash32,
    /// Target for which final bytes were generated.
    pub target: TargetId,
    /// Machine code bytes, not yet mapped.
    pub code: Vec<u8>,
    /// Read-only data bytes, not yet mapped.
    pub rodata: Vec<u8>,
    /// Address-free relocations.
    pub relocations: Vec<RelocationV1>,
    /// Declared entrypoints.
    pub entrypoints: Vec<EntrypointV1>,
    /// Explicit metadata coverage.
    pub metadata: MetadataCoverageV1,
    /// Resource estimates tied to this exact output.
    pub resources: ResourceEstimateV1,
}

impl UnsignedFixedProbeRcoV0 {
    /// Validates representation-level bounds without claiming machine safety.
    ///
    /// # Errors
    ///
    /// Returns a typed contract error when schema, section, relocation, or
    /// entrypoint bounds are invalid.
    pub fn validate_bounds(&self) -> Result<(), ContractError> {
        validate_rco_identity_and_section_counts(self)?;
        validate_rco_entrypoints(self)?;
        validate_rco_relocations(self)?;
        validate_rco_metadata_and_resources(self)?;
        Ok(())
    }

    /// Seals the exact canonical payload.
    ///
    /// # Errors
    ///
    /// Returns a typed contract or codec error when the payload is invalid or
    /// cannot be encoded canonically.
    pub fn seal(self) -> Result<SealedFixedProbeRcoV0, ContractError> {
        self.validate_bounds()?;
        let payload_sha256 = Hash32::of(&postcard::to_allocvec(&self)?);
        Ok(SealedFixedProbeRcoV0 {
            payload: self,
            payload_sha256,
        })
    }
}

fn validate_rco_identity_and_section_counts(
    rco: &UnsignedFixedProbeRcoV0,
) -> Result<(), ContractError> {
    if rco.schema_version != FIXED_RCO_SCHEMA_V0 {
        return Err(ContractError::UnsupportedSchema(rco.schema_version));
    }
    if rco.plan_sha256 == Hash32::default()
        || rco.compiler_sha256 == Hash32::default()
        || rco.transcript_sha256 == Hash32::default()
    {
        return Err(ContractError::InvalidRco(
            "RCO identity hashes must be nonzero",
        ));
    }
    if rco.code.is_empty() || rco.code.len() > MAX_RCO_CODE_BYTES {
        return Err(ContractError::InvalidRco("code length is out of bounds"));
    }
    if rco.rodata.len() > MAX_RCO_RODATA_BYTES {
        return Err(ContractError::InvalidRco("rodata length is out of bounds"));
    }
    if rco.relocations.len() > MAX_RCO_RELOCATIONS {
        return Err(ContractError::InvalidRco("too many relocations"));
    }
    if rco.entrypoints.is_empty() || rco.entrypoints.len() > MAX_RCO_ENTRYPOINTS {
        return Err(ContractError::InvalidRco(
            "entrypoint count is out of bounds",
        ));
    }
    Ok(())
}

fn validate_rco_entrypoints(rco: &UnsignedFixedProbeRcoV0) -> Result<(), ContractError> {
    let mut entrypoint_names = BTreeSet::new();
    for entrypoint in &rco.entrypoints {
        if entrypoint.name.is_empty() || entrypoint.name.len() > 128 {
            return Err(ContractError::InvalidRco("invalid entrypoint name"));
        }
        if !entrypoint_names.insert(entrypoint.name.as_str()) {
            return Err(ContractError::InvalidRco("duplicate entrypoint name"));
        }
        let offset = usize::try_from(entrypoint.code_offset)
            .map_err(|_| ContractError::InvalidRco("entrypoint offset overflow"))?;
        if offset >= rco.code.len() {
            return Err(ContractError::InvalidRco("entrypoint is outside code"));
        }
    }
    Ok(())
}

fn validate_rco_relocations(rco: &UnsignedFixedProbeRcoV0) -> Result<(), ContractError> {
    let mut relocation_offsets = BTreeSet::new();
    for relocation in &rco.relocations {
        let offset = usize::try_from(relocation.code_offset)
            .map_err(|_| ContractError::InvalidRco("relocation offset overflow"))?;
        let width = match relocation.kind {
            RelocationKind::PcRelative32 => 4,
            RelocationKind::Absolute64 => 8,
        };
        if offset
            .checked_add(width)
            .is_none_or(|end| end > rco.code.len())
            || !relocation_offsets.insert(offset)
        {
            return Err(ContractError::InvalidRco(
                "relocation is duplicate or outside code",
            ));
        }
        let target_is_valid = match &relocation.target {
            RelocationTarget::CodeOffset(target) => {
                usize::try_from(*target).is_ok_and(|target| target < rco.code.len())
            }
            RelocationTarget::RodataOffset(target) => {
                usize::try_from(*target).is_ok_and(|target| target < rco.rodata.len())
            }
            RelocationTarget::HelperId(_) => true,
        };
        if !target_is_valid {
            return Err(ContractError::InvalidRco(
                "relocation target is outside its section",
            ));
        }
    }
    Ok(())
}

fn validate_rco_metadata_and_resources(rco: &UnsignedFixedProbeRcoV0) -> Result<(), ContractError> {
    if rco.metadata.trap_offsets.len() > rco.code.len()
        || rco.metadata.branch_targets.len() > rco.code.len()
        || rco.metadata.unsupported_classes.len() > 64
    {
        return Err(ContractError::InvalidRco("metadata count is out of bounds"));
    }
    for offset in rco
        .metadata
        .trap_offsets
        .iter()
        .chain(&rco.metadata.branch_targets)
    {
        if usize::try_from(*offset).map_or(true, |offset| offset >= rco.code.len()) {
            return Err(ContractError::InvalidRco("metadata offset is outside code"));
        }
    }
    let mut unsupported_classes = BTreeSet::new();
    for class in &rco.metadata.unsupported_classes {
        if class.is_empty() || class.len() > 256 || !unsupported_classes.insert(class.as_str()) {
            return Err(ContractError::InvalidRco(
                "unsupported-metadata class is invalid or duplicate",
            ));
        }
    }

    let executable_bytes = u64::try_from(rco.code.len())
        .map_err(|_| ContractError::InvalidRco("code length overflow"))?;
    let rodata_bytes = u64::try_from(rco.rodata.len())
        .map_err(|_| ContractError::InvalidRco("rodata length overflow"))?;
    let metadata_bytes = canonical_metadata_bytes(&rco.entrypoints, &rco.metadata)?;
    if rco.resources.executable_bytes != executable_bytes
        || rco.resources.rodata_bytes != rodata_bytes
        || rco.resources.metadata_bytes != metadata_bytes
    {
        return Err(ContractError::InvalidRco(
            "section resource accounting mismatch",
        ));
    }
    Ok(())
}

/// Immutable, address-free provisional fixed-probe RCO envelope.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct SealedFixedProbeRcoV0 {
    /// Canonical RCO payload.
    pub payload: UnsignedFixedProbeRcoV0,
    /// Digest over the canonical payload encoding.
    pub payload_sha256: Hash32,
}

impl SealedFixedProbeRcoV0 {
    /// Revalidates bounds and the seal.
    ///
    /// # Errors
    ///
    /// Returns a typed contract error when payload bounds, canonical encoding,
    /// or the stored digest do not match.
    pub fn verify_seal(&self) -> Result<(), ContractError> {
        self.payload.validate_bounds()?;
        let actual = Hash32::of(&postcard::to_allocvec(&self.payload)?);
        if actual != self.payload_sha256 {
            return Err(ContractError::HashMismatch);
        }
        Ok(())
    }
}

/// Compile-resource limits issued outside the compiler worker.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct CompileBudgetsV1 {
    /// Post-compilation elapsed-time admission ceiling. Preemptive enforcement
    /// belongs to the external worker supervisor.
    pub elapsed_ns: u64,
    /// Transient-memory ceiling enforced by the external worker supervisor;
    /// the embedded bring-up compiler validates only that it is nonzero.
    pub transient_bytes: u64,
    /// Post-encoding sealed-RCO admission ceiling. Pre-allocation containment
    /// belongs to the external worker supervisor.
    pub output_bytes: u64,
}

/// Externally issued compile authorization. Signature verification is owned by
/// the caller's trust-root implementation, not this data-only API crate.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct CompileAuthorizationV1 {
    /// Authorization identity.
    pub authorization_id: Hash32,
    /// Canonical input plan digest.
    pub plan_sha256: Hash32,
    /// Exact target.
    pub target: TargetId,
    /// Complete execution profile.
    pub profile: ExecutionProfile,
    /// Compile resource ceilings.
    pub budgets: CompileBudgetsV1,
    /// Policy epoch.
    pub policy_epoch: u64,
    /// Security epoch.
    pub security_epoch: u64,
    /// Earliest accepted Unix nanosecond.
    pub not_before_unix_ns: u64,
    /// Last accepted Unix nanosecond.
    pub expires_unix_ns: u64,
    /// Replay nonce.
    pub nonce: Hash32,
}

/// Worker receipt proposal. It is not an externally signed authorization.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct CompilationReceiptV1 {
    /// Authorization consumed by this compile.
    pub authorization_id: Hash32,
    /// Input plan digest.
    pub plan_sha256: Hash32,
    /// Sealed RCO digest.
    pub rco_sha256: Hash32,
    /// Compiler transcript digest.
    pub transcript_sha256: Hash32,
    /// Complete profile under which compilation was authorized.
    pub profile: ExecutionProfile,
    /// Deterministic resource estimates sealed into the RCO.
    pub resources: ResourceEstimateV1,
    /// Observed compiler elapsed time; receipt-only and never part of the RCO
    /// seal. This is not represented as process CPU time.
    pub measured_compile_elapsed_ns: u64,
    /// Observed process-scoped peak memory when a trusted measurement exists.
    pub measured_compile_peak_bytes: Option<u64>,
}

impl CompilationReceiptV1 {
    /// Returns the canonical receipt digest used by activation authorization.
    ///
    /// # Errors
    ///
    /// Returns a codec error if the receipt cannot be encoded canonically.
    pub fn canonical_hash(&self) -> Result<Hash32, ContractError> {
        Ok(Hash32::of(&postcard::to_allocvec(self)?))
    }
}

/// Authorization issued only after a sealed RCO exists.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ActivationAuthorizationV1 {
    /// Activation authorization identity.
    pub authorization_id: Hash32,
    /// Linked compile authorization.
    pub compile_authorization_id: Hash32,
    /// Exact worker receipt digest independently approved after compilation.
    pub compile_receipt_sha256: Hash32,
    /// Exact sealed RCO digest.
    pub rco_sha256: Hash32,
    /// Exact native target.
    pub target: TargetId,
    /// Complete execution profile.
    pub profile: ExecutionProfile,
    /// Maximum executable mapping bytes.
    pub executable_byte_budget: u64,
    /// Policy epoch.
    pub policy_epoch: u64,
    /// Security epoch.
    pub security_epoch: u64,
    /// Earliest accepted Unix nanosecond.
    pub not_before_unix_ns: u64,
    /// Last accepted Unix nanosecond.
    pub expires_unix_ns: u64,
    /// Single-use replay nonce.
    pub nonce: Hash32,
}

impl ActivationAuthorizationV1 {
    /// Returns the canonical authorization digest used as the local activation
    /// identity after external signature verification.
    ///
    /// # Errors
    ///
    /// Returns a codec error if the authorization cannot be encoded
    /// canonically.
    pub fn canonical_hash(&self) -> Result<Hash32, ContractError> {
        Ok(Hash32::of(&postcard::to_allocvec(self)?))
    }
}

/// Transactional activation phase.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum ActivationPhase {
    /// Validated and prepared, but never routable.
    Prepared,
    /// Admission durably committed, but not yet enabled.
    AdmissionCommitted,
    /// Entry atomically enabled.
    EntryEnabled,
    /// Activation aborted before entry.
    Aborted,
    /// Enable may have happened, but no trusted observation exists.
    OutcomeIndeterminate,
}

/// Activation receipt or observation proposal.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ActivationReceiptV1 {
    /// Activation identity.
    pub activation_id: Hash32,
    /// Authorization identity.
    pub authorization_id: Hash32,
    /// Exact RCO digest.
    pub rco_sha256: Hash32,
    /// Exact final executable-image digest.
    pub final_image_sha256: Hash32,
    /// Transactional phase.
    pub phase: ActivationPhase,
    /// Complete execution profile.
    pub profile: ExecutionProfile,
}

/// Retirement receipt proposal.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct RetirementReceiptV1 {
    /// Linked activation identity.
    pub activation_id: Hash32,
    /// Retired image digest.
    pub final_image_sha256: Hash32,
    /// Epoch after removing the route from new entry.
    pub retirement_epoch: u64,
    /// Bytes removed from executable residency.
    pub refunded_executable_bytes: u64,
}

/// Stable typed failure receipt.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct FailureReceiptV1 {
    /// Failing phase.
    pub phase: FailurePhase,
    /// Stable machine code.
    pub code: FailureCode,
    /// Bounded redacted detail.
    pub detail: String,
}

/// Failure phase.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum FailurePhase {
    /// Protocol parsing or negotiation.
    Protocol,
    /// Compilation.
    Compile,
    /// Structural validation.
    Validate,
    /// Mapping or activation before entry.
    Activate,
    /// Retirement.
    Retire,
}

/// Stable refusal categories.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum FailureCode {
    /// No common API version.
    UnsupportedVersion,
    /// Input exceeded a bound.
    ResourceLimit,
    /// Authorization is missing, stale, mismatched, or replayed.
    AuthorizationDenied,
    /// RCO structure or digest is invalid.
    InvalidRco,
    /// Target or platform mitigation is unavailable.
    TargetUnavailable,
    /// Backend failed without producing an admissible RCO.
    CompilerFailure,
    /// Retirement could not prove quiescence or cleanup.
    RetirementQuarantined,
}

/// Messages supported by the v1 framed wire.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum WireMessageV1 {
    /// Version negotiation.
    Hello(ProtocolHello),
    /// Machine-free compile request.
    CompileRequest {
        /// Negotiated wire version.
        version: ApiVersion,
        /// Native region plan.
        plan: FixedNativeRegionPlanV0,
        /// External compile authorization.
        authorization: CompileAuthorizationV1,
    },
    /// Successful compile response.
    CompileSuccess {
        /// Negotiated wire version.
        version: ApiVersion,
        /// Sealed address-free output.
        rco: Box<SealedFixedProbeRcoV0>,
        /// Worker receipt proposal.
        receipt: CompilationReceiptV1,
    },
    /// Stable typed refusal.
    Failure(FailureReceiptV1),
}

impl WireMessageV1 {
    fn validate_bounds(&self) -> Result<(), ContractError> {
        match self {
            Self::Hello(hello) => validate_version_offer(hello),
            Self::CompileRequest {
                version,
                plan,
                authorization,
            } => {
                validate_negotiated_version(*version)?;
                plan.validate()?;
                let plan_hash = plan.canonical_hash()?;
                if plan_hash != authorization.plan_sha256 || plan.target != authorization.target {
                    return Err(ContractError::AuthorizationMismatch);
                }
                if authorization.authorization_id == Hash32::default()
                    || authorization.nonce == Hash32::default()
                    || authorization.policy_epoch == 0
                    || authorization.security_epoch == 0
                    || authorization.budgets.elapsed_ns == 0
                    || authorization.budgets.transient_bytes == 0
                    || authorization.budgets.output_bytes == 0
                    || authorization.expires_unix_ns < authorization.not_before_unix_ns
                {
                    return Err(ContractError::AuthorizationMismatch);
                }
                Ok(())
            }
            Self::CompileSuccess {
                version,
                rco,
                receipt,
            } => {
                validate_negotiated_version(*version)?;
                rco.verify_seal()?;
                if receipt.rco_sha256 != rco.payload_sha256
                    || receipt.plan_sha256 != rco.payload.plan_sha256
                    || receipt.transcript_sha256 != rco.payload.transcript_sha256
                    || receipt.resources != rco.payload.resources
                    || receipt.authorization_id == Hash32::default()
                {
                    return Err(ContractError::ReceiptMismatch);
                }
                Ok(())
            }
            Self::Failure(failure) => {
                if failure.detail.len() > 512 {
                    return Err(ContractError::InvalidFailureDetail);
                }
                Ok(())
            }
        }
    }
}

fn validate_negotiated_version(version: ApiVersion) -> Result<(), ContractError> {
    if version.major == WIRE_MAJOR_V1
        && (WIRE_MINOR_MINIMUM..=WIRE_MINOR_CURRENT).contains(&version.minor)
    {
        Ok(())
    } else {
        Err(ContractError::UnsupportedWireVersion {
            major: version.major,
            minor: version.minor,
        })
    }
}

/// Encodes a canonical, length-delimited, checksummed v1 message.
///
/// # Errors
///
/// Returns a typed contract error when the message is invalid, exceeds the
/// fixed envelope limit, or cannot be encoded canonically.
pub fn encode_wire_message(message: &WireMessageV1) -> Result<Vec<u8>, ContractError> {
    message.validate_bounds()?;
    let payload = postcard::to_allocvec(message)?;
    let payload_len = u32::try_from(payload.len()).map_err(|_| ContractError::MessageTooLarge)?;
    let total_len = WIRE_HEADER_BYTES
        .checked_add(payload.len())
        .ok_or(ContractError::MessageTooLarge)?;
    if total_len > MAX_WIRE_MESSAGE_BYTES {
        return Err(ContractError::MessageTooLarge);
    }
    let mut encoded = Vec::with_capacity(total_len);
    encoded.extend_from_slice(&WIRE_MAGIC);
    encoded.extend_from_slice(&WIRE_MAJOR_V1.to_be_bytes());
    encoded.extend_from_slice(&WIRE_MINOR_CURRENT.to_be_bytes());
    encoded.extend_from_slice(&payload_len.to_be_bytes());
    encoded.extend_from_slice(&Hash32::of(&payload).0);
    encoded.extend_from_slice(&payload);
    Ok(encoded)
}

/// Decodes one exact canonical v1 message and rejects trailing bytes.
///
/// # Errors
///
/// Returns a typed contract error for malformed bounds, unsupported versions,
/// digest mismatch, invalid payloads, or noncanonical encoding.
pub fn decode_wire_message(encoded: &[u8]) -> Result<WireMessageV1, ContractError> {
    if encoded.len() < WIRE_HEADER_BYTES || encoded.len() > MAX_WIRE_MESSAGE_BYTES {
        return Err(ContractError::InvalidEnvelope);
    }
    if encoded[..8] != WIRE_MAGIC {
        return Err(ContractError::InvalidEnvelope);
    }
    let major = u16::from_be_bytes([encoded[8], encoded[9]]);
    let minor = u16::from_be_bytes([encoded[10], encoded[11]]);
    validate_negotiated_version(ApiVersion { major, minor })?;
    let payload_len = u32::from_be_bytes([encoded[12], encoded[13], encoded[14], encoded[15]]);
    let payload_len = usize::try_from(payload_len).map_err(|_| ContractError::InvalidEnvelope)?;
    let expected_len = WIRE_HEADER_BYTES
        .checked_add(payload_len)
        .ok_or(ContractError::InvalidEnvelope)?;
    if encoded.len() != expected_len {
        return Err(ContractError::InvalidEnvelope);
    }
    let mut expected_hash = [0_u8; 32];
    expected_hash.copy_from_slice(&encoded[16..48]);
    let payload = &encoded[WIRE_HEADER_BYTES..];
    if Hash32::of(payload) != Hash32(expected_hash) {
        return Err(ContractError::HashMismatch);
    }
    let message: WireMessageV1 = postcard::from_bytes(payload)?;
    message.validate_bounds()?;
    if postcard::to_allocvec(&message)? != payload {
        return Err(ContractError::NonCanonicalEncoding);
    }
    Ok(message)
}

/// Contract and wire validation errors.
#[derive(Debug, Error)]
pub enum ContractError {
    /// Version offer is empty, duplicate, oversized, or outside the v1 window.
    #[error("invalid API version offer")]
    InvalidVersionOffer,
    /// The two peers have no common version.
    #[error("no common API version")]
    NoCommonVersion,
    /// The frame advertises an unsupported wire version.
    #[error("unsupported wire version {major}.{minor}")]
    UnsupportedWireVersion {
        /// Advertised major version.
        major: u16,
        /// Advertised minor version.
        minor: u16,
    },
    /// A versioned payload advertises an unsupported schema.
    #[error("unsupported schema version {0}")]
    UnsupportedSchema(u16),
    /// Native-region plan is not admissible.
    #[error("invalid native region plan: {0}")]
    InvalidPlan(&'static str),
    /// RCO representation is not admissible.
    #[error("invalid region code object: {0}")]
    InvalidRco(&'static str),
    /// Compile authorization does not bind the exact plan and target.
    #[error("compile authorization does not match request")]
    AuthorizationMismatch,
    /// Receipt does not bind the exact sealed output.
    #[error("receipt does not match sealed output")]
    ReceiptMismatch,
    /// Failure detail exceeds its redacted bound.
    #[error("failure detail is out of bounds")]
    InvalidFailureDetail,
    /// Framed message exceeded the fixed limit.
    #[error("wire message exceeds fixed limit")]
    MessageTooLarge,
    /// Envelope magic, length, or shape is invalid.
    #[error("invalid wire envelope")]
    InvalidEnvelope,
    /// Digest did not match exact encoded bytes.
    #[error("content hash mismatch")]
    HashMismatch,
    /// Decoded bytes do not equal the canonical re-encoding.
    #[error("non-canonical message encoding")]
    NonCanonicalEncoding,
    /// Postcard encoding or decoding failed.
    #[error("canonical codec failure: {0}")]
    Codec(#[from] postcard::Error),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_plan() -> FixedNativeRegionPlanV0 {
        FixedNativeRegionPlanV0 {
            schema_version: FIXED_NRP_SCHEMA_V0,
            target: TargetId::LinuxX86_64V3,
            operation: FixedRegionOperation::SumToExclusiveU64,
            maximum_input: 1_000_000,
            semantics_sha256: Hash32::of(SUM_TO_EXCLUSIVE_SEMANTICS_V1),
            lowering_sha256: Hash32::of(FIXED_CRANELIFT_LOWERING_V1),
        }
    }

    #[test]
    fn negotiation_selects_current_and_rejects_duplicate_offer() {
        let local = ProtocolHello::current();
        let remote = ProtocolHello {
            supported_versions: vec![ApiVersion::PREVIOUS, ApiVersion::CURRENT],
        };
        assert!(matches!(
            negotiate_version(&local, &remote),
            Ok(ApiVersion::CURRENT)
        ));

        let duplicate = ProtocolHello {
            supported_versions: vec![ApiVersion::CURRENT, ApiVersion::CURRENT],
        };
        assert!(matches!(
            negotiate_version(&local, &duplicate),
            Err(ContractError::InvalidVersionOffer)
        ));
    }

    #[test]
    fn canonical_wire_round_trip_rejects_tamper_and_trailing_bytes() -> Result<(), ContractError> {
        let message = WireMessageV1::Hello(ProtocolHello::current());
        let encoded = encode_wire_message(&message)?;
        let decoded = decode_wire_message(&encoded)?;
        assert_eq!(decoded, message);

        let mut tampered = encoded.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 1;
        assert!(matches!(
            decode_wire_message(&tampered),
            Err(ContractError::HashMismatch)
        ));

        let mut trailing = encoded;
        trailing.push(0);
        assert!(matches!(
            decode_wire_message(&trailing),
            Err(ContractError::InvalidEnvelope)
        ));
        Ok(())
    }

    #[test]
    fn rco_seal_binds_every_payload_byte() -> Result<(), ContractError> {
        let plan = test_plan();
        let plan_sha256 = plan.canonical_hash()?;
        let mut unsigned = UnsignedFixedProbeRcoV0 {
            schema_version: FIXED_RCO_SCHEMA_V0,
            plan_sha256,
            compiler_sha256: Hash32::of(b"cranelift-0.134.2"),
            transcript_sha256: Hash32::of(b"transcript"),
            target: plan.target,
            code: vec![0x48, 0x89, 0xf8, 0xc3],
            rodata: Vec::new(),
            relocations: Vec::new(),
            entrypoints: vec![EntrypointV1 {
                name: "sum_to_exclusive_u64".to_owned(),
                code_offset: 0,
                signature: SignatureId::U64ToU64,
            }],
            metadata: MetadataCoverageV1 {
                leaf_without_gc_or_helpers: true,
                trap_offsets: Vec::new(),
                branch_targets: Vec::new(),
                unsupported_classes: vec!["deopt-not-applicable-to-fixed-leaf-probe".to_owned()],
            },
            resources: ResourceEstimateV1 {
                compile_cpu_ns: Some(1),
                compile_peak_bytes: Some(1),
                executable_bytes: 4,
                rodata_bytes: 0,
                metadata_bytes: 0,
            },
        };
        unsigned.resources.metadata_bytes =
            canonical_metadata_bytes(&unsigned.entrypoints, &unsigned.metadata)?;
        let sealed = unsigned.seal()?;
        assert!(sealed.verify_seal().is_ok());

        let mut tampered = sealed;
        tampered.payload.code[0] ^= 1;
        assert!(matches!(
            tampered.verify_seal(),
            Err(ContractError::HashMismatch)
        ));
        Ok(())
    }

    #[test]
    fn fixed_plan_rejects_unrecognized_contract_or_input_bound() {
        let mut plan = test_plan();
        plan.semantics_sha256 = Hash32::of(b"different-semantics");
        assert!(matches!(
            plan.validate(),
            Err(ContractError::InvalidPlan(_))
        ));

        let mut plan = test_plan();
        plan.lowering_sha256 = Hash32::of(b"different-lowering");
        assert!(matches!(
            plan.validate(),
            Err(ContractError::InvalidPlan(_))
        ));

        let mut plan = test_plan();
        plan.maximum_input = MAX_FIXED_PROBE_INPUT + 1;
        assert!(matches!(
            plan.validate(),
            Err(ContractError::InvalidPlan(_))
        ));
    }
}
