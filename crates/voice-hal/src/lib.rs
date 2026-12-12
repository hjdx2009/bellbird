//! Layer 0: Model-agnostic Multi-Device Voice Hardware Abstraction Layer (`voice-hal`).
//!
//! Responsibilities:
//! - Runtime hardware topology & ISA auto-discovery (`getauxval(AT_HWCAP/AT_HWCAP2)` on ARM64)
//! - Affinity-pinned cluster thread pool (`ClusterThreadPool`, excluding little cores)
//! - Canonical-to-device weight layout online repack cache (`RepackCache`, `.qtts` -> `.repack`)
//! - Arm KleidiAI v1.34.0 C/ASM static microkernel bridge (`SME2 -> i8mm -> sdot -> portable`)
//! - Core Voice operator primitives (`StaticArena`, `RMSNorm`, `RoPE`, `SwiGLU`, `L<=16 GQA`,
//!   `CausalConv1D`, `Snake`, `SonicTimeScaler`) & 5L `Code Predictor` static micro-loop.

pub mod adpf;
pub mod arena;
pub mod code_predictor;
pub mod dsp;
pub mod kleidiai;
pub mod ops;
pub mod plugin_abi;
pub mod quant;
pub mod repack;
pub mod thread_pool;
pub mod topology;

pub use adpf::{query_thermal_headroom, AdpfHintSession, ThermalHeadroom};
pub use arena::StaticArena;
pub use code_predictor::{CodePredictorBenchReport, CodePredictorConfig, CodePredictorRunner};
pub use dsp::{f32_to_pcm16_le, SonicTimeScaler};
pub use kleidiai::{has_arm_kleidiai_kernels, KleidiCpuBackend, RepackedQ4Matrix, RepackedQ4View};
pub use quant::{CanonicalQ4G32, CanonicalQ8G32, CanonicalQ8G32View, QuantDType};
pub use repack::{CanonicalQ4Source, RepackCache, REPACK_MAGIC};
pub use thread_pool::{
    pin_current_thread_to_mask, ClusterRole, ClusterThreadPool, WorkerCapGuard,
};
pub use topology::{
    ClusterKind, CpuCluster, DeviceProfile, IsaFeatures, IsaTier, NpuCapability, NpuVendor,
};

/// Model-agnostic compute backend extension point (KleidiAI CPU / QNN HTP / Apple Metal / AVX).
pub trait ComputeBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn isa_tier(&self) -> IsaTier;
}
