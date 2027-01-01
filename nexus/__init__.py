"""NEXUS v58.0 SUPERNOVA — Model-Agnostic Heterogeneous Inference Runtime."""
from __future__ import annotations

from ._version import CODENAME, VERSION_LABEL, __version__

from .accelerate import AcceleratedModel, NexusOnnxAccelerator, accelerate
from .engine import (
    GenerationResult,
    ModelWeightLoader,
    NexusEngine,
    NexusSession,
    NexusTokenizer,
    StreamDelta,
)
from .gguf_loader import GGMLType, GGUFReader, GGUFTensorInfo, write_gguf_v3
from .guard import (
    DegenerationDetectedError,
    DegenerationGuard,
    FidelityCertificate,
    GuardVerdict,
    KVCacheCorruptionError,
    NaNLogitsError,
    NexusIntegrityError,
    verify_runtime_bijection,
)
from .kv_turbo import NexusKvTurbo, fwht
from .mobile_sparse import DeviceProfile, MobileSparseEngine
from .native_ffi import (
    NativeDenseRuntime,
    NativeHybridRuntime,
    NativeMoeDiskStreamer,
    NativeStreamingRuntime,
    NativeTokenizer,
    TmacQ2Matrix,
)
from .spec_engine import NexusSpecEngine
from .core.self_spec import (
    LayerSkipSelfDrafter,
    MTPNativeDrafter,
    MoESparseSelfDrafter,
    PrecisionTierSelfDrafter,
    SelfDraftProposal,
)
from .core.verify import verify_tree_exact_v2
from .turbo import CertifiedHeadV2, NexusUniversalTurbo, SelfSpeculativeEngine
from .universal_adapter import (
    ModelArchitectureProfile,
    NexusLinear,
    NexusModelAdapter,
    NexusSparseMoELayer,
    detect_checkpoint_architecture,
    detect_module_architecture,
    inspect_model_file,
)

# Optional sibling submodules loaded lazily so core imports never fail.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "NexusDiffusionAccelerator": (".diffusion", "NexusDiffusionAccelerator"),
    "NexusVisionAccelerator": (".vision", "NexusVisionAccelerator"),
    "NexusAudioAccelerator": (".audio", "NexusAudioAccelerator"),
    "NexusCloudCoordinator": (".cloud.coordinator", "NexusCloudCoordinator"),
    "OmniPlanner": (".core.planner", "OmniPlanner"),
    # v28 runtime & nexter control-plane exports
    "Nexus": (".nexter", "Nexus"),
    "NexusRuntime": (".nexter", "NexusRuntime"),
    "NexterControlPlane": (".nexter", "NexterControlPlane"),
    "NxarVault": (".nexter", "NxarVault"),
    "EntropyGate": (".nexter", "EntropyGate"),
    "QualityBudget": (".nexter", "QualityBudget"),
    "NodeIdentity": (".nexter", "NodeIdentity"),
    "CapabilityToken": (".nexter", "CapabilityToken"),
    "MeshStateCRDT": (".nexter", "MeshStateCRDT"),
    "NexterVector": (".nexter", "NexterVector"),
    "NexterBlockDescriptor": (".nexter", "NexterBlockDescriptor"),
    # v29 disk-context lazy exports (sibling package `disk_context`)
    "DiskContextConfig": ("disk_context", "DiskContextConfig"),
    "DiskContextStore": ("disk_context", "DiskContextStore"),
    "MultiLayerDiskContext": ("disk_context", "MultiLayerDiskContext"),
    # v41.0 TITAN MoE/MLA lazy exports (`nexus.moe_mla`, owned by W3)
    "ExpertDescriptor": (".moe_mla", "ExpertDescriptor"),
    "MoEExpertHypervisor": (".moe_mla", "MoEExpertHypervisor"),
    "GroupedMoEBlock": (".moe_mla", "GroupedMoEBlock"),
    "MLALatentKVCache": (".moe_mla", "MLALatentKVCache"),
    "AbsorbedMLAAttention": (".moe_mla", "AbsorbedMLAAttention"),
    # v42.0 OMEGA lazy exports
    "NgramMapK4VDrafter": (".core.ngram_k4v", "NgramMapK4VDrafter"),
    "SsmSpecStateManager": (".core.ssm_spec", "SsmSpecStateManager"),
    "SsmSpecConfig": (".core.ssm_spec", "SsmSpecConfig"),
    "AdaptiveSpecRouter": (".core.spec_router", "AdaptiveSpecRouter"),
    "SpecStrategy": (".core.spec_router", "SpecStrategy"),
    "PrefixSlotVault": ("disk_context", "PrefixSlotVault"),
    # v43.0 SUPERNOVA lazy exports
    "UniversalPrefillEngine": (".core.prefill_engine", "UniversalPrefillEngine"),
    "PrefillResult": (".core.prefill_engine", "PrefillResult"),
    "ElasticModelHypervisor": (".core.elastic_hypervisor", "ElasticModelHypervisor"),
    "NativeLayerStreamer": (".native_ffi", "NativeLayerStreamer"),
    "LocalCloudSuperCluster": (".cloud.supercluster", "LocalCloudSuperCluster"),
    "HeteroClusterPlanner": (".cloud.supercluster", "HeteroClusterPlanner"),
    "WeakNodeProfile": (".cloud.supercluster", "WeakNodeProfile"),
    "ActivationWireCodec": (".cloud.supercluster", "ActivationWireCodec"),
    "StagePlacementPlan": (".cloud.supercluster", "StagePlacementPlan"),
    # v44.0 SINGULARITY lazy exports
    "ShardedGGUFReader": (".gguf_loader", "ShardedGGUFReader"),
    "discover_gguf_shards": (".gguf_loader", "discover_gguf_shards"),
    "LazyPleStore": (".core.lazy_ple", "LazyPleStore"),
    "LoraAdapter": (".core.lora", "LoraAdapter"),
    "LoraAdapterRegistry": (".core.lora", "LoraAdapterRegistry"),
    "MmprojVisionEncoder": (".core.mmproj", "MmprojVisionEncoder"),
    "PegToolCallParser": (".core.tool_parser", "PegToolCallParser"),
    "StreamingTokenSanitizer": (".core.tool_parser", "StreamingTokenSanitizer"),
    "ChatTemplateRenderer": (".core.tool_parser", "ChatTemplateRenderer"),
    "PrefixStableCompactor": (".core.context_compactor", "PrefixStableCompactor"),
    "normalize_reasoning_params": (".core.tool_parser", "normalize_reasoning_params"),
    # v45.0 HYPERNOVA lazy exports
    "NxqMatrix": (".native_ffi", "NxqMatrix"),
    "QuantDraftConfig": (".core.quant_spec", "QuantDraftConfig"),
    "QuantShadowGraph": (".core.quant_spec", "QuantShadowGraph"),
    "NexusLosslessQuantDrafter": (".core.quant_spec", "NexusLosslessQuantDrafter"),
    "render_studio_html": (".ui", "render_studio_html"),
    "run_quant_comparison": (".ui", "run_quant_comparison"),
    # v46.0 TRANSCENDENCE lazy exports
    "NEXUS_QTYPE_NXQ2_E8": (".native_ffi", "NEXUS_QTYPE_NXQ2_E8"),
    "NEXUS_QTYPE_NXQ_MIX": (".native_ffi", "NEXUS_QTYPE_NXQ_MIX"),
    "NxqMixMatrix": (".native_ffi", "NxqMixMatrix"),
    "kv_attend_nxq_parseval_f32": (".native_ffi", "kv_attend_nxq_parseval_f32"),
    "kv_paged_attend_nxq_parseval_f32": (".native_ffi", "kv_paged_attend_nxq_parseval_f32"),
    "NxqTreeSpecDrafter": (".core.quant_spec", "NxqTreeSpecDrafter"),
    "CODEC_NXQ2_E8": (".nexter", "CODEC_NXQ2_E8"),
    "CODEC_NXQ_MIX": (".nexter", "CODEC_NXQ_MIX"),
    "run_refutation_suite": (".ui", "run_refutation_suite"),
    # v47.0 APOTHEOSIS lazy exports
    "NEXUS_KV_NXQ2_E8": (".native_ffi", "NEXUS_KV_NXQ2_E8"),
    "nxq_qkv_proj_f32": (".native_ffi", "nxq_qkv_proj_f32"),
    "nxq_ffn_swiglu_f32": (".native_ffi", "nxq_ffn_swiglu_f32"),
    "nxq_shadow_forward_f32": (".native_ffi", "nxq_shadow_forward_f32"),
    "ggml_try_ffn_swiglu_nxq_f32": (".native_ffi", "ggml_try_ffn_swiglu_nxq_f32"),
    # v48.0 OMNISCIENCE lazy exports
    "NxqShadowRunner": (".native_ffi", "NxqShadowRunner"),
    "nxar_quant_encode": (".native_ffi", "nxar_quant_encode"),
    "nxar_quant_decode": (".native_ffi", "nxar_quant_decode"),
    "wire_pack_f32": (".native_ffi", "wire_pack_f32"),
    "wire_unpack_f32": (".native_ffi", "wire_unpack_f32"),
    "CODEC_NXAR_QUANT": (".nexter", "CODEC_NXAR_QUANT"),
    # v50.0 APEX lazy exports
    "NgramLazyPleStore": (".core.lazy_ple", "NgramLazyPleStore"),
    "UniversalVlSpatialMerger": (".core.mmproj", "UniversalVlSpatialMerger"),
    "NEXUS_QTYPE_Q5_K": (".native_ffi", "NEXUS_QTYPE_Q5_K"),
    "NEXUS_QTYPE_IQ4_NL": (".native_ffi", "NEXUS_QTYPE_IQ4_NL"),
    "NEXUS_QTYPE_IQ2_S": (".native_ffi", "NEXUS_QTYPE_IQ2_S"),
    "NEXUS_RT_KV_DISK_PAGED": (".native_ffi", "NEXUS_RT_KV_DISK_PAGED"),
    "hc_lowrank_project_f32": (".native_ffi", "hc_lowrank_project_f32"),
    "hc_lowrank_step_f32": (".native_ffi", "hc_lowrank_step_f32"),
    "moe_ffn_quant_f32": (".native_ffi", "moe_ffn_quant_f32"),
    "vl_spatial_merge_f32": (".native_ffi", "vl_spatial_merge_f32"),
    "vl_vit_block_f32": (".native_ffi", "vl_vit_block_f32"),
    "runtime_attach_disk_kv": (".native_ffi", "runtime_attach_disk_kv"),
    "universal_runtime_load_gguf": (".native_ffi", "universal_runtime_load_gguf"),
    "cloud_gpu_stream_linear_quant_f32": (".native_ffi", "cloud_gpu_stream_linear_quant_f32"),
    # v51.0 INFINITY lazy exports
    "UniversalHardwareAutoTuner": (".core.auto_tuner", "UniversalHardwareAutoTuner"),
    "HardwareBudget": (".core.auto_tuner", "HardwareBudget"),
    "GiantModelTierPlan": (".core.auto_tuner", "GiantModelTierPlan"),
    "inspect_model_any_format": (".core.universal_loader", "inspect_model_any_format"),
    "detect_model_format": (".core.universal_loader", "detect_model_format"),
    "UniversalLazyReader": (".core.universal_loader", "UniversalLazyReader"),
    "SafetensorsStreamingRunner": (".core.universal_loader", "SafetensorsStreamingRunner"),
    # v52.0 OMNIVERSAL lazy exports
    "NEXUS_QTYPE_Q2_K": (".native_ffi", "NEXUS_QTYPE_Q2_K"),
    "NEXUS_QTYPE_Q3_K": (".native_ffi", "NEXUS_QTYPE_Q3_K"),
    "NEXUS_MOE_FMT_Q2_K": (".native_ffi", "NEXUS_MOE_FMT_Q2_K"),
    "NEXUS_MOE_FMT_Q3_K": (".native_ffi", "NEXUS_MOE_FMT_Q3_K"),
    "NEXUS_LAYER_DTYPE_Q2_K": (".native_ffi", "NEXUS_LAYER_DTYPE_Q2_K"),
    "NEXUS_LAYER_DTYPE_Q3_K": (".native_ffi", "NEXUS_LAYER_DTYPE_Q3_K"),
    "NEXUS_GPU_CAP_RAW_BF16_KQUANTS": (".native_ffi", "NEXUS_GPU_CAP_RAW_BF16_KQUANTS"),
    "NexusStreamGpuHooksC": (".native_ffi", "NexusStreamGpuHooksC"),
    # v53.0 HYPERION lazy exports
    "NativeStreamingBackend": (".core.native_backend", "NativeStreamingBackend"),
    "PrefixRadixStateVault": (".core.prefix_vault", "PrefixRadixStateVault"),
    "HierarchicalDocumentMemory": (".core.prefix_vault", "HierarchicalDocumentMemory"),
    "FirstReadDocumentIngestor": (".core.prefix_vault", "FirstReadDocumentIngestor"),
    "UniversalFirstReadPipeline": (".core.prefix_vault", "UniversalFirstReadPipeline"),
    "compute_effective_bandwidth_report": (".core.prefix_vault", "compute_effective_bandwidth_report"),
    "resolve_native_model_source": (".core.format_bridge", "resolve_native_model_source"),
    "ResolvedModelSource": (".core.format_bridge", "ResolvedModelSource"),
    # v54.0 AETHER lazy exports
    "SpeculativePairRunner": (".core.spec_runner", "SpeculativePairRunner"),
    "classify_model_family": (".core.universal_loader", "classify_model_family"),
    # v55.0 TITAN lazy exports
    "HardwareBusProbe": (".core.bus_probe", "HardwareBusProbe"),
    "probe_hardware_buses": (".core.bus_probe", "probe_hardware_buses"),
    # v56.0 OLYMPUS lazy exports
    "AggregateBusProfile": (".core.bus_probe", "AggregateBusProfile"),
    "probe_aggregate_buses": (".core.bus_probe", "probe_aggregate_buses"),
    "compute_ro_bus_utilization_pct": (".core.bus_probe", "compute_ro_bus_utilization_pct"),
    # v57.0 HYPERBUS lazy exports
    "BusPartitionPlan": (".core.bus_probe", "BusPartitionPlan"),
    "compute_bus_partition_plan": (".core.bus_probe", "compute_bus_partition_plan"),
    "NexusStreamGpuHooksV4C": (".native_ffi", "NexusStreamGpuHooksV4C"),
    "NexusStreamGpuStatsV6C": (".native_ffi", "NexusStreamGpuStatsV6C"),
    "make_stream_gpu_hooks_v4": (".native_ffi", "make_stream_gpu_hooks_v4"),
    # v58.0 SUPERNOVA lazy exports
    "SupernovaAutoProfile": (".core.bus_probe", "SupernovaAutoProfile"),
    "compute_auto_launch_profile": (".core.bus_probe", "compute_auto_launch_profile"),
    "NexusStreamGpuHooksV5C": (".native_ffi", "NexusStreamGpuHooksV5C"),
    "NexusStreamGpuStatsV7C": (".native_ffi", "NexusStreamGpuStatsV7C"),
    "NexusStreamGpuHooksV5": (".native_ffi", "NexusStreamGpuHooksV5"),
    "NexusStreamGpuStatsV7": (".native_ffi", "NexusStreamGpuStatsV7"),
    "make_stream_gpu_hooks_v5": (".native_ffi", "make_stream_gpu_hooks_v5"),
}


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    import importlib

    try:
        if mod_name.startswith("."):
            mod = importlib.import_module(mod_name, package=__name__)
        else:
            mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    except Exception as exc:
        if name == "Nexus":
            return NexusEngine
        raise ImportError(f"Optional export {name!r} is unavailable ({mod_name}): {exc}") from exc


__all__ = [
    "__version__",
    "CODENAME",
    "VERSION_LABEL",
    "accelerate",
    "AcceleratedModel",
    "NexusOnnxAccelerator",
    "NexusModelAdapter",
    "NexusLinear",
    "NexusSparseMoELayer",
    "inspect_model_file",
    "GGUFReader",
    "GGUFTensorInfo",
    "GGMLType",
    "write_gguf_v3",
    "NexusSpecEngine",
    "MobileSparseEngine",
    "DeviceProfile",
    "NexusKvTurbo",
    "fwht",
    "TmacQ2Matrix",
    "NexusEngine",
    "NexusSession",
    "NexusTokenizer",
    "NativeTokenizer",
    "NativeDenseRuntime",
    "NativeHybridRuntime",
    "NativeStreamingRuntime",
    "NativeMoeDiskStreamer",
    "GenerationResult",
    "StreamDelta",
    "ModelWeightLoader",
    "NexusDiffusionAccelerator",
    "NexusVisionAccelerator",
    "NexusAudioAccelerator",
    "NexusCloudCoordinator",
    "OmniPlanner",
    "Nexus",
    "NexusRuntime",
    "NexterControlPlane",
    "NxarVault",
    "EntropyGate",
    "QualityBudget",
    "NodeIdentity",
    "CapabilityToken",
    "MeshStateCRDT",
    "NexterVector",
    "NexterBlockDescriptor",
    # v29 fidelity guard & disk context
    "FidelityCertificate",
    "DegenerationGuard",
    "GuardVerdict",
    "verify_runtime_bijection",
    "NexusIntegrityError",
    "DegenerationDetectedError",
    "KVCacheCorruptionError",
    "NaNLogitsError",
    "DiskContextConfig",
    "DiskContextStore",
    "MultiLayerDiskContext",
    # v41.0 TITAN exports
    "CertifiedHeadV2",
    "SelfSpeculativeEngine",
    "NexusUniversalTurbo",
    "LayerSkipSelfDrafter",
    "MoESparseSelfDrafter",
    "MTPNativeDrafter",
    "PrecisionTierSelfDrafter",
    "SelfDraftProposal",
    "verify_tree_exact_v2",
    "ModelArchitectureProfile",
    "detect_checkpoint_architecture",
    "detect_module_architecture",
    "ExpertDescriptor",
    "MoEExpertHypervisor",
    "GroupedMoEBlock",
    "MLALatentKVCache",
    "AbsorbedMLAAttention",
    # v42.0 OMEGA exports
    "NgramMapK4VDrafter",
    "SsmSpecStateManager",
    "SsmSpecConfig",
    "AdaptiveSpecRouter",
    "SpecStrategy",
    "PrefixSlotVault",
    # v43.0 SUPERNOVA exports
    "UniversalPrefillEngine",
    "PrefillResult",
    "ElasticModelHypervisor",
    "NativeLayerStreamer",
    "LocalCloudSuperCluster",
    "HeteroClusterPlanner",
    "WeakNodeProfile",
    "ActivationWireCodec",
    "StagePlacementPlan",
    # v44.0 SINGULARITY exports
    "ShardedGGUFReader",
    "discover_gguf_shards",
    "LazyPleStore",
    "LoraAdapter",
    "LoraAdapterRegistry",
    "MmprojVisionEncoder",
    "PegToolCallParser",
    "StreamingTokenSanitizer",
    "ChatTemplateRenderer",
    "PrefixStableCompactor",
    "normalize_reasoning_params",
    # v45.0 HYPERNOVA exports
    "NxqMatrix",
    "QuantDraftConfig",
    "QuantShadowGraph",
    "NexusLosslessQuantDrafter",
    "render_studio_html",
    "run_quant_comparison",
    # v46.0 TRANSCENDENCE exports
    "NEXUS_QTYPE_NXQ2_E8",
    "NEXUS_QTYPE_NXQ_MIX",
    "NxqMixMatrix",
    "kv_attend_nxq_parseval_f32",
    "kv_paged_attend_nxq_parseval_f32",
    "NxqTreeSpecDrafter",
    "CODEC_NXQ2_E8",
    "CODEC_NXQ_MIX",
    "run_refutation_suite",
    # v47.0 APOTHEOSIS exports
    "NEXUS_KV_NXQ2_E8",
    "nxq_qkv_proj_f32",
    "nxq_ffn_swiglu_f32",
    "nxq_shadow_forward_f32",
    "ggml_try_ffn_swiglu_nxq_f32",
    # v48.0 OMNISCIENCE exports
    "NxqShadowRunner",
    "nxar_quant_encode",
    "nxar_quant_decode",
    "wire_pack_f32",
    "wire_unpack_f32",
    "CODEC_NXAR_QUANT",
    # v50.0 APEX exports
    "NgramLazyPleStore",
    "UniversalVlSpatialMerger",
    "NEXUS_QTYPE_Q5_K",
    "NEXUS_QTYPE_IQ4_NL",
    "NEXUS_QTYPE_IQ2_S",
    "NEXUS_RT_KV_DISK_PAGED",
    "hc_lowrank_project_f32",
    "hc_lowrank_step_f32",
    "moe_ffn_quant_f32",
    "vl_spatial_merge_f32",
    "vl_vit_block_f32",
    "runtime_attach_disk_kv",
    "universal_runtime_load_gguf",
    "cloud_gpu_stream_linear_quant_f32",
    # v51.0 INFINITY exports
    "UniversalHardwareAutoTuner",
    "HardwareBudget",
    "GiantModelTierPlan",
    "inspect_model_any_format",
    "detect_model_format",
    "UniversalLazyReader",
    "SafetensorsStreamingRunner",
    # v52.0 OMNIVERSAL exports
    "NEXUS_QTYPE_Q2_K",
    "NEXUS_QTYPE_Q3_K",
    "NEXUS_MOE_FMT_Q2_K",
    "NEXUS_MOE_FMT_Q3_K",
    "NEXUS_LAYER_DTYPE_Q2_K",
    "NEXUS_LAYER_DTYPE_Q3_K",
    "NEXUS_GPU_CAP_RAW_BF16_KQUANTS",
    "NexusStreamGpuHooksC",
    # v53.0 HYPERION exports
    "NativeStreamingBackend",
    "PrefixRadixStateVault",
    "HierarchicalDocumentMemory",
    "FirstReadDocumentIngestor",
    "UniversalFirstReadPipeline",
    "compute_effective_bandwidth_report",
    "resolve_native_model_source",
    "ResolvedModelSource",
    # v54.0 AETHER exports
    "SpeculativePairRunner",
    "classify_model_family",
    # v55.0 TITAN exports
    "HardwareBusProbe",
    "probe_hardware_buses",
    # v56.0 OLYMPUS exports
    "AggregateBusProfile",
    "probe_aggregate_buses",
    "compute_ro_bus_utilization_pct",
    # v57.0 HYPERBUS exports
    "BusPartitionPlan",
    "compute_bus_partition_plan",
    "NexusStreamGpuHooksV4C",
    "NexusStreamGpuStatsV6C",
    "make_stream_gpu_hooks_v4",
    # v58.0 SUPERNOVA exports
    "SupernovaAutoProfile",
    "compute_auto_launch_profile",
    "NexusStreamGpuHooksV5C",
    "NexusStreamGpuStatsV7C",
    "NexusStreamGpuHooksV5",
    "NexusStreamGpuStatsV7",
    "make_stream_gpu_hooks_v5",
]
