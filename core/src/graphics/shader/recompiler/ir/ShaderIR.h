// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SHADERIR_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SHADERIR_H_

#include "common/common.h"
#include "common/stringUtils.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/shader/recompiler/frontend/cfg/ShaderCFG.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/ir/Block.h"
#include "graphics/shader/recompiler/ir/ResourceSnapshot.h"
#include "graphics/shader/recompiler/ir/opcodes/ValueOpcodes.h"
#include "graphics/shader/shader.h"

#include <array>
#include <bit>
#include <deque>
#include <unordered_map>
#include <list>
#include <memory>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace Xbyak {
class CodeGenerator;
}

namespace Libs::Graphics::ShaderRecompiler::IR {

class SrtWalker;

// Finite descriptor domains also bound the arithmetic used to prove their indices.
constexpr uint32_t MaxIndirectDescriptorProbes = 65536u;
// A bounded table V# is scanned row by row on the host; only distinct descriptors become resources.
constexpr uint32_t MaxIndirectScalarTableRows = 262144u;

enum class ResourceKind {
	None,
	ScalarBuffer,
	ScalarAddress,
	Buffer,
	IndirectBuffer,
	Flat,
	FlatLocal,
	Global,
	Scratch,
	Lds,
	Gds,
	Image,
	Sampler
};

[[nodiscard]] constexpr bool IsAddressResourceKind(ResourceKind kind) {
	return kind == ResourceKind::ScalarAddress || kind == ResourceKind::Flat ||
	       kind == ResourceKind::FlatLocal || kind == ResourceKind::Global ||
	       kind == ResourceKind::Scratch;
}

struct MemoryInfo {
	ResourceKind            kind                     = ResourceKind::None;
	uint32_t                resource                 = 0;
	uint32_t                sampler                  = 0;
	uint32_t                offset                   = 0;
	uint32_t                secondary_offset         = 0;
	uint32_t                dmask                    = 0;
	uint32_t                data_dwords              = 1;
	uint32_t                data_bits                = 32;
	uint32_t                component_index          = 0;
	uint32_t                component_count          = 1;
	uint32_t                data_format              = 0;
	uint32_t                number_format            = 0;
	uint32_t                image_sample_flags       = 0;
	Decoder::ImageDimension image_dimension          = Decoder::ImageDimension::Unknown;
	uint32_t                image_address_components = 0;
	bool                    address_is_full                                       = false;
	bool                    data_signed                                           = false;
	bool                    typed                                                 = false;
	bool                    formatted                                             = false;
	bool                    image_has_mip                                         = false;
	bool                    image_r128                                            = false;
	bool                    image_cube                                            = false;
	bool                    idxen                                                 = false;
	bool                    offen                                                 = false;
	bool                    coherent                                              = false;
	bool                    planning_only                                         = false;

	[[nodiscard]] bool SupportsIndirectBufferLoad(ValueOpcode opcode) const {
		if (data_bits == 8u) return !formatted && opcode == ValueOpcode::LoadBufferU8;
		if (data_bits == 16u) return !formatted && opcode == ValueOpcode::LoadBufferU16;
		return data_bits == 32u && ((!formatted && opcode == ValueOpcode::ReadConstBuffer) ||
		       opcode == ValueOpcode::LoadBufferU32 || opcode == ValueOpcode::LoadBufferU32x2 ||
		       opcode == ValueOpcode::LoadBufferU32x3 || opcode == ValueOpcode::LoadBufferU32x4);
	}

	bool operator==(const MemoryInfo& other) const = default;
};

enum class ExportTargetKind { Unknown, Null, Position, Primitive, Parameter, Mrt, MrtZ };

struct ExportInfo {
	ExportTargetKind kind   = ExportTargetKind::Unknown;
	uint32_t         target = 0;
	uint32_t         index  = 0;
	uint32_t         en     = 0;
	bool             done   = false;
	bool             compr  = false;
	bool             vm     = false;

	bool operator==(const ExportInfo& other) const = default;
};

struct BufferResource {
	static constexpr uint32_t NoImageAlias = UINT32_MAX;
	static constexpr uint32_t NoIndirectBuffer = UINT32_MAX;
	static constexpr uint32_t IndexCheckBit       = 1u << 21u;
	static constexpr uint32_t MaxIndexCheckedSize = 0xf0000000u;

	uint32_t               source             = 0;
	uint32_t               descriptor_index   = UINT32_MAX;
	uint32_t               first_use_pc       = 0;
	uint32_t               max_byte_extent    = 0;
	uint32_t               packed_stride      = 0;
	Prospero::BufferFormat descriptor_format  = Prospero::BufferFormat::kInvalid;
	uint32_t               descriptor_swizzle = DstSel(4, 5, 6, 7);
	uint32_t               image_alias        = NoImageAlias;
	bool                   read               = false;
	bool                   written            = false;
	bool                   atomic             = false;
	bool                   formatted          = false;
	bool                   scalar             = false;
	bool                   live               = false;
	uint32_t               indirect_root              = NoIndirectBuffer;
	uint32_t               indirect_mapping_offset    = 0;
	uint32_t               indirect_search_iterations = 0;
	std::vector<uint32_t>  indirect_resources;

	bool operator==(const BufferResource& other) const = default;
};

enum class ImageMipMode { None, Dynamic };

constexpr uint32_t ShaderImageIdentitySwizzle = 0x00000facu;

struct ImageResource {
	static constexpr uint32_t NoIndirectImage = UINT32_MAX;

	uint32_t                      source            = 0;
	uint32_t                      descriptor_index  = UINT32_MAX;
	uint32_t                      first_use_pc      = 0;
	ImageResourceClass            resource_class    = ImageResourceClass::None;
	Prospero::TextureNumericClass numeric_class     = Prospero::TextureNumericClass::Unsupported;
	Decoder::ImageDimension       dimension         = Decoder::ImageDimension::Unknown;
	ImageMipMode                  mip_mode          = ImageMipMode::None;
	uint32_t                      mip_count         = 1;
	Prospero::BufferFormat        conversion_format = Prospero::BufferFormat::kInvalid;
	uint32_t                      shader_swizzle    = ShaderImageIdentitySwizzle;
	bool                          read              = false;
	bool                          written           = false;
	bool                          atomic            = false;
	bool                          atomic64          = false;
	bool                          unread_or_only    = false; // Every use is a 32-bit atomic OR with an unused result.
	bool                          sample_access_only = true; // Every use is a sample.
	bool                          unfiltered_access_only = true;
	bool                          depth_compare     = false;
	bool                          cube              = false;
	bool                          r128              = false;
	uint32_t                      indirect_root     = NoIndirectImage;
	uint32_t                      indirect_mapping_offset   = 0;
	uint32_t                      indirect_search_iterations = 0;
	std::vector<uint32_t>         indirect_resources;
	// A compare sample or gather of a color image: the sampler compare is done in the shader
	// (depth_compare is then cleared, so the image binds as a plain color image). The reference
	// is clamped like the guest format: 0 none, 1 [0, 1] (UNORM), 2 [-1, 1] (SNORM).
	bool                          emulated_compare           = false;
	uint8_t                       emulated_compare_reference = 0;
	// A PS4 UBNORM T# bound as UNORM: what is read is remapped to [-1, 1]. 0 none; 1 and 2 UBNORM
	// with 8- and 16-bit channels, (x * max - (max / 2 + 1)) / (max / 2), at least -1; 3 UBNORM_NZ,
	// x * 2 - 1.
	uint8_t                       gfx7_ubnorm                = 0;

	bool operator==(const ImageResource& other) const = default;
};

[[nodiscard]] constexpr bool IsSupportedAtomicImageFormat(Prospero::BufferFormat format, bool wide) {
	using F = Prospero::BufferFormat;
	// An atomic treats one or two 32-bit channels as a single word regardless of their numeric type.
	return wide ? format >= F::k32_32UInt && format <= F::k32_32Float
	            : format >= F::k32UInt && format <= F::k32Float;
}

// A k8UInt T# has no 32-bit texels for an atomic to update. The host binds the null image, which
// drops the update, as for a null T#, and allows this only for ORs whose result is unused.
[[nodiscard]] constexpr bool DropsAtomicUpdates(const ImageResource& image,
                                                Prospero::BufferFormat format) {
	return image.unread_or_only && format == Prospero::BufferFormat::k8UInt;
}

[[nodiscard]] constexpr Prospero::BufferFormat
RawSignedStorageFormat(const ImageResource& image, Prospero::BufferFormat format) {
	if (image.resource_class != ImageResourceClass::Storage || !image.written)
		return Prospero::BufferFormat::kInvalid;
	if (format == Prospero::BufferFormat::k32SInt && (image.atomic ? !image.atomic64 : !image.read))
		return Prospero::BufferFormat::k32UInt;
	if (format == Prospero::BufferFormat::k16SInt && !image.read && !image.atomic)
		return Prospero::BufferFormat::k16UInt;
	return Prospero::BufferFormat::kInvalid;
}

// A raw load of a kDepth k16UInt T# reads a D16 surface's codes. Vulkan cannot view D16 as
// R16Uint, so the host binds it as UNorm and the shader converts back.
[[nodiscard]] constexpr bool ReadsDepthBits(const ImageResource& image) {
	return image.conversion_format == Prospero::BufferFormat::k16UInt;
}

struct SamplerResource {
	static constexpr uint32_t NoIndirectSampler = UINT32_MAX;

	uint32_t source                = 0;
	uint32_t first_use_pc          = 0;
	// Native filtering/border variants share the original sampler's runtime descriptor.
	uint32_t snapshot_index        = 0;
	uint32_t indirect_root = NoIndirectSampler;
	uint32_t indirect_mapping_offset = 0;
	uint32_t indirect_search_iterations = 0;
	std::vector<uint32_t> indirect_resources;
	bool     force_point_filtering = false;
	bool     depth_compare         = false;
	bool     integer_border        = false;
	bool     gather_lod            = false;
	bool     texel_coords          = false; // An instruction takes coordinates in texels itself.
	bool     unnormalized          = false; // Coordinates are texels of the level sampled.
	// Of a sampler that takes texels: what bounds the level, as in its descriptor. MIN_LOD and
	// MAX_LOD, zero without mips, and LOD_BIAS.
	uint32_t texel_lods            = 0;
	uint32_t texel_lod_bias        = 0;
	// S# DEPTH_COMPARE_FUNC and bilinear XY filtering, for compares of emulated_compare images.
	uint8_t  emulated_compare_func   = 0;
	bool     emulated_compare_linear = false;

	bool operator==(const SamplerResource& other) const = default;
};

struct SampledResourcePair {
	uint32_t image        = 0;
	uint32_t sampler      = 0;
	uint32_t first_use_pc = 0;

	bool operator==(const SampledResourcePair& other) const = default;
};

enum class TessellationAttribute {
	LocalOutput,
	ControlInput,
	ControlOutput,
	EvaluationInput,
	PatchOutput,
	PatchInput,
	Factor
};
constexpr uint32_t NumTessellationAttributes =
    static_cast<uint32_t>(TessellationAttribute::Factor) + 1u;

enum class StageInputKind {
	VertexIndex,
	InvocationId,
	PrimitiveId,
	TessCoord,
	InstanceIndex,
	FragCoord,
	FrontFacing,
	PackedAncillary,
	Layer,
	SampleId,
	BaryCoordSmooth,
	BaryCoordSmoothSample,
	BaryCoordSmoothCentroid,
	BaryCoordNoPerspective,
	WorkgroupId,
	NumWorkgroups,
	LocalInvocationId,
	LocalInvocationIndex,
	GlobalInvocationId,
	Parameter,
	// Vulkan draw parameters, read by vertex shaders of GPU-side indirect draws.
	BaseVertex,
	BaseInstance,
};

enum class StageOutputKind {
	Position,
	Parameter,
	Mrt,
	Depth,
	SampleMask,
	PointSize,
	ClipDistance,
	CullDistance,
	Layer,
	ViewportIndex
};

struct PositionExportComponent {
	uint32_t clip_distance = UINT32_MAX;
	uint32_t cull_distance = UINT32_MAX;
	bool     point_size     = false;
	bool     layer          = false;
	bool     viewport       = false;
};

inline PositionExportComponent DecodePositionExportComponent(uint32_t control,
	                                                           uint32_t pos_index,
	                                                           uint32_t component) {
	PositionExportComponent result;
	if (pos_index == 0 || component >= 4) {
		return result;
	}

	uint32_t slot   = pos_index - 1;
	uint32_t vector = 3;
	for (uint32_t i = 0; i < 3; i++) {
		if ((control & (1u << (21u + i))) != 0) {
			if (slot == 0) {
				vector = i;
				break;
			}
			slot--;
		}
	}
	if (vector == 3) {
		return result;
	}

	if (vector == 0) {
		result.point_size = component == 0 && (control & (1u << 16u)) != 0;
		result.layer      = component == 2 && (control & (1u << 18u)) != 0;
		result.viewport   = component == 2 && (control & (1u << 19u)) != 0;
		return result;
	}

	const auto scalar = (vector - 1) * 4 + component;
	const auto lower  = (1u << scalar) - 1u;
	const auto clip   = control & 0xffu;
	const auto cull   = (control >> 8u) & 0xffu;
	if ((clip & (1u << scalar)) != 0) {
		result.clip_distance = std::popcount(clip & lower);
	}
	if ((cull & (1u << scalar)) != 0) {
		result.cull_distance = std::popcount(cull & lower);
	}
	return result;
}

struct StageInput {
	StageInputKind kind            = StageInputKind::VertexIndex;
	uint32_t       location        = 0;
	uint32_t       component_count = 1;
	std::string    debug_name;
	bool           per_vertex = false;

	bool operator==(const StageInput& other) const = default;
};

struct StageOutput {
	StageOutputKind kind     = StageOutputKind::Parameter;
	uint32_t        index    = 0;
	uint32_t        location = 0;
	std::string     debug_name;

	bool operator==(const StageOutput& other) const = default;
};

inline constexpr uint32_t FirstImageBinding           = 1u;
inline constexpr uint32_t FirstComparisonImageBinding = 22u;
inline constexpr uint32_t FirstStorageImageBinding    = 29u;
inline constexpr uint32_t ImageBindingCount           = 48u;

enum class DescriptorBindingKind : uint32_t {
	Buffers  = 0u,
	Samplers = FirstImageBinding + ImageBindingCount,
	Gds,
	BdaPagetable,
	FaultBuffer,
	FlattenedSrt,
	ShaderData,
	SharedMemory,
	Count,
};

static_assert(static_cast<uint32_t>(DescriptorBindingKind::Samplers) == 49u);
static_assert(static_cast<uint32_t>(DescriptorBindingKind::Count) == 56u);

struct PushData {
	static constexpr uint32_t DwordCount = 32;
	// Mesh draws: count, base vertex, base instance, index size, index address lo/hi; emulated
	// mesh shaders add workgroups per instance, index region offset, record address lo/hi. A
	// draw past the host workgroup limits runs in slices: the slice's first workgroup and
	// instance follow.
	static constexpr uint32_t MeshBaseGroupDword    = 10;
	static constexpr uint32_t MeshBaseInstanceDword = 11;
	static constexpr uint32_t MeshDrawDwordCount    = 12;
	// User clip planes 0..N, four dwords each. Mesh draws have none (see pipelineCache), so the
	// planes start where the mesh slice bases are.
	static constexpr uint32_t UserClipPlaneDword = 10;
	// The last two dwords carry the scaled-image masks at run time (see ScaledImageMaskSpecId):
	// vertex, mesh and compute stages read the first, pixel shaders the second.
	static constexpr uint32_t ScaledMaskDword      = DwordCount - 2u;
	static constexpr uint32_t PixelScaledMaskDword = DwordCount - 1u;
	static constexpr uint32_t AllocatableDwords    = ScaledMaskDword;
	static constexpr uint32_t NoStart    = UINT32_MAX;
	std::array<uint32_t, DwordCount> dwords {};

	[[nodiscard]] static constexpr bool CanFit(uint32_t start, uint32_t size) {
		return size != 0 && start <= AllocatableDwords && size <= AllocatableDwords - start;
	}
	[[nodiscard]] static constexpr uint32_t StartFor(uint32_t cursor, uint32_t size) {
		return CanFit(cursor, size) ? cursor : NoStart;
	}
};

static_assert(sizeof(PushData) == 128);

// Specialization constants of every shader for downscaled images (debug.capy.res_scale): the
// host/guest size ratio (float, default 1) and a mask with one bit per image resource (index
// in ShaderInfo::images, first 31) whose host image is scaled, plus ScaledRenderTargetBit
// when a pixel shader's render targets are scaled (FragCoord is then divided by the scale).
inline constexpr uint32_t ResolutionScaleSpecId = 100;
inline constexpr uint32_t ScaledImageMaskSpecId = 101;
inline constexpr uint32_t ScaledRenderTargetBit = 1u << 31u;
// Compute: the dispatch covers the downscaled image instead of the guest one; workgroup and
// invocation IDs are mapped back to the guest thread of the same image position. Image
// resources then use the first 30 bits.
inline constexpr uint32_t ScaledDispatchBit = 1u << 30u;
// Set when the stage's scaled images are shadow maps (debug.capy.shadow_scale): the scale
// constant is then the shadow scale. Image resources use the first 29 bits.
inline constexpr uint32_t ShadowScaleBit       = 1u << 29u;
inline constexpr uint32_t ScaledImageResources = 29u;

// Emulated mesh shaders store every output vertex as a record holding the stage outputs in
// order: Position and Parameter take 4 dwords, Layer and each clip/cull distance one.
[[nodiscard]] inline uint32_t MeshRecordOutputDwords(StageOutputKind kind) {
	return kind == StageOutputKind::Position || kind == StageOutputKind::Parameter ? 4u : 1u;
}

[[nodiscard]] inline uint32_t MeshRecordDwords(const std::vector<StageOutput>& outputs) {
	uint32_t dwords = 0;
	for (const auto& output: outputs) {
		dwords += MeshRecordOutputDwords(output.kind);
	}
	return dwords;
}
constexpr uint32_t NativePushConstantSize = sizeof(PushData);

[[nodiscard]] constexpr uint32_t NativeBinding(ShaderType stage, DescriptorBindingKind kind) {
	const uint32_t group = stage == ShaderType::Pixel                    ? 1u
	                       : stage == ShaderType::TessellationControl    ? 2u
	                       : stage == ShaderType::TessellationEvaluation ? 3u
	                                                                     : 0u;
	return static_cast<uint32_t>(kind) +
	       group * static_cast<uint32_t>(DescriptorBindingKind::Count);
}

[[nodiscard]] constexpr ImageResourceClass ImageBindingResourceClass(DescriptorBindingKind kind) {
	const auto value = static_cast<uint32_t>(kind);
	if (value >= FirstImageBinding && value < FirstStorageImageBinding) {
		return ImageResourceClass::Sampled;
	}
	if (value >= FirstStorageImageBinding &&
	    value < static_cast<uint32_t>(DescriptorBindingKind::Samplers)) {
		return ImageResourceClass::Storage;
	}
	return ImageResourceClass::None;
}

[[nodiscard]] constexpr uint32_t ImageBindingIndex(DescriptorBindingKind kind) {
	return static_cast<uint32_t>(kind) - FirstImageBinding;
}

[[nodiscard]] constexpr std::optional<DescriptorBindingKind>
DescriptorBindingForImage(const ImageResource& image) {
	constexpr uint32_t SampledFloatBinding = 1u;
	constexpr uint32_t SampledUintBinding  = 8u;
	constexpr uint32_t SampledSintBinding  = 15u;
	constexpr uint32_t StorageFloatBinding = FirstStorageImageBinding;
	constexpr uint32_t StorageUintBinding  = StorageFloatBinding + 5u;
	constexpr uint32_t AtomicUintBinding   = StorageUintBinding + 5u;

	uint32_t base    = 0;
	bool     sampled = false;
	if (image.resource_class == ImageResourceClass::Sampled) {
		if (image.atomic) {
			return std::nullopt;
		}
		sampled = true;
		switch (image.numeric_class) {
			case Prospero::TextureNumericClass::Float:
				base = image.depth_compare ? FirstComparisonImageBinding : SampledFloatBinding;
				break;
			case Prospero::TextureNumericClass::Uint: base = SampledUintBinding; break;
			case Prospero::TextureNumericClass::Sint: base = SampledSintBinding; break;
			case Prospero::TextureNumericClass::Unsupported: return std::nullopt;
			default: return std::nullopt;
		}
		if (image.depth_compare && image.numeric_class != Prospero::TextureNumericClass::Float) {
			return std::nullopt;
		}
	} else if (image.resource_class == ImageResourceClass::Storage) {
		if (image.atomic) {
			if (image.numeric_class != Prospero::TextureNumericClass::Uint) {
				return std::nullopt;
			}
			base = AtomicUintBinding + (image.atomic64 ? 5u : 0u);
		} else {
			switch (image.numeric_class) {
				case Prospero::TextureNumericClass::Float: base = StorageFloatBinding; break;
				case Prospero::TextureNumericClass::Uint: base = StorageUintBinding; break;
				case Prospero::TextureNumericClass::Sint:
				case Prospero::TextureNumericClass::Unsupported: return std::nullopt;
				default: return std::nullopt;
			}
		}
	} else {
		return std::nullopt;
	}

	uint32_t dimension = 0;
	switch (image.dimension) {
		case Decoder::ImageDimension::Dim1D: break;
		case Decoder::ImageDimension::Dim1DArray: dimension = 1u; break;
		case Decoder::ImageDimension::Dim2D: dimension = 2u; break;
		case Decoder::ImageDimension::Dim2DArray: dimension = 3u; break;
		case Decoder::ImageDimension::Dim2DMsaa:
			if (!sampled) {
				return std::nullopt;
			}
			dimension = 4u;
			break;
		case Decoder::ImageDimension::Dim2DMsaaArray:
			if (!sampled) {
				return std::nullopt;
			}
			dimension = 5u;
			break;
		case Decoder::ImageDimension::Dim3D: dimension = sampled ? 6u : 4u; break;
		case Decoder::ImageDimension::Unknown: return std::nullopt;
		default: return std::nullopt;
	}
	return static_cast<DescriptorBindingKind>(base + dimension);
}

struct Bindings {
	std::array<uint32_t, static_cast<size_t>(DescriptorBindingKind::Count)> descriptor_counts {};
	uint64_t descriptor_mask = 0;
	uint32_t push_data_start_dword = PushData::NoStart;
	uint32_t dispatch_thread_dword = PushData::NoStart;
	// Compute shaders reading workgroup ids: three shader-data dwords added to gl_WorkGroupID
	// (0 unless the renderer splits a dispatch past maxComputeWorkGroupCount into pieces).
	uint32_t group_base_dword = PushData::NoStart;
	uint32_t memory_offset_dword = 0;

	[[nodiscard]] uint32_t ShaderDataDwords() const {
		return memory_offset_dword +
		       (descriptor_counts[static_cast<size_t>(DescriptorBindingKind::Buffers)] + 3u) / 4u;
	}
	[[nodiscard]] bool UsesPushData() const {
		return push_data_start_dword != PushData::NoStart;
	}
	void AdvancePushData(uint32_t& cursor) const {
		if (UsesPushData()) {
			cursor = push_data_start_dword + ShaderDataDwords();
		}
	}

	bool operator==(const Bindings& other) const = default;
};

struct ShaderInfo {
	static constexpr uint32_t MaxBufferRoots  = 64;
	static constexpr uint32_t MaxImages       = 128;
	static constexpr uint32_t MaxSamplers     = 32;

	std::vector<BufferResource>      buffers;
	std::vector<ImageResource>       images;
	std::vector<SamplerResource>     samplers;
	std::vector<SampledResourcePair> sampled_pairs;
	std::vector<StageInput>          inputs;
	std::vector<StageOutput>         outputs;
	std::vector<uint32_t>            user_data_registers;
	std::array<uint8_t, 32>          vertex_fetch_components {};
	int32_t                          vertex_offset_sgpr = -1;
	int32_t                          instance_offset_sgpr = -1;
	// The prolog seeded the index VGPRs without the offset SGPRs above, which the Vulkan draw
	// then adds (KytyPS5 pull request #2829; `debug.capy.fetch_offset_once`, see ResolveDrawOffsets).
	bool                             fetch_offsets_once = false;
	bool                            has_bitwise_xor               = false;
	bool                            uses_dma                      = false;
	bool                            uses_swizzle                  = false;
	bool                            uses_lds                      = false;
	bool                            uses_gds                      = false;
	bool                            uses_flattened_srt            = false;
	bool                            uses_dispatch_threads         = false;
	bool                            bvh                           = false;
	bool                            subgroup_ballot               = false;
	bool                            subgroup_barrier              = false;
	bool                            subgroup_shuffle              = false;
	bool                            subgroup_local_invocation_id  = false;
	bool                            helper_invocation             = false;
	bool                            compute_derivatives           = false;
	bool                            image_gather_extended         = false;
	bool                            function_lds                  = false;
	// Dwords a per-invocation (function) LDS needs when every access has a constant address;
	// 0 when an address is dynamic (the full LDS is then declared).
	uint32_t                        function_lds_dwords           = 0;
	bool                            function_scratch              = false;
	bool                            pixel_valid_mask              = false;
	bool                            buffer_int64_atomics          = false;
	bool                            buffer_u8                     = false;
	bool                            buffer_u16                    = false;
	bool                            shared_int64_atomics          = false;
	bool                            coherent_buffers              = false;
	bool                            float64                       = false;
	// Wave-ordered DS_ORDERED_COUNT (OrderedCount.h): the renderer resets its turn counters before
	// each dispatch.
	bool                            ordered_count                 = false;

	bool operator==(const ShaderInfo& other) const = default;
};

struct DescriptorSource {
	struct IndirectDescriptor {
		struct SelectorRead {
			struct CountedRows {
				uint32_t source = UINT32_MAX;
				uint32_t stride = 0; // Byte spacing between selector rows, not their length.

				bool operator==(const CountedRows& other) const = default;
			};
			struct MaskRanks {
				uint32_t source = UINT32_MAX;
				uint32_t stride = 0; // Byte spacing of the mask words its load can address.
				uint32_t offset = 0;

				bool operator==(const MaskRanks& other) const = default;
			};
			uint32_t source = UINT32_MAX;
			uint32_t stride = 0;
			uint32_t offset = 0;
			// V#-strided reads select records first_record + k * record_step.
			uint32_t first_record = 0;
			uint32_t record_step = 1;
			uint32_t maximum = UINT32_MAX;
			uint32_t zero_above = UINT32_MAX; // Larger fields select row zero before the maximum.
			uint32_t bit_offset = 0;
			uint32_t bit_mask = UINT32_MAX;
			bool global = false;
			// Four or eight DWORD bitmap words per record; set ranks subtract from the last key.
			bool bitset = false;
			std::optional<CountedRows> rows;
			std::vector<std::pair<uint32_t, uint32_t>> byte_ranges;
			std::optional<uint32_t> excluded; // A guard keeps this key from the read.
			std::optional<MaskRanks> ranks;   // Records are the bits some mask word sets.

			bool operator==(const SelectorRead& other) const = default;
		};
		struct PointerTable {
			uint32_t offset = 0;
			uint32_t stride = 0;
			uint32_t count = 1;
			bool indexed = false; // Parent pointers use raw MUBUF record addressing.

			bool operator==(const PointerTable& other) const = default;
		};
		std::optional<SelectorRead> selector;
		std::optional<uint32_t> table_maximum;
		std::optional<PointerTable> pointer_table;
		uint32_t table_source    = 0;
		uint32_t table_offset    = 0;
		uint32_t table_immediate = 0;
		uint32_t table_stride    = 0;
		uint32_t table_record_bytes = 0;
		bool     table_scalar = false;
		bool     indexed = false;
		bool     signed_count = false;
		// CapyPS5: no bound covers the key; key_count only caps the rows captured, and a row that
		// cannot be read or decoded reads as a null descriptor (debug.capy.indirect_table_cap).
		bool     capped = false;
		uint32_t workgroup_axis  = UINT32_MAX;
		// Nonzero shift: workgroup keys are (selector_first + ID) * multiplier >> shift.
		uint32_t workgroup_multiplier = 0;
		uint32_t workgroup_shift      = 0;
		Value    key_count;
		// First selector index, workgroup key base, or first descriptor key for a direct or bitmap
		// range.
		Value                 selector_first;
		Value    selector_mask;
		std::vector<uint32_t> sources;

		bool operator==(const IndirectDescriptor& other) const = default;
	};

	std::array<Value, 8>         dwords {};
	uint32_t                     dword_count = 0;
	std::optional<IndirectDescriptor> indirect_descriptor;

	bool operator==(const DescriptorSource& other) const = default;
};

struct SrtRead {
	Value    value;
	uint32_t flat_offset = 0;

	bool operator==(const SrtRead& other) const = default;
};

struct ResourceBlock {
	// Conditional successors are ordered true, false; an empty condition follows every edge.
	Value                 condition;
	std::vector<uint32_t> successors;
	std::vector<uint32_t> sources;
	std::vector<uint32_t> images;
	std::vector<uint32_t> srt_reads;
};

// Stable shader metadata consumed by the renderer after native IR has been discarded.
struct CompiledShaderInfo {
	ShaderType                    stage               = ShaderType::Unknown;
	uint64_t                      shader_hash         = 0;
	uint32_t                      wave_size           = 64;
	uint32_t                      user_data_base      = 0;
	uint32_t                      user_data_count     = 64;
	uint32_t                      scratch_dwords      = 0;
	uint32_t                      param_export_mask   = 0;
	bool                          has_address_writes  = false;
	// A mesh program emulated as a compute shader (bound and dispatched on the compute point).
	bool                          mesh_compute        = false;
	ShaderInfo                    info;
	Bindings                      bindings;
};

struct UniformFillPlan {
	UniformFill          fill;
	std::array<Value, 4> values;
	// The runtime limits of `index < limit` guards (the smallest applies), empty without them.
	std::array<Value, 2> limits;
};

// Resource analysis retained by the shader cache. It owns immutable descriptor/SRT,
// condition and fill values without translated blocks, plus reusable evaluation scratch.
// One scanned descriptor table: the inputs that determine the scan, and what it produced.
struct ScanCacheEntry {
	static constexpr size_t ChildWords = 9u; // Eight descriptor DWORDs and their count.
	static constexpr size_t MaxEntries = 64u;

	uint32_t              source_index   = 0;
	uint32_t              resource_index = 0;
	uint64_t              table_base     = 0;
	uint64_t              table_size     = 0;
	uint64_t              first          = 0;
	uint64_t              step           = 0;
	uint64_t              count          = 0;
	uint32_t              dword_count    = 0;
	uint32_t              read_dwords    = 0;
	uint64_t              content_hash   = 0;
	std::vector<uint32_t> children;
	std::vector<uint32_t> mapping;

	// Everything except the table bytes; a match with other bytes is a stale entry to replace.
	[[nodiscard]] bool SameInputs(const ScanCacheEntry& other) const {
		return source_index == other.source_index && resource_index == other.resource_index &&
		       table_base == other.table_base && table_size == other.table_size &&
		       first == other.first && step == other.step && count == other.count &&
		       dword_count == other.dword_count && read_dwords == other.read_dwords;
	}
};

struct ResourcePlan {
	struct SelectorKeys {
		uint32_t              source = UINT32_MAX;
		std::vector<uint32_t> values;
		bool                  resolved = false;
	};

	struct EvaluationContext {
		struct Entry {
			uint64_t value      = 0;
			uint64_t generation = 0;
		};

		std::vector<Entry> values;
		uint64_t           generation = 0;
		const SrtWalker*    session = nullptr;
		Value              active_mask;
		uint8_t            read_policy = 0;
	};

	ResourcePlan();
	~ResourcePlan();

	ResourcePlan(const ResourcePlan&)            = delete;
	ResourcePlan& operator=(const ResourcePlan&) = delete;
	ResourcePlan(ResourcePlan&&) noexcept;
	ResourcePlan& operator=(ResourcePlan&& other) noexcept;

	ShaderType                    stage           = ShaderType::Unknown;
	uint64_t                      shader_hash     = 0;
	uint32_t                      user_data_base  = 0;
	uint32_t                      user_data_count = 64;
	std::list<Inst>                     value_storage;
	std::vector<MemoryInfo>             memory_info;
	std::vector<DescriptorSource>       descriptor_sources;
	std::vector<uint32_t>               selector_groups;
	// One entry per shared selector domain (its first source); the keys resolved for a
	// materialization live in the evaluating thread's EvaluationScratch::selector_keys.
	std::vector<SelectorKeys>           selector_keys;
	std::vector<ResourceBlock>          control_flow;
	std::unordered_map<const Inst*, std::vector<uint32_t>> control_phi_predecessors;
	std::vector<SrtRead>                srt_reads;
	bool                                requires_specialization_memory = false;
	std::vector<std::pair<uint64_t, uint64_t>> source_reads;
	// Function-table ranges a linked call was resolved from. A write overlapping one of them
	// makes the linked target stale, so the dispatch must be rejected.
	std::vector<std::pair<uint64_t, uint64_t>> call_table_reads;
	bool                                capture_specialization_reads = false;
	bool                                srt_plan_complete          = false;
	bool                                resource_tracking_complete = false;
	ShaderInfo                          info;
	UniformFillPlan                     uniform_fill;
	std::unique_ptr<Xbyak::CodeGenerator> srt_code;
	// CompileSrtWalker's plan of the flattened SRT for any host: the tables reached from user
	// data pointers (and pointers inside them), parents first. A table is read in one go and its
	// dwords go to their flat slots and evaluation memos (SrtWalker::RefreshFlatTables).
	struct SrtFlatRead {
		int32_t  offset           = 0;
		uint32_t flat_offset      = 0;
		uint32_t evaluation_index = 0;
	};
	struct SrtFlatTable {
		uint32_t                 parent         = UINT32_MAX; // UINT32_MAX: a user data pointer
		int32_t                  pointer_offset = 0; // user data dword, or byte offset in the parent
		int32_t                  first          = 0;
		int32_t                  last           = 0;
		std::vector<SrtFlatRead> reads;
	};
	std::vector<SrtFlatTable> srt_flat_tables;
	uint32_t                  srt_flat_user_data_count = 0;
	// Scratch for nested clean/EXEC memos, activity and material keys. The GPU thread uses the
	// plan's own; a thread that registered a scratch table (the draw prefetch) uses its own per
	// plan, so both can materialize the same plan at once.
	struct EvaluationScratch {
		std::deque<EvaluationContext> evaluation_contexts;
		std::vector<uint8_t>          active_sources;
		std::vector<uint8_t>          active_images;
		std::vector<uint8_t>          visited_blocks;
		std::vector<uint8_t>          reachable_blocks;
		std::vector<uint32_t>         pending_blocks;
		std::vector<uint32_t>         material_keys;
		std::vector<SelectorKeys>     selector_keys;
		std::vector<uint32_t>         flat_words;
		std::vector<size_t>           flat_bases;
		// Results of scanning large descriptor tables, reused while the table bytes are unchanged.
		std::vector<ScanCacheEntry>   scan_cache;
	};
	using ScratchTable = std::unordered_map<const ResourcePlan*, EvaluationScratch>;
	[[nodiscard]] EvaluationScratch& Scratch() const;
	// The calling thread evaluates with its own scratch (nullptr: the plans' own again).
	static void UseThreadScratch(ScratchTable* table);
	[[nodiscard]] static bool UsesThreadScratch();
	// Evaluation slots are given out when the plan is extracted (AssignEvaluationSlots); a value
	// evaluated later gets one lazily, on the GPU thread only.
	void AssignEvaluationSlots();
	mutable uint32_t          evaluation_value_count = 0;
	mutable EvaluationScratch gpu_scratch;
};

struct Program: ResourcePlan {
	// PS4 pixel and compute shaders: where the code lives in guest memory (see S_GETPC_B64).
	uint64_t guest_code_base = 0;

	Program() = default;
	~Program();

	Program(const Program&)            = delete;
	Program& operator=(const Program&) = delete;
	Program(Program&&) noexcept         = default;
	Program& operator=(Program&& other) noexcept;
	CompiledShaderInfo TakeCompiledInfo() &&;

	std::vector<std::unique_ptr<Block>> block_storage;
	BlockList                           blocks;
	uint32_t                      wave_size      = 64;
	uint32_t                      scratch_dwords = 0;
	// The host group is rounded up to whole waves: the added lanes start out of EXEC.
	bool                          whole_wave_workgroup = false;
	bool                          dispatcher_fallback = false;
	CFG::FailureKind              cfg_failure_kind    = CFG::FailureKind::None;
	std::string                   fallback_reason;
	// The first identity removal keeps only the folded U32 constant of the SetScalarRegister.
	struct ScalarWrite {
		uint32_t    pc;
		ScalarReg   reg;
		const Inst* set;
		Value       value;
	};
	std::vector<ScalarWrite>      scalar_writes;
	// Typed memory and export instructions reference shader-local metadata by dense index.
	// Decoder-only details (such as NSA register numbers) have already become IR operands.
	std::vector<ExportInfo>       export_info;
	bool                          has_address_writes = false;
	bool                          shader_info_complete = false;
	Bindings                      bindings;

};

uint32_t StorageBufferElementBits(const Program& program, const MemoryInfo& memory);

std::string ProgramToString(const Program& program);

void  ValidateProgram(const Program& program);
bool  EquivalentValue(const ResourcePlan& program, Value left, Value right);
bool  EquivalentSelectorDomain(const ResourcePlan& program,
                               const DescriptorSource::IndirectDescriptor& left,
                               const DescriptorSource::IndirectDescriptor& right);
Value ResolveInvariantPhi(const ResourcePlan& program, Value value);
Value ResolveActiveU32(Value value, Value active);

} // namespace Libs::Graphics::ShaderRecompiler::IR

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SHADERIR_H_ */
