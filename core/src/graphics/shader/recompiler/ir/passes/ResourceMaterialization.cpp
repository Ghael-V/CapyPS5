// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#include "common/debugFlags.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"

#include "common/assert.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/shader/recompiler/BufferFormat.h"
#include "graphics/shader/recompiler/frontend/decode/Gfx7Ops.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/shaderBindings.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <functional>
#include <numeric>
#include <xxhash.h>
#include <unordered_map>
#include <unordered_set>

namespace Libs::Graphics::ShaderRecompiler::IR {
// Why the last MaterializeResources call on this thread failed (diagnostics).
static thread_local const char* t_materialize_failure = "";
static thread_local std::string t_specialization_failure;


uint64_t BufferBindingSize(const BufferResource& resource, const ShaderBufferResource& descriptor) {
	const auto size = descriptor.GetSize();
	// OOB_SELECT=2 tests only NumRecords != 0. A zero-stride vector access still spans its payload.
	if (!resource.scalar && size != 0u && descriptor.Stride() == 0u && descriptor.OutOfBounds() == 2u)
		return std::max(size, uint64_t {resource.max_byte_extent});
	return size;
}

namespace {

constexpr uint64_t AddressMask            = 0x0000ffffffffffffull;
constexpr uint64_t MaxCountedRowEntries   = uint64_t {1} << 22u;

bool SpecializationFail(std::string_view message) {
	std::fprintf(stderr, "shader resource specialization failed: %.*s\n",
	             static_cast<int>(message.size()), message.data());
	t_specialization_failure.assign(message);
	t_materialize_failure = t_specialization_failure.c_str();
	return false;
}

Decoder::ImageDimension DescriptorDimension(const DescriptorValue&  descriptor,
                                            Decoder::ImageDimension requested) {
	const bool is_array = requested == Decoder::ImageDimension::Dim1DArray ||
	                      requested == Decoder::ImageDimension::Dim2DArray ||
	                      requested == Decoder::ImageDimension::Dim2DMsaaArray;
	switch (static_cast<Prospero::ImageType>((descriptor.dwords[3] >> 28u) & 0xfu)) {
		case Prospero::ImageType::kColor1D: return Decoder::ImageDimension::Dim1D;
		case Prospero::ImageType::kColor1DArray:
			if (is_array) {
				return Decoder::ImageDimension::Dim1DArray;
			}
			return Decoder::ImageDimension::Dim1D;
		case Prospero::ImageType::kColor3D: return Decoder::ImageDimension::Dim3D;
		case Prospero::ImageType::kCube: return Decoder::ImageDimension::Dim2DArray;
		case Prospero::ImageType::kColor2DArray:
			if (is_array) {
				return Decoder::ImageDimension::Dim2DArray;
			}
			return Decoder::ImageDimension::Dim2D;
		case Prospero::ImageType::kColor2DMsaaArray:
			if (is_array) {
				return Decoder::ImageDimension::Dim2DMsaaArray;
			}
			return Decoder::ImageDimension::Dim2DMsaa;
		case Prospero::ImageType::kColor2D: return Decoder::ImageDimension::Dim2D;
		case Prospero::ImageType::kColor2DMsaa: return Decoder::ImageDimension::Dim2DMsaa;
		default: return Decoder::ImageDimension::Unknown;
	}
}

// A 2D MSAA T# that a directly bound image only samples, without compare, with DIM 2D: the
// hardware reads sample 0 (an RDNA2 measurement, AnyPS5 #7803), so the image is declared 2D and
// the host binds a copy of sample 0 (TextureCache::FindFirstSampleTexture). SPIR-V cannot sample
// a multisampled image. Adapted from KytyPS5 pull request #2650 (KytyPS5 contributors).
bool ReadsFirstSample(const ImageResource& image) {
	return image.resource_class == ImageResourceClass::Sampled &&
	       image.dimension == Decoder::ImageDimension::Dim2D && image.sample_access_only &&
	       !image.depth_compare && !image.r128;
}

bool NullImageDescriptor(const DescriptorValue& descriptor) {
	return descriptor.dwords[0] == 0 && (descriptor.dwords[1] & 0xffu) == 0;
}

bool NullBufferDescriptor(Value value) {
	const auto* handle = value.Resolve().TryInstruction();
	if (handle == nullptr || handle->GetOpcode() != ValueOpcode::GetBufferResource ||
	    handle->NumArgs() != 4u) return false;
	for (size_t index = 0; index < 4u; ++index)
		if (handle->Arg(index).Resolve() != Value(0u)) return false;
	return true;
}

bool ValidImageDescriptor(const DescriptorValue& descriptor, bool r128 = false) {
	const auto& words = descriptor.dwords;
	// Reject texture descriptors with nonzero reserved bits.
	if ((words[1] & 0x20000000u) != 0u || (words[2] & 0x70003000u) != 0u ||
	    (!r128 && ((words[4] & 0xe000e000u) != 0u || (words[5] & 0xf9000000u) != 0u ||
	               (words[6] & 0x00007b00u) != 0u))) {
		return false;
	}
	const auto type   = static_cast<Prospero::ImageType>((descriptor.dwords[3] >> 28u) & 0xfu);
	const auto format = static_cast<Prospero::BufferFormat>((descriptor.dwords[1] >> 20u) & 0x1ffu);
	if (type < Prospero::ImageType::kColor1D || format == Prospero::BufferFormat::kInvalid ||
	    format > Prospero::BufferFormat::kBc7Srgb) {
		return false;
	}
	if (r128 && type != Prospero::ImageType::kColor1D && type != Prospero::ImageType::kColor2D &&
	    type != Prospero::ImageType::kColor2DMsaa) {
		return false;
	}
	if (!IsValidImageSwizzle(words[3] & 0xfffu)) return false;
	const bool array = type == Prospero::ImageType::kColor1DArray ||
	                   type == Prospero::ImageType::kColor2DArray ||
	                   type == Prospero::ImageType::kColor2DMsaaArray ||
	                   type == Prospero::ImageType::kCube;
	if (array && ((words[4] >> 16u) & 0x1fffu) > (words[4] & 0x1fffu)) {
		return false;
	}
	const auto base_level = (words[3] >> 12u) & 0xfu;
	const auto last_level = (words[3] >> 16u) & 0xfu;
	if (type == Prospero::ImageType::kColor2DMsaa ||
	    type == Prospero::ImageType::kColor2DMsaaArray) {
		const auto max_mip    = (descriptor.dwords[5] >> 4u) & 0xfu;
		return base_level == 0 && last_level >= 1 && last_level <= 3 &&
		       (r128 || max_mip == last_level);
	}
	return base_level <= last_level;
}

uint32_t DescriptorImageSwizzle(const DescriptorValue& descriptor) {
	return descriptor.dwords[3] & 0xfffu;
}

// Reads the format's channels in order, a missing Y or Z as 0 and a missing W as 1.
uint32_t FormatFillSwizzle(Prospero::BufferFormat format) {
	switch (Format::GetFormatInfo(format).component_count) {
		case 1: return DstSel(4, 0, 0, 1);
		case 2: return DstSel(4, 5, 0, 1);
		case 3: return DstSel(4, 5, 6, 1);
		default: return ShaderImageIdentitySwizzle;
	}
}

Prospero::BufferFormat ImageConversionFormat(Prospero::BufferFormat format) {
	return Prospero::RemapTextureFormat(format) != format ? format
	                                                      : Prospero::BufferFormat::kInvalid;
}

bool ValidatePackedUnormSampling(const ResourcePlan& program, const ResourceSnapshot& snapshot,
                                 uint32_t image_index) {
	ShaderTextureResource texture;
	std::copy_n(snapshot.images[image_index].dwords.begin(), std::size(texture.fields),
	            texture.fields);
	if (texture.Type() != Prospero::ImageType::kColor2D ||
	    texture.BaseLevel() != texture.LastLevel() || texture.MinLod() != 0u ||
	    texture.CornerSample()) {
		return SpecializationFail("packed UNorm sampling requires a centered, single-mip 2D image");
	}
	for (const auto& pair: program.info.sampled_pairs) {
		if (pair.image != image_index) continue;
		if (pair.sampler >= snapshot.samplers.size() ||
		    program.descriptor_sources[program.info.samplers[pair.sampler].source].indirect_descriptor) {
			return SpecializationFail("packed UNorm sampling requires a direct sampler");
		}
		ShaderSamplerResource sampler;
		std::copy_n(snapshot.samplers[pair.sampler].dwords.begin(), std::size(sampler.fields),
		            sampler.fields);
		const auto linear = static_cast<uint32_t>(Prospero::SamplerFilter::kBilinear);
		const auto clamp = static_cast<uint32_t>(Prospero::SamplerClampMode::kClampLastTexel);
		if (sampler.XyMagFilter() != linear || sampler.XyMinFilter() != linear ||
		    sampler.ClampX() != clamp || sampler.ClampY() != clamp ||
		    sampler.ForceUnormCoords() || sampler.MaxAnisoRatio() != 0u ||
		    sampler.FilterMode() != 0u || sampler.MinLod() != 0u || sampler.ForceSrgb() ||
		    sampler.TruncCoord() || (sampler.fields[0] & (1u << 19u)) != 0u) { // MC_COORD_TRUNC
			return SpecializationFail(fmt::format(
			    "packed UNorm image {} requires normalized bilinear clamp sampling (sampler {})",
			    image_index, pair.sampler));
		}
	}
	return true;
}

enum class SamplerClass : uint8_t { Float, Integer };

SamplerClass ClassifySampler(const ImageResource& image) {
	return image.numeric_class == Prospero::TextureNumericClass::Uint ||
	               image.numeric_class == Prospero::TextureNumericClass::Sint
	           ? SamplerClass::Integer : SamplerClass::Float;
}

bool DescriptorIsCube(const DescriptorValue& descriptor) {
	return static_cast<Prospero::ImageType>((descriptor.dwords[3] >> 28u) & 0xfu) ==
	       Prospero::ImageType::kCube;
}

uint32_t ImageMipCount(const ImageResource& image, const DescriptorValue& descriptor) {
	if (image.mip_mode != ImageMipMode::Dynamic || NullImageDescriptor(descriptor)) {
		return 1;
	}
	const auto base = (descriptor.dwords[3] >> 12u) & 0xfu;
	const auto last = (descriptor.dwords[3] >> 16u) & 0xfu;
	return last - base + 1u;
}

bool DecodeBufferDescriptor(const DescriptorValue& descriptor, ShaderBufferResource& result) {
	if (descriptor.dword_count != std::size(result.fields)) {
		return false;
	}
	std::copy_n(descriptor.dwords.begin(), std::size(result.fields), result.fields);
	return true;
}

const DescriptorSource* Source(const ResourcePlan& program, uint32_t source) {
	if (source >= program.descriptor_sources.size()) {
		return nullptr;
	}
	return &program.descriptor_sources[source];
}

// Whether an image root reads a table whose key no bound covers (IndirectDescriptor::capped).
bool CappedImageRoot(const ResourcePlan& program, uint32_t root) {
	if (root >= program.info.images.size()) return false;
	const auto* source = Source(program, program.info.images[root].source);
	return source != nullptr && source->indirect_descriptor && source->indirect_descriptor->capped;
}

void MarkCleanReads(const std::unordered_set<const Inst*>& planned_reads,
                    const DescriptorSource* source, Value extra = {}) {
	if (source == nullptr && extra.IsEmpty()) {
		return;
	}
	std::vector<Value> pending;
	if (source != nullptr) {
		pending.assign(source->dwords.begin(), source->dwords.begin() + source->dword_count);
	}
	if (!extra.IsEmpty()) pending.push_back(extra);
	std::vector<const Inst*> visited;
	while (!pending.empty()) {
		auto* inst = pending.back().Resolve().TryInstruction();
		pending.pop_back();
		if (inst == nullptr || std::ranges::find(visited, inst) != visited.end()) {
			continue;
		}
		visited.push_back(inst);
		if (planned_reads.contains(inst)) {
			auto flags = inst->Flags<SrtReadFlags>();
			flags.clean = 1u;
			inst->SetFlags(flags);
		}
		for (size_t arg = 0; arg < inst->NumArgs(); arg++) {
			pending.push_back(inst->Arg(arg));
		}
	}
}

bool ReadTable(uint64_t base, uint64_t size, uint64_t offset,
               const SrtRuntime& runtime, std::span<uint32_t> words) {
	const auto count = std::min<uint64_t>(words.size(), offset < size ? (size - offset) / 4u : 0u);
	std::ranges::fill(words.subspan(count), 0u);
	if (count == 0u) {
		return true;
	}
	if (base > AddressMask || offset > AddressMask - base) {
		return false;
	}
	const auto address = base + offset;
	const auto prefix = words.first(count);
	return prefix.size_bytes() - 1u <= AddressMask - address &&
	       runtime.read_specialization_memory != nullptr &&
	       runtime.read_specialization_memory(runtime.userdata, address, prefix);
}

bool ReadScalarTable(uint64_t base, uint64_t size, uint64_t offset,
                     const SrtRuntime& runtime, std::span<uint32_t> words) {
	return ReadTable(base & AddressMask & ~uint64_t {3}, size, offset & ~uint64_t {3}, runtime, words);
}

bool BufferWriteOverlaps(const BufferResource& resource, const DescriptorValue& value,
                         std::span<const std::pair<uint64_t, uint64_t>> reads) {
	ShaderBufferResource descriptor;
	if (!DecodeBufferDescriptor(value, descriptor)) return true;
	const auto begin = descriptor.Base48();
	const auto size = BufferBindingSize(resource, descriptor);
	return begin != 0u && size != 0u && std::ranges::any_of(reads, [&](const auto& read) {
		return read.second != 0u && read.first < begin + size && begin < read.first + read.second;
	});
}

bool NormalizeIndirectBuffer(DescriptorValue& value, bool indexed, const BufferResource& resource,
                             bool unproven_key) {
	const auto unusable = [&](std::string_view message) {
		if (!unproven_key) return SpecializationFail(message);
		value.dwords.fill(0u);
		return true;
	};
	ShaderBufferResource descriptor;
	if (!DecodeBufferDescriptor(value, descriptor)) return false;
	const bool formatted_read = resource.formatted && resource.read && !resource.written;
	if (descriptor.Type() != 0u || descriptor.Format() == Prospero::BufferFormat::kInvalid ||
	    (!formatted_read && (descriptor.Base48() == 0u || descriptor.GetSize() == 0u))) {
		value.dwords.fill(0u);
		return true;
	}
	if (!indexed && !resource.formatted && !descriptor.SwizzleEnabled() && !descriptor.AddTid() &&
	    descriptor.OutOfBounds() == 0u) {
		// A record array reached through byte offsets only: direct buffers treat it as the
		// whole [base, base + stride * records) range, so express that as raw byte bounds.
		const uint64_t bytes = descriptor.Stride() != 0u
		                           ? uint64_t {descriptor.Stride()} * descriptor.NumRecords()
		                           : uint64_t {descriptor.NumRecords()};
		if (bytes > UINT32_MAX) {
			return unusable("indirect buffer byte range exceeds 32 bits");
		}
		value.dwords[1] = (value.dwords[1] & ~(0x3fffu << 16u)) | (1u << 16u);
		value.dwords[2] = static_cast<uint32_t>(bytes);
		value.dwords[3] |= 3u << 28u;
		if (!DecodeBufferDescriptor(value, descriptor)) return false;
	}
	if (descriptor.SwizzleEnabled() || descriptor.AddTid() ||
	    descriptor.OutOfBounds() != (indexed ? 0u : 3u)) {
		if (unproven_key) return unusable({});
		return SpecializationFail(fmt::format(
		    "indirect buffers require exact linear index or byte bounds: "
		    "descriptor={:08x},{:08x},{:08x},{:08x} swizzle={} add_tid={} oob={} "
		    "indexed={} formatted={} read={} written={} max_extent={}",
		    value.dwords[0], value.dwords[1], value.dwords[2], value.dwords[3],
		    descriptor.SwizzleEnabled(), descriptor.AddTid(), descriptor.OutOfBounds(), indexed,
		    resource.formatted, resource.read, resource.written, resource.max_byte_extent));
	}
	if (resource.formatted) {
		const auto format = Format::GetFormatInfo(descriptor.Format());
		if (!indexed || format.type == Format::ComponentType::Unknown)
			return unusable("indirect formatted buffers require a supported indexed format");
		if (!formatted_read) {
			const bool scalar = resource.max_byte_extent == 4u &&
			    (descriptor.Format() == Prospero::BufferFormat::k32UInt ||
			     descriptor.Format() == Prospero::BufferFormat::k8SInt);
			const bool rgba16 = resource.max_byte_extent == 16u &&
			    descriptor.Format() == Prospero::BufferFormat::k16_16_16_16Float;
			// Constant channels do not address memory in a single-component store.
			const auto swizzle = descriptor.DstSelXYZW();
			const bool identity = rgba16 ? swizzle == DstSel(4, 5, 6, 7)
			                             : (swizzle & ~DstSel(0, 1, 1, 1)) == DstSel(4);
			if ((!scalar && !rgba16) || descriptor.Stride() != format.byte_size || !identity)
				return unusable("indirect formatted stores require tight identity SInt8, UInt32 or "
				                "RGBA16Float records");
		}
		if (formatted_read &&
		    (descriptor.Base48() == 0u || descriptor.Stride() == 0u || descriptor.NumRecords() == 0u)) {
			// Every index is out of bounds. Preserve the format and swizzle constants.
			value.dwords[1] &= ~(0x3fffu << 16u);
			value.dwords[2] = 0u;
			return true;
		}
		const auto alignment = std::min(4u, format.byte_size);
		if (descriptor.Stride() < format.byte_size ||
		    (descriptor.Stride() & (alignment - 1u)) != 0u ||
		    (descriptor.Base48() & (alignment - 1u)) != 0u)
			return unusable("indirect formatted buffers require aligned full-format records");
	} else if ((!indexed && descriptor.Stride() != 1u) ||
	           (indexed && resource.max_byte_extent != 1u &&
	            (descriptor.Stride() < resource.max_byte_extent || (descriptor.Stride() & 3u) != 0u))) {
		return unusable(
		    "indirect buffer stores require byte addressing or aligned records covering the write");
	}
	return true;
}

bool IsBoundedDescriptorTable(const ResourcePlan& program,
                              const DescriptorSource::IndirectDescriptor& indirect) {
	const auto* table = Source(program, indirect.table_source);
	return indirect.sources.empty() && (!indirect.selector || indirect.table_scalar) &&
	       (indirect.key_count.IsEmpty() || indirect.table_maximum) && indirect.workgroup_axis == UINT32_MAX &&
	       table != nullptr && table->dword_count == 4u;
}

bool CanReadIndexedSelector(const ShaderBufferResource& material, uint32_t offset) {
	if (material.Type() != 0u || material.SwizzleEnabled() || material.AddTid() ||
	    material.OutOfBounds() != 0u) return false;
	if (material.Format() == Prospero::BufferFormat::kInvalid || material.NumRecords() == 0u ||
	    offset >= material.Stride()) return true;
	return material.Base48() != 0u &&
	       ((material.Base48() | material.Stride() | offset) & 3u) == 0u &&
	       material.NumRecords() <= MaxIndirectDescriptorProbes &&
	       uint64_t {material.NumRecords() - 1u} * material.Stride() + offset + 4u <=
	           uint64_t {UINT32_MAX} + 1u;
}

bool EvaluateIndirectCount(const DescriptorSource::IndirectDescriptor& indirect,
                           const SrtRuntime& runtime, SrtWalker& clean, uint32_t& count) {
	count = UINT32_MAX;
	if (indirect.workgroup_axis != UINT32_MAX) {
		if (runtime.workgroup_counts.size() != 3u || indirect.workgroup_axis >= 3u) return false;
		count = std::ranges::find(runtime.workgroup_counts, 0u) != runtime.workgroup_counts.end()
		    ? 0u : runtime.workgroup_counts[indirect.workgroup_axis];
		if (indirect.key_count.IsEmpty()) return true;
	}
	uint32_t bound;
	if (!clean.Evaluate(indirect.key_count, bound)) return false;
	count = indirect.signed_count && std::bit_cast<int32_t>(bound) < 0 ? 0u : std::min(count, bound);
	return true;
}

bool ResolveSelectorKeys(const DescriptorSource::IndirectDescriptor& indirect,
                         const DescriptorValue& material_value, const SrtRuntime& runtime,
                         SrtWalker& clean, std::vector<uint32_t>& keys) {
	const auto* selector = &*indirect.selector;
	keys.clear();
	const auto read_selector = [&](uint64_t base, uint64_t size, uint64_t offset,
	                               std::span<uint32_t> words) {
		return selector->global ? ReadTable(base, size, offset, runtime, words)
		                        : ReadScalarTable(base, size, offset, runtime, words);
	};
	const auto read_keys = [&](uint64_t base, uint64_t size, uint64_t first,
	                           uint64_t step, uint64_t count) {
		keys.resize(count);
		if (count == 0u) return true;
		if (step == 4u) {
			return read_selector(base, size, first, keys);
		}
		if (step < 4u) return false;
		for (uint64_t copied = 0; copied < count;) {
			const auto offset = first + copied * step;
			// Scalar reads align each strided offset independently.
			const auto bias = selector->global ? 0u : offset & 3u;
			const auto length = std::min(count - copied,
			    1u + (uint64_t {MaxIndirectDescriptorProbes - 1u} * 4u - bias) / step);
			keys.resize(count + (bias + (length - 1u) * step) / 4u + 1u);
			const auto batch = std::span(keys).subspan(count);
			if (!read_selector(base, size, offset, batch)) {
				keys.resize(count);
				return false;
			}
			for (uint64_t index = 0; index < length; ++index)
				keys[copied + index] = batch[(bias + index * step) / 4u];
			copied += length;
		}
		keys.resize(count);
		return true;
	};
	// Reads the key of each record whose rank is set.
	const auto read_ranks = [&](uint64_t base, uint64_t size, uint64_t first, uint64_t step,
	                            uint32_t ranks) {
		keys.reserve(std::popcount(ranks));
		for (; ranks != 0u; ranks &= ranks - 1u) {
			const auto offset = first + std::countr_zero(ranks) * step;
			uint32_t key = 0;
			if (offset > UINT32_MAX || !read_selector(base, size, offset, {&key, 1})) return false;
			keys.push_back(key);
		}
		return true;
	};
	if (selector->rows) {
		const auto& rows = *selector->rows;
		DescriptorValue count_value;
		ShaderBufferResource counts, material;
		if (!clean.EvaluateDescriptor(rows.source, count_value) ||
		    !DecodeBufferDescriptor(count_value, counts) ||
		    !DecodeBufferDescriptor(material_value, material) || selector->stride != 4u ||
		    selector->offset != 0u || rows.stride == 0u || (rows.stride & 3u) != 0u ||
		    counts.GetSize() / 4u > MaxIndirectDescriptorProbes) return false;
		std::vector<uint32_t> lengths(counts.GetSize() / 4u);
		if (!ReadScalarTable(counts.Base48(), counts.GetSize(), 0u, runtime, lengths)) return false;
		uint64_t total = 0;
		for (size_t row = 0; row < lengths.size(); ++row) {
			const auto length = lengths[row];
			total += length;
			if (length > MaxIndirectDescriptorProbes || total > MaxCountedRowEntries ||
			    (length != 0u &&
			     uint64_t {row} * rows.stride + uint64_t {length} * 4u > UINT32_MAX + 1ull))
				return SpecializationFail(
				    fmt::format("counted selector row={} of {} length={} total={} stride={}", row,
				                lengths.size(), length, total, rows.stride));
		}
		std::vector<bool>     seen(MaxIndirectDescriptorProbes);
		std::vector<uint32_t> batch;
		for (size_t row = 0; row < lengths.size();) {
			if (lengths[row] == 0u) { ++row; continue; }
			const auto first = uint64_t {row} * rows.stride / 4u;
			auto end = first + lengths[row];
			size_t next = row + 1u;
			for (; next < lengths.size(); ++next) {
				if (lengths[next] == 0u) continue;
				const auto candidate_end =
				    std::max(end, uint64_t {next} * rows.stride / 4u + lengths[next]);
				if (candidate_end - first > MaxIndirectDescriptorProbes) break;
				end = candidate_end;
			}
			// Coalesce small gaps, but interpret only selected prefixes. The strict
			// reader captures the entire fetched span for writable-alias rejection.
			batch.resize(end - first);
			if (!ReadScalarTable(material.Base48(), material.GetSize(), first * 4u, runtime, batch))
				return false;
			for (; row < next; ++row) {
				if (lengths[row] == 0u) continue;
				const auto begin = batch.begin() + (uint64_t {row} * rows.stride / 4u - first);
				for (const auto key: std::span(begin, lengths[row])) {
					if (key < seen.size()) {
						if (seen[key]) continue;
						seen[key] = true;
					}
					keys.push_back(key);
				}
			}
		}
	} else if (selector->bitset) {
		ShaderBufferResource material;
		std::array<uint32_t, 8> storage {};
		const auto record_words = std::min<size_t>(selector->stride / 4u, storage.size());
		const auto masks = std::span(storage).first(record_words);
		uint32_t first = 0, count = 0;
		if (!DecodeBufferDescriptor(material_value, material) ||
		    !clean.Evaluate(indirect.selector_first, first) ||
		    !EvaluateIndirectCount(indirect, runtime, clean, count) || count != masks.size() * 32u ||
		    selector->stride != masks.size_bytes() || selector->offset != 0u ||
		    material.Type() != 0u || material.Stride() != selector->stride ||
		    material.SwizzleEnabled() || material.AddTid() || material.OutOfBounds() != 0u ||
		    (material.Base48() & 3u) != 0u) return false;
		if (material.Format() != Prospero::BufferFormat::kInvalid) {
			const auto words = material.GetSize() / sizeof(uint32_t);
			// Bitmap storage can grow with resolution while its candidate domain stays at 32 keys
			// per record word. Bound scratch memory, preserving each coherent read's capture.
			for (uint64_t first_word = 0; first_word < words; first_word += keys.size()) {
				keys.resize(std::min<uint64_t>(words - first_word, MaxIndirectDescriptorProbes));
				if (!ReadScalarTable(material.Base48(), material.GetSize(), first_word * 4u,
				                     runtime, keys)) return false;
				for (size_t word = 0; word < keys.size(); ++word) masks[word % masks.size()] |= keys[word];
				if (std::ranges::all_of(masks, [](uint32_t mask) { return mask == UINT32_MAX; })) break;
			}
			keys.clear();
			for (uint32_t word = 0; word < masks.size(); ++word) {
				auto mask = masks[word];
				while (mask != 0u) {
					const auto rank = word * 32u + std::countr_zero(mask);
					keys.push_back(first + count - 1u - rank);
					mask &= mask - 1u;
				}
			}
		}
	} else if (!selector->byte_ranges.empty()) {
		if (material_value.dword_count != 2u) return false;
		const auto base = (uint64_t {material_value.dwords[1]} << 32u) | material_value.dwords[0];
		std::array<bool, 256> selected {};
		for (const auto [offset, size]: selector->byte_ranges) {
			if (size > MaxIndirectDescriptorProbes || ((offset | size) & 3u) != 0u) return false;
			keys.resize(size / 4u);
			if (!ReadScalarTable(base, UINT64_MAX, offset, runtime, keys)) return false;
			for (const auto word: keys)
				for (uint32_t shift = 0; shift < 32u; shift += 8u)
					selected[(word >> shift) & 255u] = true;
		}
		keys.clear();
		for (uint32_t key = 0; key < selected.size(); ++key)
			if (selected[key]) keys.push_back(key);
	} else if (!indirect.selector_first.IsEmpty()) {
		ShaderBufferResource material;
		uint64_t             base = 0, size = UINT64_MAX;
		uint32_t             first = 0, count = 0;
		if (material_value.dword_count == 2u) {
			if (selector->stride == 0u) return false;
			base = (uint64_t {material_value.dwords[1]} << 32u) | material_value.dwords[0];
		} else {
			if (!DecodeBufferDescriptor(material_value, material)) return false;
			base = material.Base48();
			size = material.GetSize();
		}
		if (!clean.Evaluate(indirect.selector_first, first) ||
		    !EvaluateIndirectCount(indirect, runtime, clean, count) || count > MaxIndirectDescriptorProbes)
			return false;
		// SMEM uses its instruction's byte stride; V# stride only supplies its bounds.
		const auto step = selector->stride != 0u ? selector->stride : material.Stride();
		if (selector->stride == 0u &&
		    (material.Type() != 0u || material.SwizzleEnabled() || material.AddTid() ||
		     material.OutOfBounds() != 0u || uint64_t {selector->offset} + 4u > step ||
		     uint64_t {first} + count > material.NumRecords())) return false;
		const auto last = count != 0u ? uint64_t {first} + count - 1u : 0u;
		if (last > UINT32_MAX) return false;
		// Out-of-bounds scalar reads return zero.
		const auto end = count != 0u ? last * step + selector->offset + 4u : 0u;
		if (end > uint64_t {UINT32_MAX} + 1u) return false;
		const auto start = uint64_t {first} * step + selector->offset;
		if (selector->ranks) {
			// A scan selects the ranks some word of its mask's address class sets.
			const auto& mask = *selector->ranks;
			DescriptorValue mask_value;
			ShaderBufferResource masks;
			if (count > 32u || !clean.EvaluateDescriptor(mask.source, mask_value) ||
			    !DecodeBufferDescriptor(mask_value, masks)) return false;
			// Each chunk holds whole strides of the power-of-two class, or one of its words.
			const auto words = mask.stride / 4u;
			const auto chunk =
			    words <= MaxIndirectDescriptorProbes ? MaxIndirectDescriptorProbes : 1u;
			uint32_t ranks = 0;
			for (auto at = uint64_t {mask.offset}; at + 4u <= masks.GetSize();
			     at += uint64_t {std::max(chunk, words)} * 4u) {
				keys.resize(std::min<uint64_t>((masks.GetSize() - at) / 4u, chunk));
				if (!ReadScalarTable(masks.Base48(), masks.GetSize(), at, runtime, keys))
					return false;
				for (size_t word = 0; word < keys.size(); word += words) ranks |= keys[word];
			}
			keys.clear();
			if (count < 32u) ranks &= (1u << count) - 1u;
			if (!read_ranks(base, size, start, step, ranks)) return false;
		} else if (!read_keys(base, size, start, step, count)) {
			return false;
		}
	} else if (!indirect.selector_mask.IsEmpty()) {
		uint32_t mask = 0;
		uint32_t count = 0;
		if (material_value.dword_count != 2u ||
		    !clean.Evaluate(indirect.selector_mask, mask) ||
		    !EvaluateIndirectCount(indirect, runtime, clean, count) || count == 0u || count > 32u) {
			return false;
		}
		if (count < 32u) mask &= (1u << count) - 1u;
		const auto material_base =
		    (static_cast<uint64_t>(material_value.dwords[1]) << 32u) | material_value.dwords[0];
		if (!read_ranks(material_base, UINT64_MAX, selector->offset, selector->stride, mask))
			return false;
	} else if (selector->stride == 0u) {
		ShaderBufferResource material;
		if (!DecodeBufferDescriptor(material_value, material) ||
		    !CanReadIndexedSelector(material, selector->offset)) return false;
		const auto records = material.NumRecords();
		if (material.Format() != Prospero::BufferFormat::kInvalid && records > selector->first_record &&
		    selector->offset < material.Stride() &&
		    !read_keys(material.Base48(), material.GetSize(),
		               uint64_t {selector->first_record} * material.Stride() + selector->offset,
		               uint64_t {selector->record_step} * material.Stride(),
		               (records - selector->first_record - 1u) / selector->record_step + 1u)) return false;
		keys.push_back(0u); // Every out-of-bounds indexed load returns zero.
	} else {
		ShaderBufferResource material;
		if (!DecodeBufferDescriptor(material_value, material) || selector->stride < 4u ||
		    !std::has_single_bit(selector->stride) || (selector->offset & 3u) != 0u)
			return false;
		// Empty selector bounds denote the complete U32 congruence class. SMEM
		// adds its aligned immediate after the dynamic offset, without U32 wrap.
		const auto domain_count = (uint64_t {1} << 32u) / selector->stride;
		const auto available = material.GetSize() > selector->offset
		    ? material.GetSize() - selector->offset : 0u;
		const auto count = std::min(domain_count,
		    available < 4u ? 0u : (available - 4u) / selector->stride + 1u);
		if (count > MaxIndirectDescriptorProbes ||
		    !read_keys(material.Base48(), material.GetSize(), selector->offset, selector->stride, count)) return false;
		if (count < domain_count) keys.push_back(0u); // An out-of-bounds scalar read returns zero.
	}
	if (selector->byte_ranges.empty()) {
		for (auto& key: keys) {
			auto field = (key >> selector->bit_offset) & selector->bit_mask;
			if (field > selector->zero_above) field = 0u;
			key = std::min(field, selector->maximum);
		}
		if (selector->excluded) std::erase(keys, *selector->excluded);
		std::ranges::sort(keys);
		keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
		if (selector->rows && keys.size() > MaxIndirectDescriptorProbes)
			return SpecializationFail(
			    fmt::format("counted selector rows hold {} distinct keys", keys.size()));
	}
	return true;
}

template <typename Specialization, typename Normalize>
bool MaterializeIndirectDescriptor(const ResourcePlan&                         program,
                                   uint32_t source_index,
                                   uint32_t resource_index, uint32_t dword_count, uint32_t read_dwords,
                                   const SrtRuntime& runtime, SrtWalker& clean,
                                   ResourceSnapshot&             snapshot,
                                   std::vector<DescriptorValue>& descriptors,
                                   std::vector<Specialization>&  specializations,
                                   Normalize&& normalize, bool* validate_buffer_keys = nullptr,
                                   bool allow_scan_cache = false,
                                   const SrtRuntime* uncaptured_runtime = nullptr) {
	const auto& indirect = *program.descriptor_sources[source_index].indirect_descriptor;
	const auto  descriptor_bytes = read_dwords * sizeof(uint32_t);
	const auto& sources = indirect.sources;
	const auto* selector = indirect.selector ? &*indirect.selector : nullptr;
	const bool byte_keys = IsBoundedDescriptorTable(program, indirect);
	const bool buffer_selector = validate_buffer_keys != nullptr && byte_keys && selector != nullptr;
	const bool absolute_offsets = byte_keys && !buffer_selector;
	auto* selector_keys = selector != nullptr
	    ? &program.Scratch().selector_keys[program.selector_groups[source_index]] : nullptr;
	auto& keys = selector_keys != nullptr ? selector_keys->values : program.Scratch().material_keys;
	auto& byte_offsets = program.Scratch().material_keys;
	const auto children_begin = descriptors.size();
	const auto root_resource = specializations[resource_index];
	// A PS4 table enumerated by key range keeps one slot per key: deduplicating its contents made
	// the specialization (and so the compiled permutation) change whenever the lights did.
	bool one_slot_per_key = Decoder::GetGuestIsa() == Decoder::GuestIsa::Gfx7 && sources.empty() &&
	                              !indirect.selector && indirect.workgroup_axis == UINT32_MAX;
	const auto intern_candidate = [&](const DescriptorValue& candidate) {
		if (one_slot_per_key) {
			const auto ordinal = static_cast<uint32_t>(descriptors.size() - children_begin + 1u);
			descriptors.push_back(candidate);
			auto child = root_resource;
			child.indirect_root = resource_index;
			specializations.push_back(child);
			return ordinal;
		}
		if (candidate == descriptors[resource_index]) return 0u;
		const auto found = std::find(descriptors.begin() + children_begin, descriptors.end(), candidate);
		const auto ordinal = static_cast<uint32_t>(found - descriptors.begin() - children_begin + 1u);
		if (found == descriptors.end()) {
			descriptors.push_back(candidate);
			auto child = root_resource;
			child.indirect_root = resource_index;
			specializations.push_back(child);
		}
		return ordinal;
	};
	uint64_t table_base = 0;
	uint64_t table_size = UINT64_MAX; // Scalar addresses have no buffer descriptor bounds.
	DescriptorValue table_value;
	ShaderBufferResource table;
	const auto failed = [&](std::string_view reason, std::string_view details = {}) {
		const auto* pointer = indirect.pointer_table ? &*indirect.pointer_table : nullptr;
		return SpecializationFail(fmt::format(
		    "indirect {} resource={} source={} table_source={} words={:08x},{:08x},{:08x},{:08x} "
		    "base={:#x} size={} type={} runtime_stride={} records={} swizzle={} addtid={} oob={} "
		    "maximum={} offset={} immediate={} record_bytes={} child_count={} child_stride={} "
		    "child_offset={} indexed_pointer={} candidates={} {}",
		    reason, resource_index, source_index, indirect.table_source,
		    table_value.dwords[0], table_value.dwords[1], table_value.dwords[2], table_value.dwords[3],
		    table_base, table_size, table.Type(), table.Stride(), table.NumRecords(),
		    table.SwizzleEnabled(), table.AddTid(), table.OutOfBounds(),
		    indirect.table_maximum ? fmt::format("{}", *indirect.table_maximum) : "none",
		    indirect.table_offset, indirect.table_immediate, indirect.table_record_bytes,
		    pointer != nullptr ? pointer->count : 1u, pointer != nullptr ? pointer->stride : 0u,
		    pointer != nullptr ? pointer->offset : 0u, pointer != nullptr && pointer->indexed,
		    descriptors.size(), details));
	};
	const auto read_failed = [&](std::string_view reason, uint32_t row, uint32_t child,
	                             uint64_t base, uint64_t offset, size_t bytes) {
		return failed(reason, fmt::format("row={} child={} read_base={:#x} read_offset={:#x} "
		                                 "read_address={:#x} requested_bytes={}", row, child, base, offset,
		    (base & AddressMask & ~uint64_t {3}) + (offset & ~uint64_t {3}), bytes));
	};
	const auto normalization_failed = [&](uint64_t offset, uint32_t key, uint64_t step,
	                                      std::string_view key_kind) {
		return failed("candidate", fmt::format("candidate_offset={:#x} {}={} stride={} step={}",
		    offset & ~uint64_t {3}, key_kind, key, indirect.table_stride, step));
	};
	if (sources.empty()) {
		if (selector == nullptr) keys.clear();
		DescriptorValue material_value;
		if ((selector != nullptr && (byte_keys || !selector_keys->resolved) &&
		     !clean.EvaluateDescriptor(selector->source, material_value)) ||
		    !clean.EvaluateDescriptor(indirect.table_source, table_value)) {
			return false;
		}
		if (table_value.dword_count == 2u) {
			table_base = (static_cast<uint64_t>(table_value.dwords[1]) << 32u) | table_value.dwords[0];
		} else if (DecodeBufferDescriptor(table_value, table)) {
			table_base = table.Base48();
			table_size = table.GetSize();
		} else {
			return false;
		}
		if (byte_keys && table_size > UINT32_MAX) return failed("table geometry");
		if (indirect.capped && selector == nullptr && !byte_keys && !indirect.pointer_table &&
		    !one_slot_per_key) {
			// CapyPS5: no bound covers the key (see IndirectDescriptor::capped). Read the rows up to
			// the first unreadable page, CappedTableBytes at most. A row that cannot be read or
			// decoded, and every key past the captured rows, reads the null root descriptor.
			// Adapted from AnyPS5's capped image-table snapshot (AnyPS5 contributors).
			// The rows past the real table are speculative, so they are read without recording a
			// specialization read: those ranges would otherwise collide with unrelated writes.
			constexpr uint64_t CappedTableBytes    = uint64_t {2} << 20u; // 65536 packed T#s
			constexpr uint32_t CappedTableChildren = 1024u;
			constexpr uint64_t ChunkBytes          = 64u * 1024u;
			constexpr uint64_t PageBytes           = 4096u;
			const auto&        reader = uncaptured_runtime != nullptr ? *uncaptured_runtime : runtime;
			const uint64_t     stride = indirect.table_stride;
			const uint64_t     first_offset =
			    uint64_t {indirect.table_offset & ~3u} + (indirect.table_immediate & ~3u);
			if (stride == 0u || (stride & 3u) != 0u || stride < descriptor_bytes ||
			    (indirect.table_offset & 3u) != 0u ||
			    uint64_t {indirect.table_offset} + descriptor_bytes > uint64_t {UINT32_MAX} + 1u)
				return failed("capped table geometry");
			// Rows depend on the plan only, so the GPU search depth stays the same every dispatch.
			// SMEM adds key * stride to the offset in U32: keep every row below the wrap.
			uint64_t rows = std::min<uint64_t>(MaxIndirectDescriptorProbes,
			                                   std::max<uint64_t>(1u, CappedTableBytes / stride));
			rows = std::min(rows, (uint64_t {UINT32_MAX} + 1u - indirect.table_offset - descriptor_bytes) /
			                          stride + 1u);
			const uint64_t span = (rows - 1u) * stride + descriptor_bytes;
			const uint64_t base_address = (table_base & AddressMask & ~uint64_t {3}) + first_offset;
			auto&          words = program.Scratch().material_keys;
			words.resize(span / 4u);
			uint64_t readable = 0;
			while (readable < span) {
				const uint64_t chunk =
				    std::min(span - readable, ChunkBytes - (base_address + readable) % ChunkBytes);
				if (ReadScalarTable(table_base, table_size, first_offset + readable, reader,
				                    std::span(words).subspan(readable / 4u, chunk / 4u))) {
					readable += chunk;
					continue;
				}
				// Keep the readable pages in front of the first one that is not.
				const uint64_t chunk_end = readable + chunk;
				while (readable < chunk_end) {
					const uint64_t page =
					    std::min(chunk_end - readable, PageBytes - (base_address + readable) % PageBytes);
					if (!ReadScalarTable(table_base, table_size, first_offset + readable, reader,
					                     std::span(words).subspan(readable / 4u, page / 4u)))
						break;
					readable += page;
				}
				break;
			}
			const uint64_t captured =
			    readable >= descriptor_bytes ? std::min(rows, (readable - descriptor_bytes) / stride + 1u) : 0u;
			const auto mapping_offset = snapshot.flattened_srt.size();
			descriptors[resource_index] = {.dword_count = dword_count};
			// An unchanged table at the same address gives the same candidates and mapping again.
			auto&           scan_cache = program.Scratch().scan_cache;
			ScanCacheEntry  cache_key;
			ScanCacheEntry* cache_slot = nullptr;
			bool            cache_hit  = false;
			const bool      cache_eligible = descriptors.size() == children_begin;
			if (cache_eligible) {
				cache_key.source_index   = source_index;
				cache_key.resource_index = resource_index;
				cache_key.table_base     = base_address;
				cache_key.table_size     = readable;
				cache_key.first          = first_offset;
				cache_key.step           = stride;
				cache_key.count          = rows;
				cache_key.dword_count    = dword_count;
				cache_key.read_dwords    = read_dwords;
				cache_key.content_hash   = XXH3_64bits(words.data(), readable);
				for (auto& entry: scan_cache) {
					if (entry.SameInputs(cache_key)) {
						cache_slot = &entry;
						cache_hit  = entry.content_hash == cache_key.content_hash;
						break;
					}
				}
			}
			uint32_t pairs   = 0;
			uint32_t dropped = 0;
			if (cache_hit) {
				const auto& children = cache_slot->children;
				for (size_t at = 0; at + ScanCacheEntry::ChildWords <= children.size();
				     at += ScanCacheEntry::ChildWords) {
					DescriptorValue child_value;
					std::copy_n(children.begin() + static_cast<std::ptrdiff_t>(at),
					            child_value.dwords.size(), child_value.dwords.begin());
					child_value.dword_count = children[at + child_value.dwords.size()];
					descriptors.push_back(child_value);
					auto child          = root_resource;
					child.indirect_root = resource_index;
					specializations.push_back(child);
				}
				snapshot.flattened_srt.insert(snapshot.flattened_srt.end(), cache_slot->mapping.begin(),
				                              cache_slot->mapping.end());
			} else {
				snapshot.flattened_srt.push_back(0u);
				std::unordered_map<uint64_t, uint32_t> known;
				for (uint64_t row = 0; row < captured; ++row) {
					const auto first_word = words.begin() + static_cast<std::ptrdiff_t>(row * stride / 4u);
					if (std::all_of(first_word, first_word + read_dwords, [](uint32_t word) { return word == 0u; }))
						continue;
					DescriptorValue candidate {.dword_count = dword_count};
					std::copy_n(first_word, read_dwords, candidate.dwords.begin());
					// A row the access cannot use is a null image, like any other unused row.
					if (!normalize(candidate, true) || candidate == descriptors[resource_index]) continue;
					const auto hash = XXH3_64bits(candidate.dwords.data(), sizeof(candidate.dwords));
					uint32_t   ordinal = 0;
					if (const auto found = known.find(hash);
					    found != known.end() && descriptors[children_begin + found->second - 1u] == candidate) {
						ordinal = found->second;
					} else if (descriptors.size() - children_begin >= CappedTableChildren) {
						++dropped;
						continue;
					} else {
						ordinal = intern_candidate(candidate);
						known.emplace(hash, ordinal);
					}
					snapshot.flattened_srt.push_back(static_cast<uint32_t>(row));
					snapshot.flattened_srt.push_back(ordinal);
					++pairs;
				}
				snapshot.flattened_srt[mapping_offset] = pairs;
				if (cache_eligible) {
					if (cache_slot == nullptr) {
						if (scan_cache.size() >= ScanCacheEntry::MaxEntries) scan_cache.clear();
						cache_slot = &scan_cache.emplace_back();
					}
					cache_key.children.clear();
					for (auto it = descriptors.begin() + static_cast<std::ptrdiff_t>(children_begin);
					     it != descriptors.end(); ++it) {
						cache_key.children.insert(cache_key.children.end(), it->dwords.begin(),
						                          it->dwords.end());
						cache_key.children.push_back(it->dword_count);
					}
					cache_key.mapping.assign(
					    snapshot.flattened_srt.begin() + static_cast<std::ptrdiff_t>(mapping_offset),
					    snapshot.flattened_srt.end());
					*cache_slot = std::move(cache_key);
				}
				Common::DebugFlags::NoteOnce(
				    "CapyPS5-Indirect", program.shader_hash ^ (uint64_t {resource_index} << 48u) ^ 0x43415054ull,
				    "shader 0x%016llx resource %u: capped table 0x%llx stride %llu: %llu of %llu rows "
				    "readable, %zu descriptors, %u past the candidate limit",
				    static_cast<unsigned long long>(program.shader_hash), resource_index,
				    static_cast<unsigned long long>(base_address), static_cast<unsigned long long>(stride),
				    static_cast<unsigned long long>(captured), static_cast<unsigned long long>(rows),
				    descriptors.size() - children_begin, dropped);
			}
			if (descriptors.size() == children_begin) {
				snapshot.flattened_srt.resize(mapping_offset);
			} else {
				auto& root                      = specializations[resource_index];
				root.indirect_root              = resource_index;
				root.indirect_mapping_offset    = static_cast<uint32_t>(mapping_offset);
				root.indirect_search_iterations = std::bit_width(rows);
			}
			return true;
		}
		bool use_selector = selector != nullptr;
		if (absolute_offsets && selector != nullptr) {
			ShaderBufferResource material;
			if (!DecodeBufferDescriptor(material_value, material)) return false;
			use_selector = CanReadIndexedSelector(material, selector->offset);
			if (use_selector && material.Format() != Prospero::BufferFormat::kInvalid &&
			    material.NumRecords() != 0u && selector->offset < material.Stride()) {
				const auto begin = material.Base48() + selector->offset;
				const std::array reads {std::pair {begin, uint64_t {material.NumRecords() - 1u} * material.Stride() + 4u}};
				for (uint32_t i = 0; i < program.info.buffers.size(); ++i) {
					const auto& buffer = program.info.buffers[i];
					if (!buffer.written) continue;
					if (program.descriptor_sources[buffer.source].indirect_descriptor ||
					    BufferWriteOverlaps(buffer, snapshot.buffers[i], reads)) {
						use_selector = false;
						break;
					}
				}
			}
		}
		const auto* pointer = indirect.pointer_table ? &*indirect.pointer_table : nullptr;
		const bool indexed_pointer = pointer != nullptr && pointer->indexed;
		const auto child_count = pointer != nullptr ? pointer->count : 1u;
		const bool affine = indirect.table_stride != 0u || indexed_pointer;
		const bool image_heap = dword_count == 8u && pointer == nullptr;
		uint64_t step = 0u, first = 0u, count = 0u;
		if (byte_keys && (!use_selector || buffer_selector)) {
			if (!indirect.table_scalar && table.Format() == Prospero::BufferFormat::kInvalid) {
				descriptors[resource_index] = {.dword_count = dword_count};
				return true;
			}
			if (indirect.table_record_bytes != 0u &&
			     (table.Type() != 0u || table.SwizzleEnabled() || table.AddTid() ||
			      table.OutOfBounds() != 0u || (table_base & 3u) != 0u ||
			      (table.Stride() & 3u) != 0u || table.Stride() < indirect.table_record_bytes))
				return failed("table geometry");
			uint64_t domain = indirect.table_maximum ? uint64_t {*indirect.table_maximum} + 1u
			                                       : uint64_t {1} << 32u;
			if (!indirect.key_count.IsEmpty()) {
				uint32_t key_count = 0u;
				if (!EvaluateIndirectCount(indirect, runtime, clean, key_count)) return false;
				domain = std::min(domain, uint64_t {key_count});
			}
			if (indexed_pointer &&
			    (!indirect.table_maximum || table.Type() != 0u || table.SwizzleEnabled() || table.AddTid() ||
			     table.OutOfBounds() != 0u || (table_base & 3u) != 0u || (table.Stride() & 3u) != 0u ||
			     uint64_t {indirect.table_immediate} + 8u > table.Stride() ||
			     domain > table.NumRecords()))
				return failed("indexed pointer geometry", fmt::format("rows={}", domain));
			step = indexed_pointer ? table.Stride()
			    : indirect.table_maximum ? indirect.table_stride
			    : affine ? std::max(uint64_t {1} << std::countr_zero(indirect.table_stride), uint64_t {4})
			             : 4u;
			first = ((indirect.table_maximum ? indirect.table_offset : indirect.table_offset % step) &
			         ~uint64_t {3}) + (indirect.table_immediate & ~3u);
			if (!indirect.table_maximum) domain /= step;
			count = table_size >= first + 4u
			    ? std::min((table_size - first - 4u) / step + 1u, domain)
			    : 0u;
			const bool too_many = count * child_count > MaxIndirectDescriptorProbes;
			// Keep a bounded buffer's complete GPU-selectable table whenever it fits.
			use_selector = buffer_selector && too_many;
			// A table V# bounds every row a scalar table scan reads; scans of it may be longer.
			const uint64_t row_limit =
			    indirect.table_scalar ? MaxIndirectScalarTableRows : MaxIndirectDescriptorProbes;
			if (use_selector) *validate_buffer_keys = true;
			else if (child_count == 0u || (!image_heap && count * child_count > row_limit))
				return failed("candidate count", fmt::format("rows={} limit={}", count, row_limit));
		}
		if (byte_keys && !use_selector) {
			// Affine SMEM offsets wrap in U32 before adding the aligned immediate.
			// Image heaps retain one bulk snapshot and their absolute byte-offset mapping.
			auto& heap_words = program.Scratch().material_keys;
			if (image_heap) {
				heap_words.resize(table_size / 4u);
				if (!ReadScalarTable(table_base, table_size, 0u, runtime, heap_words))
					return read_failed("image heap read", 0u, 0u, table_base, 0u, heap_words.size() * sizeof(uint32_t));
			}
			// Large flat tables are read once instead of one guest-memory call per row, when the
			// scan covers a good part of them (a few rows of a huge buffer keep the row reads).
			bool bulk_table = false;
			if (!image_heap && pointer == nullptr && count > 16u && table_size >= 4u &&
			    table_size <= (uint64_t {64} << 20u) &&
			    table_size <= std::max<uint64_t>(count * std::max<uint64_t>(step, 4u) * 2u, 64u * 1024u)) {
				heap_words.resize(table_size / 4u);
				bulk_table = ReadScalarTable(table_base, table_size, 0u, runtime, heap_words);
			}
			const auto mapping_offset = snapshot.flattened_srt.size();
			descriptors[resource_index] = {.dword_count = dword_count};
			// The scan of an unchanged table gives the same candidates and mapping again: every
			// input (the table geometry and its bytes) is part of the key.
			auto&           scan_cache = program.Scratch().scan_cache;
			ScanCacheEntry  cache_key;
			ScanCacheEntry* cache_slot = nullptr;
			const bool      cache_eligible =
			    allow_scan_cache && bulk_table && !one_slot_per_key && descriptors.size() == children_begin;
			bool cache_hit = false;
			if (cache_eligible) {
				cache_key.source_index   = source_index;
				cache_key.resource_index = resource_index;
				cache_key.table_base     = table_base;
				cache_key.table_size     = table_size;
				cache_key.first          = first;
				cache_key.step           = step;
				cache_key.count          = count;
				cache_key.dword_count    = dword_count;
				cache_key.read_dwords    = read_dwords;
				cache_key.content_hash =
				    XXH3_64bits(heap_words.data(), heap_words.size() * sizeof(uint32_t));
				for (auto& entry: scan_cache) {
					if (entry.SameInputs(cache_key)) {
						cache_slot = &entry;
						cache_hit  = entry.content_hash == cache_key.content_hash;
						break;
					}
				}
			}
			if (cache_hit) {
				const auto& children = cache_slot->children;
				for (size_t at = 0; at + ScanCacheEntry::ChildWords <= children.size();
				     at += ScanCacheEntry::ChildWords) {
					DescriptorValue child_value;
					std::copy_n(children.begin() + static_cast<std::ptrdiff_t>(at),
					            child_value.dwords.size(), child_value.dwords.begin());
					child_value.dword_count = children[at + child_value.dwords.size()];
					descriptors.push_back(child_value);
					auto child          = root_resource;
					child.indirect_root = resource_index;
					specializations.push_back(child);
				}
				snapshot.flattened_srt.insert(snapshot.flattened_srt.end(), cache_slot->mapping.begin(),
				                              cache_slot->mapping.end());
			} else {
				snapshot.flattened_srt.resize(mapping_offset + 2u, 0u);
			}
			const uint64_t scan_rows = cache_hit ? 0u : count;
			for (uint32_t word = 0; word < scan_rows; ++word) {
				const auto table_offset = affine ? first + word * step : uint64_t {word} * 4u;
				uint64_t pointer_base = 0u;
				if (pointer != nullptr) {
					std::array<uint32_t, 2> address {};
					if (!ReadScalarTable(table_base, table_size, table_offset, runtime, address))
						return read_failed("parent pointer read", word, 0u, table_base, table_offset, sizeof(address));
					pointer_base = (uint64_t {address[1]} << 32u) | address[0];
				}
				for (uint32_t child = 0; child < child_count; ++child) {
					DescriptorValue candidate {.dword_count = dword_count};
					if (pointer != nullptr) {
						if (!ReadScalarTable(pointer_base, UINT64_MAX,
						        uint64_t {child} * pointer->stride + pointer->offset, runtime,
						        std::span(candidate.dwords).first(read_dwords)))
							return read_failed("child descriptor read", word, child, pointer_base,
							    uint64_t {child} * pointer->stride + pointer->offset, descriptor_bytes);
					} else if (bulk_table) {
						// Same result as ReadScalarTable: dwords past the table end stay zero.
						const auto   table_word = table_offset / 4u;
						const size_t available =
						    table_word < heap_words.size() ? heap_words.size() - table_word : 0u;
						std::copy_n(heap_words.begin() + static_cast<std::ptrdiff_t>(std::min<uint64_t>(table_word, heap_words.size())),
						            std::min<size_t>(read_dwords, available), candidate.dwords.begin());
					} else if (!image_heap) {
						if (!ReadScalarTable(table_base, table_size, table_offset, runtime,
						                     std::span(candidate.dwords).first(read_dwords))) return false;
					} else {
						const auto table_word = table_offset / 4u;
						std::copy_n(heap_words.begin() + table_word,
						            std::min<size_t>(read_dwords, heap_words.size() - table_word),
						            candidate.dwords.begin());
					}
					if (!normalize(candidate,
					               !indirect.table_maximum && indirect.key_count.IsEmpty()))
						return normalization_failed(table_offset, word, step,
						                            indirect.table_maximum ? "key" : "probe");
					const auto ordinal = intern_candidate(candidate);
					if (ordinal == 0u) continue;
					const auto mapping_word = image_heap ? table_offset / 4u : word * child_count + child;
					snapshot.flattened_srt.resize(mapping_offset + 2u + mapping_word, 0u);
					snapshot.flattened_srt[mapping_offset + 1u + mapping_word] = ordinal;
				}
			}
			if (cache_eligible && !cache_hit) {
				if (cache_slot == nullptr) {
					if (scan_cache.size() >= ScanCacheEntry::MaxEntries) scan_cache.clear();
					cache_slot = &scan_cache.emplace_back();
				}
				cache_key.children.clear();
				for (auto it = descriptors.begin() + static_cast<std::ptrdiff_t>(children_begin);
				     it != descriptors.end(); ++it) {
					cache_key.children.insert(cache_key.children.end(), it->dwords.begin(),
					                          it->dwords.end());
					cache_key.children.push_back(it->dword_count);
				}
				cache_key.mapping.assign(
				    snapshot.flattened_srt.begin() + static_cast<std::ptrdiff_t>(mapping_offset),
				    snapshot.flattened_srt.end());
				*cache_slot = std::move(cache_key);
			}

			if (descriptors.size() == children_begin) {
				snapshot.flattened_srt.resize(mapping_offset);
			} else {
				snapshot.flattened_srt[mapping_offset] =
				    static_cast<uint32_t>(snapshot.flattened_srt.size() - mapping_offset - 1u);
				auto& root = specializations[resource_index];
				root.indirect_root = resource_index;
				root.indirect_mapping_offset = static_cast<uint32_t>(mapping_offset);
				root.indirect_search_iterations = 0u;
			}
			return true;
		}
		if (selector == nullptr) {
			uint32_t key_count = 0;
			uint32_t first_key = 0;
			if (!EvaluateIndirectCount(indirect, runtime, clean, key_count)) return false;
			if (!indirect.selector_first.IsEmpty() && !clean.Evaluate(indirect.selector_first, first_key))
				return false;
			if (indirect.table_stride == 0u || key_count > MaxIndirectDescriptorProbes ||
			    (indirect.selector_first.IsEmpty() && key_count != 0u &&
			         uint64_t {indirect.table_offset} + indirect.table_immediate +
			         uint64_t {key_count - 1u} * indirect.table_stride + descriptor_bytes >
			             UINT32_MAX + 1ull)) {
				return false;
			}
			keys.resize(key_count);
			std::iota(keys.begin(), keys.end(), first_key);
			if (!keys.empty() && keys.back() < keys.front())
				std::rotate(keys.begin(), keys.begin() + (UINT32_MAX - first_key + 1ull), keys.end());
			if (indirect.workgroup_shift != 0u) {
				for (auto& key: keys)
					key = static_cast<uint32_t>(uint64_t {key} * indirect.workgroup_multiplier >>
					                            indirect.workgroup_shift);
				keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
			}
		} else {
			if (!indirect.selector_mask.IsEmpty() && table_value.dword_count != 2u) return false;
			if (!selector_keys->resolved) {
				if (!ResolveSelectorKeys(indirect, material_value, runtime, clean, keys)) return false;
				selector_keys->resolved = true;
			}
		}
		if (absolute_offsets) {
			// Keep cached selector values independent of each destination table's
			// U32 arithmetic, and use the same byte keys as the full-heap GPU path.
			byte_offsets.clear();
			byte_offsets.reserve(keys.size());
			for (const auto key: keys) {
				const auto offset = uint64_t {(key * indirect.table_stride + indirect.table_offset) & ~3u} +
				                    (indirect.table_immediate & ~3u);
				byte_offsets.push_back(offset <= UINT32_MAX ? static_cast<uint32_t>(offset) : UINT32_MAX);
			}
			std::ranges::sort(byte_offsets);
			byte_offsets.erase(std::unique(byte_offsets.begin(), byte_offsets.end()), byte_offsets.end());
		}
	}

	// Slots only for small key ranges; a large one is deduplicated (most entries are null).
	if (keys.size() > 64u) {
		one_slot_per_key = false;
	}
	const auto mapping_offset = snapshot.flattened_srt.size();
	const auto selected_keys = absolute_offsets ? std::span<const uint32_t>(byte_offsets)
	                                           : std::span<const uint32_t>(keys);
	const auto key_count = sources.empty() ? selected_keys.size() : sources.size();
	snapshot.flattened_srt.resize(mapping_offset + 1u + key_count * 2u);
	snapshot.flattened_srt[mapping_offset] = static_cast<uint32_t>(key_count);
	for (uint32_t entry = 0; entry < key_count; ++entry) {
		const auto key = sources.empty() ? selected_keys[entry] : entry;
		uint64_t table_offset = 0;
		DescriptorValue candidate;
		candidate.dword_count = dword_count;
		if (sources.empty()) {
			table_offset = absolute_offsets ? key
			    : uint64_t {(key * indirect.table_stride + indirect.table_offset) & ~3u} +
			          (indirect.table_immediate & ~3u);
			if (!(absolute_offsets && key == UINT32_MAX) &&
			    !ReadScalarTable(table_base, table_size, table_offset, runtime,
			                     std::span(candidate.dwords).first(read_dwords))) {
				return read_failed("table descriptor read", key, 0u, table_base, table_offset, descriptor_bytes);
			}
		} else if (!clean.EvaluateDescriptor(sources[entry], candidate)) {
			return false;
		}
		if (!normalize(candidate, false))
			return normalization_failed(table_offset, key, indirect.table_stride, "key");
		uint32_t ordinal = 0;
		if (entry == 0 && !byte_keys) {
			descriptors[resource_index] = candidate;
		} else {
			ordinal = intern_candidate(candidate);
		}
		// Bounded buffer selections use a DWORD offset in both dense and sparse mappings.
		snapshot.flattened_srt[mapping_offset + 1u + entry * 2u] = buffer_selector ? key * 4u : key;
		snapshot.flattened_srt[mapping_offset + 2u + entry * 2u] = ordinal;
	}
	if (descriptors.size() == children_begin) {
		snapshot.flattened_srt.resize(mapping_offset);
	} else {
		auto& root                      = specializations[resource_index];
		root.indirect_root              = resource_index;
		root.indirect_mapping_offset = static_cast<uint32_t>(mapping_offset);
		root.indirect_search_iterations = std::bit_width(key_count);
	}
	return true;
}

} // namespace

struct SamplerPlan {
	struct Binding {
		uint32_t     source;
		SamplerClass type;
	};
	std::vector<std::array<uint32_t, 2>> mapping;
	std::vector<Binding>                bindings;
};

template <typename T, typename Keep>
void CompactImages(std::vector<T>& images, Keep&& keep) {
	size_t count = 0;
	for (size_t index = 0; index < images.size(); ++index) {
		if (!keep(index)) continue;
		if (count != index) images[count] = std::move(images[index]);
		++count;
	}
	images.resize(count);
}

struct ImageRemap {
	explicit ImageRemap(const ResourceSpecialization& specialization)
	    : indices(specialization.images.size()),
	      source_count(static_cast<uint32_t>(specialization.images.size())) {
		for (uint32_t index = 0; index < source_count; index++) {
			indices[index] = specialization.images[index].fmask ? UINT32_MAX : count++;
		}
	}

	uint32_t operator[](uint32_t index) const {
		EXIT_IF(index >= source_count);
		return indices[index];
	}

	template <typename T>
	void Apply(std::vector<T>& images) const {
		EXIT_IF(images.size() != source_count);
		if (count == source_count) {
			return;
		}
		CompactImages(images, [&](size_t index) { return indices[index] != UINT32_MAX; });
	}

private:
	std::vector<uint32_t> indices;
	uint32_t                                    source_count;
	uint32_t                                    count = 0;
};

// Compare samples and gathers (sample_c, gather4_c) of a color image. The host samples a 2D
// texture through a depth view only for the guest formats of DEPTH_FORMAT_POLICIES
// (host_gpu/renderer/image/imageInfo.h: 16 UNORM, 32 FLOAT, 32 UINT); any other format keeps
// its color format, and a Vulkan depth compare on it is undefined. Such images are marked
// emulated_compare: the shader samples or gathers them without compare and compares in the
// shader with the S# compare function. Depth-view images keep the native compare.
// Adapted from AnyPS5 commit 66edf9eb97 (AnyPS5 contributors), which emulates the compare with
// texel fetches; here the hardware gather and sample keep the S# addressing and border.
// `debug.capy.color_compare 0` (read when a shader resource set is specialized) keeps the old
// undefined native compare, for A/B comparisons.
static void PlanEmulatedColorCompare(const ResourcePlan& program, const ResourceSnapshot& snapshot,
                                     ResourceSpecialization& specialization) {
	specialization.samplers.assign(program.info.samplers.size(), {});
	static Common::DebugFlags::CachedValue color_compare("debug.capy.color_compare", 1);
	if (color_compare.Get() == 0) {
		return;
	}
	bool any = false;
	for (uint32_t i = 0; i < program.info.images.size() && i < specialization.images.size(); i++) {
		const auto& base  = program.info.images[i];
		auto&       image = specialization.images[i];
		if (!base.depth_compare || base.resource_class != ImageResourceClass::Sampled ||
		    image.indirect_root != ImageResource::NoIndirectImage || image.fmask || image.cube ||
		    image.numeric_class != Prospero::TextureNumericClass::Float ||
		    image.conversion_format != Prospero::BufferFormat::kInvalid ||
		    (image.dimension != Decoder::ImageDimension::Dim2D &&
		     image.dimension != Decoder::ImageDimension::Dim2DArray) ||
		    i >= snapshot.images.size() || NullImageDescriptor(snapshot.images[i])) {
			continue;
		}
		const auto& words  = snapshot.images[i].dwords;
		const auto  format = static_cast<Prospero::BufferFormat>((words[1] >> 20u) & 0x1ffu);
		if (format == Prospero::BufferFormat::k16UNorm || format == Prospero::BufferFormat::k32Float ||
		    format == Prospero::BufferFormat::k32UInt) {
			continue;
		}
		// The bilinear compare gathers the view's base level; mipmapped color compares keep the
		// native path.
		if (((words[3] >> 12u) & 0xfu) != ((words[3] >> 16u) & 0xfu)) {
			continue;
		}
		image.emulated_compare = true;
		switch (Format::GetFormatComponentType(format)) {
			case Format::ComponentType::Unorm: image.emulated_compare_reference = 1; break;
			case Format::ComponentType::Snorm: image.emulated_compare_reference = 2; break;
			default: image.emulated_compare_reference = 0; break;
		}
		any = true;
	}
	if (!any) {
		return;
	}
	const auto& pairs = program.info.sampled_pairs;
	const auto  native_compare = [&](uint32_t image) {
		return image < program.info.images.size() && program.info.images[image].depth_compare &&
		       (image >= specialization.images.size() || !specialization.images[image].emulated_compare);
	};
	// The sampler loses its compare for the emulated image, so it must have a single S# and no
	// natively compared image may share it.
	for (bool changed = true; changed;) {
		changed = false;
		for (const auto& pair: pairs) {
			if (pair.image >= specialization.images.size() ||
			    !specialization.images[pair.image].emulated_compare) {
				continue;
			}
			bool usable = pair.sampler < program.info.samplers.size() &&
			              pair.sampler < snapshot.samplers.size();
			if (usable) {
				const auto& sampler = program.info.samplers[pair.sampler];
				usable = sampler.indirect_resources.empty() &&
				         sampler.source < program.descriptor_sources.size() &&
				         !program.descriptor_sources[sampler.source].indirect_descriptor.has_value() &&
				         ((snapshot.samplers[pair.sampler].dwords[0] >> 15u) & 1u) == 0u;
			}
			for (const auto& other: pairs) {
				if (usable && other.sampler == pair.sampler && native_compare(other.image)) {
					usable = false;
				}
			}
			if (!usable) {
				specialization.images[pair.image].emulated_compare           = false;
				specialization.images[pair.image].emulated_compare_reference = 0;
				changed                                                       = true;
			}
		}
	}
	std::vector<bool> paired(specialization.images.size(), false);
	for (const auto& pair: pairs) {
		if (pair.image >= specialization.images.size() ||
		    !specialization.images[pair.image].emulated_compare) {
			continue;
		}
		const auto& words = snapshot.samplers[pair.sampler].dwords;
		auto&       entry = specialization.samplers[pair.sampler];
		entry.compare_func = static_cast<uint8_t>((words[0] >> 12u) & 0x7u);
		// XY_MAG_FILTER / XY_MIN_FILTER: 1 bilinear, 3 anisotropic bilinear.
		entry.linear = (((words[2] >> 20u) & 1u) != 0u) || (((words[2] >> 22u) & 1u) != 0u);
		if (!paired[pair.image]) {
			Common::DebugFlags::NoteOnce(
			    "CapyPS5-ColorCompare", program.shader_hash ^ (uint64_t {pair.image} << 56u),
			    "shader 0x%016llx image %u: compare of color format %u emulated (func %u, %s)",
			    static_cast<unsigned long long>(program.shader_hash), pair.image,
			    (snapshot.images[pair.image].dwords[1] >> 20u) & 0x1ffu,
			    static_cast<unsigned>(entry.compare_func),
			    entry.linear ? "bilinear" : "point");
		}
		paired[pair.image] = true;
	}
	for (uint32_t i = 0; i < specialization.images.size(); i++) {
		if (!paired[i]) {
			specialization.images[i].emulated_compare           = false;
			specialization.images[i].emulated_compare_reference = 0;
		}
	}
}

static bool BuildResourceSpecialization(const ResourcePlan& program, ResourceSnapshot& snapshot,
                                        ResourceSpecialization& specialization) {
	for (uint32_t i = 0; i < specialization.images.size(); i++) {
		const auto& descriptor = snapshot.images[i];
		auto&       image      = specialization.images[i];
		image.gfx7_ubnorm      = 0;
		const auto  base_index = i < program.info.images.size() ? i : image.indirect_root;
		if (base_index >= program.info.images.size()) {
			return SpecializationFail(fmt::format("image resource {} has an invalid root", i));
		}
		const auto& base = program.info.images[base_index];
		if (base.resource_class == ImageResourceClass::None ||
		    (base.atomic && base.resource_class != ImageResourceClass::Storage)) {
			return SpecializationFail(fmt::format("image resource {} has an invalid class", i));
		}
		// A candidate of a capped table that cannot be specialized is another record, which the
		// key does not select on the hardware: it reads as a null image instead of failing.
		const bool capped_child = i >= program.info.images.size() && CappedImageRoot(program, base_index);
		const auto drop_capped  = [&] {
			snapshot.images[i].dwords.fill(0u);
			image.fmask         = false;
			image.mip_count     = ImageMipCount(base, snapshot.images[i]);
			image.numeric_class = base.atomic ? Prospero::TextureNumericClass::Uint
			                                  : Prospero::TextureNumericClass::Float;
		};
		image.mip_count = ImageMipCount(base, descriptor);
		// A null T# reads zero; it keeps the dimension and cube its instructions declare. So does a
		// k8UInt T# that only takes unread atomic ORs: the host binds the null image for it too.
		if (NullImageDescriptor(descriptor) ||
		    (base.atomic &&
		     DropsAtomicUpdates(base, static_cast<Prospero::BufferFormat>(
		                                  (descriptor.dwords[1] >> 20u) & 0x1ffu)))) {
			image.numeric_class = base.atomic ? Prospero::TextureNumericClass::Uint
			                                  : Prospero::TextureNumericClass::Float;
			continue;
		}
		auto descriptor_dimension = DescriptorDimension(descriptor, base.dimension);
		if (descriptor_dimension == Decoder::ImageDimension::Dim2DMsaa &&
		    image.indirect_root == ImageResource::NoIndirectImage && ReadsFirstSample(base)) {
			descriptor_dimension = Decoder::ImageDimension::Dim2D;
		}
		if (descriptor_dimension == Decoder::ImageDimension::Unknown) {
			if (capped_child) {
				drop_capped();
				continue;
			}
			return SpecializationFail(fmt::format(
			    "image descriptor {} has unsupported type {}: {:08x},{:08x},{:08x},{:08x},"
			    "{:08x},{:08x},{:08x},{:08x}",
			    i, (descriptor.dwords[3] >> 28u) & 0xfu, descriptor.dwords[0], descriptor.dwords[1],
			    descriptor.dwords[2], descriptor.dwords[3], descriptor.dwords[4],
			    descriptor.dwords[5], descriptor.dwords[6], descriptor.dwords[7]));
		}
		image.dimension = descriptor_dimension;
		image.cube      = DescriptorIsCube(descriptor);
		const auto format =
		    static_cast<Prospero::BufferFormat>((descriptor.dwords[1] >> 20u) & 0x1ffu);
		if (base.atomic && !IsSupportedAtomicImageFormat(format, base.atomic64)) {
			if (capped_child) {
				drop_capped();
				continue;
			}
			return SpecializationFail(
			    fmt::format("atomic image descriptor {} uses unsupported format {}", i,
			                static_cast<uint32_t>(format)));
		}
		const bool storage      = base.resource_class == ImageResourceClass::Storage;
		image.fmask             = Prospero::IsFmaskTextureFormat(format);
		if (image.fmask) {
			if (storage || base.depth_compare ||
			    image.indirect_root != ImageResource::NoIndirectImage ||
			    std::ranges::any_of(program.info.sampled_pairs,
			                        [&](const auto& pair) { return pair.image == i; })) {
				if (capped_child) {
					drop_capped();
					continue;
				}
				return SpecializationFail("FMASK requires a direct image load");
			}
		}
		// See ReadsDepthBits; raw loads only, since filtering would blend the codes.
		const bool depth_bits =
		    !storage && base.unfiltered_access_only && format == Prospero::BufferFormat::k16UInt &&
		    static_cast<Prospero::TileMode>((descriptor.dwords[3] >> 20u) & 0x1fu) ==
		        Prospero::TileMode::kDepth;
		image.conversion_format = depth_bits ? format : ImageConversionFormat(format);
		const auto raw_sint_format = RawSignedStorageFormat(base, format);
		const bool raw_sint_storage = raw_sint_format != Prospero::BufferFormat::kInvalid;
		if (raw_sint_format == Prospero::BufferFormat::k16UInt) image.conversion_format = format;
		// An unconverted storage view applies its swizzle only to stores, which drop the channels
		// its format lacks, so a swizzle that only fills those is the identity. Indirect table
		// candidates keep theirs: a table with filtered accesses requires equal swizzles.
		const auto swizzle = DescriptorImageSwizzle(descriptor);
		if (image.conversion_format != Prospero::BufferFormat::kInvalid ||
		    (storage && (image.indirect_root != ImageResource::NoIndirectImage ||
		                 swizzle != FormatFillSwizzle(format)))) {
			image.shader_swizzle = swizzle;
		}
		// A PS4 UBNORM T# (see Gfx7TextureSharpToGfx10) binds as UNORM; reads are remapped in the
		// shader. Stores would need the inverse, so a storage view of one stays unsupported.
		if (Decoder::GetGuestIsa() == Decoder::GuestIsa::Gfx7 &&
		    (descriptor.dwords[7] & 0x80000000u) != 0u && ((descriptor.dwords[7] >> 19u) & 3u) != 0u) {
			if (storage || image.conversion_format != Prospero::BufferFormat::kInvalid) {
				return SpecializationFail(
				    fmt::format("image descriptor {} is a PS4 UBNORM storage or converted view", i));
			}
			image.gfx7_ubnorm = static_cast<uint8_t>((descriptor.dwords[7] >> 19u) & 3u);
		}
		image.numeric_class = Prospero::SampledTextureNumericClass(
		    depth_bits ? Prospero::BufferFormat::k16UNorm : Prospero::RemapTextureFormat(format));
		// A stale record of a PS4 table enumerated by key range: drop it as a null image. So is one in
		// a packed UNorm format, which an indirect image cannot sample (see below).
		if (Decoder::GetGuestIsa() == Decoder::GuestIsa::Gfx7 && image.indirect_root != ImageResource::NoIndirectImage &&
		    image.indirect_root != i &&
		    (image.numeric_class == Prospero::TextureNumericClass::Unsupported ||
		     (!storage && format == Prospero::BufferFormat::k11_11_10UNorm))) {
			snapshot.images[i].dwords.fill(0u);
			image.gfx7_ubnorm   = 0;
			image.numeric_class = base.atomic ? Prospero::TextureNumericClass::Uint : Prospero::TextureNumericClass::Float;
			image.dimension     = Decoder::ImageDimension::Dim2D;
			image.cube          = false;
			continue;
		}
		if (!storage && format == Prospero::BufferFormat::k11_11_10UNorm) {
			if (image.indirect_root != ImageResource::NoIndirectImage) {
				if (capped_child) {
					drop_capped();
					continue;
				}
				return SpecializationFail("packed UNorm sampling requires a direct image");
			}
			if (std::ranges::any_of(program.info.sampled_pairs,
			                       [&](const auto& pair) { return pair.image == i; }) &&
			    !ValidatePackedUnormSampling(program, snapshot, i)) return false;
		}
		if (storage) {
			// 32-bit SINT atomics run on the R32_UINT view (see ValidateStorageTexture).
			if ((!raw_sint_storage && !base.atomic &&
			     image.numeric_class == Prospero::TextureNumericClass::Sint) ||
			    image.numeric_class == Prospero::TextureNumericClass::Unsupported) {
				if (capped_child) {
					drop_capped();
					continue;
				}
				return SpecializationFail(
				    fmt::format("storage image descriptor {} uses unsupported format {}", i,
				                static_cast<uint32_t>(format)));
			}
			if (raw_sint_storage || base.atomic) {
				image.numeric_class = Prospero::TextureNumericClass::Uint;
			}
		} else if (image.numeric_class == Prospero::TextureNumericClass::Unsupported ||
		           (base.depth_compare &&
		            image.numeric_class != Prospero::TextureNumericClass::Float)) {
			if (capped_child) {
				drop_capped();
				continue;
			}
			auto message = fmt::format(
			    "sampled image descriptor {} uses unsupported format {}: root={} source={} "
			    "first_use_pc={:#x} r128={} words={:08x},{:08x},{:08x},{:08x},"
			    "{:08x},{:08x},{:08x},{:08x}",
			    i, static_cast<uint32_t>(format), base_index, base.source, base.first_use_pc,
			    base.r128, descriptor.dwords[0], descriptor.dwords[1], descriptor.dwords[2],
			    descriptor.dwords[3], descriptor.dwords[4], descriptor.dwords[5],
			    descriptor.dwords[6], descriptor.dwords[7]);
			const auto* source = Source(program, base.source);
			if (i >= program.info.images.size() && source != nullptr &&
			    source->indirect_descriptor &&
			    IsBoundedDescriptorTable(program, *source->indirect_descriptor) &&
			    specialization.images[base_index].indirect_search_iterations == 0u &&
			    !source->indirect_descriptor->pointer_table) {
				const auto& indirect = *source->indirect_descriptor;
				const size_t mapping = specialization.images[base_index].indirect_mapping_offset;
				const auto& flat = snapshot.flattened_srt;
				if (mapping < flat.size() && flat[mapping] <= flat.size() - mapping - 1u) {
					uint32_t ordinal = 0;
					for (size_t child = program.info.images.size(); child <= i; ++child)
						ordinal += specialization.images[child].indirect_root == base_index;
					uint32_t matches = 0;
					uint64_t first_offset = 0;
					for (uint32_t probe = 0; probe < flat[mapping]; ++probe) {
						if (flat[mapping + 1u + probe] != ordinal) continue;
						if (matches++ == 0u) first_offset = uint64_t {probe} * 4u;
					}
					message += fmt::format(" table_source={} ordinal={} dense_matches={} "
					                       "first_candidate_offset={:#x}",
					                       indirect.table_source, ordinal, matches, first_offset);
				}
			}
			return SpecializationFail(message);
		}
	}
	for (uint32_t root_index = 0; root_index < specialization.images.size(); root_index++) {
		auto& root = specialization.images[root_index];
		if (root.indirect_root != root_index) {
			continue;
		}
		const auto key_count = root.indirect_mapping_offset < snapshot.flattened_srt.size()
		                           ? snapshot.flattened_srt[root.indirect_mapping_offset]
		                           : 0u;
		if (key_count == 0u ||
		    static_cast<size_t>(root.indirect_mapping_offset) + 1u +
		            static_cast<size_t>(key_count) * (root.indirect_search_iterations == 0u ? 1u : 2u) >
		        snapshot.flattened_srt.size()) {
			return SpecializationFail("indirect image specialization has an invalid key mapping");
		}
		uint32_t exemplar       = ImageResource::NoIndirectImage;
		uint32_t resource_count = 0;
		for (uint32_t resource = 0; resource < specialization.images.size(); resource++) {
			if (specialization.images[resource].indirect_root != root_index) {
				continue;
			}
			resource_count++;
			if (exemplar == ImageResource::NoIndirectImage &&
			    !NullImageDescriptor(snapshot.images[resource])) {
				exemplar = resource;
			}
		}
		if (resource_count < 2u || exemplar == ImageResource::NoIndirectImage) {
			return SpecializationFail("indirect image specialization has no typed candidate");
		}
		const auto& image_class = specialization.images[exemplar];
		const auto& base = program.info.images[root_index];
		const bool storage_swizzle = base.unfiltered_access_only &&
		    base.resource_class == ImageResourceClass::Storage;
		const bool decodes_per_candidate =
		    base.resource_class != ImageResourceClass::Storage && !base.depth_compare;
		const auto is_2d = [](Decoder::ImageDimension dimension) {
			return dimension == Decoder::ImageDimension::Dim2D ||
			       dimension == Decoder::ImageDimension::Dim2DArray;
		};
		const auto is_1d_or_2d = [](Decoder::ImageDimension dimension) {
			return dimension == Decoder::ImageDimension::Dim1D ||
			       dimension == Decoder::ImageDimension::Dim2D;
		};
		// The descriptor's type selects the address layout. A 2D or 3D candidate reads the leading
		// coordinates of an equal or larger dimension, but an array with more than one slice reads
		// the next as its slice. Derivative, LOD, clamp and mip operands shift with the dimension.
		const auto leading = [&](Decoder::ImageDimension dimension, const DescriptorValue& value) {
			const bool sliced =
			    static_cast<Prospero::ImageType>((value.dwords[3] >> 28u) & 0xfu) ==
			        Prospero::ImageType::kColor2DArray &&
			    (value.dwords[4] & 0x1fffu) != ((value.dwords[4] >> 16u) & 0x1fffu);
			return !sliced &&
			       (dimension == Decoder::ImageDimension::Dim2D || dimension == base.dimension);
		};
		const bool leading_coordinates = (base.dimension == Decoder::ImageDimension::Dim2D ||
		                                  base.dimension == Decoder::ImageDimension::Dim3D) &&
		    leading(image_class.dimension, snapshot.images[exemplar]) &&
		    std::ranges::none_of(program.memory_info, [&](const MemoryInfo& memory) {
			    return memory.kind == ResourceKind::Image && memory.resource == root_index &&
			           (memory.image_has_mip || (memory.image_sample_flags &
			               (Decoder::ImageSampleFlagLod | Decoder::ImageSampleFlagDerivative |
			                Decoder::ImageSampleFlagLodClamp)) != 0u);
		    });
		for (uint32_t candidate = 0; candidate < specialization.images.size(); candidate++) {
			auto& image = specialization.images[candidate];
			if (image.indirect_root != root_index) {
				continue;
			}
			if (NullImageDescriptor(snapshot.images[candidate])) {
				image.numeric_class     = image_class.numeric_class;
				image.dimension         = image_class.dimension;
				image.mip_count         = image_class.mip_count;
				image.conversion_format = image_class.conversion_format;
				image.shader_swizzle    = image_class.shader_swizzle;
				image.cube              = image_class.cube;
			}
			const bool same_coordinates = image.dimension == image_class.dimension &&
			                              image.cube == image_class.cube;
			const bool unfiltered_coordinates = base.unfiltered_access_only &&
			    base.dimension == Decoder::ImageDimension::Dim2D &&
			    !image.cube && !image_class.cube && is_1d_or_2d(image.dimension) &&
			    is_1d_or_2d(image_class.dimension);
			const bool prefix_coordinates =
			    leading_coordinates && leading(image.dimension, snapshot.images[candidate]);
			if ((!same_coordinates && !(is_2d(image.dimension) && is_2d(image_class.dimension)) &&
			     !unfiltered_coordinates && !prefix_coordinates) ||
			    (!decodes_per_candidate &&
			     (image.conversion_format != image_class.conversion_format ||
			      (!storage_swizzle && image.shader_swizzle != image_class.shader_swizzle)))) {
				// A PS4 table enumerated by key range (32 light slots) also holds records the
				// shader never selects; their stale T#s become null images instead of failing.
				if (Decoder::GetGuestIsa() == Decoder::GuestIsa::Gfx7 || CappedImageRoot(program, root_index)) {
					Common::DebugFlags::NoteOnce(
					    "CapyPS5-Indirect", (uint64_t {program.info.images[root_index].first_use_pc} << 8u) ^ candidate,
					    "indirect image pc 0x%x candidate %u nulled: class %u/%u dim %u/%u mips %u/%u conv %u/%u",
					    program.info.images[root_index].first_use_pc, candidate,
					    static_cast<uint32_t>(image.numeric_class), static_cast<uint32_t>(image_class.numeric_class),
					    static_cast<uint32_t>(image.dimension), static_cast<uint32_t>(image_class.dimension),
					    image.mip_count, image_class.mip_count, static_cast<uint32_t>(image.conversion_format),
					    static_cast<uint32_t>(image_class.conversion_format));
					snapshot.images[candidate].dwords.fill(0u);
					image.gfx7_ubnorm       = 0;
					image.numeric_class     = image_class.numeric_class;
					image.dimension         = image_class.dimension;
					image.mip_count         = image_class.mip_count;
					image.conversion_format = image_class.conversion_format;
					image.shader_swizzle    = image_class.shader_swizzle;
					image.cube              = image_class.cube;
					continue;
				}
				return SpecializationFail(
				    fmt::format("indirect image table at pc 0x{:08x} has incompatible candidates",
				                program.info.images[root_index].first_use_pc));
			}
		}
	}
	PlanEmulatedColorCompare(program, snapshot, specialization);
	CompactImages(snapshot.images, [&](size_t index) { return !specialization.images[index].fmask; });
	return true;
}

bool BuildSamplerPlan(const ShaderInfo& base, SamplerPlan& plan) {
	plan.mapping.resize(base.samplers.size());
	plan.bindings.resize(base.samplers.size());
	std::vector<uint8_t> usage(base.samplers.size());
	for (const auto& pair: base.sampled_pairs) {
		if (pair.image >= base.images.size() || pair.sampler >= base.samplers.size()) {
			return false;
		}
		usage[pair.sampler] |= 1u << static_cast<uint32_t>(ClassifySampler(base.images[pair.image]));
		for (const auto candidate: base.images[pair.image].indirect_resources) {
			if (candidate >= base.images.size()) return false;
			usage[pair.sampler] |= 1u << static_cast<uint32_t>(ClassifySampler(base.images[candidate]));
		}
		for (const auto candidate: base.samplers[pair.sampler].indirect_resources) {
			if (candidate >= base.samplers.size()) return false;
			usage[candidate] |= usage[pair.sampler];
		}
	}
	for (uint32_t index = 0; index < base.samplers.size(); index++) {
		auto& mapping = plan.mapping[index];
		mapping.fill(UINT32_MAX);
		const auto classes = usage[index] == 0u ? 1u : usage[index];
		bool       first   = true;
		for (uint32_t type = 0; type < mapping.size(); type++) {
			if ((classes & (1u << type)) == 0u) continue;
			const auto target = first ? index : static_cast<uint32_t>(plan.bindings.size());
			if (!first) plan.bindings.emplace_back();
			mapping[type]         = target;
			plan.bindings[target] = {index, static_cast<SamplerClass>(type)};
			first                = false;
		}
	}
	return true;
}

template <typename Predicate>
static std::vector<ResourceBlock> ResourceControlFlow(const Program& program, const Predicate& predicate) {
	// The renderer checks captured scalar reads against final buffer and image write ranges.
	if (program.has_address_writes) {
		return {};
	}
	std::unordered_map<const Block*, uint32_t> indices;
	for (uint32_t i = 0; i < program.blocks.size(); i++) {
		if (!indices.emplace(program.blocks[i], i).second) {
			return {};
		}
	}
	std::vector<ResourceBlock> blocks(program.blocks.size());
	for (uint32_t i = 0; i < blocks.size(); i++) {
		auto&                 block      = blocks[i];
		const auto&             info       = *program.blocks[i];
		const auto&           terminator = info.terminator;
		const std::array        targets {terminator.true_block, terminator.false_block};
		std::span<Block* const> successors;
		switch (terminator.kind) {
			case CFG::TerminatorKind::Branch: successors = std::span(targets).first(1); break;
			case CFG::TerminatorKind::ConditionalBranch:
				successors      = targets;
				block.condition = info.Condition();
				break;
			case CFG::TerminatorKind::IndirectBranch: successors = info.ImmSuccessors(); break;
			case CFG::TerminatorKind::Return: break;
			default: return {};
		}
		for (const auto successor: successors) {
			const auto found = indices.find(successor);
			if (found == indices.end()) {
				return {};
			}
			block.successors.push_back(found->second);
		}
		for (const auto& inst: *program.blocks[i]) {
			const auto op     = inst.GetOpcode();
			if (op == ValueOpcode::ReadConst) {
				block.srt_reads.push_back(inst.Arg(1).Resolve().U32());
				continue;
			}
			const auto buffer = BufferAccessOf(op);
			const auto image  = ImageOpcodeInfoOf(op);
			if (buffer == BufferAccess::None && image.access == ImageAccess::None) {
				continue;
			}
			const auto& memory = program.memory_info.at(inst.Flags<MemoryFlags>().index);
			if (memory.planning_only || memory.kind == ResourceKind::IndirectBuffer) {
				continue;
			}
			if (buffer != BufferAccess::None) {
				block.sources.push_back(program.info.buffers.at(memory.resource).source);
			} else {
				block.sources.push_back(program.info.images.at(memory.resource).source);
				block.images.push_back(memory.resource);
				if (image.needs_sampler) {
					block.sources.push_back(program.info.samplers.at(memory.sampler).source);
				}
			}
		}
		for (auto* list: {&block.sources, &block.images}) {
			std::ranges::sort(*list);
			list->erase(std::unique(list->begin(), list->end()), list->end());
		}
	}
	for (auto& block: blocks) block.condition = predicate(block.condition);
	if (std::ranges::none_of(
	        blocks, [](const ResourceBlock& block) { return !block.condition.IsEmpty(); })) {
		return {};
	}
	return blocks;
}

// ResolveComputeBufferFill proves complete workgroups and matching requested extents, so every
// dispatch-bound predicate accepted here is true for every invocation covered by the fill.
static bool IsFullDispatchPredicate(Value value, uint32_t depth = 0) {
	value = value.Resolve();
	if (value == Value(true)) return true;
	const auto* inst = value.TryInstruction();
	if (inst == nullptr || depth > 32) return false;
	if (inst->GetOpcode() == ValueOpcode::LogicalAnd) {
		return IsFullDispatchPredicate(inst->Arg(0), depth + 1) &&
		       IsFullDispatchPredicate(inst->Arg(1), depth + 1);
	}
	if (inst->GetOpcode() != ValueOpcode::ULessThan32) return false;
	const auto* global = inst->Arg(0).Resolve().TryInstruction();
	const auto* extent = inst->Arg(1).Resolve().TryInstruction();
	if (global == nullptr || global->GetOpcode() != ValueOpcode::GetBuiltin ||
	    global->Arg(0).Resolve() != Value(static_cast<uint32_t>(StageInputKind::GlobalInvocationId)) ||
	    extent == nullptr || extent->GetOpcode() != ValueOpcode::GetDispatchThreadExtent)
		return false;
	const auto axis = global->Arg(1).Resolve();
	return axis.IsImmediate() && axis.U32() < 3 && extent->Arg(0).Resolve() == axis;
}

static std::optional<std::array<uint64_t, 3>> FillIndex(Value value, uint32_t axis, Value guard) {
	return AffineIndex<3>(value, [&](Value at) { return ResolveActiveU32(at, guard); },
	    [&](Value at) -> std::optional<size_t> {
		    const auto* inst = at.TryInstruction();
		    if (inst == nullptr || inst->GetOpcode() != ValueOpcode::GetBuiltin ||
		        inst->Arg(1) != Value(axis)) return {};
		    if (inst->Arg(0) == Value(static_cast<uint32_t>(StageInputKind::LocalInvocationId))) return 1u;
		    if (inst->Arg(0) == Value(static_cast<uint32_t>(StageInputKind::WorkgroupId))) return 2u;
		    return {};
	    });
}

// A store guard made of full-dispatch terms and at most one `index < limit` (or `limit > index`)
// term, `index` being the store's element index and `limit` a uniform runtime value: the PS4
// SDK's fill shader skips the threads past its element count so.
static bool MatchFillGuard(const Program& program, Value guard, Value index,
                           std::array<Value, 2>& limits, uint32_t depth = 0) {
	guard = guard.Resolve();
	if (IsFullDispatchPredicate(guard)) return true;
	const auto* inst = guard.TryInstruction();
	if (inst == nullptr || depth > 32) return false;
	if (inst->GetOpcode() == ValueOpcode::LogicalAnd) {
		return MatchFillGuard(program, inst->Arg(0), index, limits, depth + 1) &&
		       MatchFillGuard(program, inst->Arg(1), index, limits, depth + 1);
	}
	Value bound;
	if (inst->GetOpcode() == ValueOpcode::ULessThan32 && inst->Arg(0).Resolve() == index) {
		bound = inst->Arg(1).Resolve();
	} else if (inst->GetOpcode() == ValueOpcode::UGreaterThan32 && inst->Arg(1).Resolve() == index) {
		bound = inst->Arg(0).Resolve();
	} else {
		return false;
	}
	if (bound.GetType() != Type::U32 || !ValidateRuntimeValue(program, bound, RuntimeValueType::Integer))
		return false;
	// The PS4 fill shader tests its count twice (V_CMPX in VOP2 and VOP3 form, two reads).
	for (auto& limit: limits) {
		if (limit.IsEmpty() || limit == bound) {
			limit = bound;
			return true;
		}
	}
	return false;
}

// `setprop debug.capy.fill_why 1` (before shaders compile): log once per shader and reason why
// a compute shader is not taken as a uniform fill (tag CapyPS5-Fill, source line of the check).
// An IR value as an expression tree, for the fill_why log.
static std::string FillValueText(Value v, int depth = 0) {
	v = v.Resolve();
	if (v.IsImmediate()) {
		if (v.GetType() == Type::U1) return v == Value(true) ? "true" : "false";
		if (v.GetType() == Type::U32) return fmt::format("{:#x}", v.U32());
		if (v.GetType() == Type::U64) return fmt::format("{:#x}", v.U64());
		return "imm";
	}
	const auto* i = v.TryInstruction();
	if (i == nullptr) return "?";
	std::string out(ValueOpcodeName(i->GetOpcode()));
	if (depth >= 10) return out + "(..)";
	out += "(";
	for (size_t a = 0; a < i->NumArgs(); ++a) out += (a ? ", " : "") + FillValueText(i->Arg(a), depth + 1);
	return out + ")";
}

static UniformFillPlan FillReject(const Program& program, int line, int opcode = -1) {
	static Common::DebugFlags::CachedValue fill_why("debug.capy.fill_why", 0);
	if (fill_why.Get() != 0 && program.stage == ShaderType::Compute) {
		Common::DebugFlags::NoteOnce("CapyPS5-Fill", program.shader_hash ^ (static_cast<uint64_t>(line) << 48u),
		                             "cs %016llx: not a uniform fill (check at line %d, opcode %d)",
		                             static_cast<unsigned long long>(program.shader_hash), line, opcode);
	}
	return {};
}

// Whether `condition` is one of the terms the store guard ANDs together (true wherever it writes).
static bool GuardImplies(Value guard, Value condition, uint32_t depth = 0) {
	guard = guard.Resolve();
	if (guard == condition.Resolve()) return true;
	const auto* inst = guard.TryInstruction();
	if (inst == nullptr || depth > 32 || inst->GetOpcode() != ValueOpcode::LogicalAnd) return false;
	return GuardImplies(inst->Arg(0), condition, depth + 1) || GuardImplies(inst->Arg(1), condition, depth + 1);
}

static UniformFillPlan AnalyzeUniformFill(const Program& program) {
	if (program.stage != ShaderType::Compute || program.blocks.empty() || program.info.uses_dma ||
	    !program.info.samplers.empty()) {
		return FillReject(program, __LINE__);
	}
	// Every block, without loops. Branches only skip work: the single store's own guard decides
	// which threads write (an EXECZ branch around it skips the store when no lane would write).
	std::unordered_set<const Block*> visited;
	std::vector<const Block*>        pending {program.blocks.front()};
	const Inst*                      store = nullptr;
	while (!pending.empty()) {
		const auto* block = pending.back();
		pending.pop_back();
		if (block == nullptr) return FillReject(program, __LINE__);
		if (!visited.insert(block).second) continue;
		for (const auto& inst: *block) {
			if (AddressOpcodeInfoOf(inst.GetOpcode()).access != AddressAccess::None)
				return FillReject(program, __LINE__, static_cast<int>(inst.GetOpcode()));
			// References only keep a branch condition or target alive; they write nothing.
			if (!inst.MayHaveSideEffects() || inst.GetOpcode() == ValueOpcode::Reference ||
			    inst.GetOpcode() == ValueOpcode::ReferenceU32)
				continue;
			if (store != nullptr || (BufferAccessOf(inst.GetOpcode()) != BufferAccess::Write &&
			                         inst.GetOpcode() != ValueOpcode::ImageWrite))
				return FillReject(program, __LINE__, static_cast<int>(inst.GetOpcode()));
			store = &inst;
		}
		const auto& term = block->terminator;
		if (term.loop_header) return FillReject(program, __LINE__);
		if (term.kind == CFG::TerminatorKind::Return) continue;
		if (term.kind == CFG::TerminatorKind::Branch) {
			pending.push_back(term.true_block);
		} else if (term.kind == CFG::TerminatorKind::ConditionalBranch) {
			pending.push_back(term.true_block);
			pending.push_back(term.false_block);
		} else {
			return FillReject(program, __LINE__);
		}
	}
	if (store == nullptr || visited.size() != program.blocks.size()) return FillReject(program, __LINE__);
	for (const auto& buffer: program.info.buffers) {
		if (buffer.read && (!buffer.scalar || buffer.written)) return FillReject(program, __LINE__);
	}
	const auto& memory = program.memory_info.at(store->Flags<MemoryFlags>().index);
	UniformFillPlan result;
	result.fill.resource = memory.resource;
	Value data;
	Value guard(true);
	if (store->GetOpcode() == ValueOpcode::ImageWrite) {
		if (program.info.images.size() != 1 || memory.dmask != 1 || memory.data_bits != 32 ||
		    memory.image_has_mip || memory.image_sample_flags != 0 || memory.image_r128 ||
		    memory.image_dimension != Decoder::ImageDimension::Dim2DArray ||
		    store->Arg(3).Resolve() != Value(true)) return FillReject(program, __LINE__);
		const auto& image = program.info.images[memory.resource];
		if (image.read || image.atomic || image.mip_mode != ImageMipMode::None) return FillReject(program, __LINE__);
		const auto* address = store->Arg(1).ResolveInstruction();
		if (address == nullptr || address->GetOpcode() != ValueOpcode::MakeImageAddress) return FillReject(program, __LINE__);
		for (uint32_t axis = 0; axis < 3; ++axis) {
			const auto index = FillIndex(address->Arg(axis), axis, guard);
			if (!index || (*index)[0] != 0) return FillReject(program, __LINE__);
			if (axis < 2) {
				if ((*index)[1] != 1 || (*index)[2] == 0) return FillReject(program, __LINE__);
			} else if ((*index)[1] != 0 || (*index)[2] != 1) {
				return FillReject(program, __LINE__);
			}
			result.fill.group_stride[axis] = static_cast<uint32_t>((*index)[2]);
		}
		const auto* values = store->Arg(2).ResolveInstruction();
		if (values == nullptr || values->GetOpcode() != ValueOpcode::CompositeConstructU32x4)
			return FillReject(program, __LINE__);
		result.fill.kind  = UniformFillKind::Image;
		result.fill.words = 1;
		data = values->Arg(0);
	} else {
		if (!program.info.images.empty()) return FillReject(program, __LINE__);
		const auto           op = store->GetOpcode();
		constexpr std::array stores {ValueOpcode::StoreBufferU32, ValueOpcode::StoreBufferU32x2,
		                             ValueOpcode::StoreBufferU32x3, ValueOpcode::StoreBufferU32x4};
		const auto           store_op = std::ranges::find(stores, op);
		if (store_op == stores.end() || store->Arg(2).Resolve() != Value(0u) ||
		    store->Arg(3).Resolve() != Value(0u))
			return FillReject(program, __LINE__);
		guard = store->Arg(5).Resolve();
		if (!IsFullDispatchPredicate(guard) &&
		    !MatchFillGuard(program, guard, store->Arg(1).Resolve(), result.limits)) {
			static Common::DebugFlags::CachedValue fill_why("debug.capy.fill_why", 0);
			if (fill_why.Get() != 0) {
				// The guard and the index as expression trees, to extend MatchFillGuard.
				Common::DebugFlags::NoteOnce("CapyPS5-Fill", program.shader_hash ^ 0x6775617264ull,
				                             "cs %016llx guard %s | index %s",
				                             static_cast<unsigned long long>(program.shader_hash),
				                             FillValueText(guard).c_str(), FillValueText(store->Arg(1)).c_str());
			}
			return FillReject(program, __LINE__);
		}
		if (!memory.formatted || memory.typed || !memory.idxen || memory.offen || memory.offset != 0 ||
		    memory.data_bits != 32 ||
		    memory.data_dwords != static_cast<uint32_t>(store_op - stores.begin() + 1))
			return FillReject(program, __LINE__);
		const auto address = FillIndex(store->Arg(1), 0, guard);
		if (!address || (*address)[0] != 0 || (*address)[1] != 1 || (*address)[2] == 0) {
			static Common::DebugFlags::CachedValue fill_why("debug.capy.fill_why", 0);
			if (fill_why.Get() != 0) {
				Common::DebugFlags::NoteOnce("CapyPS5-Fill", program.shader_hash ^ 0x696e646578ull,
				                             "cs %016llx index %s | terms %lld,%lld,%lld",
				                             static_cast<unsigned long long>(program.shader_hash),
				                             FillValueText(store->Arg(1)).c_str(),
				                             address ? static_cast<long long>((*address)[0]) : -1ll,
				                             address ? static_cast<long long>((*address)[1]) : -1ll,
				                             address ? static_cast<long long>((*address)[2]) : -1ll);
			}
			return FillReject(program, __LINE__);
		}
		result.fill.kind = UniformFillKind::Buffer;
		result.fill.group_stride[0] = static_cast<uint32_t>((*address)[2]);
		result.fill.words = memory.data_dwords;
		data = store->Arg(4);
	}
	data = ResolveActiveU32(data, guard);
	const auto*          vector = data.TryInstruction();
	constexpr std::array composites {ValueOpcode::CompositeConstructU32x2,
	                                 ValueOpcode::CompositeConstructU32x3,
	                                 ValueOpcode::CompositeConstructU32x4};
	if (result.fill.words > 1 &&
	    (vector == nullptr || vector->GetOpcode() != composites[result.fill.words - 2]))
		return FillReject(program, __LINE__);
	for (uint32_t i = 0; i < result.fill.words; ++i) {
		auto word = ResolveActiveU32(result.fill.words == 1 ? data : vector->Arg(i), guard);
		// A register written only behind a branch reaches the store as Select(cond, value, old);
		// where the guard implies cond, the store writes value.
		for (uint32_t depth = 0; depth < 8; ++depth) {
			const auto* select = word.Resolve().TryInstruction();
			if (select == nullptr || select->GetOpcode() != ValueOpcode::SelectU32 ||
			    !GuardImplies(guard, select->Arg(0)))
				break;
			word = select->Arg(1).Resolve();
		}
		if (word.GetType() != Type::U32 ||
		    !ValidateRuntimeValue(program, word, RuntimeValueType::Integer)) {
			static Common::DebugFlags::CachedValue fill_why("debug.capy.fill_why", 0);
			if (fill_why.Get() != 0) {
				Common::DebugFlags::NoteOnce("CapyPS5-Fill", program.shader_hash ^ 0x76616c7565ull,
				                             "cs %016llx value %s",
				                             static_cast<unsigned long long>(program.shader_hash),
				                             FillValueText(word).c_str());
			}
			return FillReject(program, __LINE__);
		}
		result.values[i] = word;
	}
	return result;
}

ResourcePlan ExtractResourcePlan(const Program& program) {
	ResourcePlan plan;
	plan.stage                      = program.stage;
	plan.shader_hash                = program.shader_hash;
	plan.user_data_base             = program.user_data_base;
	plan.user_data_count            = program.user_data_count;
	plan.info                       = program.info;
	plan.memory_info                = program.memory_info;
	plan.source_reads               = program.source_reads;
	plan.srt_plan_complete          = program.srt_plan_complete;
	plan.resource_tracking_complete = program.resource_tracking_complete;

	std::unordered_map<const Inst*, Inst*> cloned;
	std::unordered_map<const Inst*, Value> forwarded; // The clone of an operation that has none.
	std::function<Value(Value)>            Clone = [&](Value value) -> Value {
		value              = value.Resolve();
		const auto* source = value.TryInstruction();
		if (source == nullptr) {
			return value;
		}
		if (source->GetOpcode() == ValueOpcode::ReadConst) {
			const auto slot = source->Arg(1).Resolve();
			EXIT_IF(!slot.IsImmediate() || slot.GetType() != Type::U32 ||
			        slot.U32() >= program.srt_reads.size());
			return Clone(program.srt_reads[slot.U32()].value);
		}
		if (const auto found = cloned.find(source); found != cloned.end()) {
			return Value(found->second);
		}
		if (const auto found = forwarded.find(source); found != forwarded.end()) {
			return found->second;
		}
		if (source->GetOpcode() == ValueOpcode::ReadFirstLane &&
		    ValidateRuntimeValue(program, source->Arg(0))) {
			// Uniform values need no new EXEC context; preserve their shared evaluation memo.
			return forwarded[source] = Clone(source->Arg(0));
		}
		if (source->GetOpcode() == ValueOpcode::Phi) {
			const auto invariant = ResolveInvariantPhi(program, value);
			if (!invariant.IsEmpty() && invariant != value) {
				return forwarded[source] = Clone(invariant);
			}
		}
		if (source->GetOpcode() == ValueOpcode::LoadBufferU32) {
			plan.requires_specialization_memory = true;
			plan.capture_specialization_reads   = true;
		}
		auto& target =
		    plan.value_storage.emplace_back(source->GetOpcode(), source->Flags<uint64_t>());
		if (source->GetOpcode() == ValueOpcode::LoadAddressU32 ||
		    source->GetOpcode() == ValueOpcode::ReadConstBuffer ||
		    source->GetOpcode() == ValueOpcode::LoadBufferU32) {
			target.SetFlags(SrtReadFlags {.index = source->Flags<MemoryFlags>().index});
		}
		cloned.emplace(source, &target);
		if (source->GetOpcode() == ValueOpcode::Phi) {
			for (size_t index = 0; index < source->NumArgs(); index++) {
				target.AddPhiOperand(nullptr, Clone(source->Arg(index)));
			}
		} else {
			for (size_t index = 0; index < source->NumArgs(); index++) {
				target.SetArg(index, Clone(source->Arg(index)));
			}
		}
		return Value(&target);
	};

	bool capture_indirect_reads = false;
	plan.descriptor_sources.reserve(program.descriptor_sources.size());
	for (const auto& source: program.descriptor_sources) {
		auto& target          = plan.descriptor_sources.emplace_back();
		target.dword_count    = source.dword_count;
		target.indirect_descriptor = source.indirect_descriptor;
		if (target.indirect_descriptor.has_value()) {
			plan.requires_specialization_memory = true;
			capture_indirect_reads = true;
			target.indirect_descriptor->key_count = Clone(target.indirect_descriptor->key_count);
			target.indirect_descriptor->selector_first =
			    Clone(target.indirect_descriptor->selector_first);
			target.indirect_descriptor->selector_mask =
			    Clone(target.indirect_descriptor->selector_mask);
		}
		for (uint32_t dword = 0; dword < source.dword_count; dword++) {
			target.dwords[dword] = Clone(source.dwords[dword]);
		}
	}
	// Destination tables share keys when their complete selector domains agree.
	// Resolve those domains lazily at dispatch time, without repeated guest reads.
	plan.selector_groups.resize(plan.descriptor_sources.size(), UINT32_MAX);
	for (uint32_t source = 0; source < plan.descriptor_sources.size(); ++source) {
		const auto& descriptor = program.descriptor_sources[source].indirect_descriptor;
		if (!descriptor || !descriptor->selector) continue;
		const auto& a = *descriptor;
		uint32_t group = 0;
		for (; group < plan.selector_keys.size(); ++group) {
			const auto& b = *program.descriptor_sources[plan.selector_keys[group].source].indirect_descriptor;
			if (EquivalentSelectorDomain(program, a, b)) break;
		}
		if (group == plan.selector_keys.size()) plan.selector_keys.push_back({.source = source});
		plan.selector_groups[source] = group;
	}
	plan.srt_reads.reserve(program.srt_reads.size());
	for (const auto& read: program.srt_reads) {
		plan.srt_reads.push_back({Clone(read.value), read.flat_offset});
	}
	// Retain integer control expressions with opaque varying leaves. Their identities
	// matter when an EXEC factor also guards a selected value; never clone float work.
	bool capture_control_reads = false;
	bool uniform_control = false;
	const auto control_value_count = plan.value_storage.size();
	struct ControlValue {
		Value value;
		bool complete = false;
	};
	std::unordered_map<const Inst*, ControlValue> predicates;
	std::unordered_map<const Block*, uint32_t> block_indices;
	for (uint32_t index = 0; index < program.blocks.size(); ++index) {
		block_indices.emplace(program.blocks[index], index);
	}
	std::function<Value(Value)> ClonePredicate = [&](Value value) -> Value {
		value = value.Resolve();
		if (value.IsEmpty()) return {};
		const auto* inst = value.TryInstruction();
		if (inst == nullptr) {
			uniform_control |= value.GetType() == Type::U1;
			return ValidateRuntimeValue(program, value, RuntimeValueType::Integer) ? value : Value {};
		}
		const auto [found, inserted] = predicates.try_emplace(inst);
		auto& entry = found->second;
		auto& result = entry.value;
		const auto opaque = [&]() -> Value {
			if (value.GetType() != Type::U1 && value.GetType() != Type::U32) return {};
			return result = Value(&plan.value_storage.emplace_back(
			    value.GetType() == Type::U1 ? ValueOpcode::UndefU1 : ValueOpcode::UndefU32));
		};
		// A recursive projection remains opaque, including unstructured loop Phis.
		if (!inserted) return entry.complete || !result.IsEmpty() ? result : opaque();
		const auto finish = [&](Value projected) {
			entry.complete = true;
			return result = projected;
		};
		if (ValidateRuntimeValue(program, value, RuntimeValueType::Integer)) {
			uniform_control = true;
			capture_control_reads = capture_control_reads ||
			    !ValidateRuntimeValue(program, value, RuntimeValueType::ImmutableInteger);
			return finish(Clone(value));
		}
		const auto op = inst->GetOpcode();
		if (op == ValueOpcode::ConditionRef) return finish(ClonePredicate(inst->Arg(0)));
		if (op == ValueOpcode::Phi) {
			if (inst->Parent() == nullptr || inst->Parent()->terminator.loop_header ||
			    inst->NumPhiBlocks() != inst->NumArgs() || inst->NumArgs() == 0u ||
			    (value.GetType() != Type::U1 && value.GetType() != Type::U32)) return finish(opaque());
			std::vector<uint32_t> predecessors;
			for (size_t index = 0; index < inst->NumArgs(); ++index) {
				const auto predecessor = block_indices.find(inst->PhiBlock(index));
				if (predecessor == block_indices.end()) return finish(opaque());
				predecessors.push_back(predecessor->second);
			}
			auto& node = plan.value_storage.emplace_back(op, inst->Flags<uint64_t>());
			plan.control_phi_predecessors.emplace(&node, std::move(predecessors));
			for (size_t index = 0; index < inst->NumArgs(); ++index)
				node.AddPhiOperand(nullptr, ClonePredicate(inst->Arg(index)));
			return finish(Value(&node));
		}
		if (op != ValueOpcode::LogicalAnd && op != ValueOpcode::LogicalOr &&
		    op != ValueOpcode::LogicalNot && op != ValueOpcode::IEqual32 &&
		    op != ValueOpcode::INotEqual32 && op != ValueOpcode::ULessThan32 &&
		    op != ValueOpcode::ULessThanEqual32 &&
		    op != ValueOpcode::SelectU1 && op != ValueOpcode::SelectU32) return finish(opaque());
		auto& node = plan.value_storage.emplace_back(op);
		for (size_t index = 0; index < inst->NumArgs(); ++index)
			node.SetArg(index, ClonePredicate(inst->Arg(index)));
		return finish(Value(&node));
	};
	plan.control_flow = ResourceControlFlow(program, ClonePredicate);
	if (!uniform_control) {
		plan.control_flow.clear();
		plan.control_phi_predecessors.clear();
		auto first = std::next(plan.value_storage.begin(), control_value_count);
		for (auto it = first; it != plan.value_storage.end(); ++it) it->Invalidate();
		plan.value_storage.erase(first, plan.value_storage.end());
	}
	plan.uniform_fill = AnalyzeUniformFill(program);
	for (uint32_t i = 0; i < plan.uniform_fill.fill.words; ++i) {
		plan.uniform_fill.values[i] = Clone(plan.uniform_fill.values[i]);
	}
	for (auto& limit: plan.uniform_fill.limits) {
		if (!limit.IsEmpty()) {
			limit = Clone(limit);
		}
	}
	plan.capture_specialization_reads |=
	    capture_indirect_reads || capture_control_reads || !plan.source_reads.empty();
	if (plan.capture_specialization_reads) {
		// Every former flat alias now targets its retained raw read. Mark those reads
		// on the normalized graph, so discarded Phi/EXEC dependencies stay discarded.
		std::unordered_set<const Inst*> planned_reads;
		for (const auto& read: plan.srt_reads) {
			auto* inst = read.value.ResolveInstruction();
			EXIT_IF(inst == nullptr || (inst->GetOpcode() != ValueOpcode::LoadAddressU32 &&
			                           inst->GetOpcode() != ValueOpcode::ReadConstBuffer));
			planned_reads.insert(inst);
		}
		for (const auto& source: plan.descriptor_sources) {
			if (!source.indirect_descriptor.has_value()) continue;
			const auto& indirect = *source.indirect_descriptor;
			if (indirect.selector) {
				MarkCleanReads(planned_reads, Source(plan, indirect.selector->source));
				if (indirect.selector->rows)
					MarkCleanReads(planned_reads, Source(plan, indirect.selector->rows->source));
			}
			MarkCleanReads(planned_reads, nullptr, indirect.selector_mask);
			MarkCleanReads(planned_reads, nullptr, indirect.selector_first);
			MarkCleanReads(planned_reads, nullptr, indirect.key_count);
			if (indirect.sources.empty()) {
				MarkCleanReads(planned_reads, Source(plan, indirect.table_source));
			} else {
				for (const auto candidate: indirect.sources) {
					MarkCleanReads(planned_reads, Source(plan, candidate));
				}
			}
		}
		// Clean writable addresses prove that shader writes cannot overlap captured reads.
		for (const auto& buffer: plan.info.buffers) {
			if (buffer.written) MarkCleanReads(planned_reads, Source(plan, buffer.source));
		}
		for (const auto& image: plan.info.images) {
			if (image.written) MarkCleanReads(planned_reads, Source(plan, image.source));
		}
	}
	if (capture_indirect_reads || !plan.source_reads.empty())
		plan.resource_tracking_complete &= !program.has_address_writes;
	// Every evaluation slot is given out before the plan can be shared with the draw prefetch.
	plan.AssignEvaluationSlots();
	CompileSrtWalker(plan);
	return plan;
}

static bool MaterializeFail(const char* reason) {
	t_materialize_failure = reason;
	return false;
}

const char* LastMaterializeFailure() {
	return t_materialize_failure;
}

bool MaterializeResources(const ResourcePlan& program, const SrtRuntime& runtime,
                          ResourceSnapshot& snapshot, ResourceSpecialization& specialization,
                          bool* retry) {
	auto& selector_cache = program.Scratch().selector_keys;
	selector_cache.resize(program.selector_keys.size());
	for (auto& keys: selector_cache) keys.resolved = false;
	if (!program.resource_tracking_complete ||
	    ((program.requires_specialization_memory || !program.source_reads.empty()) &&
	     runtime.read_specialization_memory == nullptr)) {
		return MaterializeFail("resource tracking incomplete or no specialization-memory reader");
	}
	const auto uses_workgroup_count = [](const DescriptorSource& source) {
		return source.indirect_descriptor && source.indirect_descriptor->workgroup_axis != UINT32_MAX;
	};
	const bool capture_reads = program.capture_specialization_reads || !program.source_reads.empty() ||
	    (runtime.indirect_args_address != 0u &&
	     std::ranges::any_of(program.descriptor_sources, uses_workgroup_count));
	auto& reads = snapshot.specialization_reads;
	reads = program.source_reads;
	SrtReadCapture capture {runtime, reads};
	auto observed = capture_reads ? capture.ObservedRuntime() : runtime;
	SrtWalker clean(program, CleanRuntime(observed));
	SrtWalker walker(program, observed,
	                 capture_reads || program.requires_specialization_memory ? &clean : nullptr);
	if (!walker.RefreshFlatBuffer(snapshot.flattened_srt)) {
		static thread_local std::string reason;
		reason = fmt::format("SRT walk could not refresh the flattened table (plan_complete={}, "
		                     "failed at {}, address {:#x}, backing-only reader {}, user SGPRs {:#x})",
		                     program.srt_plan_complete, LastSrtFailedOpcode(), LastSrtFailedAddress(),
		                     LastSrtFailedSpecialization(), fmt::join(runtime.user_data, " "));
		return MaterializeFail(reason.c_str());
	}
	const auto active = std::span<const uint8_t>(program.Scratch().active_sources);
	std::array<uint32_t, 3> workgroup_counts {};
	if (runtime.indirect_args_address != 0u) {
		for (uint32_t source = 0; source < program.descriptor_sources.size(); ++source) {
			if ((!active.empty() && !active[source]) ||
			    !uses_workgroup_count(program.descriptor_sources[source])) continue;
			if ((runtime.indirect_args_address & 3u) != 0u ||
			    !ReadTable(runtime.indirect_args_address, sizeof(workgroup_counts), 0u,
			               observed, workgroup_counts)) return false;
			observed.workgroup_counts = workgroup_counts;
			break;
		}
	}
	snapshot.uniform_fill = {};
	const auto& fill = program.uniform_fill;
	const auto words = fill.fill.words;
	std::array<uint32_t, 4> stored {};
	bool uniform_fill = words != 0;
	for (uint32_t i = 0; i < words && uniform_fill; ++i) {
		uniform_fill = clean.Evaluate(fill.values[i], stored[i]) && stored[i] == stored[0];
	}
	uint32_t limit = UINT32_MAX;
	for (const auto& limit_value: fill.limits) {
		uint32_t evaluated = 0;
		if (uniform_fill && !limit_value.IsEmpty()) {
			uniform_fill = clean.Evaluate(limit_value, evaluated);
			limit        = std::min(limit, evaluated);
		}
	}
	if (uniform_fill) {
		snapshot.uniform_fill = fill.fill;
		snapshot.uniform_fill.value = stored[0];
		snapshot.uniform_fill.limit = limit;
	}
	const auto evaluate = [&](uint32_t source, DescriptorValue& value, bool written = false) {
		if (source >= program.descriptor_sources.size()) {
			return false;
		}
		if (active.empty() || active[source]) {
			return (capture_reads && written ? clean : walker).EvaluateDescriptor(source, value) ||
			    SpecializationFail(fmt::format("descriptor evaluation source={}", source));
		}
		value = {};
		value.dword_count = program.descriptor_sources[source].dword_count;
		return true;
	};
	const auto resource_failed = [&](std::string_view kind, uint32_t resource, uint32_t source,
	                                 size_t candidates) {
		return SpecializationFail(fmt::format("indirect {} resource={} source={} candidates={}",
		    kind, resource, source, candidates));
	};
	bool validate_buffer_keys = false;
	snapshot.buffers.resize(program.info.buffers.size());
	specialization.buffers.assign(program.info.buffers.size(), {});
	for (uint32_t i = 0; i < snapshot.buffers.size(); ++i) {
		const auto base_index =
		    i < program.info.buffers.size() ? i : specialization.buffers[i].indirect_root;
		if (base_index >= program.info.buffers.size()) return MaterializeFail("buffer index past the plan");
		const auto& base = program.info.buffers[base_index];
		if (i < program.info.buffers.size()) {
			const auto* source = Source(program, base.source);
			if (source == nullptr) return MaterializeFail("buffer descriptor source missing");
			if (source->indirect_descriptor.has_value()) {
				snapshot.buffers[i] = {.dword_count = 4u};
				if (active.empty() || active[base.source]) {
					if (!MaterializeIndirectDescriptor(
					        program, base.source, i, 4u, 4u, observed, clean, snapshot,
					        snapshot.buffers, specialization.buffers,
					        [&](DescriptorValue& value, bool unproven_key) {
						        return NormalizeIndirectBuffer(value,
						                                       source->indirect_descriptor->indexed,
						                                       base, unproven_key);
					        }, &validate_buffer_keys, true))
						return MaterializeFail("indirect buffer descriptor could not be materialized");
				}
			} else if (!evaluate(base.source, snapshot.buffers[i], base.written)) {
				return MaterializeFail("buffer descriptor could not be evaluated");
			}
		}
		auto&                descriptor_value = snapshot.buffers[i];
		if (Decoder::GetGuestIsa() == Decoder::GuestIsa::Gfx7) {
			Decoder::Gfx7BufferSharpToGfx10(descriptor_value.dwords.data());
		}
		ShaderBufferResource descriptor;
		if (!DecodeBufferDescriptor(descriptor_value, descriptor)) {
			return SpecializationFail(fmt::format("buffer descriptor {} has invalid width", i));
		}
		if (descriptor.Type() != 0) {
			descriptor_value.dwords.fill(0);
			descriptor = {};
		}
		auto       packed_stride = descriptor.PackedStride();
		const auto stride        = packed_stride & 0x3fffu;
		const bool swizzle       = stride != 0u && ((packed_stride >> 14u) & 1u) != 0u;
		if (stride == 0u) {
			packed_stride &= ~((1u << 14u) | (3u << 16u));
		} else if (!swizzle) {
			packed_stride &= ~(3u << 16u);
		}
		// PS4 buffers keep their old addressing: gfx7 has no OOB_SELECT.
		if (Decoder::GetGuestIsa() != Decoder::GuestIsa::Gfx7 && descriptor.ChecksIndex() &&
		    descriptor.GetSize() <= BufferResource::MaxIndexCheckedSize) {
			packed_stride |= BufferResource::IndexCheckBit;
		}
		auto& buffer         = specialization.buffers[i];
		buffer.packed_stride = packed_stride;
		buffer.descriptor_format =
		    base.formatted ? descriptor.Format() : Prospero::BufferFormat::kInvalid;
		buffer.descriptor_swizzle = base.formatted ? descriptor.DstSelXYZW() : DstSel(4, 5, 6, 7);
		buffer.zero_stride_oob    = descriptor.OutOfBounds() == 0u && stride == 0u;
		buffer.scalar_empty       = base.scalar && descriptor.GetSize() == 0u;
	}
	if (validate_buffer_keys || !program.call_table_reads.empty()) {
		// Only the resolved destinations can write. Check after all indirect children exist.
		for (uint32_t i = 0; i < snapshot.buffers.size(); ++i) {
			const auto root = i < program.info.buffers.size() ? i : specialization.buffers[i].indirect_root;
			const auto& resource = program.info.buffers[root];
			if (!resource.written) continue;
			if (validate_buffer_keys && BufferWriteOverlaps(resource, snapshot.buffers[i], reads))
				return SpecializationFail("buffer write overlaps its descriptor selection");
			// A linked call resolves its target from the function table. A store into that range
			// would make the shader run the refresh-time link instead of the target it loaded, so
			// reject the dispatch; the next dispatch refreshes the table and re-links.
			if (!program.call_table_reads.empty() &&
			    BufferWriteOverlaps(resource, snapshot.buffers[i], program.call_table_reads)) {
				if (retry != nullptr) *retry = true;
				return SpecializationFail("buffer write overlaps a captured call table");
			}
		}
	}
	snapshot.images.resize(program.info.images.size());
	specialization.images.resize(program.info.images.size());
	for (uint32_t i = 0; i < program.info.images.size(); ++i) {
		const auto& image = program.info.images[i];
		specialization.images[i] = {
		    .numeric_class = image.numeric_class,
		    .dimension = image.dimension,
		    .mip_count = image.mip_count,
		    .conversion_format = image.conversion_format,
		    .shader_swizzle = image.shader_swizzle,
		    .indirect_root = image.indirect_root,
		    .indirect_mapping_offset = image.indirect_mapping_offset,
		    .indirect_search_iterations = image.indirect_search_iterations,
		    .cube = image.cube,
		};
		const auto* source = Source(program, image.source);
		if (source == nullptr) {
			return MaterializeFail("image descriptor source missing");
		}
		if (source->indirect_descriptor.has_value()) {
			snapshot.images[i] = {.dword_count = 8u};
			if ((!active.empty() && !active[image.source]) || !WalkedImageActive(program, i)) {
				continue;
			}
			const auto& indirect = *source->indirect_descriptor;
			const bool bounded_table = IsBoundedDescriptorTable(program, indirect);
			// A capped table's rows are mostly other records: keep only the declared dimension.
			const bool capped_table = indirect.capped;
			if (!MaterializeIndirectDescriptor(
			        program, image.source, i, 8u, image.r128 ? 4u : 8u, observed, clean, snapshot, snapshot.images,
			        specialization.images, [&](DescriptorValue& value, bool) {
				        // Table entries are guest T#s too: a PS4 one needs the same conversion as
				        // a directly loaded descriptor.
				        if (Decoder::GetGuestIsa() == Decoder::GuestIsa::Gfx7 && !NullImageDescriptor(value)) {
					        Decoder::Gfx7TextureSharpToGfx10(value.dwords.data());
					        // A stale record can name an address no PS4 mapping has (above 40 bits).
					        const uint64_t address =
					            ((static_cast<uint64_t>(value.dwords[1] & 0xffu) << 32u) | value.dwords[0]) << 8u;
					        // ...or reserved swizzle selectors (2, 3 in DST_SEL_X..W).
					        bool reserved_swizzle = false;
					        for (uint32_t component = 0; component < 4u; ++component) {
						        const uint32_t selector = (value.dwords[3] >> (3u * component)) & 7u;
						        reserved_swizzle |= selector == 2u || selector == 3u;
					        }
					        if (address == 0u || address >= (1ull << 40u) || reserved_swizzle) {
						        value.dwords.fill(0u);
					        }
				        }
				        // A broad heap also contains resources for other typed image operations.
				        // A sample of a T# whose channels all select 0 reads 0 at any address.
				        if (NullImageDescriptor(value) || !ValidImageDescriptor(value, image.r128) ||
				            (image.sample_access_only && !image.depth_compare &&
				             DescriptorImageSwizzle(value) == 0u) ||
				            ((bounded_table || capped_table) &&
				             DescriptorDimension(value, image.dimension) != image.dimension))
					        value.dwords.fill(0u);
				        return true;
			        }, nullptr, false, &runtime)) {
				return MaterializeFail("indirect image descriptor could not be materialized");
			}
		} else {
			if (!evaluate(image.source, snapshot.images[i], image.written)) {
				return MaterializeFail("image descriptor could not be evaluated");
			}
			if (Decoder::GetGuestIsa() == Decoder::GuestIsa::Gfx7) {
				Decoder::Gfx7TextureSharpToGfx10(snapshot.images[i].dwords.data());
			}
			// An image listed only by unreached blocks reads zero, not its source's descriptor.
			if (!WalkedImageActive(program, i) ||
			    !ValidImageDescriptor(snapshot.images[i], image.r128)) {
				snapshot.images[i].dwords.fill(0);
			}
		}
	}
	snapshot.samplers.resize(program.info.samplers.size());
	specialization.samplers.assign(program.info.samplers.size(), {});
	for (uint32_t i = 0; i < snapshot.samplers.size(); ++i) {
		const auto base_index =
		    i < program.info.samplers.size() ? i : specialization.samplers[i].indirect_root;
		if (base_index >= program.info.samplers.size()) return false;
		if (i < program.info.samplers.size()) {
			auto source = program.info.samplers[i].source;
			const auto* descriptor = Source(program, source);
			if (descriptor == nullptr) return MaterializeFail("sampler source past the plan");
			const auto* indirect = descriptor->indirect_descriptor ? &*descriptor->indirect_descriptor : nullptr;
			if (indirect != nullptr && indirect->sources.empty()) {
				snapshot.samplers[i] = {.dword_count = 4u};
				if ((active.empty() || active[source]) && !MaterializeIndirectDescriptor(
				        program, source, i, 4u, 4u, observed, clean, snapshot, snapshot.samplers,
				        specialization.samplers,
				        [](DescriptorValue&, bool) { return true; }))
					return resource_failed("sampler", i, source, snapshot.samplers.size());
			} else {
				if (indirect != nullptr) source = indirect->sources[0];
				if (!evaluate(source, snapshot.samplers[i])) return MaterializeFail("sampler descriptor could not be evaluated");
			}
		}
		auto&       specialized  = specialization.samplers[i];
		const auto& words        = snapshot.samplers[i].dwords;
		specialized.unnormalized = (words[0] & (1u << 15u)) != 0u;
		if (specialized.unnormalized || program.info.samplers[base_index].texel_coords) {
			const bool mips            = ((words[2] >> 26u) & 3u) != 0u;
			specialized.texel_lods     = mips ? words[1] & 0xffffffu : 0u;
			specialized.texel_lod_bias = words[2] & 0x3fffu;
		}
		if (program.info.samplers[base_index].gather_lod) {
			const auto control = snapshot.samplers[i].dwords[2];
			const auto filter = (control >> 26u) & 3u;
			const auto perf_mip = (snapshot.samplers[i].dwords[1] >> 24u) & 15u;
			// MipNone always selects the base level. Point/linear selection requires zero
			// primary/secondary bias; linear mip snapping is not implemented.
			if (filter > 2u || (filter != 0u && (control & 0xfffffu) != 0u) ||
			    (filter == 2u && perf_mip != 0u)) {
				return SpecializationFail(
				    "explicit-LOD gather requires None, unbiased Point, or unbiased Linear without mip snapping");
			}
		}
	}
	snapshot.user_data.assign(runtime.user_data.begin(), runtime.user_data.end());
	return BuildResourceSpecialization(program, snapshot, specialization);
}

void ApplyResourceSpecialization(Program& program, const ResourceSpecialization& specialization) {
	EXIT_IF(!program.resource_tracking_complete || program.shader_info_complete);
	EXIT_IF(program.info.buffers.size() > specialization.buffers.size() ||
	        program.info.images.size() > specialization.images.size() ||
	        program.info.samplers.size() > specialization.samplers.size());

	auto& buffers = program.info.buffers;
	const auto original_buffer_count = buffers.size();
	buffers.reserve(specialization.buffers.size());
	for (uint32_t index = 0; index < specialization.buffers.size(); ++index) {
		const auto& source = specialization.buffers[index];
		if (index >= buffers.size()) {
			EXIT_IF(source.indirect_root >= original_buffer_count);
			buffers.push_back(buffers[source.indirect_root]);
		}
		auto& buffer                      = buffers[index];
		buffer.packed_stride              = source.packed_stride;
		buffer.descriptor_format          = source.descriptor_format;
		buffer.descriptor_swizzle         = source.descriptor_swizzle;
		buffer.indirect_root              = source.indirect_root;
		buffer.indirect_mapping_offset    = source.indirect_mapping_offset;
		buffer.indirect_search_iterations = source.indirect_search_iterations;
		buffer.indirect_resources.clear();
	}
	for (uint32_t index = 0; index < buffers.size(); ++index) {
		const auto root = buffers[index].indirect_root;
		if (root != BufferResource::NoIndirectBuffer) {
			EXIT_IF(root >= buffers.size());
			buffers[root].indirect_resources.push_back(index);
		}
	}
	auto& images = program.info.images;
	const auto original_image_count = images.size();
	images.reserve(specialization.images.size());
	for (uint32_t index = 0; index < specialization.images.size(); index++) {
		const auto& source = specialization.images[index];
		if (index >= images.size()) {
			EXIT_IF(source.indirect_root >= original_image_count);
			images.push_back(images[source.indirect_root]);
		}
		auto& image                      = images[index];
		image.numeric_class              = source.numeric_class;
		image.dimension                  = source.dimension;
		image.mip_count                  = source.mip_count;
		image.conversion_format          = source.conversion_format;
		image.shader_swizzle             = source.shader_swizzle;
		image.indirect_root              = source.indirect_root;
		image.indirect_mapping_offset    = source.indirect_mapping_offset;
		image.indirect_search_iterations = source.indirect_search_iterations;
		image.cube                       = source.cube;
		image.emulated_compare           = source.emulated_compare;
		image.emulated_compare_reference = source.emulated_compare_reference;
		image.gfx7_ubnorm                = source.gfx7_ubnorm;
		if (source.emulated_compare) {
			// Bound and declared as a plain color image; its sampler loses the compare below.
			image.depth_compare = false;
		}
		image.indirect_resources.clear();
	}
	for (uint32_t index = 0; index < images.size(); index++) {
		const auto root = images[index].indirect_root;
		if (root != ImageResource::NoIndirectImage) {
			EXIT_IF(root >= images.size());
			images[root].indirect_resources.push_back(index);
		}
	}

	auto& samplers      = program.info.samplers;
	auto& sampled_pairs = program.info.sampled_pairs;
	const auto base_sampler_count = samplers.size();
	samplers.reserve(specialization.samplers.size());
	for (uint32_t index = 0; index < specialization.samplers.size(); ++index) {
		const auto& source = specialization.samplers[index];
		if (index >= samplers.size()) {
			EXIT_IF(source.indirect_root >= base_sampler_count);
			samplers.push_back(samplers[source.indirect_root]);
			samplers.back().indirect_resources.clear();
		}
		samplers[index].indirect_root = source.indirect_root;
		samplers[index].indirect_mapping_offset = source.indirect_mapping_offset;
		samplers[index].indirect_search_iterations = source.indirect_search_iterations;
		samplers[index].unnormalized               = source.unnormalized;
		samplers[index].texel_lods                 = source.texel_lods;
		samplers[index].texel_lod_bias             = source.texel_lod_bias;
	}
	for (uint32_t index = 0; index < samplers.size(); ++index) {
		const auto root = samplers[index].indirect_root;
		if (root != SamplerResource::NoIndirectSampler) {
			EXIT_IF(root >= samplers.size());
			samplers[root].indirect_resources.push_back(index);
		}
	}
	SamplerPlan sampler_plan;
	EXIT_IF(!BuildSamplerPlan(program.info, sampler_plan));
	const auto original_sampler_count = samplers.size();
	samplers.reserve(sampler_plan.bindings.size());
	for (uint32_t index = 0; index < sampler_plan.bindings.size(); index++) {
		const auto& binding = sampler_plan.bindings[index];
		if (index >= original_sampler_count) {
			samplers.push_back(samplers[binding.source]);
		}
		samplers[index].snapshot_index = binding.source;
		samplers[index].force_point_filtering = binding.type == SamplerClass::Integer;
		samplers[index].integer_border        = binding.type != SamplerClass::Float;
		if (binding.source < specialization.samplers.size()) {
			samplers[index].emulated_compare_func   = specialization.samplers[binding.source].compare_func;
			samplers[index].emulated_compare_linear = specialization.samplers[binding.source].linear;
		}
	}
	for (uint32_t index = 0; index < sampler_plan.bindings.size(); index++) {
		const auto& binding = sampler_plan.bindings[index];
		for (auto& candidate: samplers[index].indirect_resources) {
			candidate = sampler_plan.mapping[candidate][static_cast<uint32_t>(binding.type)];
			EXIT_IF(candidate == UINT32_MAX);
		}
	}
	for (auto& pair: sampled_pairs) {
		const auto type = static_cast<uint32_t>(ClassifySampler(images[pair.image]));
		pair.sampler = sampler_plan.mapping[pair.sampler][type];
		EXIT_IF(pair.sampler == UINT32_MAX);
		samplers[pair.sampler].depth_compare |= images[pair.image].depth_compare;
		for (const auto candidate: samplers[pair.sampler].indirect_resources)
			samplers[candidate].depth_compare |= images[pair.image].depth_compare;
	}

	auto& memory_info = program.memory_info;
	// Resolve empty scalar-table words before folding the indirect descriptors that use them.
	for (auto* block: program.blocks) {
		for (auto& inst: *block) {
			if (inst.GetOpcode() != ValueOpcode::ReadConstBuffer) continue;
			const auto& memory = memory_info[inst.Flags<MemoryFlags>().index];
			if (memory.kind == ResourceKind::ScalarBuffer &&
			    specialization.buffers[memory.resource].scalar_empty &&
			    buffers[memory.resource].indirect_root == BufferResource::NoIndirectBuffer)
				inst.ReplaceUsesWith(Value(0u));
		}
	}
	const ImageRemap image_remap(specialization);
	std::vector<bool> memory_live(memory_info.size(), false);
	for (auto* block: program.blocks) {
		for (auto it = block->begin(); it != block->end(); ++it) {
			auto& inst = *it;
			if (inst.GetOpcode() == ValueOpcode::GetImageResource) {
				inst.SetFlags(image_remap[inst.Flags<uint32_t>()]);
				continue;
			}
			if (BufferAccessOf(inst.GetOpcode()) == BufferAccess::Read) {
				const auto& memory = memory_info[inst.Flags<MemoryFlags>().index];
				// Planning-only reads have no bound buffer: memory.resource indexes nothing.
				const bool native_oob = memory.kind == ResourceKind::Buffer && !memory.planning_only &&
				    specialization.buffers[memory.resource].zero_stride_oob &&
				    buffers[memory.resource].indirect_root == BufferResource::NoIndirectBuffer;
				const bool null_indirect = memory.kind == ResourceKind::IndirectBuffer &&
				    NullBufferDescriptor(inst.Arg(0));
				if (native_oob || null_indirect) {
					// Bounds mode 0 checks offset >= stride, so zero stride
					// makes every vector read out of bounds. An all-zero V# is unbound.
					const auto count = BufferComponentCount(inst.GetOpcode());
					std::array<Value, 4> values {Value(0u), Value(0u), Value(0u), Value(0u)};
					if (native_oob && memory.formatted && !memory.typed) {
						const auto& buffer = buffers[memory.resource];
						const auto format = Format::GetFormatInfo(buffer.descriptor_format);
						const bool d16 = memory.data_bits == 16u;
						const auto components = d16 ? memory.component_count : count;
						std::array<uint32_t, 4> constants {};
						for (uint32_t component = 0; component < components; component++) {
							const auto selector = GetDstSel(buffer.descriptor_swizzle, component);
							// Reserved selector 2 reads the integer 1 like the emitter's loads.
							const bool raw_one =
							    selector == 2u && Format::GetDstSelRules().reserved_loads;
							if (format.type == Format::ComponentType::Unknown ||
							    (selector != 1u && !raw_one)) continue;
							auto one = Format::FormattedConstantBits(
							    format, raw_one ? Format::FormattedSourceKind::RawOne
							                    : Format::FormattedSourceKind::One);
							if (d16 && one == 0x3f800000u) one = 0x3c00u;
							constants[d16 ? component / 2u : component] |=
							    one << (d16 ? (component % 2u) * 16u : 0u);
						}
						for (uint32_t component = 0; component < count; component++) {
							if (constants[component] == 0u) continue;
							values[component] = Value(&*block->PrependNewInst(
							    it, ValueOpcode::SelectU32,
							    {inst.Arg(inst.NumArgs() - 1), Value(constants[component]), Value(0u)}));
						}
					}
					Value result = values[0];
					switch (inst.GetType()) {
						case Type::U8: result = Value(uint8_t {0}); break;
						case Type::U16: result = Value(uint16_t {0}); break;
						case Type::U32x2:
							result = Value(&*block->PrependNewInst(it, ValueOpcode::CompositeConstructU32x2,
							                                      {values[0], values[1]}));
							break;
						case Type::U32x3:
							result = Value(&*block->PrependNewInst(it, ValueOpcode::CompositeConstructU32x3,
							                                      {values[0], values[1], values[2]}));
							break;
						case Type::U32x4:
							result = Value(&*block->PrependNewInst(it, ValueOpcode::CompositeConstructU32x4,
							                                      {values[0], values[1], values[2], values[3]}));
							break;
						default: break;
					}
					inst.ReplaceUsesWith(result);
				}
				continue;
			}
			const auto image_opcode = ImageOpcodeInfoOf(inst.GetOpcode());
			if (image_opcode.access == ImageAccess::None) {
				continue;
			}
			const auto index = inst.Flags<MemoryFlags>().index;
			EXIT_IF(index >= memory_info.size());
			auto& memory = memory_info[index];
			EXIT_IF(memory.resource >= images.size());
			const auto& image = images[memory.resource];
			if (specialization.images[memory.resource].fmask) {
				EXIT_IF(inst.GetOpcode() != ValueOpcode::ImageRead || memory.data_bits != 32u);
				// Vulkan MSAA stores each sample directly; FMASK's four-bit fragment indices
				// therefore map each coverage sample to the same host sample.
				constexpr uint32_t indices[] = {0x76543210u, 0xfedcba98u};
				std::array<Value, 2> fragments;
				for (uint32_t component = 0; component < fragments.size(); component++) {
					const auto selected = block->PrependNewInst(
					    it, ValueOpcode::SelectU32, {inst.Arg(2), Value(indices[component]), Value(0u)});
					fragments[component] = Value(&*selected);
				}
				const auto result = block->PrependNewInst(
				    it, ValueOpcode::CompositeConstructU32x4,
				    {fragments[0], fragments[1], Value(0u), Value(0u)});
				inst.ReplaceUsesWith(Value(&*result));
				continue;
			}
			if (image_opcode.needs_sampler &&
			    memory.sampler < original_sampler_count) {
				const auto type = static_cast<uint32_t>(ClassifySampler(image));
				memory.sampler = sampler_plan.mapping[memory.sampler][type];
				EXIT_IF(memory.sampler == UINT32_MAX);
			}
			EXIT_IF(image.indirect_root == memory.resource &&
			        inst.GetOpcode() != ValueOpcode::ImageSampleRaw &&
			        inst.GetOpcode() != ValueOpcode::ImageGatherRaw &&
			        inst.GetOpcode() != ValueOpcode::ImageQueryDimensions &&
			        inst.GetOpcode() != ValueOpcode::ImageRead &&
			        inst.GetOpcode() != ValueOpcode::ImageWrite);
			memory_live[index] = true;
		}
	}
	// Only image memory entries that live image operations reach are remapped.
	for (size_t index = 0; index < memory_info.size(); index++) {
		auto& memory = memory_info[index];
		if (memory_live[index] && memory.kind == ResourceKind::Image && !memory.planning_only) {
			memory.resource = image_remap[memory.resource];
		}
	}
	for (auto& buffer: buffers) {
		if (buffer.image_alias != BufferResource::NoImageAlias) {
			buffer.image_alias = image_remap[buffer.image_alias];
		}
	}
	for (auto& pair: sampled_pairs) {
		pair.image = image_remap[pair.image];
	}
	for (auto& image: images) {
		if (image.indirect_root != ImageResource::NoIndirectImage) {
			image.indirect_root = image_remap[image.indirect_root];
		}
		for (auto& resource: image.indirect_resources) {
			resource = image_remap[resource];
		}
	}
	image_remap.Apply(images);
}

} // namespace Libs::Graphics::ShaderRecompiler::IR
