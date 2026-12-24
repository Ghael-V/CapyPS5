// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#include "common/debugFlags.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/shader/recompiler/HostFeatures.h"
#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"
#include "graphics/shader/recompiler/frontend/decode/ImageOps.h"

#include <algorithm>
#include <bit>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

uint32_t DmaskComponentIndex(uint32_t dmask, uint32_t component) {
	uint32_t index = 0;
	for (uint32_t i = 0; i < component; i++) {
		index += (dmask >> i) & 1u;
	}
	return index;
}

uint32_t DmaskComponent(uint32_t dmask, uint32_t index) {
	for (uint32_t component = 0; component < 4u; component++) {
		if (((dmask >> component) & 1u) != 0u && index-- == 0u) return component;
	}
	return 0u;
}

uint32_t ImageGatherComponent(uint32_t dmask) {
	switch (dmask) {
		case 0x2u: return 1;
		case 0x4u: return 2;
		case 0x8u: return 3;
		default: return 0;
	}
}

bool HasFlag(const IR::MemoryInfo& mem, uint32_t flag) {
	return (mem.image_sample_flags & flag) != 0u;
}

uint32_t AddressU32(ValueEmitContext& ctx, const IR::MemoryInfo& mem, const IR::Inst& address,
                    uint32_t component) {
	const auto layout = Decoder::ImageAddressComponentLayout(mem.image_sample_flags, component);
	const auto packed = layout.bit_offset / 32u;
	if (packed >= address.NumArgs()) return ConstantU32(ctx.state, 0);
	auto value = ctx.Def(address.Arg(packed));
	if (layout.bit_width == 16u) {
		if ((layout.bit_offset & 31u) != 0u) {
			value = Binary(ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), value,
			               ConstantU32(ctx.state, 16));
		}
		value = Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), value,
		               ConstantU32(ctx.state, 0xffffu));
	}
	return value;
}

uint32_t AddressF32(ValueEmitContext& ctx, const IR::MemoryInfo& mem, const IR::Inst& address,
                    uint32_t component) {
	const auto value = AddressU32(ctx, mem, address, component);
	return Decoder::ImageAddressComponentLayout(mem.image_sample_flags, component).bit_width == 16u
	           ? EmitF16BitsToF32(ctx.state, value)
	           : Unary(ctx.state, spv::OpBitcast, TypeF32(ctx.state), value);
}

ImageSampleLayout Layout(const IR::MemoryInfo& mem) {
	ImageSampleLayout layout;
	uint32_t          cursor = 0;
	const auto&       info   = ImageDimensionInfoFor(mem.image_dimension);
	if (HasFlag(mem, Decoder::ImageSampleFlagOffset)) layout.offset = cursor++;
	if (HasFlag(mem, Decoder::ImageSampleFlagBias)) layout.bias = cursor++;
	if (HasFlag(mem, Decoder::ImageSampleFlagCompare)) layout.dref = cursor++;
	if (HasFlag(mem, Decoder::ImageSampleFlagDerivative)) {
		layout.grad_x = cursor;
		cursor += info.spatial_components;
		layout.grad_y = cursor;
		cursor += info.spatial_components;
	}
	layout.coord = cursor;
	cursor += info.coordinate_components;
	if (HasFlag(mem, Decoder::ImageSampleFlagLod)) layout.lod = cursor++;
	if (HasFlag(mem, Decoder::ImageSampleFlagLodClamp)) layout.clamp = cursor++;
	return layout;
}

uint32_t ZeroF32(EmitterState& state) {
	return ConstantF32(state, 0);
}

uint32_t GatherMip(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                   const IR::Inst& address, const ImageSampleLayout& layout, uint32_t mip_count) {
	auto& state = ctx.state;
	const auto Extract = [&](uint32_t word, uint32_t first, uint32_t count) {
		return EmitBitFieldUExtract(state, word, ConstantU32(state, first),
		                           ConstantU32(state, count));
	};
	const auto LodFixed = [&](uint32_t word, uint32_t first) {
		return Binary(state, spv::OpFMul, TypeF32(state),
		              Unary(state, spv::OpConvertUToF, TypeF32(state), Extract(word, first, 12)),
		              ConstantF32Value(state, 1.0f / 256.0f));
	};
	const auto sampler_control = ctx.Arg(inst, 6);
	const auto mip_filter = Extract(sampler_control, 26, 2);
	const auto preclamp = Binary(state, spv::OpINotEqual, TypeBool(state),
	                            Extract(sampler_control, 28, 1), ConstantU32(state, 0));
	const auto zero = ZeroF32(state);
	// Point selects the nearest mip; linear gathers return the lower, primary mip only.
	const auto rounding = Select(state, TypeF32(state),
	    Binary(state, spv::OpIEqual, TypeBool(state), mip_filter, ConstantU32(state, 1)),
	    ConstantF32Value(state, 0.5f), zero);
	const auto base = Unary(state, spv::OpConvertUToF, TypeF32(state),
	                        Extract(ctx.Arg(inst, 4), 12, 4));
	const auto minimum = Binary(state, spv::OpFSub, TypeF32(state),
	                            LodFixed(ctx.Arg(inst, 3), 8), base);
	const auto last = ConstantF32Value(state, static_cast<float>(mip_count - 1u));
	auto lod = Binary(state, spv::OpFAdd, TypeF32(state),
	                  AddressF32(ctx, mem, address, layout.lod),
	                  Select(state, TypeF32(state), preclamp, rounding, zero));
	lod = EmitGlsl<GLSLstd450FClamp, IR::Type::F32>(
	    state, lod, LodFixed(ctx.Arg(inst, 5), 0), LodFixed(ctx.Arg(inst, 5), 12));
	// T# minimum LOD is in physical mip space and applies after the S# view-relative clamp.
	lod = EmitGlsl<GLSLstd450FMax, IR::Type::F32>(state, lod, minimum);
	lod = EmitGlsl<GLSLstd450FClamp, IR::Type::F32>(state, lod, zero, last);
	lod = Binary(state, spv::OpFAdd, TypeF32(state), lod,
	             Select(state, TypeF32(state), preclamp, zero, rounding));
	// The clamped value is nonnegative, so conversion performs the integer mip rounding.
	const auto mip = EmitUMin32(state, Unary(state, spv::OpConvertFToU, TypeU32(state), lod),
	                           ConstantU32(state, mip_count - 1u));
	const auto mip_none = Binary(state, spv::OpIEqual, TypeBool(state),
	                            mip_filter, ConstantU32(state, 0));
	return Select(state, TypeU32(state), mip_none, ConstantU32(state, 0), mip);
}

uint32_t CubeAxis(EmitterState& state, uint32_t value) {
	return Binary(state, spv::OpFSub, TypeF32(state), value, ConstantF32(state, 0x3f800000u));
}

uint32_t CubeLayer(EmitterState& state, uint32_t value) {
	const auto guest = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpConvertFToU, TypeU32(state), guest, value);
	const auto padding = Binary(
	    state, spv::OpShiftLeftLogical, TypeU32(state),
	    Binary(state, spv::OpShiftRightLogical, TypeU32(state), guest, ConstantU32(state, 3)),
	    ConstantU32(state, 1));
	const auto host   = Binary(state, spv::OpISub, TypeU32(state), guest, padding);
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpConvertUToF, TypeF32(state), result, host);
	return result;
}

// `row` (nonzero) is the host y of a 1D image held in a 2D image, inserted after x.
uint32_t CoordF32(ValueEmitContext& ctx, const IR::MemoryInfo& mem, const IR::Inst& address,
                  uint32_t first, uint32_t components, bool cube = false, uint32_t row = 0) {
	auto&    state = ctx.state;
	uint32_t values[4] {AddressF32(ctx, mem, address, first)};
	uint32_t count = 1;
	if (row != 0u) values[count++] = row;
	for (uint32_t index = 1; index < components; index++) {
		values[count++] = mem.image_address_components > first + index
		                      ? AddressF32(ctx, mem, address, first + index)
		                      : ZeroF32(state);
	}
	if (count == 1u) return values[0];
	if (cube) {
		values[0] = CubeAxis(state, values[0]);
		values[1] = CubeAxis(state, values[1]);
		if (count == 3u) values[2] = CubeLayer(state, values[2]);
	}
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, count), result,
	                          std::span(values).first(count));
	return result;
}

// The host row a sample (gather) of a 1D image reads: the centre (bottom edge) of row 0 of the
// bound view, in normalized coordinates; 0 for other images. The view is one texel high unless
// the 1D T# aliases a taller 2D surface (a depth target sampled as 1D), whose first row the guest
// reads. The bottom edge keeps a gather's footprint at rows 0 and 1 despite rounding.
uint32_t RowCoord(EmitterState& state, uint32_t resource, uint32_t mip, uint32_t array_index,
                  bool gather) {
	const auto dimension = state.program.info.images.at(resource).dimension;
	if (!ImageDimensionInfoFor(dimension).one_dimensional) return 0u;
	state.builder.RequireCapability(spv::CapabilityImageQuery);
	const auto size = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpImageQuerySizeLod, ImageViewSizeType(state, dimension), size,
	                          LoadImageDescriptor(state, resource, mip, array_index),
	                          ConstantU32(state, 0));
	const auto height = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), height, size, 1u);
	return Binary(state, spv::OpFDiv, TypeF32(state), ConstantF32Value(state, gather ? 1.0f : 0.5f),
	              Unary(state, spv::OpConvertUToF, TypeF32(state), height));
}

// Whether image resource `resource` is downscaled, from the specialization mask.
uint32_t ImageScaled(EmitterState& state, uint32_t resource) {
	const auto bit = Binary(state, spv::OpBitwiseAnd, TypeU32(state), ScaledImageMask(state),
	                        ConstantU32(state, resource < IR::ScaledImageResources ? 1u << resource : 0u));
	return Binary(state, spv::OpINotEqual, TypeBool(state), bit, ConstantU32(state, 0));
}

// Guest texel coordinate -> host texel of a downscaled image.
uint32_t ScaleTexelCoord(EmitterState& state, uint32_t resource, uint32_t coord) {
	if (resource >= IR::ScaledImageResources) return coord;
	const auto scaled = Unary(
	    state, spv::OpConvertFToU, TypeU32(state),
	    Binary(state, spv::OpFMul, TypeF32(state),
	           Unary(state, spv::OpConvertUToF, TypeF32(state), coord), ResolutionScale(state)));
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelect, TypeU32(state), result, ImageScaled(state, resource),
	                          scaled, coord);
	return result;
}

// Host size of a downscaled image -> the guest size the shader expects.
uint32_t UnscaleImageSize(EmitterState& state, uint32_t resource, uint32_t size) {
	if (resource >= IR::ScaledImageResources) return size;
	const auto guest_float = Binary(state, spv::OpFDiv, TypeF32(state),
	                                Unary(state, spv::OpConvertUToF, TypeF32(state), size),
	                                ResolutionScale(state));
	const auto rounded = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpExtInst, TypeF32(state), rounded, GlslStd450(state),
	                          GLSLstd450Round, guest_float);
	const auto guest  = Unary(state, spv::OpConvertFToU, TypeU32(state), rounded);
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelect, TypeU32(state), result, ImageScaled(state, resource),
	                          guest, size);
	return result;
}

uint32_t CoordU32(ValueEmitContext& ctx, const IR::MemoryInfo& mem, const IR::Inst& address,
                  ImageDimension dimension) {
	const auto& info = ImageDimensionInfoFor(dimension);
	uint32_t    values[3] {ScaleTexelCoord(ctx.state, mem.resource, AddressU32(ctx, mem, address, 0))};
	uint32_t    count = 1;
	// A 1D image's host row.
	if (info.one_dimensional) values[count++] = ConstantU32(ctx.state, 0);
	for (uint32_t index = 1; index < info.coordinate_components; index++) {
		if (mem.image_address_components <= index) {
			values[count++] = ConstantU32(ctx.state, 0);
			continue;
		}
		const auto value = AddressU32(ctx, mem, address, index);
		// Only spatial coordinates scale; array layers and volume slices do not.
		values[count++] = index < std::min(info.spatial_components, 2u)
		                      ? ScaleTexelCoord(ctx.state, mem.resource, value)
		                      : value;
	}
	if (count == 1u) return values[0];
	const auto result = ctx.state.builder.AllocateId();
	ctx.state.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(ctx.state, count),
	                              result, std::span(values).first(count));
	return result;
}

uint32_t LodU32(ValueEmitContext& ctx, const IR::MemoryInfo& mem, const IR::Inst& address,
                ImageDimension dimension) {
	const auto component = ImageDimensionInfoFor(dimension).coordinate_components;
	return mem.image_has_mip && mem.image_address_components > component
	           ? AddressU32(ctx, mem, address, component)
	           : ConstantU32(ctx.state, 0);
}

uint32_t FloatBits(ValueEmitContext& ctx, uint32_t value) {
	return Unary(ctx.state, spv::OpBitcast, TypeU32(ctx.state), value);
}

uint32_t SampledComponentBits(ValueEmitContext& ctx, uint32_t value,
                              Prospero::TextureNumericClass numeric_class) {
	if (numeric_class == Prospero::TextureNumericClass::Uint) {
		return value;
	}
	return Unary(ctx.state, spv::OpBitcast, TypeU32(ctx.state), value);
}

uint32_t SampledComponentZero(EmitterState& state, Prospero::TextureNumericClass numeric_class) {
	switch (numeric_class) {
		case Prospero::TextureNumericClass::Float: return ZeroF32(state);
		case Prospero::TextureNumericClass::Uint: return ConstantU32(state, 0);
		case Prospero::TextureNumericClass::Sint: return ConstantI32(state, 0);
		case Prospero::TextureNumericClass::Unsupported: break;
	}
	EXIT("invalid sampled image numeric class");
}

uint32_t ResultVector(ValueEmitContext& ctx, uint32_t value,
                      Prospero::TextureNumericClass numeric_class, bool dref,
                      const IR::MemoryInfo& mem, bool gather = false) {
	auto value_class = numeric_class;
	const auto conversion = ctx.state.program.info.images[mem.resource].conversion_format;
	if (conversion != Prospero::BufferFormat::kInvalid) {
		value_class = Prospero::SampledTextureNumericClass(conversion);
	}
	if (dref) {
		value_class = Prospero::TextureNumericClass::Float;
	}
	const bool integer = value_class == Prospero::TextureNumericClass::Uint ||
	                     value_class == Prospero::TextureNumericClass::Sint;
	if (mem.data_bits == 16u) {
		uint32_t   packed[4] = {ConstantU32(ctx.state, 0), ConstantU32(ctx.state, 0),
		                        ConstantU32(ctx.state, 0), ConstantU32(ctx.state, 0)};
		const auto scalar    = [&](uint32_t index) {
			if (dref) return value;
			const auto component = gather ? index : DmaskComponent(mem.dmask, index);
			const auto result    = ctx.state.builder.AllocateId();
			ctx.state.builder.AddFunction(spv::OpCompositeExtract,
			                              ImageScalarType(ctx.state, value_class), result, value,
			                              component);
			return result;
		};
		for (uint32_t word = 0; word < mem.data_dwords; word++) {
			const auto low_index  = word * 2u;
			const auto high_index = low_index + 1u;
			const auto low        = scalar(low_index);
			const auto high       = high_index < mem.component_count
			                            ? scalar(high_index)
			                            : SampledComponentZero(ctx.state, value_class);
			if (integer) {
				const auto low_bits  = SampledComponentBits(ctx, low, value_class);
				const auto high_bits = SampledComponentBits(ctx, high, value_class);
				const auto mask      = ConstantU32(ctx.state, 0xffffu);
				packed[word] =
				    Binary(ctx.state, spv::OpBitwiseOr, TypeU32(ctx.state),
				           Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), low_bits, mask),
				           Binary(ctx.state, spv::OpShiftLeftLogical, TypeU32(ctx.state),
				                  Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state),
				                         high_bits, mask),
				                  ConstantU32(ctx.state, 16u)));
			} else {
				const auto pair = ctx.state.builder.AllocateId();
				ctx.state.builder.AddFunction(spv::OpCompositeConstruct,
				                              TypeF32Vector(ctx.state, 2), pair, low, high);
				packed[word] = ctx.state.builder.AllocateId();
				ctx.state.builder.AddFunction(spv::OpExtInst, TypeU32(ctx.state), packed[word],
				                              GlslStd450(ctx.state), GLSLstd450PackHalf2x16, pair);
			}
		}
		const auto result = ctx.state.builder.AllocateId();
		ctx.state.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(ctx.state, 4),
		                              result, packed[0], packed[1], packed[2], packed[3]);
		return result;
	}
	if (!dref)
		return value_class == Prospero::TextureNumericClass::Uint
		           ? value : Unary(ctx.state, spv::OpBitcast, TypeU32Vector(ctx.state, 4), value);
	const auto result = ctx.state.builder.AllocateId();
	const auto zero = ConstantU32(ctx.state, 0);
	ctx.state.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(ctx.state, 4), result,
	                              FloatBits(ctx, value), zero, zero, zero);
	return result;
}

uint32_t QueryDimensions(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                         const IR::Inst& address, uint32_t resource, uint32_t array_index) {
	const auto  dimension = ctx.state.program.info.images.at(resource).dimension;
	const auto& info      = ImageDimensionInfoFor(dimension);
	const auto  image     = LoadImageDescriptor(ctx.state, resource, 0u, array_index);
	const auto  size      = ctx.state.builder.AllocateId();
	if (info.multisampled != 0u) {
		ctx.state.builder.AddFunction(spv::OpImageQuerySize,
		                              ImageViewSizeType(ctx.state, dimension), size, image);
	} else {
		ctx.state.builder.AddFunction(spv::OpImageQuerySizeLod,
		                              ImageViewSizeType(ctx.state, dimension), size, image,
		                              AddressU32(ctx, mem, address, 0));
	}
	const auto components = info.coordinate_components;
	uint32_t   result[4]  = {ConstantU32(ctx.state, 0), ConstantU32(ctx.state, 0),
	                         ConstantU32(ctx.state, 0), ConstantU32(ctx.state, 0)};
	if (components == 1u && !info.one_dimensional) {
		result[0] = UnscaleImageSize(ctx.state, mem.resource, size);
	} else {
		for (uint32_t index = 0; index < components; index++) {
			// Skip the host height of a 1D image.
			const auto component = info.one_dimensional && index != 0u ? index + 1u : index;
			result[index] = ctx.state.builder.AllocateId();
			ctx.state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(ctx.state),
			                              result[index], size, component);
			if (index < std::min(info.spatial_components, 2u)) {
				result[index] = UnscaleImageSize(ctx.state, mem.resource, result[index]);
			}
		}
	}
	if (info.multisampled == 0u) {
		result[3] = ctx.state.builder.AllocateId();
		ctx.state.builder.AddFunction(spv::OpImageQueryLevels, TypeU32(ctx.state), result[3],
		                              image);
	}
	const auto vector = ctx.state.builder.AllocateId();
	ctx.state.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(ctx.state, 4), vector,
	                              result[0], result[1], result[2], result[3]);
	return vector;
}

uint32_t PackedOffset(ValueEmitContext& ctx, const IR::MemoryInfo& mem, const IR::Inst& address,
                      const ImageSampleLayout& layout, ImageDimension dimension) {
	const auto& info     = ImageDimensionInfoFor(dimension);
	const auto  spatial  = info.spatial_components;
	// A 1D image's host row (component 1) takes no offset.
	const auto components = spatial + (info.one_dimensional ? 1u : 0u);
	const auto zero       = ConstantI32(ctx.state, 0);
	if (layout.offset == NoImageComponent || mem.image_address_components <= layout.offset) {
		if (components == 1u) return zero;
		const auto result = ctx.state.builder.AllocateId();
		if (components == 3u) {
			ctx.state.builder.AddFunction(spv::OpCompositeConstruct, TypeI32Vector(ctx.state, 3),
			                              result, zero, zero, zero);
		} else {
			ctx.state.builder.AddFunction(spv::OpCompositeConstruct, TypeI32Vector(ctx.state, 2),
			                              result, zero, zero);
		}
		return result;
	}
	const auto packed    = Unary(ctx.state, spv::OpBitcast, TypeI32(ctx.state),
	                             AddressU32(ctx, mem, address, layout.offset));
	uint32_t   values[3] = {zero, zero, zero};
	for (uint32_t index = 0; index < spatial; index++) {
		values[index] = ctx.state.builder.AllocateId();
		ctx.state.builder.AddFunction(spv::OpBitFieldSExtract, TypeI32(ctx.state), values[index],
		                              packed, ConstantU32(ctx.state, index * 8u),
		                              ConstantU32(ctx.state, 6));
	}
	if (components == 1u) return values[0];
	const auto result = ctx.state.builder.AllocateId();
	if (components == 3u) {
		ctx.state.builder.AddFunction(spv::OpCompositeConstruct, TypeI32Vector(ctx.state, 3),
		                              result, values[0], values[1], values[2]);
	} else {
		ctx.state.builder.AddFunction(spv::OpCompositeConstruct, TypeI32Vector(ctx.state, 2),
		                              result, values[0], values[1]);
	}
	return result;
}

uint32_t HorizontalOffsets(EmitterState& state, ImageDimension dimension) {
	const auto& info        = ImageDimensionInfoFor(dimension);
	const auto  components  = info.spatial_components + (info.one_dimensional ? 1u : 0u);
	const auto count        = ConstantU32(state, 4);
	const auto element_type = components == 1u ? TypeI32(state) : TypeI32Vector(state, 2);
	const auto array_type   = state.builder.Type(spv::OpTypeArray, element_type, count);
	uint32_t   offsets[4] {};
	for (uint32_t index = 0; index < 4u; index++) {
		const auto x = ConstantI32(state, static_cast<int32_t>(index) - 1);
		if (components == 1u) {
			offsets[index] = x;
		} else {
			offsets[index] = state.builder.Constant(
			    spv::OpConstantComposite, TypeI32Vector(state, 2), x, ConstantI32(state, 0));
		}
	}
	return state.builder.Constant(spv::OpConstantComposite, array_type, offsets[0], offsets[1],
	                              offsets[2], offsets[3]);
}

uint32_t ExtractF32(EmitterState& state, uint32_t composite, uint32_t index) {
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), result, composite, index);
	return result;
}

// Emulated compares of color images (ImageResource::emulated_compare), adapted from AnyPS5
// commit 66edf9eb97 (AnyPS5 contributors). The reference is clamped like the guest format.
uint32_t EmulatedCompareReference(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                                  const IR::Inst& address, const ImageSampleLayout& layout) {
	auto&      state     = ctx.state;
	const auto reference = layout.dref != NoImageComponent
	                           ? AddressF32(ctx, mem, address, layout.dref)
	                           : ZeroF32(state);
	switch (state.program.info.images.at(mem.resource).emulated_compare_reference) {
		case 1u:
			return EmitGlsl<GLSLstd450FClamp, IR::Type::F32>(state, reference, ZeroF32(state),
			                                                 ConstantF32Value(state, 1.0f));
		case 2u:
			return EmitGlsl<GLSLstd450FClamp, IR::Type::F32>(
			    state, reference, ConstantF32Value(state, -1.0f), ConstantF32Value(state, 1.0f));
		default: return reference;
	}
}

// `reference OP texel` with the S# DEPTH_COMPARE_FUNC (the VkCompareOp order): 1.0 on pass.
uint32_t EmulatedCompareTexel(EmitterState& state, uint32_t function, uint32_t reference,
                              uint32_t texel) {
	const auto one  = ConstantF32Value(state, 1.0f);
	const auto zero = ZeroF32(state);
	spv::Op    op   = spv::OpFOrdLessThan;
	switch (function) {
		case 1u: op = spv::OpFOrdLessThan; break;
		case 2u: op = spv::OpFOrdEqual; break;
		case 3u: op = spv::OpFOrdLessThanEqual; break;
		case 4u: op = spv::OpFOrdGreaterThan; break;
		case 5u: op = spv::OpFUnordNotEqual; break;
		case 6u: op = spv::OpFOrdGreaterThanEqual; break;
		case 7u: return one;
		default: return zero;
	}
	return Select(state, TypeF32(state), Binary(state, op, TypeBool(state), reference, texel), one,
	              zero);
}

// Compares the four texels of a component-0 gather; the order stays the gather's.
uint32_t EmulatedCompareGather(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                               const IR::Inst& address, const ImageSampleLayout& layout,
                               uint32_t gathered) {
	auto&      state     = ctx.state;
	const auto function  = state.program.info.samplers.at(mem.sampler).emulated_compare_func;
	const auto reference = EmulatedCompareReference(ctx, mem, address, layout);
	uint32_t   lanes[4] {};
	for (uint32_t lane = 0; lane < 4u; lane++) {
		lanes[lane] = EmulatedCompareTexel(state, function, reference, ExtractF32(state, gathered, lane));
	}
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 4), result, lanes[0],
	                          lanes[1], lanes[2], lanes[3]);
	return result;
}

// A bilinear compare sample (percentage-closer filtering) of a single-level 2D color image:
// gathers the 2x2 footprint, compares each texel and weights the results bilinearly.
uint32_t EmulatedCompareBilinear(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                                 const IR::Inst& address, const ImageSampleLayout& layout) {
	auto&       state     = ctx.state;
	const auto& image     = state.program.info.images.at(mem.resource);
	const auto  dimension = image.dimension;
	const auto  coord     = CoordF32(ctx, mem, address, layout.coord,
	                                 ImageDimensionInfoFor(dimension).coordinate_components, false);
	uint32_t operand_mask = 0;
	uint32_t offset       = 0;
	if (layout.offset != NoImageComponent) {
		state.builder.RequireCapability(spv::CapabilityImageGatherExtended);
		operand_mask = spv::ImageOperandsOffsetMask;
		offset       = PackedOffset(ctx, mem, address, layout, dimension);
	}
	const auto sampled = MakeSampledImage(state, mem.resource, LoadSamplerDescriptor(state, mem.sampler));
	const auto gathered = state.builder.AllocateId();
	const std::array operands {operand_mask, offset};
	state.builder.AddFunction(spv::OpImageGather, TypeF32Vector(state, 4), gathered, sampled, coord,
	                          ConstantU32(state, 0), std::span(operands).first(operand_mask != 0u ? 2u : 0u));
	const auto compared = EmulatedCompareGather(ctx, mem, address, layout, gathered);

	state.builder.RequireCapability(spv::CapabilityImageQuery);
	const auto size = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpImageQuerySizeLod, ImageViewSizeType(state, dimension), size,
	                          LoadImageDescriptor(state, mem.resource), ConstantU32(state, 0));
	const auto half   = ConstantF32Value(state, 0.5f);
	const auto weight = [&](uint32_t component) {
		const auto extent = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), extent, size, component);
		const auto texel = Binary(state, spv::OpFMul, TypeF32(state), ExtractF32(state, coord, component),
		                          Unary(state, spv::OpConvertUToF, TypeF32(state), extent));
		return EmitGlsl<GLSLstd450Fract, IR::Type::F32>(
		    state, Binary(state, spv::OpFSub, TypeF32(state), texel, half));
	};
	const auto weight_u = weight(0u);
	const auto weight_v = weight(1u);
	// Gather order: (u0, v1), (u1, v1), (u1, v0), (u0, v0).
	const auto mix = [&](uint32_t first, uint32_t second, uint32_t t) {
		return EmitGlsl<GLSLstd450FMix, IR::Type::F32>(state, first, second, t);
	};
	const auto top    = mix(ExtractF32(state, compared, 3u), ExtractF32(state, compared, 2u), weight_u);
	const auto bottom = mix(ExtractF32(state, compared, 0u), ExtractF32(state, compared, 1u), weight_u);
	return mix(top, bottom, weight_v);
}

uint32_t InverseSwizzle(uint32_t swizzle, uint32_t component) {
	for (uint32_t source = 0; source < 4u; source++) {
		if (((swizzle >> (source * 3u)) & 7u) == 4u + component) return source;
	}
	return UINT32_MAX;
}

Format::BufferFormatInfo ImageConversionFormat(const EmitterState&   state,
                                               const IR::MemoryInfo& mem) {
	const auto& image = state.program.info.images[mem.resource];
	const auto format = image.conversion_format;
	if (format == Prospero::BufferFormat::kInvalid) return {};
	const auto info = Format::GetFormatInfo(format);
	if (IR::ReadsDepthBits(image)) return info;
	const bool raw_signed = IR::RawSignedStorageFormat(image, format) != Prospero::BufferFormat::kInvalid;
	EXIT_IF((Prospero::RemapTextureFormat(format) == format && !raw_signed) || info.component_count == 0u ||
	        info.component_count > 4u);
	EXIT_IF(!raw_signed && info.type != Format::ComponentType::Uscaled &&
	        ((info.type != Format::ComponentType::Uint &&
	          info.type != Format::ComponentType::Unorm) || !info.packed_bitfield ||
	         info.byte_size != sizeof(uint32_t)));
	return info;
}

uint32_t ExtractPackedImageComponent(EmitterState& state, const Format::BufferFormatInfo& info,
                                     uint32_t packed, uint32_t type, uint32_t component) {
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpBitFieldUExtract, type, result, packed,
	                          ConstantU32(state, info.component_bit_offset[component]),
	                          ConstantU32(state, info.component_bits[component]));
	return result;
}

uint32_t ImageGatherSource(const EmitterState& state, const IR::MemoryInfo& mem) {
	const auto component = ImageGatherComponent(mem.dmask);
	const auto info      = ImageConversionFormat(state, mem);
	if (info.format == Prospero::BufferFormat::kInvalid) return component;
	if (info.packed_bitfield) return 0u;
	const auto selector =
	    (state.program.info.images[mem.resource].shader_swizzle >> (component * 3u)) & 7u;
	return selector >= 4u ? (selector - 4u) % info.component_count : 0u;
}

uint32_t UnpackImageTexel(ValueEmitContext& ctx, const IR::MemoryInfo& mem, uint32_t texel) {
	const auto info = ImageConversionFormat(ctx.state, mem);
	if (info.format == Prospero::BufferFormat::kInvalid) return texel;

	const auto numeric_class = ctx.state.program.info.images[mem.resource].numeric_class;
	const auto scalar_type   = ImageScalarType(ctx.state, numeric_class);
	const bool integer       = info.packed_bitfield || info.type == Format::ComponentType::Uint;
	uint32_t   packed        = 0;
	if (info.packed_bitfield) {
		packed = ctx.state.builder.AllocateId();
		ctx.state.builder.AddFunction(spv::OpCompositeExtract, scalar_type, packed, texel, 0u);
	}
	uint32_t components[4] {};
	for (uint32_t component = 0; component < info.component_count; component++) {
		if (info.packed_bitfield) {
			components[component] =
			    ExtractPackedImageComponent(ctx.state, info, packed, scalar_type, component);
			components[component] =
			    NormalizeFormatComponent(ctx.state, info, component, components[component]);
		} else {
			components[component] = ctx.state.builder.AllocateId();
			ctx.state.builder.AddFunction(spv::OpCompositeExtract, scalar_type,
			                              components[component], texel, component);
			// UNorm backing preserves the guest's filtering; scaling precedes swizzle constants.
			const auto unorm_max = static_cast<float>((1u << info.component_bits[component]) - 1u);
			components[component] = Binary(ctx.state, spv::OpFMul, scalar_type, components[component],
			                               ConstantF32Value(ctx.state, unorm_max));
			if (integer) {
				// Depth bits: round back to the stored UNorm code.
				components[component] =
				    Unary(ctx.state, spv::OpConvertFToU, TypeU32(ctx.state),
				          Binary(ctx.state, spv::OpFAdd, scalar_type, components[component],
				                 ConstantF32Value(ctx.state, 0.5f)));
			}
		}
	}
	for (uint32_t component = info.component_count; component < 4u; component++) {
		components[component] = components[component % info.component_count];
	}

	const auto swizzle = ctx.state.program.info.images[mem.resource].shader_swizzle;
	uint32_t   selected[4] {};
	for (uint32_t component = 0; component < 4u; component++) {
		const auto selector = (swizzle >> (component * 3u)) & 7u;
		if (selector == 1u) {
			selected[component] = integer
			    ? ConstantU32(ctx.state, Format::FormattedConstantBits(info, Format::FormattedSourceKind::One))
			    : ConstantF32Value(ctx.state, 1.0f);
		} else if (selector >= 4u) {
			selected[component] = components[selector - 4u];
		} else {
			selected[component] = integer ? ConstantU32(ctx.state, 0u) : ZeroF32(ctx.state);
		}
	}
	const auto result = ctx.state.builder.AllocateId();
	ctx.state.builder.AddFunction(spv::OpCompositeConstruct,
	                              integer ? TypeU32Vector(ctx.state, 4) : TypeF32Vector(ctx.state, 4),
	                              result, selected[0], selected[1], selected[2], selected[3]);
	return info.type == Format::ComponentType::Unorm
	           ? Unary(ctx.state, spv::OpBitcast, TypeF32Vector(ctx.state, 4), result) : result;
}

uint32_t UnpackImageGather(ValueEmitContext& ctx, const IR::MemoryInfo& mem, uint32_t gathered) {
	const auto info = ImageConversionFormat(ctx.state, mem);
	if (info.format == Prospero::BufferFormat::kInvalid) return gathered;

	const auto component = ImageGatherComponent(mem.dmask);
	const auto selector =
	    (ctx.state.program.info.images[mem.resource].shader_swizzle >> (component * 3u)) & 7u;
	const auto numeric_class = ctx.state.program.info.images[mem.resource].numeric_class;
	const auto vector_type   = ImageVectorType(ctx.state, numeric_class, 4);
	if (selector < 4u) {
		uint32_t value;
		switch (info.type) {
			case Format::ComponentType::Uscaled:
				value = ConstantF32Value(ctx.state, selector == 1u ? 1.0f : 0.0f);
				break;
			default: value = ConstantU32(ctx.state, selector == 1u ? 1u : 0u); break;
		}
		return ctx.state.builder.Constant(spv::OpConstantComposite, vector_type, value, value,
		                                  value, value);
	}
	if (!info.packed_bitfield) {
		const auto scale  = ConstantF32Value(ctx.state, 255.0f);
		const auto scales = ctx.state.builder.Constant(spv::OpConstantComposite, vector_type,
		                                                scale, scale, scale, scale);
		return Binary(ctx.state, spv::OpFMul, vector_type, gathered, scales);
	}

	return ExtractPackedImageComponent(ctx.state, info, gathered, TypeU32Vector(ctx.state, 4),
	                                   (selector - 4u) % info.component_count);
}

uint32_t SamplePackedUnormLz(ValueEmitContext& ctx, const IR::MemoryInfo& mem, uint32_t coord) {
	auto& state = ctx.state;
	const auto& image = state.program.info.images[mem.resource];
	const auto info = ImageConversionFormat(state, mem);
	const auto sampled = MakeSampledImage(state, mem.resource,
	                                     LoadSamplerDescriptor(state, mem.sampler));
	const auto gathered = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpImageGather, TypeU32Vector(state, 4), gathered, sampled,
	                          coord, ConstantU32(state, 0u));
	state.builder.RequireCapability(spv::CapabilityImageQuery);
	const auto size = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpImageQuerySizeLod, TypeU32Vector(state, 2), size,
	                          LoadImageDescriptor(state, mem.resource), ConstantU32(state, 0u));
	const auto size_f32 = Unary(state, spv::OpConvertUToF, TypeF32Vector(state, 2), size);
	const auto half = ConstantF32Value(state, 0.5f);
	const auto halves = state.builder.Constant(spv::OpConstantComposite,
	                                           TypeF32Vector(state, 2), half, half);
	const auto fractions = state.builder.AllocateId();
	state.builder.AddFunction(
	    spv::OpExtInst, TypeF32Vector(state, 2), fractions, GlslStd450(state), GLSLstd450Fract,
	    Binary(state, spv::OpFSub, TypeF32Vector(state, 2),
	           Binary(state, spv::OpFMul, TypeF32Vector(state, 2), coord, size_f32), halves));
	uint32_t fraction[2];
	uint32_t complement[2];
	for (uint32_t axis = 0; axis < 2u; axis++) {
		fraction[axis] = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), fraction[axis],
		                          fractions, axis);
		complement[axis] = Binary(state, spv::OpFSub, TypeF32(state),
		                          ConstantF32Value(state, 1.0f), fraction[axis]);
	}
	// Gather order is (x0, y1), (x1, y1), (x1, y0), (x0, y0).
	const auto weights = state.builder.AllocateId();
	state.builder.AddFunction(
	    spv::OpCompositeConstruct, TypeF32Vector(state, 4), weights,
	    Binary(state, spv::OpFMul, TypeF32(state), complement[0], fraction[1]),
	    Binary(state, spv::OpFMul, TypeF32(state), fraction[0], fraction[1]),
	    Binary(state, spv::OpFMul, TypeF32(state), fraction[0], complement[1]),
	    Binary(state, spv::OpFMul, TypeF32(state), complement[0], complement[1]));
	uint32_t decoded[4] {};
	uint32_t selected[4] {ZeroF32(state), ZeroF32(state), ZeroF32(state), ZeroF32(state)};
	for (uint32_t component = 0; component < 4u; component++) {
		if ((mem.dmask & (1u << component)) == 0u) continue;
		const auto selector = (image.shader_swizzle >> (component * 3u)) & 7u;
		if (selector == 1u) {
			selected[component] = ConstantF32Value(state, 1.0f);
		} else if (selector >= 4u) {
			const auto physical = (selector - 4u) % info.component_count;
			if (decoded[physical] == 0u) {
				const auto texels = Unary(
				    state, spv::OpConvertUToF, TypeF32Vector(state, 4),
				    ExtractPackedImageComponent(state, info, gathered,
				                                TypeU32Vector(state, 4), physical));
				decoded[physical] = Binary(
				    state, spv::OpFMul, TypeF32(state),
				    Binary(state, spv::OpDot, TypeF32(state), texels, weights),
				    ConstantF32Value(state, 1.0f / ((1u << info.component_bits[physical]) - 1u)));
			}
			selected[component] = decoded[physical];
		}
	}
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 4), result,
	                          selected[0], selected[1], selected[2], selected[3]);
	return result;
}

uint32_t EmitOneDimensionalGatherLz(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                                    uint32_t coord, Prospero::TextureNumericClass numeric_class) {
	auto& state = ctx.state;
	state.builder.RequireCapability(spv::CapabilityImageQuery);
	const auto image = LoadImageDescriptor(state, mem.resource);
	const auto width = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpImageQuerySizeLod, TypeU32(state), width, image,
	                          ConstantU32(state, 0));
	const auto width_f32 = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpConvertUToF, TypeF32(state), width_f32, width);
	const auto left = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpExtInst, TypeF32(state), left, GlslStd450(state),
	                          GLSLstd450Floor,
	                          Binary(state, spv::OpFSub, TypeF32(state),
	                                 Binary(state, spv::OpFMul, TypeF32(state), coord, width_f32),
	                                 ConstantF32(state, 0x3f000000u)));

	const auto sampled = MakeSampledImage(state, mem.resource,
	                                     LoadSamplerDescriptor(state, mem.sampler));
	const auto vector_type = ImageVectorType(state, numeric_class, 4);
	const auto scalar_type = ImageScalarType(state, numeric_class);
	const auto component = ImageGatherSource(state, mem);
	uint32_t values[2] {};
	for (uint32_t index = 0; index < 2u; index++) {
		const auto sample_coord =
		    Binary(state, spv::OpFDiv, TypeF32(state),
		           Binary(state, spv::OpFAdd, TypeF32(state), left,
		                  ConstantF32(state, index == 0u ? 0x3f000000u : 0x3fc00000u)),
		           width_f32);
		const auto texel = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpImageSampleExplicitLod, vector_type, texel, sampled,
		                          sample_coord, spv::ImageOperandsLodMask, ZeroF32(state));
		values[index] = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, scalar_type, values[index], texel,
		                          component);
	}
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, vector_type, result, values[0], values[1],
	                          values[1], values[0]);
	return result;
}

uint32_t StoreTexel(ValueEmitContext& ctx, const IR::MemoryInfo& mem, uint32_t data, bool integer) {
	const auto swizzle = ctx.state.program.info.images[mem.resource].shader_swizzle;
	const auto info = ImageConversionFormat(ctx.state, mem);
	const bool converted = info.format != Prospero::BufferFormat::kInvalid;
	const bool packed = info.packed_bitfield;
	EXIT_IF(converted && info.type != Format::ComponentType::Sint &&
	        (!packed || (info.type != Format::ComponentType::Uint &&
	                     info.type != Format::ComponentType::Unorm)));
	const auto zero = ConstantU32(ctx.state, 0);
	uint32_t values[4] {zero, zero, zero, zero};
	auto packed_value = zero;
	const auto dmask = mem.dmask != 0u ? mem.dmask : 1u;
	for (uint32_t component = 0; component < (converted ? info.component_count : 4u); component++) {
		const auto source = InverseSwizzle(swizzle, component);
		const bool selected = source < 4u && ((dmask >> source) & 1u) != 0u;
		uint32_t raw = zero;
		if (selected) {
			const auto packed_index = DmaskComponentIndex(dmask, source);
			raw                     = ctx.state.builder.AllocateId();
			ctx.state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(ctx.state), raw, data,
			                              mem.data_bits == 16u ? packed_index / 2u : packed_index);
			if (mem.data_bits == 16u) {
				if ((packed_index & 1u) != 0u) {
					raw = Binary(ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), raw,
					             ConstantU32(ctx.state, 16u));
				}
				if (!packed) {
					raw = Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), raw,
					             ConstantU32(ctx.state, 0xffffu));
				}
			}
		}
		if (converted) {
			if (!selected) continue;
			auto value = EncodeFormattedStoreComponent(ctx.state, info, component, raw, mem.data_bits);
			if (!packed) {
				values[component] = value;
				continue;
			}
			if (info.type == Format::ComponentType::Uint) {
				value = EmitUMin32(ctx.state, value,
				                  ConstantU32(ctx.state, (1u << info.component_bits[component]) - 1u));
			}
			if (info.component_bit_offset[component] != 0u) {
				value = Binary(ctx.state, spv::OpShiftLeftLogical, TypeU32(ctx.state), value,
				               ConstantU32(ctx.state, info.component_bit_offset[component]));
			}
			packed_value = packed_value == zero ? value
			    : Binary(ctx.state, spv::OpBitwiseOr, TypeU32(ctx.state), packed_value, value);
			continue;
		}
		values[component] = integer ? raw
		                    : mem.data_bits == 16u
		                        ? EmitF16BitsToF32(ctx.state, raw)
		                        : Unary(ctx.state, spv::OpBitcast, TypeF32(ctx.state), raw);
	}
	if (packed) values[0] = packed_value;
	const auto texel = ctx.state.builder.AllocateId();
	ctx.state.builder.AddFunction(spv::OpCompositeConstruct,
	                              integer ? TypeU32Vector(ctx.state, 4)
	                                      : TypeF32Vector(ctx.state, 4),
	                              texel, values[0], values[1], values[2], values[3]);
	return texel;
}

bool SameConversion(const IR::ImageResource& lhs, const IR::ImageResource& rhs) {
	return lhs.conversion_format == rhs.conversion_format &&
	       (lhs.conversion_format == Prospero::BufferFormat::kInvalid ||
	        lhs.shader_swizzle == rhs.shader_swizzle);
}

template <typename Emit>
auto EmitImageAccess(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t result_type,
                     const Emit& emit) {
	auto& state = ctx.state;
	const auto& mem = ctx.Memory(inst);
	const auto& image = state.program.info.images.at(mem.resource);
	if (image.indirect_root != mem.resource) return emit(mem.resource, 0u);
	const auto* handle = inst.Arg(0).ResolveInstruction();
	const auto* source = image.source < state.program.descriptor_sources.size()
	                         ? &state.program.descriptor_sources[image.source]
	                         : nullptr;
	if (handle == nullptr || source == nullptr || !source->indirect_descriptor.has_value() ||
	    handle->NumArgs() == 0u) {
		ctx.Fail(inst, "has invalid indirect image key provenance");
	}
	const auto key = ctx.Def(handle->Arg(0));
	if (state.flattened_srt_variable == 0 ||
	    image.indirect_resources.size() < 2u) {
		ctx.Fail(inst, "has no indirect image runtime mapping");
	}
	const auto selected = EmitIndirectResourceIndex(
	    state, key, image.indirect_mapping_offset, image.indirect_search_iterations, 0u);
	struct ImageRun {
		uint32_t first;
		uint32_t count;
		uint32_t resource;
		uint32_t slot_bias;
	};
	std::vector<ImageRun> runs;
	for (uint32_t ordinal = 0; ordinal < image.indirect_resources.size(); ++ordinal) {
		const auto resource = image.indirect_resources[ordinal];
		const auto& candidate = state.program.info.images[resource];
		const auto kind = *IR::DescriptorBindingForImage(candidate);
		if (!runs.empty()) {
			auto& run = runs.back();
			const auto& first = state.program.info.images[run.resource];
			const auto next_slot = run.slot_bias + ordinal;
			if (candidate.dimension == first.dimension && candidate.cube == first.cube &&
			    SameConversion(candidate, first) &&
			    IR::DescriptorBindingForImage(first) == kind &&
			    (inst.GetOpcode() != IR::ValueOpcode::ImageWrite ||
			     candidate.shader_swizzle == first.shader_swizzle) &&
			    candidate.mip_count == 1u && first.mip_count == 1u &&
			    (ordinal == 1u || candidate.descriptor_index == next_slot)) {
				// Native roots precede appended children; only the root may have a slot gap.
				if (ordinal == 1u)
					run.slot_bias = candidate.descriptor_index - ordinal;
				++run.count;
				continue;
			}
		}
		runs.push_back({ordinal, 1u, resource,
		                candidate.descriptor_index - ordinal});
	}
	const auto EmitRun = [&](uint32_t index) {
		const auto& run = runs[index];
		if (run.count == 1u) return emit(run.resource, 0u);
		auto slot = Binary(state, spv::OpIAdd, TypeU32(state), selected,
		                   ConstantU32(state, run.slot_bias));
		if (run.first == 0u) {
			const auto root_slot = image.descriptor_index;
			if (root_slot != run.slot_bias) {
				const auto is_root = Binary(state, spv::OpIEqual, TypeBool(state), selected,
				                            ConstantU32(state, 0u));
				const auto root_or_child = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpSelect, TypeU32(state), root_or_child,
				                          is_root, ConstantU32(state, root_slot), slot);
				slot = root_or_child;
			}
		}
		return emit(run.resource, slot);
	};
	auto run_index = ConstantU32(state, 0u);
	for (uint32_t index = 1; index < runs.size(); ++index) {
		const auto at_or_after = Binary(state, spv::OpUGreaterThanEqual, TypeBool(state),
		                               selected, ConstantU32(state, runs[index].first));
		const auto next = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpSelect, TypeU32(state), next, at_or_after,
		                          ConstantU32(state, index), run_index);
		run_index = next;
	}
	return runs.size() == 1u
	           ? EmitRun(0u)
	           : EmitIndexSwitch(state, run_index, static_cast<uint32_t>(runs.size()),
	                             result_type, EmitRun);
}

// A PS4 UBNORM image read through its UNORM view (ImageResource::gfx7_ubnorm): remap the four
// float components to [-1, 1]. Adapted from shadPS4 (ApplyUnormToUbnorm, the UnormToUbnormNz
// read conversion), Copyright shadPS4 Emulator Project, GPL-2.0-or-later.
uint32_t ApplyGfx7Ubnorm(EmitterState& state, uint32_t value, uint8_t remap) {
	float scale = 2.0f;
	float bias  = -1.0f;
	if (remap == 1u || remap == 2u) {
		// (x * max - half) / (half - 1) with half = max / 2 + 1.
		const float max  = remap == 1u ? 255.0f : 65535.0f;
		const float half = remap == 1u ? 128.0f : 32768.0f;
		scale            = max / (half - 1.0f);
		bias             = -half / (half - 1.0f);
	}
	const auto vector_type = TypeF32Vector(state, 4);
	const auto splat       = [&](float constant) {
		const auto component = ConstantF32Value(state, constant);
		return state.builder.Constant(spv::OpConstantComposite, vector_type, component, component,
		                              component, component);
	};
	const auto scaled  = Binary(state, spv::OpFMul, vector_type, value, splat(scale));
	const auto biased  = Binary(state, spv::OpFAdd, vector_type, scaled, splat(bias));
	const auto clamped = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpExtInst, vector_type, clamped, GlslStd450(state),
	                          GLSLstd450FMax, biased, splat(-1.0f));
	return clamped;
}

template <typename Emit>
uint32_t EmitImageResult(ValueEmitContext& ctx, const IR::Inst& inst, const Emit& emit) {
	auto& state = ctx.state;
	const auto& mem = ctx.Memory(inst);
	const auto& image = state.program.info.images[mem.resource];
	const bool gather = inst.GetOpcode() == IR::ValueOpcode::ImageGatherRaw;
	const bool dref = HasFlag(mem, Decoder::ImageSampleFlagCompare);
	const bool scalar = dref && !gather;
	// Candidates with a different UBNORM remap or format conversion than the root are converted
	// one by one too.
	const bool mixed = std::ranges::any_of(image.indirect_resources, [&](uint32_t resource) {
		const auto& candidate = state.program.info.images[resource];
		return candidate.numeric_class != image.numeric_class ||
		       candidate.gfx7_ubnorm != image.gfx7_ubnorm || !SameConversion(candidate, image);
	});
	const auto native_type = [&](uint32_t resource) {
		return scalar ? TypeF32(state) : ImageVectorType(
		    state, dref ? Prospero::TextureNumericClass::Float
		                : state.program.info.images[resource].numeric_class, 4);
	};
	const auto result_bits = [&](uint32_t resource, uint32_t value) {
		auto candidate_mem = mem;
		candidate_mem.resource = resource;
		if (!scalar) {
			value = gather ? UnpackImageGather(ctx, candidate_mem, value)
			               : UnpackImageTexel(ctx, candidate_mem, value);
			const auto& candidate = state.program.info.images[resource];
			if (!dref && candidate.gfx7_ubnorm != 0u &&
			    candidate.numeric_class == Prospero::TextureNumericClass::Float) {
				value = ApplyGfx7Ubnorm(state, value, candidate.gfx7_ubnorm);
			}
		}
		return ResultVector(ctx, value,
		                    dref ? Prospero::TextureNumericClass::Float
		                         : state.program.info.images[resource].numeric_class,
		                    scalar, candidate_mem, gather);
	};
	// RDNA returns register bits. Convert per typed run only when the join mixes
	// numeric classes; homogeneous accesses keep their single conversion after it.
	const auto value = EmitImageAccess(
	    ctx, inst, mixed ? TypeU32Vector(state, 4) : native_type(mem.resource),
	    [&](uint32_t resource, uint32_t array_index) {
		    const auto native = emit(resource, array_index, native_type(resource));
		    return mixed ? result_bits(resource, native) : native;
	    });
	return mixed ? value : result_bits(mem.resource, value);
}

struct ImageSampler {
	uint32_t id      = 0;
	bool     dynamic = false;
	// Whether coordinates are texels, by the instruction or the sampler, and the bool that says so
	// where a table's samplers differ.
	bool     texel_coords     = false;
	uint32_t texel_coords_for = 0;
	// What the sampler does to a level, as floats, for texel coordinates.
	uint32_t lod_bias = 0;
	uint32_t min_lod  = 0;
	uint32_t max_lod  = 0;
};

// `coord` in texels of the level of the view that the sampler takes for `lod` (a float; zero for
// the first level, whatever the sampler), in 0 to 1. Coordinates that are not in texels stay.
uint32_t NormalizeCoord(EmitterState& state, uint32_t coord, uint32_t resource,
                        uint32_t mip, uint32_t array_index, uint32_t lod, const ImageSampler& sampler) {
	state.builder.RequireCapability(spv::CapabilityImageQuery);
	const auto  dimension = state.program.info.images[resource].dimension;
	const auto& info      = ImageDimensionInfoFor(dimension);
	const auto  image     = LoadImageDescriptor(state, resource, mip, array_index);
	const auto  i32   = TypeI32(state);
	auto        level = ConstantI32(state, 0);
	const auto  zero  = ZeroF32(state);
	if (lod != 0u && (lod != zero || sampler.lod_bias != zero || sampler.min_lod != zero)) {
		const auto taken = EmitGlsl<GLSLstd450FClamp, IR::Type::F32>(
		    state,
		    sampler.lod_bias == zero
		        ? lod
		        : Binary(state, spv::OpFAdd, TypeF32(state), lod, sampler.lod_bias),
		    sampler.min_lod, sampler.max_lod);
		const auto levels = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpImageQueryLevels, i32, levels, image);
		const auto nearest =
		    Unary(state, spv::OpConvertFToS, i32,
		          Binary(state, spv::OpFAdd, TypeF32(state), taken, ConstantF32Value(state, 0.5f)));
		const auto last = Binary(state, spv::OpISub, i32, levels, ConstantI32(state, 1));
		level           = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpExtInst, i32, level, GlslStd450(state), GLSLstd450SClamp,
		                          nearest, ConstantI32(state, 0), last);
	}
	const auto size = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpImageQuerySizeLod, ImageViewSizeType(state, dimension), size,
	                          image, level);
	const uint32_t          count = info.coordinate_components + (info.one_dimensional ? 1u : 0u);
	std::array<uint32_t, 3> values {};
	for (uint32_t index = 0; index < count; index++) {
		values[index] = coord;
		if (count != 1u) {
			values[index] = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), values[index], coord,
			                          index);
		}
		// Neither a 1D image's host row nor a layer.
		if (index >= info.spatial_components) continue;
		auto extent = size;
		if (count != 1u) {
			extent = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), extent, size, index);
		}
		// Texels of a downscaled image count as in the guest's size.
		if (index < 2u) extent = UnscaleImageSize(state, resource, extent);
		auto divisor = Unary(state, spv::OpConvertUToF, TypeF32(state), extent);
		if (sampler.texel_coords_for != 0u) {
			divisor = Select(state, TypeF32(state), sampler.texel_coords_for, divisor,
			                 ConstantF32Value(state, 1.0f));
		}
		values[index] = Binary(state, spv::OpFDiv, TypeF32(state), values[index], divisor);
	}
	if (count == 1u) return values[0];
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, count), result,
	                          std::span(values).first(count));
	return result;
}


// The constant that `of` gives the sampler a table's ordinal selects.
template <typename Of>
uint32_t SelectForSampler(EmitterState& state, uint32_t ordinal,
                          const std::vector<uint32_t>& candidates, uint32_t type, const Of& of) {
	const auto count = static_cast<uint32_t>(candidates.size());
	auto       held = of(state.program.info.samplers[candidates[0]]), result = held;
	for (uint32_t item = 1; item <= count; ++item) {
		// Ordinals outside the table select candidates[0].
		const auto next = of(state.program.info.samplers[candidates[item % count]]);
		if (next == held) continue;
		held   = next;
		result = Select(state, type,
		                Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), ordinal,
		                       ConstantU32(state, item)),
		                held, result);
	}
	return result;
}


std::array<ImageSampler, 2> LoadImageSamplers(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	const auto& mem = ctx.Memory(inst);
	const auto& samplers = state.program.info.samplers;
	const auto& root = samplers.at(mem.sampler);
	std::array<ImageSampler, 2> result {};
	const auto load = [&](const IR::ImageResource& image) {
		const bool integer = image.numeric_class != Prospero::TextureNumericClass::Float;
		auto& sampler = result[integer];
		if (sampler.id != 0u) return;
		uint32_t index = mem.sampler;
		if (root.integer_border != integer) {
			const auto found = std::ranges::find_if(samplers, [&](const auto& candidate) {
				return candidate.snapshot_index == root.snapshot_index &&
				       candidate.integer_border == integer;
			});
			if (found == samplers.end()) ctx.Fail(inst, "has no typed sampler variant");
			index = static_cast<uint32_t>(found - samplers.begin());
		}
		uint32_t    array_index = 0;
		uint32_t    ordinal     = 0;
		const auto& candidates  = samplers[index].indirect_resources;
		if (!candidates.empty()) {
			const auto* handle = inst.Arg(1).ResolveInstruction();
			if (handle == nullptr || handle->GetOpcode() != IR::ValueOpcode::GetSamplerResource)
				ctx.Fail(inst, "has invalid finite sampler key provenance");
			auto selected = ctx.Def(handle->Arg(0));
			if (samplers[index].indirect_root != IR::SamplerResource::NoIndirectSampler)
				selected = EmitIndirectResourceIndex(state, selected,
				    samplers[index].indirect_mapping_offset,
				    samplers[index].indirect_search_iterations, 0u);
			array_index = EmitIndexSwitch(
			    state, selected, static_cast<uint32_t>(candidates.size()),
			    TypeU32(state), [&](uint32_t item) { return ConstantU32(state, candidates[item]); });
			ordinal = selected;
		}
		const std::vector<uint32_t> own {index};
		const auto&                 taken    = candidates.empty() ? own : candidates;
		const auto                  selected = [&](uint32_t type, auto&& of) {
			return SelectForSampler(state, ordinal, taken, type, of);
		};
		if (HasFlag(mem, Decoder::ImageSampleFlagUnnormalized)) {
			sampler.texel_coords = true;
		} else if (std::ranges::any_of(
		               taken, [&](uint32_t item) { return samplers[item].unnormalized; })) {
			sampler.texel_coords = true;
			const auto texels    = selected(TypeBool(state), [&](const auto& candidate) {
				return ConstantBool(state, candidate.unnormalized);
			});
			if (texels != ConstantBool(state, true)) sampler.texel_coords_for = texels;
		}
		if (sampler.texel_coords) {
			const auto fixed = [&](int32_t bits) {
				return ConstantF32Value(state, static_cast<float>(bits) / 256.0f);
			};
			sampler.lod_bias = selected(TypeF32(state), [&](const auto& candidate) {
				return fixed((static_cast<int32_t>(candidate.texel_lod_bias) ^ 0x2000) - 0x2000);
			});
			sampler.min_lod  = selected(TypeF32(state), [&](const auto& candidate) {
				return fixed(static_cast<int32_t>(candidate.texel_lods & 0xfffu));
			});
			sampler.max_lod  = selected(TypeF32(state), [&](const auto& candidate) {
				return fixed(static_cast<int32_t>(candidate.texel_lods >> 12u));
			});
		}
		sampler.id      = LoadSamplerDescriptor(state, index, array_index);
		sampler.dynamic = array_index != 0u;
	};
	const auto& image = state.program.info.images[mem.resource];
	load(image);
	for (const auto candidate: image.indirect_resources) load(state.program.info.images[candidate]);
	return result;
}

} // namespace

void EmitImage(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto op         = inst.GetOpcode();
	const auto image_info = IR::ImageOpcodeInfoOf(op);
	auto&       state     = ctx.state;
	const auto& memory    = ctx.Memory(inst);
	// gfx7 MIMG decodes as 2D because the T# sets the dimension. Lay its address out by the image's
	// real dimension; the translator carries the extra address VGPRs (MakeImageAddress).
	IR::MemoryInfo gfx7_memory;
	static Common::DebugFlags::CachedValue gfx7_mimg_dim("debug.capy.gfx7_mimg_dim", 1);
	const bool     gfx7_layout = gfx7_mimg_dim.Get() != 0 &&
	                         Decoder::GetGuestIsa() == Decoder::GuestIsa::Gfx7 &&
	                         memory.resource < state.program.info.images.size();
	if (gfx7_layout) {
		gfx7_memory                          = memory;
		gfx7_memory.image_dimension          = state.program.info.images[memory.resource].dimension;
		gfx7_memory.image_address_components = 13u;
	}
	const auto& mem       = gfx7_layout ? gfx7_memory : memory;
	const auto  image_arg = inst.Arg(0);
	ctx.ResourceIndex(image_arg, IR::ValueOpcode::GetImageResource);
	const auto& image   = state.program.info.images.at(mem.resource);
	const auto* address = ctx.ImageAddress(inst.Arg(image_info.needs_sampler ? 2 : 1));
	if (op == IR::ValueOpcode::ImageQueryDimensions) {
		state.builder.RequireCapability(spv::CapabilityImageQuery);
		ctx.Define(inst, EmitImageAccess(ctx, inst, TypeU32Vector(state, 4),
		    [&](uint32_t resource, uint32_t array_index) {
			    return QueryDimensions(ctx, mem, *address, resource, array_index);
		    }));
		return;
	}
	if (image_info.needs_sampler &&
	    image.conversion_format == Prospero::BufferFormat::k11_11_10UNorm) {
		if (op != IR::ValueOpcode::ImageSampleRaw ||
		    image.dimension != ImageDimension::Dim2D ||
		    mem.image_dimension != ImageDimension::Dim2D || mem.data_bits != 32u ||
		    mem.image_sample_flags != Decoder::ImageSampleFlagLevelZero ||
		    image.indirect_root != IR::ImageResource::NoIndirectImage ||
		    !state.program.info.samplers.at(mem.sampler).indirect_resources.empty()) {
			ctx.Fail(inst, "packed UNorm sampling requires a direct 2D sample_lz");
			return;
		}
		const auto coord = CoordF32(ctx, mem, *address, Layout(mem).coord, 2u);
		ctx.Define(inst, ResultVector(ctx, SamplePackedUnormLz(ctx, mem, coord),
		                              Prospero::TextureNumericClass::Float, false, mem));
		return;
	}
	if (op == IR::ValueOpcode::ImageQueryLod) {
		state.builder.RequireCapability(spv::CapabilityImageQuery);
		const auto dimension = image.dimension;
		const auto sampled = MakeSampledImage(state, mem.resource,
		                                     LoadSamplerDescriptor(state, mem.sampler));
		const auto lod       = state.builder.AllocateId();
		// Only the derivatives matter: a constant host row adds none.
		const auto& dimension_info = ImageDimensionInfoFor(dimension);
		state.builder.AddFunction(
		    spv::OpImageQueryLod, TypeF32Vector(state, 2), lod, sampled,
		    CoordF32(ctx, mem, *address, 0, dimension_info.spatial_components, image.cube,
		             dimension_info.one_dimensional ? ZeroF32(state) : 0u));
		uint32_t values[4] = {ConstantU32(state, 0), ConstantU32(state, 0), ConstantU32(state, 0),
		                      ConstantU32(state, 0)};
		for (uint32_t index = 0; index < 2u; index++) {
			const auto component = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), component, lod,
			                          index);
			values[index] = FloatBits(ctx, component);
		}
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(state, 4), result,
		                          values[0], values[1], values[2], values[3]);
		ctx.Define(inst, result);
		return;
	}
	if (op == IR::ValueOpcode::ImageRead) {
		const auto condition = ctx.Arg(inst, 2);
		ctx.Define(
		    inst,
		    EmitValueOrDefaultIfCondition(
		        state, condition, TypeU32Vector(state, 4), ConstantU32CompositeZero(state, 4),
		        [&]() {
			        return EmitImageResult(
			            ctx, inst, [&](uint32_t resource, uint32_t array_index, uint32_t result_type) {
				        const auto& candidate = state.program.info.images[resource];
				        const auto dimension = candidate.dimension;
				        const auto& dimension_info = ImageDimensionInfoFor(dimension);
				        const auto descriptor = LoadImageDescriptor(state, resource, 0u, array_index);
				        const auto fetched = state.builder.AllocateId();
				        const auto coord = CoordU32(ctx, mem, *address, dimension);
				        if (dimension_info.multisampled != 0u) {
					        state.builder.AddFunction(
					            spv::OpImageFetch, result_type, fetched,
					            descriptor, coord, spv::ImageOperandsSampleMask,
					            AddressU32(ctx, mem, *address, dimension_info.coordinate_components));
				        } else {
					        state.builder.AddFunction(
					            spv::OpImageFetch, result_type, fetched,
					            descriptor, coord, spv::ImageOperandsLodMask,
					            LodU32(ctx, mem, *address, mem.image_dimension));
				        }
				        return fetched;
			            });
		        }));
		return;
	}
	if (op == IR::ValueOpcode::ImageWrite) {
		EmitIfCondition(state, ctx.Arg(inst, 3), [&]() {
			EmitImageAccess(ctx, inst, 0u, [&](uint32_t resource, uint32_t array_index) {
				const auto& candidate = state.program.info.images[resource];
				auto selected = mem;
				selected.resource = resource;
				const auto mip_lod = candidate.mip_mode == IR::ImageMipMode::Dynamic
				    ? LodU32(ctx, mem, *address, mem.image_dimension) : 0u;
				const auto coord = CoordU32(ctx, mem, *address, candidate.dimension);
				auto texel = StoreTexel(ctx, selected, ctx.Arg(inst, 2),
				    candidate.numeric_class == Prospero::TextureNumericClass::Uint);
				// `debug.capy.store_nan_zero 1` (before shaders compile): float image stores write 0
				// for NaN and infinite components, to find the shader that starts a NaN spreading
				// through blur and mip chains (debug.capy.export_nan_zero does pixel exports).
				static Common::DebugFlags::CachedValue store_nan_zero("debug.capy.store_nan_zero", 0);
				if (store_nan_zero.Get() != 0 &&
				    candidate.numeric_class == Prospero::TextureNumericClass::Float) {
					const auto vector_type = ImageVectorType(state, candidate.numeric_class, 4);
					const auto bool4       = TypeBoolVector(state, 4);
					const auto nan         = state.builder.AllocateId();
					const auto inf         = state.builder.AllocateId();
					const auto bad         = state.builder.AllocateId();
					const auto zero        = state.builder.AllocateId();
					const auto clean       = state.builder.AllocateId();
					const auto z           = ConstantF32Value(state, 0.0f);
					state.builder.AddFunction(spv::OpIsNan, bool4, nan, texel);
					state.builder.AddFunction(spv::OpIsInf, bool4, inf, texel);
					state.builder.AddFunction(spv::OpLogicalOr, bool4, bad, nan, inf);
					state.builder.AddFunction(spv::OpCompositeConstruct, vector_type, zero, z, z, z, z);
					state.builder.AddFunction(spv::OpSelect, vector_type, clean, bad, zero, texel);
					texel = clean;
				}
				EmitStorageImageWrite(state, resource, mip_lod, coord, texel, array_index);
			});
		});
		return;
	}
	if (op == IR::ValueOpcode::ImageSampleRaw || op == IR::ValueOpcode::ImageGatherRaw) {
		const auto  dimension      = image.dimension;
		const auto& dimension_info = ImageDimensionInfoFor(dimension);
		const auto  layout         = Layout(mem);
		const auto  numeric_class  = image.numeric_class;
		const bool  dref           = HasFlag(mem, Decoder::ImageSampleFlagCompare);
		if (dref && state.program.info.images[mem.resource].conversion_format !=
		                Prospero::BufferFormat::kInvalid) {
			ctx.Fail(inst, "uses depth comparison with a converted image");
			return;
		}
		if (op == IR::ValueOpcode::ImageGatherRaw) {
			// Host 1D images (`debug.capy.host_1d_as_2d 0`) have no native gather.
			if (dimension == ImageDimension::Dim1D && !dimension_info.one_dimensional) {
				if (image.indirect_root == mem.resource || dref ||
				    !HasFlag(mem, Decoder::ImageSampleFlagLevelZero) ||
				    HasFlag(mem, Decoder::ImageSampleFlagOffset) ||
				    HasFlag(mem, Decoder::ImageSampleFlagGatherHorizontal)) {
					ctx.Fail(inst, "has an unsupported 1D gather variant");
					return;
				}
				const auto coord = CoordF32(ctx, mem, *address, layout.coord,
				                            dimension_info.coordinate_components, image.cube);
				const auto sample = EmitOneDimensionalGatherLz(ctx, mem, coord, numeric_class);
				ctx.Define(inst, ResultVector(ctx, UnpackImageGather(ctx, mem, sample),
				                              numeric_class, false, mem, true));
				return;
			}
			if (dimension == ImageDimension::Dim1DArray && !dimension_info.one_dimensional) {
				ctx.Fail(inst, "has an unsupported 1D-array gather");
				return;
			}
			// A compare gather of a color image (always a direct, single-level image) gathers the first
			// component and compares it here.
			if (dref && image.emulated_compare) {
				const auto coord = CoordF32(ctx, mem, *address, layout.coord,
				                            dimension_info.coordinate_components, image.cube);
				uint32_t operand_mask = 0;
				uint32_t offset       = 0;
				if (HasFlag(mem, Decoder::ImageSampleFlagGatherHorizontal)) {
					operand_mask = spv::ImageOperandsConstOffsetsMask;
					offset       = HorizontalOffsets(state, dimension);
				} else if (layout.offset != NoImageComponent) {
					operand_mask = spv::ImageOperandsOffsetMask;
					offset       = PackedOffset(ctx, mem, *address, layout, dimension);
				}
				const auto sampled = MakeSampledImage(state, mem.resource, LoadSamplerDescriptor(state, mem.sampler));
				const auto gathered = state.builder.AllocateId();
				const std::array operands {operand_mask, offset};
				state.builder.AddFunction(spv::OpImageGather,
				                          ImageVectorType(state, Prospero::TextureNumericClass::Float, 4),
				                          gathered, sampled, coord, ConstantU32(state, 0),
				                          std::span(operands).first(operand_mask != 0u ? 2u : 0u));
				const auto compared = EmulatedCompareGather(ctx, mem, *address, layout, gathered);
				ctx.Define(inst, ResultVector(ctx, UnpackImageGather(ctx, mem, compared),
				                              Prospero::TextureNumericClass::Float, false, mem, true));
				return;
			}
			uint32_t reference = 0;
			if (dref) {
				reference = layout.dref != NoImageComponent
				                ? AddressF32(ctx, mem, *address, layout.dref)
				                : ZeroF32(state);
			}
			const auto samplers = LoadImageSamplers(ctx, inst);
			const auto EmitGather = [&](uint32_t resource, uint32_t array_index, uint32_t result_type) {
				const auto& candidate = state.program.info.images[resource];
				auto        candidate_mem = mem;
				candidate_mem.resource    = resource;
				const auto component_or_dref =
				    dref ? reference : ConstantU32(state, ImageGatherSource(state, candidate_mem));
				const auto sampler = samplers[candidate.numeric_class != Prospero::TextureNumericClass::Float];
				const auto dimension = candidate.dimension;
				const auto& candidate_info = ImageDimensionInfoFor(dimension);
				// A 1D image's host row depends on the bound view, so each mip view has its own.
				const auto Coord = [&](uint32_t mip) {
					return CoordF32(ctx, mem, *address, layout.coord,
					                candidate_info.coordinate_components, candidate.cube,
					                RowCoord(state, resource, mip, array_index, true));
				};
				const auto shared_coord = candidate_info.one_dimensional ? 0u : Coord(0u);
				uint32_t operand_mask = 0;
				uint32_t offset = 0;
				if (HasFlag(mem, Decoder::ImageSampleFlagGatherHorizontal)) {
					operand_mask = spv::ImageOperandsConstOffsetsMask;
					offset = HorizontalOffsets(state, dimension);
				} else if (layout.offset != NoImageComponent) {
					operand_mask = spv::ImageOperandsOffsetMask;
					offset = PackedOffset(ctx, mem, *address, layout, dimension);
				}
				const auto EmitMip = [&](uint32_t mip) {
					auto coord = candidate_info.one_dimensional ? Coord(mip) : shared_coord;
					if (sampler.texel_coords && !candidate.cube) {
						coord = NormalizeCoord(state, coord, resource, mip, array_index, 0u, sampler);
					}
					const auto sampled = MakeSampledImage(state, resource, sampler.id, mip, array_index,
					                                      sampler.dynamic);
					const auto sample = state.builder.AllocateId();
					const std::array operands {operand_mask, offset};
					state.builder.AddFunction(
					    dref ? spv::OpImageDrefGather : spv::OpImageGather, result_type,
					    sample, sampled, coord, component_or_dref,
					    std::span(operands).first(operand_mask != 0u ? 2u : 0u));
					return sample;
				};
				const auto gathered =
				    candidate.mip_mode == IR::ImageMipMode::Dynamic && candidate.mip_count > 1u
				        ? EmitIndexSwitch(
				              state, GatherMip(ctx, inst, mem, *address, layout, candidate.mip_count),
				              candidate.mip_count, result_type, EmitMip)
				        : EmitMip(0u);
				// Adapted from KytyPS5 23ed47e: host row 0 holds a 1D image's texels in w and z; x and
				// y read row 1, past the image. Horizontal gathers read row 0 in every component.
				if (!candidate_info.one_dimensional ||
				    HasFlag(mem, Decoder::ImageSampleFlagGatherHorizontal)) {
					return gathered;
				}
				const auto result = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpVectorShuffle, result_type, result, gathered,
				                          gathered, 3u, 2u, 2u, 3u);
				return result;
			};
			ctx.Define(inst, EmitImageResult(ctx, inst, EmitGather));
			return;
		}
		const bool explicit_lod = HasFlag(mem, Decoder::ImageSampleFlagDerivative) ||
		                          HasFlag(mem, Decoder::ImageSampleFlagLod) ||
		                          HasFlag(mem, Decoder::ImageSampleFlagLevelZero) ||
		                          state.program.stage != ShaderType::Pixel;
		// A compare sample of a color image samples without compare and compares here.
		const bool emulated    = dref && image.emulated_compare;
		const bool native_dref = dref && !emulated;
		if (emulated && state.program.info.samplers.at(mem.sampler).emulated_compare_linear) {
			ctx.Define(inst, ResultVector(ctx, EmulatedCompareBilinear(ctx, mem, *address, layout),
			                              numeric_class, true, mem));
			return;
		}
		auto       opcode       = spv::OpImageSampleImplicitLod;
		if (explicit_lod) {
			opcode = native_dref ? spv::OpImageSampleDrefExplicitLod : spv::OpImageSampleExplicitLod;
		} else if (native_dref) {
			opcode = spv::OpImageSampleDrefImplicitLod;
		}
		uint32_t dref_value  = 0;
		if (dref) {
			dref_value  = ZeroF32(state);
			if (layout.dref != NoImageComponent) {
				dref_value = AddressF32(ctx, mem, *address, layout.dref);
			}
		}
		// _cl clamps the computed LOD from below (MinLod needs shaderResourceMinLod; without it the
		// clamp is dropped as before).
		uint32_t min_lod = 0;
		if (layout.clamp != NoImageComponent && g_host_features.min_lod) {
			min_lod = AddressF32(ctx, mem, *address, layout.clamp);
		}
		std::array<uint32_t, 4> operands {};
		size_t operand_count = 0;
		uint32_t texel_lod = 0; // Of the level whose texels the coordinates count.
		if (HasFlag(mem, Decoder::ImageSampleFlagDerivative)) {
			// A 1D image's host row does not vary.
			const auto row = dimension_info.one_dimensional ? ZeroF32(state) : 0u;
			operands[0] = spv::ImageOperandsGradMask;
			operands[1] = CoordF32(ctx, mem, *address, layout.grad_x, dimension_info.spatial_components,
			                       false, row);
			operands[2] = CoordF32(ctx, mem, *address, layout.grad_y, dimension_info.spatial_components,
			                       false, row);
			operand_count = 3;
		} else if (explicit_lod) {
			auto lod = ZeroF32(state);
			if (HasFlag(mem, Decoder::ImageSampleFlagLod) && layout.lod != NoImageComponent) {
				lod = AddressF32(ctx, mem, *address, layout.lod);
			}
			// SPIR-V takes MinLod only with implicit LOD or Grad.
			if (min_lod != 0) {
				lod     = EmitGlsl<GLSLstd450FMax, IR::Type::F32>(state, lod, min_lod);
				min_lod = 0;
			}
			texel_lod   = lod;
			operands[0] = spv::ImageOperandsLodMask;
			operands[1] = lod;
			operand_count = 2;
		} else if (layout.bias != NoImageComponent) {
			operands[0] = spv::ImageOperandsBiasMask;
			operands[1] = AddressF32(ctx, mem, *address, layout.bias);
			operand_count = 2;
		}
		// MinLod is the last operand in mask order.
		if (min_lod != 0) {
			state.builder.RequireCapability(spv::CapabilityMinLod);
			operand_count = std::max(size_t {1}, operand_count);
			operands[0] |= spv::ImageOperandsMinLodMask;
			operands[operand_count++] = min_lod;
		}
		if (emulated) {
			// Point filtering: the sampled texel is the one compared.
			const auto coord   = CoordF32(ctx, mem, *address, layout.coord,
			                              dimension_info.coordinate_components, image.cube);
			const auto sampled = MakeSampledImage(state, mem.resource, LoadSamplerDescriptor(state, mem.sampler));
			const auto texel   = state.builder.AllocateId();
			state.builder.AddFunction(opcode, ImageVectorType(state, Prospero::TextureNumericClass::Float, 4),
			                          texel, sampled, coord, std::span(&dref_value, 0u),
			                          std::span<const uint32_t>(operands).first(operand_count));
			const auto result = EmulatedCompareTexel(
			    state, state.program.info.samplers.at(mem.sampler).emulated_compare_func,
			    EmulatedCompareReference(ctx, mem, *address, layout), ExtractF32(state, texel, 0u));
			ctx.Define(inst, ResultVector(ctx, result, numeric_class, true, mem));
			return;
		}
		const auto samplers = LoadImageSamplers(ctx, inst);
		const auto EmitSample = [&](uint32_t resource, uint32_t array_index, uint32_t result_type) {
			const auto& candidate = state.program.info.images[resource];
			const auto sampler = samplers[candidate.numeric_class != Prospero::TextureNumericClass::Float];
			auto coord =
			    CoordF32(ctx, mem, *address, layout.coord,
			             ImageDimensionInfoFor(candidate.dimension).coordinate_components,
			             candidate.cube, RowCoord(state, resource, 0u, array_index, false));
			if (sampler.texel_coords && !candidate.cube) {
				coord = NormalizeCoord(state, coord, resource, 0u, array_index, texel_lod, sampler);
			}
			const auto sampled = MakeSampledImage(state, resource, sampler.id, 0u, array_index,
			                                      sampler.dynamic);
			const auto sample = state.builder.AllocateId();
			state.builder.AddFunction(opcode, result_type, sample, sampled, coord,
			                          std::span(&dref_value, native_dref ? 1u : 0u),
			                          std::span<const uint32_t>(operands).first(operand_count));
			return sample;
		};
		ctx.Define(inst, EmitImageResult(ctx, inst, EmitSample));
		return;
	}
	if (image_info.access == IR::ImageAccess::Atomic) {
		const auto dimension = image.dimension;
		const auto result_type = TypeId(state, inst.GetType());
		const auto zero = image.atomic64 ? ConstantU64(state, 0) : ConstantU32(state, 0);
		ctx.Define(inst, EmitValueOrDefaultIfCondition(
		                     state, ctx.Arg(inst, inst.NumArgs() - 1), result_type, zero, [&]() {
			           const auto pointer      = state.builder.AllocateId();
			           const auto pointer_type =
			               state.builder.Type(spv::OpTypePointer, spv::StorageClassImage,
			                                  image.atomic64 ? TypeU64(state) : TypeU32(state));
			           state.builder.AddFunction(spv::OpImageTexelPointer, pointer_type, pointer,
			                                     ImageDescriptorPointer(state, mem.resource),
			                                     CoordU32(ctx, mem, *address, dimension),
			                                     ConstantU32(state, 0));
			           if (op == IR::ValueOpcode::ImageAtomicFMin32 ||
			               op == IR::ValueOpcode::ImageAtomicFMax32) {
				           return AtomicUpdate(state, pointer, IR::ResourceKind::Image,
				                               [&](uint32_t old) {
					                               return EmitFloatAtomicReplacement(
					                                   state, old, ctx.Arg(inst, 2),
					                                   op == IR::ValueOpcode::ImageAtomicFMax32);
				                               });
			           }
			           const auto old = EmitAtomicOperation(ctx, inst, pointer, spv::ScopeDevice);
			           EmitAtomicMemoryBarrier(state, IR::ResourceKind::Image);
			           return old;
		           }));
		return;
	}
	ctx.Fail(inst, "has no image SPIR-V emitter");
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter
