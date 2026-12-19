// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"

#include "common/debugFlags.h"
#include "common/logging/log.h"
#include "graphics/shader/recompiler/HostFeatures.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <optional>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

bool UserDataDwordIndex(const EmitterState& state, IR::ScalarReg reg, uint32_t& dword_index) {
	const auto register_index = IR::RegIndex(reg);
	const auto& registers = state.program.info.user_data_registers;
	const auto  found     = std::lower_bound(registers.begin(), registers.end(), register_index);
	if (found == registers.end() || *found != register_index) {
		return false;
	}
	dword_index = static_cast<uint32_t>(found - registers.begin());
	return true;
}

uint32_t EmitBuiltinU32Raw(EmitterState& state, IR::StageInputKind kind, uint32_t component);

// Downscaled compute dispatch (IR::ScaledDispatchBit): the host grid covers the scaled image,
// so host thread h of an axis stands for guest thread floor(h / scale), whose image writes the
// scaled-image path maps back to host texel h. X and Y only; Z is untouched.
uint32_t EmitScaledDispatchBuiltin(EmitterState& state, IR::StageInputKind kind, uint32_t component) {
	const auto* cs = ShaderWorkgroupInput(state.program.stage, state.input_info);
	const auto  raw = EmitBuiltinU32Raw(state, kind, component);
	if (cs == nullptr) {
		return raw;
	}
	const auto enabled = Binary(state, spv::OpINotEqual, TypeBool(state),
	                            Binary(state, spv::OpBitwiseAnd, TypeU32(state), ScaledImageMask(state),
	                                   ConstantU32(state, IR::ScaledDispatchBit)),
	                            ConstantU32(state, 0));
	const auto guest_axis = [&](uint32_t axis) {
		const auto size  = ConstantU32(state, std::max(cs->threads_num[axis], 1u));
		const auto group = EmitBuiltinU32Raw(state, IR::StageInputKind::WorkgroupId, axis);
		const auto local = EmitBuiltinU32Raw(state, IR::StageInputKind::LocalInvocationId, axis);
		const auto host  = EmitAddU32(state, local, EmitBinaryU32(state, spv::OpIMul, group, size));
		const auto guest = Unary(state, spv::OpConvertFToU, TypeU32(state),
		                         Binary(state, spv::OpFDiv, TypeF32(state),
		                                Unary(state, spv::OpConvertUToF, TypeF32(state), host),
		                                ResolutionScale(state)));
		struct Ids {
			uint32_t global, group, local;
		};
		return Ids {guest, EmitBinaryU32(state, spv::OpUDiv, guest, size),
		            EmitBinaryU32(state, spv::OpUMod, guest, size)};
	};
	uint32_t mapped = raw;
	if (kind == IR::StageInputKind::LocalInvocationIndex) {
		const auto x     = guest_axis(0);
		const auto y     = guest_axis(1);
		const auto z     = EmitBuiltinU32Raw(state, IR::StageInputKind::LocalInvocationId, 2);
		const auto sx    = std::max(cs->threads_num[0], 1u);
		const auto sy    = std::max(cs->threads_num[1], 1u);
		mapped = EmitAddU32(state, x.local,
		                    EmitAddU32(state, EmitBinaryU32(state, spv::OpIMul, y.local, ConstantU32(state, sx)),
		                               EmitBinaryU32(state, spv::OpIMul, z, ConstantU32(state, sx * sy))));
	} else if (component < 2u) {
		const auto ids = guest_axis(component);
		mapped = kind == IR::StageInputKind::WorkgroupId       ? ids.group
		         : kind == IR::StageInputKind::LocalInvocationId ? ids.local
		                                                         : ids.global;
	}
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelect, TypeU32(state), result, enabled, mapped, raw);
	return result;
}

uint32_t EmitInterpolatedBarycentrics(EmitterState& state, uint32_t variable, bool at_sample) {
	const auto coordinates = state.builder.AllocateId();
	state.builder.RequireCapability(spv::CapabilityInterpolationFunction);
	if (at_sample) {
		const auto sample_id = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, TypeI32(state), sample_id,
		                          InputVariableForKind(state, IR::StageInputKind::SampleId));
		state.builder.AddFunction(spv::OpExtInst, TypeF32Vector(state, 3), coordinates,
		                          GlslStd450(state), GLSLstd450InterpolateAtSample, variable,
		                          sample_id);
	} else {
		state.builder.AddFunction(spv::OpExtInst, TypeF32Vector(state, 3), coordinates,
		                          GlslStd450(state), GLSLstd450InterpolateAtCentroid, variable);
	}
	return coordinates;
}

uint32_t EmitBuiltinU32(EmitterState& state, IR::StageInputKind kind, uint32_t component) {
	if (state.program.stage == ShaderType::Compute &&
	    (kind == IR::StageInputKind::WorkgroupId || kind == IR::StageInputKind::LocalInvocationId ||
	     kind == IR::StageInputKind::GlobalInvocationId ||
	     kind == IR::StageInputKind::LocalInvocationIndex)) {
		return EmitScaledDispatchBuiltin(state, kind, component);
	}
	return EmitBuiltinU32Raw(state, kind, component);
}

uint32_t EmitBuiltinU32Raw(EmitterState& state, IR::StageInputKind kind, uint32_t component) {
	if (kind == IR::StageInputKind::LocalInvocationIndex) {
		return EmitLocalInvocationIndex(state);
	}
	if (HasLinearWorkgroup(state) && (kind == IR::StageInputKind::LocalInvocationId ||
	                                  kind == IR::StageInputKind::GlobalInvocationId)) {
		const auto* cs      = ShaderWorkgroupInput(state.program.stage, state.input_info);
		uint32_t    divisor = 1;
		for (uint32_t axis = 0; axis < component; axis++) {
			divisor *= std::max(cs->threads_num[axis], 1u);
		}
		const auto size    = std::max(cs->threads_num[component], 1u);
		const auto divided = EmitBinaryU32(state, spv::OpUDiv, EmitLocalInvocationIndex(state),
		                                   ConstantU32(state, divisor));
		const auto local   = EmitBinaryU32(state, spv::OpUMod, divided, ConstantU32(state, size));
		if (kind == IR::StageInputKind::LocalInvocationId) {
			return local;
		}
		const auto group = EmitInputComponentU32(state, IR::StageInputKind::WorkgroupId, component);
		return EmitAddU32(state, local,
		                  EmitBinaryU32(state, spv::OpIMul, group, ConstantU32(state, size)));
	}
	const bool centroid = kind == IR::StageInputKind::BaryCoordSmoothCentroid;
	const bool sample = kind == IR::StageInputKind::BaryCoordSmoothSample;
	const auto variable = InputVariableForKind(
	    state, centroid || sample ? IR::StageInputKind::BaryCoordSmooth : kind);
	if (variable == 0) {
		return ConstantU32(state, 0);
	}
	if (kind == IR::StageInputKind::FrontFacing) {
		const auto value = state.builder.AllocateId();
		const auto bits  = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, TypeBool(state), value, variable);
		// PS5 initializes v_front_face with float +1.0/-1.0 bits.
		state.builder.AddFunction(spv::OpSelect, TypeU32(state), bits, value,
		                          ConstantU32(state, 0x3f800000u), ConstantU32(state, 0xbf800000u));
		return bits;
	}
	if (kind == IR::StageInputKind::VertexIndex || kind == IR::StageInputKind::InstanceIndex ||
	    kind == IR::StageInputKind::BaseVertex || kind == IR::StageInputKind::BaseInstance ||
	    kind == IR::StageInputKind::InvocationId || kind == IR::StageInputKind::PrimitiveId ||
	    kind == IR::StageInputKind::Layer || kind == IR::StageInputKind::SampleId) {
		const auto value = state.builder.AllocateId();
		const auto bits  = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, TypeI32(state), value, variable);
		state.builder.AddFunction(spv::OpBitcast, TypeU32(state), bits, value);
		return bits;
	}
	if (kind == IR::StageInputKind::FragCoord || kind == IR::StageInputKind::TessCoord) {
		const auto pointer = state.builder.AllocateId();
		const auto value   = state.builder.AllocateId();
		const auto bits    = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain,
		                          TypePointer(state, spv::StorageClassInput, TypeF32(state)),
		                          pointer, variable, ConstantU32(state, component));
		state.builder.AddFunction(spv::OpLoad, TypeF32(state), value, pointer);
		auto guest = value;
		if (kind == IR::StageInputKind::FragCoord && component < 2u &&
		    state.program.stage == ShaderType::Pixel) {
			// Host pixels of a downscaled render target map back to guest pixels.
			const auto divided = Binary(state, spv::OpFDiv, TypeF32(state), value, ResolutionScale(state));
			const auto target_bit =
			    Binary(state, spv::OpBitwiseAnd, TypeU32(state), ScaledImageMask(state),
			           ConstantU32(state, IR::ScaledRenderTargetBit));
			const auto scaled = Binary(state, spv::OpINotEqual, TypeBool(state), target_bit,
			                           ConstantU32(state, 0));
			guest = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpSelect, TypeF32(state), guest, scaled, divided, value);
		}
		state.builder.AddFunction(spv::OpBitcast, TypeU32(state), bits, guest);
		return bits;
	}
	if (centroid || sample || kind == IR::StageInputKind::BaryCoordSmooth ||
	    kind == IR::StageInputKind::BaryCoordNoPerspective) {
		const auto value   = state.builder.AllocateId();
		const auto bits    = state.builder.AllocateId();
		if (centroid || sample) {
			auto& coordinates = sample ? state.sample_barycentrics : state.centroid_barycentrics;
			if (coordinates == 0) {
				coordinates = EmitInterpolatedBarycentrics(state, variable, sample);
			}
			state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), value,
			                          coordinates, component + 1u);
		} else {
			const auto pointer = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpAccessChain,
			                          TypePointer(state, spv::StorageClassInput, TypeF32(state)),
			                          pointer, variable, ConstantU32(state, component + 1u));
			state.builder.AddFunction(spv::OpLoad, TypeF32(state), value, pointer);
		}
		state.builder.AddFunction(spv::OpBitcast, TypeU32(state), bits, value);
		return bits;
	}
	return EmitInputComponentU32(state, kind, component);
}

// Whether EXEC enables a source lane within the caller's 32-lane half.
uint32_t EmitSourceLaneActive(ValueEmitContext& ctx, uint32_t exec, uint32_t lane) {
	auto&      state  = ctx.state;
	const auto scope  = ConstantU32(state, spv::ScopeSubgroup);
	if (state.single_lane) {
		return EmitBallotBit(state, EmitSubgroupBallot(state, exec), lane);
	}
	const auto ballot = EmitNative<spv::OpGroupNonUniformBallot, IR::Type::U32x4>(state, scope, exec);
	if (ctx.half != 0) {
		lane = EmitAndConstant(state, lane, 31);
	}
	return EmitNative<spv::OpGroupNonUniformBallotBitExtract, IR::Type::U1>(state, scope, ballot,
	                                                                        lane);
}

bool QuadPermReadsHelpers(const EmitterState& state, const IR::DppMoveFlags& flags) {
	// `debug.capy.quad_perm 0` shuffles the lanes as before: helper lanes then read as zero or stale.
	static Common::DebugFlags::CachedValue quad_perm("debug.capy.quad_perm", 1);
	return ShaderRecompiler::g_host_features.fragment_quad_operations && !state.single_lane &&
	       state.program.stage == ShaderType::Pixel && !flags.dpp8 && flags.control <= 0xffu &&
	       quad_perm.Get() != 0;
}

uint32_t EmitQuadPermRead(EmitterState& state, uint32_t value, uint32_t type, uint32_t control) {
	constexpr uint32_t QuadLanes = 4;
	state.builder.RequireCapability(spv::CapabilityGroupNonUniformQuad);
	uint32_t source = 0;
	uint32_t result = 0;
	for (uint32_t index = 0; index < QuadLanes; index++) {
		bool used = false;
		for (uint32_t lane = 0; lane < QuadLanes; lane++) {
			used |= ((control >> (lane * 2u)) & 3u) == index;
		}
		if (!used) {
			continue;
		}
		const auto broadcast = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpGroupNonUniformQuadBroadcast, type, broadcast,
		                          ConstantU32(state, spv::ScopeSubgroup), value,
		                          ConstantU32(state, index));
		if (result == 0) {
			result = broadcast;
			continue;
		}
		if (source == 0) {
			const auto quad_lane =
			    EmitAndConstant(state, EmitSubgroupLocalInvocationId(state), QuadLanes - 1u);
			source = EmitNative<spv::OpBitFieldUExtract, IR::Type::U32>(
			    state, ConstantU32(state, control),
			    Binary(state, spv::OpShiftLeftLogical, TypeU32(state), quad_lane,
			           ConstantU32(state, 1)),
			    ConstantU32(state, 2));
		}
		result = Select(state, type, EmitCompareU32Constant(state, spv::OpIEqual, source, index),
		                broadcast, result);
	}
	return result;
}


uint32_t EmitDppWriteCondition(ValueEmitContext& ctx, const IR::DppMoveFlags& flags,
                               uint32_t exec) {
	auto&    state    = ctx.state;
	uint32_t writable = exec;
	uint32_t lane     = 0;
	// Each mask bit enables writes to one bank (4 lanes) or row (16 lanes); a full mask enables all.
	const auto enable = [&](uint32_t mask, uint32_t group_shift) {
		if (mask == 0xfu) return;
		lane = lane != 0 ? lane : EmitSubgroupLocalInvocationId(state);
		const auto group = EmitNative<spv::OpBitFieldUExtract, IR::Type::U32>(
		    state, lane, ConstantU32(state, group_shift), ConstantU32(state, 2));
		const auto bit = EmitNative<spv::OpBitFieldUExtract, IR::Type::U32>(
		    state, ConstantU32(state, mask), group, ConstantU32(state, 1));
		writable = Binary(state, spv::OpLogicalAnd, TypeBool(state), writable,
		                  Binary(state, spv::OpINotEqual, TypeBool(state), bit, ConstantU32(state, 0)));
	};
	enable(flags.bank_mask, 2u);
	enable(flags.row_mask, 4u);
	// Only row shifts (0x101-0x10f, 0x111-0x11f) can vacate a lane; other controls always read one.
	const bool row_shift = flags.control > 0x100u && flags.control < 0x120u &&
	                       flags.control != 0x110u;
	if (flags.bound_control || (flags.fetch_inactive && !row_shift)) {
		return writable;
	}
	if (!flags.fetch_inactive && QuadPermReadsHelpers(state, flags)) {
		return Binary(state, spv::OpLogicalAnd, TypeBool(state), writable,
		              EmitQuadPermRead(state, exec, TypeBool(state), flags.control));
	}
	// Without BOUND_CTRL, a vacated source or, without FI, an EXEC-disabled one disables the write.
	const auto target = EmitDppTargetLane(state, flags);
	if (row_shift) {
		writable = Binary(state, spv::OpLogicalAnd, TypeBool(state), writable, target.valid);
	}
	if (!flags.fetch_inactive) {
		// Vacated lanes target outside their row; wrapping keeps the ballot index in range.
		auto source = target.lane;
		if (row_shift) {
			lane   = lane != 0 ? lane : EmitSubgroupLocalInvocationId(state);
			source = EmitNative<spv::OpBitFieldInsert, IR::Type::U32>(
			    state, lane, source, ConstantU32(state, 0), ConstantU32(state, 4));
		}
		writable = Binary(state, spv::OpLogicalAnd, TypeBool(state), writable,
		                  EmitSourceLaneActive(ctx, exec, source));
	}
	return writable;
}

uint32_t LoadVertexParameter(EmitterState& state, const InputBinding& input, uint32_t vertex,
                             uint32_t chan) {
	const auto pointer = state.builder.AllocateId();
	const auto value   = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain,
	                          TypePointer(state, spv::StorageClassInput, TypeF32(state)), pointer,
	                          input.variable_id, ConstantU32(state, vertex),
	                          ConstantU32(state, chan & 3u));
	state.builder.AddFunction(spv::OpLoad, TypeF32(state), value, pointer);
	return value;
}

// Interpolates a pixel input channel to f32. A half (0 low, 1 high) selects one f16 of a packed
// FP16_INTERP_MODE dword before blending; smooth inputs read by halves are always per-vertex.
uint32_t EmitPixelAttribute(EmitterState& state, const InputBinding& input, uint32_t attr,
                            uint32_t chan, std::optional<uint32_t> half) {
	const auto select = [&](uint32_t value) {
		if (!half) {
			return value;
		}
		const auto bits     = state.builder.AllocateId();
		const auto unpacked = state.builder.AllocateId();
		const auto word     = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpBitcast, TypeU32(state), bits, value);
		state.builder.AddFunction(spv::OpExtInst, TypeF32Vector(state, 2), unpacked,
		                          GlslStd450(state), GLSLstd450UnpackHalf2x16, bits);
		state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), word, unpacked, *half);
		return word;
	};
	if (!input.per_vertex) {
		const auto vector    = state.builder.AllocateId();
		const auto component = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, TypeF32Vector(state, 4), vector, input.variable_id);
		state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), component, vector,
		                          chan & 3u);
		return select(component);
	}
	if (PixelParameterIsFlat(state, attr)) {
		const auto vertex =
		    state.input_info.pixel->parameter_mode == ShaderPixelParameterMode::LastVertex ? 2u : 0u;
		return select(LoadVertexParameter(state, input, vertex, chan));
	}
	const auto barycentric_kind = state.input_info.pixel->ps_no_perspective
	                                  ? IR::StageInputKind::BaryCoordNoPerspective
	                                  : IR::StageInputKind::BaryCoordSmooth;
	const auto barycentric      = InputVariableForKind(state, barycentric_kind);
	// V_INTERP_P1/P2 compute P0 + I * (P1 - P0) + J * (P2 - P0); I and J are weights 1 and 2.
	const auto base = select(LoadVertexParameter(state, input, 0, chan));
	auto       sum  = base;
	for (uint32_t vertex = 1; vertex < 3u; vertex++) {
		const auto pointer = state.builder.AllocateId();
		const auto weight  = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain,
		                          TypePointer(state, spv::StorageClassInput, TypeF32(state)),
		                          pointer, barycentric, ConstantU32(state, vertex));
		state.builder.AddFunction(spv::OpLoad, TypeF32(state), weight, pointer);
		const auto delta = Binary(state, spv::OpFSub, TypeF32(state),
		                          select(LoadVertexParameter(state, input, vertex, chan)), base);
		sum = EmitGlsl<GLSLstd450Fma, IR::Type::F32>(state, delta, weight, sum);
	}
	return sum;
}

uint32_t EmitAttribute(EmitterState& state, uint32_t attr, uint32_t chan) {
	const auto* input = InputBindingForParameter(state, attr);
	if (input == nullptr || input->variable_id == 0) {
		return ConstantU32(state, 0);
	}
	if (state.program.stage == ShaderType::Vertex || state.program.stage == ShaderType::Local) {
		return EmitVertexParameterComponentU32(state, *input, chan & 3u);
	}
	const auto value = EmitPixelAttribute(state, *input, attr, chan, std::nullopt);
	const auto bits  = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpBitcast, TypeU32(state), bits, value);
	return bits;
}

uint32_t EmitInterpolationParameter(ValueEmitContext& ctx, uint32_t attr, uint32_t chan,
                                    uint32_t mode) {
	auto&       state = ctx.state;
	const auto* input = InputBindingForParameter(state, attr);
	if (!input->per_vertex) {
		return EmitAttribute(ctx.state, attr, chan);
	}
	uint32_t selected_vertex = (mode + 1u) % 3u;
	if (mode == 2u && PixelParameterIsFlat(state, attr)) {
		selected_vertex =
		    state.input_info.pixel->parameter_mode == ShaderPixelParameterMode::LastVertex ? 2u : 0u;
	}
	uint32_t value = LoadVertexParameter(state, *input, selected_vertex, chan);
	if (!PixelParameterIsCustom(state, attr) && mode < 2u) {
		const auto delta = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpFSub, TypeF32(state), delta, value,
		                          LoadVertexParameter(state, *input, 0, chan));
		value = delta;
	}
	const auto bits = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpBitcast, TypeU32(state), bits, value);
	return bits;
}

uint32_t MrtOutputMode(const EmitterState& state, const IR::ExportInfo& exp) {
	if (state.program.stage != ShaderType::Pixel || exp.kind != IR::ExportTargetKind::Mrt ||
	    exp.index >= std::size(state.input_info.pixel->target_output_mode)) {
		return 0;
	}
	return state.input_info.pixel->target_output_mode[exp.index];
}

uint32_t ExportRawComponent(ValueEmitContext& ctx, uint32_t vector, uint32_t component) {
	const auto value = ctx.state.builder.AllocateId();
	ctx.state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(ctx.state), value, vector,
	                              component);
	return value;
}

uint32_t ExportVector(ValueEmitContext& ctx, uint32_t data, const IR::ExportInfo& exp,
                      uint32_t vector_type) {
	auto&      state          = ctx.state;
	const bool integer_output = vector_type != TypeF32Vector(state, 4);
	if (exp.compr && !integer_output) {
		auto unpack = GLSLstd450UnpackHalf2x16;
		switch (MrtOutputMode(state, exp)) {
			case 5: unpack = GLSLstd450UnpackUnorm2x16; break;
			case 6: unpack = GLSLstd450UnpackSnorm2x16; break;
			default: break;
		}
		uint32_t f32[4] = {ConstantF32(state, 0), ConstantF32(state, 0), ConstantF32(state, 0),
		                   ConstantF32(state, 0x3f800000u)};
		for (uint32_t pair = 0; pair < 2u; pair++) {
			if ((exp.en & (3u << (pair * 2u))) == 0u) {
				continue;
			}
			const auto packed   = state.builder.AllocateId();
			const auto unpacked = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), packed, data, pair);
			state.builder.AddFunction(spv::OpExtInst, TypeF32Vector(state, 2), unpacked,
			                          GlslStd450(state), unpack, packed);
			for (uint32_t lane = 0; lane < 2u; lane++) {
				const auto component = pair * 2u + lane;
				if (((exp.en >> component) & 1u) != 0u) {
					f32[component] = state.builder.AllocateId();
					state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state),
					                          f32[component], unpacked, lane);
				}
			}
		}
		const auto vector = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 4), vector,
		                          f32[0], f32[1], f32[2], f32[3]);
		return vector;
	}
	if (exp.compr || exp.en != 0xfu) {
		uint32_t raw[4] = {
		    ConstantU32(state, 0),
		    ConstantU32(state, 0),
		    ConstantU32(state, 0),
		    ConstantU32(state, integer_output ? 1u : 0x3f800000u),
		};
		if (exp.compr) {
			const auto extract = vector_type == TypeU32Vector(state, 4) ? spv::OpBitFieldUExtract
			                                                            : spv::OpBitFieldSExtract;
			for (uint32_t pair = 0; pair < 2u; pair++) {
				if ((exp.en & (3u << (pair * 2u))) == 0u) {
					continue;
				}
				const auto packed = ExportRawComponent(ctx, data, pair);
				for (uint32_t lane = 0; lane < 2u; lane++) {
					const auto component = pair * 2u + lane;
					if (((exp.en >> component) & 1u) == 0u) {
						continue;
					}
					raw[component] = state.builder.AllocateId();
					state.builder.AddFunction(extract, TypeU32(state), raw[component], packed,
					                          ConstantU32(state, lane * 16u),
					                          ConstantU32(state, 16));
				}
			}
		} else {
			for (uint32_t component = 0; component < 4u; component++) {
				if (((exp.en >> component) & 1u) != 0u) {
					raw[component] = ExportRawComponent(ctx, data, component);
				}
			}
		}
		data = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(state, 4), data,
		                          raw[0], raw[1], raw[2], raw[3]);
	}
	if (vector_type == TypeU32Vector(state, 4)) {
		return data;
	}
	return Unary(state, spv::OpBitcast, vector_type, data);
}

uint32_t DistancePointer(EmitterState& state, IR::StageOutputKind kind, uint32_t index) {
	if (state.program.stage == ShaderType::Mesh) {
		return MeshOutputPointer(state, kind, index);
	}
	const auto variable = kind == IR::StageOutputKind::ClipDistance ? state.clip_distance_variable
	                                                                : state.cull_distance_variable;
	const auto pointer  = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain,
	                          TypePointer(state, spv::StorageClassOutput, TypeF32(state)), pointer,
	                          variable, ConstantU32(state, index));
	return pointer;
}

// The clipper keeps the half space where dot(plane, position) >= 0 for each UCP_ENA plane.
void EmitUserClipDistances(EmitterState& state, uint32_t position) {
	uint32_t index = 0;
	for (auto mask = state.user_clip_planes; mask != 0; mask &= mask - 1u) {
		const auto dword = IR::PushData::UserClipPlaneDword + 4u * std::countr_zero(mask);
		uint32_t   components[4] {};
		for (uint32_t i = 0; i < 4; i++) {
			const auto pointer = state.builder.AllocateId();
			const auto bits    = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpAccessChain, TypePushConstantElementPointer(state),
			                          pointer, state.push_constant_variable, ConstantU32(state, 0),
			                          ConstantU32(state, dword + i));
			state.builder.AddFunction(spv::OpLoad, TypeU32(state), bits, pointer);
			components[i] = Unary(state, spv::OpBitcast, TypeF32(state), bits);
		}
		const auto plane = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 4), plane,
		                          components[0], components[1], components[2], components[3]);
		state.builder.AddFunction(
		    spv::OpStore, DistancePointer(state, IR::StageOutputKind::ClipDistance, index++),
		    Binary(state, spv::OpDot, TypeF32(state), plane, position));
	}
}

void EmitAuxPositionExport(ValueEmitContext& ctx, uint32_t data, const IR::ExportInfo& exp) {
	auto& state = ctx.state;
	for (uint32_t component = 0; component < 4; component++) {
		if ((exp.en & (1u << component)) == 0) {
			continue;
		}
		const auto output = IR::DecodePositionExportComponent(
		    state.input_info.vertex->pa_cl_vs_out_cntl, exp.index, component);
		if (output.layer || output.viewport) {
			// Without shaderOutputLayer/ViewportIndex the output is not declared and is dropped.
			const auto raw = ExportRawComponent(ctx, data, component);
			if (output.layer && g_host_features.output_layer) {
				const auto layer = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpBitwiseAnd, TypeU32(state), layer, raw,
				                          ConstantU32(state, 0x7ffu));
				const auto pointer = state.program.stage == ShaderType::Mesh
				                         ? MeshOutputPointer(state, IR::StageOutputKind::Layer)
				                         : state.layer_variable;
				state.builder.AddFunction(spv::OpStore, pointer, layer);
			}
			if (output.viewport && g_host_features.output_viewport_index) {
				// GFX10 MISC.z packs the viewport index in bits 16..19 alongside the layer.
				const auto viewport = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpBitFieldUExtract, TypeU32(state), viewport, raw,
				                          ConstantU32(state, 16), ConstantU32(state, 4));
				state.builder.AddFunction(spv::OpStore, state.viewport_index_variable, viewport);
			}
			continue;
		}
		if (!output.point_size && output.clip_distance == UINT32_MAX &&
		    output.cull_distance == UINT32_MAX) {
			continue;
		}

		const auto raw = ExportRawComponent(ctx, data, component);
		const auto f32 = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpBitcast, TypeF32(state), f32, raw);
		if (output.point_size) {
			state.builder.AddFunction(spv::OpStore, state.point_size_variable, f32);
			continue;
		}
		auto StoreDistance = [&](IR::StageOutputKind kind, uint32_t variable, uint32_t index) {
			// Without device support the output is not declared and the distance is dropped.
			const bool supported = kind == IR::StageOutputKind::ClipDistance
			                           ? g_host_features.clip_distance
			                           : g_host_features.cull_distance;
			if (index == UINT32_MAX || !supported) {
				return;
			}
			uint32_t pointer;
			if (state.program.stage == ShaderType::Mesh) {
				pointer = MeshOutputPointer(state, kind, index);
			} else {
				pointer = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpAccessChain,
				                          TypePointer(state, spv::StorageClassOutput, TypeF32(state)),
				                          pointer, variable, ConstantU32(state, index));
			}
			state.builder.AddFunction(spv::OpStore, pointer, f32);
		};
		StoreDistance(IR::StageOutputKind::ClipDistance, state.clip_distance_variable, output.clip_distance);
		StoreDistance(IR::StageOutputKind::CullDistance, state.cull_distance_variable, output.cull_distance);
	}
}

uint32_t ConvertClipCoordinate(EmitterState& state, uint32_t coordinate, float scale,
                               float offset, float half_extent) {
	const auto window  = state.builder.AllocateId();
	const auto biased  = state.builder.AllocateId();
	const auto divided = state.builder.AllocateId();
	const auto ndc     = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpFMul, TypeF32(state), window, coordinate,
	                          ConstantF32Value(state, scale));
	state.builder.AddFunction(spv::OpFAdd, TypeF32(state), biased, window,
	                          ConstantF32Value(state, offset));
	state.builder.AddFunction(spv::OpFDiv, TypeF32(state), divided, biased,
	                          ConstantF32Value(state, half_extent));
	state.builder.AddFunction(spv::OpFSub, TypeF32(state), ndc, divided,
	                          ConstantF32Value(state, 1.0f));
	return ndc;
}

uint32_t ConvertPositionToClipSpace(EmitterState& state, uint32_t position) {
	const auto& transform = state.input_info.vertex->clip_space;
	uint32_t    components[4] {};
	for (uint32_t i = 0; i < 4; i++) {
		components[i] = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), components[i], position,
		                          i);
	}
	components[0] = ConvertClipCoordinate(state, components[0], transform.scale[0],
	                                      transform.offset[0], transform.half_extent[0]);
	components[1] = ConvertClipCoordinate(state, components[1], transform.scale[1],
	                                      transform.offset[1], transform.half_extent[1]);
	const auto converted = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 4), converted,
	                          components[0], components[1], components[2], components[3]);
	return converted;
}

} // namespace
uint32_t EmitWqmU64(EmitterState& state, uint32_t value) {
	const auto shifted_one = state.builder.AllocateId();
	const auto merged_one  = state.builder.AllocateId();
	const auto shifted_two = state.builder.AllocateId();
	const auto merged_two  = state.builder.AllocateId();
	const auto quad_bits   = state.builder.AllocateId();
	const auto result      = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpShiftRightLogical, TypeU64(state), shifted_one, value,
	                          ConstantU32(state, 1));
	state.builder.AddFunction(spv::OpBitwiseOr, TypeU64(state), merged_one, value, shifted_one);
	state.builder.AddFunction(spv::OpShiftRightLogical, TypeU64(state), shifted_two, merged_one,
	                          ConstantU32(state, 2));
	state.builder.AddFunction(spv::OpBitwiseOr, TypeU64(state), merged_two, merged_one,
	                          shifted_two);
	state.builder.AddFunction(spv::OpBitwiseAnd, TypeU64(state), quad_bits, merged_two,
	                          ConstantU64(state, 0x1111111111111111ull));
	state.builder.AddFunction(spv::OpIMul, TypeU64(state), result, quad_bits,
	                          ConstantU64(state, 15));
	return result;
}

void EmitSetAttribute(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&       state = ctx.state;
	const auto& exp   = ctx.Export(inst);
	const auto  exec  = ctx.Arg(inst, 1);
	if (state.program.stage == ShaderType::Pixel && exp.vm && state.program.info.pixel_valid_mask &&
	    state.pixel_valid_mask_variable != 0) {
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpSelect, TypeU32(state), value, exec, ConstantU32(state, 1),
		                          ConstantU32(state, 0));
		state.builder.AddFunction(spv::OpStore, state.pixel_valid_mask_variable, value);
	}
	if (exp.kind == IR::ExportTargetKind::Null || exp.en == 0u) {
		return;
	}
	// Skip dormant color exports after their valid mask; MRT1 is reserved for logical alpha.
	if (state.program.stage == ShaderType::Pixel && exp.kind == IR::ExportTargetKind::Mrt &&
	    exp.index != 0 && state.input_info.pixel->alpha_blend_source != ShaderAlphaBlendSource::None) {
		return;
	}
	EmitIfCondition(state, exec, [&]() {
		const auto data = ctx.Arg(inst, 0);
		if (exp.kind == IR::ExportTargetKind::Primitive) {
			if (state.program.stage == ShaderType::Mesh) {
				state.builder.AddFunction(spv::OpStore, MeshPrimitivePointer(state),
				                          ExportRawComponent(ctx, data, 0));
			}
			return;
		}
		if (exp.kind == IR::ExportTargetKind::Position && exp.index != 0) {
			EmitAuxPositionExport(ctx, data, exp);
			return;
		}
		if (exp.kind == IR::ExportTargetKind::MrtZ) {
			if ((exp.en & 1u) != 0u && state.depth_variable != 0) {
				const auto raw = ExportRawComponent(ctx, data, 0);
				const auto f32 = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpBitcast, TypeF32(state), f32, raw);
				state.builder.AddFunction(spv::OpStore, state.depth_variable, f32);
			}
			if ((exp.en & 4u) != 0u && state.sample_mask_variable != 0) {
				const auto raw     = ExportRawComponent(ctx, data, 2);
				const auto value   = state.builder.AllocateId();
				const auto pointer = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpBitcast, TypeI32(state), value, raw);
				state.builder.AddFunction(
				    spv::OpAccessChain, TypePointer(state, spv::StorageClassOutput, TypeI32(state)),
				    pointer, state.sample_mask_variable, ConstantU32(state, 0));
				state.builder.AddFunction(spv::OpStore, pointer, value);
			}
			return;
		}
		const auto variable =
		    state.program.stage == ShaderType::Mesh ? 0u : OutputVariableForExport(state, exp);
		if (state.program.stage != ShaderType::Mesh && variable == 0) {
			return;
		}
		const auto vector_type = MrtOutputMode(state, exp) != 0u ? MrtOutputType(state, exp.index)
		                                                         : TypeF32Vector(state, 4);
		auto       value       = ExportVector(ctx, data, exp, vector_type);
		// `debug.capy.export_nan_zero 1` (before shaders compile): pixel color exports write 0 for
		// NaN and infinite components (tells NaNs trapped in temporal buffers apart).
		static Common::DebugFlags::CachedValue export_nan_zero("debug.capy.export_nan_zero", 0);
		if (export_nan_zero.Get() != 0 && state.program.stage == ShaderType::Pixel &&
		    exp.kind == IR::ExportTargetKind::Mrt && vector_type == TypeF32Vector(state, 4)) {
			const auto bool4 = TypeBoolVector(state, 4);
			const auto nan   = state.builder.AllocateId();
			const auto inf   = state.builder.AllocateId();
			const auto bad   = state.builder.AllocateId();
			const auto zero  = state.builder.AllocateId();
			const auto clean = state.builder.AllocateId();
			const auto z     = ConstantF32Value(state, 0.0f);
			state.builder.AddFunction(spv::OpIsNan, bool4, nan, value);
			state.builder.AddFunction(spv::OpIsInf, bool4, inf, value);
			state.builder.AddFunction(spv::OpLogicalOr, bool4, bad, nan, inf);
			state.builder.AddFunction(spv::OpCompositeConstruct, vector_type, zero, z, z, z, z);
			state.builder.AddFunction(spv::OpSelect, vector_type, clean, bad, zero, value);
			value = clean;
		}
		if (state.program.stage == ShaderType::Pixel && exp.kind == IR::ExportTargetKind::Mrt &&
		    exp.index == 0 && vector_type == TypeF32Vector(state, 4) &&
		    state.input_info.pixel->alpha_blend_source != ShaderAlphaBlendSource::None) {
			// Broadcast logical alpha before swizzling the primary output.
			const auto blend_output =
			    OutputVariableForExport(state, {.kind = IR::ExportTargetKind::Mrt, .index = 1});
			if (blend_output != 0) {
				auto alpha = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpVectorShuffle, vector_type, alpha, value, value,
				                          3u, 3u, 3u, 3u);
				uint32_t alpha_factor = 0;
				switch (state.input_info.pixel->alpha_blend_source) {
					case ShaderAlphaBlendSource::SourceAlphaOne:
						alpha_factor = ConstantF32Value(state, 1.0f);
						break;
					case ShaderAlphaBlendSource::SourceAlphaZero:
						alpha_factor = ConstantF32Value(state, 0.0f);
						break;
					default: break;
				}
				if (alpha_factor != 0) {
					const auto mapping = state.input_info.pixel->target_export_mapping[0];
					for (uint32_t component = 0; component < 4; component++) {
						if (mapping.Map(component) != 3u) continue;
						const auto factors = state.builder.AllocateId();
						state.builder.AddFunction(spv::OpCompositeInsert, vector_type, factors,
						                          alpha_factor, alpha, component);
						alpha = factors;
						break;
					}
				}
				state.builder.AddFunction(spv::OpStore, blend_output, alpha);
			}
		}
		if (state.program.stage == ShaderType::Pixel && exp.kind == IR::ExportTargetKind::Mrt &&
		    exp.index < state.input_info.pixel->target_export_mapping.size()) {
			const auto mapping = state.input_info.pixel->target_export_mapping[exp.index];
			if (!mapping.IsIdentity()) {
				const auto mapped = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpVectorShuffle, vector_type, mapped, value, value,
				                          mapping.Map(0), mapping.Map(1), mapping.Map(2),
				                          mapping.Map(3));
				value = mapped;
			}
		}
		if (exp.kind == IR::ExportTargetKind::Position &&
		    state.input_info.vertex->clip_space.enabled) {
			value = ConvertPositionToClipSpace(state, value);
		}
		if (exp.kind == IR::ExportTargetKind::Position && state.user_clip_planes != 0) {
			EmitUserClipDistances(state, value);
		}
		if (state.program.stage == ShaderType::Mesh) {
			const auto kind = exp.kind == IR::ExportTargetKind::Position
			                      ? IR::StageOutputKind::Position
			                      : IR::StageOutputKind::Parameter;
			state.builder.AddFunction(spv::OpStore, MeshOutputPointer(state, kind, exp.index),
			                          value);
		} else if (exp.kind == IR::ExportTargetKind::Position) {
			if (state.invalid_position_clip_distance != UINT32_MAX) {
				const auto zero = state.builder.Constant(spv::OpConstantNull, TypeF32Vector(state, 4));
				const auto equal = state.builder.AllocateId();
				const auto invalid = state.builder.AllocateId();
				const auto distance = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpFOrdEqual, TypeBoolVector(state, 4), equal,
				                          value, zero);
				state.builder.AddFunction(spv::OpAll, TypeBool(state), invalid, equal);
				// Zero at valid vertices makes a primitive containing an invalid position
				// collapse to its remaining edge, before the undefined 0/0 perspective divide.
				state.builder.AddFunction(spv::OpSelect, TypeF32(state), distance, invalid,
				                          ConstantF32Value(state, -1.0f),
				                          ConstantF32Value(state, 0.0f));
				state.builder.AddFunction(spv::OpStore,
				                          DistancePointer(state, IR::StageOutputKind::ClipDistance,
				                                          state.invalid_position_clip_distance),
				                          distance);
				static std::atomic_bool logged = false;
				if (!logged.exchange(true, std::memory_order_relaxed)) {
					Log::WriteToConsoleAndLog(
					    "Shader: emitted zero-position clip guard\n");
				}
			}
			const auto pointer = state.builder.AllocateId();
			state.builder.AddFunction(
			    spv::OpAccessChain,
			    TypePointer(state, spv::StorageClassOutput, TypeF32Vector(state, 4)), pointer,
			    variable, ConstantU32(state, 0));
			state.builder.AddFunction(spv::OpStore, pointer, value);
		} else {
			state.builder.AddFunction(spv::OpStore, variable, value);
		}
	});
}

uint32_t EmitIdentity(ValueEmitContext&, uint32_t value) {
	return value;
}

void EmitVoid(ValueEmitContext&) {}

void EmitStoreCompletion(EmitterState& state) {
	state.builder.AddFunction(
	    spv::OpControlBarrier, ConstantU32(state, spv::ScopeSubgroup),
	    ConstantU32(state, spv::ScopeDevice),
	    ConstantU32(state, spv::MemorySemanticsReleaseMask | spv::MemorySemanticsUniformMemoryMask |
	                          spv::MemorySemanticsImageMemoryMask));
}

void EmitSharedOrderFence(EmitterState& state) {
	const auto memory = state.lds_storage_class == spv::StorageClassStorageBuffer
	                        ? spv::MemorySemanticsUniformMemoryMask
	                        : spv::MemorySemanticsWorkgroupMemoryMask;
	const auto wave   = ConstantU32(state, spv::ScopeSubgroup);
	state.builder.RequireCapability(spv::CapabilityGroupNonUniform);
	state.builder.AddFunction(
	    spv::OpControlBarrier, wave, wave,
	    ConstantU32(state, spv::MemorySemanticsAcquireReleaseMask | memory));
}

void EmitBarrier(EmitterState& state) {
	const auto tessellation = state.program.stage == ShaderType::TessellationControl;
	if (!tessellation && ShaderWorkgroupInput(state.program.stage, state.input_info) == nullptr) {
		// Independent graphics invocations have no native workgroup left to synchronize.
		return;
	}
	const auto memory_scope = tessellation ? spv::ScopeInvocation : spv::ScopeWorkgroup;
	auto memory = state.lds_storage_class == spv::StorageClassStorageBuffer
	                  ? spv::MemorySemanticsUniformMemoryMask
	                  : spv::MemorySemanticsWorkgroupMemoryMask;
	// Shaders read other waves' buffer and image stores with plain loads right after S_BARRIER.
	const auto written = [](const auto& resource) { return resource.written; };
	if (std::ranges::any_of(state.program.info.buffers, written) ||
	    std::ranges::any_of(state.program.info.images, written)) {
		memory = memory | spv::MemorySemanticsUniformMemoryMask |
		         spv::MemorySemanticsImageMemoryMask;
	}
	const auto semantics = tessellation ? spv::MemorySemanticsMaskNone
	                                    : spv::MemorySemanticsAcquireReleaseMask | memory;
	state.builder.AddFunction(spv::OpControlBarrier, ConstantU32(state, spv::ScopeWorkgroup),
	                          ConstantU32(state, memory_scope), ConstantU32(state, semantics));
}

uint32_t EmitLaneId(EmitterState& state) {
	if (state.program.stage == ShaderType::TessellationControl) {
		return EmitBuiltinU32(state, IR::StageInputKind::InvocationId, 0);
	}
	// The guest lane within its own wave32 (V_MBCNT, lane-mask bits).
	const auto lane = EmitSubgroupLocalInvocationId(state);
	return state.wave32_wide ? EmitAndConstant(state, lane, 31) : lane;
}

uint32_t EmitMeshDrawParameter(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state  = ctx.state;
	const auto result = state.builder.AllocateId();
	const auto index  = inst.Arg(0).U32();
	if (state.program.stage != ShaderType::Mesh || index >= IR::PushData::MeshDrawDwordCount) {
		ctx.Fail(inst, "invalid mesh draw parameter");
	}
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypePushConstantElementPointer(state), pointer,
	                          state.push_constant_variable, ConstantU32(state, 0),
	                          ConstantU32(state, index));
	state.builder.AddFunction(spv::OpLoad, TypeU32(state), result, pointer);
	return result;
}

uint32_t EmitGetUserData(EmitterState& state, IR::ScalarReg reg) {

	uint32_t dword = 0;
	if (!UserDataDwordIndex(state, reg, dword)) {
		return ConstantU32(state, 0);
	} else {
		return EmitShaderDataDwordLoad(state, dword);
	}
}

uint32_t EmitGetBuiltin(ValueEmitContext& ctx, IR::Value kind, IR::Value index) {
	return EmitBuiltinU32(ctx.state, static_cast<IR::StageInputKind>(kind.U32()), index.U32());
}

uint32_t EmitGetDispatchThreadExtent(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto start = ctx.state.program.bindings.dispatch_thread_dword;
	if (start == IR::PushData::NoStart || !inst.Arg(0).IsImmediate() || inst.Arg(0).U32() >= 3u) {
		ctx.Fail(inst, "invalid dispatch thread extent");
	}
	return EmitShaderDataDwordLoad(ctx.state, start + inst.Arg(0).U32());
}

uint32_t EmitUndefU1(EmitterState& state, const IR::Inst& inst) {
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpUndef, TypeId(state, inst.GetType()), result);
	return result;
}

uint32_t EmitDppMoveU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state    = ctx.state;
	const auto flags    = inst.Flags<IR::DppMoveFlags>();
	if (QuadPermReadsHelpers(state, flags)) {
		const auto moved = EmitQuadPermRead(state, ctx.Arg(inst, 0), TypeU32(state), flags.control);
		if (flags.fetch_inactive) {
			return moved;
		}
		return Select(state, TypeU32(state),
		              EmitQuadPermRead(state, ctx.Arg(inst, 1), TypeBool(state), flags.control),
		              moved, ConstantU32(state, 0));
	}
	const auto target   = EmitDppTargetLane(state, flags);
	const auto shuffled = ctx.Shuffle(inst, 0, target.lane);
	if (flags.fetch_inactive) {
		return shuffled;
	}
	const auto ballot        = ctx.Ballot(inst.Arg(1));
	const auto source_active = EmitBallotLaneActiveBool(state, ballot, target.lane);
	const auto can_fetch     = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLogicalAnd, TypeBool(state), can_fetch, target.valid,
	                          source_active);
	return EmitNative<spv::OpSelect, IR::Type::U32>(ctx.state, can_fetch, shuffled,
	                                                ConstantU32(state, 0));
}

uint32_t EmitDppUpdateU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto flags = inst.Flags<IR::DppMoveFlags>();
	const auto write = EmitDppWriteCondition(ctx, flags, ctx.Arg(inst, 2));
	return EmitNative<spv::OpSelect, IR::Type::U32>(ctx.state, write, ctx.Arg(inst, 0),
	                                                ctx.Arg(inst, 1));
}

uint32_t EmitConditionRef(ValueEmitContext& ctx, const IR::Inst& inst) {
	// Scalar branches include lanes disabled by EXEC, which the branch body may restore.
	if (ctx.other_half != nullptr && ctx.half != 0) return ctx.other_half->Def(IR::Value(const_cast<IR::Inst*>(&inst)));
	const auto kind = inst.Flags<CFG::BranchCondition>();
	if (kind == CFG::BranchCondition::ScalarInstruction) return ctx.Arg(inst, 0);
	const bool zero = kind == CFG::BranchCondition::ExecZero ||
	                  kind == CFG::BranchCondition::VccZero || kind == CFG::BranchCondition::SccZero;
	// A wave32 votes only among the lanes of its own guest wave.
	const auto ballot = EmitWave32LocalBallot(ctx.state, ctx.Ballot(inst.Arg(0)));
	const auto reference = zero ? EmitWave32LocalBallot(ctx.state, ctx.Ballot(IR::Value(true)))
	                            : ConstantU32CompositeZero(ctx.state, 4);
	const auto compare = Binary(ctx.state, zero ? spv::OpIEqual : spv::OpINotEqual,
	                            TypeBoolVector(ctx.state, 4), ballot, reference);
	return Unary(ctx.state, zero ? spv::OpAll : spv::OpAny, TypeBool(ctx.state), compare);
}

// Guest masks (EXEC, VCC): a wave32 takes the word of its own guest wave.
uint32_t EmitBallot(ValueEmitContext& ctx, IR::Value predicate) {
	return EmitWave32LocalBallot(ctx.state, ctx.Ballot(predicate));
}

uint32_t EmitLiveMask(EmitterState& state) {
	const auto helper =
	    EmitNative<spv::OpLoad, IR::Type::U1>(state, state.helper_invocation_variable);
	return EmitWave32LocalBallot(state, EmitSubgroupBallot(state, EmitLogicalNotBool(state, helper)));
}

// The lane is the same for the whole subgroup, so a broadcast reads it. The stock Adreno compiler
// rejects some compute pipelines with OpGroupNonUniformShuffle here ("Failed to link shaders").
// `debug.capy.first_lane_broadcast` (read when shaders compile): 0 always shuffles, 1 broadcasts
// only when EXEC is known to be full, 2 (default) also from a computed lane.
uint32_t EmitReadFirstLane(ValueEmitContext& ctx, const IR::Inst& inst) {
	static Common::DebugFlags::CachedValue broadcast("debug.capy.first_lane_broadcast", 2);
	auto&      state = ctx.state;
	const auto exec  = inst.Arg(1);
	// Only while one host subgroup is one guest wave.
	const bool whole_subgroup =
	    ctx.other_half == nullptr && !state.single_lane && !state.wave32_wide;
	if (whole_subgroup && broadcast.Get() != 0 && exec.IsImmediate() && exec.U1()) {
		const auto type   = TypeId(state, inst.Arg(0).GetType());
		const auto value  = ctx.Arg(inst, 0);
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpGroupNonUniformBroadcastFirst, type, result,
		                          ConstantU32(state, spv::ScopeSubgroup), value);
		return result;
	}
	const auto ballot = EmitWave32LocalBallot(state, ctx.Ballot(exec));
	const auto lane   = EmitWave32HostLane(state, ctx.FirstLane(ballot));
	if (whole_subgroup && broadcast.Get() >= 2 && g_host_features.broadcast_dynamic_id) {
		const auto type   = TypeId(state, inst.Arg(0).GetType());
		const auto value  = ctx.Arg(inst, 0);
		const auto result = state.builder.AllocateId();
		// Before SPIR-V 1.5 the lane had to be a constant.
		state.builder.RequireVersion(0x00010500u);
		state.builder.AddFunction(spv::OpGroupNonUniformBroadcast, type, result,
		                          ConstantU32(state, spv::ScopeSubgroup), value, lane);
		return result;
	}
	return ctx.Shuffle(inst, 0, lane);
}

// Lane operands are guest lanes of the caller's wave.
uint32_t EmitReadLane(ValueEmitContext& ctx, const IR::Inst& inst) {
	return ctx.Shuffle(inst, 0, EmitWave32HostLane(ctx.state, ctx.Arg(inst, 1)));
}

uint32_t EmitWriteLane(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state = ctx.state;
	const auto hit   = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpIEqual, TypeBool(state), hit,
	                          EmitSubgroupLocalInvocationId(state),
	                          EmitWave32HostLane(state, ctx.Arg(inst, 2)));
	return EmitNative<spv::OpSelect, IR::Type::U32>(ctx.state, hit, ctx.Arg(inst, 1),
	                                                ctx.Arg(inst, 0));
}

uint32_t EmitPermlane16U32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state    = ctx.state;
	const auto flags    = inst.Flags<IR::PermlaneFlags>();
	const auto subid    = EmitSubgroupLocalInvocationId(state);
	const auto row      = state.builder.AllocateId();
	const auto lane     = state.builder.AllocateId();
	const auto lane8    = state.builder.AllocateId();
	const auto shift    = state.builder.AllocateId();
	const auto upper    = state.builder.AllocateId();
	const auto selected = state.builder.AllocateId();
	const auto shifted  = state.builder.AllocateId();
	const auto index    = state.builder.AllocateId();
	const auto target   = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpBitwiseAnd, TypeU32(state), row, subid,
	                          ConstantU32(state, 0xfffffff0u));
	const auto row_value =
	    flags.x16 ? Binary(state, spv::OpBitwiseXor, TypeU32(state), row, ConstantU32(state, 16))
		          : row;
	state.builder.AddFunction(spv::OpBitwiseAnd, TypeU32(state), lane, subid,
	                          ConstantU32(state, 15));
	state.builder.AddFunction(spv::OpBitwiseAnd, TypeU32(state), lane8, lane,
	                          ConstantU32(state, 7));
	state.builder.AddFunction(spv::OpShiftLeftLogical, TypeU32(state), shift, lane8,
	                          ConstantU32(state, 2));
	state.builder.AddFunction(spv::OpUGreaterThanEqual, TypeBool(state), upper, lane,
	                          ConstantU32(state, 8));
	state.builder.AddFunction(spv::OpSelect, TypeU32(state), selected, upper, ctx.Arg(inst, 2),
	                          ctx.Arg(inst, 1));
	state.builder.AddFunction(spv::OpShiftRightLogical, TypeU32(state), shifted, selected, shift);
	state.builder.AddFunction(spv::OpBitwiseAnd, TypeU32(state), index, shifted,
	                          ConstantU32(state, 15));
	state.builder.AddFunction(spv::OpBitwiseOr, TypeU32(state), target, row_value, index);
	const auto shuffled = ctx.Shuffle(inst, 0, target);
	if (flags.fetch_inactive) {
		return shuffled;
	}
	return Select(state, TypeU32(state), EmitSourceLaneActive(ctx, ctx.Arg(inst, 3), target),
	              shuffled, ctx.Arg(inst, 4));
}

uint32_t EmitGetAttribute(ValueEmitContext& ctx, const IR::Inst& inst) {
	return EmitAttribute(ctx.state, inst.Arg(0).U32(), inst.Arg(1).U32());
}

uint32_t EmitGetAttributeF16(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto attr = inst.Arg(0).U32();
	return EmitPixelAttribute(ctx.state, *InputBindingForParameter(ctx.state, attr), attr,
	                          inst.Arg(1).U32(), inst.Arg(2).U32());
}

uint32_t EmitGetInterpolationParameter(ValueEmitContext& ctx, const IR::Inst& inst) {
	return EmitInterpolationParameter(ctx, inst.Arg(0).U32(), inst.Arg(1).U32(), inst.Arg(2).U32());
}

uint32_t EmitGetShaderBase(ValueEmitContext& ctx) {
	// Guest S_GETPC values stay shader-relative in SPIR-V, matching the runtime ABI. The
	// runtime descriptor evaluator supplies the mapped shader base for host-side planning.
	return ctx.Def(IR::Value(uint64_t {0}));
}

uint32_t EmitReadRealtimeClock(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state  = ctx.state;
	const auto period = g_host_features.device_clock_period_ps;
	if (period == 0u) {
		ctx.Fail(inst, "requires shaderDeviceClock or shaderSubgroupClock");
	}
	state.builder.RequireExtension("SPV_KHR_shader_clock");
	state.builder.RequireCapability(spv::CapabilityShaderClockKHR);
	// A device with shaderSubgroupClock only reads the Subgroup scope (KytyPS5 pull request #2666).
	const auto scope = g_host_features.subgroup_clock ? spv::ScopeSubgroup : spv::ScopeDevice;
	const auto clock = Unary(state, spv::OpReadClockKHR, TypeU64(state),
	                         ConstantU32(state, static_cast<uint32_t>(scope)));
	// S_MEMREALTIME counts at 100 MHz. Divide the host clock by its rate over 100 MHz, rounded:
	// 1 GHz by 10; under 150 MHz stays. The high word of clock * ceil(2^64 / divisor) is the
	// quotient or one above it, without a 64-bit division.
	const uint32_t divisor = (10000u + period / 2u) / period;
	if (divisor <= 1u) {
		return clock;
	}
	const auto u64     = TypeU64(state);
	const auto pair    = state.builder.Type(spv::OpTypeStruct, u64, u64);
	const auto magic   = ConstantU64(state, ~uint64_t {0} / divisor + 1u);
	const auto product = Binary(state, spv::OpUMulExtended, pair, clock, magic);
	return EmitNative<spv::OpCompositeExtract, IR::Type::U64>(state, product, 1u);
}

void EmitUnreachable(ValueEmitContext& ctx, const IR::Inst& inst) {
	ctx.Fail(inst, "must be lowered before SPIR-V emission");
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter
