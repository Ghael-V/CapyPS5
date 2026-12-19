// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"

#include "common/assert.h"
#include "common/debugFlags.h"

#include <algorithm>
#include <bit>
#include <functional>
#include <optional>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

void EmitKillIfBoolFalse(EmitterState& state, uint32_t active) {
	const auto kill_label  = state.builder.AllocateId();
	const auto merge_label = state.builder.AllocateId();
	const auto inactive    = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLogicalNot, TypeBool(state), inactive, active);
	state.builder.AddFunction(spv::OpSelectionMerge, merge_label, spv::SelectionControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, inactive, kill_label, merge_label);
	EmitLabel(state, kill_label);
	// `debug.capy.kill_mode` (before shaders compile): 0 OpKill, 1 OpTerminateInvocation,
	// 2 OpDemoteToHelperInvocation. Adreno investigation of lost late depth writes.
	static Common::DebugFlags::CachedValue kill_mode("debug.capy.kill_mode", 0);
	if (kill_mode.Get() == 1) {
		state.builder.RequireExtension("SPV_KHR_terminate_invocation");
		state.builder.AddFunction(spv::OpTerminateInvocation);
	} else if (kill_mode.Get() == 2) {
		state.builder.RequireExtension("SPV_EXT_demote_to_helper_invocation");
		state.builder.RequireCapability(spv::CapabilityDemoteToHelperInvocation);
		state.builder.AddFunction(spv::OpDemoteToHelperInvocation);
		state.builder.AddFunction(spv::OpBranch, merge_label);
	} else {
		state.builder.AddFunction(spv::OpKill);
	}
	EmitLabel(state, merge_label);
}

void EmitKillIfPixelValidMaskInactive(EmitterState& state) {
	// `debug.capy.no_kill 1` (before shaders compile): never discard (diagnosis).
	static Common::DebugFlags::CachedValue no_kill("debug.capy.no_kill", 0);
	if (state.pixel_valid_mask_variable == 0 || no_kill.Get() != 0) {
		return;
	}

	const auto mask_value = state.builder.AllocateId();
	const auto active     = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeU32(state), mask_value,
	                          state.pixel_valid_mask_variable);
	state.builder.AddFunction(spv::OpINotEqual, TypeBool(state), active, mask_value,
	                          ConstantU32(state, 0));
	EmitKillIfBoolFalse(state, active);
}

uint32_t SpillPointerType(ValueEmitContext& ctx, IR::Type type) {
	const auto value_type = TypeId(ctx.state, type);
	return value_type == 0 ? 0 : TypePointer(ctx.state, spv::StorageClassFunction, value_type);
}

struct DeferredPhiPatch {
	DeferredPhi     phi;
	const IR::Inst* instruction = nullptr;
	uint32_t        half        = 0;
};

struct StructuredFunctionState {
	std::unordered_map<const IR::Block*, uint32_t> block_exit_labels;
	std::vector<DeferredPhiPatch>                  deferred_phis;
};

struct DispatcherFunctionState {
	std::array<std::unordered_map<const IR::Inst*, uint32_t>, 2> spills;
	uint32_t                                      header_label       = 0;
	uint32_t                                      select_label       = 0;
	uint32_t                                      after_switch_label = 0;
	uint32_t                                      continue_label     = 0;
	uint32_t                                      merge_label        = 0;
};

void StoreDispatcherPhiEdge(ValueEmitContext& ctx, const DispatcherFunctionState& dispatcher,
                            const IR::Block* from, const IR::Block* to) {
	if (to == nullptr) {
		return;
	}
	for (const auto& phi: *to) {
		if (phi.GetOpcode() != IR::ValueOpcode::Phi) {
			break;
		}
		for (size_t index = 0; index < phi.NumArgs(); index++) {
			if (phi.PhiBlock(index) == from) {
				ctx.state.builder.AddFunction(spv::OpStore, dispatcher.spills[ctx.half].at(&phi),
				                              ctx.Def(phi.Arg(index)));
				break;
			}
		}
	}
}

void EmitReturn(ValueEmitContext& ctx) {
	FlushBdaFault(ctx.state);
	if (ctx.state.kill_depth_frag_coord != 0) {
		auto&      state   = ctx.state;
		const auto pointer = state.builder.AllocateId();
		const auto depth   = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain,
		                          TypePointer(state, spv::StorageClassInput, TypeF32(state)), pointer,
		                          state.kill_depth_frag_coord, ConstantU32(state, 2));
		state.builder.AddFunction(spv::OpLoad, TypeF32(state), depth, pointer);
		state.builder.AddFunction(spv::OpStore, state.depth_variable, depth);
	}
	EmitKillIfPixelValidMaskInactive(ctx.state);
	ctx.state.builder.AddFunction(spv::OpReturn);
}

// Guest loops that never end (Little Nightmares walks a ray tracing BVH by hand and cycles when
// that BVH is incomplete) hang the host GPU and then the whole device. Every iteration spends one
// unit of a per-invocation budget at the end of the loop's first body block (a return there stays
// inside the loop construct, unlike one in the continue construct) and the invocation returns once
// the budget is spent.
// `setprop debug.capy.loop_cap N` (read when shaders compile) sets the budget; 0 disables it.
constexpr uint32_t MinLoopBudget = 32;

uint32_t LoopCapValue() {
	// Compute dispatches also share DispatchLoopBudget() among their invocations; this cap bounds
	// each invocation of small dispatches and of graphics stages.
	static Common::DebugFlags::CachedValue cap("debug.capy.loop_cap", 1 << 16);
	return static_cast<uint32_t>(std::clamp<int64_t>(cap.Get(), 0, UINT32_MAX));
}

// Initial budget of this invocation: compute dispatches share DispatchLoopBudget() among all
// their invocations, so a full-screen pass where every invocation loops still ends in bounded
// time, while small dispatches keep up to LoopCap() each.
uint32_t EmitInitialLoopBudget(EmitterState& state) {
	// `setprop debug.capy.loop_cap_hash 0x<hash>` with `debug.capy.loop_cap_small N`: that shader
	// alone gets budget N (bisects which shader hangs the GPU; read when shaders compile).
	static Common::DebugFlags::CachedValue cap_hash("debug.capy.loop_cap_hash", 0);
	static Common::DebugFlags::CachedValue cap_small("debug.capy.loop_cap_small", 64);
	// `debug.capy.loop_cap_stage S` (ShaderType number) with `loop_cap_lo`/`loop_cap_hi` (top 32
	// bits of the hash, [lo, hi)): those shaders get `loop_cap_small` (bisection by range).
	static Common::DebugFlags::CachedValue cap_stage("debug.capy.loop_cap_stage", 0);
	static Common::DebugFlags::CachedValue cap_lo("debug.capy.loop_cap_lo", 0);
	static Common::DebugFlags::CachedValue cap_hi("debug.capy.loop_cap_hi", 0x100000000ll);
	const auto top = static_cast<int64_t>(state.program.shader_hash >> 32u);
	const bool by_hash = cap_hash.Get() != 0 && static_cast<uint64_t>(cap_hash.Get()) == state.program.shader_hash;
	const bool by_range = cap_stage.Get() != 0 &&
	                      cap_stage.Get() == static_cast<int64_t>(state.program.stage) &&
	                      top >= cap_lo.Get() && top < cap_hi.Get();
	if (by_hash || by_range) {
		return ConstantU32(state, static_cast<uint32_t>(std::clamp<int64_t>(cap_small.Get(), 1, UINT32_MAX)));
	}
	const auto  cap  = ConstantU32(state, LoopCap());
	const auto* cs   = ShaderWorkgroupInput(state.program.stage, state.input_info);
	const auto  total = DispatchLoopBudget();
	if (cs == nullptr || total == 0 || InputVariableForKind(state, IR::StageInputKind::NumWorkgroups) == 0) {
		return cap;
	}
	const auto f = TypeF32(state);
	const auto to_float = [&](uint32_t value) {
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpConvertUToF, f, result, value);
		return result;
	};
	const auto fmul = [&](uint32_t a, uint32_t b) {
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpFMul, f, result, a, b);
		return result;
	};
	const auto local = std::max(cs->threads_num[0], 1u) * std::max(cs->threads_num[1], 1u) *
	                   std::max(cs->threads_num[2], 1u);
	auto invocations = ConstantF32Value(state, static_cast<float>(local));
	for (uint32_t i = 0; i < 3; i++) {
		invocations = fmul(invocations,
		                   to_float(EmitInputComponentU32(state, IR::StageInputKind::NumWorkgroups, i)));
	}
	const auto share = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpFDiv, f, share, ConstantF32Value(state, static_cast<float>(total)), invocations);
	// Clamp in float before converting: the share of a tiny dispatch exceeds 32 bits.
	const auto bounded = [&](uint32_t value, spv::Op compare, float limit) {
		const auto beyond = state.builder.AllocateId();
		state.builder.AddFunction(compare, TypeBool(state), beyond, value, ConstantF32Value(state, limit));
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpSelect, f, result, beyond, ConstantF32Value(state, limit), value);
		return result;
	};
	const auto clamped = bounded(bounded(share, spv::OpFOrdGreaterThan, static_cast<float>(LoopCap())),
	                             spv::OpFOrdLessThan, static_cast<float>(MinLoopBudget));
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpConvertFToU, TypeU32(state), result, clamped);
	return result;
}

void EmitLoopBudget(ValueEmitContext& ctx) {
	auto& state = ctx.state;
	if (state.loop_budget_variable == 0) return;
	const auto left = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeU32(state), left, state.loop_budget_variable);
	const auto next = EmitBinaryU32(state, spv::OpISub, left, ConstantU32(state, 1));
	state.builder.AddFunction(spv::OpStore, state.loop_budget_variable, next);
	const auto spent = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpIEqual, TypeBool(state), spent, next, ConstantU32(state, 0));
	const auto stop  = state.builder.AllocateId();
	const auto merge = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, spent, stop, merge);
	EmitLabel(state, stop);
	EmitReturn(ctx);
	EmitLabel(state, merge);
}

// Spends one unit like EmitLoopBudget but returns whether the budget is spent instead of
// returning: a loop's continue construct may not hold a return (spirv-val rejects it and the stock
// Adreno compiler then miscompiled God of War Ragnarok's tile classification shaders).
uint32_t EmitLoopBudgetSpent(ValueEmitContext& ctx) {
	auto& state = ctx.state;
	const auto left = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeU32(state), left, state.loop_budget_variable);
	const auto next = EmitBinaryU32(state, spv::OpISub, left, ConstantU32(state, 1));
	state.builder.AddFunction(spv::OpStore, state.loop_budget_variable, next);
	const auto spent = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpIEqual, TypeBool(state), spent, next, ConstantU32(state, 0));
	return spent;
}

// The back edge of a continue block whose budget is spent leaves the loop instead.
void EmitBudgetedBackEdge(ValueEmitContext& ctx, const IR::Block* block, const IR::Block* header,
                          uint32_t spent) {
	auto&       state = ctx.state;
	const auto& term  = block->terminator;
	const auto  condition = ctx.Def(block->Condition());
	const auto  adjusted  = state.builder.AllocateId();
	if (term.true_block == header) {
		const auto stay = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLogicalNot, TypeBool(state), stay, spent);
		state.builder.AddFunction(spv::OpLogicalAnd, TypeBool(state), adjusted, condition, stay);
	} else {
		state.builder.AddFunction(spv::OpLogicalOr, TypeBool(state), adjusted, condition, spent);
	}
	state.builder.AddFunction(spv::OpBranchConditional, adjusted, term.true_block->Definition(),
	                          term.false_block->Definition());
}

// The first block of a loop's body where the budget can be spent: not the header itself, the
// continue block or the header of a nested loop (which spends its own budget).
const IR::Block* LoopBudgetBlock(const IR::Block* header) {
	const auto& term = header->terminator;
	if (!term.loop_header) return nullptr;
	const IR::Block* body = nullptr;
	if (term.kind == CFG::TerminatorKind::Branch) {
		body = term.true_block;
	} else if (term.kind == CFG::TerminatorKind::ConditionalBranch) {
		body = term.true_block != term.merge_block ? term.true_block : term.false_block;
	}
	if (body == nullptr || body == header || body == term.merge_block || body == term.continue_block ||
	    body->terminator.loop_header) {
		return nullptr;
	}
	return body;
}

// Guest compute waves that branch to S_ENDPGM while the other waves of their workgroup go on to
// S_BARRIER: as a plain early return, the later OpControlBarrier is reached by only some
// invocations of the workgroup, which Vulkan leaves undefined (Intel's driver loses the device,
// as Adreno may). Such a wave instead sets a per-invocation flag and runs the rest of the program
// with its guest writes masked, so every invocation reaches each barrier. Only an exit that is
// the merge of the branch's selection is handled, and only when every path from the branch to it
// passes through each barrier block with no loop between them; other exits still leave early.
// Adapted from AnyPS5 (AnyPS5 contributors). `setprop debug.capy.ended_wave_barrier 0` (read
// when shaders compile) restores the early return.
bool WritesGuestState(IR::ValueOpcode opcode) {
	switch (opcode) {
		case IR::ValueOpcode::Reference:
		case IR::ValueOpcode::ReferenceU32:
		case IR::ValueOpcode::Barrier:
		case IR::ValueOpcode::StoreCompletion:
		case IR::ValueOpcode::MeshAllocate:
		case IR::ValueOpcode::SetAttribute:
		case IR::ValueOpcode::SetTessellationAttribute:
		case IR::ValueOpcode::OrderedCountAcquire:
		case IR::ValueOpcode::OrderedCountRelease: return false;
		default: return IR::HasSideEffects(opcode);
	}
}

bool HasBarrier(const IR::Block* block) {
	for (const auto& inst: *block) {
		if (inst.GetOpcode() == IR::ValueOpcode::Barrier) return true;
	}
	return false;
}

// The block returns: a Return terminator, or a branch the structured emitter turns into one.
bool LeavesProgram(const IR::Block* block) {
	const auto& term = block->terminator;
	switch (term.kind) {
		case CFG::TerminatorKind::Branch: return term.true_block == nullptr;
		case CFG::TerminatorKind::ConditionalBranch:
			return term.true_block == nullptr || term.false_block == nullptr;
		case CFG::TerminatorKind::IndirectBranch: return false;
		default: return true;
	}
}

bool EndsProgram(const IR::Block* block) {
	if (block->terminator.kind != CFG::TerminatorKind::Return) return false;
	for (const auto& inst: *block) {
		if (inst.GetOpcode() == IR::ValueOpcode::Barrier || WritesGuestState(inst.GetOpcode())) {
			return false;
		}
	}
	return true;
}

// Whether a path from start reaches stop, or returns, without passing through avoid.
bool LeavesAvoiding(const IR::Block* start, const IR::Block* stop, const IR::Block* avoid) {
	std::vector<const IR::Block*>        pending {start};
	std::unordered_set<const IR::Block*> visited;
	while (!pending.empty()) {
		const auto* block = pending.back();
		pending.pop_back();
		if (block == avoid || !visited.insert(block).second) continue;
		if (block == stop || LeavesProgram(block)) return true;
		for (const auto* next: block->ImmSuccessors()) {
			if (next != nullptr) pending.push_back(next);
		}
	}
	return false;
}

bool EveryPathMeetsBarriersBefore(const IR::Block* start, const IR::Block* stop) {
	std::vector<const IR::Block*>        pending {start};
	std::unordered_set<const IR::Block*> visited;
	std::vector<const IR::Block*>        barriers;
	while (!pending.empty()) {
		const auto* block = pending.back();
		pending.pop_back();
		if (block == stop || !visited.insert(block).second) continue;
		if (block->terminator.loop_header ||
		    block->terminator.kind == CFG::TerminatorKind::IndirectBranch) {
			return false;
		}
		if (HasBarrier(block)) barriers.push_back(block);
		for (const auto* next: block->ImmSuccessors()) {
			if (next != nullptr) pending.push_back(next);
		}
	}
	return !barriers.empty() && std::ranges::none_of(barriers, [&](const IR::Block* barrier) {
		return LeavesAvoiding(start, stop, barrier);
	});
}

bool KeepsEndedWave(const IR::Block* block) {
	const auto& term = block->terminator;
	if (term.kind != CFG::TerminatorKind::ConditionalBranch || term.loop_header ||
	    term.merge_block == nullptr || term.true_block == nullptr || term.false_block == nullptr ||
	    term.true_block == term.false_block || block->Condition().IsEmpty()) {
		return false;
	}
	const bool true_ends = term.true_block == term.merge_block;
	if (true_ends == (term.false_block == term.merge_block) || !EndsProgram(term.merge_block)) {
		return false;
	}
	return EveryPathMeetsBarriersBefore(true_ends ? term.false_block : term.true_block,
	                                    term.merge_block);
}

bool EndedWavesMayStay(const EmitterState& state) {
	static Common::DebugFlags::CachedValue enabled("debug.capy.ended_wave_barrier", 1);
	const auto& program = state.program;
	const auto* workgroup = ShaderWorkgroupInput(program.stage, state.input_info);
	if (enabled.Get() == 0 || program.stage != ShaderType::Compute || workgroup == nullptr ||
	    program.dispatcher_fallback || program.info.ordered_count) {
		return false;
	}
	const auto threads = std::max(workgroup->threads_num[0], 1u) *
	                     std::max(workgroup->threads_num[1], 1u) *
	                     std::max(workgroup->threads_num[2], 1u);
	if (threads <= program.wave_size) return false;
	bool kept = false;
	for (const auto* block: program.blocks) {
		for (const auto& inst: *block) {
			// A masked write that returns a value merges it with zero (EmitUnlessWaveEnded).
			const auto type = inst.GetType();
			if (WritesGuestState(inst.GetOpcode()) && type != IR::Type::Void &&
			    type != IR::Type::U32 && type != IR::Type::U64) {
				return false;
			}
		}
		kept = kept || KeepsEndedWave(block);
	}
	return kept;
}

void EmitStructuredTerminator(ValueEmitContext& ctx, const IR::Block* block) {
	const auto& term       = block->terminator;
	const auto  emit_merge = [&]() {
		if (term.loop_header) {
			const auto* merge = term.merge_block;
			const auto* cont  = term.continue_block;
			if (merge != nullptr && cont != nullptr) {
				ctx.state.builder.AddFunction(spv::OpLoopMerge, merge->Definition(),
				                              cont->Definition(), spv::LoopControlMaskNone);
			}
		} else if (term.kind == CFG::TerminatorKind::ConditionalBranch &&
		           term.merge_block != nullptr) {
			ctx.state.builder.AddFunction(spv::OpSelectionMerge, term.merge_block->Definition(),
			                              spv::SelectionControlMaskNone);
		}
	};

	switch (term.kind) {
		case CFG::TerminatorKind::Branch: {
			const auto* target = term.true_block;
			if (target == nullptr) {
				EmitReturn(ctx);
				return;
			}
			emit_merge();
			ctx.state.builder.AddFunction(spv::OpBranch, target->Definition());
			return;
		}
		case CFG::TerminatorKind::ConditionalBranch: {
			const auto* true_block  = term.true_block;
			const auto* false_block = term.false_block;
			if (true_block == nullptr || false_block == nullptr) {
				EmitReturn(ctx);
				return;
			}
			const auto condition = ctx.Def(block->Condition());
			if (ctx.state.ended_wave_variable != 0 && KeepsEndedWave(block)) {
				// The wave that leaves records it and takes the body with everyone else.
				auto&      state     = ctx.state;
				const bool true_ends = true_block == term.merge_block;
				const auto leaves =
				    true_ends ? condition : Unary(state, spv::OpLogicalNot, TypeBool(state), condition);
				const auto ended = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpLoad, TypeBool(state), ended, state.ended_wave_variable);
				state.builder.AddFunction(spv::OpStore, state.ended_wave_variable,
				                          Binary(state, spv::OpLogicalOr, TypeBool(state), ended, leaves));
				emit_merge();
				state.builder.AddFunction(spv::OpBranchConditional, ConstantBool(state, true),
				                          (true_ends ? false_block : true_block)->Definition(),
				                          term.merge_block->Definition());
				return;
			}
			emit_merge();
			ctx.state.builder.AddFunction(spv::OpBranchConditional, condition,
			                              true_block->Definition(), false_block->Definition());
			return;
		}
		default: EmitReturn(ctx); return;
	}
}

void EmitDispatcherTarget(ValueEmitContext& ctx, const DispatcherFunctionState& dispatcher,
                          const IR::Block* from, const IR::Block* block) {
	if (block != nullptr) {
		StoreDispatcherPhiEdge(ctx, dispatcher, from, block);
		if (ctx.other_half != nullptr) {
			StoreDispatcherPhiEdge(*ctx.other_half, dispatcher, from, block);
		}
	}
}

uint32_t EmitDispatcherNextPc(ValueEmitContext& ctx, const DispatcherFunctionState& dispatcher,
                              const IR::Block* block) {
	const auto& term = block->terminator;
	switch (term.kind) {
		case CFG::TerminatorKind::Branch:
			EmitDispatcherTarget(ctx, dispatcher, block, term.true_block);
			return ConstantU32(ctx.state, term.true_block->id);
		case CFG::TerminatorKind::ConditionalBranch: {
			EmitDispatcherTarget(ctx, dispatcher, block, term.true_block);
			EmitDispatcherTarget(ctx, dispatcher, block, term.false_block);
			const auto selected = ctx.state.builder.AllocateId();
			ctx.state.builder.AddFunction(spv::OpSelect, TypeU32(ctx.state), selected,
			                              ctx.Def(block->Condition()),
			                              ConstantU32(ctx.state, term.true_block->id),
			                              ConstantU32(ctx.state, term.false_block->id));
			return selected;
		}
		case CFG::TerminatorKind::IndirectBranch: {
			for (const auto* target: block->ImmSuccessors()) {
				EmitDispatcherTarget(ctx, dispatcher, block, target);
			}
			uint32_t selected = ConstantU32(ctx.state, UINT32_MAX);
			const auto selector = ctx.Def(block->IndirectTarget());
			for (const auto& branch: term.cases) {
				const auto match = ctx.state.builder.AllocateId();
				const auto next  = ctx.state.builder.AllocateId();
				ctx.state.builder.AddFunction(spv::OpIEqual, TypeBool(ctx.state), match, selector,
				                              ConstantU32(ctx.state, branch.value));
				ctx.state.builder.AddFunction(spv::OpSelect, TypeU32(ctx.state), next, match,
				                              ConstantU32(ctx.state, branch.target->id), selected);
				selected = next;
			}
			return selected;
		}
		default: return ConstantU32(ctx.state, UINT32_MAX);
	}
}

template <typename T>
decltype(auto) Arg(ValueEmitContext& ctx, const IR::Inst& inst, size_t index) {
	if constexpr (std::is_same_v<T, const IR::Inst&>) {
		return inst;
	} else if constexpr (std::is_same_v<T, IR::Value>) {
		return inst.Arg(index);
	} else if constexpr (std::is_same_v<T, IR::ScalarReg>) {
		return inst.Arg(index).ScalarRegister();
	} else {
		static_assert(std::is_same_v<T, uint32_t>);
		return ctx.Def(inst.Arg(index));
	}
}

template <typename Context, typename Return, typename... Args>
void Invoke(Return (*emit)(Context&, Args...), ValueEmitContext& ctx, const IR::Inst& inst) {
	// A full instruction keeps metadata and predicated/lane operand loads lazy.
	static_assert(std::is_same_v<Context, ValueEmitContext> ||
	              std::is_same_v<Context, EmitterState>);
	auto& context = [&]() -> Context& {
		if constexpr (std::is_same_v<Context, EmitterState>)
			return ctx.state;
		else
			return ctx;
	}();
	constexpr bool has_inst = (std::is_same_v<Args, const IR::Inst&> || ...);
	[&]<size_t... I>(std::index_sequence<I...>) {
		static_assert(((!std::is_same_v<Args, const IR::Inst&> || I == 0) && ...));
		const auto call = [&] {
			return emit(context, Arg<Args>(ctx, inst, I - (has_inst && I != 0))...);
		};
		if constexpr (std::is_void_v<Return>) {
			call();
		} else {
			static_assert(std::is_same_v<Return, uint32_t>);
			ctx.Define(inst, call());
		}
	}(std::index_sequence_for<Args...> {});
}

void EmitDirectInstruction(ValueEmitContext& ctx, const IR::Inst& inst) {
	using Op = IR::ValueOpcode;
	const auto op = inst.GetOpcode();
	if (ctx.half != 0 &&
	    (op == Op::Ballot || op == Op::ReadFirstLane || op == Op::ReadConstBuffer ||
	     op == Op::ReadRealtimeClock ||
	     (op == Op::LoadAddressU32 && ctx.Memory(inst).kind == IR::ResourceKind::ScalarAddress))) {
		// Whole-wave results, clocks and SMEM loads (SGPR operands, no EXEC) match in both halves.
		ctx.Define(inst, ctx.other_half->Result(inst));
		return;
	}
	switch (op) {
#define VALUE_OPCODE(name, ...)                                                                    \
	case IR::ValueOpcode::name: return Invoke(Emit##name, ctx, inst);
#include "graphics/shader/recompiler/ir/opcodes/ValueOpcodes.inc"
#undef VALUE_OPCODE
		default: ctx.Fail(inst, "has no direct SPIR-V emitter");
	}
}

void EmitStructuredInstruction(ValueEmitContext& ctx, StructuredFunctionState& structured,
                               const IR::Inst& inst) {
	if (inst.GetOpcode() == IR::ValueOpcode::Phi) {
		const auto type = TypeId(ctx.state, inst.GetType());
		if (type == 0 || inst.NumArgs() == 0) {
			ctx.Fail(inst, "has no native SPIR-V representation");
		}
		for (size_t index = 0; index < inst.NumArgs(); index++) {
			const auto* predecessor = inst.PhiBlock(index);
			if (predecessor == nullptr || predecessor->Definition() == 0) {
				ctx.Fail(inst, "has a predecessor outside the structured function");
			}
		}
		structured.deferred_phis.push_back(
		    {ctx.state.builder.AddDeferredPhi(type, ctx.Result(inst), inst.NumArgs()), &inst,
		     ctx.half});
		return;
	}
	EmitDirectInstruction(ctx, inst);
}

// A guest write that an ended wave (ended_wave_variable) skips; a value it returns reads as zero.
void EmitUnlessWaveEnded(ValueEmitContext& ctx, StructuredFunctionState& structured,
                         const IR::Inst& inst) {
	auto&      state  = ctx.state;
	const auto ended  = state.builder.AllocateId();
	const auto header = state.current_label;
	const auto body   = state.builder.AllocateId();
	const auto merge  = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeBool(state), ended, state.ended_wave_variable);
	state.builder.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, ended, merge, body);
	EmitLabel(state, body);
	// The result is defined at the merge: drop an id allocated earlier so the emitter defines its
	// own inside the body, and copy the merged value into the earlier id afterwards.
	const auto previous = inst.Definition(ctx.half);
	inst.SetDefinition(ctx.half, 0);
	EmitStructuredInstruction(ctx, structured, inst);
	const auto inner     = inst.Definition(ctx.half);
	const auto body_exit = state.current_label;
	state.builder.AddFunction(spv::OpBranch, merge);
	EmitLabel(state, merge);
	const auto type = inst.GetType();
	if (type == IR::Type::Void || inner == 0) {
		inst.SetDefinition(ctx.half, previous);
		return;
	}
	const auto skipped = type == IR::Type::U64 ? ConstantU64(state, 0) : ConstantU32(state, 0);
	const auto merged  = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpPhi, TypeId(state, type), merged, inner, body_exit, skipped,
	                          header);
	inst.SetDefinition(ctx.half, previous);
	ctx.Define(inst, merged);
}

void EmitDispatcherInstruction(ValueEmitContext& ctx, const DispatcherFunctionState& dispatcher,
                               const IR::Inst& inst) {
	if (inst.GetOpcode() == IR::ValueOpcode::Phi) {
		const auto type = TypeId(ctx.state, inst.GetType());
		if (type == 0) {
			ctx.Fail(inst, "cannot be loaded by the dispatcher");
		}
		ctx.state.builder.AddFunction(spv::OpLoad, type, ctx.Result(inst),
		                              dispatcher.spills[ctx.half].at(&inst));
		return;
	}
	EmitDirectInstruction(ctx, inst);
	if (const auto found = dispatcher.spills[ctx.half].find(&inst);
	    found != dispatcher.spills[ctx.half].end()) {
		ctx.state.builder.AddFunction(spv::OpStore, found->second,
		                              ctx.Def(IR::Value(const_cast<IR::Inst*>(&inst))));
	}
}

// A guest wave runs in lockstep: a lane may read shared memory another lane of its wave wrote
// without S_BARRIER. SPIR-V does not order the lanes, so a read after a write and a write after any
// access get a fence for the wave in front. Atomics count as writes.
std::unordered_set<const IR::Inst*> FindSharedOrderFences(const IR::Program& program) {
	constexpr uint32_t Read = 1, Write = 2;

	std::unordered_set<const IR::Inst*>            fences;
	std::unordered_map<const IR::Block*, uint32_t> last_accesses;

	const auto access_of = [&](const IR::Inst& inst) {
		const auto shared  = IR::SharedAccessOf(inst.GetOpcode());
		const auto address = IR::AddressOpcodeInfoOf(inst.GetOpcode()).access;
		if (shared == IR::SharedAccess::None && address == IR::AddressAccess::None) {
			return 0u;
		}
		const auto kind = program.memory_info.at(inst.Flags<IR::MemoryFlags>().index).kind;
		if (kind != IR::ResourceKind::Lds && kind != IR::ResourceKind::FlatLocal) {
			return 0u;
		}
		const bool read = shared == IR::SharedAccess::Read || address == IR::AddressAccess::Read;
		return read ? Read : Write;
	};
	for (bool changed = true; changed;) {
		changed = false;
		for (const auto* block: program.blocks) {
			uint32_t last = 0;
			for (const auto* predecessor: block->ImmPredecessors()) {
				last |= last_accesses[predecessor];
			}
			for (const auto& inst: *block) {
				if (inst.GetOpcode() == IR::ValueOpcode::Barrier) {
					last = 0;
				}
				const auto access = access_of(inst);
				if (access == 0) {
					continue;
				}
				if (((last | access) & Write) != 0 && last != 0) {
					fences.insert(&inst);
				}
				last = access;
			}
			changed |= std::exchange(last_accesses[block], last) != last;
		}
	}
	return fences;
}

template <typename EmitInstruction>
void EmitBlock(ValueEmitContext& ctx, const IR::Block* block, EmitInstruction&& emit_instruction) {
	ctx.state.current_block = block;
	ctx.state.centroid_barycentrics = 0;
	ctx.state.sample_barycentrics   = 0;
	EmitLabel(ctx.state, block->Definition());
	bool emitted_non_phi = false;
	for (const auto& inst: *block) {
		if (inst.GetOpcode() == IR::ValueOpcode::Phi) {
			if (emitted_non_phi) {
				ctx.Fail(inst, "appears after a non-Phi instruction");
			}
		} else {
			emitted_non_phi = true;
		}
		if (ctx.state.shared_order_fences.contains(&inst)) {
			EmitSharedOrderFence(ctx.state);
		}
		for (uint32_t half = 0; half < ctx.state.lane_count; half++) {
			auto& lane          = half == 0 ? ctx : *ctx.other_half;
			ctx.state.lane_half = half;
			// Ordered-count turns belong to the host subgroup (the whole guest wave): once.
			if (half == 0 || (inst.GetOpcode() != IR::ValueOpcode::Barrier &&
			                  inst.GetOpcode() != IR::ValueOpcode::StoreCompletion &&
			                  inst.GetOpcode() != IR::ValueOpcode::MeshAllocate &&
			                  inst.GetOpcode() != IR::ValueOpcode::OrderedCountAcquire &&
			                  inst.GetOpcode() != IR::ValueOpcode::OrderedCountRelease)) {
				emit_instruction(lane, inst);
			}
		}
		ctx.state.lane_half = 0;
	}
}

void PatchStructuredPhis(ValueEmitContext& ctx, StructuredFunctionState& structured) {
	for (const auto& deferred: structured.deferred_phis) {
		auto& lane = deferred.half == 0 ? ctx : *ctx.other_half;
		for (size_t index = 0; index < deferred.instruction->NumArgs(); index++) {
			const auto* predecessor = deferred.instruction->PhiBlock(index);
			const auto  found       = structured.block_exit_labels.find(predecessor);
			if (found == structured.block_exit_labels.end()) {
				ctx.Fail(*deferred.instruction, "has a predecessor that was not emitted");
			}
			ctx.state.builder.PatchDeferredPhi(
			    deferred.phi, index, lane.Def(deferred.instruction->Arg(index)), found->second);
		}
	}
}

void EmitStructuredFunction(ValueEmitContext& ctx) {
	const auto& program = ctx.state.program;
	StructuredFunctionState structured;
	std::unordered_set<const IR::Block*> budget_blocks;
	// Continue blocks that spend the budget of their loop (the header), on a conditional back edge.
	std::unordered_map<const IR::Block*, const IR::Block*> continue_budget;
	for (const auto* block: program.blocks) {
		if (const auto* body = LoopBudgetBlock(block)) {
			budget_blocks.insert(body);
		} else if (block->terminator.loop_header && block->terminator.continue_block != nullptr &&
		           block->terminator.continue_block != block &&
		           !block->terminator.continue_block->terminator.loop_header) {
			// No body block can hold it: spend the budget in the continue block instead, leaving
			// the loop through its back edge when spent. An unconditional back edge cannot leave
			// without a new merge predecessor, so that loop goes without the guard.
			const auto* cont = block->terminator.continue_block;
			const auto& back = cont->terminator;
			if (ctx.state.loop_budget_variable != 0 && back.kind == CFG::TerminatorKind::ConditionalBranch &&
			    !cont->Condition().IsEmpty() && back.true_block != nullptr &&
			    back.false_block != nullptr &&
			    (back.true_block == block || back.false_block == block)) {
				continue_budget.emplace(cont, block);
			}
		}
	}
	ctx.state.builder.AddFunction(spv::OpBranch, program.blocks.front()->Definition());
	for (size_t index = 0; index < program.blocks.size(); index++) {
		const auto* block = program.blocks[index];
		EmitBlock(ctx, block, [&](ValueEmitContext& lane, const IR::Inst& inst) {
			if (ctx.state.ended_wave_variable != 0 && WritesGuestState(inst.GetOpcode())) {
				EmitUnlessWaveEnded(lane, structured, inst);
			} else {
				EmitStructuredInstruction(lane, structured, inst);
			}
		});
		uint32_t    spent  = 0;
		const auto  budget = continue_budget.find(block);
		if (budget_blocks.contains(block)) {
			EmitLoopBudget(ctx);
		} else if (budget != continue_budget.end()) {
			spent = EmitLoopBudgetSpent(ctx);
		}
		structured.block_exit_labels.emplace(block, ctx.state.current_label);
		if (spent != 0) {
			EmitBudgetedBackEdge(ctx, block, budget->second, spent);
		} else {
			EmitStructuredTerminator(ctx, block);
		}
	}
	PatchStructuredPhis(ctx, structured);
}

void EmitDispatcherFunction(ValueEmitContext& ctx, const DispatcherFunctionState& dispatcher) {
	auto&       state = ctx.state;
	const auto* entry = state.program.blocks.front();
	state.builder.AddFunction(spv::OpBranch, entry->Definition());
	EmitBlock(ctx, entry, [&](ValueEmitContext& lane, const IR::Inst& inst) {
		EmitDispatcherInstruction(lane, dispatcher, inst);
	});
	const auto initial_pc     = EmitDispatcherNextPc(ctx, dispatcher, entry);
	const auto initial_parent = state.current_label;
	state.builder.AddFunction(spv::OpBranch, dispatcher.header_label);

	EmitLabel(state, dispatcher.header_label);
	const auto pc      = state.builder.AllocateId();
	const auto next_pc = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpPhi, TypeU32(state), pc, initial_pc, initial_parent, next_pc,
	                          dispatcher.continue_label);
	const auto done = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpIEqual, TypeBool(state), done, pc,
	                          ConstantU32(ctx.state, UINT32_MAX));
	state.builder.AddFunction(spv::OpLoopMerge, dispatcher.merge_label, dispatcher.continue_label,
	                          spv::LoopControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, done, dispatcher.merge_label,
	                          dispatcher.select_label);

	EmitLabel(state, dispatcher.select_label);
	state.builder.AddFunction(spv::OpSelectionMerge, dispatcher.after_switch_label,
	                          spv::SelectionControlMaskNone);
	std::vector<uint32_t> words {spv::OpSwitch, pc, dispatcher.after_switch_label};
	for (size_t index = 1; index < state.program.blocks.size(); index++) {
		words.push_back(state.program.blocks[index]->id);
		words.push_back(state.program.blocks[index]->Definition());
	}
	state.builder.AddFunction(words);
	std::vector<uint32_t> next_pc_words {spv::OpPhi, TypeU32(state), next_pc,
	                                     ConstantU32(state, UINT32_MAX), dispatcher.select_label};

	for (size_t index = 1; index < state.program.blocks.size(); index++) {
		EmitBlock(ctx, state.program.blocks[index],
		          [&](ValueEmitContext& lane, const IR::Inst& inst) {
			          EmitDispatcherInstruction(lane, dispatcher, inst);
		          });
		const auto selected = EmitDispatcherNextPc(ctx, dispatcher, state.program.blocks[index]);
		next_pc_words.push_back(selected);
		next_pc_words.push_back(state.current_label);
		state.builder.AddFunction(spv::OpBranch, dispatcher.after_switch_label);
	}
	EmitLabel(state, dispatcher.after_switch_label);
	state.builder.AddFunction(next_pc_words);
	EmitLoopBudget(ctx);
	state.builder.AddFunction(spv::OpBranch, dispatcher.continue_label);
	EmitLabel(state, dispatcher.continue_label);
	state.builder.AddFunction(spv::OpBranch, dispatcher.header_label);
	EmitLabel(state, dispatcher.merge_label);
	EmitReturn(ctx);
}

} // namespace

uint32_t TypeId(EmitterState& state, IR::Type type) {
	switch (type) {
		case IR::Type::U1: return TypeBool(state);
		case IR::Type::U8:
		case IR::Type::U16:
		case IR::Type::U32:
		case IR::Type::F16: return TypeU32(state);
		case IR::Type::U64: return TypeU64(state);
		case IR::Type::U32x2: return TypeU32Pair(state);
		case IR::Type::F32: return TypeF32(state);
		case IR::Type::F64: return TypeF64(state);
		case IR::Type::U32x3: return TypeU32Vector(state, 3);
		case IR::Type::U32x4: return TypeU32Vector(state, 4);
		case IR::Type::F32x2: return TypeF32Vector(state, 2);
		default: return 0;
	}
}

uint32_t ValueEmitContext::Def(IR::Value value) {
	value = value.Resolve();
	if (value.IsImmediate()) {
		switch (value.GetType()) {
			case IR::Type::U1: return ConstantBool(state, value.U1());
			case IR::Type::U8: return ConstantU32(state, value.U8());
			case IR::Type::U16: return ConstantU32(state, value.U16());
			case IR::Type::U32: return ConstantU32(state, value.U32());
			case IR::Type::U64: return ConstantU64(state, value.U64());
			case IR::Type::F16: return ConstantU32(state, value.F16Bits());
			case IR::Type::F32:
				return ConstantF32(state, std::bit_cast<uint32_t>(value.F32Value()));
			default: break;
		}
	}
	const auto* inst = value.ResolveInstruction();
	if (inst == nullptr) {
		Fail("direct SPIR-V emitter received a non-value argument");
	}
	if (dispatcher_spills != nullptr && state.current_block != nullptr &&
	    inst->Parent() != state.current_block) {
		if (const auto found = dispatcher_spills->find(inst); found != dispatcher_spills->end()) {
			if (const auto loaded = dispatcher_block_loads.find(inst);
			    loaded != dispatcher_block_loads.end() &&
			    loaded->second.first == state.current_label) {
				return loaded->second.second;
			}
			const auto id = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpLoad, TypeId(state, inst->GetType()), id,
			                          found->second);
			dispatcher_block_loads.insert_or_assign(inst, std::pair {state.current_label, id});
			return id;
		}
	}
	return Result(*inst);
}

uint32_t ValueEmitContext::Arg(const IR::Inst& inst, size_t index) {
	return Def(inst.Arg(index));
}

uint32_t ValueEmitContext::HalfArg(const IR::Inst& inst, size_t index, uint32_t lane_half) {
	return lane_half == half ? Arg(inst, index) : other_half->Arg(inst, index);
}

uint32_t ValueEmitContext::Ballot(IR::Value predicate) {
	const auto ballot_type = TypeU32Vector(state, 4);
	const auto scope       = ConstantU32(state, spv::ScopeSubgroup);
	if (other_half == nullptr) {
		return EmitSubgroupBallot(state, Def(predicate));
	}
	const auto low         = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformBallot, ballot_type, low, scope,
	                          half == 0 ? Def(predicate) : other_half->Def(predicate));
	const auto high      = state.builder.AllocateId();
	const auto low_word  = state.builder.AllocateId();
	const auto high_word = state.builder.AllocateId();
	const auto ballot    = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformBallot, ballot_type, high, scope,
	                          half == 1 ? Def(predicate) : other_half->Def(predicate));
	state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), low_word, low, 0);
	state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), high_word, high, 0);
	state.builder.AddFunction(spv::OpCompositeConstruct, ballot_type, ballot, low_word, high_word,
	                          ConstantU32(state, 0), ConstantU32(state, 0));
	return ballot;
}

uint32_t ValueEmitContext::FirstLane(uint32_t ballot) {
	// An empty ballot (EXEC zero) gives lane 0, which V_READFIRSTLANE reads on hardware. FindILsb
	// returns -1 for zero, unlike BallotFindLSB, whose result is then undefined.
	const auto first = [&](uint32_t word) {
		const auto bits = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), bits, ballot, word);
		return std::pair {bits, EmitGlsl<GLSLstd450FindILsb, IR::Type::U32>(state, bits)};
	};
	const auto [low, low_first] = first(0);
	if (state.program.wave_size == 32u) {
		return EmitGlsl<GLSLstd450SMax, IR::Type::U32>(state, low_first, ConstantU32(state, 0));
	}
	const auto high_first = first(1).second;
	const auto high_lane  = EmitGlsl<GLSLstd450SMax, IR::Type::U32>(
	    state, EmitBinaryU32(state, spv::OpBitwiseOr, high_first, ConstantU32(state, 32)),
	    ConstantU32(state, 0));
	return Select(state, TypeU32(state),
	              Binary(state, spv::OpINotEqual, TypeBool(state), low, ConstantU32(state, 0)),
	              low_first, high_lane);
}

uint32_t ValueEmitContext::Shuffle(const IR::Inst& inst, size_t index, uint32_t lane) {
	const auto type  = TypeId(state, inst.Arg(index).GetType());
	const auto scope = ConstantU32(state, spv::ScopeSubgroup);
	if (other_half == nullptr) {
		return EmitSubgroupShuffle(state, type, Arg(inst, index), lane);
	}
	const auto low   = state.builder.AllocateId();
	const auto physical_lane =
	    EmitBinaryU32(state, spv::OpBitwiseAnd, lane, ConstantU32(state, 31));
	const auto high          = state.builder.AllocateId();
	const auto in_high       = state.builder.AllocateId();
	const auto value         = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformShuffle, type, low, scope,
	                          HalfArg(inst, index, 0), physical_lane);
	state.builder.AddFunction(spv::OpGroupNonUniformShuffle, type, high, scope,
	                          HalfArg(inst, index, 1), physical_lane);
	state.builder.AddFunction(spv::OpINotEqual, TypeBool(state), in_high,
	                          EmitBinaryU32(state, spv::OpBitwiseAnd, lane, ConstantU32(state, 32)),
	                          ConstantU32(state, 0));
	state.builder.AddFunction(spv::OpSelect, type, value, in_high, high, low);
	return value;
}

uint32_t ValueEmitContext::Result(const IR::Inst& inst) {
	if (const auto id = inst.Definition(half); id != 0) {
		return id;
	}
	const auto id = state.builder.AllocateId();
	inst.SetDefinition(half, id);
	return id;
}

uint32_t ValueEmitContext::Define(const IR::Inst& inst, uint32_t value) {
	if (const auto id = inst.Definition(half); id != 0) {
		if (id != value) {
			state.builder.AddFunction(spv::OpCopyObject, TypeId(state, inst.GetType()),
			                          id, value);
		}
		return id;
	}
	inst.SetDefinition(half, value);
	return value;
}

uint32_t ValueEmitContext::ResourceIndex(IR::Value value, IR::ValueOpcode opcode) {
	const auto* inst = value.ResolveInstruction();
	if (inst == nullptr || inst->GetOpcode() != opcode) {
		Fail("typed resource handle has the wrong producer");
	}
	return inst->Flags<uint32_t>();
}

const IR::Inst* ValueEmitContext::ImageAddress(IR::Value value) {
	const auto* inst = value.ResolveInstruction();
	if (inst == nullptr || inst->GetOpcode() != IR::ValueOpcode::MakeImageAddress) {
		Fail("typed image address was not constructed by MakeImageAddress");
	}
	return inst;
}

const IR::MemoryInfo& ValueEmitContext::Memory(const IR::Inst& inst) const {
	return state.program.memory_info.at(inst.Flags<IR::MemoryFlags>().index);
}

const IR::ExportInfo& ValueEmitContext::Export(const IR::Inst& inst) const {
	return state.program.export_info.at(inst.Flags<IR::ExportFlags>().index);
}

[[noreturn]] void ValueEmitContext::Fail(const char* reason) const {
	EXIT("SPIR-V emission failed: hash=0x%016" PRIx64 " stage=%u reason=%s\n",
	     state.program.shader_hash, static_cast<unsigned>(state.program.stage), reason);
	std::abort();
}

[[noreturn]] void ValueEmitContext::Fail(const IR::Inst& inst, const char* reason) const {
	EXIT("SPIR-V emission failed: hash=0x%016" PRIx64 " stage=%u opcode=%s reason=%s\n",
	     state.program.shader_hash, static_cast<unsigned>(state.program.stage),
	     IR::ValueOpcodeName(inst.GetOpcode()), reason);
	std::abort();
}

void EmitProgram(EmitterState& state) {
	const auto&      program = state.program;
	ValueEmitContext ctx(state);
	ValueEmitContext high(state);
	if (state.lane_count == 2) {
		ctx.other_half  = &high;
		high.other_half = &ctx;
		high.half       = 1;
	}
	std::optional<DispatcherFunctionState> dispatcher;
	// `debug.capy.lds_wave_order 0` (read when shaders compile) emits no such fences, as before.
	static Common::DebugFlags::CachedValue lds_wave_order("debug.capy.lds_wave_order", 1);
	if (lds_wave_order.Get() != 0 && !state.single_lane &&
	    ShaderWorkgroupInput(program.stage, state.input_info) != nullptr) {
		state.shared_order_fences = FindSharedOrderFences(program);
	}
	if (state.program.stage == ShaderType::Pixel && state.program.info.pixel_valid_mask) {
		state.pixel_valid_mask_variable = state.builder.AllocateId();
		state.builder.AddName(state.pixel_valid_mask_variable, "pixel_valid_mask_active");
	}
	if (state.program.info.ordered_count) {
		state.ordered_slot_variable    = state.builder.AllocateId();
		state.ordered_holding_variable = state.builder.AllocateId();
		state.builder.AddName(state.ordered_slot_variable, "ordered_count_slot");
		state.builder.AddName(state.ordered_holding_variable, "ordered_count_holding");
	}
	for (const auto* block: program.blocks) {
		// Re-emission may use a different host subgroup width and ID allocation order.
		for (const auto& inst: *block) {
			inst.ResetDefinitions();
		}
		block->SetDefinition(state.builder.AllocateId());
	}
	if (state.program.dispatcher_fallback) {
		auto& dispatch = dispatcher.emplace();
		// Allocate both halves in program order so the SPIR-V is identical across runs.
		const auto add_spill = [&](const IR::Inst* inst) {
			for (uint32_t half = 0; half < state.lane_count; half++) {
				dispatch.spills[half].emplace(inst, state.builder.AllocateId());
			}
		};
		for (const auto* block: program.blocks) {
			for (const auto& inst: *block) {
				if (inst.GetOpcode() != IR::ValueOpcode::Phi) {
					continue;
				}
				if (SpillPointerType(ctx, inst.GetType()) == 0) {
					ctx.Fail(inst, "cannot be stored by the dispatcher");
					break;
				}
				add_spill(&inst);
			}
		}
		const auto mark_cross_block = [&](IR::Value value, const IR::Block* consumer) {
			value                  = value.Resolve();
			const auto* definition = value.TryInstruction();
			if (definition == nullptr || definition->Parent() == consumer ||
			    definition->Parent() == program.blocks.front()) {
				return;
			}
			if (SpillPointerType(ctx, definition->GetType()) == 0) {
				ctx.Fail(*definition, "cannot be stored by the dispatcher");
				return;
			}
			if (!dispatch.spills[0].contains(definition)) {
				add_spill(definition);
			}
		};
		for (const auto* block: program.blocks) {
			for (const auto& inst: *block) {
				for (size_t index = 0; index < inst.NumArgs(); index++) {
					const auto* consumer =
					    inst.GetOpcode() == IR::ValueOpcode::Phi ? inst.PhiBlock(index) : block;
					mark_cross_block(inst.Arg(index), consumer);
				}
			}
		}
		dispatch.header_label       = state.builder.AllocateId();
		dispatch.select_label       = state.builder.AllocateId();
		dispatch.after_switch_label = state.builder.AllocateId();
		dispatch.continue_label     = state.builder.AllocateId();
		dispatch.merge_label        = state.builder.AllocateId();
		ctx.dispatcher_spills       = &dispatch.spills[0];
		high.dispatcher_spills      = &dispatch.spills[1];
	}
	if (EndedWavesMayStay(state)) {
		state.ended_wave_variable = state.builder.DefineGlobalVariable(
		    TypePointer(state, spv::StorageClassPrivate, TypeBool(state)), spv::StorageClassPrivate);
		state.builder.AddName(state.ended_wave_variable, "ended_wave");
	}
	DefineGetBdaPointer(state);
	DefineIndirectBufferLoads(ctx);
	DefineBvhIntersect(state);
	if (program.info.uses_swizzle) {
		ctx.scratch_u32_variable = state.builder.AllocateId();
		if (state.lane_count == 2) {
			high.scratch_u32_variable = state.builder.AllocateId();
		}
	}
	state.builder.AddFunction(spv::OpFunction, TypeVoid(state),
	                          state.mesh_guest_func != 0 ? state.mesh_guest_func : state.main_func,
	                          spv::FunctionControlMaskNone, TypeFunction(state));
	EmitLabel(state, state.entry_label);
	if (state.program.info.function_lds) {
		state.builder.AddFunction(
		    spv::OpVariable,
		    TypeU32ArrayPointer(state, spv::StorageClassFunction, LdsDwordCount(state)),
		    state.lds_variable, spv::StorageClassFunction);
	}
	if (state.program.info.function_scratch) {
		for (uint32_t half = 0; half < state.lane_count; half++) {
			state.builder.AddFunction(
			    spv::OpVariable,
			    TypeU32ArrayPointer(state, spv::StorageClassFunction, state.program.scratch_dwords),
			    state.scratch_variable[half], spv::StorageClassFunction);
		}
	}
	if (state.pixel_valid_mask_variable != 0) {
		state.builder.AddFunction(spv::OpVariable,
		                          TypePointer(state, spv::StorageClassFunction, TypeU32(state)),
		                          state.pixel_valid_mask_variable, spv::StorageClassFunction);
	}
	for (const auto variable: {state.ordered_slot_variable, state.ordered_holding_variable}) {
		if (variable != 0) {
			state.builder.AddFunction(spv::OpVariable,
			                          TypePointer(state, spv::StorageClassFunction, TypeU32(state)),
			                          variable, spv::StorageClassFunction);
		}
	}
	for (uint32_t half = 0; half < state.lane_count; half++) {
		auto& lane = half == 0 ? ctx : high;
		if (state.program.dispatcher_fallback) {
			for (const auto* block: program.blocks) {
				for (const auto& inst: *block) {
					if (const auto found = dispatcher->spills[half].find(&inst);
					    found != dispatcher->spills[half].end()) {
						state.builder.AddFunction(spv::OpVariable,
						                          SpillPointerType(lane, inst.GetType()),
						                          found->second, spv::StorageClassFunction);
					}
				}
			}
		}
		if (lane.scratch_u32_variable != 0) {
			state.builder.AddFunction(spv::OpVariable,
			                          TypePointer(state, spv::StorageClassFunction, TypeU32(state)),
			                          lane.scratch_u32_variable, spv::StorageClassFunction);
		}
	}
	InitializeBdaFault(state);
	if (state.ended_wave_variable != 0) {
		state.builder.AddFunction(spv::OpStore, state.ended_wave_variable, ConstantBool(state, false));
	}
	if (state.gds_variable != 0) {
		state.gds_length = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpArrayLength, TypeU32(state), state.gds_length,
		                          state.gds_variable, 0);
	}
	if (state.program.info.ordered_count) {
		InitializeOrderedCount(state);
	}
	if (state.pixel_valid_mask_variable != 0) {
		state.builder.AddFunction(spv::OpStore, state.pixel_valid_mask_variable,
		                          ConstantU32(state, 1));
	}
	const bool has_loops = ProgramHasLoops(state.program);
	// `setprop debug.capy.loop_log 1`: name the shaders that contain loops (tag CapyPS5-Loops), to
	// find one that never ends; pair the hash with the address from the same tag.
	static Common::DebugFlags::CachedValue loop_log("debug.capy.loop_log", 0);
	if (has_loops && loop_log.Get() != 0) {
		Common::DebugFlags::NoteOnce("CapyPS5-Loops", state.program.shader_hash ^ 0x4c4f4f50ull,
		                             "stage %u shader hash 0x%016llx has loops%s",
		                             static_cast<uint32_t>(state.program.stage),
		                             static_cast<unsigned long long>(state.program.shader_hash),
		                             state.program.dispatcher_fallback ? " (dispatcher)" : "");
	}
	if (has_loops && LoopCap() != 0) {
		state.loop_budget_variable = state.builder.DefineGlobalVariable(
		    TypePointer(state, spv::StorageClassPrivate, TypeU32(state)), spv::StorageClassPrivate);
		state.builder.AddFunction(spv::OpStore, state.loop_budget_variable, EmitInitialLoopBudget(state));
	}
	if (state.lds_storage_class == spv::StorageClassStorageBuffer && state.lds_variable != 0) {
		// The slot indexes the piece's own groups (gl_NumWorkGroups is the piece's count).
		const auto group_x = EmitInputComponentU32Raw(state, IR::StageInputKind::WorkgroupId, 0);
		const auto group_y = EmitInputComponentU32Raw(state, IR::StageInputKind::WorkgroupId, 1);
		const auto group_z = EmitInputComponentU32Raw(state, IR::StageInputKind::WorkgroupId, 2);
		const auto count_x = EmitInputComponentU32(state, IR::StageInputKind::NumWorkgroups, 0);
		const auto count_y = EmitInputComponentU32(state, IR::StageInputKind::NumWorkgroups, 1);
		const auto row = EmitAddU32(state, group_y, EmitBinaryU32(state, spv::OpIMul, group_z, count_y));
		const auto index = EmitAddU32(state, group_x, EmitBinaryU32(state, spv::OpIMul, row, count_x));
		state.lds_base_dwords = EmitBinaryU32(state, spv::OpIMul, index,
		                                     ConstantU32(state, LdsDwordCount(state)));
	}
	EmitMemoryOffsets(state);
	if (program.blocks.empty()) {
		EmitReturn(ctx);
	} else if (state.program.dispatcher_fallback) {
		EmitDispatcherFunction(ctx, *dispatcher);
	} else {
		EmitStructuredFunction(ctx);
	}
	state.builder.AddFunction(spv::OpFunctionEnd);
	if (state.program.stage == ShaderType::Mesh) {
		EmitMeshEntryPoint(state);
	}
}

uint32_t LoopCap() {
	return LoopCapValue();
}

// `setprop debug.capy.loop_budget N` (read when shaders compile): loop iterations one compute
// dispatch may spend in all, shared among its invocations (at least MinLoopBudget each); 0 keeps
// the fixed per-invocation cap only. The default keeps a dispatch of about a million looping
// invocations within the driver's timeout on an Adreno 830.
uint32_t DispatchLoopBudget() {
	static Common::DebugFlags::CachedValue budget("debug.capy.loop_budget", 1 << 26);
	return static_cast<uint32_t>(std::clamp<int64_t>(budget.Get(), 0, UINT32_MAX));
}

bool ProgramHasLoops(const IR::Program& program) {
	return program.dispatcher_fallback || std::ranges::any_of(program.blocks, [](const IR::Block* block) {
		       return block->terminator.loop_header;
	       });
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter
