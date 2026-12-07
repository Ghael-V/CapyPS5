// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project (wave-ordered DS_ORDERED_COUNT idea)
// SPDX-License-Identifier: GPL-2.0-only

#pragma once

#include "common/debugFlags.h"

#include <cstdint>

// Wave-ordered DS_ORDERED_COUNT for compute shaders (`setprop debug.capy.ordered_count N`).
//
// On the console the GDS ordered-append unit lets the waves of a dispatch perform their
// DS_ORDERED_COUNT atomics in wave creation order: wave k waits until waves 0..k-1 released their
// turn (wave_release), so its result is the running total of the waves before it (single-pass
// prefix sums, order-preserving stream compaction). Without the switch every wave performs its GDS
// atomic at once (the approximation in Frontend::Translator::DS_ORDERED_COUNT).
//
// With the switch the translator wraps that same atomic in OrderedCountAcquire/Release. The
// emitter gives each host subgroup (one guest wave) an ordinal, workgroup linear index * waves per
// workgroup + wave index, and before the atomic spins until the turn counter reaches it; after a
// releasing atomic the counter becomes ordinal + 1 (an atomic max, so it never goes back). Unlike
// shadPS4 (14361ffea), workgroup ids are not re-issued in launch order: the ordinal comes from the
// real gl_WorkGroupID, which needs the host to launch workgroups in increasing linear order
// (every GPU we know of does) to finish without a timeout. Deadlock is avoided rather than assumed
// away:
// - the spin is per host subgroup with one uniform loop condition (subgroupBroadcastFirst), so
//   lanes of one subgroup never wait on each other; ordering is only enabled when the host
//   subgroup is exactly one guest wave (gl_SubgroupSize check), otherwise waits are skipped;
// - the spin is bounded (MaxSpinIterations). A wave that times out sets the bypass flag, after
//   which every wave of the dispatch stops waiting (the approximation for the rest of the
//   dispatch). Waiting is `counter >= ordinal`, so waves that skipped ahead never block others;
// - the renderer sets the bypass flag up front when the dispatch is split in pieces, when the
//   switch is off again, or when the dispatch has more waves than the switch allows (N > 1), so
//   only dispatches small enough to be resident at once wait at all in that mode.
// State lives past the guest's 64 KiB of GDS in the same host buffer, which BufferCache makes
// RegionBytes larger only while the switch is on at start-up; guest GDS addresses are 16 bits, so
// guest accesses never reach it. Without the region (switch off at start-up) shaders skip waiting.
namespace Libs::Graphics::ShaderRecompiler::OrderedCount {

// Byte offset of the region in the host GDS buffer: right after the guest's 64 KiB.
inline constexpr uint32_t RegionOffset = 64u * 1024u;
inline constexpr uint32_t RegionBytes  = 4096u;
// Dword indices inside the region.
inline constexpr uint32_t BypassDword   = 0u; // Nonzero: no waiting (approximation).
inline constexpr uint32_t PerGroupDword = 1u; // Nonzero: one turn per workgroup, not per wave.
inline constexpr uint32_t CounterDword  = 16u;
inline constexpr uint32_t CounterStride = 16u; // One counter per 64 bytes.
// Each releasing DS_ORDERED_COUNT of a wave moves it to the next counter; the last one is reused
// (no ordering past it).
inline constexpr uint32_t CounterCount = 8u;
inline constexpr uint32_t UsedDwords   = CounterDword + CounterStride * CounterCount;
inline constexpr uint32_t MaxSpinIterations = 1u << 16u;

static_assert(UsedDwords * 4u <= RegionBytes);

// 0: off (the approximation, exactly as before). 1: ordered for every compute dispatch.
// N > 1: ordered only for dispatches of at most N waves (indirect dispatches, whose size is not
// known, then use the approximation). Shaders read it when compiled, BufferCache at start-up.
[[nodiscard]] inline int64_t Mode() {
	static Common::DebugFlags::CachedValue mode("debug.capy.ordered_count", 0);
	return mode.Get();
}

} // namespace Libs::Graphics::ShaderRecompiler::OrderedCount
