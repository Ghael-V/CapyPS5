// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#pragma once

#include "graphics/shader/recompiler/ir/Block.h"

#include <cstdint>

namespace Libs::Graphics::ShaderRecompiler::IR {

// debug.capy.movrel_prune: 0 keeps every MOVREL candidate; 1 (default) folds them by M0 bounds
// inside constant propagation; 2 leaves that to PruneMovRelCandidates after read-lane elimination,
// which also bounds M0 over the lanes a readfirstlane reads.
int64_t MovRelPruneMode();

inline constexpr uint32_t MOVRELS_GROUP_SIZE = 8u;

// V_MOVRELS and V_MOVRELD compare M0 with every VGPR index they may reach. Folds to false each
// comparison that an upper bound of M0 rules out; constant propagation then drops the VGPRs past
// that bound.
void PruneMovRelCandidates(const BlockList& blocks);

} // namespace Libs::Graphics::ShaderRecompiler::IR
