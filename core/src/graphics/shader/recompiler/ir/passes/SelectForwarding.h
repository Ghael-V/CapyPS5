// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors
// SPDX-License-Identifier: GPL-2.0-only

#pragma once

#include "graphics/shader/recompiler/ir/Block.h"

namespace Libs::Graphics::ShaderRecompiler::IR {

void ForwardGuardedSelects(const BlockList& blocks);

} // namespace Libs::Graphics::ShaderRecompiler::IR
