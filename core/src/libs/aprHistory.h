// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-2.0-only

#ifndef CORE_SRC_LIBS_APRHISTORY_H_
#define CORE_SRC_LIBS_APRHISTORY_H_

#include <string>
#include <vector>

namespace Libs::LibAmpr {

/**
 * The game's most recent fast-storage (APR) activity as text lines, oldest first: the paths it
 * resolved and the reads that ran, with how much each one delivered. For crash reports: never
 * waits on a lock, and returns a single line saying so when the history is in use.
 */
std::vector<std::string> RecentAprActivity();

} // namespace Libs::LibAmpr

#endif // CORE_SRC_LIBS_APRHISTORY_H_
