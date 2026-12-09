// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-2.0-only

#ifndef KYTY_COMMON_PKG_KRAKEN_HELPER_H_
#define KYTY_COMMON_PKG_KRAKEN_HELPER_H_

// Client for the Kraken helper program (core/3rdparty/ooz, GPL-3.0-or-later).
//
// The helper decodes PS5 inner-image Kraken blocks with ooz. It is a separate
// program: this code starts it as a child process and exchanges plain bytes
// with it over a socket (protocol in core/3rdparty/ooz/ps5_helper.cpp); nothing
// of it is linked into the emulator. Without a helper path, or when the helper
// cannot run, blocks fall back to the built-in decoder.

#include <cstdint>
#include <span>
#include <string>

namespace Common::Pkg::KrakenHelper {

// Path of the helper executable; empty disables it. The Android app passes
// nativeLibraryDir/libooz_helper.so before it reads a package.
void SetPath(std::string path);

// Decodes one header-stripped block (NAPS geometry: `evenComp`, `flags`) into
// `dst`, which holds exactly the block's uncompressed size. Returns false and
// sets `error` when the helper is disabled, cannot run or refuses the block;
// `dst` is then unspecified.
bool Decode(std::span<const uint8_t> payload, uint32_t evenComp, uint32_t flags,
            std::span<uint8_t> dst, std::string* error);

// Ends the helper process; the next Decode starts a new one.
void Stop();

} // namespace Common::Pkg::KrakenHelper

#endif /* KYTY_COMMON_PKG_KRAKEN_HELPER_H_ */
