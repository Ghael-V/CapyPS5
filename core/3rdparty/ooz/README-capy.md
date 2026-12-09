# ooz in CapyPS5

Upstream: <https://github.com/powzix/ooz> at commit 0503806 ("Hydra + Leviathan + Latest
Kraken, new name ooz, better cmdline opts", 11 Feb 2019). Copyright (C) 2016 Powzix,
GPL-3.0-or-later (see the header of `kraken.cpp`; `LICENSE` is the GPL-3.0 text, which the
upstream repository does not ship as a file). `sse2neon.h` is from
<https://github.com/DLTcollab/sse2neon> at commit 2272251, MIT (`LICENSE.sse2neon`).

## A separate program

CapyPS5 is GPL-2.0-only, which cannot be combined with GPL-3.0 code in one program. ooz is
therefore built only as `ooz_helper`, its own executable under GPL-3.0-or-later (target in
`CMakeLists.txt`). The Android app ships it as `libooz_helper.so` in `nativeLibraryDir`, the
only place Android lets an app run executables from, and the emulator starts it as a child
process while it reads a PS5 package (`core/src/common/pkg/krakenHelper.*`). They exchange
plain bytes over a socket: a header-stripped Kraken block goes in, the decoded block or an
error message comes out. No ooz code is linked into the emulator, and the emulator works
without the helper (the built-in decoder handles the simpler blocks).

The complete source of `ooz_helper` is this folder, in the same repository and tag as the
app it ships with.

## Local changes

- `stdafx.h`: a GCC/Clang branch (Android arm64, Linux) next to the original MSVC one: fixed-size
  types, GCC builtins for `_BitScanReverse`/`_BitScanForward` (index 0 for a zero mask),
  `_rotl` and `_byteswap_*`, and sse2neon for the SSE2 intrinsics on ARM.
- `kraken.cpp`:
  - the Windows command line at the end (it loads the Oodle DLL) is left out when
    `OOZ_NO_CLI` is defined;
  - the Kraken "excess" length framing used by newer encoders, and by every Kraken block of
    a PS5 package. After the 8-byte seed, a chunk may carry a flag byte `10xxxxxx` whose low
    six bits, plus the next byte times 32 when they exceed 31, give the size of a substream
    at the end of the chunk holding the long length values. The entropy streams end before
    it; the number of long lengths is the number of 255 bytes in the packed length stream;
    their values are read from both ends of that substream. Upstream rejected such chunks
    ("excess bytes not supported"). The format follows LibProsperoPKG (`KrakenDecoder.cs`)
    and pkg-to-anyps5 (`src/kraken.rs`), both GPL-3.0.
  - Huffman arrays with a single symbol (a run of one byte value) count as fully used.
    Upstream returned `src - src_end` for them, which never equals the array size, so every
    such array was rejected. PS5 packages use them in highly compressible chunks; both
    projects above accept them.
- `ps5_helper.cpp` (new, CapyPS5, GPL-3.0-or-later): the PS5 block framing, the `--serve`
  protocol, and the `--decompress` and `--selftest` modes used to check the build.

## Checking a build

With the ooz test files (`testdata/` in the upstream repository) on the device:

    ooz_helper --decompress testdata/dickens.kraken dickens.raw
    ooz_helper --selftest testdata/*.kraken

The first must give the same bytes for every codec of a file (Kraken, Mermaid, Selkie,
Leviathan, LZNA, BitKnit). The second decodes each Kraken file normally and again block by
block with the Oodle headers stripped as in a PS5 package, and compares both.
`kraken_helper_tests` (core/tests) runs the same blocks through the emulator's client.
