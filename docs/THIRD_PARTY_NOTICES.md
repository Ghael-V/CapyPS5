# Third-party notices

CapyPS5 is free software under the GNU General Public License, version 2 only (`GPL-2.0-only`, see
`LICENSE`). Every source file names its copyright holders and license in an SPDX header. CapyPS5
derives from KytyPS5 (`GPL-2.0-only`), which is based on the original Kyty by InoriRus, released
under the MIT License; Kyty's copyright and license notice are preserved in `LICENSES/Kyty-MIT.txt`.
A few files keep the headers of their own origin (shadPS4, `GPL-2.0-or-later`; public-domain and
CC0 code). It includes the following components under their own licenses. The full license texts
are in each component's folder under `core/3rdparty/`.

| Component | License |
|---|---|
| KytyPS5 | GPL-2.0-only |
| Kyty (original, by InoriRus) | MIT |
| FEX (FEXCore, x86-64 JIT) | MIT |
| SDL 3 | zlib |
| FFmpeg | LGPL-2.1 |
| LibAtrac9 | MIT |
| Vulkan-Headers | Apache-2.0 / MIT |
| SPIRV-Headers | MIT (Khronos) |
| SPIRV-Tools | Apache-2.0 |
| Vulkan Memory Allocator | MIT |
| cpuinfo | BSD-2-Clause |
| {fmt} | MIT |
| spdlog | MIT |
| Dear ImGui | MIT |
| magic_enum | MIT |
| nlohmann/json | MIT |
| stb | MIT / Public domain |
| Tracy | BSD-3-Clause |
| xxHash | BSD-2-Clause |
| winpthread (mingw-w64) | MIT |
| AndroidX, Jetpack Compose, Kotlin | Apache-2.0 |

CapyPS5 does not include any software or firmware from Sony Interactive Entertainment. Games must
be dumped by their owners from their own consoles.

Package installation: the PS4 package reader (`android/.../pkg/`) is a port of shadPS4's former PKG
reader (`GPL-2.0-or-later`, removed from shadPS4 in be22674f8c) and carries the two RSA keysets that
reader used to open fake-signed packages (fPKG). No keys for retail packages are included; users can
import keys from their own consoles. The PS5 package reader (`core/src/common/pkg/`) derives from a
contribution to KytyPS5 (pull request #2645, `GPL-2.0-only`) and reads fake-signed (debug) PS5
packages only, which use no keys.
