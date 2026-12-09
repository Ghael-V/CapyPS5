# CapyPS5

**English** · [Español](README.es.md)

The first PlayStation 5 emulator for Android, built on KytyPS5 and the FEX x86-64 JIT. It also runs
PS4 games through backward compatibility, the way a PS5 does.

**Website:** <https://capyps5.org> · **Discord:** <https://discord.com/invite/PEE7Q5TVM5>

**Recommended:** get CapyPS5 through [Bramble](https://bramble-hub.org), the frontend that puts CapyPS5,
Lemon, Iron Lemon, Kiwi360 and any other emulator in one library, and installs and updates them for you.

> **Beta (v0.3.0).** Many games work, but many don't run at full speed yet, and PS4 backward
> compatibility is experimental. Please report problems. The app tells you when a new version is out.

Source code: <https://git.capyps5.org/CapyPS5/CapyPS5> (mirror: <https://github.com/Ghael-V/CapyPS5>).
Every release has a tag (`v0.0.1`, …) with the exact code it was built from.

## Requirements

- Android 12 or later, arm64.
- A GPU with Vulkan 1.3. **Only tested on Qualcomm Adreno 830 (AYN Odin 3)** with the system driver.
  On other Adreno GPUs (for example the 750 in the Galaxy S24 Ultra) use a Turnip driver, and on Mali
  try PanVK: the app downloads them in **Settings → Graphics → Download drivers**.
- 12 GB of RAM or more recommended.
- Your own PS5 or PS4 game dumps (a folder with `eboot.bin` and `sce_sys/`).

**CapyPS5 includes no games, BIOS or firmware, and needs none of them.** Only use games you dumped
from your own console. To install PS4 packages it carries the keys that open fake-signed packages
(fPKG), the same ones open-source PS4 tools have shipped for years (taken from shadPS4's former PKG
reader); fake-signed PS5 packages need no keys. It has no keys for retail packages: those only
install with keys from your own console, which you import yourself. CapyPS5 is not affiliated with
Sony Interactive Entertainment; PlayStation, PS4 and PS5 are trademarks of their respective owners.

## Usage

1. Install the APK and grant all-files access (the app asks for it on first start).
2. Copy each game as a folder into `CapyPS5/` on internal storage, or add your folders in
   **Settings → Game folders**. A game or update package (`.pkg`) installs from **Settings → Game
   folders → Install package (PKG)** or the **+** button; updates are applied over the game.
   PS5 packages are experimental: most real ones still fail to decompress, so extract them with
   another tool for now.
3. Pick a game and press **Play**. **Ⓨ** or **⋯** opens that game's own options, where
   **Uninstall game** deletes its folder (saves and settings are kept).
4. In game, swipe from the left edge, press the back button, the controller's home button or
   Select + Start to open the menu.

If a game closes because of an error, the library shows why when you return and can save the log
(to `CapyPS5/logs/`). Attach it when you report the problem.

## Compatibility

More than 100 games run correctly, according to testers' reports. The list grew too long to keep game by game, so it is no longer maintained here.

Measured on an AYN Odin 3 (Snapdragon 8 Elite) and reported by testers on other phones (Snapdragon 8 Elite, 8 Gen 3 and 888, Dimensity with Mali). Results change with the GPU and driver. Smaller 2D games run well; big Unreal Engine games start but are slow, so they default to 25% resolution (configurable in Settings). CapyPS5 Framegen (Settings → Performance) can show a game running at 30 FPS at 60.

## PS4 backward compatibility

A PS5 runs PS4 games on its own hardware, and CapyPS5 does the same in software: PS4 games use the
same x86-64 JIT, system libraries and Vulkan renderer as PS5 games. Only what the PS4 does
differently is added:

- **GPU:** the PS4's GCN (gfx7) shaders and registers, its texture tiling and render targets, and its
  fast clears and depth compression.
- **System:** the PS4 `libSceGnmDriver`, PS4 executables and the modules games ship, the PS4 memory
  layout, and the PS4 save data and trophy APIs.

PS4 games are found like PS5 games (a folder with `eboot.bin` and `sce_sys/param.sfo`) and carry a
**PS4** mark in the library. Support is new: 2D and Unity games run best, Unreal Engine 4 games start
but are slow, and many games don't boot yet. Reports help, as for PS5 games.

## Building

Requirements: Android NDK 28.2, CMake 3.31, Ninja and a JDK 17.

1. Configure and build the core:

   ```
   cmake -S core -B build-android-arm64 -G Ninja \
     -DCMAKE_TOOLCHAIN_FILE=<ndk>/build/cmake/android.toolchain.cmake \
     -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31 -DCMAKE_BUILD_TYPE=Release \
     -DKYTY_BUILD_LAUNCHER=OFF
   ninja -C build-android-arm64 capyps5
   ```

2. Copy into `android/app/src/main/jniLibs/arm64-v8a/`, stripped with `llvm-strip --strip-debug`:
   `libcapyps5.so`, the four libadrenotools hooks built with it (`libmain_hook.so`,
   `libfile_redirect_hook.so`, `libgsl_alloc_hook.so`, `libhook_impl.so`), and the NDK's
   `libc++_shared.so` (`<ndk>/toolchains/llvm/prebuilt/<host>/sysroot/usr/lib/aarch64-linux-android/`).

3. Build the APK from `android/`: `./gradlew assembleDebug` (or `assembleRelease`, signed with
   your own key).

## Credits

- **Ghael-V**, author of CapyPS5.
- **Madelein**, for the CapyPS5 logo.
- KytyPS5 and the original Kyty by InoriRus, and the FEX project, which CapyPS5 is built on.

## License

CapyPS5 is free software under the **GNU General Public License v2** (`GPL-2.0-only`, `LICENSE`).
Every source file names its copyright holders and license in an SPDX header: CapyPS5's own code is
© 2026 CapyPS5 Project, and derived files keep the credit of KytyPS5 and of the original Kyty by
InoriRus (MIT, notice in `LICENSES/Kyty-MIT.txt`). Anyone who redistributes or forks it must keep
those headers and offer the source code. Third-party components and their licenses are listed in
`docs/THIRD_PARTY_NOTICES.md`.
