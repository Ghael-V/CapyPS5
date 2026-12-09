# CapyPS5

[English](README.md) · **Español**

El primer emulador de PS5 para Android, basado en KytyPS5 y en el JIT x86-64 de FEX. También ejecuta
juegos de PS4 mediante retrocompatibilidad, como hace una PS5.

**Web:** <https://capyps5.org/es/> · **Discord:** <https://discord.com/invite/PEE7Q5TVM5>

**Recomendado:** consigue CapyPS5 con [Bramble](https://bramble-hub.org/es/), el frontend que reúne CapyPS5,
Lemon, Iron Lemon, Kiwi360 y cualquier otro emulador en una sola biblioteca, y los instala y actualiza por ti.

> **Beta (v0.3.0).** Muchos juegos funcionan, pero muchos aún no van a velocidad completa, y la
> retrocompatibilidad con PS4 es experimental. Reporta los fallos. La app avisa cuando hay una versión nueva.

Código fuente: <https://git.capyps5.org/CapyPS5/CapyPS5> (mirror:
<https://github.com/Ghael-V/CapyPS5>). Cada release tiene su etiqueta (`v0.0.1`, …) con el código
exacto con el que se compiló.

## Requisitos

- Android 12 o superior, arm64.
- GPU con Vulkan 1.3. **Solo está probado en Qualcomm Adreno 830 (AYN Odin 3)** con el driver del
  sistema. En otras Adreno (por ejemplo la 750 del Galaxy S24 Ultra) usa un driver Turnip, y en Mali
  prueba PanVK: la app los descarga en **Ajustes → Gráficos → Descargar drivers**.
- 12 GB de RAM o más recomendados.
- Tus propios volcados de juegos de PS5 o PS4 (carpeta con `eboot.bin` y `sce_sys/`).

**CapyPS5 no incluye juegos, BIOS ni firmware, y no hace falta ninguno de ellos.** Usa solo juegos
que hayas volcado tú de tu propia consola. Para instalar paquetes de PS4 lleva las claves que abren
los paquetes con firma fake (fPKG), las mismas que incluyen desde hace años las herramientas de PS4
de código abierto (tomadas del antiguo lector de PKG de shadPS4); los paquetes de PS5 con firma fake
no necesitan claves. No tiene claves para paquetes retail: esos solo se instalan con las claves de
tu propia consola, que importas tú. CapyPS5 no está afiliado a Sony Interactive Entertainment;
PlayStation, PS4 y PS5 son marcas de sus respectivos propietarios.

## Uso

1. Instala la APK y concede el permiso de acceso a todos los archivos (la app lo pide al abrirse).
2. Copia cada juego como una carpeta dentro de `CapyPS5/` en el almacenamiento interno, o añade
   tus carpetas en **Ajustes → Carpetas de juegos**. Un paquete de juego o de actualización (`.pkg`)
   se instala desde **Ajustes → Carpetas de juegos → Instalar paquete (PKG)** o con el botón **+**;
   las actualizaciones se aplican sobre el juego. Los paquetes de PS5 son experimentales: la mayoría
   de los reales aún no se descomprimen, así que de momento extráelos con otra herramienta.
3. Elige un juego y pulsa **Jugar**. Con **Ⓨ** o **⋯** cambias las opciones de ese juego, y
   **Desinstalar juego** borra su carpeta (las partidas y los ajustes se conservan).
4. En partida, desliza desde el borde izquierdo, pulsa el botón de atrás, el botón central del mando
   o Select + Start para abrir el menú.

Si un juego se cierra por un error, al volver a la biblioteca verás el motivo y podrás guardar el
log (en `CapyPS5/logs/`). Adjúntalo al reportar el fallo.

## Compatibilidad

Más de 100 juegos funcionan correctamente, según los informes de los testers. La lista se había vuelto demasiado larga para mantenerla juego a juego, así que ya no se mantiene aquí.

Medido en una AYN Odin 3 (Snapdragon 8 Elite) y según los testers en otros móviles (Snapdragon 8 Elite, 8 Gen 3 y 888, Dimensity con Mali). Los resultados cambian con la GPU y el driver. Los juegos 2D más pequeños van bien; los grandes de Unreal Engine arrancan pero van lentos, así que empiezan al 25 % de resolución (se cambia en Ajustes). CapyPS5 Framegen (Ajustes → Rendimiento) puede mostrar a 60 FPS un juego que va a 30.

## Retrocompatibilidad con PS4

Una PS5 ejecuta los juegos de PS4 en su propio hardware, y CapyPS5 hace lo mismo por software: los
juegos de PS4 usan el mismo JIT x86-64, las mismas librerías del sistema y el mismo renderizador
Vulkan que los de PS5. Solo se añade lo que la PS4 hace de otra forma:

- **GPU:** los shaders y registros GCN (gfx7) de la PS4, su teselado de texturas y sus render
  targets, y sus borrados rápidos y la compresión de profundidad.
- **Sistema:** la `libSceGnmDriver` de PS4, los ejecutables de PS4 y los módulos que traen los
  juegos, el mapa de memoria de PS4, y las API de partidas guardadas y trofeos de PS4.

Los juegos de PS4 se encuentran igual que los de PS5 (carpeta con `eboot.bin` y
`sce_sys/param.sfo`) y llevan la marca **PS4** en la biblioteca. El soporte es nuevo: los juegos 2D
y de Unity son los que mejor van, los de Unreal Engine 4 arrancan pero van lentos, y muchos todavía
no arrancan. Los reportes ayudan, igual que con los de PS5.

## Compilar

Requisitos: Android NDK 28.2, CMake 3.31, Ninja y un JDK 17.

1. Configura y compila el núcleo:

   ```
   cmake -S core -B build-android-arm64 -G Ninja \
     -DCMAKE_TOOLCHAIN_FILE=<ndk>/build/cmake/android.toolchain.cmake \
     -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31 -DCMAKE_BUILD_TYPE=Release \
     -DKYTY_BUILD_LAUNCHER=OFF
   ninja -C build-android-arm64 capyps5
   ```

2. Copia en `android/app/src/main/jniLibs/arm64-v8a/`, pasadas por `llvm-strip --strip-debug`:
   `libcapyps5.so`, los cuatro hooks de libadrenotools que se compilan con ella (`libmain_hook.so`,
   `libfile_redirect_hook.so`, `libgsl_alloc_hook.so`, `libhook_impl.so`) y `libc++_shared.so` del
   NDK (`<ndk>/toolchains/llvm/prebuilt/<host>/sysroot/usr/lib/aarch64-linux-android/`).

3. Genera la APK desde `android/`: `./gradlew assembleDebug` (o `assembleRelease`, firmada con tu
   propia clave).

## Créditos

- **Ghael-V**, autor de CapyPS5.
- **Madelein**, por el logo de CapyPS5.
- KytyPS5 y el Kyty original de InoriRus, y el proyecto FEX, sobre los que se construye CapyPS5.

## Licencia

CapyPS5 es software libre bajo la **GNU General Public License v2** (`GPL-2.0-only`, `LICENSE`).
Cada archivo de código indica en su cabecera SPDX sus titulares de copyright y su licencia: el código
propio es © 2026 CapyPS5 Project, y el derivado conserva el crédito de KytyPS5 y del Kyty original de
InoriRus (MIT, aviso en `LICENSES/Kyty-MIT.txt`). Quien redistribuya o haga un fork debe conservar
esas cabeceras y ofrecer el código fuente. Los componentes de terceros y sus licencias están en
`docs/THIRD_PARTY_NOTICES.md`.
