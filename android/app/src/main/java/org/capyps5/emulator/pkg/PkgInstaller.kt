// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-2.0-only

package org.capyps5.emulator.pkg

import android.content.Context
import android.os.StatFs
import java.io.File
import org.capyps5.emulator.NativeBridge

/**
 * Installs a package into a library folder as `<TITLE_ID>/` (eboot.bin and sce_sys at the top, as
 * the library expects). The files are written to a hidden folder first and moved in at the end, so
 * a failed or cancelled install leaves nothing half-written; an update is laid over the base game.
 *
 * PS4 packages are read here; PS5 packages (fake/debug only) by the native reader, which needs a
 * file path: [nativePath] is one for the same file (e.g. /proc/self/fd/N).
 */
class PkgInstaller(private val context: Context, private val root: File) {

    class Result(val titleId: String, val directory: File, val isPatch: Boolean)

    /** [onProgress] gets bytes written and the total; [cancelled] is polled while copying. */
    fun install(source: PkgSource, nativePath: String, onProgress: (Long, Long) -> Unit, cancelled: () -> Boolean): Result {
        val head = ByteArray(4)
        source.readFully(0, head, 0, 4)
        return if (Ps4Pkg.isPs5(head)) installPs5(nativePath, onProgress, cancelled) else installPs4(source, onProgress, cancelled)
    }

    private fun installPs4(source: PkgSource, onProgress: (Long, Long) -> Unit, cancelled: () -> Boolean): Result {
        val pkg = Ps4Pkg.open(source)
        if (pkg.isAddOn) throw PkgException(PkgException.Reason.AddOn, pkg.contentId)
        if (pkg.isDeltaPatch) throw PkgException(PkgException.Reason.DeltaPatch, pkg.contentId)

        // A key the user added for this package wins over the fake-signed keyset.
        val fs = PkgKeys.ekpfsFor(context, pkg.contentId, pkg.titleId)?.let(pkg::openFileSystem)
            ?: pkg.fakeEkpfs()?.let(pkg::openFileSystem)
            ?: throw PkgException(PkgException.Reason.NeedsKey, pkg.contentId)

        val files = fs.files()
        val sceSys = pkg.sceSysFiles()
        val total = files.sumOf { it.size } + sceSys.sumOf { it.second.size.toLong() }
        return staged(pkg.titleId, pkg.isPatch, total) { staging ->
            val stagingPath = staging.canonicalPath + File.separator
            var done = 0L
            for (file in files) {
                val out = File(staging, file.path)
                if (!out.canonicalPath.startsWith(stagingPath)) continue
                fs.extract(file, out) { n ->
                    if (cancelled()) throw PkgException(PkgException.Reason.Cancelled, "cancelled")
                    done += n
                    onProgress(done, total)
                }
            }
            for ((name, data) in sceSys) {
                val out = File(staging, "sce_sys/$name")
                if (!out.canonicalPath.startsWith(stagingPath)) continue
                out.parentFile?.mkdirs()
                out.writeBytes(data)
                done += data.size
                onProgress(done, total)
            }
        }
    }

    private fun installPs5(path: String, onProgress: (Long, Long) -> Unit, cancelled: () -> Boolean): Result {
        // Kraken blocks are decoded by the bundled helper program, run from nativeLibraryDir.
        NativeBridge.nativeSetKrakenHelper(File(context.applicationInfo.nativeLibraryDir, "libooz_helper.so").path)
        val info = NativeBridge.nativePs5PkgInfo(path).let(::checkNative).split('\t')
        val titleId = info.getOrNull(0)?.takeIf { TITLE_ID.matches(it) }
            ?: throw PkgException(PkgException.Reason.Corrupt, "no title id")
        val total = info.getOrNull(2)?.toLongOrNull() ?: 0L
        // PS5 packages carry no reliable update marker; an existing game is updated in place.
        val isPatch = File(root, "$titleId/eboot.bin").exists()
        return staged(titleId, isPatch, total) { staging ->
            checkNative(
                NativeBridge.nativePs5PkgExtract(path, staging.absolutePath) { done, all ->
                    onProgress(done, all)
                    !cancelled()
                }
            )
        }
    }

    /** "" or a value is success; "!Reason\tmessage" becomes the matching [PkgException]. */
    private fun checkNative(result: String): String {
        if (!result.startsWith("!")) return result
        val reason = result.substring(1).substringBefore('\t')
        val message = result.substringAfter('\t', "")
        throw PkgException(
            when (reason) {
                "Retail" -> PkgException.Reason.Ps5Retail
                "Unsupported" -> PkgException.Reason.Unsupported
                "NoSpace" -> PkgException.Reason.NoSpace
                "NotPkg" -> PkgException.Reason.NotPkg
                "Cancelled" -> PkgException.Reason.Cancelled
                "Io" -> throw java.io.IOException(message)
                else -> PkgException.Reason.Corrupt
            },
            message,
        )
    }

    /** Checks space, writes into a hidden staging folder with [write], then moves it into place. */
    private fun staged(titleId: String, isPatch: Boolean, total: Long, write: (File) -> Unit): Result {
        val target = File(root, titleId)
        if (!isPatch && File(target, "eboot.bin").exists()) {
            throw PkgException(PkgException.Reason.Installed, target.absolutePath)
        }
        root.mkdirs()
        val free = runCatching { StatFs(root.absolutePath).availableBytes }.getOrDefault(Long.MAX_VALUE)
        if (free < total + SPACE_MARGIN) {
            throw PkgException(PkgException.Reason.NoSpace, "${total + SPACE_MARGIN - free}")
        }
        val staging = File(root, ".$titleId.installing")
        staging.deleteRecursively()
        staging.mkdirs()
        try {
            write(staging)
            if (!isPatch && !File(staging, "eboot.bin").exists()) {
                throw PkgException(PkgException.Reason.Corrupt, "no eboot.bin in the package")
            }
            moveInto(staging, target)
        } finally {
            staging.deleteRecursively()
        }
        return Result(titleId, target, isPatch)
    }

    /** Moves every file of [from] into [to], replacing files that are already there. */
    private fun moveInto(from: File, to: File) {
        from.walkTopDown().filter { it.isFile }.forEach { file ->
            val dest = File(to, file.relativeTo(from).path)
            dest.parentFile?.mkdirs()
            if (dest.exists()) dest.delete()
            if (!file.renameTo(dest)) {
                file.copyTo(dest, overwrite = true)
                file.delete()
            }
        }
    }

    private companion object {
        const val SPACE_MARGIN = 64L * 1024 * 1024
        val TITLE_ID = Regex("^[A-Z]{4}\\d{5}$")
    }
}
