// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-2.0-only

package org.capyps5.emulator.pkg

import android.content.Context
import android.os.StatFs
import java.io.File

/**
 * Installs a package into a library folder as `<TITLE_ID>/` (eboot.bin and sce_sys at the top, as
 * the library expects). The files are written to a hidden folder first and moved in at the end, so
 * a failed or cancelled install leaves nothing half-written; an update is laid over the base game.
 */
class PkgInstaller(private val context: Context, private val root: File) {

    class Result(val titleId: String, val directory: File, val isPatch: Boolean)

    /** [onProgress] gets bytes written and the total; [cancelled] is polled while copying. */
    fun install(source: PkgSource, onProgress: (Long, Long) -> Unit, cancelled: () -> Boolean): Result {
        val pkg = Ps4Pkg.open(source)
        if (pkg.isAddOn) throw PkgException(PkgException.Reason.AddOn, pkg.contentId)
        if (pkg.isDeltaPatch) throw PkgException(PkgException.Reason.DeltaPatch, pkg.contentId)

        // A key the user added for this package wins over the fake-signed keyset.
        val fs = PkgKeys.ekpfsFor(context, pkg.contentId, pkg.titleId)?.let(pkg::openFileSystem)
            ?: pkg.fakeEkpfs()?.let(pkg::openFileSystem)
            ?: throw PkgException(PkgException.Reason.NeedsKey, pkg.contentId)

        val target = File(root, pkg.titleId)
        if (!pkg.isPatch && File(target, "eboot.bin").exists()) {
            throw PkgException(PkgException.Reason.Installed, target.absolutePath)
        }
        val files = fs.files()
        val sceSys = pkg.sceSysFiles()
        val total = files.sumOf { it.size } + sceSys.sumOf { it.second.size.toLong() }
        root.mkdirs()
        val free = runCatching { StatFs(root.absolutePath).availableBytes }.getOrDefault(Long.MAX_VALUE)
        if (free < total + SPACE_MARGIN) {
            throw PkgException(PkgException.Reason.NoSpace, "${total + SPACE_MARGIN - free}")
        }

        val staging = File(root, ".${pkg.titleId}.installing")
        staging.deleteRecursively()
        staging.mkdirs()
        val stagingPath = staging.canonicalPath + File.separator
        var done = 0L
        try {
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
            if (!File(staging, "eboot.bin").exists() && !pkg.isPatch) {
                throw PkgException(PkgException.Reason.Corrupt, "no eboot.bin in the package")
            }
            moveInto(staging, target)
        } finally {
            staging.deleteRecursively()
        }
        return Result(pkg.titleId, target, pkg.isPatch)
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
    }
}
