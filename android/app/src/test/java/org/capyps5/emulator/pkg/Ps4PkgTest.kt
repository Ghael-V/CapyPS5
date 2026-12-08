// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-2.0-only

package org.capyps5.emulator.pkg

import java.io.File
import java.io.RandomAccessFile
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assume.assumeTrue
import org.junit.Test

/**
 * Opens a package and checks every extracted file against a folder of expected files. Run with
 * -Dcapy.pkg=<file.pkg> -Dcapy.expected=<dir with TITLE_ID/...>; skipped otherwise.
 */
class Ps4PkgTest {
    @Test
    fun extractsFakeSignedPackage() {
        val pkgPath = System.getProperty("capy.pkg")
        val expectedRoot = System.getProperty("capy.expected")
        assumeTrue(pkgPath != null && expectedRoot != null)
        RandomAccessFile(pkgPath, "r").use { raf ->
            val source = object : PkgSource {
                override val size = raf.length()
                override fun readFully(position: Long, buf: ByteArray, offset: Int, length: Int) {
                    raf.seek(position)
                    raf.readFully(buf, offset, length)
                }
            }
            val pkg = Ps4Pkg.open(source)
            val expected = File(expectedRoot, pkg.titleId)
            val ekpfs = pkg.fakeEkpfs()
            assertNotNull("fake EKPFS", ekpfs)
            val fs = pkg.openFileSystem(ekpfs!!)
            assertNotNull("PFS image", fs)
            val out = File(System.getProperty("java.io.tmpdir"), "capy-pkg-test").apply { deleteRecursively() }
            val files = fs!!.files()
            for (file in files) fs.extract(file, File(out, file.path)) {}
            for ((name, data) in pkg.sceSysFiles()) File(out, "sce_sys/$name").apply { parentFile?.mkdirs() }.writeBytes(data)
            val want = expected.walkTopDown().filter { it.isFile }.map { it.relativeTo(expected).invariantSeparatorsPath }.sorted().toList()
            val got = out.walkTopDown().filter { it.isFile }.map { it.relativeTo(out).invariantSeparatorsPath }.sorted().toList()
            assertEquals(want, got)
            for (path in want) assertArrayEquals(path, File(expected, path).readBytes(), File(out, path).readBytes())
            println("OK ${pkg.contentId}: ${want.size} files")
        }
    }
}

/** Extracts the package given by -Pcapy.pkg into -Pcapy.out (no comparison); skipped otherwise. */
class Ps4PkgExtractTest {
    @Test
    fun extractsToFolder() {
        val pkgPath = System.getProperty("capy.pkg")
        val outRoot = System.getProperty("capy.out")
        assumeTrue(pkgPath != null && outRoot != null)
        RandomAccessFile(pkgPath, "r").use { raf ->
            val source = object : PkgSource {
                override val size = raf.length()
                override fun readFully(position: Long, buf: ByteArray, offset: Int, length: Int) {
                    raf.seek(position)
                    raf.readFully(buf, offset, length)
                }
            }
            val pkg = Ps4Pkg.open(source)
            val fs = pkg.openFileSystem(pkg.fakeEkpfs()!!)!!
            val out = File(outRoot, pkg.titleId)
            val started = System.nanoTime()
            val files = fs.files()
            for (file in files) fs.extract(file, File(out, file.path)) {}
            for ((name, data) in pkg.sceSysFiles()) File(out, "sce_sys/$name").apply { parentFile?.mkdirs() }.writeBytes(data)
            val ms = (System.nanoTime() - started) / 1_000_000
            println("OK ${pkg.contentId} patch=${pkg.isPatch}: ${files.size} files, ${files.sumOf { it.size }} bytes in $ms ms")
        }
    }
}
