// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-2.0-only

package org.capyps5.emulator.pkg

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.Uri
import android.os.IBinder
import android.os.ParcelFileDescriptor
import android.os.SystemClock
import android.provider.OpenableColumns
import java.io.File
import java.io.FileInputStream
import java.io.IOException
import java.nio.ByteBuffer
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import org.capyps5.emulator.MainActivity
import org.capyps5.emulator.R

/** Installs one package at a time in the foreground, so it keeps going while the app is in the background. */
class PkgInstallService : Service() {

    sealed interface State {
        data object Idle : State
        data class Running(val name: String, val done: Long, val total: Long) : State
        data class Done(val titleId: String, val name: String, val directory: String, val isPatch: Boolean) : State
        data class Failed(val reason: PkgException.Reason?, val detail: String) : State
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    @Volatile private var cancelRequested = false

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_CANCEL) {
            cancelRequested = true
            if (mutableState.value !is State.Running) stopSelf(startId)
            return START_NOT_STICKY
        }
        val uri = intent?.data
        val root = intent?.getStringExtra(EXTRA_ROOT)
        if (uri == null || root == null || mutableState.value is State.Running) {
            if (mutableState.value !is State.Running) stopSelf(startId)
            return START_NOT_STICKY
        }
        val name = displayName(uri)
        cancelRequested = false
        mutableState.value = State.Running(name, 0, 0)
        startForeground(NOTIFICATION_ID, notification(name, 0, 0), ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        scope.launch {
            mutableState.value = runCatching { install(uri, File(root), name) }.getOrElse { error ->
                State.Failed((error as? PkgException)?.reason, error.message ?: error.javaClass.simpleName)
            }
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
        }
        return START_NOT_STICKY
    }

    private fun install(uri: Uri, root: File, name: String): State {
        val pfd = contentResolver.openFileDescriptor(uri, "r") ?: throw IOException("cannot open $uri")
        pfd.use { descriptor ->
            FileInputStream(descriptor.fileDescriptor).channel.use { channel ->
                val source = object : PkgSource {
                    override val size = channel.size()
                    override fun readFully(position: Long, buf: ByteArray, offset: Int, length: Int) {
                        val bb = ByteBuffer.wrap(buf, offset, length)
                        var pos = position
                        while (bb.hasRemaining()) {
                            val n = channel.read(bb, pos)
                            if (n < 0) throw IOException("unexpected end of file")
                            pos += n
                        }
                    }
                }
                var lastUpdate = 0L
                val manager = getSystemService(NotificationManager::class.java)
                val result = PkgInstaller(this, root).install(
                    source,
                    nativePath = "/proc/self/fd/${descriptor.fd}",
                    onProgress = { done, total ->
                        val now = SystemClock.elapsedRealtime()
                        if (now - lastUpdate >= 400 || done == total) {
                            lastUpdate = now
                            mutableState.value = State.Running(name, done, total)
                            manager.notify(NOTIFICATION_ID, notification(name, done, total))
                        }
                    },
                    cancelled = { cancelRequested },
                )
                val title = runCatching { org.capyps5.emulator.model.GameItem.fromGameDir(result.directory).titleName }
                    .getOrNull()?.takeIf { it.isNotBlank() } ?: result.titleId
                return State.Done(result.titleId, title, result.directory.absolutePath, result.isPatch)
            }
        }
    }

    private fun displayName(uri: Uri): String = runCatching {
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        }
    }.getOrNull() ?: uri.lastPathSegment ?: "package.pkg"

    private fun notification(name: String, done: Long, total: Long): Notification {
        val manager = getSystemService(NotificationManager::class.java)
        if (manager.getNotificationChannel(CHANNEL) == null) {
            manager.createNotificationChannel(
                NotificationChannel(CHANNEL, getString(R.string.pkg_channel), NotificationManager.IMPORTANCE_LOW)
            )
        }
        val open = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP),
            PendingIntent.FLAG_IMMUTABLE,
        )
        val cancel = PendingIntent.getService(
            this, 1, Intent(this, PkgInstallService::class.java).setAction(ACTION_CANCEL), PendingIntent.FLAG_IMMUTABLE,
        )
        val percent = if (total > 0) (done * 100 / total).toInt() else 0
        return Notification.Builder(this, CHANNEL)
            .setSmallIcon(android.R.drawable.stat_sys_download)
            .setContentTitle(getString(R.string.pkg_installing))
            .setContentText(name)
            .setProgress(100, percent, total == 0L)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(open)
            .addAction(Notification.Action.Builder(null, getString(R.string.pkg_cancel), cancel).build())
            .build()
    }

    override fun onDestroy() {
        cancelRequested = true
        scope.cancel()
        super.onDestroy()
    }

    companion object {
        private const val CHANNEL = "pkg_install"
        private const val NOTIFICATION_ID = 0x504B47
        private const val EXTRA_ROOT = "root"
        private const val ACTION_CANCEL = "org.capyps5.emulator.pkg.CANCEL"

        private val mutableState = MutableStateFlow<State>(State.Idle)
        val state: StateFlow<State> = mutableState

        fun start(context: Context, uri: Uri, root: String) {
            context.startForegroundService(
                Intent(context, PkgInstallService::class.java).setData(uri).putExtra(EXTRA_ROOT, root)
                    .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            )
        }

        fun cancel(context: Context) {
            context.startService(Intent(context, PkgInstallService::class.java).setAction(ACTION_CANCEL))
        }

        /** Clears a finished or failed result once the launcher has shown it. */
        fun acknowledge() {
            if (mutableState.value !is State.Running) mutableState.value = State.Idle
        }

        /** Whether the picked document starts like a PS4 or PS5 package. */
        fun isPackage(context: Context, uri: Uri): Boolean = runCatching {
            context.contentResolver.openInputStream(uri)?.use { input ->
                val head = ByteArray(4)
                input.read(head) == 4 && Ps4Pkg.looksLikePackage(head)
            } ?: false
        }.getOrDefault(false)
    }
}
