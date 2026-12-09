// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-2.0-only

package org.capyps5.emulator.library

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.IBinder
import android.os.SystemClock
import java.io.File
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import org.capyps5.emulator.MainActivity
import org.capyps5.emulator.R

/** Moves one game to another library folder in the foreground, so a long copy survives the app going to the background. */
class GameMoveService : Service() {

    sealed interface State {
        data object Idle : State
        data class Running(val name: String, val done: Long, val total: Long) : State
        data class Done(val name: String, val directory: String) : State
        data class Failed(val name: String, val reason: GameMove.Reason?, val detail: String) : State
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
        val source = intent?.getStringExtra(EXTRA_SOURCE)
        val target = intent?.getStringExtra(EXTRA_TARGET)
        val name = intent?.getStringExtra(EXTRA_NAME) ?: source?.let { File(it).name }
        val bytes = intent?.getLongExtra(EXTRA_BYTES, 0L) ?: 0L
        if (source == null || target == null || name == null || mutableState.value is State.Running) {
            if (mutableState.value !is State.Running) stopSelf(startId)
            return START_NOT_STICKY
        }
        cancelRequested = false
        mutableState.value = State.Running(name, 0, bytes)
        startForeground(NOTIFICATION_ID, notification(name, 0, bytes), ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        scope.launch {
            val manager = getSystemService(NotificationManager::class.java)
            var lastUpdate = 0L
            mutableState.value = runCatching {
                val dest = GameMove.move(
                    File(source), bytes, File(target),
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
                State.Done(name, dest.path)
            }.getOrElse { error ->
                State.Failed(name, (error as? GameMove.MoveException)?.reason, error.message ?: error.javaClass.simpleName)
            }
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
        }
        return START_NOT_STICKY
    }

    private fun notification(name: String, done: Long, total: Long): Notification {
        val manager = getSystemService(NotificationManager::class.java)
        if (manager.getNotificationChannel(CHANNEL) == null) {
            manager.createNotificationChannel(
                NotificationChannel(CHANNEL, getString(R.string.move_channel), NotificationManager.IMPORTANCE_LOW)
            )
        }
        val open = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP),
            PendingIntent.FLAG_IMMUTABLE,
        )
        val cancel = PendingIntent.getService(
            this, 1, Intent(this, GameMoveService::class.java).setAction(ACTION_CANCEL), PendingIntent.FLAG_IMMUTABLE,
        )
        val percent = if (total > 0) (done * 100 / total).toInt() else 0
        return Notification.Builder(this, CHANNEL)
            .setSmallIcon(android.R.drawable.stat_sys_upload)
            .setContentTitle(getString(R.string.move_running))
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
        private const val CHANNEL = "game_move"
        private const val NOTIFICATION_ID = 0x4D4F56
        private const val EXTRA_SOURCE = "source"
        private const val EXTRA_TARGET = "target"
        private const val EXTRA_NAME = "name"
        private const val EXTRA_BYTES = "bytes"
        private const val ACTION_CANCEL = "org.capyps5.emulator.library.MOVE_CANCEL"

        private val mutableState = MutableStateFlow<State>(State.Idle)
        val state: StateFlow<State> = mutableState

        /** Moves [source] (a checked removable game folder of [bytes]) into the library folder [target]. */
        fun start(context: Context, source: File, bytes: Long, target: String, name: String) {
            context.startForegroundService(
                Intent(context, GameMoveService::class.java)
                    .putExtra(EXTRA_SOURCE, source.path).putExtra(EXTRA_TARGET, target)
                    .putExtra(EXTRA_NAME, name).putExtra(EXTRA_BYTES, bytes)
            )
        }

        fun cancel(context: Context) {
            context.startService(Intent(context, GameMoveService::class.java).setAction(ACTION_CANCEL))
        }

        /** Clears a finished or failed result once the launcher has shown it. */
        fun acknowledge() {
            if (mutableState.value !is State.Running) mutableState.value = State.Idle
        }
    }
}
