// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-2.0-only

package org.capyps5.emulator.ui.components

import android.text.format.Formatter
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.CheckCircle
import androidx.compose.material.icons.outlined.DriveFileMove
import androidx.compose.material.icons.outlined.ErrorOutline
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import org.capyps5.emulator.R
import org.capyps5.emulator.library.GameMove.Reason
import org.capyps5.emulator.library.GameMoveService.State
import org.capyps5.emulator.ui.theme.Capy

/** Progress, result or error of moving a game to another library folder. */
@Composable
fun MoveDialog(state: State, onHide: () -> Unit, onCancel: () -> Unit, onClose: () -> Unit) {
    val context = LocalContext.current
    when (state) {
        State.Idle -> Unit
        is State.Running -> NoticeDialog(
            title = stringResource(R.string.move_running),
            icon = Icons.Outlined.DriveFileMove,
            actions = listOf(
                NoticeAction(stringResource(R.string.pkg_hide), onClick = onHide),
                NoticeAction(stringResource(R.string.pkg_cancel), onClick = onCancel),
            ),
            onBack = onHide,
        ) {
            Text(state.name, style = MaterialTheme.typography.bodyMedium, color = Capy.TextPrimary)
            if (state.total > 0) {
                LinearProgressIndicator(progress = { state.done.toFloat() / state.total }, modifier = Modifier.fillMaxWidth())
                Text(
                    stringResource(
                        R.string.pkg_progress,
                        Formatter.formatShortFileSize(context, state.done),
                        Formatter.formatShortFileSize(context, state.total),
                        (state.done * 100 / state.total).toInt(),
                    ),
                    style = MaterialTheme.typography.bodySmall, color = Capy.TextSecondary,
                )
            } else {
                LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
            }
            Text(stringResource(R.string.move_background_note), style = MaterialTheme.typography.bodySmall, color = Capy.TextSecondary)
        }
        is State.Done -> NoticeDialog(
            title = stringResource(R.string.move_done_title),
            icon = Icons.Outlined.CheckCircle,
            actions = listOf(NoticeAction(stringResource(R.string.close), onClick = onClose)),
            onBack = onClose,
        ) {
            Text(stringResource(R.string.move_done, state.name), style = MaterialTheme.typography.bodyMedium, color = Capy.TextPrimary)
            Text(state.directory, style = MaterialTheme.typography.bodySmall, color = Capy.TextSecondary)
        }
        is State.Failed -> NoticeDialog(
            title = stringResource(if (state.reason == Reason.Cancelled) R.string.move_cancelled_title else R.string.move_failed_title),
            icon = Icons.Outlined.ErrorOutline,
            actions = listOf(NoticeAction(stringResource(R.string.close), onClick = onClose)),
            onBack = onClose,
        ) {
            val text = when (state.reason) {
                Reason.SameFolder -> stringResource(R.string.move_err_same)
                Reason.Exists -> stringResource(R.string.move_err_exists, state.detail)
                Reason.NoSpace -> stringResource(
                    R.string.pkg_err_space, Formatter.formatShortFileSize(context, state.detail.toLongOrNull() ?: 0),
                )
                Reason.Cancelled -> stringResource(R.string.move_err_cancelled)
                null -> stringResource(R.string.move_err_other, state.detail)
            }
            Text(text, style = MaterialTheme.typography.bodyMedium, color = Capy.TextPrimary)
        }
    }
}
