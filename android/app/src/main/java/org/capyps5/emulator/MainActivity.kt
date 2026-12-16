// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-2.0-only

package org.capyps5.emulator

import android.content.Intent
import android.os.Bundle
import android.os.Environment
import androidx.activity.compose.setContent
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import org.capyps5.emulator.aiconfig.AiConfigStore
import org.capyps5.emulator.aiconfig.AiRevertedDialog
import org.capyps5.emulator.model.GameItem
import org.capyps5.emulator.library.GameMoveService
import org.capyps5.emulator.pkg.PkgInstallService
import org.capyps5.emulator.ui.NavKey
import org.capyps5.emulator.ui.OnNavKey
import org.capyps5.emulator.ui.screens.HomeScreen
import org.capyps5.emulator.ui.theme.Capy
import org.capyps5.emulator.ui.theme.CapyPS5Theme
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import androidx.compose.ui.res.stringResource
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.capyps5.emulator.ui.components.MoveDialog
import org.capyps5.emulator.ui.components.PkgDialog
import org.capyps5.emulator.ui.components.SupportDialog
import org.capyps5.emulator.ui.components.UpdateDialog
import org.capyps5.emulator.ui.components.WhatsNewDialog

/** Launcher: game library and settings. Each game runs in GameActivity, in its own process. */
class MainActivity : CapyActivity() {

    private lateinit var settings: Settings
    private val libraryDir get() = File(settings.libraryPath)
    // Bumped when all-files access may have just been granted, so the library is scanned again.
    private var storageCheck by mutableIntStateOf(0)
    // Fatal report the last game session left behind, shown once when the launcher returns.
    private var lastError by mutableStateOf<String?>(null)
    // Newer release found at start, and whether this launch shows the support card.
    private var update by mutableStateOf<Release?>(null)
    private var showSupport by mutableStateOf(false)
    // First start after an update: the "what's new" card for the installed version.
    private var showWhatsNew by mutableStateOf(false)
    // Games whose recommended settings were undone after a failed start, told once.
    private var aiReverted by mutableStateOf<List<AiConfigStore.Notice>>(emptyList())
    // Game whose options another app asked to open (ExternalActionActivity), by eboot path.
    private var openOptionsFor by mutableStateOf<String?>(null)
    // Bumped each time the launcher is shown again, e.g. after a game.
    private var resumes by mutableIntStateOf(0)
    // The install progress card was put away; the install goes on and its result still shows.
    private var pkgDialogHidden by mutableStateOf(false)
    private var moveDialogHidden by mutableStateOf(false)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        settings = Settings(this)
        // Games are read by path, which needs all-files access; a fresh install asks for it once.
        if (!Environment.isExternalStorageManager()) {
            runCatching {
                startActivity(
                    Intent(android.provider.Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION)
                        .setData(android.net.Uri.parse("package:$packageName"))
                )
            }
        } else if (!libraryDir.exists()) {
            runCatching { libraryDir.mkdirs() }
        }

        val versionText = Updater.versionText(this)
        val installed = Updater.installedVersion(this)
        if (savedInstanceState == null) {
            val launches = settings.countLaunch()
            showSupport = launches % SUPPORT_EVERY == 0
            // Shown after an update, not on a fresh install; v0.0.1 did not record a version, so
            // an earlier launch also counts as an update.
            val seen = settings.lastSeenVersion
            showWhatsNew = seen != installed && (seen.isNotEmpty() || launches > 1)
            settings.lastSeenVersion = installed
            if (settings.updateChecks) {
                lifecycleScope.launch {
                    update = Updater.checkForUpdate(installed)?.takeIf { it.tag != settings.skippedRelease }
                }
            }
        }
        openOptionsFor = intent?.getStringExtra(EXTRA_OPEN_OPTIONS)
        // `adb shell am start ... --es launch_elf <path> [--es launch_dir <dir>]` starts a game directly.
        // A game archive (.zar) can be given as launch_elf too.
        intent?.getStringExtra("launch_elf")?.takeIf { File(it).exists() }?.let { elf ->
            val file = File(elf)
            if (org.capyps5.emulator.library.ArchiveGames.isArchive(file)) {
                GameItem.fromArchive(file, cacheDir)?.let(::launchGame)
            } else {
                val dir = File(intent.getStringExtra("launch_dir") ?: file.parent ?: "")
                launchGame(GameItem.fromGameDir(dir, file))
            }
        }

        // `adb shell am start ... --es install_pkg <path>` installs a package file into the main library folder.
        // With the launcher already open add `--activity-single-top`, or the intent only brings it forward.
        intent?.let(::installPkgExtra)

        setContent {
            CapyPS5Theme {
                val games = remember { mutableStateListOf<GameItem>() }
                LaunchedEffect(settings.libraryPaths, storageCheck) {
                    games.clear()
                    games.addAll(scanLibrary())
                }
                val pkgState by PkgInstallService.state.collectAsState()
                val moveState by GameMoveService.state.collectAsState()
                Box(Modifier.fillMaxSize()) {
                    HomeScreen(
                        games = games,
                        libraryPath = settings.libraryPath,
                        settings = settings,
                        versionText = versionText,
                        onGameSelected = ::launchGame,
                        onAddGameFile = { uriString ->
                            lifecycleScope.launch {
                                // A PS4/PS5 package is installed into the library instead of launched.
                                if (uriString.startsWith("content://")) {
                                    val uri = android.net.Uri.parse(uriString)
                                    if (withContext(Dispatchers.IO) { PkgInstallService.isPackage(this@MainActivity, uri) }) {
                                        runCatching {
                                            contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
                                        }
                                        pkgDialogHidden = false
                                        PkgInstallService.start(this@MainActivity, uri, settings.installPath)
                                        return@launch
                                    }
                                }
                                // Content-resolver reads of a picked eboot can be large;
                                // keep them off the main thread, then launch the game.
                                val localFile = withContext(Dispatchers.IO) {
                                    if (uriString.startsWith("content://")) {
                                        copyUriToLocal(android.net.Uri.parse(uriString))
                                    } else {
                                        File(uriString)
                                    }
                                }
                                if (localFile != null && localFile.exists()) {
                                    val newGame = GameItem(
                                        titleId = "LOCAL",
                                        titleName = localFile.name,
                                        directoryPath = localFile.parent ?: filesDir.absolutePath,
                                        elfPath = localFile.absolutePath,
                                    )
                                    games.add(newGame)
                                    launchGame(newGame)
                                }
                            }
                        },
                        onRefresh = {
                            games.clear()
                            games.addAll(scanLibrary())
                        },
                        onLibraryPicked = { settings.addLibraryPath(it) },
                        onClearShaderCache = ::clearShaderCache,
                        onSaveLog = ::saveLog,
                        openOptionsFor = openOptionsFor,
                        onOptionsOpened = { openOptionsFor = null },
                        refreshKey = resumes,
                        overlayActive = (pkgState != PkgInstallService.State.Idle && !pkgDialogHidden) ||
                            (moveState != GameMoveService.State.Idle && !moveDialogHidden) ||
                            lastError != null || aiReverted.isNotEmpty() || showWhatsNew || update != null || showSupport,
                    )
                    // One notice at a time: the crash report, undone recommended settings, what's new,
                    // an update, the support card.
                    val report = lastError
                    val pending = update
                    // A finished install shows up in the library at once.
                    LaunchedEffect(pkgState) {
                        if (pkgState is PkgInstallService.State.Done) {
                            games.clear()
                            games.addAll(scanLibrary())
                        }
                        if (pkgState !is PkgInstallService.State.Running) pkgDialogHidden = false
                    }
                    // A moved game is found again in its new folder.
                    LaunchedEffect(moveState) {
                        if (moveState is GameMoveService.State.Done) {
                            games.clear()
                            games.addAll(scanLibrary())
                        }
                        if (moveState !is GameMoveService.State.Running) moveDialogHidden = false
                    }
                    when {
                        pkgState != PkgInstallService.State.Idle && !pkgDialogHidden -> PkgDialog(
                            state = pkgState,
                            onHide = { pkgDialogHidden = true },
                            onCancel = { PkgInstallService.cancel(this@MainActivity) },
                            onClose = { PkgInstallService.acknowledge() },
                        )
                        moveState != GameMoveService.State.Idle && !moveDialogHidden -> MoveDialog(
                            state = moveState,
                            onHide = { moveDialogHidden = true },
                            onCancel = { GameMoveService.cancel(this@MainActivity) },
                            onClose = { GameMoveService.acknowledge() },
                        )
                        report != null -> CrashDialog(
                            report = report,
                            onSaveLog = ::saveLog,
                            onClose = { lastError = null },
                        )
                        aiReverted.isNotEmpty() -> AiRevertedDialog(aiReverted) {
                            AiConfigStore.clearNotices(this@MainActivity, aiReverted.map { it.titleId })
                            aiReverted = emptyList()
                        }
                        showWhatsNew -> WhatsNewDialog(version = installed, onClose = { showWhatsNew = false })
                        pending != null -> UpdateDialog(
                            release = pending,
                            installed = installed,
                            onSkip = {
                                settings.skippedRelease = pending.tag
                                update = null
                            },
                            onClose = { update = null },
                        )
                        showSupport -> SupportDialog(onClose = { showSupport = false })
                    }
                }
            }
        }
    }

    override fun onResume() {
        super.onResume()
        InputRouter.setRouteToUi(true)
        resumes++
        // Returning from the all-files access screen: scan again now that the folder is readable.
        if (Environment.isExternalStorageManager()) storageCheck++
        // Returning from a game that closed itself: show why, once.
        val report = GameActivity.errorFile(this)
        if (report.exists()) {
            lastError = runCatching { report.readText() }.getOrNull()?.takeIf { it.isNotBlank() }
            report.delete()
        }
        // A game that failed on unconfirmed recommended settings gets its settings back now. The
        // game process may still be ending right after a crash: look again a little later.
        recoverAiConfig()
        lifecycleScope.launch {
            kotlinx.coroutines.delay(3_000)
            recoverAiConfig()
        }
    }

    private fun recoverAiConfig() {
        aiReverted = runCatching { AiConfigStore.recover(this, settings) }.getOrDefault(aiReverted)
    }

    /** Starts [game]; settings a failed launch left behind are put back first. */
    private fun launchGame(game: GameItem) {
        recoverAiConfig()
        GameActivity.launch(this, game)
    }

    private fun installPkgExtra(intent: Intent) {
        val pkg = intent.getStringExtra("install_pkg") ?: return
        android.util.Log.i("CapyPS5-Pkg", "install_pkg $pkg (exists=${File(pkg).isFile}, root=${settings.installPath})")
        if (File(pkg).isFile) PkgInstallService.start(this, android.net.Uri.fromFile(File(pkg)), settings.installPath)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        installPkgExtra(intent)
        intent.getStringExtra(EXTRA_OPEN_OPTIONS)?.let { openOptionsFor = it }
    }

    companion object {
        private const val SUPPORT_EVERY = 10

        /** Eboot path of a library game whose options open on start. */
        const val EXTRA_OPEN_OPTIONS = "open_options"
    }

    /** Deletes the persisted pipeline cache of one game, or of every game when [titleId] is null. */
    private fun clearShaderCache(titleId: String?): String {
        val dir = File(filesDir, "_PipelineCache")
        val files = dir.listFiles()?.filter { titleId == null || it.name == "$titleId.bin" } ?: emptyList()
        val removed = files.count { it.delete() }
        return getString(if (removed == 0) R.string.shader_cache_empty else R.string.shader_cache_cleared)
    }

    /** Games of every library folder, by name; a game found in two folders shows once. */
    private fun scanLibrary(): List<GameItem> =
        settings.libraryPaths.flatMap { GameItem.scan(File(it), cacheDir) }
            .distinctBy { it.elfPath }
            .sortedBy { it.titleName.lowercase() }

    /**
     * Writes this app's recent log (both processes share the app's UID, so the game's lines are
     * included) next to the game library, where users can find and attach it.
     */
    private fun saveLog(): String? = runCatching {
        val dir = File(libraryDir, "logs").apply { mkdirs() }
        val stamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date())
        val file = File(dir, "capyps5-$stamp.txt")
        val process = Runtime.getRuntime().exec(arrayOf("logcat", "-d", "-v", "time"))
        process.inputStream.use { input -> file.outputStream().use { output -> input.copyTo(output) } }
        process.waitFor()
        file.absolutePath
    }.getOrNull()

    private fun copyUriToLocal(uri: android.net.Uri): File? = try {
        var name = "eboot.bin"
        contentResolver.query(uri, null, null, null, null)?.use { cursor ->
            if (cursor.moveToFirst()) {
                val idx = cursor.getColumnIndex(android.provider.OpenableColumns.DISPLAY_NAME)
                if (idx != -1) cursor.getString(idx)?.let { name = it }
            }
        }
        val targetDir = File(filesDir, "imported").apply { mkdirs() }
        val targetFile = File(targetDir, name)
        contentResolver.openInputStream(uri)?.use { input ->
            targetFile.outputStream().use { output -> input.copyTo(output) }
        }
        targetFile
    } catch (_: Exception) {
        null
    }
}

@Composable
private fun CrashDialog(report: String, onSaveLog: () -> String?, onClose: () -> Unit) {
    var savedPath by remember { mutableStateOf<String?>(null) }
    var focused by remember { mutableIntStateOf(0) }
    val failedText = stringResource(R.string.log_save_failed)
    val actions = listOf(
        stringResource(R.string.save_log) to { savedPath = onSaveLog() ?: failedText },
        stringResource(R.string.close) to onClose,
    )
    OnNavKey { key ->
        when (key) {
            NavKey.Left -> focused = (focused - 1).mod(actions.size)
            NavKey.Right -> focused = (focused + 1).mod(actions.size)
            NavKey.Confirm -> actions[focused].second()
            NavKey.Back -> onClose()
            else -> Unit
        }
    }
    Box(Modifier.fillMaxSize().background(Capy.Scrim), contentAlignment = Alignment.Center) {
        Column(
            modifier = Modifier
                .width(560.dp)
                .background(Capy.Surface, RoundedCornerShape(16.dp))
                .padding(22.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Text(stringResource(R.string.crash_title), style = MaterialTheme.typography.titleLarge, color = Capy.Bad)
            Text(
                report.trim(),
                style = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace),
                color = Capy.TextSecondary,
                modifier = Modifier.heightIn(max = 220.dp).verticalScroll(rememberScrollState()),
            )
            savedPath?.let {
                Text(stringResource(R.string.log_saved_in_multiline, it), style = MaterialTheme.typography.bodySmall, color = Capy.TextPrimary)
            }
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                actions.forEachIndexed { i, (label, action) ->
                    Text(
                        label,
                        style = MaterialTheme.typography.labelLarge,
                        color = Color.White,
                        modifier = Modifier
                            .background(if (i == focused) Capy.Accent else Capy.SurfaceHigh, RoundedCornerShape(50))
                            .clickable { focused = i; action() }
                            .padding(horizontal = 18.dp, vertical = 9.dp),
                    )
                }
            }
        }
    }
}
