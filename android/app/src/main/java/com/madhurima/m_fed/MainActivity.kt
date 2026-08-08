package com.madhurima.m_fed

import android.annotation.SuppressLint
import android.net.Uri
import android.os.Bundle
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.RadioButton
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import org.json.JSONObject
import java.io.BufferedReader
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class MainActivity : AppCompatActivity() {

    companion object {
        const val DEFAULT_SERVER = "https://mfed-production.up.railway.app"
        const val MIN_USER_POINTS = 6 // need a few of each class to train at all
    }

    private lateinit var serverUrlInput: EditText
    private lateinit var deviceIdInput: EditText
    private lateinit var connStatus: TextView
    private lateinit var dataInfo: TextView
    private lateinit var stats: TextView
    private lateinit var logView: TextView
    private lateinit var logScroll: ScrollView
    private lateinit var plot: PlotView
    private lateinit var runButton: Button
    private lateinit var statusButton: Button
    private lateinit var weightsButton: Button
    private lateinit var connectButton: Button
    private lateinit var userControls: View
    private lateinit var synthHint: View
    private lateinit var roundsContainer: android.widget.LinearLayout
    private lateinit var roundsEmpty: TextView
    private lateinit var logToggle: Button

    /** User-provided points (CSV or manual); persisted in app storage. */
    private val userData = ArrayList<Sample>()
    private var lastGlobalModel: Mlp? = null
    private var prevGlobalModel: Mlp? = null // global BEFORE the last FedAvg
    private var lastAggRound = 0             // round the last FedAvg completed
    private var lastDataset = "blobs" // last recipe seen from the server

    private val csvPicker =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri != null) importCsv(uri)
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        serverUrlInput = findViewById(R.id.server_url)
        deviceIdInput = findViewById(R.id.device_id)
        connStatus = findViewById(R.id.conn_status)
        dataInfo = findViewById(R.id.data_info)
        stats = findViewById(R.id.stats)
        logView = findViewById(R.id.log_view)
        logScroll = findViewById(R.id.log_scroll)
        plot = findViewById(R.id.plot)
        runButton = findViewById(R.id.run_button)
        statusButton = findViewById(R.id.status_button)
        weightsButton = findViewById(R.id.weights_button)
        connectButton = findViewById(R.id.connect_button)
        userControls = findViewById(R.id.user_controls)
        synthHint = findViewById(R.id.synth_hint)
        roundsContainer = findViewById(R.id.rounds_container)
        roundsEmpty = findViewById(R.id.rounds_empty)
        logToggle = findViewById(R.id.log_toggle)
        logToggle.setOnClickListener {
            val showing = logScroll.visibility == View.VISIBLE
            logScroll.visibility = if (showing) View.GONE else View.VISIBLE
            logToggle.text = getString(if (showing) R.string.show else R.string.hide)
        }

        val prefs = getSharedPreferences("m_fed", MODE_PRIVATE)
        serverUrlInput.setText(prefs.getString("server_url", DEFAULT_SERVER))
        deviceIdInput.setText(prefs.getString("device_id", "phoneA"))
        lastDataset = prefs.getString("last_dataset", "blobs") ?: "blobs"

        loadUserData()
        val userMode = prefs.getBoolean("user_mode", false)
        findViewById<RadioButton>(if (userMode) R.id.source_user else R.id.source_synth)
            .isChecked = true
        applySourceVisibility(userMode)

        findViewById<View>(R.id.source_synth).setOnClickListener { onSourceChanged(false) }
        findViewById<View>(R.id.source_user).setOnClickListener { onSourceChanged(true) }
        findViewById<Button>(R.id.load_csv_button).setOnClickListener {
            csvPicker.launch(arrayOf("*/*"))
        }
        findViewById<Button>(R.id.clear_data_button).setOnClickListener {
            userData.clear(); saveUserData(); refreshData()
            log("my-data cleared")
        }
        findViewById<Button>(R.id.add_point_button).setOnClickListener { addManualPoint() }

        connectButton.setOnClickListener { connect() }
        runButton.setOnClickListener { runFederatedRound() }
        statusButton.setOnClickListener { showServerInfo() }
        weightsButton.setOnClickListener { showWeights() }

        refreshData()
        log("welcome — model & training settings come from the server admin")
    }

    // ------------------------------------------------------ data source ----

    private fun isUserMode() = findViewById<RadioButton>(R.id.source_user).isChecked

    private fun onSourceChanged(userMode: Boolean) {
        getSharedPreferences("m_fed", MODE_PRIVATE).edit()
            .putBoolean("user_mode", userMode).apply()
        applySourceVisibility(userMode)
        refreshData()
    }

    private fun applySourceVisibility(userMode: Boolean) {
        userControls.visibility = if (userMode) View.VISIBLE else View.GONE
        synthHint.visibility = if (userMode) View.GONE else View.VISIBLE
    }

    /** The dataset a round trains on, per the current source selection. */
    private fun currentData(dataset: String): List<Sample> =
        if (isUserMode()) userData
        else DataGen.makePrivateData(deviceId(), dataset).first

    @SuppressLint("SetTextI18n")
    private fun refreshData() {
        val data = currentData(lastDataset)
        val n0 = data.count { it.label == 0 }
        val n1 = data.size - n0
        dataInfo.text = if (isUserMode()) {
            if (data.isEmpty()) "No data yet — load a CSV or add points below."
            else "Your data: ${data.size} points ($n0 × class 0, $n1 × class 1)"
        } else {
            "Synthetic \"$lastDataset\" for \"${deviceId()}\": ${data.size} points " +
                    "($n0 / $n1 per class)"
        }
        plot.update(data, lastGlobalModel)
    }

    private fun addManualPoint() {
        val x = findViewById<EditText>(R.id.point_x).text.toString().toDoubleOrNull()
        val y = findViewById<EditText>(R.id.point_y).text.toString().toDoubleOrNull()
        if (x == null || y == null) {
            log("enter numeric x and y first"); return
        }
        if (x !in 0.0..8.0 || y !in 0.0..8.0) {
            log("x and y must be between 0 and 8"); return
        }
        val label = if (findViewById<RadioButton>(R.id.label_1).isChecked) 1 else 0
        userData.add(Sample(x, y, label))
        saveUserData()
        findViewById<EditText>(R.id.point_x).text.clear()
        findViewById<EditText>(R.id.point_y).text.clear()
        refreshData()
    }

    /** CSV: one "x,y,label" per line; header and bad lines are skipped. */
    private fun importCsv(uri: Uri) {
        try {
            val text = contentResolver.openInputStream(uri)!!
                .bufferedReader().use(BufferedReader::readText)
            val imported = ArrayList<Sample>()
            var skipped = 0
            for (line in text.lineSequence()) {
                val parts = line.trim().split(',', ';', '\t').map { it.trim() }
                if (parts.size < 3) { if (line.isNotBlank()) skipped++; continue }
                val x = parts[0].toDoubleOrNull()
                val y = parts[1].toDoubleOrNull()
                val label = parts[2].toIntOrNull()
                if (x == null || y == null || label == null || label !in 0..1 ||
                    x !in 0.0..8.0 || y !in 0.0..8.0) {
                    skipped++; continue
                }
                imported.add(Sample(x, y, label))
            }
            if (imported.isEmpty()) {
                log("CSV import: no valid rows found (need x,y,label — 0≤x,y≤8, label 0/1)")
                return
            }
            userData.clear()
            userData.addAll(imported)
            saveUserData()
            findViewById<RadioButton>(R.id.source_user).isChecked = true
            onSourceChanged(true)
            log("CSV import: ${imported.size} points loaded" +
                    if (skipped > 0) ", $skipped line(s) skipped" else "")
        } catch (e: Exception) {
            log("CSV import failed: ${e.message}")
        }
    }

    private fun userDataFile() = File(filesDir, "user_data.csv")

    private fun saveUserData() {
        userDataFile().writeText(
            userData.joinToString("\n") { "${it.x},${it.y},${it.label}" })
    }

    private fun loadUserData() {
        val f = userDataFile()
        if (!f.exists()) return
        for (line in f.readLines()) {
            val p = line.split(',')
            if (p.size == 3) {
                val x = p[0].toDoubleOrNull(); val y = p[1].toDoubleOrNull()
                val l = p[2].toIntOrNull()
                if (x != null && y != null && l != null) userData.add(Sample(x, y, l))
            }
        }
    }

    // ---------------------------------------------------------- network ----

    private fun deviceId() = deviceIdInput.text.toString().trim().ifEmpty { "phoneA" }
    private fun baseUrl() = serverUrlInput.text.toString().trim().trimEnd('/')

    private fun savePrefs() {
        getSharedPreferences("m_fed", MODE_PRIVATE).edit()
            .putString("server_url", baseUrl())
            .putString("device_id", deviceId())
            .putString("last_dataset", lastDataset)
            .apply()
    }

    /** Connect button: check reachability + approval, pull the config. */
    private fun connect() {
        savePrefs()
        setBusy(true)
        setConn("connecting…", R.color.dim)
        Thread {
            try {
                val (code, m) = httpJsonWithCode(
                    "GET", "${baseUrl()}/model?device_id=${deviceId()}")
                when {
                    code == 403 && m.optString("reason") == "blocked" -> {
                        setConn("✗ blocked", R.color.bad)
                        log("this device is BLOCKED on the server")
                    }
                    code == 403 -> {
                        setConn("⏳ pending approval", R.color.accent)
                        log("connected — waiting for the admin to approve " +
                                "\"${deviceId()}\" in the dashboard")
                    }
                    code in 200..299 -> {
                        val cfg = m.getJSONObject("config")
                        lastDataset = cfg.getString("dataset")
                        lastGlobalModel = Mlp.fromJson(m.getJSONObject("weights"))
                        savePrefs()
                        setConn("✓ approved · round ${m.getInt("round")}", R.color.good)
                        log("connected: round ${m.getInt("round")}, " +
                                "dataset=$lastDataset, " +
                                "model 2→${cfg.getInt("hidden")}→2, " +
                                "epochs=${cfg.getInt("epochs")}, lr=${cfg.getDouble("lr")}")
                        runOnUiThread { refreshData() }
                    }
                    else -> {
                        setConn("✗ error", R.color.bad)
                        log("ERROR: HTTP $code: $m")
                    }
                }
            } catch (e: Exception) {
                setConn("✗ unreachable", R.color.bad)
                log("ERROR: ${e.message ?: e.toString()}")
            } finally {
                setBusy(false)
            }
        }.start()
    }

    /** One FedAvg round, fully server-configured. */
    private fun runFederatedRound() {
        savePrefs()
        setBusy(true)

        Thread {
            try {
                setStats("Fetching the global model\u2026")
                val (code, model) = httpJsonWithCode(
                    "GET", "${baseUrl()}/model?device_id=${deviceId()}")
                if (handleGateError(code, model)) { setStats("Ready.") ; return@Thread }

                val round = model.getInt("round")
                val cfgV = model.getInt("config_version")
                val cfg = model.getJSONObject("config")
                val epochs = cfg.getInt("epochs")
                val lr = cfg.getDouble("lr")
                lastDataset = cfg.getString("dataset")
                log("round $round (config v$cfgV): dataset=$lastDataset " +
                        "hidden=${cfg.getInt("hidden")} epochs=$epochs lr=$lr")

                val data = currentData(lastDataset)
                if (isUserMode()) {
                    val n0 = data.count { it.label == 0 }
                    if (data.size < MIN_USER_POINTS || n0 == 0 || n0 == data.size) {
                        log("need at least $MIN_USER_POINTS points with BOTH classes " +
                                "present — you have ${data.size} " +
                                "($n0 × class 0, ${data.size - n0} × class 1)")
                        return@Thread
                    }
                    log("training on YOUR data: ${data.size} points (stays on device)")
                }

                val mlp = Mlp.fromJson(model.getJSONObject("weights"))
                prevGlobalModel = Mlp.fromJson(model.getJSONObject("weights"))
                val accBefore = mlp.accuracy(data)
                log("global  ${mlp.normLine()}")

                setStats("Training locally: $epochs epochs on ${data.size} points\u2026")
                mlp.train(data, epochs, lr)
                val accLocal = mlp.accuracy(data)
                log("trained ${mlp.normLine()}")

                setStats("Sending your trained weights (never your data)\u2026")
                val body = JSONObject()
                    .put("device_id", deviceId())
                    .put("round", round)
                    .put("config_version", cfgV)
                    .put("weights", mlp.toJson())
                    .put("num_samples", data.size)
                val (upCode, upResp) = httpJsonWithCode("POST", "${baseUrl()}/update", body)
                if (handleGateError(upCode, upResp)) return@Thread
                if (upCode == 409) {
                    log("server moved on (${upResp.optString("reason")}); tap Run again")
                    return@Thread
                }

                log("waiting for the other device(s)…")
                setStats("Waiting for the other devices to submit\u2026")
                val deadline = System.currentTimeMillis() + 180_000
                while (System.currentTimeMillis() < deadline) {
                    Thread.sleep(1500)
                    val (c, m) = httpJsonWithCode(
                        "GET", "${baseUrl()}/model?device_id=${deviceId()}")
                    if (c !in 200..299) continue
                    if (m.getInt("config_version") != cfgV) {
                        log("admin changed the config mid-round — tap Run again")
                        return@Thread
                    }
                    if (m.getInt("round") > round) {
                        val g = Mlp.fromJson(m.getJSONObject("weights"))
                        lastGlobalModel = g
                        lastAggRound = round
                        val accGlobal = g.accuracy(data)
                        log("✔ round $round aggregated — new global ${g.normLine()}")
                        setStats("Round $round complete ✓ — new global model received")
                        addRoundCard(round, data.size,
                                if (isUserMode()) "your data" else lastDataset,
                                accBefore, accLocal, accGlobal)
                        setConn("✓ approved · round ${m.getInt("round")}", R.color.good)
                        runOnUiThread { refreshData() }
                        return@Thread
                    }
                }
                log("timed out waiting for aggregation (did the other device run?)")
                setStats("Timed out — tap Run again once the other devices are ready")
            } catch (e: Exception) {
                log("ERROR: ${e.message ?: e.toString()}")
            } finally {
                setBusy(false)
            }
        }.start()
    }

    /** Server info button: everything about the experiment, in a dialog. */
    private fun showServerInfo() {
        savePrefs()
        setBusy(true)
        Thread {
            try {
                val (code, m) = httpJsonWithCode(
                    "GET", "${baseUrl()}/model?device_id=${deviceId()}")
                if (handleGateError(code, m)) return@Thread
                val cfg = m.getJSONObject("config")
                lastDataset = cfg.getString("dataset")
                lastGlobalModel = Mlp.fromJson(m.getJSONObject("weights"))
                setConn("✓ approved · round ${m.getInt("round")}", R.color.good)
                runOnUiThread { refreshData() }
                showTextDialog("Server info",
                    "Server\n${baseUrl()}\n\n" +
                    "This device: \"${deviceId()}\" — approved ✓\n" +
                    "Current round: ${m.getInt("round")}" +
                    "  (config v${m.getInt("config_version")})\n\n" +
                    "— Experiment (set by the server admin) —\n" +
                    "Model: neural network 2 → ${cfg.getInt("hidden")} → 2\n" +
                    "Dataset recipe: ${cfg.getString("dataset")}\n" +
                    "Local training: ${cfg.getInt("epochs")} epochs, " +
                    "learning rate ${cfg.getDouble("lr")}\n" +
                    "Aggregates when ${cfg.getInt("min_clients")} device(s) submit")
            } catch (e: Exception) {
                log("ERROR: ${e.message ?: e.toString()}")
                setStats("Error — see developer log")
            } finally {
                setBusy(false)
            }
        }.start()
    }

    /** Model weights button: the global weights after the last FedAvg. */
    private fun showWeights() {
        savePrefs()
        setBusy(true)
        Thread {
            try {
                val (code, m) = httpJsonWithCode(
                    "GET", "${baseUrl()}/model?device_id=${deviceId()}")
                if (handleGateError(code, m)) return@Thread
                val g = Mlp.fromJson(m.getJSONObject("weights"))
                lastGlobalModel = g
                runOnUiThread { refreshData() }

                val sb = StringBuilder()
                val prev = prevGlobalModel
                if (lastAggRound > 0 && prev != null) {
                    sb.append("Updated by FedAvg in round $lastAggRound:\n")
                    sb.append("before  ${prev.normLine()}\n")
                    sb.append("after   ${g.normLine()}\n\n")
                } else {
                    sb.append("No aggregation on this device yet — these are " +
                            "the server's current global weights.\n")
                    sb.append("${g.normLine()}\n\n")
                }
                sb.append("Every number below was averaged from ALL devices' ")
                sb.append("trained weights, weighted by their data sizes:\n\n")
                sb.append(g.dump())
                showTextDialog("Global model weights (round ${m.getInt("round")})",
                        sb.toString(), monospace = true)
            } catch (e: Exception) {
                log("ERROR: ${e.message ?: e.toString()}")
                setStats("Error — see developer log")
            } finally {
                setBusy(false)
            }
        }.start()
    }

    /** Scrollable text dialog; monospace for weight matrices. */
    private fun showTextDialog(title: String, body: String, monospace: Boolean = false) {
        runOnUiThread {
            val tv = TextView(this).apply {
                text = body
                setTextColor(ContextCompat.getColor(this@MainActivity, R.color.ink))
                textSize = if (monospace) 11f else 14f
                if (monospace) typeface = android.graphics.Typeface.MONOSPACE
                setPadding(dp(20), dp(12), dp(20), dp(12))
                setTextIsSelectable(true)
                setHorizontallyScrolling(monospace)
            }
            val wrap = android.widget.ScrollView(this).apply {
                addView(if (monospace)
                    android.widget.HorizontalScrollView(this@MainActivity).apply { addView(tv) }
                else tv)
            }
            androidx.appcompat.app.AlertDialog.Builder(this)
                .setTitle(title)
                .setView(wrap)
                .setPositiveButton("Close", null)
                .show()
        }
    }

    private fun handleGateError(code: Int, resp: JSONObject): Boolean {
        if (code == 403) {
            val blocked = resp.optString("reason") == "blocked"
            setConn(if (blocked) "✗ blocked" else "⏳ pending approval",
                    if (blocked) R.color.bad else R.color.accent)
            log(if (blocked) "✗ this device is BLOCKED on the server"
                else "⏳ awaiting admin approval — approve \"${deviceId()}\" in the " +
                        "server dashboard, then tap again")
            return true
        }
        if (code !in 200..299 && code != 409) {
            log("ERROR: HTTP $code: $resp")
            return true
        }
        return false
    }

    private fun httpJsonWithCode(
        method: String, url: String, body: JSONObject? = null,
    ): Pair<Int, JSONObject> {
        val conn = URL(url).openConnection() as HttpURLConnection
        try {
            conn.requestMethod = method
            conn.connectTimeout = 8000
            conn.readTimeout = 8000
            if (body != null) {
                conn.doOutput = true
                conn.setRequestProperty("Content-Type", "application/json")
                conn.outputStream.use { it.write(body.toString().toByteArray()) }
            }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val text = stream?.bufferedReader()?.use(BufferedReader::readText) ?: "{}"
            return Pair(code, JSONObject(text))
        } finally {
            conn.disconnect()
        }
    }

    // ---------------------------------------------------- round cards ----

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()

    /** A formatted per-round entry: proper fields, newest on top. */
    private fun addRoundCard(
        round: Int, nPoints: Int, dataName: String,
        accBefore: Double, accLocal: Double, accGlobal: Double,
    ) = runOnUiThread {
        roundsEmpty.visibility = View.GONE

        val entry = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.VERTICAL
            setBackgroundResource(R.drawable.entry_bg)
            setPadding(dp(12), dp(10), dp(12), dp(10))
            layoutParams = android.widget.LinearLayout.LayoutParams(
                android.widget.LinearLayout.LayoutParams.MATCH_PARENT,
                android.widget.LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(8) }
        }

        // header: "Round 3 ✓" + timestamp
        entry.addView(android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.HORIZONTAL
            addView(TextView(this@MainActivity).apply {
                text = "Round $round ✓"
                setTextColor(ContextCompat.getColor(this@MainActivity, R.color.ink))
                textSize = 15f
                setTypeface(typeface, android.graphics.Typeface.BOLD)
                layoutParams = android.widget.LinearLayout.LayoutParams(
                    0, android.widget.LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            })
            addView(TextView(this@MainActivity).apply {
                text = timeFmt.format(Date())
                setTextColor(ContextCompat.getColor(this@MainActivity, R.color.dim))
                textSize = 12f
            })
        })

        fun fieldRow(label: String, value: String, valueColor: Int = R.color.ink) {
            entry.addView(android.widget.LinearLayout(this).apply {
                orientation = android.widget.LinearLayout.HORIZONTAL
                setPadding(0, dp(3), 0, 0)
                addView(TextView(this@MainActivity).apply {
                    text = label
                    setTextColor(ContextCompat.getColor(this@MainActivity, R.color.dim))
                    textSize = 13f
                    layoutParams = android.widget.LinearLayout.LayoutParams(
                        0, android.widget.LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
                })
                addView(TextView(this@MainActivity).apply {
                    text = value
                    setTextColor(ContextCompat.getColor(this@MainActivity, valueColor))
                    textSize = 13f
                    setTypeface(typeface, android.graphics.Typeface.BOLD)
                })
            })
        }

        fieldRow("Trained on", "$nPoints points ($dataName)")
        fieldRow("Old global model accuracy", pct(accBefore))
        fieldRow("After training on this device", pct(accLocal))
        val improved = accGlobal >= accBefore
        fieldRow("New global model (everyone's learning)", pct(accGlobal),
                if (improved) R.color.good else R.color.bad)

        roundsContainer.addView(entry, 0) // newest first
    }

    // -------------------------------------------------------------- ui ----

    private fun setBusy(busy: Boolean) {
        runOnUiThread {
            runButton.isEnabled = !busy
            statusButton.isEnabled = !busy
            weightsButton.isEnabled = !busy
            connectButton.isEnabled = !busy
            runButton.text =
                if (busy) "Working…" else getString(R.string.run_round)
        }
    }

    private fun setConn(text: String, color: Int) {
        runOnUiThread {
            connStatus.text = text
            connStatus.setTextColor(ContextCompat.getColor(this, color))
        }
    }

    private fun setStats(text: String) {
        runOnUiThread { stats.text = text }
    }

    private val timeFmt = SimpleDateFormat("HH:mm:ss", Locale.US)

    private fun log(msg: String) {
        runOnUiThread {
            logView.append("[${timeFmt.format(Date())}] $msg\n")
            logScroll.post { logScroll.fullScroll(View.FOCUS_DOWN) }
        }
    }

    private fun pct(x: Double) = "%.1f%%".format(x * 100)
}
