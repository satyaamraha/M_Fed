package com.madhurima.m_fed

import android.annotation.SuppressLint
import android.os.Bundle
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import org.json.JSONObject
import java.io.BufferedReader
import java.net.HttpURLConnection
import java.net.URL
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class MainActivity : AppCompatActivity() {

    private lateinit var serverUrlInput: EditText
    private lateinit var deviceIdInput: EditText
    private lateinit var dataInfo: TextView
    private lateinit var logView: TextView
    private lateinit var logScroll: ScrollView
    private lateinit var runButton: Button
    private lateinit var statusButton: Button
    private lateinit var weightsButton: Button

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        serverUrlInput = findViewById(R.id.server_url)
        deviceIdInput = findViewById(R.id.device_id)
        dataInfo = findViewById(R.id.data_info)
        logView = findViewById(R.id.log_view)
        logScroll = findViewById(R.id.log_scroll)
        runButton = findViewById(R.id.run_button)
        statusButton = findViewById(R.id.status_button)
        weightsButton = findViewById(R.id.weights_button)

        val prefs = getSharedPreferences("m_fed", MODE_PRIVATE)
        serverUrlInput.setText(prefs.getString("server_url", "http://192.168.1.100:8000"))
        deviceIdInput.setText(prefs.getString("device_id", "phoneA"))

        log("model, dataset and training settings come from the server —")
        log("configure them in the server's /admin dashboard")

        runButton.setOnClickListener { runFederatedRound() }
        statusButton.setOnClickListener { fetchModelInfo(dumpWeights = false) }
        weightsButton.setOnClickListener { fetchModelInfo(dumpWeights = true) }
    }

    private fun deviceId() = deviceIdInput.text.toString().trim().ifEmpty { "phoneA" }
    private fun baseUrl() = serverUrlInput.text.toString().trim().trimEnd('/')

    private fun savePrefs() {
        getSharedPreferences("m_fed", MODE_PRIVATE).edit()
            .putString("server_url", baseUrl())
            .putString("device_id", deviceId())
            .apply()
    }

    /** Build this device's private dataset per the server-chosen recipe. */
    @SuppressLint("SetTextI18n")
    private fun makeData(dataset: String): List<Sample> {
        val id = deviceId()
        val (data, noise) = DataGen.makePrivateData(id, dataset)
        runOnUiThread {
            dataInfo.text = "Private data for \"$id\": ${data.size} samples, " +
                    "dataset=$dataset, noise sd=%.2f".format(noise)
        }
        return data
    }

    /**
     * One FedAvg round, fully server-configured: fetch model+config ->
     * generate local data per the config's dataset -> train with the
     * config's epochs/lr -> submit weights -> poll for the aggregate.
     */
    private fun runFederatedRound() {
        savePrefs()
        setBusy(true)

        Thread {
            try {
                // 1. global model + experiment config
                val (code, model) = httpJsonWithCode(
                    "GET", "${baseUrl()}/model?device_id=${deviceId()}")
                if (handleGateError(code, model)) return@Thread

                val round = model.getInt("round")
                val cfgV = model.getInt("config_version")
                val cfg = model.getJSONObject("config")
                val epochs = cfg.getInt("epochs")
                val lr = cfg.getDouble("lr")
                val dataset = cfg.getString("dataset")
                log("round $round (config v$cfgV): dataset=$dataset " +
                        "hidden=${cfg.getInt("hidden")} epochs=$epochs lr=$lr")

                // 2. local data per the server's recipe
                val data = makeData(dataset)

                // 3. incoming global weights
                val mlp = Mlp.fromJson(model.getJSONObject("weights"))
                log("global  ${mlp.normLine()}")
                log("global model local acc: ${pct(mlp.accuracy(data))}")

                // 4. local training
                mlp.train(data, epochs, lr)
                log("trained ${mlp.normLine()}")
                log("after $epochs epochs local acc: ${pct(mlp.accuracy(data))} " +
                        "(loss %.4f)".format(mlp.loss(data)))

                // 5. submit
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

                // 6. poll until the server has averaged everyone's weights
                log("waiting for the other device(s)…")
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
                        log("✔ round $round aggregated")
                        log("new global ${g.normLine()}")
                        log("new global model local acc: ${pct(g.accuracy(data))}")
                        return@Thread
                    }
                }
                log("timed out waiting for aggregation (did the other device run?)")
            } catch (e: Exception) {
                log("ERROR: ${e.message ?: e.toString()}")
            } finally {
                setBusy(false)
            }
        }.start()
    }

    /** Status button: config + round summary. Weights button: full dump. */
    private fun fetchModelInfo(dumpWeights: Boolean) {
        savePrefs()
        setBusy(true)
        Thread {
            try {
                val (code, m) = httpJsonWithCode(
                    "GET", "${baseUrl()}/model?device_id=${deviceId()}")
                if (handleGateError(code, m)) return@Thread
                val cfg = m.getJSONObject("config")
                log("server: round=${m.getInt("round")} config v${m.getInt("config_version")} " +
                        "dataset=${cfg.getString("dataset")} hidden=${cfg.getInt("hidden")} " +
                        "epochs=${cfg.getInt("epochs")} lr=${cfg.getDouble("lr")} " +
                        "min_clients=${cfg.getInt("min_clients")}")
                val mlp = Mlp.fromJson(m.getJSONObject("weights"))
                log("global ${mlp.normLine()}")
                if (dumpWeights) log("current global weights:\n${mlp.dump()}")
            } catch (e: Exception) {
                log("ERROR: ${e.message ?: e.toString()}")
            } finally {
                setBusy(false)
            }
        }.start()
    }

    /** True (and logs why) when the server refused us — not approved yet. */
    private fun handleGateError(code: Int, resp: JSONObject): Boolean {
        if (code == 403) {
            val reason = resp.optString("reason")
            log(if (reason == "blocked") {
                "✗ this device is BLOCKED on the server"
            } else {
                "⏳ awaiting admin approval — approve \"${deviceId()}\" in the " +
                        "server's /admin dashboard, then tap again"
            })
            return true
        }
        if (code !in 200..299 && code != 409) {
            log("ERROR: HTTP $code: $resp")
            return true
        }
        return false
    }

    // ------------------------------------------------------------ http ----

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

    // -------------------------------------------------------------- ui ----

    private fun setBusy(busy: Boolean) {
        runOnUiThread {
            runButton.isEnabled = !busy
            statusButton.isEnabled = !busy
            weightsButton.isEnabled = !busy
        }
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
