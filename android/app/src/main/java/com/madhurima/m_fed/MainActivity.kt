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

    private var data: List<Sample> = emptyList()
    private var currentDeviceId = ""

    companion object {
        // Local training config — same values as simulate_client.py.
        const val LOCAL_EPOCHS = 200
        const val LEARNING_RATE = 0.3
    }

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

        // Restore last-used server URL / device id (edit device id to "phoneB"
        // on the second phone — that's the only per-phone setup needed).
        val prefs = getSharedPreferences("m_fed", MODE_PRIVATE)
        serverUrlInput.setText(prefs.getString("server_url", "http://192.168.1.100:8000"))
        deviceIdInput.setText(prefs.getString("device_id", "phoneA"))

        regenerateData()

        findViewById<Button>(R.id.regen_button).setOnClickListener { regenerateData() }
        runButton.setOnClickListener { runFederatedRound() }
        statusButton.setOnClickListener { fetchServerStatus() }
    }

    /** (Re)build this phone's private dataset from the current device id. */
    @SuppressLint("SetTextI18n")
    private fun regenerateData() {
        currentDeviceId = deviceIdInput.text.toString().trim().ifEmpty { "phoneA" }
        val (d, noise) = DataGen.makePrivateData(currentDeviceId)
        data = d
        dataInfo.text = "Private data for \"$currentDeviceId\": ${d.size} samples, " +
                "noise sd=%.2f".format(noise)
        log("dataset regenerated: ${d.size} samples (noise sd=%.2f)".format(noise))
    }

    private fun savePrefs(baseUrl: String) {
        getSharedPreferences("m_fed", MODE_PRIVATE).edit()
            .putString("server_url", baseUrl)
            .putString("device_id", currentDeviceId)
            .apply()
    }

    /** One FedAvg round: fetch weights -> local training -> send weights -> poll. */
    private fun runFederatedRound() {
        regenerateData() // pick up any device-id edit before the round
        val baseUrl = serverUrlInput.text.toString().trim().trimEnd('/')
        val localData = data
        savePrefs(baseUrl)
        setBusy(true)

        Thread {
            try {
                // 1. current global model (full weight set)
                val model = httpJson("GET", "$baseUrl/model")
                val round = model.getInt("round")
                val mlp = Mlp.fromJson(model.getJSONObject("weights"))
                log("round $round: got global weights  " +
                        "(local acc ${pct(mlp.accuracy(localData))})")

                // 2. train the net on this phone's private data
                mlp.train(localData, LOCAL_EPOCHS, LEARNING_RATE)
                log("trained $LOCAL_EPOCHS epochs -> local acc " +
                        "${pct(mlp.accuracy(localData))} " +
                        "(loss %.4f) -> sending weights".format(mlp.loss(localData)))

                // 3. submit the trained weights
                val body = JSONObject()
                    .put("device_id", currentDeviceId)
                    .put("round", round)
                    .put("weights", mlp.toJson())
                    .put("num_samples", localData.size)
                val (code, resp) = httpJsonWithCode("POST", "$baseUrl/update", body)
                if (code == 409) {
                    log("server moved on (round ${resp.optInt("current_round")}); " +
                            "tap Run again")
                    return@Thread
                }

                // 4. poll until the server has averaged everyone's weights
                log("waiting for the other phone…")
                val deadline = System.currentTimeMillis() + 180_000
                while (System.currentTimeMillis() < deadline) {
                    Thread.sleep(1500)
                    val m = httpJson("GET", "$baseUrl/model")
                    if (m.getInt("round") > round) {
                        val globalMlp = Mlp.fromJson(m.getJSONObject("weights"))
                        log("✔ round $round aggregated -> global model " +
                                "local acc ${pct(globalMlp.accuracy(localData))}")
                        return@Thread
                    }
                }
                log("timed out waiting for aggregation (did the other phone run?)")
            } catch (e: Exception) {
                log("ERROR: ${e.message ?: e.toString()}")
            } finally {
                setBusy(false)
            }
        }.start()
    }

    private fun fetchServerStatus() {
        val baseUrl = serverUrlInput.text.toString().trim().trimEnd('/')
        setBusy(true)
        Thread {
            try {
                val s = httpJson("GET", "$baseUrl/status")
                log("server: round=${s.getInt("round")} " +
                        "|w|=${s.getDouble("weight_norm")} " +
                        "waiting_for=${s.getInt("waiting_for")} " +
                        "submitted=${s.getJSONObject("submitted_this_round")}")
            } catch (e: Exception) {
                log("ERROR: ${e.message ?: e.toString()}")
            } finally {
                setBusy(false)
            }
        }.start()
    }

    // ------------------------------------------------------------ http ----

    private fun httpJson(method: String, url: String, body: JSONObject? = null): JSONObject {
        val (code, json) = httpJsonWithCode(method, url, body)
        if (code !in 200..299) throw RuntimeException("HTTP $code: $json")
        return json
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

    // -------------------------------------------------------------- ui ----

    private fun setBusy(busy: Boolean) {
        runOnUiThread {
            runButton.isEnabled = !busy
            statusButton.isEnabled = !busy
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
