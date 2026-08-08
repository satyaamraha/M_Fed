package com.madhurima.m_fed

import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Multilayer perceptron: 2 inputs -> H hidden (ReLU) -> 2 logits
 * (softmax + cross-entropy). Hand-written forward/backward, trained with
 * full-batch gradient descent — deterministic, no deps.
 *
 * The ARCHITECTURE IS SERVER-DEFINED: H is whatever the size of the weight
 * arrays the server hands out — the app never hardcodes it. Must stay
 * behaviour-identical with server.py / simulate_client.py.
 */
class Mlp(
    private val w1: Array<DoubleArray>, // [2][H]
    private val b1: DoubleArray,        // [H]
    private val w2: Array<DoubleArray>, // [H][2]
    private val b2: DoubleArray,        // [2]
) {
    private val nHidden = b1.size

    companion object {
        const val N_IN = 2
        const val N_OUT = 2

        /** Inputs live around (2,2)..(6,6); centre and scale them. */
        fun normalize(s: Sample) = doubleArrayOf((s.x - 4.0) / 2.0, (s.y - 4.0) / 2.0)

        /** Shapes are read from the JSON itself — H is the server's choice. */
        fun fromJson(j: JSONObject): Mlp {
            val hidden = j.getJSONArray("b1").length()

            fun matrix(key: String, rows: Int, cols: Int): Array<DoubleArray> {
                val arr = j.getJSONArray(key)
                require(arr.length() == rows) { "$key: expected $rows rows" }
                return Array(rows) { i ->
                    val row = arr.getJSONArray(i)
                    require(row.length() == cols) { "$key: expected $cols cols" }
                    DoubleArray(cols) { c -> row.getDouble(c) }
                }
            }

            fun vector(key: String, len: Int): DoubleArray {
                val arr = j.getJSONArray(key)
                require(arr.length() == len) { "$key: expected $len values" }
                return DoubleArray(len) { arr.getDouble(it) }
            }

            return Mlp(
                matrix("W1", N_IN, hidden), vector("b1", hidden),
                matrix("W2", hidden, N_OUT), vector("b2", N_OUT),
            )
        }
    }

    fun toJson(): JSONObject {
        fun matrix(m: Array<DoubleArray>) =
            JSONArray().also { out -> m.forEach { row -> out.put(JSONArray(row)) } }
        return JSONObject()
            .put("W1", matrix(w1)).put("b1", JSONArray(b1))
            .put("W2", matrix(w2)).put("b2", JSONArray(b2))
    }

    /** "|W1|=1.23 |b1|=0.45 |W2|=2.34 |b2|=0.01" — compact fingerprint. */
    fun normLine(): String {
        fun nm(m: Array<DoubleArray>) = sqrt(m.sumOf { r -> r.sumOf { it * it } })
        fun nv(v: DoubleArray) = sqrt(v.sumOf { it * it })
        return "|W1|=%.3f |b1|=%.3f |W2|=%.3f |b2|=%.3f"
            .format(nm(w1), nv(b1), nm(w2), nv(b2))
    }

    /** Human-readable dump of every weight, for the app's log view. */
    fun dump(): String {
        fun row(r: DoubleArray) = r.joinToString(" ") { "%+.3f".format(it) }
        return buildString {
            append("W1 (2×$nHidden):\n")
            w1.forEach { append("  ${row(it)}\n") }
            append("b1: ${row(b1)}\n")
            append("W2ᵀ ($nHidden×2, transposed to 2 rows):\n")
            append("  ${row(DoubleArray(nHidden) { w2[it][0] })}\n")
            append("  ${row(DoubleArray(nHidden) { w2[it][1] })}\n")
            append("b2: ${row(b2)}")
        }
    }

    private fun hidden(x: DoubleArray): DoubleArray =
        DoubleArray(nHidden) { h ->
            max(0.0, x[0] * w1[0][h] + x[1] * w1[1][h] + b1[h])
        }

    private fun logits(h: DoubleArray): DoubleArray =
        DoubleArray(N_OUT) { o ->
            var z = b2[o]
            for (i in 0 until nHidden) z += h[i] * w2[i][o]
            z
        }

    private fun softmax(z: DoubleArray): DoubleArray {
        val m = z.max()
        val e = DoubleArray(z.size) { exp(z[it] - m) }
        val s = e.sum()
        return DoubleArray(z.size) { e[it] / s }
    }

    fun predict(s: Sample): Int {
        val z = logits(hidden(normalize(s)))
        return if (z[1] > z[0]) 1 else 0
    }

    fun accuracy(data: List<Sample>): Double =
        data.count { predict(it) == it.label }.toDouble() / data.size

    /** Mean cross-entropy loss over the dataset (for logging). */
    fun loss(data: List<Sample>): Double = data.sumOf {
        -ln(softmax(logits(hidden(normalize(it))))[it.label].coerceAtLeast(1e-12))
    } / data.size

    /**
     * Full-batch gradient descent; epochs and lr COME FROM THE SERVER CONFIG.
     * dLogits = (softmax - onehot)/n, standard backprop through the ReLU.
     */
    fun train(data: List<Sample>, epochs: Int, lr: Double) {
        val n = data.size
        val xs = data.map { normalize(it) }

        repeat(epochs) {
            val gW1 = Array(N_IN) { DoubleArray(nHidden) }
            val gB1 = DoubleArray(nHidden)
            val gW2 = Array(nHidden) { DoubleArray(N_OUT) }
            val gB2 = DoubleArray(N_OUT)

            for (idx in 0 until n) {
                val x = xs[idx]
                val h = hidden(x)
                val p = softmax(logits(h))

                val dLogits = DoubleArray(N_OUT) { o ->
                    (p[o] - if (o == data[idx].label) 1.0 else 0.0) / n
                }
                for (i in 0 until nHidden) {
                    for (o in 0 until N_OUT) gW2[i][o] += h[i] * dLogits[o]
                }
                for (o in 0 until N_OUT) gB2[o] += dLogits[o]

                for (i in 0 until nHidden) {
                    if (h[i] <= 0.0) continue // ReLU gate
                    var dH = 0.0
                    for (o in 0 until N_OUT) dH += dLogits[o] * w2[i][o]
                    gW1[0][i] += x[0] * dH
                    gW1[1][i] += x[1] * dH
                    gB1[i] += dH
                }
            }

            for (i in 0 until N_IN) for (h in 0 until nHidden) w1[i][h] -= lr * gW1[i][h]
            for (h in 0 until nHidden) b1[h] -= lr * gB1[h]
            for (i in 0 until nHidden) for (o in 0 until N_OUT) w2[i][o] -= lr * gW2[i][o]
            for (o in 0 until N_OUT) b2[o] -= lr * gB2[o]
        }
    }
}
