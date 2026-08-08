package com.madhurima.m_fed

import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max

/**
 * Tiny multilayer perceptron: 2 inputs -> 16 hidden (ReLU) -> 2 logits
 * (softmax + cross-entropy loss). Hand-written forward/backward, trained
 * with full-batch gradient descent — deterministic, no shuffling, no deps.
 *
 * The weights ARE the federated model: the server initializes them, each
 * phone trains them on private data, and the server averages the results.
 * Architecture must stay in sync with server.py and simulate_client.py.
 */
class Mlp(
    private val w1: Array<DoubleArray>, // [2][16]
    private val b1: DoubleArray,        // [16]
    private val w2: Array<DoubleArray>, // [16][2]
    private val b2: DoubleArray,        // [2]
) {

    companion object {
        const val N_IN = 2
        const val N_HIDDEN = 16
        const val N_OUT = 2

        /** Inputs live around (2,2)..(6,6); centre and scale them. */
        fun normalize(s: Sample) = doubleArrayOf((s.x - 4.0) / 2.0, (s.y - 4.0) / 2.0)

        fun fromJson(j: JSONObject): Mlp {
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
                matrix("W1", N_IN, N_HIDDEN), vector("b1", N_HIDDEN),
                matrix("W2", N_HIDDEN, N_OUT), vector("b2", N_OUT),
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

    /** Hidden activations for one normalized input. */
    private fun hidden(x: DoubleArray): DoubleArray =
        DoubleArray(N_HIDDEN) { h ->
            max(0.0, x[0] * w1[0][h] + x[1] * w1[1][h] + b1[h])
        }

    private fun logits(h: DoubleArray): DoubleArray =
        DoubleArray(N_OUT) { o ->
            var z = b2[o]
            for (i in 0 until N_HIDDEN) z += h[i] * w2[i][o]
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
     * Full-batch gradient descent. Gradients of mean cross-entropy:
     * dLogits = (softmax - onehot)/n, then standard backprop through the
     * ReLU layer. Updates the weights in place.
     */
    fun train(data: List<Sample>, epochs: Int, lr: Double) {
        val n = data.size
        val xs = data.map { normalize(it) }

        repeat(epochs) {
            val gW1 = Array(N_IN) { DoubleArray(N_HIDDEN) }
            val gB1 = DoubleArray(N_HIDDEN)
            val gW2 = Array(N_HIDDEN) { DoubleArray(N_OUT) }
            val gB2 = DoubleArray(N_OUT)

            for (idx in 0 until n) {
                val x = xs[idx]
                val h = hidden(x)
                val p = softmax(logits(h))

                val dLogits = DoubleArray(N_OUT) { o ->
                    (p[o] - if (o == data[idx].label) 1.0 else 0.0) / n
                }
                for (i in 0 until N_HIDDEN) {
                    for (o in 0 until N_OUT) gW2[i][o] += h[i] * dLogits[o]
                }
                for (o in 0 until N_OUT) gB2[o] += dLogits[o]

                for (i in 0 until N_HIDDEN) {
                    if (h[i] <= 0.0) continue // ReLU gate
                    var dH = 0.0
                    for (o in 0 until N_OUT) dH += dLogits[o] * w2[i][o]
                    gW1[0][i] += x[0] * dH
                    gW1[1][i] += x[1] * dH
                    gB1[i] += dH
                }
            }

            for (i in 0 until N_IN) for (h in 0 until N_HIDDEN) w1[i][h] -= lr * gW1[i][h]
            for (h in 0 until N_HIDDEN) b1[h] -= lr * gB1[h]
            for (i in 0 until N_HIDDEN) for (o in 0 until N_OUT) w2[i][o] -= lr * gW2[i][o]
            for (o in 0 until N_OUT) b2[o] -= lr * gB2[o]
        }
    }
}
