package com.madhurima.m_fed

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.sqrt

/**
 * Hand-rolled PRNG (Java Random's LCG + basic Box-Muller) so the phone and
 * the Python test client (server/simulate_client.py) generate IDENTICAL
 * datasets from the same device id. Don't swap in kotlin.random / gauss
 * libraries — their draw sequences differ and parity with Python breaks.
 */
class Prng(seed: Long) {
    private val mask = (1L shl 48) - 1
    private var s = (seed xor 0x5DEECE66DL) and mask

    private fun next(bits: Int): Int {
        s = (s * 0x5DEECE66DL + 0xBL) and mask
        return (s ushr (48 - bits)).toInt()
    }

    fun nextDouble(): Double =
        ((next(26).toLong() shl 27) + next(27)) * (1.0 / (1L shl 53))

    /** Standard-normal draw via Box-Muller; consumes exactly two doubles. */
    fun gauss(): Double {
        var u1 = nextDouble()
        if (u1 < 1e-12) u1 = 1e-12 // guard log(0)
        val u2 = nextDouble()
        return sqrt(-2.0 * ln(u1)) * cos(2.0 * Math.PI * u2)
    }
}

/** One labelled sample: 2-D point + class (0 or 1). */
data class Sample(val x: Double, val y: Double, val label: Int)

object DataGen {
    /**
     * Each phone's "private data": two Gaussian classes at (2,2) and (6,6).
     * Noise level and sample count derive from the device id, so different
     * phones get different (non-IID) data — clean clusters favour a small k,
     * overlapping clusters a larger one.
     */
    fun makePrivateData(deviceId: String): Pair<List<Sample>, Double> {
        val h = abs(deviceId.hashCode().toLong())
        val noise = 0.7 + (h % 100) / 100.0 * 1.5 // sd in [0.7, 2.2)
        val n = (60 + h % 80).toInt()             // 60..139 samples
        val rng = Prng(h)
        val data = ArrayList<Sample>(n)
        for (i in 0 until n) {
            val label = i % 2
            val cx = if (label == 0) 2.0 else 6.0
            val cy = if (label == 0) 2.0 else 6.0
            val x = cx + rng.gauss() * noise
            val y = cy + rng.gauss() * noise
            data.add(Sample(x, y, label))
        }
        return Pair(data, noise)
    }
}
