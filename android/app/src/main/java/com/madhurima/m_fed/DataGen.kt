package com.madhurima.m_fed

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.sin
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
        return sqrt(-2.0 * ln(u1)) * cos(2.0 * PI * u2)
    }
}

/** One labelled sample: 2-D point + class (0 or 1). */
data class Sample(val x: Double, val y: Double, val label: Int)

object DataGen {
    /**
     * The DATASET RECIPE COMES FROM THE SERVER CONFIG; the data itself is
     * generated here on-device and never leaves it. Noise level and sample
     * count derive from the device id, so devices differ (non-IID).
     *
     * PRNG draw order per sample is part of the protocol (Python parity):
     *   blobs: gauss, gauss
     *   moons: nextDouble, gauss, gauss
     *   xor:   nextDouble, nextDouble, gauss, gauss
     */
    fun makePrivateData(deviceId: String, dataset: String): Pair<List<Sample>, Double> {
        val h = abs(deviceId.hashCode().toLong())
        val noise = 0.7 + (h % 100) / 100.0 * 1.5 // sd in [0.7, 2.2)
        val n = (60 + h % 80).toInt()             // 60..139 samples
        val rng = Prng(h)
        val data = ArrayList<Sample>(n)

        for (i in 0 until n) {
            when (dataset) {
                "moons" -> { // two interleaved half-circles
                    val label = i % 2
                    val t = rng.nextDouble() * PI
                    val cx = if (label == 0) 3.0 + 2.4 * cos(t) else 5.0 - 2.4 * cos(t)
                    val cy = if (label == 0) 3.0 + 2.0 * sin(t) else 4.6 - 2.0 * sin(t)
                    data.add(Sample(cx + rng.gauss() * noise * 0.35,
                                    cy + rng.gauss() * noise * 0.35, label))
                }
                "xor" -> { // label by quadrant, XOR pattern
                    val u = rng.nextDouble() * 2 - 1
                    val v = rng.nextDouble() * 2 - 1
                    val label = if ((u > 0) != (v > 0)) 1 else 0
                    data.add(Sample(4.0 + 2.6 * u + rng.gauss() * noise * 0.25,
                                    4.0 + 2.6 * v + rng.gauss() * noise * 0.25, label))
                }
                else -> { // "blobs": two Gaussian clusters at (2,2) / (6,6)
                    val label = i % 2
                    val c = if (label == 0) 2.0 else 6.0
                    data.add(Sample(c + rng.gauss() * noise,
                                    c + rng.gauss() * noise, label))
                }
            }
        }
        return Pair(data, noise)
    }
}
