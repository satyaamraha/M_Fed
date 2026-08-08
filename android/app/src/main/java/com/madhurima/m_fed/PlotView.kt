package com.madhurima.m_fed

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import androidx.core.content.ContextCompat

/**
 * Scatter plot of this device's private data (world coords 0..8) with the
 * current global model's DECISION REGIONS painted underneath — the point
 * of federated learning made visible: the boundary was learned from every
 * device's data, yet this device only ever shared weights.
 */
class PlotView @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null,
) : View(context, attrs) {

    private var data: List<Sample> = emptyList()
    private var model: Mlp? = null

    private val c0 = ContextCompat.getColor(context, R.color.class0)
    private val c1 = ContextCompat.getColor(context, R.color.class1)

    private val regionPaint = Paint()
    private val pointPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val ringPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2f
        color = Color.WHITE
    }
    private val gridPaint = Paint().apply {
        color = 0x14000000; strokeWidth = 1f
    }
    private val emptyPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFF7A8299.toInt(); textSize = 14f * resources.displayMetrics.density
        textAlign = Paint.Align.CENTER
    }

    fun update(newData: List<Sample>, newModel: Mlp?) {
        data = newData
        if (newModel != null) model = newModel
        invalidate()
    }

    private fun px(wx: Double) = (wx / 8.0 * width).toFloat()
    private fun py(wy: Double) = ((8.0 - wy) / 8.0 * height).toFloat() // y up

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (width == 0 || height == 0) return

        // decision regions: classify a coarse grid of world points
        val m = model
        if (m != null) {
            val cells = 36
            val cw = width.toFloat() / cells
            val ch = height.toFloat() / cells
            for (i in 0 until cells) {
                for (j in 0 until cells) {
                    val wx = (i + 0.5) / cells * 8.0
                    val wy = 8.0 - (j + 0.5) / cells * 8.0
                    val cls = m.predict(Sample(wx, wy, 0))
                    regionPaint.color = (if (cls == 1) c1 else c0) and 0x00FFFFFF or 0x22000000
                    canvas.drawRect(i * cw, j * ch, (i + 1) * cw, (j + 1) * ch, regionPaint)
                }
            }
        }

        // light grid every world unit
        for (g in 1 until 8) {
            canvas.drawLine(px(g.toDouble()), 0f, px(g.toDouble()), height.toFloat(), gridPaint)
            canvas.drawLine(0f, py(g.toDouble()), width.toFloat(), py(g.toDouble()), gridPaint)
        }

        if (data.isEmpty()) {
            canvas.drawText("no data yet", width / 2f, height / 2f, emptyPaint)
            return
        }

        val r = 4.5f * resources.displayMetrics.density
        for (s in data) {
            pointPaint.color = if (s.label == 1) c1 else c0
            val x = px(s.x).coerceIn(r, width - r)
            val y = py(s.y).coerceIn(r, height - r)
            canvas.drawCircle(x, y, r, pointPaint)
            canvas.drawCircle(x, y, r, ringPaint)
        }
    }
}
