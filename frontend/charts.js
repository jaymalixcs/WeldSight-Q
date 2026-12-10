/**
 * Light-first technical Canvas data visualizations with interactive hover tooltips.
 * Palette matches Industrial Precision CSS variables.
 */

const CHART_PALETTE = {
  surface: "#FFFFFF",
  subtle: "#F8FAFC",
  grid: "#E2E8F0",
  axis: "#94A3B8",
  text: "#0F172A",
  textMuted: "#64748B",
  accent: "#D95D24",
  graphite: "#111318",
  info: "#477A92",
  success: "#059669",
  warning: "#D97706",
  danger: "#DC2626",
};

function attachCanvasTooltip(canvas, hitRegions, formatFn) {
  const wrap = canvas.parentElement;
  if (!wrap) return;
  let tip = wrap.querySelector(".chart-tooltip");
  if (!tip) {
    tip = document.createElement("div");
    tip.className = "chart-tooltip";
    wrap.appendChild(tip);
  }
  canvas.onmousemove = (e) => {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const cx = (e.clientX - rect.left) * scaleX;
    const cy = (e.clientY - rect.top) * scaleY;

    const hit = hitRegions.find((r) => cx >= r.x0 && cx <= r.x1 && cy >= r.y0 && cy <= r.y1);
    if (hit) {
      tip.textContent = formatFn(hit);
      tip.style.display = "block";
      tip.style.left = `${Math.min(rect.width - 180, Math.max(8, e.clientX - rect.left + 12))}px`;
      tip.style.top = `${Math.max(8, e.clientY - rect.top - 28)}px`;
    } else {
      tip.style.display = "none";
    }
  };
  canvas.onmouseleave = () => { tip.style.display = "none"; };
}

export function renderConfusionMatrix(canvas, matrix, labels, title) {
  if (!canvas || !matrix) return;
  const ctx = canvas.getContext("2d");
  const W = (canvas.width = Math.max(480, canvas.clientWidth) * 2);
  const H = (canvas.height = 560);

  ctx.fillStyle = CHART_PALETTE.surface;
  ctx.fillRect(0, 0, W, H);

  ctx.fillStyle = CHART_PALETTE.text;
  ctx.font = "600 24px Inter, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(title, 28, 40);

  const padL = 200, padT = 72, padR = 28, padB = 82;
  const n = matrix.length;
  const cw = (W - padL - padR) / n;
  const ch = (H - padT - padB) / n;
  const maxVal = Math.max(1, ...matrix.flat());
  const hits = [];

  for (let r = 0; r < n; r++) {
    const rowSum = matrix[r].reduce((a, b) => a + b, 0) || 1;
    for (let c = 0; c < n; c++) {
      const v = matrix[r][c];
      const norm = v / maxVal;
      const x = padL + c * cw;
      const y = padT + r * ch;

      if (r === c) {
        ctx.fillStyle = `rgba(49, 119, 91, ${0.12 + 0.72 * norm})`;
      } else if (v > 0) {
        ctx.fillStyle = `rgba(212, 110, 62, ${0.08 + 0.65 * norm})`;
      } else {
        ctx.fillStyle = CHART_PALETTE.subtle;
      }
      ctx.fillRect(x + 2, y + 2, cw - 4, ch - 4);
      ctx.strokeStyle = CHART_PALETTE.grid;
      ctx.lineWidth = 1;
      ctx.strokeRect(x + 2, y + 2, cw - 4, ch - 4);

      const darkBg = (r === c && norm > 0.52) || (r !== c && norm > 0.62);
      ctx.fillStyle = darkBg ? "#FFFFFF" : CHART_PALETTE.text;
      ctx.font = "600 23px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText(String(v), x + cw / 2, y + ch / 2 - 4);

      ctx.fillStyle = darkBg ? "rgba(255,255,255,0.88)" : CHART_PALETTE.textMuted;
      ctx.font = "16px 'JetBrains Mono', monospace";
      ctx.fillText(`${((v / rowSum) * 100).toFixed(1)}%`, x + cw / 2, y + ch / 2 + 22);

      hits.push({
        x0: x, y0: y, x1: x + cw, y1: y + ch,
        trueCls: labels[r], predCls: labels[c], count: v, pct: ((v / rowSum) * 100).toFixed(1),
      });
    }
  }

  ctx.fillStyle = CHART_PALETTE.textMuted;
  ctx.font = "500 17px 'JetBrains Mono', monospace";
  ctx.textAlign = "right";
  for (let r = 0; r < n; r++) {
    ctx.fillText(labels[r], padL - 12, padT + r * ch + ch / 2 + 6);
  }
  ctx.textAlign = "center";
  for (let c = 0; c < n; c++) {
    ctx.fillText(labels[c].replace("lack_of_penetration", "lack_pen"), padL + c * cw + cw / 2, H - 40);
  }
  ctx.fillStyle = CHART_PALETTE.text;
  ctx.font = "600 16px Inter, sans-serif";
  ctx.fillText("Predicted Class", padL + (W - padL - padR) / 2, H - 14);

  attachCanvasTooltip(canvas, hits, (h) => `True: ${h.trueCls} | Pred: ${h.predCls} -> ${h.count} (${h.pct}%)`);
}

export function renderLinePlot(canvas, seriesList, { title, xLabel, yLabel, yMin = 0, yMax = 1, xTicks = null, xMinOverride = null, xMaxOverride = null }) {
  if (!canvas || !seriesList?.length) return;
  const validSeries = seriesList.filter((s) => Array.isArray(s.points) && s.points.length > 0);
  if (!validSeries.length) return;
  const ctx = canvas.getContext("2d");
  const W = (canvas.width = Math.max(480, canvas.clientWidth) * 2);
  const H = (canvas.height = 560);

  ctx.fillStyle = CHART_PALETTE.surface;
  ctx.fillRect(0, 0, W, H);

  ctx.fillStyle = CHART_PALETTE.text;
  ctx.font = "600 23px Inter, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(title, 28, 38);

  const padL = 92, padR = 32, padB = 78;
  // Pre-layout wrapping legend to compute top padding
  ctx.font = "500 15px Inter, sans-serif";
  let lx = padL;
  let ly = 60;
  const legendItems = [];
  validSeries.forEach((s) => {
    const itemW = ctx.measureText(s.label).width + 42;
    if (lx + itemW > W - padR && lx > padL) {
      lx = padL;
      ly += 22;
    }
    legendItems.push({ s, lx, ly });
    lx += itemW;
  });
  const padT = ly + 22;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const allX = validSeries.flatMap((s) => s.points.map((p) => p[0]));
  const xMin = xMinOverride !== null ? xMinOverride : Math.min(...allX);
  const xMax = xMaxOverride !== null ? xMaxOverride : Math.max(...allX);
  const sx = (x) => padL + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * pw;
  const sy = (y) => padT + ph - ((y - yMin) / Math.max(1e-9, yMax - yMin)) * ph;

  ctx.strokeStyle = CHART_PALETTE.grid;
  ctx.lineWidth = 1.5;
  for (let i = 0; i <= 5; i++) {
    const yv = yMin + (i / 5) * (yMax - yMin);
    const py = sy(yv);
    ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(W - padR, py); ctx.stroke();
    ctx.fillStyle = CHART_PALETTE.textMuted;
    ctx.font = "16px 'JetBrains Mono', monospace";
    ctx.textAlign = "right";
    ctx.fillText(yv.toFixed(2), padL - 12, py + 5);
  }

  ctx.strokeStyle = CHART_PALETTE.axis;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(padL, padT);
  ctx.lineTo(padL, padT + ph);
  ctx.lineTo(W - padR, padT + ph);
  ctx.stroke();

  ctx.fillStyle = CHART_PALETTE.textMuted;
  ctx.font = "15px 'JetBrains Mono', monospace";
  ctx.textAlign = "center";
  if (xTicks) {
    xTicks.forEach(([val, lbl]) => ctx.fillText(lbl, sx(val), padT + ph + 26));
  } else {
    for (let i = 0; i <= 5; i++) {
      const xv = xMin + (i / 5) * (xMax - xMin);
      ctx.fillText(xv.toFixed(2), sx(xv), padT + ph + 26);
    }
  }

  ctx.fillStyle = CHART_PALETTE.text;
  ctx.font = "600 16px Inter, sans-serif";
  ctx.fillText(xLabel, padL + pw / 2, H - 14);
  if (yLabel) {
    ctx.save();
    ctx.translate(22, padT + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();
  }

  const hits = [];
  validSeries.forEach((s) => {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.dashed ? 2 : 3.5;
    ctx.setLineDash(s.dashed ? [8, 6] : []);
    ctx.beginPath();
    s.points.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(sx(x), sy(y)) : ctx.lineTo(sx(x), sy(y))));
    ctx.stroke();
    ctx.setLineDash([]);

    if (!s.dashed) {
      ctx.fillStyle = s.color;
      s.points.forEach(([x, y]) => {
        const px = sx(x), py = sy(y);
        ctx.beginPath();
        ctx.arc(px, py, s.pointRadius || 5.5, 0, Math.PI * 2);
        ctx.fill();
        hits.push({ x0: px - 12, y0: py - 12, x1: px + 12, y1: py + 12, label: s.label, x, y });
      });
    }
  });

  // Legend (wrapped)
  legendItems.forEach(({ s, lx: xPos, ly: yPos }) => {
    ctx.fillStyle = s.color;
    ctx.fillRect(xPos, yPos - 10, 18, 8);
    ctx.fillStyle = CHART_PALETTE.text;
    ctx.font = "500 15px Inter, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(s.label, xPos + 24, yPos);
  });

  attachCanvasTooltip(canvas, hits, (h) => `${h.label}: x=${Number(h.x).toFixed(3)}, y=${Number(h.y).toFixed(4)}`);
}

export function renderBarChart(canvas, items, { title, xLabel, yLabel, color = CHART_PALETTE.info }) {
  if (!canvas || !items?.length) return;
  const ctx = canvas.getContext("2d");
  const W = (canvas.width = Math.max(480, canvas.clientWidth) * 2);
  const H = (canvas.height = 540);

  ctx.fillStyle = CHART_PALETTE.surface;
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = CHART_PALETTE.text;
  ctx.font = "600 22px Inter, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(title, 28, 38);

  const padL = 88, padR = 28, padT = 70, padB = 90;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  const rawMax = Math.max(1, ...items.map((d) => d.value));
  const maxV = rawMax * 1.12;

  ctx.strokeStyle = CHART_PALETTE.grid;
  ctx.lineWidth = 1.5;
  for (let i = 0; i <= 4; i++) {
    const v = (i / 4) * maxV;
    const py = padT + ph - (v / maxV) * ph;
    ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(W - padR, py); ctx.stroke();
    ctx.fillStyle = CHART_PALETTE.textMuted;
    ctx.font = "15px 'JetBrains Mono', monospace";
    ctx.textAlign = "right";
    ctx.fillText(maxV <= 1.05 ? v.toFixed(2) : Math.round(v).toString(), padL - 10, py + 5);
  }

  ctx.strokeStyle = CHART_PALETTE.axis;
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(padL, padT); ctx.lineTo(padL, padT + ph); ctx.lineTo(W - padR, padT + ph); ctx.stroke();

  const bw = pw / items.length;
  const hits = [];
  items.forEach((d, i) => {
    const barW = Math.max(10, bw * 0.64);
    const x = padL + i * bw + (bw - barW) / 2;
    const h = (d.value / maxV) * ph;
    const y = padT + ph - h;
    ctx.fillStyle = d.color || color;
    ctx.fillRect(x, y, barW, h);

    if (items.length <= 6 || i % 2 === 0) {
      ctx.fillStyle = CHART_PALETTE.textMuted;
      ctx.font = "13px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.save();
      ctx.translate(x + barW / 2, padT + ph + 16);
      ctx.rotate(-0.32);
      ctx.fillText(d.label, 0, 0);
      ctx.restore();
    }

    hits.push({ x0: x, y0: padT, x1: x + barW, y1: padT + ph, label: d.label, value: d.value });
  });

  ctx.fillStyle = CHART_PALETTE.text;
  ctx.font = "600 15px Inter, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(xLabel, padL + pw / 2, H - 12);
  if (yLabel) {
    ctx.save();
    ctx.translate(22, padT + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();
  }

  attachCanvasTooltip(canvas, hits, (h) => `${h.label}: ${h.value}`);
}
