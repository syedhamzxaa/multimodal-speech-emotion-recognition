"""A rotatable 3D map of the test clips.

PCA squeezes each clip's feature vector down to three numbers, and a small
canvas script draws them. No extra library is needed.
"""
import json

import numpy as np
from sklearn.decomposition import PCA


def project_3d(x, seed=0):
    """PCA to 3 dimensions, scaled into [-1, 1].

    Returns (points (N, 3), share of the variance the 3 axes keep).
    """
    pca = PCA(n_components=3, random_state=seed)
    points = pca.fit_transform(x)
    # scale by a high percentile so a few outliers do not squash everything
    limit = np.percentile(np.abs(points), 99) + 1e-9
    return np.clip(points / limit, -1.2, 1.2), float(pca.explained_variance_ratio_.sum())


def viewer_html(points, groups, texts, colours, height=600):
    """Self-contained HTML page showing the points.

    points  : (N, 3) array
    groups  : group name per point (an emotion)
    texts   : text shown when hovering a point
    colours : dict group name -> hex colour (also sets the legend order)
    """
    names = list(colours)
    data = {
        "p": [[round(float(v), 3) for v in row] for row in points],
        "g": [names.index(g) for g in groups],
        "t": [str(t) for t in texts],
        "names": names,
        "colours": [colours[n] for n in names],
    }
    # "<" is escaped so that no transcript can close the script tag
    payload = json.dumps(data).replace("<", "\\u003c")
    return TEMPLATE.replace("__DATA__", payload).replace("__HEIGHT__", str(height - 20))


TEMPLATE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
  body { margin:0; font-family: "Source Sans Pro", system-ui, sans-serif; color:#eef0fa; }
  #box { position:relative; height:__HEIGHT__px; border-radius:18px; overflow:hidden;
         background: radial-gradient(circle at 50% 40%, #232a52 0%, #0d1020 75%);
         box-shadow: inset 0 0 60px rgba(124,92,255,.18); border:1px solid #2b3158; }
  canvas { width:100%; height:100%; cursor:grab; display:block; }
  #legend { position:absolute; top:12px; left:12px; display:flex; flex-wrap:wrap; gap:6px; }
  .chip { border:1px solid #3a416e; background:rgba(23,27,49,.85); color:#eef0fa;
          border-radius:20px; padding:4px 11px; font-size:13px; cursor:pointer; }
  .chip.off { opacity:.35; }
  .dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:6px; }
  #tip { position:absolute; display:none; max-width:280px; pointer-events:none;
         background:#171b31; border:1px solid #4a5290; border-radius:10px; padding:8px 11px;
         font-size:13px; box-shadow:0 10px 28px rgba(0,0,0,.5); }
  #help { position:absolute; bottom:10px; right:14px; font-size:12px; color:#9aa1c7; }
</style></head><body>
<div id="box"><canvas id="c"></canvas><div id="legend"></div><div id="tip"></div>
<div id="help">drag to rotate, scroll to zoom, hover a point, click a label to hide it</div></div>
<script>
const D = __DATA__;
const canvas = document.getElementById("c"), ctx = canvas.getContext("2d");
const tip = document.getElementById("tip");
let yaw = 0.6, pitch = 0.35, zoom = 1, spin = true, drag = null, screen = [];
const hidden = new Set();

D.names.forEach((name, i) => {
  const chip = document.createElement("button");
  chip.className = "chip";
  const dot = document.createElement("span");
  dot.className = "dot"; dot.style.background = D.colours[i];
  chip.append(dot, name);
  chip.onclick = () => { hidden.has(i) ? hidden.delete(i) : hidden.add(i);
                         chip.classList.toggle("off"); };
  document.getElementById("legend").append(chip);
});

function project(x, y, z, w, h) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = cy * x + sy * z, z1 = -sy * x + cy * z;
  const y1 = cp * y - sp * z1, z2 = sp * y + cp * z1;
  const f = 3.2 / (3.2 + z2);                         // perspective
  const s = Math.min(w, h) * 0.34 * zoom * f;
  return [w / 2 + x1 * s, h / 2 - y1 * s, z2, f];
}

function draw() {
  const w = canvas.clientWidth, h = canvas.clientHeight, r = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(w * r)) { canvas.width = w * r; canvas.height = h * r; }
  ctx.setTransform(r, 0, 0, r, 0, 0);
  ctx.clearRect(0, 0, w, h);
  if (spin) yaw += 0.0025;

  // wire cube, gives a sense of depth
  ctx.strokeStyle = "rgba(150,160,220,.18)"; ctx.lineWidth = 1;
  for (const a of [-1, 1]) for (const b of [-1, 1])
    for (const [p, q] of [[[-1,a,b],[1,a,b]], [[a,-1,b],[a,1,b]], [[a,b,-1],[a,b,1]]]) {
      const s = project(...p, w, h), e = project(...q, w, h);
      ctx.beginPath(); ctx.moveTo(s[0], s[1]); ctx.lineTo(e[0], e[1]); ctx.stroke();
    }

  screen = [];
  D.p.forEach((p, i) => {
    if (!hidden.has(D.g[i])) screen.push([...project(p[0], p[1], p[2], w, h), i]);
  });
  screen.sort((a, b) => b[2] - a[2]);                 // far points first
  for (const [sx, sy, depth, f, i] of screen) {
    ctx.globalAlpha = Math.max(0.25, Math.min(0.95, 0.65 - depth * 0.3));
    ctx.fillStyle = D.colours[D.g[i]];
    ctx.beginPath(); ctx.arc(sx, sy, 3.1 * f * Math.sqrt(zoom), 0, 6.2832); ctx.fill();
  }
  ctx.globalAlpha = 1;
  requestAnimationFrame(draw);
}

canvas.onmousedown = e => { drag = [e.clientX, e.clientY]; spin = false; tip.style.display = "none"; };
window.onmouseup = () => drag = null;
canvas.onmouseleave = () => tip.style.display = "none";
canvas.onmousemove = e => {
  if (drag) {
    yaw += (e.clientX - drag[0]) * 0.008;
    pitch = Math.max(-1.4, Math.min(1.4, pitch + (e.clientY - drag[1]) * 0.008));
    drag = [e.clientX, e.clientY];
    return;
  }
  const box = canvas.getBoundingClientRect(), mx = e.clientX - box.left, my = e.clientY - box.top;
  let best = null, dist = 64;
  for (const [sx, sy, , , i] of screen) {
    const d = (sx - mx) ** 2 + (sy - my) ** 2;
    if (d <= dist) { best = i; dist = d; }
  }
  if (best === null) { tip.style.display = "none"; return; }
  tip.textContent = D.names[D.g[best]] + ": " + D.t[best];
  tip.style.borderColor = D.colours[D.g[best]];
  tip.style.display = "block";
  tip.style.left = Math.min(mx + 14, box.width - 300) + "px";
  tip.style.top = (my + 14) + "px";
};
canvas.onwheel = e => { e.preventDefault(); zoom = Math.max(0.5, Math.min(4, zoom * (e.deltaY < 0 ? 1.1 : 0.9))); };
draw();
</script></body></html>"""
