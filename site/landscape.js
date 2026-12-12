// Deterministic ink-wash hills toned by the active voice.
function landscape() {
  const c = document.getElementById("land"),
    ctx = c.getContext("2d");
  const w = c.clientWidth,
    h = c.clientHeight,
    d = Math.min(devicePixelRatio, 2);
  c.width = w * d;
  c.height = h * d;
  ctx.scale(d, d);
  let seed = 147;
  const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const mobile = w <= 810;
  const layers = [
    [0.72, 0.79, 0.84, 0.85, 0.82, 0.76, 0.69, 0.68, 0.64, 0.6, 0.49],
    [0.77, 0.85, 0.88, 0.91, 0.89, 0.83, 0.81, 0.7, 0.63, 0.67, 0.56],
    [0.83, 0.87, 0.9, 0.94, 0.92, 0.92, 0.88, 0.82, 0.75, 0.72, 0.68],
    [0.88, 0.91, 0.96, 0.99, 1.03, 0.98, 0.95, 0.9, 0.84, 0.82, 0.76],
    [0.93, 0.96, 1.02, 1.05, 1.05, 1.04, 1.02, 1, 0.97, 0.93, 0.85],
  ];
  layers.forEach((points, j) => {
    let arr = points;
    for (let n = 0; n < 10; n++) {
      const more = [];
      arr
        .slice(1)
        .forEach((v, i) =>
          more.push(
            arr[i],
            (v + arr[i]) / 2 + (rand() - 0.5) * 0.064 * Math.pow(0.63, n),
          ),
        );
      arr = [...more, arr.at(-1)];
    }
    ctx.beginPath();
    ctx.moveTo(0, h);
    arr.forEach((v, i) =>
      ctx.lineTo(
        (i * w) / (arr.length - 1),
        h * (mobile ? 0.74 + (v - 0.71) * 0.66 : v - 0.075),
      ),
    );
    ctx.lineTo(w, h);
    ctx.closePath();
    const g = ctx.createLinearGradient(
      0,
      h * (0.53 + 0.072 * j),
      0,
      h * (0.95 + 0.09 * j),
    );
    g.addColorStop(0, "rgba(8,14,29," + (0.17 + j * 0.095) + ")");
    g.addColorStop(1, "rgba(8,14,29,.015)");
    ctx.fillStyle = g;
    ctx.globalAlpha = mobile ? 0.52 : 0.85;
    ctx.fill();
  });
  ctx.globalAlpha = 1;
  if (!mobile || document.body.classList.contains("gallery")) {
    ctx.fillStyle = "#fff9ee90";
    for (const [x, y, s, r] of [
      [0.79, 0.41, 1, -0.21],
      [0.82, 0.38, 0.68, 0.13],
      [0.77, 0.445, 0.51, -0.1],
    ]) {
      ctx.save();
      ctx.translate(w * x, h * (y - (mobile ? 0.27 : 0.17)));
      const scale = mobile ? s * 0.52 : s;
      ctx.scale(scale, scale);
      ctx.rotate(r);
      ctx.fill(
        new Path2D("M-14 -4 Q-5 -5 0 0 Q5 -8 15 -8 Q5 -6 0 4 Q-5 -2 -14 -4"),
      );
      ctx.restore();
    }
  }
  const noise = ctx.createImageData(160, 160);
  for (let i = 0; i < noise.data.length; i += 4) {
    noise.data[i] =
      noise.data[i + 1] =
      noise.data[i + 2] =
        rand() > 0.5 ? 255 : 0;
    noise.data[i + 3] = rand() * 9;
  }
  const tile = document.createElement("canvas");
  tile.width = tile.height = 160;
  tile.getContext("2d").putImageData(noise, 0, 0);
  ctx.fillStyle = ctx.createPattern(tile, "repeat");
  ctx.fillRect(0, 0, w, h);
}
new ResizeObserver(landscape).observe(document.body);
window.addEventListener("viewchange", landscape);
