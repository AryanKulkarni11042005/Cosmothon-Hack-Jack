import { useEffect, useRef } from "react";

// The canvas is drawn at 1/PX of the screen size and scaled up with `image-rendering: pixelated`,
// so every "art pixel" is a crisp PX x PX block: real 8-bit look, and very little drawing work.
const PX = 3;
const FRAME_MS = 1000 / 30;

const STAR_COLORS = ["#ffffff", "#f3ead8", "#d8ccff", "#b9a6ff", "#a78bfa"];

// Asteroid sprites. "." transparent, 2 rim, 3 body, 4 crater, 5 highlight (palette from the Quasar logo).
const ASTEROID_PALETTE = { 2: "#2b2541", 3: "#5a5375", 4: "#2f2946", 5: "#8c84a8" };
const ASTEROID_SPRITES = [
  ["..2222...", ".255332..", "25533432.", "253343332", "233333342", "234333332", ".2333332.", "..22222.."],
  [".2222.", "255332", "253432", "233332", ".2222."],
  [
    "...22222...",
    "..2553332..",
    ".255334332.",
    "25533333322",
    "25343333432",
    "23333433332",
    "23433333322",
    ".233333322.",
    "..222222...",
  ],
];

function rotate(sprite) {
  // 90 degrees clockwise
  const h = sprite.length;
  const w = sprite[0].length;
  const out = [];
  for (let x = 0; x < w; x++) {
    let row = "";
    for (let y = h - 1; y >= 0; y--) row += sprite[y][x];
    out.push(row);
  }
  return out;
}

const ASTEROID_FRAMES = ASTEROID_SPRITES.map((s) => {
  const r1 = rotate(s);
  const r2 = rotate(r1);
  return [s, r1, r2, rotate(r2)];
});

const rand = (a, b) => a + Math.random() * (b - a);
const pick = (arr) => arr[Math.floor(Math.random() * arr.length)];

function makeStars(w, h) {
  const n = Math.round((w * h) / 650);
  const stars = [];
  for (let i = 0; i < n; i++) {
    const layer = Math.random() < 0.6 ? 0 : Math.random() < 0.75 ? 1 : 2;
    stars.push({
      x: rand(0, w),
      y: rand(0, h),
      layer,
      base: layer === 0 ? rand(0.25, 0.55) : layer === 1 ? rand(0.45, 0.8) : rand(0.7, 1),
      color: Math.random() < 0.7 ? STAR_COLORS[0] : pick(STAR_COLORS),
      phase: rand(0, Math.PI * 2),
      speed: rand(0.6, 2.2),
      sparkle: layer === 2 && Math.random() < 0.35,
    });
  }
  return stars;
}

function makeAsteroid(w, h, fromRight) {
  const kind = Math.floor(Math.random() * ASTEROID_FRAMES.length);
  return {
    kind,
    x: fromRight ? w + rand(4, w * 0.5) : rand(0, w),
    y: rand(h * 0.08, h * 0.92),
    vx: -rand(1.2, 3.6),
    vy: rand(-0.35, 0.35),
    frame: Math.floor(Math.random() * 4),
    tumbleMs: rand(900, 2400),
    tumbleAt: 0,
    alpha: rand(0.45, 0.8),
  };
}

export default function SpaceBackground() {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    const reduceMq = window.matchMedia("(prefers-reduced-motion: reduce)");

    let w = 0;
    let h = 0;
    let stars = [];
    let asteroids = [];
    let meteor = null;
    let nextMeteorAt = performance.now() + rand(4000, 9000);
    let raf = 0;
    let last = 0;
    let lastDraw = 0;

    function resize() {
      w = Math.max(1, Math.ceil(window.innerWidth / PX));
      h = Math.max(1, Math.ceil(window.innerHeight / PX));
      canvas.width = w;
      canvas.height = h;
      ctx.imageSmoothingEnabled = false;
      stars = makeStars(w, h);
      const count = Math.max(3, Math.min(6, Math.round((w * h) / 26000)));
      asteroids = Array.from({ length: count }, () => makeAsteroid(w, h, false));
    }

    function drawStar(s, t) {
      const tw = 0.6 + 0.4 * Math.sin(t * 0.001 * s.speed + s.phase);
      const a = Math.min(1, s.base * tw);
      const x = Math.floor(s.x);
      const y = Math.floor(s.y);
      ctx.globalAlpha = a;
      ctx.fillStyle = s.color;
      ctx.fillRect(x, y, 1, 1);
      if (s.sparkle && tw > 0.75) {
        ctx.globalAlpha = a * (tw - 0.6) * 1.6;
        ctx.fillRect(x - 1, y, 1, 1);
        ctx.fillRect(x + 1, y, 1, 1);
        ctx.fillRect(x, y - 1, 1, 1);
        ctx.fillRect(x, y + 1, 1, 1);
        if (tw > 0.93) {
          ctx.globalAlpha = a * 0.35;
          ctx.fillRect(x - 2, y, 1, 1);
          ctx.fillRect(x + 2, y, 1, 1);
          ctx.fillRect(x, y - 2, 1, 1);
          ctx.fillRect(x, y + 2, 1, 1);
        }
      }
    }

    function drawAsteroid(a) {
      const sprite = ASTEROID_FRAMES[a.kind][a.frame];
      const ox = Math.floor(a.x);
      const oy = Math.floor(a.y);
      ctx.globalAlpha = a.alpha;
      for (let y = 0; y < sprite.length; y++) {
        const row = sprite[y];
        for (let x = 0; x < row.length; x++) {
          const c = row[x];
          if (c === ".") continue;
          ctx.fillStyle = ASTEROID_PALETTE[c];
          ctx.fillRect(ox + x, oy + y, 1, 1);
        }
      }
    }

    function drawMeteor(m) {
      const len = 12;
      const mag = Math.hypot(m.vx, m.vy);
      const ux = m.vx / mag;
      const uy = m.vy / mag;
      for (let i = len; i >= 0; i--) {
        ctx.globalAlpha = (1 - i / len) * 0.9 * m.fade;
        ctx.fillStyle = i < 2 ? "#ffffff" : i < 6 ? "#e9e1ff" : "#a78bfa";
        ctx.fillRect(Math.floor(m.x - ux * i), Math.floor(m.y - uy * i), 1, 1);
      }
    }

    function step(t, dt) {
      const sec = dt / 1000;
      const drift = [0.4, 0.9, 1.6];
      for (const s of stars) {
        s.x -= drift[s.layer] * sec;
        if (s.x < -2) {
          s.x = w + 2;
          s.y = rand(0, h);
        }
      }
      for (let i = 0; i < asteroids.length; i++) {
        const a = asteroids[i];
        a.x += a.vx * sec;
        a.y += a.vy * sec;
        if (t - a.tumbleAt > a.tumbleMs) {
          a.frame = (a.frame + 1) % 4;
          a.tumbleAt = t;
        }
        if (a.x < -16 || a.y < -16 || a.y > h + 16) asteroids[i] = makeAsteroid(w, h, true);
      }
      if (!meteor && t > nextMeteorAt) {
        meteor = { x: rand(w * 0.35, w), y: rand(-4, h * 0.3), vx: -rand(70, 110), vy: rand(28, 48), life: 0, fade: 1 };
      }
      if (meteor) {
        meteor.x += meteor.vx * sec;
        meteor.y += meteor.vy * sec;
        meteor.life += sec;
        if (meteor.life > 0.9) meteor.fade = Math.max(0, 1 - (meteor.life - 0.9) / 0.4);
        if (meteor.fade <= 0 || meteor.x < -20 || meteor.y > h + 20) {
          meteor = null;
          nextMeteorAt = t + rand(6000, 14000);
        }
      }
    }

    function draw(t) {
      ctx.clearRect(0, 0, w, h);
      for (const s of stars) drawStar(s, t);
      for (const a of asteroids) drawAsteroid(a);
      if (meteor) drawMeteor(meteor);
      ctx.globalAlpha = 1;
    }

    function loop(t) {
      raf = requestAnimationFrame(loop);
      if (t - lastDraw < FRAME_MS) return;
      const dt = Math.min(100, t - (last || t));
      last = t;
      lastDraw = t;
      step(t, dt);
      draw(t);
    }

    function start() {
      cancelAnimationFrame(raf);
      if (reduceMq.matches) {
        draw(performance.now()); // one still frame, no motion
        return;
      }
      last = 0;
      raf = requestAnimationFrame(loop);
    }

    function onVisibility() {
      if (document.hidden) cancelAnimationFrame(raf);
      else start();
    }

    let resizeTimer = 0;
    function onResize() {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        resize();
        start();
      }, 120);
    }

    resize();
    start();
    window.addEventListener("resize", onResize);
    document.addEventListener("visibilitychange", onVisibility);
    reduceMq.addEventListener("change", start);
    return () => {
      cancelAnimationFrame(raf);
      clearTimeout(resizeTimer);
      window.removeEventListener("resize", onResize);
      document.removeEventListener("visibilitychange", onVisibility);
      reduceMq.removeEventListener("change", start);
    };
  }, []);

  return (
    <div className="space-bg" aria-hidden="true">
      <canvas ref={canvasRef} className="space-canvas" />
    </div>
  );
}
