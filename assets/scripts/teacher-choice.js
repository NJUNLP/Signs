// AIME24, full-vocabulary OPD (Fig. 1a). Other domains use the paired
// Qwen rows of tab:main-exact-results, with sampled-token OPD (300 steps).
(() => {
  'use strict';
  const dataset = {
    student: 'R1-Distill-1.5B',
    steps: [0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200],
    teachers: [
      {
        name: 'R1-Distill-7B',
        score: 56.67,
        curve: [
          33.75, 25.0, 33.125, 28.95833818190281, 35.625, 28.75, 26.875, 34.58333818190281, 31.04167636380562,
          27.08333818190281, 29.79167636380562,
        ],
      },
      {
        name: 'JustRL-1.5B',
        score: 52.71,
        curve: [
          33.75, 38.33333818190281, 38.54167636380562, 39.58333818190281, 39.375, 43.54167636380562,
          43.33333818190281, 45.625, 43.125, 41.875, 47.91667636380562,
        ],
      },
    ],
    others: [
      {
        domain: 'Code generation',
        benchmark: 'LiveCodeBench v6',
        teacher: [33.52, 31.24],
        student: [18.86, 30.48],
        initial: 20.19,
      },
      {
        domain: 'Instruction following',
        benchmark: 'Multi-IF',
        teacher: [35.98, 29.74],
        student: [19.7, 27.66],
        initial: 22.35,
      },
      {
        domain: 'Tool use',
        benchmark: 'BFCL v3',
        teacher: [85.83, 79.72],
        student: [80.99, 81.43],
        initial: 71.16,
      },
    ],
  };
  // The desktop and portrait layouts share a single 30-second timeline.
  const duration = 30;
  function frame(c, t, data, mobile, dark) {
    const ink = dark ? '#F5F6F8' : '#191b22',
      muted = dark ? '#b8c1ce' : '#586171',
      grid = dark ? '#464d5a' : '#d5dae1',
      white = dark ? '#121316' : '#f7f6f2';
    const blue = dark
      ? { line: '#7BB7FF', fill: '#5CA6FF', ink: '#7BB7FF', pale: '#23395a' }
      : { line: '#155DFC', fill: '#56A2FF', ink: '#155DFC', pale: '#DFECFF' };
    const coral = dark
      ? { line: '#FF8588', fill: '#FF6B6E', ink: '#FF8588', pale: '#4e2426' }
      : { line: '#DC303F', fill: '#FF6568', ink: '#B42336', pale: '#FEDFE1' };
    const colors = [blue, coral],
      sans = 'Inter',
      semi = 'Strong',
      mono = '"JetBrains Mono"',
      title = 'Charter';
    const clip = (v) => Math.max(0, Math.min(1, v)),
      mix = (x, y, a) => x + (y - x) * a;
    const ease = (p) => p * p * (3 - 2 * p),
      go = (a, b) => ease(clip((t - a) / (b - a)));
    const phase = (a, b, d = 0.44) => go(a, a + d) * (1 - go(b - d, b));
    const pct = (x) => x.toFixed(2) + '%';
    function layer(a, fn, dy = 0) {
      if (a <= 0) return;
      c.save();
      c.globalAlpha *= a;
      c.translate(0, dy);
      fn();
      c.restore();
    }
    function txt(str, x, y, size, color = ink, font = sans, align = 'center') {
      c.fillStyle = color;
      c.textAlign = align;
      c.textBaseline = 'alphabetic';
      c.font =
        (font === title ? 'bold ' : font === semi ? '600 ' : '') +
        size +
        'px ' +
        (font === semi ? sans : font);
      c.fillText(str, x, y + size * 0.34, mobile ? 782 : 1550);
    }
    function line(x, y, X, Y, w, color, dash = []) {
      c.beginPath();
      c.setLineDash(dash);
      c.moveTo(x, y);
      c.lineTo(X, Y);
      c.lineWidth = w;
      c.strokeStyle = color;
      c.stroke();
      c.setLineDash([]);
    }
    function dot(x, y, r, col, outline = white, w = 0) {
      c.beginPath();
      c.arc(x, y, r, 0, 2 * Math.PI);
      c.fillStyle = col;
      c.fill();
      if (w) {
        c.lineWidth = w;
        c.strokeStyle = outline;
        c.stroke();
      }
    }
    function point(x, y, r, color) {
      dot(x, y, r + 2, white);
      dot(x, y, r, color.fill, color.line, Math.max(2, r * 0.22));
    }
    // Smooth curves are used only for relationships, never for the checkpoint data.
    function trace(x, y, X, Y, p, color, w, arrow = false) {
      if (p <= 0) return;
      const coords = (u) => [mix(x, X, u), mix(y, Y, ease(u))];
      // Both strokes follow the exact same path.
      c.beginPath();
      c.moveTo(x, y);
      for (let k = 1; k <= 90; k++) c.lineTo(...coords((k * p) / 90));
      function paint(col, width) {
        c.strokeStyle = col;
        c.lineWidth = width;
        c.stroke();
      }
      paint(white, w + 10);
      paint(color.line, w);
      let [xx, yy] = coords(p);
      if (arrow) {
        c.save();
        c.translate(xx, yy);
        c.rotate(Math.atan2(6 * p * (1 - p) * (Y - y), X - x));
        c.scale(clip(p * 5), clip(p * 5));
        c.beginPath();
        c.moveTo(-13, -11);
        c.lineTo(2, 0);
        c.lineTo(-13, 11);
        c.lineWidth = w;
        c.strokeStyle = color.line;
        c.stroke();
        c.restore();
      } else point(xx, yy, 10, color);
    }
    function headline(s, a, b, size = 63) {
      let u = phase(a, b, 0.4);
      layer(u, () => txt(s, 800, 100, size, ink, title), 9 * (1 - u));
    }
    c.save();
    c.lineJoin = 'round';
    c.lineCap = 'round';
    c.fillStyle = white;
    c.fillRect(0, 0, mobile ? 800 : 1600, mobile ? 940 : 900);
    // Keep the protocol visible across the transition from curves to final scores.
    const first = 1 - go(21.25, 21.9);
    const metric = 'AIME24   ·   Avg@16';
    const protocol = 'Full-vocabulary OPD   ·   200 steps';
    layer(1 - go(7.1, 7.55), () => {
      txt(metric, mobile ? 400 : 800, mobile ? 159 : 169, mobile ? 31 : 30, muted);
    });
    layer(go(7.25, 7.8) * first, () => {
      if (mobile) {
        txt(metric, 400, 858, 29, muted);
        txt(protocol, 400, 900, 29, muted);
      } else {
        txt(metric + '   ·   ' + protocol, 800, 852, 29, muted);
      }
    });
    layer(go(21.9, 22.45), () =>
      txt('Sampled-token OPD   ·   300 steps', mobile ? 400 : 800, mobile ? 900 : 852, 29, muted),
    );
    // Stack the teacher pair above the plot on narrow screens. Use the same observations and clock.
    function portrait() {
      const cx = 400;
      function heading(words, a, b) {
        layer(phase(a, b, 0.4), () => {
          const lines = words.split('|');
          lines.forEach((str, i) => txt(str, cx, 82 + (i - (lines.length - 1) / 2) * 50, 44, ink, title));
        });
      }
      layer(first, () => {
        heading('Which teacher would you choose?', -0.4, 4.34);
        heading('Will the stronger teacher|yield a better student?', 4.31, 7.18);
        heading('Same student, two separate OPD runs', 7.1, 13.99);
        heading('The student learns more|from the weaker teacher.', 13.9, 22.5);
        const studentIn = go(0, 0.65),
          shift = go(7.6, 8.7),
          switchToRanks = go(16.4, 17.45);
        const initial = data.teachers[0].curve[0];
        data.teachers.forEach((d, i) => {
          const col = colors[i],
            x = i ? 602 : 198,
            selection = phase(3.12, 6.73, 0.6);
          layer(go(1.18, 1.83) * (i ? 1 - 0.55 * selection : 1), () => {
            txt(i ? 'Weaker teacher' : 'Stronger teacher', x, 227, 34, col.ink, semi);
            txt(d.name, x, 281, 37, ink, mono);
            layer(go(2.03, 2.63), () => {
              if (!i && selection) line(x - 103, 369, x + 103, 369, 12 * selection, col.pale);
              txt(pct(d.score), x, 344, 61, col.ink, semi);
            });
          });
          layer(1 - go(7.45, 7.97), () => {
            const p = i ? go(6.32, 7.28) : go(3.64, 4.75);
            if (p) {
              const dest = i ? 470 : 330;
              c.save();
              c.translate(x, 408);
              c.rotate(Math.atan2(141, dest - x));
              trace(0, 0, Math.hypot(141, dest - x), 0, p, col, 6, true);
              c.restore();
              point(x, 408, 10 * clip(p * 6), col);
              layer(clip(p * 2 - 1), () => txt('OPD', i ? 638 : 162, 483, 32, col.ink, semi));
            }
          });
        });
        const sy = mix(602, 430, shift) + switchToRanks * 280;
        layer(studentIn, () => {
          txt(t < 17 ? 'Student' : 'Student after OPD', cx, sy, 33, ink, semi);
          txt(data.student, cx, sy + 53, 38, ink, mono);
        });
        layer(go(0.44, 1.02) * (1 - go(7.52, 8.04)), () => {
          txt(pct(initial), cx, 739, 65, ink, semi);
          txt('Initial score', cx, 808, 32, muted);
        });
        const x = (k) => 98 + 48 * k,
          y = (v) => 765 - (v - 20) * 7.8;
        layer(go(8.65, 9.02) * (1 - go(16.06, 16.65)), () => {
          for (const val of [20, 30, 40, 50]) {
            line(x(0), y(val), x(10), y(val), 2, grid, [3, 8]);
            txt(val + '%', 77, y(val), 29, muted, sans, 'right');
          }
          line(x(0), y(50), x(0), y(20), 2, muted);
          line(x(0), y(20), x(10), y(20), 2, muted);
          for (const k of [0, 5, 10]) txt('' + data.steps[k], x(k), y(20) + 35, 30, muted);
          txt('Steps', 684, y(20) + 35, 30, muted);
          line(x(0), y(initial), x(10), y(initial), 2, muted, [6, 8]);
          layer(1 - go(12.96, 13.4), () => txt(pct(initial), 684, y(initial), 35, ink, semi));
          for (const [i, d] of data.teachers.entries()) {
            const col = colors[i];
            for (let k = 1; k <= 10; k++) {
              const p = clip((10 * (t - 9.03)) / 4.43 - k + 1);
              if (!p) break;
              line(
                x(k - 1),
                y(d.curve[k - 1]),
                x(k - 1 + p),
                y(mix(d.curve[k - 1], d.curve[k], p)),
                6,
                col.line,
              );
              if (p === 1) point(x(k), y(d.curve[k]), 7, col);
            }
            layer(go(13.4, 13.85), () => txt(pct(d.curve.at(-1)), 684, y(d.curve.at(-1)), 43, col.ink, semi));
          }
          dot(x(0), y(initial), 10, ink, white, 3);
        });
        // Connect the teacher scores to the student outcomes, ordered by final score.
        for (const [i, d] of data.teachers.entries()) {
          const col = colors[i],
            x0 = i ? 602 : 198,
            x1 = 800 - x0,
            p = go(17, 18.65);
          if (p) {
            trace(x0, 411, x1, 570, p, col, 7);
            point(x0, 411, 10, col);
          }
          layer(go(18.28, 18.8), () => txt(pct(d.curve.at(-1)), x1, 633, 60, col.ink, semi));
        }
      });
      if (t <= 21.4) return;
      heading('The same holds in|three other domains.', 21.63, 31);
      layer(go(21.86, 22.4), () => {
        txt('Stronger teacher', 213, 200, 34, blue.ink, semi);
        txt('Weaker teacher', 585, 200, 34, coral.ink, semi);
        txt('Teacher', 148, 272, 30, muted);
        txt('Student after OPD', 637, 272, 30, muted);
      });
      data.others.forEach((d, j) => {
        const a = 22.09 + 0.21 * j,
          top = 318 + 188 * j;
        layer(go(a, a + 0.52), () => {
          txt(d.domain, cx, top, 33, ink, semi);
          for (let i = 0; i < 2; i++) {
            let col = colors[i],
              yy = top + 50 + 82 * i;
            txt(pct(d.teacher[i]), 148, yy, 40, col.ink, semi);
            trace(256, yy, 544, top + 132 - 82 * i, go(a + 0.57, a + 1.76), col, 5);
            point(256, yy, 9, col);
            layer(go(a + 1.52, a + 1.95), () =>
              txt(pct(d.student[i]), 646, top + 132 - 82 * i, 40, col.ink, semi),
            );
          }
        });
      });
    }

    if (mobile) {
      portrait();
      c.restore();
      return;
    }
    const ys = [360, 662],
      tx = 306,
      sx = 1250,
      init = data.teachers[0].curve[0];
    const graph = go(7.65, 8.72),
      rank = go(16.2, 17.55);
    const studentX = mix(mix(sx, 1060, graph), 1285, rank);
    layer(first, () => {
      headline('Which teacher would you choose?', -0.4, 4.34, 54);
      headline('Will the stronger teacher yield a better student?', 4.31, 7.18, 59);
      headline('Same student, two separate OPD runs', 7.1, 13.99, 61);
      headline('The student learns more from the weaker teacher.', 13.9, 22.5, 58);
      // Teacher identities never change position during either experiment.
      data.teachers.forEach((d, i) => {
        let col = colors[i],
          y = ys[i],
          enter = go(1.18, 1.83),
          sel = phase(3.12, 6.73, 0.6);
        layer(
          enter * (i ? 1 - 0.55 * sel : 1),
          () => {
            txt(i ? 'Weaker teacher' : 'Stronger teacher', tx, y - 93, 30, col.ink, semi);
            txt(d.name, tx, y - 36, 34, ink, mono);
            const reveal = go(2.03, 2.63);
            layer(
              reveal,
              () => {
                if (i === 0 && sel > 0)
                  line(tx - 113, y + 65, tx - 113 + 226 * go(3.15, 3.86), y + 65, 13 * sel + 0.001, col.pale);
                txt(pct(d.score), tx, y + 35, 68, col.ink, semi);
              },
              10 * (1 - reveal),
            );
          },
          16 * (1 - enter),
        );
      });
      // A single model label anchors the student. Only the score moves to the plot origin.
      let appear = go(0, 0.63),
        yStudent = mix(410, 222, graph);
      layer(
        appear,
        () => {
          layer(1 - go(16.38, 16.8), () => txt('Student', studentX, yStudent, 32, ink, semi));
          layer(go(16.8, 17.22), () => txt('Student after OPD', studentX, yStudent, 32, ink, semi));
          txt(data.student, studentX, yStudent + 54, 34, ink, mono);
        },
        16 * (1 - appear),
      );
      const left = 684,
        right = 1320,
        axis = 710;
      const X = (step) => mix(left, right, step / 200),
        Y = (score) => axis - (score - 20) * 13;
      const origin = Y(init);
      layer(go(0.44, 1.02) * (1 - go(16.1, 16.7)), () => {
        const a = go(7.76, 8.7);
        txt(pct(init), mix(sx, left - 101, a), mix(552, origin + 1, a), mix(68, 32, a), ink, semi);
        layer(1 - go(7.42, 7.84), () => txt('Initial score', sx, 624, 28, muted));
        layer(go(8.62, 8.98), () => txt('Initial score', left - 101, origin - 40, 24, muted));
      });
      // Blue is selected first. The second path introduces an independent run.
      layer(1 - go(7.45, 7.97), () => {
        for (let i = 0; i < 2; i++) {
          let col = colors[i],
            p = i ? go(6.32, 7.28) : go(3.64, 4.75);
          let start = ys[i] + 10,
            end = 507 + i * 50;
          trace(504, start, 1024, end, p, col, 5, true);
          if (p > 0) point(504, start, 10 * clip(p * 6), col);
          layer(i ? go(6.7, 7.15) : go(4.03, 4.49), () => txt('OPD', 764, i ? 685 : 382, 29, col.ink, semi));
        }
      });
      const lines = go(8.64, 9.02) * (1 - go(16.06, 16.75));
      const progress = clip((t - 9.03) / 4.43);
      layer(lines, () => {
        for (let val of [20, 30, 40, 50]) {
          let y = Y(val);
          if (val !== 20) line(left, y, right, y, 2, grid, [2, 9]);
          txt(val + '%', left - 22, y, 23, muted, sans, 'right');
        }
        line(left, Y(50), left, axis, 2, muted);
        line(left, axis, right, axis, 2, muted);
        for (let step of [0, 50, 100, 150, 200]) {
          let x = X(step);
          line(x, axis, x, axis + 8, 2, muted);
          txt('' + step, x, axis + 34, 25, muted);
        }
        txt('Training steps', X(100), axis + 78, 30, ink);
        line(left, origin, right, origin, 2.3, '#939ba6', [8, 8]);
        for (let [i, teacher] of data.teachers.entries()) {
          let color = colors[i],
            s = teacher.curve;
          for (let k = 1; k < s.length; k++) {
            let a = clip((200 * progress - data.steps[k - 1]) / (data.steps[k] - data.steps[k - 1]));
            if (a <= 0) break;
            let xx = X(mix(data.steps[k - 1], data.steps[k], a)),
              yy = Y(mix(s[k - 1], s[k], a));
            line(X(data.steps[k - 1]), Y(s[k - 1]), xx, yy, 5, color.line);
          }
          for (let k = 1; k < s.length; k++)
            if (data.steps[k] <= 200 * progress) point(X(data.steps[k]), Y(s[k]), 7, color);
        }
        dot(left, origin, 10, ink, white, 3);
      });
      const tie = go(17, 18.65);
      // The connector layer encodes order only. No interpolated values or artificial ranks.
      if (tie > 0)
        for (let i = 0; i < 2; i++) {
          trace(505, ys[i], 1090, ys[1 - i], tie, colors[i], 6);
          point(505, ys[i], 11, colors[i]);
        }
      data.teachers.forEach((teacher, i) => {
        let last = teacher.curve.at(-1),
          color = colors[i];
        let x = mix(right, 1090, rank),
          y = mix(Y(last), ys[1 - i], rank);
        layer(go(13.4, 13.85), () => {
          point(x, y, 10, color);
          txt(pct(last), mix(1437, 1285, rank), y, mix(44, 68, rank), color.ink, semi);
        });
      });
      layer(phase(14.5, 16.32, 0.38), () => {
        const hi = Y(data.teachers[1].curve.at(-1)),
          lo = Y(data.teachers[0].curve.at(-1));
        line(1437, hi + 48, 1437, lo - 48, 2.2, muted);
        for (let y of [hi + 48, lo - 48]) line(1428, y, 1446, y, 2.2, muted);
        c.fillStyle = white;
        c.fillRect(1340, (hi + lo) / 2 - 23, 190, 46);
        txt('18.1 pp', 1437, (hi + lo) / 2, 28, ink, semi);
      });
    });
    if (t > 21.4) {
      headline('The same holds in three other domains.', 21.63, 31, 58);
      layer(go(21.86, 22.4), () => {
        for (let i = 0; i < 2; i++) {
          let x = i ? 976 : 624;
          point(x - 151, 223, 10, colors[i]);
          txt(i ? 'Weaker teacher' : 'Stronger teacher', x + 12, 223, 30, colors[i].ink, semi);
        }
      });
      data.others.forEach((d, j) => {
        const x = 278 + 522 * j,
          a = 22.09 + 0.21 * j;
        layer(go(a, a + 0.52), () => {
          txt(d.domain, x, 335, 38, ink, semi);
          txt(d.benchmark, x, 390, 28, muted);
          txt('Teacher', x - 148, 471, 26, muted);
          txt('Student after OPD', x + 141, 471, 24, muted);
          const row = [545, 692];
          for (let i = 0; i < 2; i++) {
            let col = colors[i];
            txt(pct(d.teacher[i]), x - 148, row[i], 35, col.ink, semi);
            let p = go(a + 0.57, a + 1.76);
            trace(x - 50, row[i], x + 50, row[1 - i], p, col, 4);
            point(x - 50, row[i], 8, col);
            layer(go(a + 1.52, a + 1.95), () =>
              txt(pct(d.student[i]), x + 148, row[1 - i], 35, col.ink, semi),
            );
          }
        });
      });
    }
    c.restore();
  }

  // Use native disclosures for the supporting figures, including old deep links.
  function reveal() {
    const target = document.getElementById(location.hash.slice(1));
    const panel = target?.closest('details');
    if (!panel) return;
    panel.open = true;
    requestAnimationFrame(() => target.scrollIntoView({ block: 'start' }));
  }
  window.addEventListener('hashchange', reveal);
  if (!document.documentElement.hasAttribute('data-restoring')) reveal();

  const story = document.querySelector('.teacher-story'),
    canvas = story.querySelector('canvas');
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const btn = story.querySelector('.story-play'),
    seek = story.querySelector('input');
  const clock = story.querySelector('.story-clock'),
    links = [...story.querySelectorAll('[data-start]')];
  const reduced = matchMedia('(prefers-reduced-motion: reduce)'),
    narrow = matchMedia('(max-width: 680px)');
  let now = reduced.matches ? 19.5 : 0,
    rate = 1,
    playing = false,
    started = reduced.matches,
    visible = false,
    resume = false,
    raf,
    start;
  // These pauses are shared by both storyboards. Controls keep their own clock.
  const holds = [
    [1.02, 1.18], [1.83, 2.03], [2.63, 3.12], [4.75, 6.13],
    [14.31, 14.5], [14.88, 15.94], [18.8, 21.25], [24.47, duration],
  ];
  let paintedTime;
  function draw(force = false) {
    const t = started ? now : 3;
    const hold = holds.find(([from, to]) => t >= from && t <= to);
    const key = hold ? hold[0] : t;
    if (!force && paintedTime === key) return;
    frame(ctx, t, dataset, narrow.matches, document.documentElement.dataset.theme === 'dark');
    paintedTime = key;
  }
  function resize() {
    const mobile = narrow.matches,
      w = mobile ? 800 : 1600,
      h = mobile ? 940 : 900;
    const scale = Math.min(2, Math.max(1, (canvas.clientWidth * devicePixelRatio) / w));
    const width = Math.round(w * scale), height = Math.round(h * scale);
    if (canvas.width === width && canvas.height === height && paintedTime !== undefined) return;
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    ctx.setTransform(canvas.width / w, 0, 0, canvas.height / h, 0, 0);
    draw(true);
  }
  let lastStatus = '';
  function update() {
    draw();
    seek.value = now;
    story.dispatchEvent(new CustomEvent('storytime', {detail: now}));
    const label = playing ? 'Pause animation' : now >= duration ? 'Replay animation' : 'Play animation';
    const chapter = links.findLastIndex((link) => now >= +link.dataset.start);
    const status = [label, chapter, Math.floor(now)].join('/');
    if (status === lastStatus) return;
    lastStatus = status;
    btn.classList.toggle('playing', playing);
    btn.title = label;
    btn.setAttribute('aria-label', label);
    clock.textContent = '0:' + String(Math.floor(now)).padStart(2, '0') + ' / 0:30';
    links.forEach((link, i) => link.setAttribute('aria-current', String(i === chapter)));
  }
  function tick(ts) {
    if (!playing) return;
    now = Math.min(duration, Math.max(0, (ts - start) * rate / 1000));
    if (now >= duration) playing = false;
    update();
    if (playing) raf = requestAnimationFrame(tick);
  }
  function play(t, run) {
    started = true;
    resume = false;
    playing = run;
    now = t;
    start = performance.now() - t * 1000 / rate;
    cancelAnimationFrame(raf);
    update();
    if (run) raf = requestAnimationFrame(tick);
  }
  function toggle() {
    play(now === duration ? 0 : now, !playing);
  }
  story.addEventListener('storyrate', event => {
    rate = event.detail;
    if (playing) start = performance.now() - now * 1000 / rate;
  });
  btn.onclick = canvas.onclick = toggle;
  story.querySelector('.story-restart').onclick = () => play(0, true);
  seek.oninput = () => play(+seek.value, false);
  links.forEach((l) => (l.onclick = () => play(+l.dataset.start, true)));
  function checkView() {
    if (!visible || document.hidden || document.querySelector('#figure-lightbox[open]')) {
      if (playing) {
        play(now, false);
        resume = true;
      }
    } else if (!started || resume) play(now, true);
  }
  story.hidden = false;
  resize();
  update();
  window.addEventListener('opd-theme-change', () => draw(true));
  window.addEventListener('resize', resize);
  Promise.allSettled([
    document.fonts.load('bold 32px Charter'),
    document.fonts.load('600 30px Inter'),
    document.fonts.load('34px "JetBrains Mono"'),
  ]).then(() => draw(true));
  document.addEventListener('visibilitychange', checkView);
  document.querySelector('#figure-lightbox')?.addEventListener('toggle', checkView);
  reduced.addEventListener('change', () => {
    if (reduced.matches) play(19.5, false);
  });
  if (window.IntersectionObserver) {
    const observer = new IntersectionObserver(
      ([entry]) => {
        visible = entry.intersectionRatio >= (visible ? 0.16 : 0.68);
        checkView();
      },
      { threshold: [0, 0.16, 0.68, 1] },
    );
    observer.observe(canvas);
  }
})();
