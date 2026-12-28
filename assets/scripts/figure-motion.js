/* The published SVG stays in its link for sizing, zoom, print and fallback.
 * The waiting frame contains axes and guides only. Curves and inspection
 * markers are constructed on demand, inside that same frame. */
(() => {
    'use strict';
    if (typeof signsFigureData === 'undefined' || !window.requestAnimationFrame) return;
    const reduced = matchMedia('(prefers-reduced-motion: reduce)');
    const svgNS = 'http://www.w3.org/2000/svg';
    const clamp = (n) => Math.max(0, Math.min(1, n));
    const ease = (n) => n * n * (3 - 2 * n);
    const nearest = (xs, value) => xs.reduce((a, b) => (Math.abs(b - value) < Math.abs(a - value) ? b : a));
    const score = new Intl.NumberFormat('en', { minimumFractionDigits: 1, maximumFractionDigits: 1 });
    const domains = ['Math', 'LiveCodeBench v6', 'Multi-IF', 'BFCL v3'];
    const titles = {
        3: domains,
        4: ['JustRL-1.5B', 'R1-Distill-7B', 'Top-16', 'Sampled', 'Full vocabulary'],
        5: domains,
        6: ['Flip', 'Flip rest'],
        7: ['R1-Distill-7B + JustRL signs', 'JustRL + R1-Distill-7B signs'],
        8: domains,
        13: ['Reference checkpoint'],
        14: ['Mask from the start'],
    };
    const scenes = {
        2: { size: [256.08, 145.92], duration: 3700 },
        15: { size: [258, 73.5], duration: 2750 },
    };
    function node(tag, cls, parent, text) {
        const el = document.createElement(tag);
        el.className = cls;
        if (text != null) el.textContent = text;
        parent.append(el);
        return el;
    }
    function vector(parent, tag, attrs = {}) {
        const el = document.createElementNS(svgNS, tag);
        for (const [key, val] of Object.entries(attrs)) el.setAttribute(key, val);
        parent.append(el);
        return el;
    }
    function box(parent, x, y, width, height, fill = 'var(--bg)') {
        return vector(parent, 'rect', { x, y, width, height, fill });
    }
    function tone(name) {
        return 'var(--motion-' + name + ')';
    }

    // Order matches the plot sources (including hollow control markers).
    function style(id, panel, i, count) {
        const line = (label, color, weight, marker = '', opacity = 1, dash = '') => ({
            label,
            color: tone(color),
            weight,
            marker,
            opacity,
            dash,
        });
        if (id === 3) {
            const small = ['JustRL-1.5B', 'Nemotron-1.5B', 'UltraData-IF-1.5B', 'Hammer2.1-1.5B'];
            return i
                ? line(small[panel], 'red', 1.55, 'circle')
                : line(panel === 3 ? 'Hammer2.1-7B' : 'R1-Distill-7B', 'blue', 1.55, 'circle');
        }
        if (id === 4) {
            if (panel < 2)
                return i === count - 1
                    ? line('Baseline', panel ? 'blue' : 'red', 1.8)
                    : line('c = ' + [0.1, 0.2, 0.4, 0.8, 1, 1.6][i], 'gray', 1.05, '', 0.26 + i * 0.115);
            const swap = i >= 2;
            const red = i === 0 || i === 3;
            return line(
                ['JustRL baseline', '7B baseline', 'JustRL with 7B signs', '7B with JustRL signs'][i],
                red ? 'red' : 'blue',
                swap ? 1.45 : 1.7,
                swap ? 'open-circle' : '',
                swap ? 1 : 0.46,
                swap ? '5.51 3.19' : '',
            );
        }
        if (id === 5) {
            const j = i - count + 7;
            if (j < 0) return line('', i < 4 ? 'red' : 'blue', 0.75, '', 0.22);
            if (j < 4)
                return line(
                    '',
                    j < 2 ? 'red' : 'blue',
                    1,
                    'open-circle',
                    j === 0 || j === 3 ? 0.48 : 0.74,
                    '3.4 1.8',
                );
            return [
                line('40% flipped', 'red', 1.45, 'circle'),
                line('60% flipped', 'blue', 1.45, 'circle'),
                line('50% flipped', 'ink', 1.8, 'circle'),
            ][j - 4];
        }
        if (id === 6 || id === 7) {
            if (id === 7 && i === 0) return line('Baseline OPD', 'gray', 1.35, 'circle');
            const random = i === count - 2;
            return line(
                random ? 'Random' : 'Critical',
                id === 6 ? 'red' : 'gold',
                random ? 1.35 : 1.75,
                (random ? 'open-' : '') + (id === 6 ? 'triangle' : 'diamond'),
                1,
                random ? '4.86 2.84' : '',
            );
        }
        if (id === 8)
            return [
                line('No mask', 'blue', 1.35, 'circle'),
                line('Random mask', 'violet', 1.18, 'open-square', 0.9, '4 2.4'),
                line('Replace', 'gold', 1.5, 'diamond'),
                line('Mask', 'violet', 1.7, 'square'),
            ][i];
        if (id === 13)
            return i
                ? line('OPD with mask', 'violet', 1.55, 'square')
                : line('Checkpoint itself', 'gray', 1.1, 'open-diamond', 1, '3.3 1.8');
        return i ? line('Mask', 'violet', 1.65, 'square') : line('No mask', 'blue', 1.45, 'circle');
    }

    function dot(parent, type, x, y, color, r) {
        const fill = type.startsWith('open') ? 'var(--bg)' : color;
        const shape = type.split('-').pop();
        const props = { fill, stroke: color, 'stroke-width': 0.72 };
        if (shape === 'circle') return vector(parent, 'circle', { ...props, cx: x, cy: y, r });
        const path = {
            square: 'M-1 -1 H1 V1 H-1 Z',
            diamond: 'M0 -1.3 L1.3 0 0 1.3 -1.3 0 Z',
            triangle: 'M0 -1.35 L1.15 .9 -1.15 .9 Z',
        }[shape];
        return vector(parent, 'path', {
            ...props,
            d: path,
            transform: 'translate(' + x + ' ' + y + ') scale(' + r + ')',
            'vector-effect': 'non-scaling-stroke',
        });
    }

    // Per-figure choreography, in SVG points. The original signs, figures,
    // results and labels are revealed in place. No number is animated by counting.
    function explain(id, layer, tracks) {
        function uncover(x, y, w, h, start, duration, dir = 'fade') {
            const cover = box(layer, x, y, w, h);
            // Adjacent masks share edges, including at fractional page widths.
            if (dir === 'fade') cover.setAttribute('shape-rendering', 'crispEdges');
            tracks.push((t) => {
                const p = ease(clamp((t - start) / duration));
                if (dir === 'right') {
                    cover.setAttribute('x', x + w * p);
                    cover.setAttribute('width', w * (1 - p));
                } else cover.style.opacity = 1 - p;
            });
        }
        function highlight(cx, cy, w, h, color, start, end) {
            const ring = box(layer, cx - w / 2, cy - h / 2, w, h, 'none');
            ring.setAttribute('rx', 3);
            ring.setAttribute('stroke', tone(color));
            ring.setAttribute('stroke-width', 1.3);
            tracks.push((t) => {
                const p = clamp((t - start) / (end - start));
                ring.style.opacity = Math.min(1, p * 5, (1 - p) * 4);
            });
        }
        if (id === 2) {
            // Rollout -> two teachers -> disagree at "2", agree at "get" -> flipping vs masking.
            uncover(0, 34, 256, 19, 120, 430);
            uncover(0, 53, 256, 38, 500, 430);
            uncover(0, 91, 256, 20, 1590, 500);
            uncover(0, 111, 256, 19, 2350, 460);
            highlight(105.5, 61, 20, 52, 'red', 900, 1770);
            highlight(159, 61, 19, 52, 'gray', 1230, 1860);
            for (const x of [88, 123, 141, 177]) highlight(x, 100.5, 16.5, 16, 'red', 1880, 2480);
            highlight(105.5, 118.2, 18, 18, 'violet', 2560, 3680);
        } else if (id === 6 || id === 7) {
            uncover(2, 118, 199, 20, 240, 350);
            uncover(2, 138, 199, 21, 570, 350);
            if (id === 7) {
                highlight(113.4, 129, 22.5, 19, 'gold', 370, 1190);
                highlight(113.4, 148.5, 22.5, 19, 'violet', 740, 1400);
                uncover(321.6, 60, 33, 86, 2760, 240);
                uncover(437.8, 60, 32.7, 86, 2760, 240);
            }
        } else if (id === 8) {
            // Keep a continuous grid behind the recovery bars. The SVG carries
            // the final outlines and labels, revealed together after the rise.
            const recovery = axes(layer, {
                box: [383.29, 38.37, 457.4, 110.86],
                guides: [95.5, 80.14, 64.79, 49.43].map((y) => [y, 0.6]),
            });
            const bars = [
                [389.02, 59.5],
                [412.93, 81.74],
                [436.84, 52.01],
            ];
            bars.forEach(([x, top], i) => {
                const bar = box(recovery, x, 110.5, 14.83, 0, 'var(--purple)');
                bar.setAttribute('stroke', tone('violet'));
                bar.setAttribute('stroke-width', 0.75);
                tracks.push((time) => {
                    const t = time - 1950 - 125 * i;
                    const height = (110.5 - top) * ease(clamp(t / 415));
                    bar.setAttribute('height', height);
                    bar.setAttribute('y', 110.5 - height);
                });
            });
            tracks.push((time) => {
                recovery.style.opacity = 1 - ease(clamp((time - 2615) / 155));
            });
        } else if (id === 13) {
            // The right-hand scale is defined by the last measured mask score.
            uncover(144, 26, 37.1, 66, 4920, 380);
        } else if (id === 14) {
            uncover(125, 25.5, 152, 11.1, 1350, 240);
            // The step-75 replay has its own start and is independent of panel a.
            for (let i = 0; i < 4; i++) uncover(125, 36.6 + i * 13.55, 152, 13.55, 1600 + i * 125, 360);
        } else if (id === 15) {
            uncover(44, 12, 68, 13, 100, 300);
            uncover(44, 25, 68, 31, 230, 530, 'right');
            uncover(112, 12, 30, 47, 660, 350);
            uncover(142, 0, 116, 13, 950, 300);
            uncover(144, 15, 68, 25, 1170, 530, 'right');
            uncover(212, 15, 46, 44, 1490, 300);
            uncover(142, 40, 70, 13, 1790, 360);
            highlight(177.5, 32.5, 13, 13, 'violet', 1590, 2620);
        }
    }

    // The opaque chart interior is present before the source image can be
    // seen. Keep the original axis typography and reproduce only the grid.
    function axes(layer, spec) {
        const [l, t, r, b] = spec.box;
        const chart = vector(layer, 'g');
        box(chart, l + 0.36, t - 0.45, r - l + 0.25, b - t + 0.1);
        for (const [gy, weight] of spec.guides) {
            if (weight !== 0.6 || gy > b - 0.4) continue;
            vector(chart, 'path', {
                d: 'M' + l + ' ' + gy + 'H' + r,
                stroke: 'var(--rule-strong)',
                'stroke-width': weight,
                opacity: 0.68,
                'stroke-dasharray': '1 2.1',
            });
        }
        return chart;
    }

    // Reveal the actual compact SVG. Keep the baseline labels in view and
    // uncover each annotation as a unit, independently of the moving edge.
    const checkpointTimes = [180, 490, 830, 1770, 2050, 2360, 3200, 3540, 3770, 4160, 4570, 4900];
    function checkpointStep(ms, steps) {
        const j = checkpointTimes.findIndex(time => time > ms);
        if (j < 0) return steps.at(-1);
        if (!j) return 0;
        const start = checkpointTimes[j - 1] + ([400, 1400].includes(steps[j - 1]) ? 550 : 0);
        return steps[j - 1] + (steps[j] - steps[j - 1]) * ease(clamp((ms - start) / (checkpointTimes[j] - start)));
    }

    function checkpointPlot(chart, spec, inspectLayer) {
        const [l,t,r,b,x0,x1,lo,hi] = spec.box;
        const {steps, series} = spec;
        const x = step => x0 + (x1 - x0) * step / steps.at(-1);
        const y = value => b - (value - lo) * (b - t) / (hi - lo);
        const cover = vector(chart, 'path', {fill: 'var(--bg)'});
        const labels = [
            [30, 41, 22, 17, 830], [55, 28, 27, 17, 2360],
            [123, 26, 14, 9, 4900], [125, 54, 18, 9, 4900],
        ].map(([a,c,w,h,time]) => [box(chart,a,c,w,h),time]);
        const pulses = steps.map((step,j) => vector(chart,'circle',{
            cx:x(step), cy:y(series[1][j] ?? series[0][j]), fill:'none',
            stroke:tone(j ? 'violet' : 'gray'), 'stroke-width':0.75, opacity:0,
        }));
        const cross = vector(inspectLayer,'g',{display:'none'});
        const rule = vector(cross,'path',{d:'M0 '+t+'V'+b,stroke:'var(--ink)',
            'stroke-width':0.65,'stroke-dasharray':'1.7 1.6',opacity:0.62});
        const traces = series.map((values,i) => {
            const line = style(13,0,i);
            const cursor = vector(cross,'circle',{r:2.35,fill:line.color,stroke:'var(--bg)','stroke-width':0.8});
            return {...line,values,cursor};
        });
        return {
            l,t,r,b,steps,traces,
            stepAt: px => nearest(steps, steps.at(-1)*(px-x0)/(x1-x0)),
            reveal(step,ms) {
                const edge = x(step)+2.1;
                // Follow the outline of the two baseline captions below the data.
                const cut = Math.min(144,edge);
                // Leave room for the complete 400- and 1,400-step labels while paused.
                const upper = ms < 830 ? l+0.4 : Math.max(cut, ms >= 2360 ? 82 : 52);
                const middle = ms < 830 ? l+0.4 : Math.max(cut,52);
                cover.setAttribute('d', `M${upper} 27.9H144V66H${Math.max(68,cut)}V76.9H${cut}V${ms < 830 ? 58.5 : 58}H${middle}V45H${upper}Z`);
                cover.style.opacity = 1-ease(clamp((ms-4900)/250));
                for (const [el,time] of labels) el.style.opacity = 1-ease(clamp((ms-time)/220));
                pulses.forEach((el,j) => {
                    const key = [400,1400,4380].includes(steps[j]);
                    const f = clamp((ms-checkpointTimes[j])/(key ? 560 : 270));
                    el.setAttribute('r', 2.2 + (key ? 4 : 2)*f);
                    el.setAttribute('opacity', Math.sin(Math.PI*f)*(key ? 0.85 : 0.48));
                });
            },
            point(step) {
                const j = steps.indexOf(step);
                cross.setAttribute('display',j < 0 ? 'none' : 'inline');
                if (j < 0) return;
                rule.setAttribute('transform','translate('+x(step)+' 0)');
                for (const {values,cursor} of traces) {
                    cursor.setAttribute('cx',x(step));
                    cursor.setAttribute('cy',y(values[j] ?? spec.baseline));
                }
            },
        };
    }

    function plot(id, index, spec, chart, inspectLayer) {
        const [l, t, r, b, x0, x1, lo, hi] = spec.box;
        const { steps, series } = spec;
        const max = steps.at(-1);
        const x = (s) => x0 + ((x1 - x0) * s) / max;
        const y = (v) => b - ((v - lo) * (b - t)) / (hi - lo);
        const references = vector(chart, 'g');
        for (const [gy, weight] of spec.guides) {
            if (weight === 0.6 || gy > b - 0.4) continue;
            const ref = id !== 6 && weight === 1.05 ? tone(gy === spec.guides.at(-1)[0] ? 'blue' : 'red') : tone('gray');
            vector(references, 'path', {
                d: 'M' + l + ' ' + gy + 'H' + r,
                stroke: ref,
                'stroke-width': weight,
                opacity: 0.85,
                'stroke-dasharray': weight === 1.05 ? '4.2 2.6' : '2.4 2.1',
            });
        }
        const clipId = 'signs-plot-' + id + '-' + index;
        const clip = vector(chart, 'clipPath', { id: clipId, clipPathUnits: 'userSpaceOnUse' });
        const rect = box(clip, l, t - 2, 0, b - t + 3);
        const curves = vector(chart, 'g', { 'clip-path': 'url(#' + clipId + ')' });
        const cross = vector(inspectLayer, 'g');
        const rule = vector(cross, 'path', {
            d: 'M0 ' + t + 'V' + b,
            stroke: 'var(--ink)',
            'stroke-width': 0.65,
            'stroke-dasharray': '1.7 1.6',
            opacity: 0.62,
        });
        const traces = series.map((values, i) => {
            const line = style(id, index, i, series.length);
            const g = vector(curves, 'g', { opacity: line.opacity });
            const points = values.map((v, j) => [x(steps[j]), y(v)]);
            vector(g, 'polyline', {
                points: points.join(' '),
                fill: 'none',
                stroke: line.color,
                'stroke-width': line.weight,
                'stroke-linejoin': 'round',
                'stroke-dasharray': line.dash || 'none',
            });
            if (line.marker)
                for (const [px, py] of points) dot(g, line.marker, px, py, line.color, id === 5 ? 1.08 : 1.45);
            const cursor =
                line.label &&
                vector(cross, 'circle', { r: 2.35, fill: line.color, stroke: 'var(--bg)', 'stroke-width': 0.8 });
            return { ...line, values, cursor };
        });
        cross.style.display = 'none';
        return {
            l,
            t,
            r,
            b,
            steps,
            traces,
            stepAt: (px) => nearest(steps, (max * (px - x0)) / (x1 - x0)),
            reveal(step) {
                const end = Math.min(step / max, 1);
                if (end === 1 && chart.style.opacity === '0') return;
                references.style.opacity = ease(clamp(end / 0.07));
                rect.setAttribute('width', end ? x(step) - l + 2.5 : 0);
                chart.style.opacity = 1 - ease(clamp((end - 0.965) / 0.035));
            },
            point(step) {
                const j = steps.indexOf(step);
                cross.style.display = j < 0 ? 'none' : '';
                if (j < 0) return;
                rule.setAttribute('transform', 'translate(' + x(step) + ' 0)');
                for (const { cursor, values } of traces) {
                    if (!cursor) continue;
                    cursor.style.display = j < values.length ? '' : 'none';
                    if (j >= values.length) continue;
                    cursor.setAttribute('cx', x(step));
                    cursor.setAttribute('cy', y(values[j]));
                }
            },
        };
    }

    function mount(id, data) {
        const fig = document.getElementById('fig' + id);
        const link = fig?.querySelector('a.figure-link');
        const img = link?.querySelector('img');
        if (!img) return;
        // Animation data uses paper IDs. Readers see the homepage numbering.
        const pageNumber = link.id.replace(/^figure-/, '') || id;
        const motionLabel = link.dataset.motionLabel || 'Figure ' + pageNumber;
        const [width, height] = data.size;
        const stage = node('span', 'motion-stage', link);
        stage.append(img);
        const tracks = [],
            panels = [];
        const svg = vector(stage, 'svg', {
            viewBox: '0 0 ' + width + ' ' + height,
            'aria-hidden': 'true',
            class: 'motion-svg',
        });
        const layer = vector(svg, 'g');
        layer.style.display = 'none';
        const charts = (data.panels || []).map((spec) => id === 13 ? vector(layer,'g') : axes(layer, spec));
        explain(id, layer, tracks);

        function prepare() {
            if (panels.length || !charts.length) return;
            const inspectLayer = vector(svg, 'g');
            charts.forEach((chart, i) => panels.push(id === 13 ? checkpointPlot(chart, data.panels[i], inspectLayer) : plot(id, i, data.panels[i], chart, inspectLayer)));
        }
        const steps = [...new Set((data.panels || []).flatMap((p) => p.steps))].sort((a, b) => a - b);
        const last = steps.at(-1);
        const mixedEnds = data.panels?.some((panel) => panel.steps.at(-1) !== last);
        const delay = { 6: 720, 7: 720, 14: 320 }[id] || 0;
        const span = { 3: 2360, 4: 2200, 5: 2350, 6: 2060, 7: 2060, 8: 2050, 13: 5460, 14: 1520 }[id] || 1950;
        const duration = data.duration || { 7: 3040, 8: 2780, 14: 2370 }[id] || delay + span;
        const timeLabel = (step) => (id === 13 ? 'RL step ' : 'Step ') + step.toLocaleString('en');
        let played = false,
            frame = 0,
            elapsed = duration,
            anchor = 0,
            selected = last,
            active = 0;
        let slider, label, tip;
        const controls = document.createElement('div');
        controls.className = 'motion-controls' + (steps.length ? '' : ' motion-story');
        link.after(controls);
        const play = node('button', 'motion-play', controls);
        play.type = 'button';
        const icon = vector(play, 'svg', {
            viewBox: '0 0 20 20',
            width: 15,
            height: 15,
            fill: 'none',
            stroke: 'currentColor',
            'stroke-width': 1.7,
            'stroke-linejoin': 'round',
            'stroke-linecap': 'round',
            'aria-hidden': 'true',
        });
        const symbol = vector(icon, 'path');
        const caption = node('span', '', play);
        function button(state) {
            const paths = {
                Replay: 'M3 3v5h5 M3.3 8A7 7 0 1 1 4 14',
                Pause: 'M7 4v12M13 4v12',
                Play: 'M5 3l11 7-11 7z',
            };
            caption.textContent = state;
            play.setAttribute('aria-label', state + ' ' + motionLabel);
            symbol.setAttribute('d', paths[state]);
        }
        function read(step, progress) {
            if (!slider) return;
            selected = step;
            slider.value = progress * last;
            slider.style.setProperty('--progress', progress * 100 + '%');
            const text =
                mixedEnds && elapsed === duration && step === last && tip.hidden ? 'All steps' : timeLabel(step);
            if (label.textContent !== text) label.textContent = text;
            if (slider.getAttribute('aria-valuetext') !== text) slider.setAttribute('aria-valuetext', text);
        }
        function clear() {
            if (!tip || tip.hidden) return;
            tip.hidden = true;
            controls.classList.remove('inspecting');
            for (const p of panels) p.point(null);
        }
        function stop() {
            cancelAnimationFrame(frame);
            frame = 0;
        }
        function finish() {
            stop();
            clear();
            layer.style.display = 'none';
            elapsed = duration;
            read(last, 1);
            button(played ? 'Replay' : 'Play');
        }
        function waitForReader() {
            if (played) return;
            if (!observer || reduced.matches) return finish();
            stop();
            clear();
            elapsed = 0;
            paint();
            layer.style.display = '';
            button('Play');
        }
        function paint() {
            const t = clamp((elapsed - delay) / span);
            // Ease the ends, while giving the steep first steps time on screen.
            const f = id === 13 ? checkpointStep(elapsed, steps) / last : ease(t);
            for (const p of panels) p.reveal(last * f, elapsed);
            for (const update of tracks) update(elapsed);
            if (slider) {
                const actual = steps.findLast((s) => s <= last * f + 1e-8);
                read(actual, f);
            }
        }
        function run() {
            prepare();
            played = true;
            clear();
            if (elapsed >= duration) elapsed = 0;
            anchor = performance.now() - elapsed;
            layer.style.display = '';
            button('Pause');
            paint();
            function tick(now) {
                elapsed = Math.max(0, now - anchor);
                if (elapsed >= duration) return finish();
                paint();
                frame = requestAnimationFrame(tick);
            }
            frame = requestAnimationFrame(tick);
        }
        play.addEventListener('click', () => {
            if (frame) {
                stop();
                button('Play');
            } else run();
        });

        // A guide is shown only for the same measured step. For example Fig. 8
        // uses 25-step evaluations for math and 20-step evaluations elsewhere.
        function show(step, panelIndex, hover = false) {
            prepare();
            if (!played || elapsed < duration) {
                played = true;
                finish();
            }
            const viewport = link.getBoundingClientRect();
            const rect = stage.getBoundingClientRect();
            if (!hover && link.scrollWidth > link.clientWidth + 1) {
                // On phones, inspect the panel actually in view after a swipe.
                // If only the schematic is visible, the slider reveals its first plot.
                const center = ((viewport.left + viewport.width / 2 - rect.left) * width) / rect.width;
                const distances = panels.map((p) =>
                    p.steps.includes(step) ? Math.abs((p.l + p.r) / 2 - center) : Infinity,
                );
                panelIndex = distances.indexOf(Math.min(...distances));
                const panel = panels[panelIndex];
                const mid = (panel.l + panel.r) / 2;
                if ((Math.abs(mid - center) * rect.width) / width > viewport.width / 2)
                    link.scrollLeft = (rect.width * mid) / width - viewport.width / 2;
            }
            if (!panels[panelIndex].steps.includes(step))
                panelIndex = panels.findIndex((p) => p.steps.includes(step));
            const p = panels[panelIndex];
            active = panelIndex;
            tip.hidden = false;
            read(step, step / last);
            for (const panel of panels) panel.point(step);
            const idx = p.steps.indexOf(step);
            tip.replaceChildren();
            const header = node('div', 'motion-tip-head', tip);
            node('b', '', header, titles[id][panelIndex]);
            node('span', '', header, timeLabel(step));
            let spoken = titles[id][panelIndex] + ' ' + timeLabel(step);
            const lines = p.traces.filter((s) => s.label);
            if (id === 5) lines.sort((a, b) => a.label.localeCompare(b.label));
            for (let series of lines) {
                if (id === 13 && step === 0 && series.values[idx] == null)
                    series = {...series, label:'No mask', values:[data.panels[0].baseline]};
                const row = node('div', 'motion-tip-line', tip);
                const name = node('span', '', row, series.label);
                name.style.setProperty('--series', series.color);
                if (series.marker.startsWith('open')) name.className = 'hollow';
                const value = series.values[idx];
                const formatted = value == null ? '—' : score.format(value) + '%';
                node('b', '', row, formatted);
                spoken += ' ' + series.label + ' ' + formatted;
            }
            slider.setAttribute('aria-valuetext', spoken);
            // Hover replaces the scrubber temporarily. While the reader is
            // dragging it, dock the values outside the plot and keep the track.
            // Keep slider readouts in the page flow, clear of the caption.
            tip.classList.toggle('below-slider', !hover);
            if (!hover) {
                controls.classList.remove('inspecting');
                return;
            }
            const base = fig.getBoundingClientRect();
            const rail = controls.getBoundingClientRect();
            const dock = hover && viewport.width >= 660 && rail.bottom <= innerHeight && rail.top >= 56;
            controls.classList.toggle('inspecting', dock);
            const top = dock
                ? rail.top - base.top + (rail.height - tip.offsetHeight) / 2
                : viewport.top > 60 + tip.offsetHeight
                  ? -tip.offsetHeight - 3
                  : rail.bottom - base.top + 4;
            tip.style.top = top + 'px';
            tip.style.left = viewport.left - base.left + (viewport.width - tip.offsetWidth) / 2 + 'px';
        }
        if (steps.length) {
            tip = node('div', 'motion-tip', fig);
            controls.after(tip);
            tip.hidden = true;
            tip.setAttribute('aria-hidden', 'true');
            slider = node('input', 'motion-slider', controls);
            slider.type = 'range';
            slider.min = 0;
            slider.step = 'any';
            slider.max = last;
            slider.setAttribute(
                'aria-label',
                'Inspect ' + (id === 13 ? 'RL' : 'OPD') + ' checkpoints in ' + motionLabel,
            );
            label = node('span', 'motion-step', controls);
            slider.addEventListener('input', () => show(nearest(steps, +slider.value), active));
            slider.addEventListener('blur', clear);
            slider.addEventListener('keydown', (e) => {
                if (e.key === 'Escape') return clear();
                const pos = steps.indexOf(selected);
                const next = {
                    Home: 0,
                    End: steps.length - 1,
                    ArrowRight: pos + 1,
                    ArrowUp: pos + 1,
                    ArrowLeft: pos - 1,
                    ArrowDown: pos - 1,
                }[e.key];
                if (next === undefined) return;
                e.preventDefault();
                show(steps[Math.max(0, Math.min(steps.length - 1, next))], active);
            });
            function inspect(e) {
                const rect = stage.getBoundingClientRect();
                const x = ((e.clientX - rect.left) * width) / rect.width;
                const y = ((e.clientY - rect.top) * height) / rect.height;
                const i = data.panels.findIndex(({ box: [l, t, r, b] }) => l <= x && x <= r && t <= y && y <= b);
                if (i < 0) return clear();
                prepare();
                const step = panels[i].stepAt(x);
                if (i !== active || selected !== step || tip.hidden) show(step, i, true);
            }
            stage.addEventListener('pointermove', (e) => {
                // Incidental pointer movement must not skip the entrance.
                if (played && !frame && e.pointerType === 'mouse' && (e.movementX || e.movementY)) inspect(e);
            });
            stage.addEventListener('pointerleave', (e) => {
                if (e.pointerType === 'mouse') {
                    clear();
                    if (elapsed === duration) read(last, 1);
                }
            });
            // Keep native swipe-to-pan and tap-to-zoom on touch devices.
            link.addEventListener('touchstart', clear, { passive: true });
            window.addEventListener('resize', clear, { passive: true });
        }
        if (id === 13) prepare();
        waitForReader();
        link.addEventListener('click', () => {
            played = true;
            finish();
        });
        function leave() {
            if (!played) return;
            const missed = frame && elapsed < duration * 0.45;
            if (missed) {
                played = false;
                waitForReader();
            } else finish();
        }
        function startWhenReady() {
            if (played || !img.complete || !img.naturalWidth || document.hidden) return;
            run();
        }
        watched.set(link, {
            startWhenReady,
            waitForReader,
            leave,
            clearHover: () => {
                if (document.activeElement !== slider) clear();
            },
        });
        img.addEventListener('load', schedule);
        observer?.observe(link);
    }

    // IntersectionObserver narrows the work to on-screen figures. A single
    // trailing timer also handles trackpads, anchor jumps, resize and tab return.
    // Use the smaller of plot and viewport height for short landscape screens.
    const watched = new Map(),
        visible = new Set();
    let settled;
    function schedule() {
        clearTimeout(settled);
        if (document.hidden || reduced.matches || !visible.size) return;
        settled = setTimeout(() => {
            if (document.hidden || reduced.matches || document.querySelector('dialog[open]')) return;
            const top = Math.max(0, document.querySelector('.topbar')?.getBoundingClientRect().bottom || 0);
            const available = innerHeight - top;
            const ready = [];
            for (const target of visible) {
                const r = target.getBoundingClientRect();
                const shown = Math.min(r.bottom, innerHeight) - Math.max(r.top, top);
                if (r.height > 0 && r.width > 0 && available > 0 && shown >= 0.65 * Math.min(available, r.height))
                    ready.push(watched.get(target));
            }
            for (const item of ready) item.startWhenReady();
        }, 280);
    }
    const observer =
        'IntersectionObserver' in window
            ? new IntersectionObserver(
                  (entries) => {
                      for (const entry of entries) {
                          const el = entry.target;
                          if (entry.isIntersecting && entry.intersectionRect.height > 0) visible.add(el);
                          else {
                              visible.delete(el);
                              watched.get(el).leave();
                          }
                      }
                      schedule();
                  },
                  { threshold: [0, 0.01, 0.65, 1] },
              )
            : null;
    function suspend() {
        clearTimeout(settled);
        for (const el of visible) watched.get(el).leave();
    }
    window.addEventListener(
        'scroll',
        () => {
            for (const el of visible) watched.get(el).clearHover();
            schedule();
        },
        { passive: true },
    );
    window.addEventListener('resize', schedule, { passive: true });
    window.addEventListener('pagehide', suspend);
    window.addEventListener('pageshow', schedule);
    window.addEventListener('beforeprint', suspend);
    document.addEventListener('visibilitychange', () => (document.hidden ? suspend() : schedule()));
    document.querySelector('#figure-lightbox')?.addEventListener('close', schedule);
    reduced.addEventListener('change', () => {
        if (reduced.matches) suspend();
        for (const item of watched.values()) item.waitForReader();
        schedule();
    });
    for (const [id, data] of Object.entries({ ...scenes, ...signsFigureData })) mount(Number(id), data);
})();
