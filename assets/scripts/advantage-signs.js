// Section 2.2. The same illustrative advantages are used in both probes.
(() => {
    const row = document.querySelector('.opd-probes');
    if (!row) return;
    const examples = [
        ['R1-Distill-7B', [-28, 42, 18, -34, 20, -10, 38, 25]],
        ['JustRL-1.5B', [32, 19, -36, -23, 44, 15, -28, 34]],
    ];
    for (const demo of row.querySelectorAll('.probe-demo')) {
        for (const [name, values] of examples) {
            const group = document.createElement('div');
            group.className = 'probe-teacher';
            group.textContent = name;
            const signs = document.createElement('div');
            signs.className = 'probe-signs';
            const bars = document.createElement('div');
            bars.className = 'probe-bars';
            for (const value of values) {
                const sign = document.createElement('span');
                sign.textContent = value > 0 ? '+' : '−';
                signs.append(sign);
                const bar = document.createElement('span');
                bar.style.setProperty('--original', Math.abs(value) + 'px');
                bars.append(bar);
            }
            group.append(signs, bars);
            demo.append(group);
        }
    }
})();

// Section 3. Both stages show the same ten illustrative token positions.
(() => {
    const values = [-12, 51, 21, -47, -9, 18, -32, 10, 25, 16];
    const cutoff = values.map(Math.abs).sort((a, b) => b - a)[1];
    for (const strip of document.querySelectorAll('.position-strip')) {
        for (const value of values) {
            const token = document.createElement('span');
            token.className = 'position-token';
            token.classList.toggle('selected', Math.abs(value) >= cutoff);
            token.style.setProperty('--original', Math.abs(value) + 'px');
            token.textContent = value > 0 ? '+' : '−';
            strip.append(token);
        }
    }
})();

// Each compact diagram plays once on entry and can be replayed independently.
document.querySelectorAll('.opd-probes').forEach(row => {
    const replay = row.querySelector('button');
    const reduced = matchMedia('(prefers-reduced-motion: reduce)');
    function play() {
        observer?.disconnect();
        row.classList.remove('ready', 'running');
        if (!reduced.matches) {
            void row.offsetWidth;
            row.classList.add('running');
        }
    }
    const observer = 'IntersectionObserver' in window ? new IntersectionObserver(entries => {
        if (entries.some(entry => entry.intersectionRatio >= 0.65)) play();
    }, { threshold: 0.65 }) : null;
    replay.hidden = reduced.matches;
    replay.addEventListener('click', () => {
        const bounds = row.getBoundingClientRect();
        const top = document.querySelector('.topbar')?.getBoundingClientRect().bottom || 0;
        if (bounds.top < top || bounds.bottom > innerHeight) {
            row.scrollIntoView({ block: 'center', behavior: 'instant' });
        }
        play();
    });
    reduced.addEventListener('change', () => {
        replay.hidden = reduced.matches;
        if (reduced.matches) row.classList.remove('ready', 'running');
    });
    if (!reduced.matches && observer) {
        row.classList.add('ready');
        observer.observe(row);
    }
});

// Each film has its own playback and chapter state.
document.querySelectorAll('.signs-story').forEach(story => {
    const film = story.querySelector('video');
    if (!film) return;
    const chapters = story.querySelector('.story-chapters');
    const buttons = [...chapters.querySelectorAll('button[data-start]')];
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
    const lightbox = document.getElementById('figure-lightbox');
    let visible = false;
    let started = false;
    let resume = false;
    let selected = -1;

    function highlight() {
        const index = buttons.findLastIndex(button => film.currentTime >= Number(button.dataset.start));
        if (index === selected) return;
        selected = index;
        buttons.forEach((button, i) => button.setAttribute('aria-current', String(i === index)));
    }

    function play() {
        started = true;
        resume = false;
        // A blocked autoplay can be retried from the play button.
        film.play().catch(() => {});
    }

    function syncPlayback() {
        if (document.fullscreenElement === film || film.webkitDisplayingFullscreen) return;
        if (!visible || document.hidden || lightbox?.open) {
            if (!film.paused && !film.ended) {
                resume = true;
                film.pause();
            }
        } else if (!reduced.matches && (!started || resume)) {
            play();
        }
    }

    film.addEventListener('play', () => {
        started = true;
        resume = false;
    });
    film.addEventListener('timeupdate', highlight);
    film.addEventListener('seeked', highlight);
    buttons.forEach(button => button.addEventListener('click', () => {
        const start = Number(button.dataset.start);
        // Skip the fade at the chapter boundary when jumping directly.
        film.currentTime = Number(button.dataset.seek ?? (start ? start + 0.32 : 0));
        highlight();
        play();
    }));
    chapters.hidden = false;
    highlight();

    if (!('IntersectionObserver' in window)) return;
    // Buffer just before the film enters view, without downloading both films at page load.
    if (!reduced.matches && !navigator.connection?.saveData) {
        const warmup = new IntersectionObserver(([entry]) => {
            if (!entry.isIntersecting) return;
            warmup.disconnect();
            if (!started && !reduced.matches) film.preload = 'auto';
        }, { rootMargin: '400px 0px' });
        warmup.observe(film);
    }
    const observer = new IntersectionObserver(([entry]) => {
        visible = entry.intersectionRatio >= (visible ? 0.16 : 0.68);
        syncPlayback();
    }, { threshold: [0, 0.16, 0.68, 1] });
    observer.observe(film);
    document.addEventListener('visibilitychange', syncPlayback);
    lightbox?.addEventListener('toggle', syncPlayback);
    reduced.addEventListener('change', () => {
        if (reduced.matches) {
            resume = false;
            film.pause();
        }
    });
});

// The opening canvas supplies the same controls and icons for every film.
// Leave native controls in the HTML as a fallback when scripts are unavailable.
(() => {
    const template = document.querySelector('#overview .story-controls').cloneNode(true);
    const format = t => Math.floor(t / 60) + ':' + String(Math.floor(t % 60)).padStart(2, '0');
    const rates = [0.5, 0.75, 1, 1.25, 1.5, 1.75, 2];

    function mount(story, index) {
        const film = story.querySelector('video');
        const chapters = story.querySelector('.story-chapters');
        const buttons = [...chapters.querySelectorAll('[data-start]')];
        const starts = buttons.map(b => Number(b.dataset.start));
        const row = film ? template.cloneNode(true) : story.querySelector('.story-controls');
        const seek = row.querySelector('input');
        const clock = row.querySelector('.story-clock');
        const toggle = row.querySelector('.story-play');
        const restart = row.querySelector('.story-restart');
        const track = document.createElement('div');
        track.className = 'story-track';
        const segments = buttons.map(() => track.appendChild(document.createElement('span')).appendChild(document.createElement('i')));
        track.append(seek);
        chapters.className = 'story-labels';
        chapters.before(track);
        story.append(row);
        story.classList.add('story-player');

        let duration;
        function layout() {
            duration = film ? film.duration : Number(seek.max);
            const ready = Number.isFinite(duration) && duration > starts.at(-1);
            seek.disabled = !ready;
            if (ready) seek.max = duration;
            const columns = starts.map((t,i) => {
                const length = ready ? (starts[i+1] ?? duration) - t : 1;
                return 'minmax(0, ' + length + 'fr)';
            }).join(' ');
            story.style.setProperty('--timeline', columns);
            if (!ready) clock.textContent = '0:00 / –:––';
        }
        // Keep the preview in the existing control row, clear of both the
        // animation and the article. Only an explicit click expands the list.
        const chapter = document.createElement('button');
        chapter.type = 'button';
        chapter.className = 'story-current';
        chapter.innerHTML = '<span></span>';
        const name = chapter.firstElementChild;
        const preview = document.createElement('div');
        preview.className = 'story-preview';
        preview.setAttribute('aria-hidden', 'true');
        preview.innerHTML = '<span></span><time></time>';
        preview.hidden = true;
        clock.after(chapter, preview);
        row.after(chapters);
        chapters.id = 'story-scenes-' + index;
        chapter.setAttribute('aria-controls', chapters.id);
        function expand(open) {
            chapters.hidden = !open;
            chapter.setAttribute('aria-expanded', open);
        }
        expand(false);
        chapter.onclick = () => {
            menu(false);
            expand(chapters.hidden);
        };
        buttons.forEach((button,i) => {
            button.dataset.time = format(starts[i]);
            button.addEventListener('click', () => {
                expand(false);
                chapter.focus({preventScroll:true});
            });
        });
        story.addEventListener('keydown', e => {
            if (e.key === 'Escape' && !chapters.hidden) {
                expand(false);
                chapter.focus({preventScroll:true});
            }
        });
        document.addEventListener('click', e => {
            if (!chapters.hidden && !chapter.contains(e.target) && !chapters.contains(e.target)) expand(false);
        });

        const sceneAt = t => starts.findLastIndex(start => start <= t);
        function showPreview(t) {
            if (seek.disabled || row.classList.contains('choosing')) return;
            const label = buttons[sceneAt(t)].textContent;
            if (preview.firstElementChild.textContent !== label) preview.firstElementChild.textContent = label;
            const stamp = format(t);
            if (preview.lastElementChild.textContent !== stamp) preview.lastElementChild.textContent = stamp;
            track.style.setProperty('--cursor', (100 * t / duration) + '%');
            preview.hidden = false;
            row.classList.add('previewing');
        }
        function hidePreview() {
            preview.hidden = true;
            row.classList.remove('previewing');
            track.style.removeProperty('--cursor');
        }
        function locate(e) {
            if (seek.disabled) return;
            const rect = seek.getBoundingClientRect();
            if (rect.width) showPreview(duration * Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)));
        }
        seek.addEventListener('pointerdown', locate);
        seek.addEventListener('pointermove', locate);
        seek.addEventListener('pointerenter', e => {
            if (e.pointerType === 'mouse') locate(e);
        });
        seek.addEventListener('input', () => showPreview(Number(seek.value)));
        for (const event of ['pointercancel','pointerleave','blur']) seek.addEventListener(event, hidePreview);
        seek.addEventListener('pointerup', e => {
            if (e.pointerType !== 'mouse') hidePreview();
        });
        seek.addEventListener('keydown', e => {
            if (e.key === 'Escape') hidePreview();
        });
        let active = -1;
        function current(time) {
            const index = sceneAt(time);
            if (index === active) return;
            active = index;
            name.textContent = buttons[index].textContent;
            chapter.setAttribute('aria-label', 'Chapters: ' + name.textContent);
        }
        current(0);
        layout();
        function paint(time) {
            current(time);
            if (seek.disabled) return;
            segments.forEach((segment,i) => {
                const length = (starts[i+1] ?? duration) - starts[i];
                const fill = Math.max(0, Math.min(1, (time - starts[i]) / length));
                const value = (100 * fill).toFixed(2) + '%';
                if (segment.style.width !== value) segment.style.width = value;
            });
            const stamp = format(time) + ' / ' + format(duration);
            if (stamp !== clock.textContent) clock.textContent = stamp;
            const value = name.textContent + ', ' + stamp;
            if (seek.getAttribute('aria-valuetext') !== value) seek.setAttribute('aria-valuetext', value);
        }
        if (film) {
            let frame;
            function progress() {
                if (!seek.disabled) seek.value = film.currentTime;
                paint(film.currentTime);
            }
            function tick() {
                progress();
                if (!film.paused && !film.ended) frame = requestAnimationFrame(tick);
            }
            function state() {
                cancelAnimationFrame(frame);
                const label = film.ended ? 'Replay animation' : film.paused ? 'Play animation' : 'Pause animation';
                toggle.classList.toggle('playing', !film.paused);
                toggle.setAttribute('aria-label', label);
                toggle.title = label;
                tick();
            }
            toggle.onclick = film.onclick = () => film.paused ? film.play().catch(() => {}) : film.pause();
            restart.onclick = () => { film.currentTime = 0; film.play().catch(() => {}); };
            seek.oninput = () => { film.currentTime = Number(seek.value); paint(film.currentTime); };
            for (const event of ['loadedmetadata', 'durationchange']) {
                film.addEventListener(event, () => { layout(); progress(); });
            }
            for (const event of ['play','pause','ended']) film.addEventListener(event, state);
            film.addEventListener('seeked', progress);
            state();
            film.controls = false;
            if (!film.readyState && film.preload === 'none' && !navigator.connection?.saveData) {
                film.preload = 'metadata';
            }
        } else {
            story.addEventListener('storytime', event => paint(event.detail));
            paint(Number(seek.value));
        }

        const picker = document.createElement('div');
        picker.className = 'story-rates';
        picker.innerHTML = '<div role="group" aria-label="Playback speed" hidden></div><button type="button" aria-label="Playback speed"></button>';
        const choices = picker.firstElementChild;
        const speed = picker.lastElementChild;
        let rate = 1;
        function menu(open) {
            if (open) { hidePreview(); expand(false); }
            choices.hidden = !open;
            row.classList.toggle('choosing', open);
            speed.setAttribute('aria-expanded', open);
            speed.setAttribute('aria-label', open ? 'Close speed options' : 'Playback speed: ' + rate + '×');
            speed.textContent = rate + '×';
            if (open) {
                const selected = choices.querySelector('[aria-pressed=true]');
                selected.focus({preventScroll:true});
                choices.scrollLeft = selected.offsetLeft - choices.offsetLeft - (choices.clientWidth - selected.offsetWidth) / 2;
            }
        }
        for (const r of rates) {
            const option = document.createElement('button');
            option.type = 'button';
            option.textContent = r + '×';
            option.setAttribute('aria-pressed', r === rate);
            option.onclick = () => {
                rate = r;
                if (film) film.defaultPlaybackRate = film.playbackRate = r;
                else story.dispatchEvent(new CustomEvent('storyrate', {detail:r}));
                for (const b of choices.children) b.setAttribute('aria-pressed', b === option);
                menu(false);
                speed.focus({preventScroll:true});
            };
            choices.append(option);
        }
        speed.onclick = () => menu(choices.hidden);
        picker.onkeydown = event => {
            if (event.key === 'Escape' && !choices.hidden) {
                event.preventDefault();
                menu(false);
                speed.focus({preventScroll:true});
            }
        };
        document.addEventListener('pointerdown', e => {
            if (!choices.hidden && !picker.contains(e.target)) menu(false);
        });
        picker.addEventListener('focusout', e => {
            if (e.relatedTarget && !picker.contains(e.relatedTarget)) menu(false);
        });
        row.append(picker);
        menu(false);

        const full = document.createElement('button');
        full.type = 'button';
        full.className = 'story-full';
        full.innerHTML = '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><path d="M3 8V3H8 M12 3H17V8 M17 12V17H12 M8 17H3V12"/></svg>';
        function fullscreenLabel() {
            full.title = document.fullscreenElement === story ? 'Exit fullscreen' : 'Enter fullscreen';
            full.setAttribute('aria-label', full.title);
        }
        full.onclick = async () => {
            try {
                if (document.fullscreenElement === story) await document.exitFullscreen();
                else if (story.requestFullscreen && document.fullscreenEnabled) await story.requestFullscreen();
                else film?.webkitEnterFullscreen?.();
            } catch { /* A browser may disallow fullscreen in an embedded preview. */ }
        };
        if (document.fullscreenEnabled || film?.webkitEnterFullscreen) {
            row.append(full);
            document.addEventListener('fullscreenchange', fullscreenLabel);
            fullscreenLabel();
        }
    }
    document.querySelectorAll('.teacher-story').forEach(mount);
})();

// Leave the completed diagram visible without JS and for reduced motion.
(() => {
    const demo = document.querySelector('.wait-demo');
    if (!demo || !('IntersectionObserver' in window)) return;
    const button = demo.querySelector('button');
    const reduced = matchMedia('(prefers-reduced-motion: reduce)');
    let timer;
    function finish() {
        clearTimeout(timer);
        demo.classList.remove('waiting', 'playing');
        button.hidden = reduced.matches;
    }
    function play() {
        if (reduced.matches) return;
        demo.classList.remove('waiting');
        demo.classList.add('playing');
        button.hidden = true;
        timer = setTimeout(finish, 3000);
    }
    const observer = new IntersectionObserver(([entry]) => {
        if (entry.intersectionRatio < 0.6) return;
        observer.disconnect();
        play();
    }, { threshold: 0.6 });
    if (!reduced.matches) demo.classList.add('waiting');
    observer.observe(demo);
    button.addEventListener('click', play);
    reduced.addEventListener('change', finish);
})();
