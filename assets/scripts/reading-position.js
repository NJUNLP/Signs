// Capture the current tab on both manual refresh and local preview reload.
(() => {
    'use strict';
    const key = 'opd-reading:' + location.pathname;
    const all = selector => Array.from(document.querySelectorAll(selector));
    const byId = id => document.getElementById(id);
    const groups = '.seg[id] button[aria-pressed="true"]';
    const panelKey = el => el.id || el.className;

    // Keep a nearby figure or section in place when an edit above changes its offset.
    function position() {
        const blocks = all('main :is(section,figure,table,.widget,details)[id]')
            .filter(el => !el.parentElement.closest('details:not([open])'));
        const visible = blocks.map(el => ({id: el.id, rect: el.getBoundingClientRect()}))
            .filter(b => b.rect.height && b.rect.bottom > 64 && b.rect.top < innerHeight);
        visible.sort((a, b) => Math.abs(a.rect.top - 90) - Math.abs(b.rect.top - 90));
        return {y: scrollY, id: visible[0]?.id, top: visible[0]?.rect.top};
    }

    function align(pos) {
        const anchor = pos.id && byId(pos.id);
        const top = anchor?.getClientRects().length
            ? scrollY + anchor.getBoundingClientRect().top - pos.top : pos.y;
        window.scrollTo({top, behavior: 'instant'});
    }

    function remember() {
        const enlarged = document.querySelector('dialog[open] #lightbox-img');
        const figure = enlarged && all('figure[id] .figure-link')
            .find(link => link.href === enlarged.src)?.closest('figure');
        const view = {
            url: location.href,
            pos: position(),
            panels: all('details[open]').map(panelKey),
            selected: all(groups).map(el => [el.parentElement.id, el.dataset.mode ?? el.dataset.preset]),
            ranges: all('input[type=range][id]').map(el => [el.id, el.value]),
            pan: all('figure[id] .figure-link').filter(el => el.scrollLeft)
                .map(el => [el.closest('figure').id, el.scrollLeft]),
            enlarged: figure?.id
        };
        try { sessionStorage.setItem(key, JSON.stringify(view)); } catch { /* native scroll restoration */ }
    }

    window.addEventListener('pagehide', remember);

    let view;
    try {
        view = JSON.parse(sessionStorage.getItem(key));
        sessionStorage.removeItem(key);
    } catch { return; }
    if (!view?.pos || !Array.isArray(view.panels) || view.url !== location.href) return;
    if (performance.getEntriesByType('navigation')[0]?.type !== 'reload') return;

    // A fragment may still point to a chapter the reader has scrolled past.
    // Show the restored position once the widgets and fonts have settled.
    const root = document.documentElement;
    root.dataset.restoring = '';
    function reveal() {
        delete root.dataset.restoring;
    }
    const fallback = setTimeout(reveal, 1500);

    document.addEventListener('DOMContentLoaded', async () => {
        if (!root.hasAttribute('data-restoring')) return;
        for (const el of all('details')) el.open = view.panels.includes(panelKey(el));
        for (const [id, value] of view.selected) {
            const group = byId(id);
            const btn = group && Array.from(group.querySelectorAll('button[data-mode],button[data-preset]'))
                .find(el => (el.dataset.mode ?? el.dataset.preset) === value);
            if (btn && btn.getAttribute('aria-pressed') !== 'true') btn.click();
        }
        for (const [id, value] of view.ranges) {
            const el = byId(id);
            if (el?.type !== 'range') continue;
            el.value = value;
            el.dispatchEvent(new Event('input'));
        }
        align(view.pos);
        const loaded = new Promise(done => window.addEventListener('load', done, {once: true}));
        await Promise.all([loaded, document.fonts.ready]);
        requestAnimationFrame(() => {
            // If the fallback already revealed the page, leave the reader in control.
            if (!root.hasAttribute('data-restoring')) return;
            align(view.pos);
            clearTimeout(fallback);
            reveal();
            for (const [id, x] of view.pan) byId(id)?.querySelector('.figure-link')?.scrollTo(x, 0);
            if (view.enlarged) byId(view.enlarged)?.querySelector('.figure-link')?.click();
        });
    }, {once: true});
})();
