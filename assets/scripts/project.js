/* Render inline LaTeX math with local KaTeX */
if (window.katex) {
    for (const el of document.querySelectorAll(".math")) {
        window.katex.render(el.textContent, el, {
            throwOnError: false,
            strict: "warn",
            output: "htmlAndMathml",
        });
    }
}

/* Light / dark theme switcher (persisted + synced with adaptive favicon & widgets) */
(() => {
    const STORAGE_KEY = "opd-theme";
    const root = document.documentElement;
    const switcher = document.querySelector("#theme-switch");
    const favicon = document.querySelector("#site-favicon");
    const themeColorMeta = document.querySelector("#theme-color-meta");
    const mediaQuery = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;

    function getStoredTheme() {
        try {
            const val = localStorage.getItem(STORAGE_KEY);
            return val === "dark" || val === "light" ? val : null;
        } catch (_) {
            return null;
        }
    }

    function toThemedFigureUrl(url, isDark) {
        if (!url || !/assets\/figures\/pfig[^"?#]+\.svg/i.test(url)) return url;
        const base = url.replace(/-dark\.svg(?=($|[?#]))/i, ".svg");
        return isDark ? base.replace(/\.svg(?=($|[?#]))/i, "-dark.svg") : base;
    }

    function syncFigureSources(theme) {
        const isDark = theme === "dark";
        for (const img of document.querySelectorAll(".fig img")) {
            const cur = img.getAttribute("src");
            const nextSrc = toThemedFigureUrl(cur, isDark);
            if (nextSrc && nextSrc !== cur) img.setAttribute("src", nextSrc);
        }
        for (const link of document.querySelectorAll(".fig a.figure-link")) {
            const cur = link.getAttribute("href");
            const nextHref = toThemedFigureUrl(cur, isDark);
            if (nextHref && nextHref !== cur) link.setAttribute("href", nextHref);
        }
        const lbImg = document.querySelector("#lightbox-img");
        if (lbImg && lbImg.getAttribute("src")) {
            const cur = lbImg.getAttribute("src");
            const nextSrc = toThemedFigureUrl(cur, isDark);
            if (nextSrc !== cur) lbImg.setAttribute("src", nextSrc);
        }
    }

    function applyTheme(theme, persist) {
        const next = theme === "dark" ? "dark" : "light";
        root.dataset.theme = next;
        if (favicon) {
            favicon.setAttribute("href", next === "dark" ? "assets/favicon-dark.svg" : "assets/favicon-light.svg");
        }
        if (themeColorMeta) {
            themeColorMeta.setAttribute("content", getComputedStyle(root).getPropertyValue("--bg").trim());
        }
        syncFigureSources(next);
        if (switcher) {
            for (const btn of switcher.querySelectorAll("[data-theme-set]")) {
                btn.setAttribute("aria-pressed", String(btn.dataset.themeSet === next));
            }
        }
        if (persist) {
            try { localStorage.setItem(STORAGE_KEY, next); } catch (_) {}
        }
        window.dispatchEvent(new CustomEvent("opd-theme-change", { detail: { theme: next } }));
    }

    window.addEventListener("beforeprint", () => syncFigureSources("light"));
    window.addEventListener("afterprint", () => syncFigureSources(root.dataset.theme));

    const initial = root.dataset.theme === "dark" ? "dark" : "light";
    applyTheme(initial, false);

    if (switcher) {
        switcher.addEventListener("click", (event) => {
            const btn = event.target.closest("[data-theme-set]");
            if (!btn) return;
            applyTheme(btn.dataset.themeSet, true);
        });
    }

    if (mediaQuery) {
        const onSystemChange = (event) => {
            if (!getStoredTheme()) applyTheme(event.matches ? "dark" : "light", false);
        };
        if (typeof mediaQuery.addEventListener === "function") {
            mediaQuery.addEventListener("change", onSystemChange);
        }
    }
})();

/* Reading progress, top bar state, and table-of-contents scrollspy */
(() => {
    const bar = document.querySelector("#progress-bar");
    const topbar = document.querySelector(".topbar");
    const backToTop = document.querySelector(".back-to-top");
    const earlyRLStory = document.querySelector("#early-rl .teacher-story");
    const toc = document.querySelector("#toc");
    const hero = document.querySelector(".hero");
    // Number article headings without changing the editable title text.
    const groups = new Map();
    for (const link of toc.querySelectorAll(":scope > ol > li > a")) {
        const section = document.getElementById(link.hash.slice(1));
        if (section.id === "conclusion") break;
        const number = String(groups.size + 1);
        const heading = section.querySelector("h2");
        heading.dataset.number = link.dataset.number = number;
        const headings = [...section.querySelectorAll(":scope > .col > h3[id]")];
        const list = document.createElement("ol");
        list.hidden = true;
        headings.forEach((h, i) => {
            const a = document.createElement("a");
            a.href = "#" + h.id;
            a.textContent = h.textContent;
            h.dataset.number = a.dataset.number = number + "." + (i + 1);
            list.appendChild(document.createElement("li")).append(a);
        });
        if (headings.length) link.after(list);
        groups.set(section.id, { link, list, headings });
    }
    const navLinks = [...document.querySelectorAll(".toc a, .topbar-links a")];
    const ids = [...new Set(navLinks.filter(a => !a.closest(".toc ol ol")).map((a) => a.getAttribute("href").slice(1)))];
    const sections = ids.map((id) => document.getElementById(id)).filter(Boolean)
        .sort((a, b) => (a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1));

    let ticking = false, activeSection, activeHeading;
    function update(activeEvent) {
        ticking = false;
        const y = window.scrollY;
        const max = document.documentElement.scrollHeight - window.innerHeight;
        const pastHero = hero && y > hero.offsetTop + hero.offsetHeight - 120;
        // Keep the video controls and chapter buttons accessible on narrow screens.
        const story = earlyRLStory?.getBoundingClientRect();
        const button = backToTop?.getBoundingClientRect();
        const overlapsStory = story && button && button.left < story.right &&
            button.top < story.bottom && button.bottom > story.top;

        let current = sections[0]?.id;
        const probe = window.innerHeight * 0.3;
        for (const s of sections) {
            if (s.getBoundingClientRect().top - probe <= 0) current = s.id;
        }
        if (max - y < 4) {
            // Several short closing sections can share the last screen.
            const target = sections.find(s => s.id === location.hash.slice(1));
            current = target && target.getBoundingClientRect().top >= 0
                ? target.id : sections[sections.length - 1]?.id;
        }
        if (bar) bar.style.width = `${max > 0 ? (y / max) * 100 : 0}%`;
        if (topbar) topbar.classList.toggle("is-scrolled", y > 24);
        toc?.classList.toggle("is-visible", pastHero);
        backToTop?.classList.toggle("is-visible", pastHero && !overlapsStory);
        const group = groups.get(current);
        const heading = group?.headings.filter(h => h.getBoundingClientRect().top <= probe).at(-1);
        if (activeSection === current && activeHeading === heading && activeEvent?.type !== "resize") return;
        activeHeading = heading;
        for (const [id, item] of groups) {
            item.list.hidden = id !== current;
            item.link.classList.toggle("is-parent", id === current && !!heading);
        }
        activeSection = current;
        for (const a of navLinks) {
            const target = heading && toc.contains(a) ? heading.id : current;
            const active = a.hash === "#" + target;
            if (active && !a.classList.contains("is-active") && a.parentElement.classList.contains("topbar-links")) {
                // Keep the current chapter visible in the horizontal navigation on small screens.
                const strip = a.parentElement;
                const left = a.getBoundingClientRect().left - strip.getBoundingClientRect().left;
                if (left < 0 || left + a.offsetWidth > strip.clientWidth - 24) {
                    strip.scrollLeft += left - (strip.clientWidth - a.offsetWidth) / 2;
                }
            }
            a.classList.toggle("is-active", active);
            if (active) a.setAttribute("aria-current", "location");
            else a.removeAttribute("aria-current");
        }
        const marker = toc.querySelector(".is-active");
        if (marker && toc.clientHeight) {
            const bottom = marker.offsetTop + marker.offsetHeight;
            if (marker.offsetTop < toc.scrollTop || bottom > toc.scrollTop + toc.clientHeight) {
                toc.scrollTop = marker.offsetTop - toc.clientHeight * 0.35;
            }
        }
    }
    window.addEventListener("scroll", () => {
        if (!ticking) { ticking = true; requestAnimationFrame(update); }
    }, { passive: true });
    window.addEventListener("resize", update);
    window.addEventListener("hashchange", update);
    update();
})();

/* Keep TeX source and figure numbers readable in the HTML. The editor uses
   the same renderer on paste and saves the source, never the KaTeX tree. */
// The inline editor stores a paragraph boundary as two breaks, keeping
// the original field ID (including video descriptions) and inline styles.
function paragraphBreak() {
    const gap = document.createElement("span");
    gap.className = "paragraph-break";
    gap.contentEditable = "false";
    gap.append(document.createElement("br"), document.createElement("br"));
    return gap;
}

function questionForRef(label) {
    const match = /^QA-(\d{2})$/.exec(label);
    return match && document.querySelectorAll("#qa .faq > details")[Number(match[1]) - 1];
}

function renderArticleText(root) {
    if (root.closest(".sec-lead, .faq-a")) {
        for (const br of root.querySelectorAll("br + br")) {
            if (br.closest(".paragraph-break") || br.previousSibling?.nodeName !== "BR") continue;
            br.previousSibling.remove();
            br.replaceWith(paragraphBreak());
        }
    }
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) {
        const text = walker.currentNode;
        if (!text.parentElement.closest("a, code, .math, pre, script, style")) nodes.push(text);
    }
    const token = /\\{1,2}\((.+?)\\{1,2}\)|(?<![\\$])\$(?![\s$])([^$\n]*?\S)\$(?!\$)|\bQA-\d{2}\b|\b(Figure|Table)(?:\s+|\\?~)(\d+)(?:(?:\s*\[([a-z](?:\s*(?:--?|–)\s*[a-z])?)\])|(\([a-z](?:(?:--?|–)[a-z])?\)|[a-z](?:(?:--?|–)[a-z])?\b)|\b)|\\?~|(?<=[a-zA-Z0-9])--(?=[a-zA-Z0-9])|\\[%&#_]/g;
    for (const text of nodes) {
        const parts = [];
        let start = 0;
        for (const match of text.data.matchAll(token)) {
            const [raw, parens, dollars, kind, number, bracketed, suffix] = match;
            let value;
            if (kind || raw.startsWith("QA-")) {
                const id = kind ? kind.toLowerCase() + "-" + number : questionForRef(raw)?.id;
                if (!document.getElementById(id)) continue;
                value = document.createElement("a");
                value.className = "result-ref";
                value.href = "#" + id;
                const panels = (bracketed || suffix || "").replace(/\s*(?:--?|–)\s*/, "–");
                value.textContent = kind ? kind + "\u00a0" + number + panels : raw;
            } else if (parens || dollars) {
                if (!window.katex) continue;
                value = document.createElement("span");
                value.className = "math";
                value.dataset.tex = raw;
                value.contentEditable = "false";
                try {
                    window.katex.render(parens || dollars, value, {strict: "ignore", trust: false});
                } catch {
                    // Leave unsupported commands readable and editable.
                    continue;
                }
            } else {
                value = raw.endsWith("~") ? "\u00a0" : raw === "--" ? "–" : raw.slice(1);
            }
            parts.push(text.data.slice(start, match.index), value);
            start = match.index + raw.length;
        }
        if (parts.length) text.replaceWith(...parts, text.data.slice(start));
    }
}

for (const el of document.querySelectorAll("main p, main figcaption")) renderArticleText(el);

(() => {
    // Make deep links work even when the corresponding Q&A starts collapsed.
    function revealResult() {
        const target = document.getElementById(location.hash.slice(1));
        const panel = target?.matches("#qa .faq > details") ? target : target?.closest(".fig")?.closest("details");
        if (!panel) return;
        panel.open = true;
        target.scrollIntoView();
    }
    // Reopen a manually collapsed question even if the fragment hasn't changed.
    document.addEventListener("click", event => {
        if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
        const link = event.target.closest('a[href^="#qa-"]');
        if (link && link.hash === location.hash) revealResult();
    });
    window.addEventListener("hashchange", revealResult);
    if (!document.documentElement.hasAttribute("data-restoring")) revealResult();
})();

/* Lightweight Figure Zoom Lightbox */
const lightbox = document.querySelector("#figure-lightbox");
if (lightbox && typeof lightbox.showModal === "function") {
    const lightboxImg = lightbox.querySelector("#lightbox-img");
    const lightboxCaption = lightbox.querySelector("#lightbox-caption");
    const lightboxClose = lightbox.querySelector("#lightbox-close");

    for (const link of document.querySelectorAll("a.figure-link")) {
        link.addEventListener("click", (event) => {
            if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
            const img = link.querySelector("img");
            if (!img) return;
            event.preventDefault();
            lightboxImg.src = link.getAttribute("href") || img.src;
            lightboxImg.alt = img.alt || "";
            lightboxImg.style.minWidth = img.getAttribute("width") + "px";
            const figcaption = link.closest("figure")?.querySelector("figcaption");
            lightboxCaption.innerHTML = figcaption ? figcaption.innerHTML : "";
            lightboxCaption.hidden = !figcaption;
            lightbox.showModal();
            const scroller = lightboxImg.parentElement;
            const fraction = link.scrollLeft / Math.max(1, link.scrollWidth - link.clientWidth);
            scroller.scrollLeft = fraction * (scroller.scrollWidth - scroller.clientWidth);
        });
    }

    if (lightboxClose) {
        lightboxClose.addEventListener("click", () => lightbox.close());
    }
    lightbox.addEventListener("click", (event) => {
        if (event.target === lightbox) lightbox.close();
    });
}

/* Copy BibTeX */
const citation = document.querySelector("#bibtex-content");
const copyStatus = document.querySelector("#copy-status");
const copyButton = document.querySelector("#copy-citation");
if (citation && copyStatus && copyButton) {
    function selectCitation() {
        const range = document.createRange();
        range.selectNodeContents(citation);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        copyStatus.textContent = "BibTeX selected. Use your system’s copy shortcut.";
    }

    copyButton.addEventListener("click", () => {
        if (!navigator.clipboard) {
            selectCitation();
            return;
        }
        navigator.clipboard.writeText(citation.textContent).then(() => {
            copyStatus.textContent = "Copied.";
        }, selectCitation);
    });
    const actions = document.querySelector("#citation-actions");
    if (actions) actions.hidden = false;
}
