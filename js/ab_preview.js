// AB Wildcard: "Preview 10 prompts" rolls the prompt for the next seeds without queueing
// anything, and shows on top what the last run gave. Route: nodes.py.
// Only a button on the node: anything taller would make saved nodes grow over their neighbours.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { nextSeeds } from "./ab_syntax.js";

const NODE = "ABWildcardNode";
const COUNT = 10;

const style = document.createElement("style");
style.textContent = `
.ab-prev { position: fixed; z-index: 1100; width: min(480px, calc(100vw - 16px)); max-height: min(640px, calc(100vh - 16px));
  display: flex; flex-direction: column; font: 13px/1.4 system-ui, sans-serif; color: var(--input-text, #ddd);
  background: var(--comfy-menu-bg, #222); border: 1px solid var(--border-color, #444); border-radius: 10px;
  box-shadow: 0 8px 30px rgba(0,0,0,.45); }
.ab-prev header, .ab-prev footer { display: flex; align-items: center; gap: 8px; padding: 8px 12px; }
.ab-prev header b { flex: 1; }
.ab-prev .ab-dim { color: var(--descrip-text, #999); font-size: 12px; }
.ab-prev footer .ab-dim { flex: 1; }
.ab-prev ol { list-style: none; margin: 0; padding: 0; overflow-y: auto; border-block: 1px solid var(--border-color, #444); }
.ab-prev .ab-last { padding: 8px 12px; border-top: 1px solid var(--border-color, #444); max-height: 140px; overflow-y: auto; flex: none; }
.ab-prev li { padding: 8px 12px; border-bottom: 1px solid var(--border-color, #444); }
.ab-prev li:last-child { border-bottom: 0; }
.ab-prev li.ab-next { box-shadow: inset 3px 0 #4a9eff; }
.ab-prev .ab-row { display: flex; align-items: center; gap: 6px; }
.ab-prev .ab-row .ab-dim { flex: 1; font-variant-numeric: tabular-nums; }
.ab-prev p { margin: 4px 0 0; color: inherit; font-size: 13px; white-space: pre-wrap; overflow-wrap: anywhere; user-select: text; cursor: text; }
.ab-prev [hidden] { display: none; }
.ab-prev button { font: inherit; font-size: 12px; color: inherit; background: var(--comfy-input-bg, #333); cursor: pointer;
  border: 1px solid var(--border-color, #444); border-radius: 6px; padding: 2px 8px; }
.ab-prev button:hover { border-color: #4a9eff; }
.ab-prev button:focus-visible { outline: 2px solid #4a9eff; }`;
document.head.appendChild(style);

function h(tag, props, ...children) {
    const el = Object.assign(document.createElement(tag), props);
    el.append(...children);
    return el;
}

const widget = (node, name) => node?.widgets?.find((w) => w.name === name);
const isLinked = (node, name) => node.inputs?.find((i) => i.name === name)?.link != null;

// The seed widget that counts: the node's own, or the one of the node linked to it.
// widget is null when that can't be told (a node that calculates the seed).
function seedOf(node) {
    let owner = node, seed = widget(node, "seed");
    if (isLinked(node, "seed")) {
        const link = node.graph?.links?.get?.(node.inputs.find((i) => i.name === "seed").link)
            ?? node.graph?.links?.[node.inputs.find((i) => i.name === "seed").link];
        owner = node.graph?.getNodeById?.(link?.origin_id);
        seed = ["seed", "value"].map((n) => widget(owner, n)).find((w) => typeof w?.value === "number") ?? null;
    }
    return { widget: seed, control: widget(owner, "control_after_generate"), node: owner };
}

async function roll(text, seeds) {
    const r = await api.fetchApi("/ab_wildcard/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, seeds }),
    });
    if (!r.ok) throw new Error(`ComfyUI answered with an error (${r.status}). Its console shows more.`);
    return (await r.json()).results;
}

const rootGraph = () => app.rootGraph ?? app.graph;

// "5:12" is node 12 in the subgraph node 5
function nodeById(id) {
    return String(id).split(":").reduce((node, part, i) =>
        (i ? node?.subgraph : rootGraph())?.getNodeById?.(Number(part)), null);
}

let runs = 0; // in the order they arrive: a late answer never replaces a newer one
function showLast(node, text, run) {
    if (run < node.abLast?.run) return;
    node.abLast = { text, run };
    if (open?.node === node) open.showLast();
}

// The frontend calls onExecuted (below), but newer ones skip it for very short runs. The
// workflow id makes sure it is not a node with the same number in another tab.
api.addEventListener("executed", ({ detail }) => {
    if (!detail.output?.ab_text || !detail.workflow_id || detail.workflow_id !== rootGraph()?.id) return;
    const node = nodeById(detail.node);
    if (node?.type === NODE) showLast(node, detail.output.ab_text[0], ++runs);
});

// ComfyUI sends no result for a node it took from its cache, and the panel would go on showing
// the run before. Same text and seed, same prompt: so ask for it again.
async function showCached({ nodes, prompt_id }) {
    const run = ++runs;
    const mine = (nodes || []).map((id) => [id, nodeById(id)]).filter(([, n]) => n?.type === NODE);
    if (!mine.length) return;
    let prompt;
    for (let i = 0; i < 20 && !prompt; i++) { // in the history once the run is over
        await new Promise((r) => setTimeout(r, 500));
        try { prompt = (await (await api.fetchApi(`/history/${prompt_id}`)).json())[prompt_id]?.prompt; } catch { return; }
    }
    if (!prompt || prompt[3]?.extra_pnginfo?.workflow?.id !== rootGraph()?.id) return; // another tab's
    prompt = prompt[2];
    // An input is a value, or [node id, output] when linked: then a plain value node may hold it
    const value = (v, type) => {
        if (Array.isArray(v)) v = prompt[v[0]]?.inputs?.value;
        return typeof v === type ? v : undefined;
    };
    for (const [id, node] of mine) {
        const text = value(prompt[id]?.inputs?.text, "string"), seed = value(prompt[id]?.inputs?.seed, "number");
        const result = text === undefined || seed === undefined ? null : (await roll(text, [seed]).catch(() => [null]))[0];
        showLast(node, result ?? "Same result as an earlier run.", run);
    }
}
api.addEventListener("execution_cached", ({ detail }) => { showCached(detail); });

let open = null; // one panel at a time

class PreviewPanel {
    constructor(node) {
        this.node = node;
        this.list = h("ol");
        this.last = h("div", { className: "ab-last" });
        this.note = h("span", { className: "ab-dim" });
        this.count = h("span", { className: "ab-dim" });
        this.more = h("button", { textContent: `${COUNT} more`, onclick: () => this.addMore() });
        const close = h("button", { textContent: "Close", onclick: () => this.close() });
        this.el = h("div", { className: "ab-prev" },
            h("header", {}, h("b", { textContent: "Preview" }), this.count, close),
            this.last,
            this.list,
            h("footer", {}, this.note, this.more));
        this.el.setAttribute("role", "dialog");
        this.el.setAttribute("aria-label", "Prompt preview");
        document.body.appendChild(this.el);
        this.onKey = (e) => { if (e.key === "Escape" && !e.defaultPrevented) this.close(); };
        document.addEventListener("keydown", this.onKey);
        this.showLast();
        this.start();
        this.place();
        // Follows the text while you type, and the seed after a run. Polled: works in both
        // renderers and for changes made by scripts, undo or a loaded workflow.
        this.timer = setInterval(() => this.tick(), 300);
    }

    close() {
        clearInterval(this.timer);
        document.removeEventListener("keydown", this.onKey);
        this.el.remove();
        open = null;
    }

    text() { return String(widget(this.node, "text")?.value ?? ""); }

    start() {
        const { widget: seed, control } = seedOf(this.node);
        this.seeds = nextSeeds(Number(seed?.value) || 0, control?.value, COUNT);
        this.load();
    }

    addMore() {
        const { control } = seedOf(this.node);
        this.seeds.push(...nextSeeds(this.seeds.at(-1), control?.value, COUNT + 1).slice(1));
        this.load().then(() => { this.list.lastElementChild?.scrollIntoView({ block: "nearest" }); });
    }

    tick() {
        if (!this.node.graph || this.node.graph.getNodeById?.(this.node.id) !== this.node) return this.close();
        const text = this.text();
        if (text !== this.loaded && text === this.seen) this.load(); // typing paused
        this.seen = text;
        this.mark();
    }

    async load() {
        const text = this.loaded = this.text();
        if (isLinked(this.node, "text")) return this.message("The text comes from another node, so it is only known when the workflow runs.");
        if (!text.trim()) return this.message("Type a prompt to see what it gives.");
        const mine = this.request = (this.request || 0) + 1;
        let results;
        try {
            results = await roll(text, this.seeds);
        } catch (e) {
            if (mine === this.request) this.message(e.message);
            return;
        }
        if (mine !== this.request) return; // a newer one is on its way
        this.list.replaceChildren(...results.map((result, i) => this.row(this.seeds[i], result)));
        this.count.textContent = `${new Set(results).size} of ${results.length} different`;
        this.more.hidden = this.seeds.length >= 100; // PREVIEW_MAX in nodes.py
        this.mark();
    }

    message(text) {
        this.request = (this.request || 0) + 1;
        this.count.textContent = "";
        this.more.hidden = true;
        this.list.replaceChildren(h("li", { className: "ab-dim", textContent: text }));
    }

    showLast() {
        const text = this.node.abLast?.text;
        this.last.hidden = text === undefined;
        this.last.replaceChildren(
            h("div", { className: "ab-row" }, h("span", { className: "ab-dim", textContent: "Last run" }), this.copyButton(text)),
            h("p", { textContent: text || "(empty)" }));
    }

    copyButton(result) {
        const copy = h("button", { textContent: "Copy", onclick: async () => {
            try { await navigator.clipboard.writeText(result); copy.textContent = "Copied"; }
            catch { copy.textContent = "Not allowed"; } // needs https or localhost
            setTimeout(() => (copy.textContent = "Copy"), 1200);
        } });
        return copy;
    }

    row(seed, result) {
        const use = h("button", { textContent: "Use seed", title: "The next run gives this prompt", onclick: () => this.use(seed) });
        const li = h("li", {}, h("div", { className: "ab-row" }, h("span", { className: "ab-dim" }), use, this.copyButton(result)),
            h("p", { textContent: result || "(empty)" }));
        li.dataset.seed = seed;
        return li;
    }

    use(value) {
        const { widget: seed, control, node } = seedOf(this.node);
        if (!seed) return;
        seed.value = value;
        seed.callback?.(value, app.canvas, node);
        // "Control before generate" would change it again before the run
        if (this.before() && control) { control.value = "fixed"; control.callback?.("fixed", app.canvas, node); }
        app.canvas?.setDirty?.(true, true);
        this.mark();
    }

    before() { return app.ui?.settings?.getSettingValue?.("Comfy.WidgetControlMode") === "before"; }

    mark() {
        const { widget: seed, control } = seedOf(this.node);
        const known = seed && (!this.before() || !control || control.value === "fixed");
        for (const li of this.list.querySelectorAll("li[data-seed]")) {
            const next = known && Number(li.dataset.seed) === Number(seed.value);
            li.classList.toggle("ab-next", next);
            li.querySelector(".ab-dim").textContent = `Seed ${li.dataset.seed}` + (next ? " · next run" : "");
            li.querySelector("button").hidden = !seed;
        }
        this.note.textContent = !seed ? "The seed comes from another node, these are examples."
            : control?.value === "fixed" ? "The seed is fixed: every run gives the same prompt."
            : "Updates while you type.";
    }

    // Beside the node, on the side with more room
    place() {
        const { scale, offset } = app.canvas.ds;
        const canvas = app.canvas.canvas.getBoundingClientRect();
        const left = canvas.left + (this.node.pos[0] + offset[0]) * scale;
        const right = left + this.node.size[0] * scale;
        const top = canvas.top + (this.node.pos[1] + offset[1]) * scale;
        const w = this.el.offsetWidth, gap = 12;
        const x = innerWidth - right >= w + gap || innerWidth - right >= left ? right + gap : left - w - gap;
        this.el.style.left = Math.max(8, Math.min(x, innerWidth - w - 8)) + "px";
        const y = Math.max(8, Math.min(top, innerHeight - 360));
        this.el.style.top = y + "px";
        this.el.style.maxHeight = Math.min(640, innerHeight - y - 8) + "px";
    }
}

app.registerExtension({
    name: "a-und-b.ABWildcard.preview",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated?.apply(this, arguments);
            const node = this;

            const button = node.addWidget("button", `Preview ${COUNT} prompts`, null, () => {
                const mine = open?.node === node;
                open?.close();
                if (!mine) open = new PreviewPanel(node);
            });
            button.label = `Preview ${COUNT} prompts`;
            button.serialize = false;
            button.abLast = true; // umi_wildcards.js moves it to the end if this file was loaded first
            return r;
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (output) {
            const r = onExecuted?.apply(this, arguments);
            if (output?.ab_text) showLast(this, output.ab_text[0], ++runs);
            return r;
        };
    },
});
