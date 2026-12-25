import { app } from "../../scripts/app.js";
import { insert, installHighlighter } from "./ab_highlight.js";
import { completionContext, completionEdit, insertionText, variableNames, loraInsertNames, MODIFIERS } from "./ab_syntax.js";

// =============================================================================
// PART 1: AUTOCOMPLETE LOGIC (Enhanced with Fuzzy Search)
// =============================================================================

class AutoCompletePopup {
    constructor() {
        this.element = document.createElement("div");
        Object.assign(this.element.style, {
            position: "fixed",
            display: "none",
            backgroundColor: "#1e1e1e",
            border: "1px solid #61afef", 
            zIndex: "9999",
            maxHeight: "250px",
            overflowY: "auto",
            color: "#e0e0e0",
            fontFamily: "'Consolas', 'Monaco', monospace",
            fontSize: "13px",
            borderRadius: "4px",
            boxShadow: "0 10px 25px rgba(0,0,0,0.8)",
            minWidth: "250px",
            maxWidth: "min(520px, 95vw)"
        });
        document.body.appendChild(this.element);
        
        this.visible = false;
        this.items = [];
        this.selectedIndex = 0;
        this.onSelectCallback = null;

        // Mouse interaction is delegated on the stable container element so it
        // survives the per-render rebuild of the item <div>s.
        //  - mousedown.preventDefault keeps the textarea focused (no blur to body)
        //  - click performs the selection based on the item's data-ac-index
        this.element.addEventListener("mousedown", (e) => e.preventDefault());
        this.element.addEventListener("click", (e) => {
            const item = e.target.closest("[data-ac-index]");
            if (!item) return;
            this.selectedIndex = parseInt(item.dataset.acIndex, 10);
            this.triggerSelection();
        });
    }

    // anchor: screen rectangle of the token being typed. The list opens below it, or above
    // when there is more room, and stays inside the window.
    show(anchor, options, onSelect) {
        this.items = options;
        this.onSelectCallback = onSelect;
        this.selectedIndex = 0; 
        this.visible = true;

        this.element.style.display = "block";
        this.render();

        const gap = 4, below = innerHeight - anchor.bottom - gap, above = anchor.top - gap;
        const up = below < Math.min(this.element.scrollHeight, 250) && above > below;
        this.element.style.maxHeight = Math.min(250, Math.max(80, (up ? above : below) - gap)) + "px";
        const { offsetWidth: w, offsetHeight: h } = this.element;
        this.element.style.left = Math.max(gap, Math.min(anchor.left, innerWidth - w - gap)) + "px";
        this.element.style.top = Math.max(gap, up ? anchor.top - gap - h : anchor.bottom + gap) + "px";
    }

    hide() {
        this.element.style.display = "none";
        this.visible = false;
        this.items = [];
    }

    render() {
        // Build the DOM structure ONCE. Hover only updates the highlight (see
        // highlight()); never rebuild on mouseover, or the item being clicked
        // gets destroyed mid-interaction and the click/focus is lost.
        this.element.innerHTML = "";

        // Header
        const header = document.createElement("div");
        Object.assign(header.style, {
            padding: "4px 8px", fontSize: "11px", color: "#888",
            borderBottom: "1px solid #333", backgroundColor: "#252525"
        });
        header.innerText = this.items.length > 50
            ? `Showing 50 of ${this.items.length} matches...`
            : `${this.items.length} Suggestions`;
        this.element.appendChild(header);

        // List Items (Limit to 50 for performance)
        this.items.slice(0, 50).forEach((opt, index) => {
            const div = document.createElement("div");
            div.innerText = opt;
            div.dataset.acIndex = index;
            Object.assign(div.style, {
                cursor: "pointer", padding: "6px 10px",
                borderBottom: "1px solid #2a2a2a", transition: "background 0.05s"
            });
            // Only a mouse that moves selects: the list may open right under a resting one.
            div.onmousemove = (e) => {
                if (!(e.movementX || e.movementY) || this.selectedIndex === index) return;
                this.selectedIndex = index;
                this.highlight();   // update styling only, no DOM rebuild
            };
            this.element.appendChild(div);
        });

        this.highlight();
    }

    // Update selection styling + auto-scroll on the existing item <div>s.
    highlight() {
        this.element.querySelectorAll("[data-ac-index]").forEach((div) => {
            const index = parseInt(div.dataset.acIndex, 10);
            if (index === this.selectedIndex) {
                div.style.backgroundColor = "#2d4f6c";
                div.style.color = "#fff";
                div.style.borderLeft = "3px solid #61afef";
            } else {
                div.style.backgroundColor = "transparent";
                div.style.color = "#e0e0e0";
                div.style.borderLeft = "3px solid transparent";
            }
        });

        const activeEl = this.element.querySelector(`[data-ac-index="${this.selectedIndex}"]`);
        if (activeEl) {
            if (activeEl.offsetTop < this.element.scrollTop) {
                this.element.scrollTop = activeEl.offsetTop;
            } else if (activeEl.offsetTop + activeEl.offsetHeight > this.element.scrollTop + this.element.offsetHeight) {
                this.element.scrollTop = activeEl.offsetTop + activeEl.offsetHeight - this.element.offsetHeight;
            }
        }
    }

    navigate(direction) {
        if (!this.visible) return;
        const max = Math.min(this.items.length, 50) - 1;
        if (direction === 1) {
            this.selectedIndex = this.selectedIndex >= max ? 0 : this.selectedIndex + 1;
        } else {
            this.selectedIndex = this.selectedIndex <= 0 ? max : this.selectedIndex - 1;
        }
        this.highlight();
    }

    // false: accepting would change nothing (the name is already typed out)
    triggerSelection() {
        const item = this.visible && this.items[this.selectedIndex];
        this.hide();
        return !!item && this.onSelectCallback(item) !== false;
    }
}

// =============================================================================
// PART 2: THE PROFESSIONAL USER GUIDE UI
// =============================================================================

const HELP_STYLES = `
    .umi-help-modal {
        position: fixed; top: 0; left: 0; width: 100vw; height: 100vh;
        background: rgba(0,0,0,0.85); z-index: 10000;
        display: flex; justify-content: center; align-items: center;
        backdrop-filter: blur(8px); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    .umi-help-content {
        background: #181818; width: 1000px; max-width: 95%; height: 90%;
        border-radius: 12px; box-shadow: 0 0 60px rgba(0,0,0,0.9);
        border: 1px solid #333; display: flex; flex-direction: column; overflow: hidden;
    }
    .umi-help-header {
        background: #202020; padding: 20px 40px; border-bottom: 1px solid #333;
        display: flex; justify-content: space-between; align-items: center; flex-shrink: 0;
    }
    .umi-help-header h2 { margin: 0; color: #fff; font-size: 24px; font-weight: 600; letter-spacing: 0.5px; }
    .umi-help-header .version { font-size: 12px; color: #666; font-weight: normal; margin-left: 10px; background: #111; padding: 2px 6px; border-radius: 4px; }
    .umi-help-close {
        background: #333; color: #ccc; border: 1px solid #444; padding: 8px 20px;
        border-radius: 6px; cursor: pointer; font-weight: 600; transition: 0.2s;
    }
    .umi-help-close:hover { background: #cc4444; color: white; border-color: #cc4444; }
    .umi-help-body {
        padding: 40px; overflow-y: auto; color: #ccc; line-height: 1.7;
        scrollbar-width: thin; scrollbar-color: #444 #181818;
    }
    
    /* Layout */
    .umi-section { margin-bottom: 50px; }
    .umi-grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 30px; margin-bottom: 20px; }
    
    /* Typography */
    h3 { color: #61afef; border-bottom: 1px solid #333; padding-bottom: 10px; margin-top: 0; font-size: 20px; font-weight: 600; display: flex; align-items: center; }
    h4 { color: #e5c07b; margin-bottom: 8px; margin-top: 20px; font-size: 15px; font-weight: 600; }
    p { margin-top: 0; font-size: 14px; color: #abb2bf; }
    
    /* Components */
    .umi-code {
        background: #282c34; padding: 2px 6px; border-radius: 4px; 
        font-family: "Consolas", "Monaco", monospace; color: #98c379; border: 1px solid #3e4451; font-size: 0.9em;
    }
    .umi-block {
        background: #282c34; padding: 15px; border-radius: 6px; 
        font-family: "Consolas", "Monaco", monospace; color: #abb2bf; border-left: 4px solid #61afef;
        margin: 10px 0; white-space: pre-wrap; font-size: 12px; overflow-x: auto;
    }
    .umi-table { width: 100%; border-collapse: collapse; font-size: 13px; margin-bottom: 15px; border: 1px solid #333; }
    .umi-table th { text-align: left; background: #252525; border-bottom: 1px solid #444; padding: 10px; color: #fff; }
    .umi-table td { border-bottom: 1px solid #333; padding: 10px; color: #bbb; background: #1e1e1e; }
    .umi-table tr:last-child td { border-bottom: none; }
    
    /* Callouts */
    .callout { padding: 15px; border-radius: 6px; margin-top: 20px; font-size: 13px; border-left: 4px solid; }
    .callout-info { background: #1c242c; border-color: #61afef; color: #d1d9e6; }
    .callout-warn { background: #2c2222; border-color: #e06c75; color: #e6d1d1; }
    .callout-success { background: #1e2620; border-color: #98c379; color: #d1e6d6; }
    
    /* Wiring Diagram Style */
    .step-list { margin: 0; padding: 0; list-style: none; counter-reset: step; }
    .step-list li { position: relative; padding-left: 30px; margin-bottom: 10px; font-size: 14px; }
    .step-list li::before { 
        counter-increment: step; content: counter(step); 
        position: absolute; left: 0; top: 0; width: 20px; height: 20px; 
        background: #333; color: #fff; border-radius: 50%; 
        text-align: center; line-height: 20px; font-size: 11px; font-weight: bold;
    }

    /* Details/Summary */
    details { background: #21252b; border-radius: 6px; padding: 10px; margin-bottom: 10px; border: 1px solid #333; transition: 0.2s; }
    details[open] { background: #282c34; border-color: #444; }
    summary { cursor: pointer; font-weight: 600; color: #e0e0e0; outline: none; list-style: none; display: flex; justify-content: space-between; align-items: center; }
    summary::after { content: "+"; color: #61afef; font-weight: bold; font-size: 16px; }
    details[open] summary::after { content: "−"; }
    details[open] summary { margin-bottom: 15px; border-bottom: 1px solid #3e4451; padding-bottom: 10px; }
`;

const HELP_HTML = `
    <div class="umi-section">
        <h3>Setup & Wiring (Lightweight)</h3>
        <p>Powerful wildcard text processor for ComfyUI prompts.</p>
        
        <div class="umi-grid-2">
            <div class="callout callout-success" style="margin-top: 0;">
                <h4 style="margin-top:0">Wiring</h4>
                <ul class="step-list">
                    <li>This node outputs processed <strong>String (Text)</strong> for your prompts.</li>
                    <li>Connect <strong>Text Output</strong> &#10142; <strong>CLIP Text Encode</strong>.</li>
                    <li>Use with any ComfyUI workflow that accepts text input.</li>
                    <li><strong>Preview 10 prompts</strong> shows what the next runs give, without generating.</li>
                </ul>
            </div>
            
            <div class="callout callout-info" style="margin-top: 0;">
                <h4 style="margin-top:0">Wildcards & Logic</h4>
                <ul class="step-list">
                    <li>Use <strong>Wildcards</strong> to randomize prompts.</li>
                    <li>Use <strong>Logic Gates</strong> to conditionally change text.</li>
                    <li><strong>Hot-Swap:</strong> Click <strong>"Refresh Wildcards"</strong> to reload files without restarting.</li>
                </ul>
            </div>
        </div>
        
         <div class="callout callout-warn">
            <strong>Note on Batch Size:</strong><br>
            Use the <strong>"Queue Batch"</strong> setting in the ComfyUI Extra Options menu to generate variations. Do not use the widget batch size on the Latent node.
        </div>
    </div>

    <div class="umi-section">
        <h3>Syntax Cheat Sheet</h3>
        <div class="umi-grid-2">
            <div>
                <h4 style="margin-top:0">Dynamic Prompts</h4>
                <table class="umi-table">
                    <tr><td><span class="umi-code">{a|b}</span></td><td>Random choice.</td></tr>
                    <tr><td><span class="umi-code">{5::a|3::b|c}</span></td><td><strong>Weighted:</strong> a=5, b=3, c=1 probability.</td></tr>
                    <tr><td><span class="umi-code">{2$$a|b|c}</span></td><td>Pick 2 unique; weights work here too: <code>{2$$3::a|b|c}</code>.</td></tr>
                    <tr><td><span class="umi-code">{2$$ and $$a|b}</span></td><td>Pick 2, join with " and ".</td></tr>
                    <tr><td><span class="umi-code">{a|{b|c}}</span></td><td><strong>Nesting:</strong> Unlimited depth.</td></tr>
                    <tr><td><span class="umi-code">__*__</span></td><td><strong>Wildcard:</strong> Pick from ANY file.</td></tr>
                    <tr><td><span class="umi-code">&lt;[Tag]&gt;</span></td><td><strong>Tag Aggregation:</strong> Pick from any entry with this tag.</td></tr>
                    <tr><td><span class="umi-code">&lt;lora:name:0.8&gt;</span></td><td><strong>LoRA:</strong> passes through; <strong>AB LoRA Loader</strong> loads it and removes the tag.</td></tr>
                </table>
            </div>
            <div>
                <h4 style="margin-top:0">Tools & Logic</h4>
                <table class="umi-table">
                    <tr><td><span class="umi-code">$var={...}</span></td><td>Define variable (own line); <code>$var</code> uses it, <code>$var.upper</code> <code>.lower</code> <code>.title</code> <code>.clean</code> change it.</td></tr>
                    <tr><td><span class="umi-code">[if K : A | B]</span></td><td>A if the word K is in the prompt, else B. Also <code>$var=x</code>, <code>$var!=x</code>, AND, OR, NOT.</td></tr>
                    <tr><td><span class="umi-code">{~a|b|c}</span></td><td><strong>Step:</strong> one option after the other (seed on <em>increment</em>).</td></tr>
                    <tr><td><span class="umi-code">{@a|b} {@x|y}</span></td><td><strong>Grid:</strong> every combination once.</td></tr>
                    <tr><td><span class="umi-code">{!a|b|c}</span></td><td><strong>Deck:</strong> shuffled, each option once before any repeats.</td></tr>
                    <tr><td><span class="umi-code">__~file__</span></td><td>The same for the lines of a file (<code>~ @ !</code>).</td></tr>
                    <tr><td><span class="umi-code">[gen spin: text]</span></td><td>A part an LLM rewrites: <strong>AB LLM Prep / Apply</strong>.</td></tr>
                    <tr><td><span class="umi-code">[shuffle: a, b]</span></td><td>Randomize order.</td></tr>
                    <tr><td><span class="umi-code">[clean: a, , b]</span></td><td>Fix bad formatting.</td></tr>
                </table>
            </div>
        </div>
    </div>
    
    <div class="umi-section">
        <h3>Creating Wildcards</h3>
        <p>You can create your own lists in the <code>wildcards/</code> folder.</p>
        
        <div class="umi-grid-2">
            <div>
                <h4>1. Simple Text Lists (.txt)</h4>
                <p>Create a file named <code>colors.txt</code>:</p>
                <div class="umi-block">Red
Blue
Green</div>
                <p><strong>Usage:</strong></p>
                <div class="umi-block">A __colors__ dress.</div>
            </div>
            
            <div>
                <h4>2. Umi YAML Format (Tag Aggregation)</h4>
                <div class="umi-block">Silk:
  Prompts: ["white hair archer"]
  Tags: [Demihuman]</div>
                <p style="font-size:12px">Usage: <code>&lt;[Demihuman]&gt;</code> (picks any entry tagged 'Demihuman') or <code>__Silk__</code> (this card by name).</p>
            </div>
        </div>
    </div>
`;

function showHelpModal() {
    if (!document.getElementById("umi-help-style")) {
        const style = document.createElement("style");
        style.id = "umi-help-style";
        style.innerHTML = HELP_STYLES;
        document.head.appendChild(style);
    }

    const modal = document.createElement("div");
    modal.className = "umi-help-modal";
    modal.onclick = (e) => { if(e.target === modal) modal.remove(); };

    modal.innerHTML = `
        <div class="umi-help-content">
            <div class="umi-help-header">
                <div>
                    <h2>AB Wildcard Reference Manual</h2>
                </div>
                <button class="umi-help-close" onclick="this.closest('.umi-help-modal').remove()">CLOSE</button>
            </div>
            <div class="umi-help-body">
                ${HELP_HTML}
            </div>
        </div>
    `;
    document.body.appendChild(modal);
}

// =============================================================================
// PART 3: REGISTRATION & FILTERING
// =============================================================================

// Helper: Custom fuzzy search function for client-side filtering
function getFuzzyMatches(query, allItems) {
    if (!query || query.trim() === "") {
        return [...allItems].sort();
    }
    
    const lowerQuery = query.toLowerCase();
    
    const scored = allItems.map(item => {
        const lowerItem = item.toLowerCase();
        
        if (lowerItem === lowerQuery) return { item, score: 100 };
        if (lowerItem.startsWith(lowerQuery)) return { item, score: 75 };
        if (lowerItem.includes(lowerQuery)) return { item, score: 50 };
        
        let qIdx = 0;
        let fuzzyScore = 0;
        for (let i = 0; i < lowerItem.length; i++) {
            if (lowerItem[i] === lowerQuery[qIdx]) {
                qIdx++;
                fuzzyScore += (100 - i); 
            }
            if (qIdx === lowerQuery.length) break;
        }
        
        if (qIdx === lowerQuery.length) {
            return { item, score: 10 + (fuzzyScore / 100) };
        }
        
        return { item, score: 0 };
    });

    return scored
        .filter(s => s.score > 0)
        .sort((a, b) => b.score - a.score)
        .map(s => s.item);
}

app.registerExtension({
    name: "a-und-b.ABWildcard.System",
    async setup() {
        this.wildcards = [];
        this.tags = [];
        this.loras = [];        // relative file paths in the loras folder
        this.loraNames = [];    // what autocomplete inserts for them

        // Define a function we can call later to refresh the lists
        this.fetchWildcards = async () => {
             try {
                const resp = await fetch("/ab_wildcard/wildcards");
                if (resp.ok) {
                    const data = await resp.json();
                    
                    if (Array.isArray(data)) {
                        this.wildcards = data;
                        this.tags = [];
                    } else {
                        this.wildcards = data.wildcards || [];
                        this.tags = data.tags || [];
                        this.globals = data.globals || [];
                        this.loras = data.loras || [];
                        this.loraNames = [...new Set(loraInsertNames(this.loras))];
                    }
                } else {
                    this.wildcards = [];
                    this.tags = [];
                }
            } catch (e) {
                console.error("[ABWildcard] Failed to load wildcards:", e);
                this.wildcards = [];
                this.tags = [];
            }
            if (this.highlighter) this.highlighter.repaintAll();
        };

        // Initial fetch
        await this.fetchWildcards();
        this.popup = new AutoCompletePopup();

        // ============================================================
        // AUTOCOMPLETE — document-level delegation.
        // Works in BOTH renderers: we never bind to a specific widget element.
        // In Nodes 2.0 (Vue) the user types into a Vue-rendered <textarea> while
        // widget.element is an orphan, so binding per-element cannot work.
        // Instead we listen on document and resolve the active textarea back to
        // an ABWildcardNode at event time.
        // ============================================================
        const ext = this;

        const resolveTextarea = (target) => {
            if (!(target instanceof HTMLTextAreaElement)) return null;
            // Nodes 2.0 (Vue): textarea lives inside a node carrying data-node-id
            const nodeEl = target.closest("[data-node-id]");
            if (nodeEl) {
                // Look up in the graph on screen: inside an open subgraph the DOM
                // node ids belong to that subgraph, not to the root app.graph (#24).
                const graph = app.canvas?.graph ?? app.graph;
                const node = graph?.getNodeById?.(nodeEl.getAttribute("data-node-id"));
                if (node && node.type === "ABWildcardNode") return target;
            }
            // Legacy renderer: widget.element is tagged at node creation
            if (target.dataset && target.dataset.abWildcard === "1") return target;
            return null;
        };

        // Syntax highlighting + diagnostics overlay (js/ab_highlight.js)
        this.highlighter = installHighlighter({
            resolveTextarea,
            getKnown: () => ({ wildcards: ext.wildcards, tags: ext.tags, globals: ext.globals, loras: ext.loras }),
            search: async (q) => (await (await fetch("/ab_wildcard/search?q=" + encodeURIComponent(q))).json()).results,
        });

        // Typing ">" right before the ">" of a <lora:…> tag steps over it, so after
        // autocomplete selected the strength you type "0.7>" and go on.
        document.addEventListener("keydown", (e) => {
            if (e.key !== ">" || e.ctrlKey || e.metaKey || e.altKey) return;
            const ta = resolveTextarea(e.target);
            if (!ta || ta.selectionStart !== ta.selectionEnd) return;
            const pos = ta.selectionStart;
            if (ta.value[pos] !== ">" || !/<(?:lora|lyco):[^<>\n]*$/i.test(ta.value.slice(0, pos))) return;
            e.preventDefault();
            ta.setSelectionRange(pos + 1, pos + 1);
        }, true);

        // Navigation while the popup is open (capture phase to pre-empt defaults).
        // Only plain keys: Ctrl/Cmd+Enter queues the workflow, Shift+Enter is a new line.
        document.addEventListener("keydown", (e) => {
            if (!ext.popup.visible || e.isComposing || !resolveTextarea(e.target)) return;
            const modified = e.ctrlKey || e.metaKey || e.altKey || e.shiftKey;
            if (e.key === "Escape") {
                ext.popup.hide();
                e.preventDefault(); e.stopImmediatePropagation(); // closes only the popup
            } else if (e.key === "Enter" || e.key === "Tab") {
                if (modified) ext.popup.hide();
                // Name already complete: Enter is a new line, as if there were no popup.
                else if (ext.popup.triggerSelection() || e.key === "Tab") { e.preventDefault(); e.stopPropagation(); }
            } else if (!modified && (e.key === "ArrowDown" || e.key === "ArrowUp")) {
                e.preventDefault();
                ext.popup.navigate(e.key === "ArrowDown" ? 1 : -1);
            }
        }, true);

        const suggest = (ta) => {
            const cursor = ta.selectionStart;
            const text = ta.value;
            const ctx = cursor === ta.selectionEnd && completionContext(text.slice(0, cursor), text.slice(cursor));
            if (!ctx) { ext.popup.hide(); return; }

            const source = ctx.kind === "tag" ? (ext.tags || [])
                : ctx.kind === "lora" ? (ext.loraNames || [])
                : ctx.kind === "variable" ? variableNames(text, ext.globals)
                : ctx.kind === "modifier" ? MODIFIERS
                : (ext.wildcards || []);
            const options = getFuzzyMatches(ctx.query, source);
            if (!options.length) { ext.popup.hide(); return; }

            ext.popup.show(this.highlighter.charRect(ta, ctx.start), options, (selected) => {
                const edit = completionEdit(ctx, selected);
                if (text.slice(ctx.start, ctx.end) === edit.text && cursor === ctx.start + edit.to) return false;
                accepting = true;
                try { insert(ta, ctx.start, ctx.end, edit.text); } finally { accepting = false; }
                ta.setSelectionRange(ctx.start + edit.from, ctx.start + edit.to);
            });
        };
        let accepting = false; // the insert fires "input" too

        // Typing -> show / filter the popup. Only real typing: the dropdowns and other
        // scripts send a plain Event, not an InputEvent.
        document.addEventListener("input", (e) => {
            if (accepting || !(e instanceof InputEvent)) return;
            const ta = resolveTextarea(e.target);
            if (ta && document.activeElement === ta) suggest(ta);
        }, true);

        // The cursor moved: follow it, or close.
        document.addEventListener("keyup", (e) => {
            if (!ext.popup.visible || !["ArrowLeft", "ArrowRight", "Home", "End", "PageUp", "PageDown"].includes(e.key)) return;
            const ta = resolveTextarea(e.target);
            if (ta) suggest(ta);
        }, true);
        document.addEventListener("focusin", (e) => {
            const ta = resolveTextarea(e.target);
            if (ta) ta.__abUsed = true; // its cursor position means something now (dropdowns)
        });
        document.addEventListener("focusout", (e) => {
            // The classic canvas blurs the field on any press outside it, a click on the popup included.
            if (resolveTextarea(e.target) && !ext.popup.element.matches(":hover")) ext.popup.hide();
        });
        // Scrolling or zooming moves the text away from under the popup.
        document.addEventListener("wheel", (e) => {
            if (ext.popup.visible && !ext.popup.element.contains(e.target)) ext.popup.hide();
        }, { capture: true, passive: true });
        window.addEventListener("resize", () => ext.popup.hide());

        // Close on outside click
        document.addEventListener("mousedown", (e) => {
            if (!ext.popup.element.contains(e.target)) ext.popup.hide();
        }, true);
    },

    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name !== "ABWildcardNode") return;

        // 1. Add Help Menu
        const getExtraMenuOptions = nodeType.prototype.getExtraMenuOptions;
        nodeType.prototype.getExtraMenuOptions = function(_, options) {
            if (getExtraMenuOptions) getExtraMenuOptions.apply(this, arguments);
            options.push(null);
            options.push({
                content: "Open AB Wildcard Guide",
                callback: () => { showHelpModal(); }
            });
        }

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            if (onNodeCreated) onNodeCreated.apply(this, arguments);
            const self = this;

            // ============================================================
            // NEW: REFRESH BUTTON WIDGET (WITH TOAST)
            // ============================================================
            const refreshBtn = this.addWidget("button", "Refresh Wildcards", null, () => {
                const btn = self.widgets.find(w => w.name.includes("Refresh"));
                
                // Visual feedback: Loading on Button (as fallback).
                // Set both name and label: legacy LiteGraph reads `name`,
                // Nodes 2.0 (Vue) prefers `label` when present.
                if(btn) {
                    btn.name = "Refreshing...";
                    btn.label = "Refreshing...";
                    app.canvas.setDirty(true);
                }
                
                fetch("/ab_wildcard/refresh", { method: "POST" })
                    .then(r => r.json())
                    .then(data => {
                        // Re-fetch the autocomplete list in JS, then refresh pickers
                        const ext = app.extensions.find(e => e.name === "a-und-b.ABWildcard.System");
                        if(ext && ext.fetchWildcards) ext.fetchWildcards().then(() => refreshPickers());
                        
                        // Use Modern Toast if available
                        if (app.extensionManager && app.extensionManager.toast) {
                            app.extensionManager.toast.add({
                                severity: "success",
                                summary: "Wildcards Refreshed",
                                detail: `Found ${data.count} wildcards.`,
                                life: 3000
                            });
                        }

                        // Reset button
                        if(btn) {
                            btn.name = "Refresh Wildcards";
                            btn.label = "Refresh Wildcards";
                            app.canvas.setDirty(true);
                        }
                    })
                    .catch(e => {
                        console.error("[ABWildcard] Refresh failed", e);
                         if (app.extensionManager && app.extensionManager.toast) {
                            app.extensionManager.toast.add({
                                severity: "error",
                                summary: "Refresh Failed",
                                detail: e.toString(),
                                life: 5000
                            });
                        }
                        if(btn) {
                            btn.name = "Error";
                            btn.label = "Error";
                            app.canvas.setDirty(true);
                        }
                    });
            });
            if (refreshBtn) refreshBtn.label = "Refresh Wildcards";

            // ============================================================
            // DROPDOWN PICKERS — click-to-insert alternative to autocomplete.
            // Non-serialized combos (Wildcards, Tags, LoRAs). Selecting an entry
            // inserts the matching token at the cursor, the way autocomplete does
            // (works in both the legacy and Nodes 2.0 renderers).
            // ============================================================
            const ext = app.extensions.find(e => e.name === "a-und-b.ABWildcard.System");
            const WC_PH = "insert…";
            const TAG_PH = "insert…";

            // Find the live, visible <textarea> for THIS node in either renderer.
            const liveTextarea = () => {
                const tw = self.widgets?.find(w => w.name === "text");
                if (tw && tw.element && document.contains(tw.element)) return tw.element; // legacy
                const nodeEl = document.querySelector(`[data-node-id="${self.id}"]`);     // Nodes 2.0
                return nodeEl?.querySelector("textarea") || null;
            };

            // At the cursor, or at the end of a field nobody clicked into yet.
            // Deferred: the classic menu picks on keydown, and an Enter that finds the field
            // focused would add a line break behind the token.
            const insertToken = (token) => setTimeout(() => {
                const ta = liveTextarea();
                if (!ta) return;
                const at = ta.__abUsed ? ta.selectionEnd : ta.value.length;
                insert(ta, at, at, insertionText(ta.value.slice(0, at), ta.value.slice(at), token));
            });

            const wcWidget = self.addWidget("combo", "Wildcards", WC_PH, (v) => {
                if (v && v !== WC_PH) insertToken(`__${v}__`);
                wcWidget.value = WC_PH;          // reset so the same entry can be re-picked
                app.canvas?.setDirty?.(true, true);
            }, { values: [WC_PH] });
            wcWidget.serialize = false;

            const tagWidget = self.addWidget("combo", "Tags", TAG_PH, (v) => {
                if (v && v !== TAG_PH) insertToken(`<[${v}]>`);
                tagWidget.value = TAG_PH;
                app.canvas?.setDirty?.(true, true);
            }, { values: [TAG_PH] });
            tagWidget.serialize = false;

            const LORA_PH = "insert…";
            const loraWidget = self.addWidget("combo", "LoRAs", LORA_PH, (v) => {
                if (v && v !== LORA_PH) insertToken(`<lora:${v}:1>`);
                loraWidget.value = LORA_PH;
                app.canvas?.setDirty?.(true, true);
            }, { values: [LORA_PH] });
            loraWidget.serialize = false;

            // ComfyUI loads the js files in no fixed order: the preview button stays the last one.
            const last = self.widgets.findIndex(w => w.abLast);
            if (last >= 0) self.widgets.push(...self.widgets.splice(last, 1));

            // Populate / refresh the picker lists from the extension's fetched data.
            const refreshPickers = () => {
                wcWidget.options.values = [WC_PH, ...((ext && ext.wildcards) || [])];
                tagWidget.options.values = [TAG_PH, ...((ext && ext.tags) || [])];
                loraWidget.options.values = [LORA_PH, ...((ext && ext.loraNames) || []).slice().sort((a, b) => a.localeCompare(b))];
            };
            refreshPickers();
            // Catch the case where the initial fetch finishes after node creation.
            setTimeout(refreshPickers, 500);

            // ============================================================
            // Tag the legacy <textarea> so the document-level autocomplete
            // (registered once in setup()) recognizes it. In Nodes 2.0 the user
            // types into a Vue-rendered textarea instead, which the delegation
            // resolves via [data-node-id]; tagging the orphan legacy element
            // there is harmless.
            // ============================================================
            const tagLegacyTextarea = (tries = 0) => {
                const tw = self.widgets?.find(w => w.name === "text");
                const el = tw && (tw.element || tw.inputEl);
                if (el) { el.dataset.abWildcard = "1"; return; }
                if (tries < 120) requestAnimationFrame(() => tagLegacyTextarea(tries + 1));
            };
            tagLegacyTextarea();
        };
    }
});
