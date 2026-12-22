import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const TARGET_NODES = new Set(["MossTardPromptEncode", "MossTardApplyConditioning", "CLIPTextEncode"]);
const TARGET_WIDGETS = new Set(["artists", "text"]);

let popupEl = null;
let activeItems = [];
let activeIdx = 0;
let activeCtx = null;
let debounceTimer = null;

function ensurePopup() {
  if (popupEl) return popupEl;
  const el = document.createElement("div");
  el.id = "mosstard-fuzzy-popup";
  Object.assign(el.style, {
    position: "fixed",
    zIndex: "99999",
    minWidth: "270px",
    maxWidth: "400px",
    maxHeight: "270px",
    overflowY: "auto",
    background: "#151822",
    border: "1px solid #3f4b70",
    borderRadius: "8px",
    boxShadow: "0 12px 30px rgba(0,0,0,0.6)",
    color: "#eaf0ff",
    fontFamily: "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
    fontSize: "12px",
    padding: "4px",
    display: "none",
  });
  document.body.appendChild(el);
  popupEl = el;
  return el;
}

function hidePopup() {
  if (popupEl) popupEl.style.display = "none";
  activeItems = [];
  activeCtx = null;
}

function formatChoice(name, triggerKind) {
  const s = String(name || "");
  const bare = s.toLowerCase().startsWith("by ") ? s.slice(3) : s;
  if (triggerKind === "at") return `@${bare}`;
  return s.toLowerCase().startsWith("by ") ? s : `by ${bare}`;
}

function renderPopup(rect) {
  const el = ensurePopup();
  if (!activeItems.length) {
    hidePopup();
    return;
  }
  const triggerKind = activeCtx ? activeCtx.kind : "by";
  el.innerHTML = "";
  activeItems.forEach((item, i) => {
    const row = document.createElement("div");
    Object.assign(row.style, {
      display: "flex",
      justifyContent: "space-between",
      alignItems: "center",
      padding: "5px 8px",
      borderRadius: "5px",
      cursor: "pointer",
      background: i === activeIdx ? "#2d3a64" : "transparent",
    });
    const left = document.createElement("span");
    left.textContent = formatChoice(item.name, triggerKind);
    left.style.fontWeight = i === activeIdx ? "700" : "500";

    const right = document.createElement("span");
    const pct = Math.round((item.score || 1) * 100);
    right.textContent = item.kind === "top" ? `(${item.count || 0}p)` : `${item.kind} ${pct}%`;
    right.style.opacity = "0.72";
    right.style.fontSize = "11px";

    row.appendChild(left);
    row.appendChild(right);
    row.onmousedown = (ev) => {
      ev.preventDefault();
      acceptSelection(i);
    };
    el.appendChild(row);
  });

  el.style.left = `${Math.max(8, Math.min(window.innerWidth - 380, rect.left))}px`;
  el.style.top = `${Math.min(window.innerHeight - 280, rect.bottom + 4)}px`;
  el.style.display = "block";
}

function acceptSelection(idx) {
  if (!activeCtx || !activeItems[idx]) return;
  const { textarea, startPos, endPos, kind } = activeCtx;
  const chosen = formatChoice(activeItems[idx].name, kind);
  const val = textarea.value;
  textarea.value = val.slice(0, startPos) + chosen + val.slice(endPos);
  const caret = startPos + chosen.length;
  textarea.setSelectionRange(caret, caret);
  textarea.dispatchEvent(new Event("input", { bubbles: true }));
  hidePopup();
}

function extractTriggerToken(textarea) {
  const pos = textarea.selectionStart ?? 0;
  const before = textarea.value.slice(0, pos);
  const mAt = before.match(/(?:^|[\s,(\n])(@[^,:)\n]*)$/);
  if (mAt) {
    const token = mAt[1];
    return { kind: "at", query: token.slice(1).trim(), startPos: pos - token.length, endPos: pos };
  }
  const mBy = before.match(/(?:^|[,(\n]\s*)(by\s+[^,:)\n]*)$/i);
  if (mBy) {
    const token = mBy[1];
    return { kind: "by", query: token.replace(/^by\s+/i, "").trim(), startPos: pos - token.length, endPos: pos };
  }
  return null;
}

function getSelectedFile(node) {
  const w = (node.widgets || []).find((x) => x.name === "external_table" || x.name === "unet_name");
  return w ? String(w.value || "") : "";
}

function bindTextarea(node, textarea) {
  if (!textarea || textarea.__mosstardBound) return;
  textarea.__mosstardBound = true;

  const trigger = () => {
    const tok = extractTriggerToken(textarea);
    if (!tok) {
      hidePopup();
      return;
    }
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(async () => {
      try {
        const file = encodeURIComponent(getSelectedFile(node));
        const q = encodeURIComponent(tok.query);
        const resp = await api.fetchApi(`/mosstard/search?file=${file}&q=${q}&limit=15`);
        const data = await resp.json();
        activeItems = data.items || [];
        activeIdx = 0;
        activeCtx = { textarea, startPos: tok.startPos, endPos: tok.endPos, kind: tok.kind };
        renderPopup(textarea.getBoundingClientRect());
      } catch {
        hidePopup();
      }
    }, 60);
  };

  textarea.addEventListener("input", trigger);
  textarea.addEventListener("click", trigger);
  textarea.addEventListener("blur", () => setTimeout(hidePopup, 140));
  textarea.addEventListener("keydown", (ev) => {
    if (!activeItems.length || !popupEl || popupEl.style.display === "none") return;
    if (ev.key === "ArrowDown") {
      ev.preventDefault();
      activeIdx = (activeIdx + 1) % activeItems.length;
      renderPopup(textarea.getBoundingClientRect());
    } else if (ev.key === "ArrowUp") {
      ev.preventDefault();
      activeIdx = (activeIdx - 1 + activeItems.length) % activeItems.length;
      renderPopup(textarea.getBoundingClientRect());
    } else if (ev.key === "Enter" || ev.key === "Tab") {
      ev.preventDefault();
      acceptSelection(activeIdx);
    } else if (ev.key === "Escape") {
      ev.preventDefault();
      hidePopup();
    }
  });
}

app.registerExtension({
  name: "ComfyUI.MossTard.FuzzyAutocomplete",
  async nodeCreated(node) {
    if (!TARGET_NODES.has(node.comfyClass)) return;
    setTimeout(() => {
      for (const w of node.widgets || []) {
        if (TARGET_WIDGETS.has(w.name) && w.inputEl) {
          bindTextarea(node, w.inputEl);
        }
      }
    }, 80);
  },
});
