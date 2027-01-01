/* Stella's safe markdown: turns her replies into tidy HTML for her page.

   Safety first: every bit of her text is HTML-escaped BEFORE any markup is added, and the only tags
   that ever come out are the fixed ones written below. Links only work for http:// and https://
   addresses, open in a new tab, and carry rel="noopener noreferrer". No external anything.

   What it understands: **bold**, *italics*, ~~strikethrough~~, `inline code`, fenced code blocks
   (with a Copy button), # headings, - and 1. lists (nested by indent), > quotes, [links](https://...),
   bare https:// links, and her voice sounds ([laugh], [sigh]...). Anything else stays plain text. */
(function (root) {
  "use strict";

  const ESC = {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"};
  function escapeHtml(s) { return String(s).replace(/[&<>"']/g, c => ESC[c]); }
  const SOUNDS = {laugh: "laughs", chuckle: "chuckles", sigh: "sighs", gasp: "gasps"};
  const HOLE = "\u0000";               // placeholder marker: removed from her text before anything else

  function safeUrl(raw) {
    // raw is her text as she wrote it (not escaped yet). Only plain web addresses, nothing sneaky.
    const url = String(raw).trim();
    if (!/^https?:\/\/[^\s<>"'`]+$/i.test(url)) return null;
    if (/[\u0000-\u001f\u007f]/.test(url)) return null;
    return url;
  }
  function link(url, label) {
    return `<a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">${label}</a>`;
  }

  // ---------------------------------------------------------------- inline
  function inline(text) {
    const held = [];
    const hold = html => { held.push(html); return HOLE + (held.length - 1) + HOLE; };
    let s = String(text);
    // `code` first: nothing inside it is markup
    s = s.replace(/(`+)([^`]|[^`][\s\S]*?[^`])\1(?!`)/g, (_, tick, code) => hold(`<code>${escapeHtml(code)}</code>`));
    // [label](https://...) links; anything that isn't http(s) stays as the plain text it was
    s = s.replace(/\[([^\[\]\n]{1,300})\]\(\s*([^()\s]{1,2000})\s*\)/g, (whole, label, url) => {
      const ok = safeUrl(url);
      return ok ? hold(link(ok, inlineMarks(escapeHtml(label)))) : whole;
    });
    // bare addresses
    s = s.replace(/\bhttps?:\/\/[^\s<>"'`]+/gi, m => {
      const trail = (m.match(/[.,;:!?)\]]+$/) || [""])[0];
      const url = safeUrl(m.slice(0, m.length - trail.length));
      return url ? hold(link(url, escapeHtml(url))) + trail : m;
    });
    s = inlineMarks(escapeHtml(s));
    return s.replace(new RegExp(HOLE + "(\\d+)" + HOLE, "g"), (_, i) => held[Number(i)]);
  }
  function inlineMarks(s) {          // s is already escaped
    return s
      .replace(/\*\*(?=\S)([\s\S]*?\S)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^\w])__(?=\S)([\s\S]*?\S)__(?!\w)/g, "$1<strong>$2</strong>")
      .replace(/(^|[^\w*])\*(?=[^\s*])([^*\n]*?[^\s*])\*(?!\*)/g, "$1<em>$2</em>")
      .replace(/(^|[^\w])_(?=[^\s_])([^_\n]*?[^\s_])_(?!\w)/g, "$1<em>$2</em>")
      .replace(/~~(?=\S)([\s\S]*?\S)~~/g, "<del>$1</del>")
      .replace(/\[(laugh|chuckle|sigh|gasp)s?\]/gi, (_, t) => `<em class="snd">${SOUNDS[t.toLowerCase()]}</em>`);
  }

  // ---------------------------------------------------------------- blocks
  function renderMarkdown(text) {
    const lines = String(text == null ? "" : text).replace(/\u0000/g, "").replace(/\r\n?/g, "\n").split("\n");
    const out = [];
    let para = [];
    const flushPara = () => { if (para.length) { out.push(`<p>${para.map(inline).join("<br>")}</p>`); para = []; } };
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      const fence = line.match(/^\s{0,3}(`{3,}|~{3,})\s*([\w+#.-]{0,30})\s*$/);
      if (fence) {                                           // ``` code block (may still be streaming in)
        flushPara();
        const code = [];
        i++;
        while (i < lines.length && !new RegExp("^\\s{0,3}" + fence[1][0] + "{" + fence[1].length + ",}\\s*$").test(lines[i]))
          code.push(lines[i++]);
        i++;                                                 // the closing fence
        const lang = fence[2] ? `<span>${escapeHtml(fence[2])}</span>` : "<span>code</span>";
        out.push(`<div class="code"><div class="codebar">${lang}<button type="button" class="copy" data-copy="code">Copy</button></div>` +
                 `<pre><code>${escapeHtml(code.join("\n"))}</code></pre></div>`);
        continue;
      }
      if (!line.trim()) { flushPara(); i++; continue; }
      const head = line.match(/^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$/);
      if (head) { flushPara(); out.push(`<p class="mdh mdh${Math.min(3, head[1].length)}">${inline(head[2])}</p>`); i++; continue; }
      if (/^\s{0,3}>/.test(line)) {
        flushPara();
        const quote = [];
        while (i < lines.length && /^\s{0,3}>/.test(lines[i])) quote.push(lines[i++].replace(/^\s{0,3}>\s?/, ""));
        out.push(`<blockquote>${renderMarkdown(quote.join("\n"))}</blockquote>`);
        continue;
      }
      if (/^\s{0,3}([-*_])(\s*\1){2,}\s*$/.test(line)) { flushPara(); out.push("<hr>"); i++; continue; }
      if (LIST.test(line)) { flushPara(); i = list(lines, i, out); continue; }
      para.push(line.trim());
      i++;
    }
    flushPara();
    return out.join("");
  }

  const LIST = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
  function list(lines, i, out) {
    // A run of list items. Deeper indents open a nested list; a plain line right after an item continues it.
    const stack = [];                                        // [{indent, tag}]
    const close = () => { const top = stack.pop(); out.push(`</li></${top.tag}>`); };
    while (i < lines.length) {
      const m = lines[i].match(LIST);
      if (!m) {
        if (lines[i].trim() && /^\s{2,}\S/.test(lines[i]) && stack.length) { out.push("<br>" + inline(lines[i].trim())); i++; continue; }
        break;
      }
      const indent = m[1].replace(/\t/g, "    ").length, tag = /\d/.test(m[2]) ? "ol" : "ul";
      while (stack.length && indent < stack[stack.length - 1].indent) close();
      const top = stack[stack.length - 1];
      if (!top || indent > top.indent + 1) {
        const start = tag === "ol" && parseInt(m[2], 10) > 1 ? ` start="${parseInt(m[2], 10)}"` : "";
        out.push(`<${tag}${start}><li>`);
        stack.push({indent, tag});
      } else if (top.tag !== tag && indent === top.indent) {
        close();
        out.push(`<${tag}><li>`);
        stack.push({indent, tag});
      } else {
        out.push("</li><li>");
      }
      out.push(inline(m[3]));
      i++;
    }
    while (stack.length) close();
    return i;
  }

  const api = {renderMarkdown, escapeHtml, safeUrl};
  root.StellaMarkdown = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
