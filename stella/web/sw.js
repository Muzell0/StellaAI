// Stella's service worker: keeps a copy of her page shell so the installed app opens instantly, and shows
// the page (marked offline) when her PC can't be reached. It never touches anything live: /api/ and the
// /events stream always go straight to her, uncached, and so does anything with a query (like ?key=).
//
// Network first, with a short wait: her page is on your own PC, so the fresh copy normally wins and an
// update shows up on the next open. Browsers only run service workers on https or on this PC
// (127.0.0.1 / localhost); over plain http on Tailscale this file is simply never used.
"use strict";
const CACHE = "stella-shell-v1";
const SHELL = ["/", "/markdown.js", "/manifest.webmanifest", "/icons/stella-192.png", "/icons/stella-512.png",
               "/icons/apple-touch-icon.png"];
const NEVER = ["/api/", "/events"];
const WAIT_MS = 1500;

self.addEventListener("install", e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL)).catch(() => {}).then(() => self.skipWaiting()));
});

self.addEventListener("activate", e => {
  e.waitUntil(caches.keys()
    .then(keys => Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});

function shellPath(request) {
  if (request.method !== "GET") return null;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin || url.search) return null;
  if (NEVER.some(p => url.pathname === p || url.pathname.startsWith(p))) return null;
  const path = url.pathname === "/index.html" ? "/" : url.pathname;
  return SHELL.includes(path) ? path : null;
}

self.addEventListener("fetch", e => {
  const path = shellPath(e.request);
  if (!path) return;                       // not ours: the browser handles it as if there were no worker
  e.respondWith((async () => {
    const cache = await caches.open(CACHE);
    const fresh = fetch(e.request).then(r => {
      if (r.ok && r.type === "basic") cache.put(path, r.clone());
      return r;
    });
    const timeout = new Promise(resolve => setTimeout(resolve, WAIT_MS));
    try {
      const first = await Promise.race([fresh, timeout]);
      if (first) return first;
    } catch (err) { /* offline: fall back to the copy */ }
    const kept = await cache.match(path);
    return kept || fresh;
  })());
});
