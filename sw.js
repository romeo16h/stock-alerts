const C = "radar-v113";
const SHELL = ["./", "index.html", "manifest.json", "icon-192.png", "icon-512.png", "logo.svg", "apple-touch-icon.png", "fonts/saudi_riyal.woff2", "fonts/saudi_riyal_bold.woff2"];
self.addEventListener("install", e => { e.waitUntil(caches.open(C).then(c => c.addAll(SHELL))); self.skipWaiting(); });
self.addEventListener("activate", e => { e.waitUntil(caches.keys().then(k => Promise.all(k.filter(x => x !== C).map(x => caches.delete(x))))); self.clients.claim(); });
self.addEventListener("fetch", e => {
  const u = new URL(e.request.url);
  if (u.origin !== location.origin || e.request.method !== "GET") return;
  e.respondWith(fetch(e.request, { cache: "no-store" }).then(r => { if (r.ok) { const cp = r.clone(); caches.open(C).then(c => c.put(e.request, cp)); } return r; }).catch(() => caches.match(e.request)));
});
// إشعارات التطبيق
self.addEventListener("push", e => {
  let d = {};
  try { d = e.data ? e.data.json() : {}; } catch (_) { d = { title: "رادار الأسهم", body: e.data ? e.data.text() : "" }; }
  e.waitUntil(self.registration.showNotification(d.title || "رادار الأسهم", { body: d.body || "", icon: "icon-192.png", badge: "icon-192.png", dir: "rtl", lang: "ar" }));
});
self.addEventListener("notificationclick", e => {
  e.notification.close();
  e.waitUntil(clients.matchAll({ type: "window", includeUncontrolled: true }).then(ws => {
    const chat = (e.notification.body || "").startsWith("💬") || (e.notification.title || "").includes("💬");
    for (const w of ws) { if ("focus" in w) { if (chat && "navigate" in w) w.navigate("./?tab=rep").catch(() => {}); return w.focus(); } }
    return clients.openWindow(chat ? "./?tab=rep" : "./");
  }));
});
