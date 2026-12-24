const V = 'bowspring-v14-motion';
const FILES = ['./', 'index.html', 'css/style.css', 'manifest.webmanifest', 'js/app.js', 'js/math.js', 'js/gl.js', 'js/figure.js', 'js/rig.js', 'js/hand.js', 'assets/figure.bin', 'js/skeleton.js', 'js/poses.js', 'js/content.js', 'js/closeup.js', 'js/palm3d.js', 'js/transition.js', 'icons/icon-192.png', 'icons/icon-512.png', 'icons/apple-touch-icon.png'];
self.addEventListener('install', (e) => { e.waitUntil(caches.open(V).then((c) => c.addAll(FILES)).then(() => self.skipWaiting())); });
self.addEventListener('activate', (e) => { e.waitUntil(caches.keys().then((k) => Promise.all(k.filter((x) => x !== V).map((x) => caches.delete(x)))).then(() => self.clients.claim())); });
self.addEventListener('fetch', (e) => {
  if (e.request.method !== 'GET') return;
  e.respondWith(caches.match(e.request).then((r) => r || fetch(e.request).then((n) => { const cp = n.clone(); caches.open(V).then((c) => c.put(e.request, cp)); return n; }).catch(() => caches.match('index.html'))));
});
