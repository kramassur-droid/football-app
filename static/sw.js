const CACHE = 'footy-v8';
const SHELL = ['/', '/manifest.json', '/static/icon.svg'];

self.addEventListener('install', e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL)));
  self.skipWaiting();
});

self.addEventListener('activate', e => {
  e.waitUntil(caches.keys().then(ks =>
    Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k)))
  ));
  self.clients.claim();
});

self.addEventListener('fetch', e => {
  const url = new URL(e.request.url);
  // Only handle same-origin http(s) GET requests. Ignore extension-injected
  // requests (chrome-extension://), POSTs, etc. — the Cache API rejects them.
  if (e.request.method !== 'GET'
      || (url.protocol !== 'http:' && url.protocol !== 'https:')
      || url.origin !== self.location.origin) {
    return;
  }
  // Network first for API calls; cache first for app shell
  if (url.pathname.startsWith('/api/')) {
    e.respondWith(fetch(e.request).catch(() => new Response(
      JSON.stringify({ error: 'offline' }), { headers: { 'Content-Type': 'application/json' } }
    )));
    return;
  }
  e.respondWith(
    caches.match(e.request).then(hit => hit || fetch(e.request).then(resp => {
      if (resp.ok) {
        const copy = resp.clone();
        caches.open(CACHE).then(c => c.put(e.request, copy));
      }
      return resp;
    }))
  );
});
