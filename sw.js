/* Embervale offline cache: opens instantly from the phone, fetches updates in the background and switches to them by itself. */
const BUILD = '2.2';
const CACHE = 'embervale-' + BUILD;
const ASSETS = ['./', './index.html', './manifest.webmanifest', './icons/apple-touch-icon.png', './icons/icon-192.png', './icons/icon-512.png', './icons/icon-maskable-512.png', './icons/favicon-32.png'];
self.addEventListener('install', e => {
  // cache: 'reload' skips the browser's HTTP cache so a new version never installs old files
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(ASSETS.map(u => new Request(u, { cache: 'reload' })))).then(() => self.skipWaiting()));
});
self.addEventListener('activate', e => {
  e.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k)));
    await self.clients.claim();
    // Pages from 2.2 on answer and switch by themselves; older pages cannot, so reload them into this version.
    const wins = await self.clients.matchAll({ type: 'window' });
    await Promise.all(wins.map(w => new Promise(done => {
      const ch = new MessageChannel(); let answered = false;
      ch.port1.onmessage = () => { answered = true; done(); };
      try { w.postMessage({ t: 'embervale-build', build: BUILD }, [ch.port2]); } catch (err) { /* older page */ }
      setTimeout(() => { if (!answered && w.navigate) w.navigate(w.url).catch(() => { }); done(); }, 1200);
    })));
  })());
});
self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.method !== 'GET' || new URL(req.url).origin !== self.location.origin) return;
  if (req.mode === 'navigate') {
    // Opening the app: try the network first so every online launch is the newest version, but never wait more than 1.5 s
    e.respondWith(caches.open(CACHE).then(async cache => {
      const net = fetch(new Request(req.url, { cache: 'no-cache', credentials: 'same-origin' })).then(res => { if (res && res.ok && res.type === 'basic') cache.put('./index.html', res.clone()); return res; }).catch(() => null);
      const res = await Promise.race([net, new Promise(r => setTimeout(() => r(null), 1500))]);
      if (res && res.ok) return res;
      e.waitUntil(net);
      return (await cache.match('./index.html')) || (await cache.match(req, { ignoreSearch: true })) || (await net) || Response.error();
    }));
    return;
  }
  e.respondWith(caches.open(CACHE).then(async cache => {
    const hit = (await cache.match(req, { ignoreSearch: true })) || (req.mode === 'navigate' ? await cache.match('./index.html') : undefined);
    const fresh = fetch(req, { cache: 'no-cache' }).then(res => { if (res && res.ok && res.type === 'basic') cache.put(req, res.clone()); return res; }).catch(() => null);
    if (hit) { e.waitUntil(fresh); return hit; }
    const res = await fresh;
    return res || (req.mode === 'navigate' ? (await cache.match('./index.html')) : Response.error());
  }));
});
