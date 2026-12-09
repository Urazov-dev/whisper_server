// Sends YouTube cookies of this Chrome profile to the Whisper server on this PC.
// Layer: adapter (separate client program: Chrome cookies API -> POST /v1/cookies).
// Main: sync (reads youtube.com cookies, sends them), badge (shows the result on the extension icon).
// Easy to break: SERVER must point at this PC; the cookie fields must match what /v1/cookies expects.
const SERVER = "http://127.0.0.1:9000/v1/cookies";

function badge(text, color, title) {
  chrome.action.setBadgeText({ text });
  chrome.action.setBadgeBackgroundColor({ color });
  chrome.action.setTitle({ title: "Whisper: " + title });
}

async function sync() {
  try {
    const all = await chrome.cookies.getAll({ domain: "youtube.com" });
    const cookies = all.map(c => ({
      domain: c.domain, name: c.name, value: c.value, path: c.path, secure: c.secure,
      expires: c.expirationDate || 0,
    }));
    const r = await fetch(SERVER, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cookies }),
    });
    if (r.ok) badge("OK", "#2e7d32", "cookies sent " + new Date().toLocaleTimeString());
    else if (r.status === 422) badge("!", "#c62828", "sign in to YouTube in this profile");
    else badge("!", "#c62828", "server replied " + r.status);
  } catch (e) {
    badge("!", "#c62828", "server is not available");
  }
}

chrome.runtime.onInstalled.addListener(sync);
chrome.runtime.onStartup.addListener(sync);
chrome.action.onClicked.addListener(sync);
chrome.alarms.onAlarm.addListener(sync);
chrome.alarms.get("sync").then(a => a || chrome.alarms.create("sync", { periodInMinutes: 15 }));
// YouTube rotates session cookies: pass changes on, at most once a minute
chrome.cookies.onChanged.addListener(async ({ cookie }) => {
  if (!/(^|\.)youtube\.com$/.test(cookie.domain)) return;
  if (!(await chrome.alarms.get("soon"))) chrome.alarms.create("soon", { delayInMinutes: 1 });
});
