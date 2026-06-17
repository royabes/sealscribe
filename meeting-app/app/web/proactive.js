// Proactive trigger gate (M4) — pure + testable, shared by the browser and a node test.
//
// Returns true when an automatic consult should fire: NOT already in flight, the cooldown
// has elapsed since the last fire, and enough NEW transcript has accumulated since then.
// This is what keeps "proactive" from spamming the room or firing on WhisperLive's tiny
// tail revisions. Off by default; the caller gates on the Proactive toggle.
function proactiveShouldFire(p, currentLen, now) {
  if (!p || p.inFlight) return false;
  if (now - (p.lastAt || 0) < p.cooldownMs) return false;
  if (currentLen - (p.lastLen || 0) < p.minNewChars) return false;
  return true;
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { proactiveShouldFire };
}
