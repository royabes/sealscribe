// Node test for the proactive trigger gate (run: node tests/proactive_gate.test.js).
// Pure-logic test of the REAL browser function in app/web/proactive.js.
const assert = require("assert");
const { proactiveShouldFire } = require("../app/web/proactive.js");

const base = { inFlight: false, lastAt: 0, lastLen: 0, cooldownMs: 45000, minNewChars: 250 };

// fires when cooldown elapsed AND enough new transcript
assert.strictEqual(proactiveShouldFire({ ...base }, 300, 50000), true, "should fire");

// blocked while a consult is already in flight
assert.strictEqual(proactiveShouldFire({ ...base, inFlight: true }, 300, 50000), false, "in-flight blocks");

// blocked within the cooldown window (10s < 45s)
assert.strictEqual(proactiveShouldFire({ ...base, lastAt: 40000 }, 300, 50000), false, "cooldown blocks");

// blocked when not enough NEW transcript since last fire (100 < 250)
assert.strictEqual(proactiveShouldFire({ ...base, lastLen: 200 }, 300, 50000), false, "min-new-chars blocks");

console.log("proactive_gate: all assertions passed");
