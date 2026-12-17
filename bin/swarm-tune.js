#!/usr/bin/env node
"use strict";

// Thin launcher: prefer the installed Python CLI, fall back to running the
// Python module directly. The actual implementation lives in the Python package.
const { spawnSync } = require("node:child_process");

function run(cmd, args, opts = {}) {
  const r = spawnSync(cmd, args, { stdio: "inherit", ...opts });
  if (r.error) {
    if (r.error.code === "ENOENT" || r.error.code === "EACCES") return null;
    throw r.error;
  }
  return r.status === null ? 1 : r.status;
}

const args = process.argv.slice(2);
const isWin = process.platform === "win32";
const attempts = [
  ["swarm-tune", args],
  ["python", ["-m", "swarm_tune.cli", ...args]],
  ["python3", ["-m", "swarm_tune.cli", ...args]],
  ["py", ["-m", "swarm_tune.cli", ...args]],
];

let code = null;
for (const [cmd, argv] of attempts) {
  code = run(cmd, argv);
  if (code !== null) break;
  if (isWin) {
    code = run(cmd, argv, { shell: true });
    if (code !== null) break;
  }
}

if (code === null) {
  console.error("swarm-tune bulunamadi. Python paketini kurun:");
  console.error("  pip install git+https://github.com/Furox-Art/swarm-tune");
  process.exit(127);
}
process.exit(code);
