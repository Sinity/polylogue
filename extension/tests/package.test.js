import { expect, it } from "vitest";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, symlinkSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { browserVersion } from "../scripts/package.mjs";

const root = fileURLToPath(new URL("../", import.meta.url));
const sourceManifest = JSON.parse(readFileSync(join(root, "manifest.json"), "utf8"));
const sourceVersion = JSON.parse(readFileSync(join(root, "package.json"), "utf8")).version;
const hosts = ["https://chatgpt.com/*", "https://claude.ai/*", "https://grok.com/*", "https://gemini.google.com/*"];
const tools = JSON.parse(execFileSync("python3", ["-c", "import json, shutil; print(json.dumps({name: shutil.which(name) for name in ['zip', 'python3']}))"], { encoding: "utf8" }));

function sourceHashes() {
  const hashes = {};
  function visit(directory) {
    for (const entry of readdirSync(join(root, directory), { withFileTypes: true })) {
      if (["node_modules", ".npm-cache", ".cache", "dist"].includes(entry.name)) continue;
      const file = join(directory, entry.name);
      if (entry.isDirectory()) visit(file);
      else if (entry.isFile()) hashes[file] = createHash("sha256").update(readFileSync(join(root, file))).digest("hex");
    }
  }
  visit("");
  return hashes;
}

function inspect(archive, out) {
  const unpacked = mkdtempSync(join(out, "worker-"));
  const actual = JSON.parse(execFileSync(tools.python3, ["-c", `import hashlib, json, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as archive:
    archive.extractall(sys.argv[2])
    print(json.dumps({"members": sorted(archive.namelist()), "manifest": json.loads(archive.read("manifest.json")), "hashes": {name: hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist() if name != "manifest.json"}}))
`, archive, unpacked], { encoding: "utf8" }));
  // Use the browser's entry point and the archive's own module graph. A
  // source-tree import can hide a missing transitive dependency in a release.
  execFileSync(process.execPath, ["--input-type=module", "-e", `
    import { writeFileSync } from "node:fs";
    writeFileSync("package.json", '{"type":"module"}');
    const { fakeChrome } = await import(process.argv[1]);
    globalThis.chrome = fakeChrome();
    await import("./" + process.argv[2]);
    const reply = await chrome.runtime.sendMessage({ type: "polylogue.settings", automatic: false });
    if (reply?.automatic !== false) throw new Error("packaged worker did not answer");
  `, new URL("./support/fake_chrome.js", import.meta.url).href, actual.manifest.background.service_worker],
  { cwd: unpacked, stdio: "pipe" });
  return actual;
}

function verify(out, version, rawVersion, before, revision = null) {
  const summary = JSON.parse(readFileSync(join(out, "build-manifest.json"), "utf8"));
  expect(summary).toEqual({
    version, raw_version: rawVersion, revision,
    chrome_extension_id: "pcfmanpibdomhkfjiginenedmjjfgned", firefox_gecko_id: "polylogue-browser-capture@sinity.dev",
    artifacts: { chrome: `polylogue-browser-capture-${version}-chrome.zip`, firefox: `polylogue-browser-capture-${version}-firefox.xpi` },
  });
  for (const browser of ["chrome", "firefox"]) {
    const actual = inspect(join(out, summary.artifacts[browser]), out);
    const sources = Object.keys(before).filter((path) => path.startsWith("src/"));
    expect(actual.members).toEqual(["manifest.json", ...sources].sort());
    expect(actual.manifest.host_permissions).toEqual(hosts);
    expect(actual.manifest.permissions).toEqual(["alarms", "nativeMessaging", "scripting", "storage"]);
    const expected = structuredClone(sourceManifest);
    expected.version = version;
    if (revision) expected.version_name = revision;
    if (browser === "firefox") {
      delete expected.key;
      expected.background = { service_worker: "src/background.js", type: "module", scripts: ["src/background.js"] };
      expected.browser_specific_settings = { gecko: { id: "polylogue-browser-capture@sinity.dev", strict_min_version: "121.0" } };
    }
    expect(actual.manifest).toEqual(expected);
    for (const [file, hash] of Object.entries(actual.hashes)) expect(hash, file).toBe(before[file]);
  }
  expect(sourceHashes()).toEqual(before);
  return summary;
}

// Each runs a dozen real processes, which a busy machine takes long over.
const REAL_BUILDS_MS = 120_000;
it.each(["zip", "python"])("builds artifacts with real %s without rewriting source", (backend) => {
  expect(tools.python3, "python3 is required to inspect real archives").toBeTruthy();
  expect(tools.zip, "zip is required to qualify both archive backends").toBeTruthy();
  const directory = mkdtempSync(join(tmpdir(), "polylogue-package-test-"));
  try {
    const bin = join(directory, "bin");
    const out = join(directory, "out");
    mkdirSync(bin);
    symlinkSync(tools.python3, join(bin, "python3"));
    if (backend === "zip") symlinkSync(tools.zip, join(bin, "zip"));
    // Node is invoked by absolute path. This PATH contains real tools only;
    // omitting zip exercises the production ENOENT fallback, not a fake archiver.
    const env = { ...process.env, PATH: bin };
    const before = sourceHashes();
    const build = (...args) => execFileSync(process.execPath, [join(root, "scripts/build.mjs"), "--out", out, ...args], { env, stdio: "pipe" });
    build();
    const summary = verify(out, sourceVersion, sourceVersion, before);
    for (const archive of Object.values(summary.artifacts)) {
      execFileSync(tools.python3, ["-c", "import sys, zipfile; archive=zipfile.ZipFile(sys.argv[1], 'a'); archive.writestr('stale.txt', 'old release'); archive.close()", join(out, archive)]);
    }
    build();
    verify(out, sourceVersion, sourceVersion, before);
    build("--version", "0.5.0.dev2+fixture", "--revision", "fixture-revision");
    verify(out, "0.5.0", "0.5.0.dev2+fixture", before, "fixture-revision");
  } finally {
    rmSync(directory, { recursive: true, force: true });
  }
}, REAL_BUILDS_MS);

it("rejects malformed versions before creating output or modifying source", () => {
  expect(browserVersion("0.5.0.dev2+fixture")).toBe("0.5.0");
  expect(browserVersion("1.2.3.65535")).toBe("1.2.3.65535");
  const directory = mkdtempSync(join(tmpdir(), "polylogue-package-invalid-"));
  try {
    const out = join(directory, "out");
    const before = sourceHashes();
    for (const version of ["1.bad.2", "01.2", "1.65536", "1.2.3.4.5", "1..2", ""]) {
      expect(() => browserVersion(version)).toThrow("invalid browser version");
      expect(() => execFileSync(process.execPath, [join(root, "scripts/build.mjs"), "--out", out, "--version", version], { stdio: "pipe" })).toThrow();
      expect(existsSync(out)).toBe(false);
    }
    for (const flag of ["--out", "--version"]) {
      expect(() => execFileSync(process.execPath, [join(root, "scripts/build.mjs"), flag], { stdio: "pipe" })).toThrow();
    }
    expect(sourceHashes()).toEqual(before);
  } finally {
    rmSync(directory, { recursive: true, force: true });
  }
});

it("every provider page host in the sources comes from its declaration", async () => {
  await import("../src/providers.js");
  const PROVIDERS = globalThis.polylogueProviders;
  const declared = Object.values(PROVIDERS).flatMap((provider) => provider.hosts);
  const quoted = new RegExp(`(?:["'\`]|//|["'\`]\\.)(${declared.map((host) => host.replaceAll(".", "\\.")).join("|")})\\b`);
  const found = [];
  function visit(directory) {
    for (const entry of readdirSync(join(root, directory), { withFileTypes: true })) {
      const file = join(directory, entry.name);
      if (entry.isDirectory()) visit(file);
      else if (file.endsWith(".js") && file !== join("src", "providers.js")) {
        readFileSync(join(root, file), "utf8").split("\n").forEach((line, i) => {
          if (!line.trim().startsWith("//") && !line.trim().startsWith("*") && quoted.test(line)) found.push(`${file}:${i + 1}`);
        });
      }
    }
  }
  visit("src");
  expect(found).toEqual([]);
});
