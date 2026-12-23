// Written by `cargo xtask gen` from Polylogue's origin
// registry (crates/sources/src/origin.rs); edit the registry, not this file.
//
// Each provider the extension captures, by the name the extension gives it:
// what people call it, the hosts that serve its conversation pages, the
// page opened to work in when none is open, and the path segment before a
// conversation's ID. A classic script, so pages and the worker read one table.
globalThis.polylogueProviders = Object.freeze({
  "chatgpt": { label: "ChatGPT", hosts: ["chatgpt.com"], home: "https://chatgpt.com/", path: "c" },
  "claude-ai": { label: "Claude", hosts: ["claude.ai"], home: "https://claude.ai/recents", path: "chat" },
  "gemini": { label: "Gemini", hosts: ["gemini.google.com"], home: "https://gemini.google.com/app", path: "app" },
  "grok": { label: "Grok", hosts: ["grok.com"], home: "https://grok.com/", path: "c" },
});
