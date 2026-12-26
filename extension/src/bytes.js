// Bytes as message frames carry them, and the digests a page and the worker
// compare. A classic script, so pages and the worker read one definition.
(function () {
  /** `bytes` (a Uint8Array) as base64. */
  function encode(bytes) {
    let text = "";
    // In pieces: one call cannot take a whole file's bytes as arguments.
    for (let at = 0; at < bytes.length; at += 0x8000) text += String.fromCharCode(...bytes.subarray(at, at + 0x8000));
    return btoa(text);
  }

  /** The bytes of base64 `data`. */
  function decode(data) {
    return Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
  }

  async function sha256(text) {
    const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
    return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
  }

  /** The digest of a turn's text, whatever its white space. */
  function turnDigest(text) {
    return sha256(String(text ?? "").replace(/\s+/g, " ").trim());
  }

  globalThis.polylogueBytes = Object.freeze({ encode, decode, sha256, turnDigest });
})();
