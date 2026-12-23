// Logical requests to Polylogue's native messaging host. Each port carries
// one message and its whole shared answer; large messages use ordered parts.
import "../bytes.js";

const { decode, encode } = globalThis.polylogueBytes;

export const HOST_NAME = "com.polylogue.browser_capture";
const CHUNK_BYTES = 64 * 1024;

export class HostError extends Error {
  constructor(code, status = null, message = code, reason = null) {
    super(message);
    this.code = code;
    this.status = status;
    this.reason = reason;
  }
}

/** One logical message, reassembled before the caller sees the answer. */
export function exchange(runtime, message) {
  return new Promise((resolve, reject) => {
    let port;
    try { port = runtime.connectNative(HOST_NAME); }
    catch { reject(new HostError("host_missing")); return; }
    const parts = [];
    let sequence = 0;
    let done = false;
    const finish = (error, value) => {
      if (done) return;
      done = true;
      port.onMessage.removeListener(onMessage);
      port.onDisconnect.removeListener(onDisconnect);
      try { port.disconnect(); } catch { /* Already closed. */ }
      if (error) reject(error); else resolve(value);
    };
    const onMessage = (frame) => {
      try {
        if (frame?.version !== 2) throw new HostError("native_version_mismatch", null, "Reload the extension to use this browser host.");
        if (frame.type === "part") {
          if (frame.sequence !== sequence || typeof frame.last !== "boolean") throw new HostError("host_answer_unreadable");
          parts.push(decode(frame.data));
          sequence += 1;
          if (!frame.last) return;
          const bytes = new Uint8Array(parts.reduce((size, part) => size + part.length, 0));
          let offset = 0;
          for (const part of parts) { bytes.set(part, offset); offset += part.length; }
          frame = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
        } else if (sequence) throw new HostError("host_answer_unreadable");
        if (frame.version !== 2 || frame.type !== "answer" || !frame.answer || typeof frame.answer.outcome !== "string") {
          throw new HostError("host_answer_unreadable");
        }
        finish(null, frame.answer);
      } catch (error) { finish(error instanceof HostError ? error : new HostError("host_answer_unreadable")); }
    };
    // Chrome sets lastError both when the host is not installed and when its
    // process exits; only the first is a missing host.
    const onDisconnect = () => finish(new HostError(
      /not found/i.test(runtime.lastError?.message || "") ? "host_missing" : "host_stopped",
    ));
    port.onMessage.addListener(onMessage);
    port.onDisconnect.addListener(onDisconnect);
    try {
      post(port, message);
    } catch (error) { finish(error); }
  });
}

/** One native file transfer. The host grants one part at a time. */
class FileUpload {
  constructor(runtime) {
    this.port = runtime.connectNative(HOST_NAME);
    this.offset = 0;
    this.checksum = new Uint8Array(32);
    this.port.onMessage.addListener((frame) => {
      if (frame.version !== 2 || !this.pending) return this.close();
      this.pending.resolve(frame);
      this.pending = null;
    });
    this.port.onDisconnect.addListener(() => this.close());
  }

  close() {
    this.pending?.reject(new HostError("host_stopped"));
    this.pending = null;
    this.port.disconnect();
  }

  async send(message) {
    const frame = await new Promise((resolve, reject) => {
      this.pending = { resolve, reject };
      post(this.port, message);
    });
    if (frame.type === "answer" && frame.answer?.outcome === "error") throw failure(frame.answer.error);
    if (message.type === "finish") {
      if (frame.type !== "answer" || frame.answer?.outcome !== "ok"
        || frame.answer.value?.length !== this.offset || !frame.answer.value.digest) throw new HostError("host_answer_unreadable");
      return frame.answer.value;
    }
    if (frame.type !== "ready" || frame.offset !== this.offset) throw new HostError("unexpected_file_offset");
  }

  async write(bytes) {
    for (let at = 0; at < bytes.length; at += CHUNK_BYTES) {
      const part = bytes.subarray(at, at + CHUNK_BYTES);
      const block = new Uint8Array(32 + part.length);
      block.set(this.checksum);
      block.set(part, 32);
      this.checksum = new Uint8Array(await crypto.subtle.digest("SHA-256", block));
      const offset = this.offset;
      this.offset += part.length;
      await this.send({ type: "data", offset, data: encode(part) });
    }
  }

  async finish() {
    try { return await this.send({ type: "finish", offset: this.offset, checksum: encode(this.checksum) }); }
    finally { this.close(); }
  }
}

function failure(error) {
  return error?.code ? new HostError(error.code, null, error.message, error.reason ?? null)
    : new HostError("host_answer_unreadable");
}

function post(port, message) {
  const value = { ...message, version: 2 };
  if (message.type === "data") return port.postMessage(value);
  const bytes = new TextEncoder().encode(JSON.stringify(value));
  if (bytes.length <= CHUNK_BYTES) port.postMessage(value);
  else for (let at = 0; at < bytes.length; at += CHUNK_BYTES) {
    port.postMessage({ version: 2, type: "part", sequence: at / CHUNK_BYTES,
      data: encode(bytes.subarray(at, at + CHUNK_BYTES)), last: at + CHUNK_BYTES >= bytes.length });
  }
}

/** Messages accepted by the host. Operations use the daemon's names. */
export class Host {
  constructor(runtime) { this.runtime = runtime; }

  async message(message) {
    const answer = await exchange(this.runtime, message);
    if (answer.outcome === "error") throw failure(answer.error);
    if (!["ok", "empty", "degraded"].includes(answer.outcome) || !("value" in answer)) throw new HostError("host_answer_unreadable");
    return answer.value;
  }

  status() { return this.message({ type: "status" }); }

  call(operation, args = {}, request_id = crypto.randomUUID()) {
    return this.message({ type: "call", operation, arguments: args, request_id });
  }

  /** Stores the capture's exact JSON bytes; answers once they are synced. */
  async storeCapture(body) {
    return this.message({ type: "capture", capture: body instanceof Blob ? await body.text() : body });
  }

  inspect(receipt) { return this.message({ type: "inspect", receipt }); }

  async file(result, length) {
    const upload = new FileUpload(this.runtime);
    try {
      await upload.send({ type: "file", result, length });
      return upload;
    } catch (error) { upload.close(); throw error; }
  }

  spooled(provider, ids) { return this.message({ type: "spooled", provider, ids }); }
}
