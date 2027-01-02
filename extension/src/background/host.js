// Logical requests to Polylogue's native messaging host. Each port carries
// one message and its whole shared answer; large messages use ordered parts.
import "../bytes.js";

const { decodePart, encode } = globalThis.polylogueBytes;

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

// Every request has one final answer. A file also gets a ready frame
// before each part. Either kind of request can end in a multipart refusal.
class NativePort {
  constructor(runtime) {
    try { this.port = runtime.connectNative(HOST_NAME); }
    catch { throw new HostError("host_missing"); }
    this.onDisconnect = () => this.close(new HostError(
      /not found/i.test(runtime.lastError?.message || "") ? "host_missing" : "host_stopped",
    ));
    this.onMessage = (frame) => this.receive(frame);
    this.port.onMessage.addListener(this.onMessage);
    this.port.onDisconnect.addListener(this.onDisconnect);
  }

  close(error = new HostError("host_stopped")) {
    if (this.closed) return;
    this.closed = error;
    this.pending?.reject(error);
    this.pending = null;
    this.port.onMessage.removeListener(this.onMessage);
    this.port.onDisconnect.removeListener(this.onDisconnect);
    try { this.port.disconnect(); } catch { /* Already closed. */ }
  }

  receive(frame) {
    const pending = this.pending;
    if (!pending) return this.close(new HostError("host_answer_unreadable"));
    try {
      if (frame?.version !== 2) throw new HostError("native_version_mismatch", null, "Reload the extension to use this browser host.");
      if (frame.type === "part") {
        const { parts } = pending;
        if (frame.sequence !== parts.length || typeof frame.last !== "boolean") throw new HostError("host_answer_unreadable");
        const bytes = decodePart(frame.data, CHUNK_BYTES);
        if (!bytes) throw new HostError("host_answer_unreadable");
        pending.decoder ??= new TextDecoder("utf-8", { fatal: true });
        parts.push(pending.decoder.decode(bytes, { stream: !frame.last }));
        if (!frame.last) return;
        frame = JSON.parse(parts.join(""));
        if (frame?.version !== 2 || frame.type !== "answer") throw new HostError("host_answer_unreadable");
      } else if (pending.parts.length) throw new HostError("host_answer_unreadable");
      this.pending = null;
      pending.resolve(frame);
    } catch (error) {
      this.close(error instanceof HostError ? error : new HostError("host_answer_unreadable"));
    }
  }

  async send(message, expectedOffset = null) {
    if (this.closed) throw this.closed;
    if (this.pending) throw new HostError("unexpected_file_offset");
    const frame = await new Promise((resolve, reject) => {
      this.pending = { resolve, reject, parts: [] };
      post(this.port, message);
    });
    if (frame.type === "ready" && expectedOffset !== null) {
      if (frame.offset !== expectedOffset) throw new HostError("unexpected_file_offset");
      return;
    }
    const answer = frame.answer;
    if (frame.type !== "answer" || !answer) throw new HostError("host_answer_unreadable");
    if (answer.outcome === "error") throw failure(answer.error);
    if (expectedOffset !== null || !["ok", "empty", "degraded"].includes(answer.outcome) || !("value" in answer)
        || (message.type === "finish" && answer.outcome !== "ok")) throw new HostError("host_answer_unreadable");
    return answer;
  }
}

class FileUpload {
  constructor(runtime, result, length) {
    this.channel = new NativePort(runtime);
    this.result = result;
    this.length = length;
    this.offset = 0;
    this.checksum = new Uint8Array(32);
  }

  start() {
    return this.channel.send({ type: "file", result: this.result, length: this.length }, 0);
  }

  close() { this.channel.close(); }

  async write(bytes) {
    for (let at = 0; at < bytes.length; at += CHUNK_BYTES) {
      const part = bytes.subarray(at, at + CHUNK_BYTES);
      const block = new Uint8Array(32 + part.length);
      block.set(this.checksum);
      block.set(part, 32);
      this.checksum = new Uint8Array(await crypto.subtle.digest("SHA-256", block));
      const offset = this.offset;
      this.offset += part.length;
      await this.channel.send({ type: "data", offset, data: encode(part) }, this.offset);
    }
  }

  async finish() {
    const { value } = await this.channel.send({ type: "finish", offset: this.offset, checksum: encode(this.checksum) });
    if (value?.length !== this.offset || !value.digest) throw new HostError("host_answer_unreadable");
    return value;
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

  async answer(message) {
    const channel = new NativePort(this.runtime);
    try { return await channel.send(message); }
    finally { channel.close(); }
  }

  async message(message) { return (await this.answer(message)).value; }

  // A listing needs the outcome and missing reasons as well as the rows.
  rows(selection, cursor) {
    return this.answer({ type: "call", operation: "rows", arguments: { selection }, request_id: crypto.randomUUID(), cursor });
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

  file(result, length) { return new FileUpload(this.runtime, result, length); }

  spooled(provider, ids) { return this.message({ type: "spooled", provider, ids }); }
}
