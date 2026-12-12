// Captures waiting for the host to acknowledge them. A capture is put here
// before it is sent and removed once the host has synced it to disk, so a
// capture survives a stopped service worker, a browser restart and an
// extension update. Browser-local pacing and fingerprints hold no captures;
// Polylogue keeps the archive and job history. A capture the host refuses
// for good moves to the refused list with its bytes and the refusal, so it
// holds back no later capture and the operator can still export it.

const DATABASE = "polylogue";
const STORE = "outbox";
const ACCEPTED = "accepted";
const REFUSED = "refused";

function done(request) {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

export class Outbox {
  constructor(indexedDB) {
    this.indexedDB = indexedDB;
    this.opening = null;
  }

  database() {
    if (!this.opening) {
      const request = this.indexedDB.open(DATABASE, 3);
      request.onupgradeneeded = (event) => {
        const db = request.result;
        for (const name of [STORE, REFUSED]) {
          if (!db.objectStoreNames.contains(name)) db.createObjectStore(name, { keyPath: "key", autoIncrement: true });
        }
        db.createObjectStore(ACCEPTED, { keyPath: "id" }).createIndex("conversation", ["provider", "conversation"]);
        // A pre-receipt item may already have been acknowledged. Retain its
        // exact bytes for export rather than inventing a new observation.
        if (event.oldVersion) {
          const refused = request.transaction.objectStore(REFUSED);
          const cursor = request.transaction.objectStore(STORE).openCursor();
          cursor.onsuccess = () => {
            const entry = cursor.result;
            if (!entry) return;
            const { key: _, ...row } = entry.value;
            refused.add({ ...row, error: "Earlier extension capture. Delivery unknown. Export the original for import.", refused_at: new Date().toISOString() });
            entry.delete();
            entry.continue();
          };
        }
      };
      this.opening = done(request);
      this.opening.catch(() => { this.opening = null; });
    }
    return this.opening;
  }

  /** Runs `work` on the stores in one transaction and waits for it to commit. */
  async run(mode, work, names = [STORE]) {
    const db = await this.database();
    const tx = db.transaction(names, mode);
    work(...names.map((name) => tx.objectStore(name)));
    await new Promise((resolve, reject) => {
      tx.oncomplete = resolve;
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error);
    });
  }

  async add({ provider, conversation, body, id, fingerprint, scope }) {
    const bytes = await body.arrayBuffer();
    await this.run("readwrite", (store) => store.add({ provider, conversation, bytes, id, fingerprint, scope }));
  }

  async oldest() {
    let item = null;
    await this.run("readonly", (store) => {
      const request = store.openCursor();
      request.onsuccess = () => { item = request.result?.value ?? null; };
    });
    return item;
  }

  // Replace the payload with its own durable receipt in one transaction.
  // Keep only receipts with outstanding discovery or file delivery.
  async accept({ key, id, provider, conversation, scope, fingerprint }, receipt) {
    await this.run("readwrite", (store, accepted) => {
      accepted.add({ key, id, provider, conversation, scope, fingerprint, receipt });
      store.delete(key);
    }, [STORE, ACCEPTED]);
  }

  async pending(provider, conversation) {
    let rows;
    await this.run("readonly", (store) => {
      const request = store.index("conversation").getAll([provider, conversation]);
      request.onsuccess = () => { rows = request.result; };
    }, [ACCEPTED]);
    return rows;
  }

  async attempts(item) {
    await this.run("readwrite", (store) => store.put(item), [ACCEPTED]);
  }

  async complete(id) {
    await this.run("readwrite", (store) => store.delete(id), [ACCEPTED]);
  }

  async count() {
    let count = 0;
    await this.run("readonly", (store) => {
      const request = store.count();
      request.onsuccess = () => { count = request.result; };
    });
    return count;
  }

  /** Moves the waiting capture `key` to the refused list with `error`. */
  async refuse(key, error) {
    await this.run("readwrite", (store, refused) => {
      const request = store.get(key);
      request.onsuccess = () => {
        if (!request.result) return;
        const { key: _, ...row } = request.result;
        refused.add({ ...row, error: String(error), refused_at: new Date().toISOString() });
        store.delete(key);
      };
    }, [STORE, REFUSED]);
  }

  /** The refused captures, oldest first, without their bytes. */
  async refused() {
    let rows = [];
    await this.run("readonly", (refused) => {
      const request = refused.openCursor();
      request.onsuccess = () => {
        const cursor = request.result;
        if (!cursor) return;
        const { bytes: _, ...row } = cursor.value;
        rows.push(row);
        cursor.continue();
      };
    }, [REFUSED]);
    return rows;
  }

  /** One refused capture's JSON text, for export; null when it is gone. */
  async refusedText(key) {
    let row = null;
    await this.run("readonly", (refused) => {
      const request = refused.get(key);
      request.onsuccess = () => { row = request.result || null; };
    }, [REFUSED]);
    return row && new TextDecoder().decode(row.bytes);
  }
}
