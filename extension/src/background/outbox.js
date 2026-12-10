// Captures waiting for the host to acknowledge them. A capture is put here
// before it is sent and removed once the host has synced it to disk, so a
// capture survives a stopped service worker, a browser restart and an
// extension update. Browser-local pacing and fingerprints hold no captures;
// Polylogue keeps the archive and job history. A capture the host refuses
// for good moves to the refused list with its bytes and the refusal, so it
// holds back no later capture and the operator can still export it.

const DATABASE = "polylogue";
const STORE = "outbox";
const REFUSED = "refused";
const IMPORTS = "import checkpoints";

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
      request.onupgradeneeded = () => {
        const db = request.result;
        if (!db.objectStoreNames.contains(IMPORTS)) db.createObjectStore(IMPORTS);
        for (const name of [STORE, REFUSED]) {
          if (!db.objectStoreNames.contains(name)) db.createObjectStore(name, { keyPath: "key", autoIncrement: true });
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

  /** The browser's resume position and observed identities for its current job. */
  async importCheckpoint(provider) {
    let value;
    await this.run("readonly", (store) => {
      const request = store.get(provider);
      request.onsuccess = () => { value = request.result; };
    }, [IMPORTS]);
    return value;
  }

  async saveImportCheckpoint(provider, value) {
    await this.run("readwrite", (store) => {
      if (value) store.put(value, provider);
      else store.delete(provider);
    }, [IMPORTS]);
  }

  /** Keeps `capture` ({provider, conversation, body: Blob}); its key. */
  async add({ provider, conversation, body }, current = () => true) {
    const bytes = await body.arrayBuffer();
    if (!current()) return null;
    let key;
    await this.run("readwrite", (store) => {
      const request = store.add({ provider, conversation, bytes });
      request.onsuccess = () => { key = request.result; };
    });
    return key;
  }

  /** Every waiting capture, oldest first, with its body as a Blob. */
  async all() {
    let rows = [];
    await this.run("readonly", (store) => {
      const request = store.getAll();
      request.onsuccess = () => { rows = request.result; };
    });
    return rows.map(({ bytes, ...row }) => ({ ...row, body: new Blob([bytes], { type: "application/json" }) }));
  }

  async count() {
    let count = 0;
    await this.run("readonly", (store) => {
      const request = store.count();
      request.onsuccess = () => { count = request.result; };
    });
    return count;
  }

  async remove(key) {
    await this.run("readwrite", (store) => store.delete(key));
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
      const request = refused.getAll();
      request.onsuccess = () => { rows = request.result; };
    }, [REFUSED]);
    return rows.map(({ bytes: _, ...row }) => row);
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
