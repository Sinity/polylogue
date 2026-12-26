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
const SUBMISSIONS = "submissions";

function setAside(refused, { key: _, ...row }, error) {
  refused.add({ ...row, error: String(error), refused_at: new Date().toISOString() });
}

export class Outbox {
  constructor(indexedDB) {
    this.indexedDB = indexedDB;
    this.opening = null;
  }

  database() {
    if (!this.opening) {
      const request = this.indexedDB.open(DATABASE, 5);
      request.onupgradeneeded = (event) => {
        const db = request.result;
        for (const name of [STORE, REFUSED]) {
          if (!db.objectStoreNames.contains(name)) db.createObjectStore(name, { keyPath: "key", autoIncrement: true });
        }
        if (event.oldVersion < 3) {
          db.createObjectStore(ACCEPTED, { keyPath: "id" }).createIndex("conversation", ["provider", "conversation"]);
        }
        if (event.oldVersion < 4) request.transaction.objectStore(ACCEPTED).createIndex("confirmation", "confirmation.request");
        db.createObjectStore(SUBMISSIONS, { keyPath: "observation" });
        // A pre-receipt item may already have been acknowledged. Retain its
        // exact bytes for export rather than inventing a new observation.
        if (event.oldVersion && event.oldVersion < 3) {
          const refused = request.transaction.objectStore(REFUSED);
          const cursor = request.transaction.objectStore(STORE).openCursor();
          cursor.onsuccess = () => {
            const entry = cursor.result;
            if (!entry) return;
            setAside(refused, entry.value, "Earlier extension capture. Delivery unknown. Export the original for import.");
            entry.delete();
            entry.continue();
          };
        }
      };
      this.opening = new Promise((resolve, reject) => {
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => { this.opening = null; reject(request.error); };
      });
    }
    return this.opening;
  }

  // A successful request can still be rolled back by a sibling request.
  // Expose its result only once the entire transaction has committed.
  async run(mode, work, names = [STORE]) {
    const db = await this.database();
    const tx = db.transaction(names, mode, mode === "readwrite" && names.includes(SUBMISSIONS) ? { durability: "strict" } : undefined);
    return new Promise((resolve, reject) => {
      tx.onabort = () => reject(tx.error);
      try {
        const request = work(...names.map((name) => tx.objectStore(name)));
        tx.oncomplete = () => resolve(request?.result);
      } catch (error) {
        tx.abort();
        reject(error);
      }
    });
  }

  async add({ provider, conversation, body, id, fingerprint, scope, confirmation }) {
    const bytes = await body.arrayBuffer();
    await this.run("readwrite", (store, submissions) => {
      store.add({ provider, conversation, bytes, id, fingerprint, scope, confirmation });
      if (confirmation) submissions.delete(id);
    }, confirmation ? [STORE, SUBMISSIONS] : [STORE]);
  }

  trackSubmission(submission) {
    return this.run("readwrite", (store) => store.put(submission), [SUBMISSIONS]);
  }

  finishSubmission(observation) {
    return this.run("readwrite", (store) => store.delete(observation), [SUBMISSIONS]);
  }

  submissions() {
    return this.run("readonly", (store) => store.getAll(), [SUBMISSIONS]);
  }

  async oldest() {
    const cursor = await this.run("readonly", (store) => store.openCursor());
    return cursor?.value ?? null;
  }

  // Replace the payload with its own durable receipt in one transaction.
  // File delivery and an optional turn confirmation finish independently.
  async accept({ bytes: _, confirmation, ...item }, receipt) {
    const accepted = { ...item, receipt };
    await this.run("readwrite", (store, receipts) => {
      receipts.add({ ...accepted, confirmation });
      store.delete(item.key);
    }, [STORE, ACCEPTED]);
    return accepted;
  }

  /** Accepted captures with unfinished files, optionally for one conversation. */
  async pending(provider, conversation) {
    const rows = await this.run("readonly", (store) => provider === undefined
      ? store.getAll() : store.index("conversation").getAll([provider, conversation]), [ACCEPTED]);
    return rows.filter((row) => !row.filesDone);
  }

  /** Stop at the first match in reverse delivery order. */
  async latestQueued(provider, conversation) {
    const cursor = await this.run("readonly", (store) => {
      const request = store.openCursor(null, "prev");
      request.onsuccess = () => {
        const entry = request.result;
        if (entry && (entry.value.provider !== provider || entry.value.conversation !== conversation)) entry.continue();
      };
      return request;
    });
    if (!cursor) return null;
    const { id, key, fingerprint, scope } = cursor.value;
    return { id, key, fingerprint, scope };
  }

  confirmations() {
    return this.run("readonly", (store) => store.index("confirmation").getAll(), [ACCEPTED]);
  }

  // Update just this consumer's fields. A stale file callback must never
  // resurrect a reported confirmation (or discard an unreported one).
  async update(id, change) {
    await this.run("readwrite", (store) => {
      const request = store.get(id);
      request.onsuccess = () => {
        const item = request.result;
        if (!item) return;
        change(item);
        if (item.filesDone && !item.confirmation) store.delete(id);
        else store.put(item);
      };
    }, [ACCEPTED]);
  }

  complete(id) {
    return this.update(id, (item) => { item.filesDone = true; });
  }

  reported(id) {
    return this.update(id, (item) => { delete item.confirmation; });
  }

  count() {
    return this.run("readonly", (store) => store.count());
  }

  /** Moves the waiting capture `key` to the refused list with `error`. */
  async refuse(key, error) {
    await this.run("readwrite", (store, refused) => {
      const request = store.get(key);
      request.onsuccess = () => {
        if (!request.result) return;
        setAside(refused, request.result, error);
        store.delete(key);
      };
    }, [STORE, REFUSED]);
  }

  /** The refused captures, oldest first, without their bytes. */
  async refused() {
    const rows = [];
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
    const row = await this.run("readonly", (refused) => refused.get(key), [REFUSED]);
    return row ? new TextDecoder().decode(row.bytes) : null;
  }
}
