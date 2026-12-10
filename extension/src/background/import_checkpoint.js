// A browser's traversal of its accepted import job. Keep this separate from
// the durable capture outbox so a release rollback can still deliver captures.
const STORE = "jobs";

export class ImportCheckpoint {
  constructor(indexedDB) {
    this.indexedDB = indexedDB;
    this.opening = null;
  }

  open() {
    if (!this.opening) {
      this.opening = new Promise((resolve, reject) => {
        const request = this.indexedDB.open("polylogue-import", 1);
        request.onupgradeneeded = () => request.result.createObjectStore(STORE);
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
      });
      this.opening.catch(() => { this.opening = null; });
    }
    return this.opening;
  }

  async run(mode, use) {
    const transaction = (await this.open()).transaction(STORE, mode);
    const finish = new Promise((resolve, reject) => {
      transaction.oncomplete = resolve;
      transaction.onabort = () => reject(transaction.error);
    });
    use(transaction.objectStore(STORE));
    await finish;
  }

  async read(provider) {
    let listing, progress;
    await this.run("readonly", (store) => {
      const a = store.get([provider, "listing"]);
      const b = store.get([provider, "progress"]);
      a.onsuccess = () => { listing = a.result; };
      b.onsuccess = () => { progress = b.result; };
    });
    return listing && listing.id === progress?.id ? { ...listing, ...progress } : null;
  }

  async save(provider, { next, retry, counts, ...listing }, listingChanged) {
    await this.run("readwrite", (store) => {
      // The identities only change during listing. During capture the
      // checkpoint commits a small counter and the outstanding retries.
      if (listingChanged) store.put(listing, [provider, "listing"]);
      store.put({ id: listing.id, next, retry, counts }, [provider, "progress"]);
    });
  }

  async clear(provider) {
    await this.run("readwrite", (store) => {
      store.delete([provider, "listing"]);
      store.delete([provider, "progress"]);
    });
  }
}
