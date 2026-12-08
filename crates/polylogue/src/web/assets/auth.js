// Product sign-in exchange. The shared shell owns reader interactions.
export async function authenticate({ document = globalThis.document, location = globalThis.location, history = globalThis.history, fetch = globalThis.fetch } = {}) {
  const auth = document?.getElementById("auth");
  if (!auth || location.pathname !== "/auth") return;
  const token = location.hash.slice(1);
  history.replaceState(null, "", "/auth");
  if (!token) return;
  try {
    const response = await fetch("/auth", { method: "POST", headers: { "Content-Type": "application/x-www-form-urlencoded" }, body: "token=" + encodeURIComponent(token), credentials: "same-origin" });
    if (response.ok) {
      const next = decodeURIComponent(response.headers?.get("x-polylogue-return-to") || "/");
      const localPage = next.startsWith("/") && !next.startsWith("//") && !next.includes("\\") && !/[\r\n]/.test(next);
      location.replace(localPage ? next : "/");
    }
    else auth.textContent = "The access token is stale. The daemon may have restarted. Run polylogue web again to sign in and return to your page.";
  } catch {
    auth.textContent = "Sign-in could not reach the daemon. Run polylogue web again.";
  }
}
// A sign-in page left open takes a new link's token: the browser reuses the
// tab for `/auth#TOKEN` and only the fragment changes.
export function watchFragment(target = globalThis, run = authenticate) {
  target.addEventListener?.("hashchange", () => void run());
}
if (typeof document !== "undefined") { void authenticate(); watchFragment(); }
