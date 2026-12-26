// The registry supplies the page path. Provider APIs have their own routes.
// Keep the address actually observed on a matching page, including a project
// prefix. A conversation fetched off-page gets its own canonical address.
globalThis.polylogueConversation = function (name) {
  const { path } = globalThis.polylogueProviders[name];
  const gemini = name === "gemini" && new RegExp(`/${path}/([A-Za-z0-9_-]+)`);
  function conversationId(address) {
    const url = new URL(address);
    if (gemini) return url.pathname.match(gemini)?.[1] || url.searchParams.get("conversation") || null;
    const parts = url.pathname.split("/").filter(Boolean);
    const at = parts.indexOf(path);
    if (at < 0 || (name === "claude-ai" && at !== 0)) return null;
    return parts[at + 1] || null;
  }

  function pageUrl(id) {
    if (!gemini && conversationId(location.href) === id) return location.href;
    return `${location.origin}/${path}/${encodeURIComponent(id)}`;
  }

  async function currentConversation() {
    return { id: conversationId(location.href), temporary: false };
  }

  return { name, path, conversationId, pageUrl, currentConversation };
};
