//! The effective producer format kept by reads and their continuations.
stored_names! {
    name, parse;
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Format {
        Terminal => "terminal",
        Markdown => "markdown",
        Html => "html",
        Json => "json",
        Jsonl => "jsonl",
        Csv => "csv",
        Citation => "citation",
    }
}

impl std::fmt::Display for Format {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl Format {
    /// The format a file named `path` is written in when the read names
    /// none: by its extension, Markdown otherwise (docs/reading.md, Formats
    /// and destinations).
    pub fn for_file(path: &std::path::Path) -> Format {
        match path
            .extension()
            .and_then(|extension| extension.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("html" | "htm") => Format::Html,
            Some("json") => Format::Json,
            Some("csv") => Format::Csv,
            Some("jsonl") => Format::Jsonl,
            _ => Format::Markdown,
        }
    }
}
