//! Inline selection for the command line. The caller supplies row pages,
//! overview readings and actions; the picker owns keys and terminal drawing.

use crate::daemon::Failure;
use std::{future::Future, sync::Arc, time::Duration};

mod matching;
mod screen;
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
pub use matching::Spool;
#[cfg(test)]
use matching::{CANDIDATE_PAGE, FuzzyRows, fuzzy_page};
use polylogue_render::terminal::inline as safe_line;
use screen::Screen;
use std::sync::mpsc;

pub type Result<T> = std::result::Result<T, Failure>;

pub use crate::protocol::line::Candidate;

/// Server continuations are complete admitted calls. Ranks are private to
/// this picker and never cross the daemon boundary.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub enum Cursor {
    Call(Box<polylogue_model::read::ReadyCall>, usize),
    Rank(matching::Rank),
    File { byte: u64, ordinal: usize },
}

/// A transfer page, not a limit on the selection's size.
#[derive(Clone, Debug, Default)]
pub struct Page {
    pub rows: Vec<Candidate>,
    pub count: Option<u64>,
    pub next: Option<Cursor>,
    pub incomplete: bool,
}

impl Page {
    pub fn singleton(&self) -> bool {
        !self.incomplete
            && self.next.is_none()
            && matches!(self.rows.as_slice(), [row] if row.ordinal == 0)
            && self.count.is_none_or(|count| count == 1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Fuzzy,
    Query,
}

/// Query mode replaces the selection; fuzzy mode pages the original selection.
#[derive(Clone, Debug)]
pub struct PageRequest {
    pub selection: String,
    pub cursor: Option<Cursor>,
    /// Some text asks for catalog candidates through `fuzzy_page`; None asks
    /// the daemon to evaluate `selection` in query mode.
    pub fuzzy: Option<String>,
}

/// The source renders an overview at this width and honours this deadline.
#[derive(Clone, Debug)]
pub struct PreviewRequest {
    pub reference: String,
    pub width: u16,
    pub deadline: Duration,
}

/// Pages and previews are cancellable futures. Actions run with the terminal
/// restored, so a pager can take input and return to this same selection.
pub trait Source: Send + Sync + 'static {
    fn page(&self, request: PageRequest) -> impl Future<Output = Result<Page>> + Send;
    fn preview(&self, request: PreviewRequest) -> impl Future<Output = Result<String>> + Send;
    fn judge(&self, reference: &str, action: &str) -> Result<String>;
    fn read(&self, reference: &str) -> Result<()>;
    /// Replaces the terminal's row list, in displayed order, with its question.
    fn shown(&self, selection: &str, rows: &[Candidate]) -> Result<()>;
}

#[derive(Clone, Debug)]
pub struct Options {
    pub selection: String,
    /// The words Enter will run, or empty to print references.
    pub enter: String,
    pub multiple: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Choice {
    Selected(Vec<(usize, String)>),
    Cancelled,
    Empty,
}

/// Returns occurrences in mark order. Only the caller runs the suffix.
pub fn open<S: Source>(source: Arc<S>, options: Options, page: Page) -> Result<Choice> {
    let mut screen = Screen::terminal();
    run(source, options, page, &mut screen)
}

const PREVIEW_DEADLINE: Duration = Duration::from_millis(100);
const FRAME: Duration = Duration::from_millis(8);

#[derive(Clone, Copy)]
enum Command {
    Next,
    Previous,
    Mark,
    Judge(&'static str),
    Enter,
    Read,
    Print,
    Mode,
    Preview,
    Cancel,
}

struct Key {
    code: KeyCode,
    modifiers: KeyModifiers,
    label: &'static str,
    command: Command,
}

fn keys() -> &'static [Key] {
    use Command::*;
    static KEYS: std::sync::OnceLock<Vec<Key>> = std::sync::OnceLock::new();
    KEYS.get_or_init(|| {
        let mut keys = vec![
            Key {
                code: KeyCode::Up,
                modifiers: KeyModifiers::NONE,
                label: "↑ up",
                command: Previous,
            },
            Key {
                code: KeyCode::Down,
                modifiers: KeyModifiers::NONE,
                label: "↓ down",
                command: Next,
            },
            Key {
                code: KeyCode::Tab,
                modifiers: KeyModifiers::NONE,
                label: "Tab mark",
                command: Mark,
            },
            Key {
                code: KeyCode::Enter,
                modifiers: KeyModifiers::NONE,
                label: "Enter",
                command: Enter,
            },
            Key {
                code: KeyCode::Esc,
                modifiers: KeyModifiers::NONE,
                label: "Esc cancel",
                command: Cancel,
            },
        ];
        // Shared web letters retain their meaning in the picker.
        for (action, label, command) in [
            (web_shell::keys::KeyAction::Next, "^j down", Next),
            (web_shell::keys::KeyAction::Previous, "^k up", Previous),
        ] {
            let key = web_shell::keys::KEYS
                .iter()
                .find(|key| key.action == action && key.key.len() == 1 && key.picker.is_some())
                .expect("shared picker letter");
            keys.push(Key {
                code: KeyCode::Char(key.key.chars().next().unwrap()),
                modifiers: KeyModifiers::CONTROL,
                label,
                command,
            });
        }
        for (letter, label, command) in [
            ('a', "^a accept", Judge("accept")),
            ('x', "^x reject", Judge("reject")),
            ('d', "^d defer", Judge("defer")),
            ('r', "^r read", Read),
            ('p', "^p print", Print),
            ('e', "^e query/fuzzy", Mode),
            ('/', "^/ preview", Preview),
        ] {
            keys.push(Key {
                code: KeyCode::Char(letter),
                modifiers: KeyModifiers::CONTROL,
                label,
                command,
            });
        }
        // Crossterm decodes the ASCII unit separator as Ctrl-7.
        keys.push(Key {
            code: KeyCode::Char('7'),
            modifiers: KeyModifiers::CONTROL,
            label: "",
            command: Preview,
        });
        keys
    })
}

pub(crate) fn footer(enter: &str) -> String {
    visible_footer(enter, false)
}

fn exact_annotation(row: &Candidate) -> bool {
    matches!(polylogue_model::Reference::parse(&row.reference),Ok(polylogue_model::Reference::Annotation(r)) if r.revision.is_some())
}

fn visible_footer(enter: &str, judging: bool) -> String {
    keys()
        .iter()
        .filter(|key| {
            !key.label.is_empty() && (judging || !matches!(key.command, Command::Judge(_)))
        })
        .map(|key| {
            if matches!(key.command, Command::Enter) {
                format!(
                    "Enter {}",
                    if enter.is_empty() {
                        "print references"
                    } else {
                        enter
                    }
                )
            } else {
                key.label.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join(" · ")
}

/// Dropping a request cancels its future and disconnects its reply. A later
/// result therefore has no path back into the displayed selection.
struct PickerWork<T> {
    task: tokio::task::JoinHandle<()>,
    reply: mpsc::Receiver<Result<T>>,
}
impl<T: Send + 'static> PickerWork<T> {
    fn start(
        runtime: &tokio::runtime::Runtime,
        work: impl Future<Output = Result<T>> + Send + 'static,
    ) -> Self {
        let (send, reply) = mpsc::channel();
        let task = runtime.spawn(async move {
            // A newer query cancels its predecessor by dropping the receiver.
            send.send(work.await).ok();
        });
        Self { task, reply }
    }
    fn take(&self) -> Option<Result<T>> {
        match self.reply.try_recv() {
            Ok(reply) => Some(reply),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => Some(Err(Failure::internal(
                "picker request ended without a reply",
            ))),
        }
    }
}
impl<T> Drop for PickerWork<T> {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Which row a page highlights when it arrives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Highlight {
    First,
    Last,
}

/// The page of rows the picker is on. Only a loaded page has rows, a
/// highlighted row and a place in the terminal's row list.
enum CurrentPage {
    /// The page was asked for and has not arrived. Replacing this value drops
    /// the request, and with it the highlight chosen for that request.
    Loading {
        request: PickerWork<Page>,
        highlight: Highlight,
    },
    Loaded {
        page: Page,
        highlighted: usize,
        /// The first row drawn.
        top: usize,
    },
    /// The request failed; the text says why.
    Failed(String),
}
impl CurrentPage {
    fn loaded(page: Page, highlight: Highlight) -> Self {
        let highlighted = match highlight {
            Highlight::First => 0,
            Highlight::Last => page.rows.len().saturating_sub(1),
        };
        Self::Loaded {
            page,
            highlighted,
            top: 0,
        }
    }
}

/// The preview pane's reading of one row at one width.
enum Overview {
    /// No row is highlighted, or the pane is closed.
    Absent,
    /// Replacing this value drops the request, so its reply is never drawn.
    Loading {
        row: (String, u16),
        request: PickerWork<String>,
    },
    /// The text is the overview, or why there is none.
    Arrived { row: (String, u16), text: String },
}
impl Overview {
    fn row(&self) -> Option<&(String, u16)> {
        match self {
            Self::Absent => None,
            Self::Loading { row, .. } | Self::Arrived { row, .. } => Some(row),
        }
    }
    fn text(&self) -> &str {
        match self {
            Self::Arrived { text, .. } => text,
            Self::Absent | Self::Loading { .. } => "",
        }
    }
    /// Takes the reply once it is in; true when the pane changed.
    fn settle(&mut self) -> bool {
        let Self::Loading { row, request } = self else {
            return false;
        };
        let Some(reply) = request.take() else {
            return false;
        };
        *self = Self::Arrived {
            row: row.clone(),
            text: reply.unwrap_or_else(|error| error.message.clone()),
        };
        true
    }
}

/// Resume and local ranks have forward-only cursors. A cursor can include
/// a whole admitted call, so keep the path back in an anonymous file, with
/// one trailing length per entry for reverse traversal.
#[derive(Default)]
struct BackPages(Option<std::fs::File>);

impl BackPages {
    fn push(&mut self, cursor: &Cursor) -> std::io::Result<()> {
        use std::io::Write;
        if self.0.is_none() {
            self.0 = Some(tempfile::tempfile()?);
        }
        let file = self.0.as_mut().expect("opened history");
        let bytes = serde_json::to_vec(cursor)?;
        file.write_all(&bytes)?;
        file.write_all(&(bytes.len() as u64).to_le_bytes())
    }

    fn pop(&mut self) -> std::io::Result<Option<Cursor>> {
        use std::io::{Read, Seek, SeekFrom};
        let Some(file) = &mut self.0 else {
            return Ok(None);
        };
        if file.stream_position()? == 0 {
            return Ok(None);
        }
        let end = file.seek(SeekFrom::Current(-8))?;
        let mut length = [0; 8];
        file.read_exact(&mut length)?;
        let size = u64::from_le_bytes(length);
        let start = end
            .checked_sub(size)
            .ok_or_else(|| std::io::Error::other("invalid picker history"))?;
        file.seek(SeekFrom::Start(start))?;
        let cursor = serde_json::from_reader(std::io::BufReader::new((&mut *file).take(size)))?;
        file.seek(SeekFrom::Start(start))?;
        Ok(Some(cursor))
    }
}

struct State {
    selection: String,
    mode: Mode,
    fuzzy: String,
    query: String,
    caret: usize,
    page: CurrentPage,
    cursor: Option<Cursor>,
    back: BackPages,
    marked: Vec<(usize, String)>,
    judgments: Vec<String>,
    preview: bool,
    overview: Overview,
    /// Why the last action failed.
    message: String,
    shown: (String, Vec<Candidate>),
}
impl State {
    /// The picker opens on a loaded page, read at `cursor`.
    fn new(selection: String, cursor: Option<Cursor>, page: Page) -> Self {
        Self {
            query: selection.clone(),
            caret: 0,
            selection,
            mode: Mode::Fuzzy,
            fuzzy: String::new(),
            page: CurrentPage::loaded(page, Highlight::First),
            cursor,
            back: BackPages::default(),
            marked: Vec::new(),
            judgments: Vec::new(),
            preview: true,
            overview: Overview::Absent,
            message: String::new(),
            shown: (String::new(), vec![]),
        }
    }
    fn text(&self) -> &str {
        match self.mode {
            Mode::Fuzzy => &self.fuzzy,
            Mode::Query => &self.query,
        }
    }
    fn text_mut(&mut self) -> &mut String {
        match self.mode {
            Mode::Fuzzy => &mut self.fuzzy,
            Mode::Query => &mut self.query,
        }
    }
    /// The selection text the current mode asks for.
    fn selection(&self) -> &str {
        match self.mode {
            Mode::Fuzzy => &self.selection,
            Mode::Query => &self.query,
        }
    }

    fn request(&self) -> PageRequest {
        PageRequest {
            selection: self.selection().to_owned(),
            fuzzy: (self.mode == Mode::Fuzzy).then(|| self.fuzzy.clone()),
            cursor: self.cursor.clone(),
        }
    }
    fn highlighted(&self) -> Option<&Candidate> {
        match &self.page {
            CurrentPage::Loaded {
                page, highlighted, ..
            } => page.rows.get(*highlighted),
            CurrentPage::Loading { .. } | CurrentPage::Failed(_) => None,
        }
    }
    fn chosen(&self) -> Vec<(usize, String)> {
        if self.highlighted().is_none() {
            return Vec::new();
        }
        if self.marked.is_empty() {
            self.highlighted()
                .map(|row| vec![(row.ordinal, row.reference.clone())])
                .unwrap_or_default()
        } else {
            self.marked.clone()
        }
    }
    fn start_page<S: Source>(
        &self,
        source: Arc<S>,
        runtime: &tokio::runtime::Runtime,
    ) -> PickerWork<Page> {
        let request = self.request();
        PickerWork::start(runtime, async move { source.page(request).await })
    }

    // The page's transitions: `load` from any state to loading, `settle` from
    // loading to loaded or failed. `restart` and `move_row` decide which page
    // to load and call `load`.

    /// Asks for the page at the current cursor, in place of whatever was shown
    /// or on its way.
    fn load<S: Source>(
        &mut self,
        source: &Arc<S>,
        runtime: &tokio::runtime::Runtime,
        highlight: Highlight,
    ) {
        self.overview = Overview::Absent;
        self.page = CurrentPage::Loading {
            request: self.start_page(source.clone(), runtime),
            highlight,
        };
    }
    /// Takes the reply once it is in; true when the page changed.
    fn settle(&mut self) -> bool {
        let CurrentPage::Loading { request, highlight } = &self.page else {
            return false;
        };
        let Some(reply) = request.take() else {
            return false;
        };
        self.page = match reply {
            Ok(page) => CurrentPage::loaded(page, *highlight),
            Err(error) => {
                self.marked.clear();
                CurrentPage::Failed(error.message.clone())
            }
        };
        self.message.clear();
        self.overview = Overview::Absent;
        true
    }
    /// A changed filter, query or mode starts again from the first page.
    fn restart<S: Source>(&mut self, source: &Arc<S>, runtime: &tokio::runtime::Runtime) {
        self.cursor = None;
        self.back = BackPages::default();
        self.marked.clear();
        self.message.clear();
        self.load(source, runtime, Highlight::First);
    }
    /// Moves the highlight within a loaded page, or loads the page past its
    /// edge. The earlier page can be asked for from any state.
    fn move_row<S: Source>(
        &mut self,
        next: bool,
        source: &Arc<S>,
        runtime: &tokio::runtime::Runtime,
    ) -> Result<()> {
        self.overview = Overview::Absent;
        let later = match &mut self.page {
            CurrentPage::Loaded {
                page, highlighted, ..
            } => {
                if next && *highlighted + 1 < page.rows.len() {
                    *highlighted += 1;
                    return Ok(());
                }
                if !next && *highlighted > 0 {
                    *highlighted -= 1;
                    return Ok(());
                }
                page.next.clone()
            }
            CurrentPage::Loading { .. } | CurrentPage::Failed(_) => None,
        };
        if next {
            let Some(cursor) = later else { return Ok(()) };
            if let Some(current) = &self.cursor {
                self.back.push(current).map_err(Failure::io)?;
            }
            self.cursor = Some(cursor);
            self.load(source, runtime, Highlight::First);
        } else if self.cursor.is_some() {
            self.cursor = self.back.pop().map_err(Failure::io)?;
            self.load(source, runtime, Highlight::Last);
        }
        Ok(())
    }
}

fn run<S: Source>(
    source: Arc<S>,
    options: Options,
    page: Page,
    screen: &mut Screen,
) -> Result<Choice> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .map_err(Failure::io)?;
    let selection = options.selection.clone();
    if page.rows.is_empty() {
        if page.incomplete {
            return Err(Failure::not_yet_available(
                "the picker received incomplete rows",
            ));
        }
        return Ok(Choice::Empty);
    }
    if page.singleton() {
        return Ok(Choice::Selected(vec![(
            page.rows[0].ordinal,
            page.rows[0].reference.clone(),
        )]));
    }
    if !screen.is_terminal() {
        let candidates = page
            .rows
            .iter()
            .map(|row| {
                format!(
                    "{}  {}  {}\n{} {}",
                    row.reference,
                    row.description,
                    row.title,
                    polylogue_render::commands::shell_line([&row.reference]),
                    if options.enter.is_empty() {
                        "read"
                    } else {
                        &options.enter
                    }
                )
            })
            .collect();
        let mut failure = Failure::new(
            polylogue_model::Code::Ambiguous,
            "choose a reference from the candidates; the picker needs terminal input and output",
        );
        failure.error = failure.error.with_candidates(candidates);
        return Err(failure);
    }
    let mut state = State::new(selection, None, page);
    screen.enter()?;
    let result = interact(source, &options, screen, &runtime, &mut state);
    let restored = screen.leave();
    restored?;
    if !state.judgments.is_empty() {
        screen.print(&state.judgments)?;
    }
    result
}

fn interact<S: Source>(
    source: Arc<S>,
    options: &Options,
    screen: &mut Screen,
    runtime: &tokio::runtime::Runtime,
    state: &mut State,
) -> Result<Choice> {
    let mut dirty = true;
    loop {
        dirty |= state.settle();
        let (width, height) = screen.size()?;
        let wanted = state
            .highlighted()
            .filter(|_| state.preview)
            .map(|row| (row.reference.clone(), width.saturating_sub(1)));
        if wanted.as_ref() != state.overview.row() {
            state.overview = match wanted {
                Some(row) => Overview::Loading {
                    request: start_overview(source.clone(), runtime, row.clone()),
                    row,
                },
                None => Overview::Absent,
            };
            dirty = true;
        }
        dirty |= state.overview.settle();
        if dirty {
            draw(&*source, options, screen, state, width, height)?;
            dirty = false;
        }
        if !event::poll(FRAME).map_err(Failure::io)? {
            continue;
        }
        let event = event::read().map_err(Failure::io)?;
        let key = match event {
            Event::Resize(_, _) => {
                state.overview = Overview::Absent;
                dirty = true;
                continue;
            }
            Event::Paste(text) => {
                state.insert(&text);
                state.restart(&source, runtime);
                dirty = true;
                continue;
            }
            Event::Key(key) if key.kind != KeyEventKind::Release => key,
            _ => continue,
        };
        dirty = true;
        let command = keys()
            .iter()
            .find(|binding| binding.code == key.code && binding.modifiers == key.modifiers)
            .map(|binding| binding.command);
        match command {
            Some(Command::Cancel) => return Ok(Choice::Cancelled),
            Some(Command::Enter) => {
                let chosen = state.chosen();
                if !chosen.is_empty() {
                    return Ok(Choice::Selected(chosen));
                }
            }
            Some(Command::Next | Command::Previous) => {
                state.move_row(matches!(command, Some(Command::Next)), &source, runtime)?;
            }
            Some(Command::Judge(action)) => {
                if let Some(row) = state.highlighted().filter(|row| exact_annotation(row)) {
                    match source.judge(&row.reference, action) {
                        Ok(reply) => {
                            state.judgments.extend(reply.lines().map(str::to_owned));
                            state.message.clear();
                            state.move_row(true, &source, runtime)?;
                        }
                        Err(error) => state.message = error.message.clone(),
                    }
                }
            }
            Some(Command::Mark) => {
                if let Some(row) = state.highlighted().cloned() {
                    if let Some(index) = state.marked.iter().position(|(ordinal, reference)| {
                        *ordinal == row.ordinal && reference == &row.reference
                    }) {
                        state.marked.remove(index);
                    } else {
                        if !options.multiple {
                            state.marked.clear();
                        }
                        state.marked.push((row.ordinal, row.reference));
                    }
                    state.move_row(true, &source, runtime)?;
                }
            }
            Some(Command::Mode) => {
                state.mode = match state.mode {
                    Mode::Fuzzy => Mode::Query,
                    Mode::Query => Mode::Fuzzy,
                };
                state.caret = state.text().len();
                state.restart(&source, runtime);
            }
            Some(Command::Preview) => {
                state.preview = !state.preview;
            }
            Some(Command::Read) => {
                if let Some(row) = state.highlighted() {
                    let reference = row.reference.clone();
                    state.overview = Overview::Absent;
                    screen.leave()?;
                    let result = source.read(&reference);
                    screen.enter()?;
                    if let Err(error) = result {
                        state.message = error.message.clone();
                    }
                }
            }
            Some(Command::Print) => {
                if let Some(row) = state.highlighted() {
                    screen.print(std::slice::from_ref(&row.reference))?;
                }
            }
            None if state.edit(key) => state.restart(&source, runtime),
            None => {}
        }
    }
}

fn start_overview<S: Source>(
    source: Arc<S>,
    runtime: &tokio::runtime::Runtime,
    (reference, width): (String, u16),
) -> PickerWork<String> {
    PickerWork::start(runtime, async move {
        let request = PreviewRequest {
            reference,
            width,
            deadline: PREVIEW_DEADLINE,
        };
        tokio::time::timeout(PREVIEW_DEADLINE, source.preview(request))
            .await
            .map_err(|elapsed| {
                Failure::deadline_exceeded(format!(
                    "overview exceeded its {} ms deadline: {elapsed}",
                    PREVIEW_DEADLINE.as_millis()
                ))
            })?
    })
}

impl State {
    fn insert(&mut self, text: &str) {
        let at = self.caret;
        self.text_mut().insert_str(at, text);
        self.caret += text.len();
    }

    /// Byte offset, always on a character boundary. Only mutations rerun the query.
    fn edit(&mut self, key: KeyEvent) -> bool {
        let at = self.caret;
        let before = self.text()[..at]
            .char_indices()
            .next_back()
            .map_or(0, |(i, _)| i);
        let after = self.text()[at..]
            .chars()
            .next()
            .map_or(at, |c| at + c.len_utf8());
        match key.code {
            KeyCode::Left => self.caret = before,
            KeyCode::Right => self.caret = after,
            KeyCode::Home => self.caret = 0,
            KeyCode::End => self.caret = self.text().len(),
            KeyCode::Backspace if at > 0 => {
                self.text_mut().remove(before);
                self.caret = before;
                return true;
            }
            KeyCode::Delete if after > at => {
                self.text_mut().remove(at);
                return true;
            }
            KeyCode::Char('u') if key.modifiers == KeyModifiers::CONTROL => {
                self.caret = 0;
                let changed = !self.text().is_empty();
                self.text_mut().clear();
                return changed;
            }
            KeyCode::Char(c)
                if !key
                    .modifiers
                    .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
            {
                self.insert(c.encode_utf8(&mut [0; 4]));
                return true;
            }
            _ => {}
        }
        false
    }

    fn prompt(&self, width: usize) -> String {
        let (left, right) = self.text().split_at(self.caret);
        let prefix = format!("{} › {}", safe_line(&self.selection), safe_line(left));
        let reversed: String = prefix.chars().rev().collect();
        let visible = polylogue_render::cut(&reversed, width.saturating_sub(3), true);
        let marker = if right.is_empty() && visible == reversed {
            ""
        } else {
            "│"
        };
        format!(
            "{}{marker}{}",
            visible.chars().rev().collect::<String>(),
            safe_line(right)
        )
    }
}

fn wrapped(text: &str, width: usize) -> Vec<String> {
    let mut lines = vec![String::new()];
    for word in text.split_whitespace() {
        let mut word = word;
        while !word.is_empty() {
            let line = lines.last_mut().unwrap();
            if !line.is_empty()
                && polylogue_render::results::display_width(line)
                    + polylogue_render::results::display_width(word)
                    + 1
                    > width
            {
                lines.push(String::new());
                continue;
            }
            let chunk = polylogue_render::cut(word, width.max(4), false);
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(&chunk);
            word = &word[chunk.len()..];
            if !word.is_empty() {
                lines.push(String::new());
            }
        }
    }
    lines
}

fn draw(
    source: &impl Source,
    options: &Options,
    screen: &mut Screen,
    state: &mut State,
    width: u16,
    height: u16,
) -> Result<()> {
    let width = width.saturating_sub(1).max(4) as usize;
    if height < 5 || width < 6 {
        return Err(Failure::bad_request(
            "terminal too small to display picker rows",
        ));
    }
    let labels = if state.highlighted().is_some_and(exact_annotation) {
        visible_footer(&options.enter, true)
    } else {
        footer(&options.enter)
    };
    let mut footer = wrapped(&safe_line(&labels), width);
    footer.truncate(usize::from(height) - 4);
    let available = (height as usize).saturating_sub(footer.len() + 3);
    let preview_lines = if state.preview {
        (available / 2).min(6)
    } else {
        0
    };
    let row_lines = available.saturating_sub(preview_lines).max(1);
    if let CurrentPage::Loaded {
        highlighted, top, ..
    } = &mut state.page
    {
        if *highlighted < *top {
            *top = *highlighted;
        } else if *highlighted >= *top + row_lines {
            *top = *highlighted + 1 - row_lines;
        }
    }
    let selection = state.selection();
    let (shown, highlighted, top, count, message): (&[Candidate], _, _, _, &str) = match &state.page
    {
        CurrentPage::Loaded {
            page,
            highlighted,
            top,
        } => {
            let shown =
                &page.rows[(*top).min(page.rows.len())..(*top + row_lines).min(page.rows.len())];
            let count = page
                .count
                .map_or_else(|| "?".into(), |count| count.to_string());
            (
                shown,
                Some(*highlighted),
                *top,
                if page.incomplete {
                    format!("{count} rows (incomplete)")
                } else {
                    format!("{count} rows")
                },
                &state.message,
            )
        }
        CurrentPage::Loading { .. } => (&[], None, 0, "loading".into(), &state.message),
        CurrentPage::Failed(why) => (&[], None, 0, "failed".into(), why),
    };
    let mut lines = vec![format!(
        "{} [{}] → {}",
        state.prompt(width),
        if state.mode == Mode::Fuzzy {
            "fuzzy"
        } else {
            "query"
        },
        count
    )];
    for (index, row) in shown.iter().enumerate() {
        let marker = format!(
            "{}{} {} ",
            if highlighted == Some(top + index) {
                "›"
            } else {
                " "
            },
            if state
                .marked
                .iter()
                .any(|(ordinal, target)| *ordinal == row.ordinal && target == &row.reference)
            {
                "*"
            } else {
                " "
            },
            index + 1,
        );
        let label = if row.reference.starts_with("session:") {
            use polylogue_render::results::conversation::{compact, title};
            let facts = [row.repository.as_str(), row.description.as_str()]
                .into_iter()
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join("  ");
            compact(
                title(&row.title, &row.first_prompt),
                &facts,
                width.saturating_sub(polylogue_render::results::display_width(&marker)),
            )
        } else {
            let name = if row.title.is_empty() {
                &row.reference
            } else {
                &row.title
            };
            format!(
                "{}  {}  {}",
                safe_line(name),
                safe_line(&row.repository),
                safe_line(&row.description)
            )
        };
        lines.push(format!("{marker}{label}"));
    }
    while lines.len() < row_lines + 1 {
        lines.push(String::new());
    }
    if preview_lines > 0 {
        lines.push("─ preview ─".into());
        lines.extend(
            state
                .overview
                .text()
                .split('\n')
                .take(preview_lines.saturating_sub(1))
                .map(safe_line),
        );
        while lines.len() < row_lines + preview_lines + 1 {
            lines.push(String::new());
        }
    }
    lines.push(safe_line(message));
    lines.extend(footer);
    if let Err(error) = screen.draw(&lines) {
        source.shown(selection, &[])?;
        return Err(error);
    }
    if matches!(state.page, CurrentPage::Loaded { .. })
        && (state.shown.0 != selection || state.shown.1 != shown)
    {
        source.shown(selection, shown)?;
        state.shown = (selection.to_owned(), shown.to_vec());
    }
    Ok(())
}

#[cfg(test)]
mod tests;
