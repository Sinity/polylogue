//! The links view: every session linked to the session asked about, as a tree from the
//! proven root or the known parents of its recorded ancestry, paged from a depth-first walk.
//! A cycle entry is a display position; each node keeps its typed root issue.
//!
//! The walk shows each node once, at the first link that reaches it; a later
//! link to a node already shown is a cross-link, and `reference` links are
//! cross-links that never join the tree. Only link rows are read. A page
//! starts from a [`LinksPlace`]: the nodes being walked, with how many of
//! each one's tree links were taken, and the nodes before the place that
//! more than one link reaches. That is everything the walk needs to go on
//! or to go back, so a page reads the links of its own nodes and of the
//! nodes above them, never of the nodes before it.
use super::ReadRequest;
use crate::{Error, ReadServices};
use polylogue_model::{SessionId, read::*};
use polylogue_store::{Reader, lineage::SessionLink};
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

struct Frame {
    session: Option<String>,
    links: Vec<SessionLink>,
    taken: usize,
}

/// One step of the walk.
enum WalkStep {
    Node {
        session: String,
        /// The node whose link reached it, with that link's kind and reason.
        joined: Option<SessionLink>,
        references: Vec<SessionLink>,
        parents: Vec<SessionLink>,
    },
    /// A tree link to a node already shown.
    Cross { link: SessionLink },
}

struct Walk<'r, 'a> {
    reader: &'r Reader<'a>,
    frames: Vec<Frame>,
    /// Nodes more than one link reaches, shown before the place, with the
    /// parent and slot of the link that showed them.
    shown: BTreeMap<String, (Option<String>, usize)>,
    before: u64,
    starts: HashSet<String>,
}

fn links_changed() -> Error {
    Error::stale_cursor("the session links changed since this page was issued")
}

/// A node's tree links and its `reference` links, in stored order.
fn links_of(
    reader: &Reader<'_>,
    session: &str,
) -> Result<(Vec<SessionLink>, Vec<SessionLink>), Error> {
    let Ok(id) = SessionId::parse(session) else {
        return Ok((Vec::new(), Vec::new()));
    };
    let mut tree = Vec::new();
    let mut references = Vec::new();
    for link in reader.child_links(&id)? {
        if link.is_reference() {
            references.push(link);
        } else {
            tree.push(link);
        }
    }
    Ok((tree, references))
}

/// Recorded structural parents, including alternative coordinates.
fn structural_parents(reader: &Reader<'_>, session: &str) -> Result<Vec<SessionLink>, Error> {
    Ok(match SessionId::parse(session) {
        Ok(id) => reader
            .parent_links(&id)?
            .into_iter()
            .filter(|link| !link.is_reference())
            .collect(),
        Err(_) => Vec::new(),
    })
}

impl<'r, 'a> Walk<'r, 'a> {
    fn start(reader: &'r Reader<'a>, entries: Vec<String>) -> Self {
        let starts = entries.iter().cloned().collect();
        let links = entries
            .into_iter()
            .map(|child| SessionLink {
                parent: String::new(),
                child,
                kind: String::new(),
                reason: None,
                copies_prefix: false,
                branch_point: None,
                spawning_call: None,
            })
            .collect();
        Self {
            reader,
            frames: vec![Frame {
                session: None,
                links,
                taken: 0,
            }],
            shown: BTreeMap::new(),
            before: 0,
            starts,
        }
    }

    /// The walk at `place`, reading the links of the nodes it holds. A place
    /// whose links changed since it was issued is stale.
    fn resume(
        reader: &'r Reader<'a>,
        starts: Vec<String>,
        place: &LinksPlace,
    ) -> Result<Self, Error> {
        let mut walk = Self::start(reader, starts);
        let mut frames = place.frames.iter();
        let top = frames
            .next()
            .filter(|top| top.session.is_none())
            .ok_or_else(links_changed)?;
        walk.frames[0].taken = top.taken as usize;
        for frame in frames {
            let session = frame.session.clone().ok_or_else(links_changed)?;
            let above = walk.frames.last().expect("the walk's top");
            let reached = above
                .taken
                .checked_sub(1)
                .and_then(|slot| above.links.get(slot))
                .is_some_and(|link| link.child == session);
            if !reached {
                return Err(links_changed());
            }
            let (links, _) = links_of(reader, &session)?;
            walk.frames.push(Frame {
                session: Some(session),
                links,
                taken: frame.taken as usize,
            });
        }
        if walk
            .frames
            .iter()
            .any(|frame| frame.taken > frame.links.len())
        {
            return Err(links_changed());
        }
        walk.shown = place
            .shown
            .iter()
            .map(|shown| {
                (
                    shown.session.clone(),
                    (shown.parent.clone(), shown.slot as usize),
                )
            })
            .collect();
        walk.before = place.before;
        Ok(walk)
    }

    fn place(&self) -> LinksPlace {
        LinksPlace {
            before: self.before,
            frames: self
                .frames
                .iter()
                .map(|frame| LinksFrame {
                    session: frame.session.clone(),
                    taken: frame.taken as u32,
                })
                .collect(),
            shown: self
                .shown
                .iter()
                .map(|(session, (parent, slot))| LinksShown {
                    session: session.clone(),
                    parent: parent.clone(),
                    slot: *slot as u32,
                })
                .collect(),
        }
    }

    /// The next step, or `None` at the end of the walk.
    fn forward(&mut self) -> Result<Option<WalkStep>, Error> {
        loop {
            let Some(top) = self.frames.last_mut() else {
                return Ok(None);
            };
            if top.taken == top.links.len() {
                if self.frames.len() == 1 {
                    return Ok(None);
                }
                self.frames.pop();
                continue;
            }
            let slot = top.taken;
            let link = top.links[slot].clone();
            top.taken += 1;
            let parent = top.session.clone();
            if self.shown.contains_key(&link.child) {
                if parent.is_none() {
                    continue;
                }
                return Ok(Some(WalkStep::Cross { link }));
            }
            let (links, references) = links_of(self.reader, &link.child)?;
            // A starting position is a virtual incoming link for deduplication.
            let parents = structural_parents(self.reader, &link.child)?;
            let reaching = parents.len() + usize::from(self.starts.contains(&link.child));
            if reaching > 1 {
                self.shown
                    .insert(link.child.clone(), (parent.clone(), slot));
            }
            self.frames.push(Frame {
                session: Some(link.child.clone()),
                links,
                taken: 0,
            });
            self.before += 1;
            return Ok(Some(WalkStep::Node {
                session: link.child.clone(),
                joined: parent.map(|_| link),
                references,
                parents,
            }));
        }
    }

    /// The step before the place, or `None` at the start of the walk.
    fn backward(&mut self) -> Result<Option<WalkStep>, Error> {
        loop {
            let depth = self.frames.len();
            let top = self.frames.last_mut().expect("the walk's top");
            if top.taken == 0 {
                if depth == 1 {
                    return Ok(None);
                }
                let frame = self.frames.pop().expect("a node's frame");
                let session = frame.session.expect("a node's session");
                let above = self.frames.last_mut().expect("the walk's top");
                above.taken -= 1;
                let link = above.links[above.taken].clone();
                let parent = above.session.clone();
                self.shown.remove(&session);
                self.before -= 1;
                let (_, references) = links_of(self.reader, &session)?;
                let parents = structural_parents(self.reader, &session)?;
                return Ok(Some(WalkStep::Node {
                    session,
                    joined: parent.map(|_| link),
                    references,
                    parents,
                }));
            }
            let slot = top.taken - 1;
            let link = top.links[slot].clone();
            let parent = top.session.clone();
            // A node reached more than once is shown at the link recorded
            // with it; any other link to it is a cross-link.
            let showed = self
                .shown
                .get(&link.child)
                .is_none_or(|(by, at)| *by == parent && *at == slot);
            if !showed {
                top.taken = slot;
                if parent.is_none() {
                    continue;
                }
                return Ok(Some(WalkStep::Cross { link }));
            }
            // Its subtree ends just before here: go back from its end.
            let (links, _) = links_of(self.reader, &link.child)?;
            let taken = links.len();
            self.frames.push(Frame {
                session: Some(link.child),
                links,
                taken,
            });
        }
    }
}

/// The items of one step.
fn items(reader: &Reader<'_>, seed: &SessionId, step: &WalkStep) -> Result<Vec<ReadItem>, Error> {
    let edge = |link: &SessionLink, cross| ReadItem {
        source: Source::record(format!("session:{}", link.parent)),
        kind: ItemKind::Card {
            card: Box::new(Card::LinkEdge {
                from: format!("session:{}", link.parent),
                to: format!("session:{}", link.child),
                relation: link.kind.clone(),
                reason: link.reason.clone(),
                cross_link: cross,
                branch_point: link
                    .branch_point
                    .as_ref()
                    .map(|at| polylogue_model::message_reference(&at.to_string())),
                spawning_call: link.spawning_call.clone(),
                copies_prefix: link.copies_prefix,
            }),
        },
    };
    let (session, joined, references, parents) = match step {
        WalkStep::Cross { link } => return Ok(vec![edge(link, true)]),
        WalkStep::Node {
            session,
            joined,
            references,
            parents,
        } => (session, joined, references, parents),
    };
    let reference = format!("session:{session}");
    let id = SessionId::parse(session).ok();
    let stored = match &id {
        Some(id) => reader.session(id)?.is_some(),
        None => false,
    };
    fn missing<T>() -> ValueState<T> {
        ValueState::Unavailable {
            reason: "not in the archive".into(),
        }
    }
    let (title, own) = match &id {
        Some(id) if stored => (
            reader
                .display_title(id)?
                .map(ValueState::known)
                .unwrap_or_default(),
            reader
                .own_message_count(id)?
                .map_or(ValueState::Unknown { reason: None }, ValueState::known),
        ),
        _ => (missing(), missing()),
    };
    let mut out = vec![ReadItem {
        source: Source::record(&reference),
        kind: ItemKind::Card {
            card: Box::new(Card::LinkNode {
                reference: reference.clone(),
                title,
                lineage: id
                    .as_ref()
                    .map(|id| reader.lineage_root(id))
                    .transpose()?
                    .flatten()
                    .map(Box::new),
                parents: parents
                    .iter()
                    .map(|link| format!("session:{}", link.parent))
                    .collect::<std::collections::BTreeSet<_>>()
                    .into_iter()
                    .collect(),
                own_messages: own,
                inherited_messages: ValueState::Unknown { reason: None },
                own_cost: ValueState::Unknown { reason: None },
                tree_cost: ValueState::Unknown { reason: None },
                asked: *session == seed.to_string(),
                open: None,
            }),
        },
    }];
    // The tree link that reached the node, then its `reference` links.
    if let Some(link) = joined {
        out.push(edge(link, false));
    }
    for link in references {
        out.push(edge(link, true));
    }
    Ok(out)
}

/// Each step of the walk from its place in `direction`, with its items and
/// the walk's place after it, while `each` takes them. True when the walk reached its end.
fn walk_items(
    reader: &Reader<'_>,
    seed: &SessionId,
    walk: &mut Walk<'_, '_>,
    direction: ReadDirection,
    mut each: impl FnMut(&WalkStep, Vec<ReadItem>, LinksPlace) -> Result<bool, Error>,
) -> Result<bool, Error> {
    loop {
        let step = match direction {
            ReadDirection::Before => walk.backward()?,
            _ => walk.forward()?,
        };
        let Some(step) = step else {
            return Ok(true);
        };
        if !each(&step, items(reader, seed, &step)?, walk.place())? {
            return Ok(false);
        }
    }
}

/// The starting sessions of the links tree of `seed`.
fn starts(reader: &Reader<'_>, seed: &SessionId) -> Result<Vec<String>, Error> {
    Ok(reader
        .lineage_starting_sessions(seed)?
        .into_iter()
        .map(|id| id.to_string())
        .collect())
}

/// The encoded bytes and estimated tokens of a step's items.
fn encoded_size(items: &[ReadItem]) -> (usize, u64) {
    items
        .iter()
        .map(|item| {
            serde_json::to_string(item)
                .map_or((0, 0), |text| (text.len(), estimate_tokens(&text) as u64))
        })
        .fold((0, 0), |(bytes, tokens), (b, t)| (bytes + b, tokens + t))
}

pub(super) fn page(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    request: &ReadRequest,
    operation: &Arc<crate::operation::Context>,
    scope: super::session::Scope,
) -> Result<ReadPage, Error> {
    let ReadRequest {
        target,
        options,
        cursor,
        ..
    } = request;
    let (format, limits, digest) = super::page_terms(request);
    let key = super::cursor_seal(reader)?;
    let graph_version = reader.lineage_version()?;
    let seed = &scope.session;
    let starts = starts(reader, seed)?;
    let (mut walk, direction) = match cursor.as_deref() {
        None => (Walk::start(reader, starts), ReadDirection::After),
        Some(text) => {
            let opened = PageCursor::open(text, &key).map_err(super::cursor_failure)?;
            opened
                .check(target, &digest)
                .map_err(super::cursor_failure)?;
            if opened.rewritten(&graph_version) {
                return Err(links_changed());
            }
            let PagePosition::Links { place } = &opened.position else {
                return Err(Error::invalid_query(
                    "the cursor names no place in a links walk",
                ));
            };
            if opened.direction == ReadDirection::Past {
                return Err(Error::invalid_query(
                    "a links reading continues forward or backward only",
                ));
            }
            (Walk::resume(reader, starts, place)?, opened.direction)
        }
    };
    let mut header = super::session::header(reader, seed, target, options, operation)?;
    header.figures = super::session::figures(reader, seed, options, operation)?;
    let mut used = serde_json::to_vec(&header).map_or(0, |bytes| bytes.len());
    let mut tokens = 0;
    // The steps of the page in walk order, and the places it starts and ends.
    let mut steps: Vec<Vec<ReadItem>> = Vec::new();
    let mut nodes = 0;
    let page_start = walk.place();
    let mut reached = page_start.clone();
    let ended = walk_items(
        reader,
        seed,
        &mut walk,
        direction,
        |step, step_items, place| {
            let node = matches!(step, WalkStep::Node { .. });
            let (size, cost) = encoded_size(&step_items);
            if !steps.is_empty()
                && (used + size > limits.bytes.get()
                    || tokens + cost > limits.tokens.get()
                    || (node && nodes >= limits.items.get()))
            {
                return Ok(false);
            }
            used += size;
            tokens += cost;
            nodes += usize::from(node);
            steps.push(step_items);
            reached = place;
            Ok(true)
        },
    )?;
    let (start, end, done) = match direction {
        ReadDirection::Before => {
            steps.reverse();
            (reached, page_start, false)
        }
        _ => (page_start, reached, ended),
    };
    let items: Vec<ReadItem> = steps.into_iter().flatten().collect();
    let call = |place: &LinksPlace, direction: ReadDirection| -> Result<ReadyCall, Error> {
        let next = PageCursor {
            session_read: None,
            target: target.clone(),
            digest: digest.clone(),
            alternates: request.alternates.clone(),
            versions: graph_version,
            position: PagePosition::Links {
                place: place.clone(),
            },
            direction,
        };
        super::next_call(
            services,
            request,
            next.seal(&key),
            super::deadline(operation),
        )
    };
    let footer = ReadFooter {
        estimator: Some(TOKEN_ESTIMATOR.into()),
        next: (!done)
            .then(|| call(&end, ReadDirection::After))
            .transpose()?,
        previous: (start.before > 0)
            .then(|| call(&start, ReadDirection::Before))
            .transpose()?,
        position: Some(start.before),
        shown: items.len() as u64,
        // The total is known once the walk has reached its end.
        count: if done {
            ValueState::known(end.before)
        } else {
            ValueState::Unknown {
                reason: Some("counted when the walk reaches its end".into()),
            }
        },
        ..ReadFooter::default()
    };
    let snapshot = ReadPageSnapshot {
        query: target.clone(),
        ran_at: operation.invocation().at,
        read_position: reader.read_position()?,
        missing: services.missing(reader)?,
        incomplete: Vec::new(),
    };
    Ok(ReadPage {
        format,
        snapshot,
        document: ReadDocument {
            header,
            items,
            footer,
        },
    })
}

/// The whole links tree as a stream, walked once from its start.
pub(super) fn stream(
    reader: &Reader<'_>,
    _services: &impl ReadServices,
    request: &ReadRequest,
    operation: &Arc<crate::operation::Context>,
    scope: super::session::Scope,
    snapshot: polylogue_model::bundle::ReadSnapshot,
    output: &mut dyn std::io::Write,
) -> Result<ReadFooter, Error> {
    let seed = &scope.session;
    let mut walk = Walk::start(reader, starts(reader, seed)?);
    let mut header =
        super::session::header(reader, seed, &request.target, &request.options, operation)?;
    header.figures = super::session::figures(reader, seed, &request.options, operation)?;
    header.snapshot = Some(Box::new(snapshot));
    header.options = Some(Box::new(request.options.clone()));
    let token = reader.scope_token();
    let check = || {
        token.check()?;
        reader.check()?;
        Ok(())
    };
    let mut stream = super::output::Stream::begin(output, &check, &header)?;
    // Each stored node's session record and its link records go out once,
    // before the node's items.
    let mut sent = HashSet::new();
    walk_items(
        reader,
        seed,
        &mut walk,
        ReadDirection::After,
        |step, items, _| {
            if let WalkStep::Node { session, .. } = step
                && let Ok(id) = SessionId::parse(session)
                && reader.session(&id)?.is_some()
            {
                let mut originals = vec![super::records::session_record(reader, &id)?];
                originals.extend(super::records::link_records(reader, &id)?);
                for record in originals {
                    let reference = record.reference().unwrap_or_default().to_owned();
                    if sent.insert(reference) {
                        stream.record(&ReadRecord::Original {
                            record: Box::new(record),
                            parts: vec![],
                        })?;
                    }
                }
            }
            for item in items {
                stream.record(&ReadRecord::Presentation {
                    parts: vec![ReadPart::Item(item)],
                })?;
            }
            Ok(true)
        },
    )?;
    check()?;
    stream.finish(ReadFooter::default())
}
