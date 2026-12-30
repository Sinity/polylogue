//! One row walk in either direction, with record coordinates independent of layout.
use super::*;
use polylogue_store::selection::SelectionRow;

pub(super) enum Rows<'a> {
    Selection(&'a CompiledTarget<'a>),
    Object(&'a ReadRecord, ReadRecordKind),
}

impl Rows<'_> {
    pub(crate) fn history(&self) -> Option<&crate::saved_query::SavedQuery> {
        match self {
            Self::Selection(compiled) => compiled.history,
            _ => None,
        }
    }
}

pub(super) struct RowStart {
    pub history_seed: Option<polylogue_model::BlobHash>,
    pub row: Option<OrderPosition>,
    pub place: Option<ItemPlace>,
    /// Where a row read as a session resumes, and its accepted start.
    pub within: Option<Box<PagePosition>>,
    pub session_read: Option<SessionRead>,
    pub direction: ReadDirection,
}

impl RowStart {
    pub(super) fn first(history_seed: Option<polylogue_model::BlobHash>) -> Self {
        Self {
            history_seed,
            row: None,
            place: None,
            within: None,
            session_read: None,
            direction: ReadDirection::After,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn visit_rows(
    reader: &Reader<'_>,
    rows: &Rows<'_>,
    services: &impl ReadServices,
    request: &ReadRequest,
    operation: &Arc<Context>,
    object_facts: Option<&LayoutFacts>,
    start: &RowStart,
    places: &mut Places,
    footer: &mut ReadFooter,
    emit: &mut EmitRecord<'_>,
) -> Result<(), Error> {
    if start.direction == ReadDirection::Past {
        return Err(Error::invalid_query(
            "a row reading continues forward or backward only",
        ));
    }
    let rendering = &Rendering {
        assess_method: &|method| services.assess_method(reader, operation, method),
        check_claim: &|check| services.check_claim(reader, operation, check),
        ready_attachment: &|at| services.attachment_call(reader, at),
        request,
        operation,
        page: request.delivery == ReadDelivery::Page,
        object_facts,
        history_seed: start.history_seed,
    };
    let backwards = start.direction == ReadDirection::Before;
    let (selection, history) = match rows {
        Rows::Selection(compiled) => (compiled.selection, compiled.history),
        Rows::Object(record, kind) => {
            let at = SelectionLocator {
                row: start.place.map_or(0, |place| place.selection.row),
                record: ReadRecordLocator {
                    kind: *kind,
                    ordinal: 0,
                },
            };
            if start.place.is_some_and(|place| place.selection != at) {
                return Err(Error::stale_cursor(
                    "the stored record this page continues from changed",
                ));
            }
            if !rendering.page {
                emit(Emission::Record(record, None))?;
                return Ok(());
            }
            let selected = |_: &Source| Ok(false);
            let empty_facts = LayoutFacts::default();
            let layout = layout_facts::Layout {
                attachments: None,
                options: &request.options,
                facts: rendering.object_facts.unwrap_or(&empty_facts),
                selected: &selected,
                ready_attachment: rendering.ready_attachment,
                per_item_source: false,
                backwards,
                page_start: start.place.map(|place| place.item),
            };
            output::emit_record(reader, record, at, &layout, emit)?;
            return Ok(());
        }
    };
    // A page starts in the history only when its cursor names no row.
    let in_history = history.is_some() && start.row.is_none();
    if in_history {
        let history = history.expect("a saved-query prefix");
        if !visit_history(
            reader,
            history,
            rendering,
            start.place,
            places,
            backwards,
            emit,
        )? || backwards
        {
            return Ok(());
        }
    }
    let mut walk = Walk {
        reader,
        selection,
        rendering,
        footer,
        emit,
        places,
        backwards,
        start: (!in_history).then_some(start),
        session: None,
        passed: None,
        current: None,
    };
    let flow = |keep| {
        if keep {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    };
    let from = start.row.as_ref().map_or(
        polylogue_store::read::VisitFrom::First,
        polylogue_store::read::VisitFrom::At,
    );
    let mut first = true;
    let mut found = |row: &SelectionRow| {
        let moved = first
            && start
                .row
                .as_ref()
                .is_some_and(|at| at.values != row.position.values);
        first = false;
        if moved {
            return Err(missing_row(&request.target));
        }
        Ok(())
    };
    let mut keep = true;
    if backwards {
        // The row the page before starts in, with those read together with
        // it, and the row after it.
        selection.visit(reader, from, |row| {
            found(&row)?;
            let next = walk.group(row)?;
            let next = match &mut walk.current {
                Some(own) => own.merge(next, false),
                None => {
                    walk.current = Some(next);
                    None
                }
            };
            let whole =
                next.is_some() || walk.current.as_ref().is_none_or(|own| own.scope.is_none());
            walk.passed = next;
            Ok(flow(!whole))
        })?;
        let row = walk
            .current
            .as_ref()
            .map(|own| own.rows[0].position.clone())
            .ok_or_else(|| missing_row(&request.target))?;
        selection.visit(
            reader,
            polylogue_store::read::VisitFrom::Before(&row),
            |row| {
                keep = walk.take(row)?;
                Ok(flow(keep))
            },
        )?;
    } else {
        if let (Some(row), Some(_)) = (&start.row, &start.within) {
            // The row before can share messages with the one resumed.
            selection.visit(
                reader,
                polylogue_store::read::VisitFrom::Before(row),
                |row| {
                    walk.passed = Some(walk.group(row)?);
                    Ok(ControlFlow::Break(()))
                },
            )?;
        }
        selection.visit(reader, from, |row| {
            found(&row)?;
            keep = walk.take(row)?;
            Ok(flow(keep))
        })?;
        if first && !in_history && start.place.is_some() {
            return Err(missing_row(&request.target));
        }
    }
    keep = keep && walk.advance(None)?;
    if keep
        && backwards
        && let Some(history) = history
    {
        visit_history(
            reader,
            history,
            rendering,
            None,
            walk.places,
            true,
            walk.emit,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn visit_history(
    reader: &Reader<'_>,
    history: &crate::saved_query::SavedQuery,
    rendering: &Rendering<'_>,
    from: Option<ItemPlace>,
    places: &mut Places,
    backwards: bool,
    emit: &mut EmitRecord<'_>,
) -> Result<bool, Error> {
    let seed = rendering
        .history_seed
        .ok_or_else(|| Error::internal("saved-query history has no reading identity"))?;
    let first = from.map_or_else(
        || {
            if backwards {
                history.item_count() - 1
            } else {
                0
            }
        },
        |place| place.selection.record.ordinal as usize,
    );
    if first >= history.item_count()
        || from.is_some_and(|place| place.selection.record.kind != ReadRecordKind::Presentation)
    {
        return Err(Error::stale_cursor(
            "the saved-query history position changed",
        ));
    }
    let mut index = first;
    places.begin(RowPlace::default());
    loop {
        reader.check()?;
        let at = places.at(
            0,
            ReadRecordLocator {
                kind: ReadRecordKind::Presentation,
                ordinal: index as u64,
            },
        );
        if !emit(Emission::Item(at, 0, history.item(index, seed)?))? {
            return Ok(false);
        }
        if backwards {
            let Some(previous) = index.checked_sub(1) else {
                break;
            };
            index = previous;
        } else {
            index += 1;
            if index == history.item_count() {
                break;
            }
        }
    }
    Ok(true)
}

fn missing_row(target: &str) -> Error {
    Error::stale_cursor(format!(
        "the record this page continues from no longer matches `{}`",
        target
    ))
}

/// What a page needs to continue from one of its rows: the row, and for a
/// row read as a session its accepted start and the versions it binds.
#[derive(Clone, Default)]
pub(crate) struct RowPlace {
    pub row: Option<OrderPosition>,
    pub session_read: Option<SessionRead>,
    pub versions: Option<polylogue_model::BlobHash>,
}

/// One opening line or entry a session reading offered to the page.
pub(crate) struct Step {
    pub at: SelectionLocator,
    pub entry: Option<session::PageEntry>,
    pub payload: bool,
    /// Its place in the session.
    pub position: PagePosition,
}

/// The rows of a page, numbered from its start, and where each entry of a
/// session among them lies. A session's composed parts count as rows.
#[derive(Default)]
pub(crate) struct Places {
    current: RowPlace,
    part: Option<u64>,
    rows: Vec<RowPlace>,
    pub steps: Vec<Step>,
}

impl Places {
    pub(crate) fn begin(&mut self, row: RowPlace) {
        self.current = row;
        self.part = None;
    }

    /// Where a record of `part` of the current row stands on the page.
    pub(crate) fn at(&mut self, part: u64, record: ReadRecordLocator) -> SelectionLocator {
        if self.part != Some(part) {
            self.part = Some(part);
            self.rows.push(self.current.clone());
        }
        SelectionLocator {
            row: self.rows.len() as u64 - 1,
            record,
        }
    }

    pub(crate) fn step(&self, place: &ItemPlace) -> Option<&Step> {
        self.steps.iter().find(|step| step.at == place.selection)
    }

    /// The position of a place in the session its row reads.
    pub(crate) fn within(&self, place: &ItemPlace) -> Option<PagePosition> {
        let mut position = self.step(place)?.position.clone();
        match &mut position {
            PagePosition::Opening { place: at } => *at = *place,
            PagePosition::Entry { inside, .. } if place.item != 0 || place.character != 0 => {
                *inside = Some(*place);
            }
            _ => (),
        }
        Some(position)
    }

    pub(crate) fn row(&self, place: &ItemPlace) -> RowPlace {
        let row = self.rows.get(place.selection.row as usize);
        row.cloned().unwrap_or_default()
    }
}

/// One row of a selection, or neighbouring rows naming items of one message.
struct Group {
    rows: Vec<SelectionRow>,
    /// Where a row read as a session reading lies; `None` for the others.
    scope: Option<session::Scope>,
}

impl Group {
    /// Take in the row that `next` holds when both name items of one message.
    /// A repeated row stays a row of its own.
    fn merge(&mut self, next: Self, backwards: bool) -> Option<Self> {
        let (Some(own), Some(other)) = (&mut self.scope, &next.scope) else {
            return Some(next);
        };
        let joins = own.range == other.range
            && !own.selected.is_empty()
            && !other.selected.is_empty()
            && other
                .selected
                .iter()
                .all(|source| !own.selected.contains(source));
        if !joins {
            return Some(next);
        }
        let at = if backwards { 0 } else { self.rows.len() };
        own.selected.splice(at..at, other.selected.iter().cloned());
        self.rows.splice(at..at, next.rows);
        None
    }

    /// The messages this row reads of `session`.
    fn range_in(&self, session: &polylogue_model::SessionId) -> Option<&(MessageId, MessageId)> {
        self.scope
            .as_ref()
            .filter(|scope| &scope.session == session)
            .and_then(|scope| scope.range.as_ref())
    }
}

struct Walk<'a, 'pool, 'read, 'emit> {
    reader: &'a Reader<'pool>,
    selection: &'a ReadSelection<'read>,
    rendering: &'a Rendering<'a>,
    footer: &'a mut ReadFooter,
    emit: &'a mut EmitRecord<'emit>,
    places: &'a mut Places,
    backwards: bool,
    /// Where the first row shown resumes.
    start: Option<&'a RowStart>,
    /// The session read last: another range of it reuses what was composed.
    session: Option<session::SessionReading>,
    /// The row passed last and the row in hand. A row is shown once the one
    /// after it is known, since neighbours in one session share its messages.
    passed: Option<Group>,
    current: Option<Group>,
}

impl<'a, 'pool> Walk<'a, 'pool, '_, '_> {
    fn group(&self, row: SelectionRow) -> Result<Group, Error> {
        let scope = if self.rendering.request.delivery != ReadDelivery::Bundle
            && self.rendering.request.options.view.takes_message_range()
            && let Some(target) = &row.target
        {
            session::reference_scope(self.reader, target.reference())?
        } else {
            None
        };
        Ok(Group {
            rows: vec![row],
            scope,
        })
    }

    /// The next row in this walk's direction; false once the page is full.
    fn take(&mut self, row: SelectionRow) -> Result<bool, Error> {
        let next = self.group(row)?;
        let next = match &mut self.current {
            Some(current) => current.merge(next, self.backwards),
            None => Some(next),
        };
        match next {
            Some(next) => self.advance(Some(next)),
            None => Ok(true),
        }
    }

    /// Show the row in hand, now that `next` follows it.
    fn advance(&mut self, next: Option<Group>) -> Result<bool, Error> {
        let passed = self.passed.take();
        let Some(current) = std::mem::replace(&mut self.current, next) else {
            self.passed = passed;
            return Ok(true);
        };
        let keep = if let Some(scope) = &current.scope {
            let beside = |group: &Option<Group>| {
                scope.range.as_ref()?;
                group.as_ref()?.range_in(&scope.session).cloned()
            };
            let (mut before, mut after) = (beside(&passed), beside(&self.current));
            if self.backwards {
                std::mem::swap(&mut before, &mut after);
            }
            self.visit_session(&current.rows[0], scope.clone(), before, after)?
        } else {
            self.visit_records(&current.rows[0])?
        };
        self.passed = Some(current);
        Ok(keep)
    }

    fn visit_session(
        &mut self,
        row: &SelectionRow,
        mut scope: session::Scope,
        before: Option<(MessageId, MessageId)>,
        after: Option<(MessageId, MessageId)>,
    ) -> Result<bool, Error> {
        if self.rendering.request.options.view == View::Context
            && matches!(self.selection, ReadSelection::Query { .. })
        {
            return Err(Error::invalid_query(
                "--view context reads one session or one message; select it by reference",
            ));
        }
        let start = self.start.take();
        if start.is_some_and(|start| start.place.is_some() && start.within.is_none()) {
            return Err(missing_row(&self.rendering.request.target));
        }
        let target = row
            .target
            .as_ref()
            .map(|target| target.reference().to_string())
            .unwrap_or_default();
        let mut request = ReadRequest {
            target,
            references: None,
            fixed_run: None,
            accepted_question: None,
            cursor: None,
            start: start
                .and_then(|start| start.session_read.clone())
                .map_or(ReadStart::Beginning, |bound| {
                    ReadStart::Bound(Box::new(bound))
                }),
            ..self.rendering.request.clone()
        };
        let options = &mut request.options;
        let mut from_hit = false;
        // Saved selections name the message of a hit without its block.
        let (hit, block) = match &row.hit {
            Some(Reference::Message(hit)) => (Some(hit), None),
            Some(Reference::Block { message, n }) => (Some(message), Some(*n)),
            _ => (None, None),
        };
        let hit = match hit {
            Some(hit) if options.view != View::Context => {
                let hit = self.reader.canonical_message_id(hit)?;
                (self.reader.message_session(&hit)?.as_ref() == Some(&scope.session)).then_some(hit)
            }
            _ => None,
        };
        // The reading marks the block that matched, as one selected by name.
        if let (Some(hit), Some(n)) = (&hit, block)
            && scope.selected.is_empty()
            && scope
                .range
                .as_ref()
                .is_none_or(|(first, last)| first == hit && last == hit)
        {
            let block = Reference::Block {
                message: hit.clone(),
                n,
            };
            scope.selected.extend(self.reader.reading_item(&block)?);
        }
        if let Some(hit) = hit
            && scope.range.is_none()
            && options.first.is_none()
            && options.last.is_none()
        {
            // A transcript continues from the listed hit. A citation of it
            // names just that message, unless the caller asked for a range.
            if request.format == Format::Citation && options.until.is_none() {
                scope.range = Some((hit.clone(), hit));
            } else {
                options.from = Some(polylogue_model::message_reference(&hit.to_string()));
                from_hit = true;
            }
        }
        let reading = session::SessionReading::for_row(
            self.reader,
            &request,
            self.rendering.operation,
            scope,
            session::Neighbours {
                before: before.as_ref(),
                after: after.as_ref(),
                from_hit,
            },
            self.session.take(),
        )?;
        let keep = (self.emit)(Emission::Session {
            reading: &reading,
            row: &row.position,
            within: start.and_then(|start| start.within.as_deref()),
            places: self.places,
        })?;
        self.session = Some(reading);
        Ok(keep)
    }

    fn visit_records(&mut self, row: &SelectionRow) -> Result<bool, Error> {
        let start = self.start.take();
        if start.is_some_and(|start| start.within.is_some()) {
            return Err(missing_row(&self.rendering.request.target));
        }
        let place = start.and_then(|start| start.place);
        self.places.begin(RowPlace {
            row: Some(row.position.clone()),
            ..Default::default()
        });
        let options = &self.rendering.request.options;
        let at = self.places.at(
            0,
            ReadRecordLocator {
                kind: ReadRecordKind::Presentation,
                ordinal: 0,
            },
        );
        let Some(target) = &row.target else {
            if place.is_some_and(|place| place.selection != at) {
                return Err(Error::stale_cursor("a result row on this page changed"));
            }
            return (self.emit)(Emission::Item(
                at,
                0,
                presentation(self.selection, &row.values),
            ));
        };
        let mixed = self.selection.direct_target().is_none();
        let messages = std::cell::OnceCell::new();
        if options.view == View::Time {
            let ReadTarget::Session(id) = target else {
                return Err(Error::invalid_query("the time view reads sessions"));
            };
            let mut intervals =
                polylogue_store::measure::time::session_intervals(self.reader, &id.to_string())?;
            intervals.sort_by_key(|v| std::cmp::Reverse(v.duration_ms()));
            if place.is_some_and(|p| p.selection != at || p.item >= intervals.len() as u64) {
                return Err(missing_row(&self.rendering.request.target));
            }
            let mut items = intervals.into_iter().enumerate();
            while let Some((index, interval)) = if self.backwards {
                items.next_back()
            } else {
                items.next()
            } {
                let item = index as u64;
                if place.is_some_and(|p| {
                    if self.backwards {
                        item > p.item
                    } else {
                        item < p.item
                    }
                }) {
                    continue;
                }
                let row = ReadItem {
                    source: Source::record(target.to_string()),
                    kind: ItemKind::Card {
                        card: Box::new(Card::Interval {
                            interval: Box::new(interval),
                        }),
                    },
                };
                if !(self.emit)(Emission::Item(at, item, row))? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        if options.view == View::Live
            && let ReadTarget::Session(id) = target
        {
            let commit = self.reader.session_commit(id)?;
            let card = live::card(self.reader, id, self.selection.clock().now.into())?;
            // Before the first stored input there is only an observation.
            // A committed session also exports its original metadata.
            let Some(commit) = commit else {
                if place.is_some_and(|place| place.selection != at || place.item != 0) {
                    return Err(missing_row(&self.rendering.request.target));
                }
                return (self.emit)(Emission::Item(
                    at,
                    0,
                    ReadItem {
                        source: Source::record(target.to_string()),
                        kind: ItemKind::Card {
                            card: Box::new(card),
                        },
                    },
                ));
            };
            let mut at = at;
            if self.rendering.page {
                at.record.kind = ReadRecordKind::Session;
            }
            if place.is_some_and(|place| place.selection != at) {
                return Err(Error::stale_cursor("the live session on this page changed"));
            }
            let record = records::session_at_commit(self.reader, id, Some(commit))?;
            return self.emit_record(
                target,
                at,
                place,
                &messages,
                record.into(),
                LayoutFacts {
                    cards: vec![card],
                    ..Default::default()
                },
            );
        }
        if self.rendering.page
            && let ReadTarget::Document(id) = target
        {
            let selected = |_: &Source| Ok(false);
            let facts = LayoutFacts::default();
            let layout = layout_facts::Layout {
                attachments: None,
                options,
                facts: &facts,
                selected: &selected,
                ready_attachment: self.rendering.ready_attachment,
                per_item_source: false,
                backwards: self.backwards,
                page_start: None,
            };
            if let Some(record) =
                output::document_omission(&target.to_string(), options, mixed, self.footer)?
            {
                if place.is_some_and(|place| place.selection != at || place.item != 0) {
                    return Err(Error::stale_cursor(
                        "the document omitted on this page changed",
                    ));
                }
                return output::emit_record(self.reader, &record, at, &layout, self.emit);
            }
            return documents::visit(self.reader, id, at.row, place, &layout, self.emit);
        }
        let refused = match target {
            ReadTarget::Document(_) => false,
            ReadTarget::Annotation { .. } | ReadTarget::Delivery(_) => options.view == View::Raw,
            _ => matches!(options.view, View::Raw | View::Context),
        };
        if refused {
            return Err(Error::invalid_query(
                if matches!(target, ReadTarget::Session(_)) || target.reference().is_message_item()
                {
                    format!(
                        "a directory does not hold the {} view of {target}; read it as a page or a stream",
                        options.view
                    )
                } else {
                    format!("{target} has no {} view", options.view)
                },
            ));
        }
        if !self.rendering.page {
            return records::reference(self.reader, target, options, &mut |record, facts| {
                self.emit_record(target, at, None, &messages, record, facts)
            });
        }
        // What a row is besides messages is a few records: a session's card
        // with its link problems, its links, or one record.
        let mut records = Vec::new();
        records::reference(self.reader, target, options, &mut |record, facts| {
            records.push((record, facts));
            Ok(true)
        })?;
        let mut from = place;
        let mut records = records.into_iter().enumerate();
        while let Some((ordinal, (record, facts))) = if self.backwards {
            records.next_back()
        } else {
            records.next()
        } {
            let at = SelectionLocator {
                record: ReadRecordLocator {
                    kind: record.kind(),
                    ordinal: ordinal as u64,
                },
                ..at
            };
            if from.is_some_and(|place| place.selection != at) {
                continue;
            }
            if !self.emit_record(target, at, from.take(), &messages, record, facts)? {
                return Ok(false);
            }
        }
        if from.is_some() {
            return Err(Error::stale_cursor(
                "a record on this page changed since it was issued",
            ));
        }
        Ok(true)
    }

    /// Lay out one record of a row, from `place` within it.
    fn emit_record(
        &mut self,
        target: &ReadTarget,
        at: SelectionLocator,
        place: Option<ItemPlace>,
        messages: &std::cell::OnceCell<polylogue_store::read::MessageSelection<'a, 'pool>>,
        record: records::SelectedRecord,
        mut facts: LayoutFacts,
    ) -> Result<bool, Error> {
        let (reader, rendering) = (self.reader, self.rendering);
        let options = &rendering.request.options;
        if options.view == View::Raw
            && let records::SelectedRecord::Original(original) = &record
            && let polylogue_model::bundle::Record::Document(row) = original.as_ref()
        {
            facts
                .raw
                .push(documents::raw_record(reader, &row.document.id)?);
        }
        if let records::SelectedRecord::Original(original) = &record {
            layout_facts::present(
                reader,
                original,
                &mut facts,
                options,
                &rendering.request.alternates,
            )?;
            if options.annotations() {
                if !matches!(options.view, View::Raw) {
                    super::authored::observations(
                        reader,
                        rendering.operation.invocation().at,
                        original,
                        &mut facts,
                        rendering,
                    )?;
                }
                layout_facts::annotate(
                    reader,
                    original,
                    &mut facts,
                    rendering.operation.invocation().at,
                    options.annotation_at(),
                )?;
            }
        }
        polylogue_store::read::limit::ReadLimit::set_stage("read layout");
        let mixed = self.selection.direct_target().is_none();
        let Some(mut record) = output::project(record, options, &facts, mixed, self.footer)? else {
            if place.is_some() {
                return Err(Error::stale_cursor(
                    "the record this page continues from is no longer shown",
                ));
            }
            return Ok(true);
        };
        let selection = self.selection;
        let selected = |source: &Source| {
            selected_source(reader, selection, Some(target), options, messages, source)
        };
        let attachments = if rendering.page {
            None
        } else {
            output::attachments(reader, &mut record)?
        };
        let layout = layout_facts::Layout {
            attachments: attachments.as_ref(),
            options,
            facts: &facts,
            selected: &selected,
            ready_attachment: rendering.ready_attachment,
            per_item_source: false,
            backwards: self.backwards,
            page_start: place.map(|place| place.item),
        };
        output::emit_record(reader, &record, at, &layout, self.emit)
    }
}

fn presentation(selection: &ReadSelection<'_>, values: &serde_json::Value) -> ReadItem {
    ReadItem {
        source: Source::record(format!("query:{}", selection.query_id())),
        kind: ItemKind::Card {
            card: Box::new(Card::Fields {
                title: "Query result".into(),
                figures: figures(values),
            }),
        },
    }
}

/// One figure per column of a query row. A SQL NULL is an unknown value, not
/// a known `null`.
fn figures(values: &serde_json::Value) -> Vec<Figure> {
    values
        .as_object()
        .into_iter()
        .flat_map(|object| object.iter())
        .map(|(name, value)| Figure {
            name: name.clone(),
            value: if value.is_null() {
                ValueState::Unknown { reason: None }
            } else {
                ValueState::known(value.clone())
            },
            unit: None,
        })
        .collect()
}

#[cfg(test)]
mod tests;
