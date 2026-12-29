use super::*;
use polylogue_model::attachment_binding::{
    AttachmentBinding, AttachmentCandidate, AttachmentNamespace, StatedAttachmentSource,
};
use polylogue_model::bundle::{self, Record};
use polylogue_model::{Attachment, AttachmentFailure, BlobHash, MessageId};
use polylogue_sources::origin::PromptAttachments;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read as _;
use std::sync::Arc;

mod drive;

polylogue_model::stored_names! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum AttachmentState {
        Available => "available",
        Ambiguous => "ambiguous",
        Unavailable => "unavailable",
        Unknown => "unknown",
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetMatch {
    pub input: String,
    pub chain: i64,
    pub observation: String,
    /// Body start in an accepted file frame. Ordinary members occupy the whole input.
    pub body_offset: Option<u64>,
    pub blob: Option<BlobHash>,
    pub source_version: String,
    pub size: u64,
    pub members: Vec<String>,
    pub names: Vec<String>,
    pub media_types: Vec<String>,
    pub declared_sizes: Vec<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AttachmentResolution {
    pub message: MessageId,
    pub block: usize,
    pub attachment_index: usize,
    /// The attachment as a record of its message shows it.
    pub source: Attachment,
    /// The body it names, when that is stored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stored: Option<BlobHash>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    alternate_blob: Option<BlobHash>,
    pub state: AttachmentState,
    pub matches: Vec<AssetMatch>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub refusals: Vec<String>,
    pub binding: String,
}

pub struct AttachmentPlace {
    pub message: MessageId,
    pub block: usize,
    pub attachment: usize,
    pub input: Option<String>,
    pub binding: String,
    pub blob: Option<polylogue_model::BlobHash>,
}

pub enum Availability {
    Present(AttachmentPlace),
    Unknown(&'static str),
    Unavailable(String),
    Failed(AttachmentFailure),
}

impl AttachmentResolution {
    /// Byte failures leave the slot in a listing. Cancellation, changed
    /// scope and internal errors still stop the entire read.
    pub fn unavailable_error(error: &StoreError) -> bool {
        matches!(
            error,
            StoreError::Io(_)
                | StoreError::IoAt { .. }
                | StoreError::Blobs(_)
                | StoreError::BlobCorrupt(_)
                | StoreError::NotFound(_)
                | StoreError::Refused(_)
                | StoreError::StoredValue { .. }
        )
    }

    pub fn inline_blob(&self) -> Option<BlobHash> {
        if self.state == AttachmentState::Available && self.matches.is_empty() {
            self.stored.or(self.alternate_blob)
        } else {
            None
        }
    }
}

/// Why an attachment is unavailable whose named body the archive lacks.
pub fn not_stored(hash: &BlobHash) -> String {
    format!("the body it names is not stored: {hash}")
}

/// Evidence for one projected message. Only the declarations travel on the wire.
/// Keep the selected handles beside them until the original frame has been sent.
#[derive(Default)]
pub struct AttachmentExport {
    pub bindings: Vec<AttachmentBinding>,
    pub bodies: BTreeMap<BlobHash, AssetMatch>,
    pub slots: BTreeMap<(u64, u64), AttachmentResolution>,
}

struct Supplier {
    pk: i64,
    input: String,
    chain: i64,
    origin: String,
    start: u64,
    length: u64,
    version: BlobHash,
    piece: crate::content::ContentPiece,
}

impl Supplier {
    fn at(conn: &Connection, message: &MessageId, block: u64) -> Result<Self> {
        // Complete statements keep their own blocks. BlockUnion places each
        // sparse block at the first supplier's actual content piece, even
        // when the union fills every hole. Shared pieces use its source order.
        let mut query = conn.prepare_cached(concat!(
            "SELECT p.pk,i.id,p.chain,i.origin,p.source_start,p.source_length,p.hash,
                    b.content_group,b.content_start,b.content_length,b.data_length,p.block_shape
             FROM message m JOIN message_parse selected ON selected.pk=m.statement_pk
             JOIN block b ON b.pk IN (",
            crate::ordered_blocks::block_ids_at_source_position!("m.pk"),
            ") JOIN message_parse p ON p.message_pk=m.pk AND p.hash=selected.hash
               AND (p.pk=selected.pk OR typeof(selected.block_shape)='blob')
               AND p.content_group=b.content_group AND b.content_start>=p.content_start
               AND b.content_start+b.content_length<=p.content_start+p.content_length
             JOIN input_key i ON i.pk=p.input_pk
             WHERE m.id=?1 ORDER BY i.id,p.chain,p.message_id,p.session_id"
        ))?;
        let mut rows = query.query(params![
            message.to_string(),
            block.to_string(),
            i64::try_from(block).ok()
        ])?;
        while let Some(row) = rows.next()? {
            use crate::encoding::ParseLayout;
            let contains = match row.get(11)? {
                ParseLayout::Complete(count) => block < count as u64,
                ParseLayout::Sparse(_, ordinals) => ordinals.binary_search(&block).is_ok(),
            };
            if contains {
                return Ok(Self {
                    pk: row.get(0)?,
                    input: row.get(1)?,
                    chain: row.get(2)?,
                    origin: row.get(3)?,
                    start: row.get(4)?,
                    length: row.get(5)?,
                    version: crate::encoding::source_version(&row.get::<_, Vec<u8>>(6)?)?,
                    piece: crate::content::ContentPiece::of(row, 7)?,
                });
            }
        }
        Err(StoreError::NotFound(format!(
            "attachment block {message}:{block}"
        )))
    }

    fn selected(conn: &Connection, id: &MessageId, block: u64, version: BlobHash) -> Result<Self> {
        let source = Self::at(conn, id, block)?;
        if source.version != version {
            return Err(StoreError::Conflict(
                "attachment source version changed".into(),
            ));
        }
        Ok(source)
    }

    fn namespace(&self, scope: &str) -> AttachmentNamespace {
        AttachmentNamespace {
            input: self.input.clone(),
            chain: self.chain,
            import_id: scope.into(),
        }
    }

    fn bundle_bindings(
        &self,
        reader: &AssetRead<'_>,
        message: &MessageId,
    ) -> Result<Vec<AttachmentBinding>> {
        let end = self
            .start
            .checked_add(self.length)
            .ok_or_else(|| StoreError::stored_data("invalid bundle message range"))?;
        let bytes = reader
            .chain(&self.input, self.chain, self.start..end)?
            .read_range(&reader.archive.blobs()?, self.start, end)?;
        match serde_json::from_slice::<Record>(&bytes)? {
            Record::Message(record)
                if record.message.id == *message && record.source_version == self.version =>
            {
                Ok(record.bindings)
            }
            _ => Err(StoreError::stored_data(
                "bundle source record differs from the supplying statement",
            )),
        }
    }
}

impl Reader<'_> {
    /// Give each file a document names by its provider's ID the stored
    /// bytes of the one export member holding that ID. The member must have
    /// come in the same import as the document. None, or several with
    /// different bytes, leave the file as the source states it: a body it
    /// names stays named when it is not stored.
    pub fn find_document_files(&self, document: &mut polylogue_model::Document) -> Result<()> {
        let wanted = |file: &Attachment| -> Result<bool> {
            Ok(file.source_id.is_some() && self.asset_read()?.as_stored(file)?.blob.is_none())
        };
        let mut any = false;
        for file in document
            .blocks
            .iter()
            .flat_map(polylogue_model::Block::attachments)
        {
            any |= wanted(file)?;
        }
        if !any {
            return Ok(());
        }
        let conn = self.conn()?;
        let source: Option<(String, i64)> = conn
            .prepare_cached(
                "SELECT i.id,d.source_chain FROM document d JOIN input_key i ON i.pk=d.input_pk
                 WHERE d.id=?1",
            )?
            .query_row([document.id.to_string()], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })
            .optional()?;
        let Some((input, chain)) = source else {
            return Ok(());
        };
        let scopes = import_scopes(conn, &input, chain)?;
        for block in &mut document.blocks {
            for file in block.attachments_mut() {
                if !wanted(file)? {
                    continue;
                }
                let Some(id) = file.source_id.as_deref() else {
                    continue;
                };
                let mut matches = BTreeMap::new();
                for scope in &scopes {
                    self.check()?;
                    scope_matches(conn, scope, id, file.size, &mut matches)?;
                }
                if let (Some(found), None) = (matches.pop_first(), matches.first_key_value()) {
                    file.blob = found.1.blob;
                }
            }
        }
        Ok(())
    }

    /// Size a descriptor against the current read.
    pub fn sized(&self, file: &Attachment) -> Result<Attachment> {
        self.asset_read()?.sized(file)
    }

    pub fn attachment_availability(
        &self,
        resolution: &AttachmentResolution,
    ) -> Result<Availability> {
        self.asset_read()?.availability(resolution)
    }

    /// Open an address against the currently selected layout.
    pub fn attachment(
        &self,
        message: &MessageId,
        block: usize,
        attachment_index: usize,
    ) -> Result<AttachmentResolution> {
        let conn = self.conn()?;
        let supplier = Supplier::at(conn, message, block as u64)?;
        let body = crate::ordered_blocks::body(
            conn,
            &mut crate::content::Reader::default(),
            supplier.piece,
            false,
        )?;
        let source = body.attachments().get(attachment_index).ok_or_else(|| {
            polylogue_model::Reason::NoSuchAttachment {
                message: message.to_string(),
                block,
                attachment: attachment_index,
            }
        })?;
        self.asset_read()?.resolve_attachment(
            &supplier,
            message,
            block,
            attachment_index,
            source,
            None,
        )
    }

    /// A layout already has the selected message. Address its descriptor by
    /// original position and check its source version against this read.
    pub fn displayed_attachment(
        &self,
        row: &bundle::MessageRecord,
        block: usize,
        index: usize,
    ) -> Result<AttachmentResolution> {
        let id = &row.message.id;
        let source = row
            .block_ordinals
            .binary_search(&(block as u64))
            .ok()
            .and_then(|at| row.message.blocks.get(at))
            .and_then(|block| block.attachments().get(index))
            .ok_or_else(|| polylogue_model::Reason::NoSuchAttachment {
                message: id.to_string(),
                block,
                attachment: index,
            })?;
        let supplier = Supplier::selected(self.conn()?, id, block as u64, row.source_version)?;
        self.asset_read()?
            .resolve_attachment(&supplier, id, block, index, source, None)
    }

    /// Resolve only blocks surviving the requested view. Their ordinals and
    /// version come from the same Reader as the decoded message.
    pub fn export_attachments(
        &self,
        message: &polylogue_model::Message,
        version: BlobHash,
        ordinals: &[u64],
    ) -> Result<AttachmentExport> {
        let mut export = AttachmentExport::default();
        if ordinals.len() != message.blocks.len() {
            return Err(StoreError::stored_data(
                "attachment layout differs from its message",
            ));
        }
        for (body, &block) in message.blocks.iter().zip(ordinals) {
            if body.attachments().is_empty() {
                continue;
            }
            let supplier = Supplier::selected(self.conn()?, &message.id, block, version)?;
            let position = crate::ResultExt::or_stored(
                usize::try_from(block),
                "attachment position exceeds address space",
            )?;
            for (index, source) in body.attachments().iter().enumerate() {
                self.check()?;
                let resolved = self.asset_read()?.resolve_attachment(
                    &supplier,
                    &message.id,
                    position,
                    index,
                    source,
                    Some((self, &mut export)),
                )?;
                export.slots.insert((block, index as u64), resolved);
            }
        }
        let mut seen = std::collections::HashSet::new();
        export
            .bindings
            .retain(|binding| seen.insert(binding.clone()));
        Ok(export)
    }
}

/// The same pinned inputs and deadline for a reader and for its SQLite
/// callback. Neither route checks out another reader or changes snapshot.
pub(crate) struct AssetRead<'a> {
    pub(crate) conn: &'a Connection,
    pub(crate) archive: &'a crate::Archive,
    pub(crate) scope: &'a crate::read::scope::ReadScopeToken,
    pub(crate) limit: Option<&'a crate::read::limit::ReadLimit>,
}

impl AssetRead<'_> {
    pub(super) fn check(&self) -> Result<()> {
        self.archive.stop().check()?;
        self.scope.check()?;
        self.limit
            .map_or(Ok(()), crate::read::limit::ReadLimit::check)
    }

    pub(crate) fn chain(
        &self,
        input: &str,
        chain: i64,
        range: std::ops::Range<u64>,
    ) -> Result<crate::blobs::StoredChain> {
        crate::staging::require_range(self.conn, input, chain, range.clone())?;
        let catalog = self.archive.paths.inputs_db();
        crate::blobs::StoredChain::load_on(self.conn, &catalog, input, chain, range)
    }

    pub(crate) fn stored_body(&self, hash: &BlobHash) -> Result<Option<u64>> {
        crate::ConnExt::scalar_optional(
            self.conn,
            "SELECT length FROM inputs.blob WHERE hash=?1",
            [hash.0.as_slice()],
        )
    }

    /// `file` as a record shows it: `size` is the length of the body it
    /// names once that is stored, and `stated_size` keeps what the source
    /// says where that differs or the body is absent.
    fn sized(&self, file: &Attachment) -> Result<Attachment> {
        let mut file = file.stated();
        if let Some(hash) = file.blob {
            match self.stored_body(&hash)? {
                Some(length) if file.size == Some(length) => {}
                Some(length) => file.stated_size = Some(file.size.replace(length)),
                None => file.stated_size = file.size.map(Some),
            }
        }
        Ok(file)
    }

    /// `file` with the length of its stored body, or, when the body it names
    /// is not here, without that name. A statement keeps the name, so the
    /// body is found whenever it arrives.
    fn as_stored(&self, file: &Attachment) -> Result<Attachment> {
        let mut file = file.clone();
        if let Some(hash) = file.blob {
            match self.stored_body(&hash)? {
                Some(length) => file.size = Some(length),
                None => file.blob = None,
            }
        }
        Ok(file)
    }

    fn availability(&self, resolution: &AttachmentResolution) -> Result<Availability> {
        let place = |input, blob| {
            Availability::Present(AttachmentPlace {
                message: resolution.message.clone(),
                block: resolution.block,
                attachment: resolution.attachment_index,
                input,
                binding: resolution.binding.clone(),
                blob,
            })
        };
        if let Some(hash) = resolution.inline_blob() {
            self.archive.blobs()?.extent(&hashed_blobs::Hash(hash.0))?;
            return Ok(place(None, Some(hash)));
        }
        if resolution.state == AttachmentState::Unavailable && !resolution.refusals.is_empty() {
            return Ok(Availability::Unavailable(resolution.refusals.join(", ")));
        }
        if !matches!(
            resolution.state,
            AttachmentState::Available | AttachmentState::Ambiguous
        ) && let Some(failure) = resolution.source.failure
        {
            return Ok(Availability::Failed(failure));
        }
        match resolution.state {
            AttachmentState::Unknown => Ok(Availability::Unknown(
                "the attachment has no source identity or import scope to match stored files",
            )),
            AttachmentState::Ambiguous => Ok(Availability::Unknown(
                "several bodies are stated for this attachment",
            )),
            AttachmentState::Unavailable => Ok(Availability::Unavailable(
                "the attachment's stored file is unavailable".into(),
            )),
            AttachmentState::Available => {
                let [asset] = resolution.matches.as_slice() else {
                    return Err(StoreError::internal(
                        "an available attachment must match exactly one stored file",
                    ));
                };
                Ok(place(Some(asset.input.clone()), asset.blob))
            }
        }
    }

    /// One block at a time, keeping tool-result slots in source order.
    /// json_each supplies their zero-based index, including repeated files.
    pub(crate) fn attachments(&self, id: &str, position: &str) -> Result<String> {
        self.check()?;
        let message = MessageId::parse(id).map_err(StoreError::stored_data)?;
        let block = position.parse::<usize>().map_err(StoreError::stored_data)?;
        let supplier = Supplier::at(self.conn, &message, block as u64)?;
        let body = crate::ordered_blocks::body(
            self.conn,
            &mut crate::content::Reader::default(),
            supplier.piece,
            false,
        )?;
        let mut rows = Vec::new();
        for (index, file) in body.attachments().iter().enumerate() {
            self.check()?;
            let resolved = self
                .resolve_attachment(&supplier, &message, block, index, file, None)
                .and_then(|resolved| Ok((self.availability(&resolved)?, resolved.source)));
            let (availability, source) = match resolved {
                Ok(pair) => pair,
                Err(error) if AttachmentResolution::unavailable_error(&error) => {
                    self.check()?;
                    (
                        Availability::Unavailable(error.to_string()),
                        self.sized(file)?,
                    )
                }
                Err(error) => return Err(error),
            };
            let (state, reason) = match availability {
                Availability::Present(_) => (Some("present"), None),
                Availability::Unknown(why) => (None, Some(why.to_owned())),
                Availability::Unavailable(why) => (Some("unavailable"), Some(why)),
                Availability::Failed(failure) => {
                    (Some("failed"), Some(failure.describe().to_owned()))
                }
            };
            // SQLite promotes large unsigned JSON numbers to lossy doubles.
            // Keep their decimal spelling for exact identity and display.
            let number = |n: u64| match i64::try_from(n) {
                Ok(n) => serde_json::Value::from(n),
                Err(_) => serde_json::Value::from(n.to_string()),
            };
            rows.push(serde_json::json!({
                "block": number(block as u64),
                "name": source.name,
                "media_type": source.media_type,
                "source_id": source.source_id,
                "size": source.size.map(number),
                "availability": state,
                "reason": reason,
                "direction": source.direction,
                "blob": source.blob.map(|hash| hash.to_string()),
                "stated_size": source.stated_size.flatten().map(number),
            }));
        }
        Ok(serde_json::to_string(&rows)?)
    }

    fn resolve_attachment(
        &self,
        supplier: &Supplier,
        message: &MessageId,
        block: usize,
        attachment_index: usize,
        source: &Attachment,
        mut export: Option<(&Reader<'_>, &mut AttachmentExport)>,
    ) -> Result<AttachmentResolution> {
        let conn = self.conn;
        let statement = &source.stated();
        let source = &self.as_stored(statement)?;
        let origin = supplier.origin.as_str();
        let prompt_rule = polylogue_sources::origin::attachment_rule(origin).prompt_revision();
        let chatgpt = message.origin().as_str() == polylogue_sources::chatgpt::ORIGIN;
        let declared_size = source.size.filter(|_| chatgpt);
        let mut scopes =
            if origin == bundle::FORMAT || (source.blob.is_none() && source.source_id.is_some()) {
                attachment_scopes(conn, &supplier.input, supplier.chain, prompt_rule.is_some())?
            } else {
                Vec::new()
            };
        let mut matches = BTreeMap::new();
        let identity = source.source_id.as_deref().filter(|id| !id.is_empty());
        let mut stated = None;
        let mut refusals = Vec::new();
        // A capture keeps a place for a file it still has to fetch, so for
        // none whose body it names.
        let browser =
            if origin == polylogue_sources::browser_capture::ORIGIN && statement.blob.is_none() {
                super::browser_file::resolve(
                    self,
                    supplier.pk,
                    block as u64,
                    attachment_index as u64,
                    source,
                )?
            } else {
                None
            };
        let exact = browser.is_some();
        if let Some((files, reasons)) = browser {
            refusals = reasons;
            for file in files {
                matches.insert(file.source_version.clone(), file);
            }
        } else if origin == bundle::FORMAT
            && let Some(hash) = statement.blob
        {
            // A portable inline reference is still a claim about the sender.
            // Only this import's verified blob member can make it readable.
            // The hash names the bytes; a size stated beside it can be wrong.
            for scope in &scopes {
                self.check()?;
                bundle_matches(conn, scope, hash, None, &mut matches)?;
            }
        }
        if let Some(id) = identity
            && !exact
            && (source.blob.is_none() || origin == bundle::FORMAT)
        {
            let by_hash = !matches.is_empty();
            if let Some(rule) = prompt_rule {
                drive::matches(
                    self,
                    conn,
                    rule,
                    &supplier.input,
                    supplier.chain,
                    id,
                    &mut matches,
                )?;
            }
            if origin == bundle::FORMAT {
                let claims: Vec<_> = supplier
                    .bundle_bindings(self, message)?
                    .into_iter()
                    .filter(|b| {
                        b.block == block as u64
                            && b.attachment == attachment_index as u64
                            && b.source_id == id
                    })
                    .collect();
                let candidates: BTreeSet<_> = claims
                    .iter()
                    .flat_map(|b| b.candidates.iter().map(|c| (c.hash, c.size)))
                    .filter(|&(_, size)| declared_size.is_none_or(|want| want == size))
                    .collect();
                for scope in &scopes {
                    for &(hash, size) in candidates.iter().filter(|_| !by_hash) {
                        self.check()?;
                        bundle_matches(conn, scope, hash, Some(size), &mut matches)?;
                    }
                    if let Some((_, out)) = export.as_mut() {
                        for mut binding in claims.iter().cloned() {
                            binding.exported_from = supplier.namespace(scope);
                            out.bindings.push(binding);
                        }
                    }
                }
                if scopes.is_empty()
                    && let Some((_, out)) = export.as_mut()
                {
                    out.bindings.extend(claims);
                }
                if statement.blob.is_none() || !(by_hash || candidates.is_empty()) {
                    stated = Some(candidates);
                }
            } else {
                for scope in &scopes {
                    self.check()?;
                    let mut local = BTreeMap::new();
                    if let Some(rule) = prompt_rule {
                        takeout_matches(conn, rule, scope, &supplier.input, id, &mut local)?;
                    } else {
                        scope_matches(conn, scope, id, declared_size, &mut local)?;
                    }
                    if let Some((reader, out)) = export.as_mut() {
                        let mut binding = AttachmentBinding {
                            source_version: supplier.version,
                            namespace: supplier.namespace(scope),
                            exported_from: supplier.namespace(scope),
                            prior_exports: Vec::new(),
                            block: block as u64,
                            attachment: attachment_index as u64,
                            source_id: id.into(),
                            candidates: Vec::new(),
                        };
                        out.declare(reader, &mut binding, local.values_mut())?;
                        out.bindings.push(binding);
                    }
                    for (key, asset) in local {
                        matches
                            .entry(key)
                            .and_modify(|known| known.extend(&asset))
                            .or_insert(asset);
                    }
                }
                if matches.is_empty()
                    && chatgpt
                    && matches!(
                        origin,
                        polylogue_sources::chatgpt::ORIGIN
                            | polylogue_sources::browser_capture::ORIGIN
                    )
                {
                    let alternatives = matching_chatgpt_export_scopes(conn, message, supplier.pk)?;
                    for scope in &alternatives {
                        scope_matches(conn, scope, id, declared_size, &mut matches)?;
                    }
                    if !matches.is_empty() {
                        scopes.extend(alternatives);
                        unique(&mut scopes);
                    }
                }
            }
        }
        if origin == bundle::FORMAT
            && let Some((reader, out)) = export
        {
            for asset in matches.values() {
                out.receive(reader, asset)?;
            }
        }
        let mut matches = matches.into_values().collect::<Vec<_>>();
        for asset in &mut matches {
            asset.normalize();
        }
        if let (Some(hash), None) = (statement.blob, source.blob)
            && matches.is_empty()
        {
            refusals.push(not_stored(&hash));
        }
        unique(&mut refusals);
        let captured_origin = match origin {
            "claude-design" => Some("claude-design"),
            polylogue_sources::chatgpt::ORIGIN | polylogue_sources::browser_capture::ORIGIN
                if chatgpt =>
            {
                Some(polylogue_sources::browser_capture::ORIGIN)
            }
            _ => None,
        };
        let alternate_blobs = match (identity, captured_origin) {
            (Some(id), Some(capture)) if !exact && source.blob.is_none() && matches.is_empty() => {
                captured_attachment_blobs(self, message, supplier.pk, capture, id, source.size)?
            }
            _ => BTreeSet::new(),
        };
        let alternate_blob = if alternate_blobs.len() == 1 {
            alternate_blobs.first().copied()
        } else {
            None
        };
        let state = match (stated.as_ref().map(BTreeSet::len), matches.len()) {
            _ if (source.blob.is_some() && origin != bundle::FORMAT)
                || alternate_blob.is_some() =>
            {
                AttachmentState::Available
            }
            _ if alternate_blobs.len() > 1 => AttachmentState::Ambiguous,
            (Some(2..), _) | (_, 2..) => AttachmentState::Ambiguous,
            (_, 1) => AttachmentState::Available,
            (Some(0), _) => AttachmentState::Unknown,
            (_, 0) if !refusals.is_empty() || source.blob.is_some() => AttachmentState::Unavailable,
            (_, 0) if scopes.is_empty() || identity.is_none() => AttachmentState::Unknown,
            _ => AttachmentState::Unavailable,
        };
        let binding = serde_json::to_vec(&(
            message,
            block,
            attachment_index,
            (
                supplier.pk,
                &supplier.input,
                supplier.chain,
                supplier.start,
                supplier.length,
                supplier.version,
            ),
            source,
            &scopes,
            &matches,
            &stated,
            &alternate_blobs,
            &refusals,
        ))?;
        Ok(AttachmentResolution {
            message: message.clone(),
            block,
            attachment_index,
            source: self.sized(statement)?,
            stored: source.blob,
            alternate_blob,
            state,
            matches,
            refusals,
            binding: blake3::hash(&binding).to_hex().to_string(),
        })
    }
}

impl AssetMatch {
    fn normalize(&mut self) {
        unique(&mut self.members);
        unique(&mut self.names);
        unique(&mut self.media_types);
        unique(&mut self.declared_sizes);
    }
    fn extend(&mut self, other: &Self) {
        self.members.extend_from_slice(&other.members);
        self.names.extend_from_slice(&other.names);
        self.media_types.extend_from_slice(&other.media_types);
        self.declared_sizes.extend_from_slice(&other.declared_sizes);
    }
}

impl AttachmentExport {
    // Import inputs are content-addressed. A split chain has no single
    // blob extent, so establish its hash once and check the accepted ID.
    fn receive(&mut self, reader: &Reader<'_>, asset: &AssetMatch) -> Result<BlobHash> {
        let expected = crate::ResultExt::or_stored(
            BlobHash::parse(&asset.input),
            "invalid attachment member hash",
        )?;
        if let std::collections::btree_map::Entry::Vacant(entry) = self.bodies.entry(expected) {
            if asset.blob.is_none() && reader.attachment_hash(asset)? != expected {
                return Err(StoreError::BlobCorrupt(expected));
            }
            entry.insert(asset.clone());
        }
        Ok(expected)
    }
    fn declare<'a>(
        &mut self,
        reader: &Reader<'_>,
        binding: &mut AttachmentBinding,
        assets: impl Iterator<Item = &'a mut AssetMatch>,
    ) -> Result<()> {
        let mut candidates = BTreeMap::new();
        for asset in assets {
            asset.normalize();
            let hash = self.receive(reader, asset)?;
            let candidate =
                candidates
                    .entry((hash, asset.size))
                    .or_insert_with(|| AttachmentCandidate {
                        hash,
                        size: asset.size,
                        sources: Vec::new(),
                    });
            candidate.sources.push(StatedAttachmentSource {
                namespace: Some(AttachmentNamespace {
                    input: asset.input.clone(),
                    chain: asset.chain,
                    import_id: binding.namespace.import_id.clone(),
                }),
                input: asset.input.clone(),
                chain: asset.chain,
                source_version: asset.source_version.clone(),
                members: asset.members.clone(),
                names: asset.names.clone(),
                media_types: asset.media_types.clone(),
                declared_sizes: asset.declared_sizes.clone(),
            });
        }
        binding.candidates = candidates.into_values().collect();
        Ok(())
    }
}
/// A current capture can preserve a body omitted by the displayed statement.
/// Match the native file identity inside the same stated message and chat.
/// Distinct bodies for that identity are ambiguous.
fn captured_attachment_blobs(
    reader: &AssetRead<'_>,
    message: &MessageId,
    supplier: i64,
    captured_origin: &str,
    source_id: &str,
    size: Option<u64>,
) -> Result<BTreeSet<BlobHash>> {
    let conn = reader.conn;
    let mut statement = conn.prepare_cached(
        "SELECT other.pk
         FROM message shown JOIN message_parse selected ON selected.pk = ?4 AND selected.message_pk=shown.pk
         JOIN session chat ON chat.pk = shown.session_pk
         JOIN message_parse other ON other.message_pk = shown.pk AND other.pk <> selected.pk
         JOIN input_key source ON source.pk = other.input_pk
         JOIN parse_state parsed ON parsed.input_pk = other.input_pk AND parsed.chain = other.chain
         WHERE shown.id = ?1 AND chat.origin = ?2 AND source.origin = ?3
           AND other.session_id = selected.session_id
           AND other.message_id = selected.message_id
           AND parsed.state = 'parsed'
           AND other.chain = (SELECT revision.chain FROM inputs.revision revision
                              WHERE revision.input = source.id ORDER BY revision.number DESC LIMIT 1)",
    )?;
    let versions = statement.query_map(
        params![
            message.to_string(),
            message.origin().as_str(),
            captured_origin,
            supplier
        ],
        |row| row.get::<_, i64>(0),
    )?;
    let mut content = crate::content::Reader::default();
    let mut blobs = BTreeSet::new();
    for version in versions {
        let parse = crate::read::read_statement(conn, &mut content, version?)?;
        for attachment in parse
            .message
            .blocks
            .iter()
            .flat_map(polylogue_model::Block::attachments)
            .filter(|attachment| attachment.source_id.as_deref() == Some(source_id))
        {
            let attachment = reader.as_stored(attachment)?;
            if size.is_none_or(|size| attachment.size == Some(size)) {
                blobs.extend(attachment.blob);
            }
        }
    }
    Ok(blobs)
}

/// Another native export can supply the selected slot only when its current
/// message statement attests the same block contents and original ordinals.
fn matching_chatgpt_export_scopes(
    conn: &Connection,
    message: &MessageId,
    supplier: i64,
) -> Result<BTreeSet<String>> {
    let mut statement = conn.prepare_cached(
        "SELECT source.id, other.chain
         FROM message shown JOIN message_parse selected ON selected.pk = ?3 AND selected.message_pk=shown.pk
         JOIN session conversation ON conversation.pk = shown.session_pk
         JOIN message_parse other ON other.message_pk = shown.pk AND other.pk <> selected.pk
         JOIN input_key source ON source.pk = other.input_pk
         JOIN parse_state parsed ON parsed.input_pk = other.input_pk AND parsed.chain = other.chain
         WHERE shown.id = ?1 AND conversation.origin = ?2 AND source.origin = ?2
           AND other.session_id = selected.session_id AND other.message_id=selected.message_id
           AND other.blocks_hash = selected.blocks_hash AND other.block_shape = selected.block_shape
           AND parsed.state = 'parsed'
           AND other.chain = (SELECT revision.chain FROM inputs.revision revision
                              WHERE revision.input = source.id ORDER BY revision.number DESC LIMIT 1)",
    )?;
    let sources = statement.query_map(
        params![
            message.to_string(),
            polylogue_sources::chatgpt::ORIGIN,
            supplier
        ],
        |row| Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?)),
    )?;
    let mut scopes = BTreeSet::new();
    for source in sources {
        let (input, chain) = source?;
        scopes.extend(import_scopes(conn, &input, chain)?);
    }
    Ok(scopes)
}

/// A portable candidate grants access only through a matching member accepted
/// with the receiving import. Provider IDs and archive-wide blobs are not proof.
fn bundle_matches(
    conn: &Connection,
    scope: &str,
    hash: BlobHash,
    size: Option<u64>,
    matches: &mut BTreeMap<String, AssetMatch>,
) -> Result<()> {
    let input = hash.to_string();
    let path = format!("blobs/{input}");
    let mut stmt = conn.prepare_cached(
        "SELECT member,observation FROM import_member
         WHERE import_id=?1 AND input=?2
           AND (member=?3 OR substr(member,-length(?3)-1)='/'||?3)
         ORDER BY member,observation",
    )?;
    let mut members = stmt.query(params![scope, input, path])?;
    while let Some(member) = members.next()? {
        let observation: String = member.get(1)?;
        let Some(pin) = received_source(conn, &input, &observation)? else {
            continue;
        };
        if size.is_some_and(|size| pin.length != size)
            || pin.blob.is_some_and(|value| value != hash)
        {
            continue;
        }
        matches
            .entry(input.clone())
            .or_insert_with(|| AssetMatch {
                input: input.clone(),
                observation,
                body_offset: None,
                chain: pin.chain,
                blob: pin.blob,
                source_version: pin.version,
                size: pin.length,
                members: Vec::new(),
                names: Vec::new(),
                media_types: Vec::new(),
                declared_sizes: Vec::new(),
            })
            .members
            .push(member.get(0)?);
    }
    Ok(())
}

/// Imports of prompts whose attachments follow the prompt revision, made
/// before attachment support, may have no projected member for the prompt.
/// The receiving observation still records the scope.
fn attachment_scopes(
    conn: &Connection,
    input: &str,
    chain: i64,
    prompt_revision: bool,
) -> Result<Vec<String>> {
    if !prompt_revision {
        return import_scopes(conn, input, chain);
    }
    let mut scopes = conn.prepare_cached(
        "SELECT DISTINCT json_extract(o.details_json,'$.import.import_id')
         FROM inputs.observation o
         LEFT JOIN inputs.revision r ON r.input=o.input AND r.number=o.revision
         WHERE o.input=?1 AND coalesce(o.chain,r.chain)=?2
           AND json_type(o.details_json,'$.import.import_id')='text'
         ORDER BY 1",
    )?;
    Ok(scopes
        .query_map(params![input, chain], |row| row.get(0))?
        .collect::<rusqlite::Result<Vec<String>>>()?)
}

/// An export of prompts records IDs but may hold the bodies under other
/// names. A sidecar names the exact original container and the expected body
/// hash.
/// Both the prompt and the receiving member must be in that container.
/// An older import may have expanded an attachment that is itself a ZIP.
/// Its directory still records the whole hash, and a later receiving
/// observation must record the original member's complete bytes.
fn takeout_matches(
    conn: &Connection,
    rule: &PromptAttachments,
    scope: &str,
    prompt: &str,
    source_id: &str,
    matches: &mut BTreeMap<String, AssetMatch>,
) -> Result<()> {
    let mut query = conn.prepare_cached(
        "SELECT DISTINCT admission.input, admission.id, CAST(body.path_bytes AS TEXT) AS member, body.length, metadata.blob
         FROM inputs.container_member prompt
         JOIN import_asset_metadata metadata ON metadata.container=prompt.container
         JOIN import_asset_sidecar sidecar ON sidecar.input=metadata.input
             AND sidecar.sidecar=metadata.sidecar AND sidecar.revision=metadata.revision
             AND sidecar.version=?4 AND sidecar.error IS NULL
         JOIN inputs.container_member body ON body.container=metadata.container
             AND ((body.kind='file' AND body.input=lower(hex(metadata.blob)))
                  OR (body.kind='container' AND body.nested=metadata.blob))
         JOIN inputs.observation admission ON admission.input=lower(hex(metadata.blob))
             AND json_extract(admission.details_json,'$.import.import_id')=?1
             AND json_extract(admission.details_json,'$.import.member')=CAST(body.path_bytes AS TEXT)
         WHERE prompt.input=?2 AND prompt.kind='file' AND metadata.source_id=?3
           AND CAST(prompt.path_bytes AS TEXT) GLOB ?5
           AND CAST(body.path_bytes AS TEXT) GLOB ?5
           AND metadata.size=CAST(body.length AS TEXT)
         ORDER BY admission.input, admission.id",
    )?;
    let rows = query.query_map(
        params![
            scope,
            prompt,
            source_id,
            super::RULES,
            rule.container_members
        ],
        |row| <(String, String, String, u64, Vec<u8>)>::try_from(row),
    )?;
    for row in rows {
        let (input, observation, member, size, hash) = row?;
        let blob = BlobHash(hash.try_into().map_err(|bytes: Vec<u8>| {
            StoreError::stored_data(format!(
                "an export asset has an invalid stored hash: {} bytes",
                bytes.len()
            ))
        })?);
        let Some(source) = received_source(conn, &input, &observation)? else {
            continue;
        };
        if source.length != size || source.blob.is_some_and(|value| value != blob) {
            continue;
        }
        if let Some(found) = matches.get_mut(&input) {
            found.members.push(member);
            continue;
        }
        matches.insert(
            input.clone(),
            AssetMatch {
                input,
                observation,
                body_offset: None,
                chain: source.chain,
                blob: source.blob,
                source_version: source.version,
                size,
                members: vec![member],
                names: vec![],
                media_types: vec![],
                declared_sizes: vec![size],
            },
        );
    }
    Ok(())
}

/// The import namespaces under which a message's source input was read.
fn import_scopes(conn: &Connection, input: &str, chain: i64) -> Result<Vec<String>> {
    let mut scopes = conn.prepare_cached(
        "SELECT DISTINCT import_id FROM import_member
         WHERE input=?1 AND chain=?2 AND body_hash IS NOT NULL ORDER BY import_id",
    )?;
    let scopes = scopes
        .query_map(params![input, chain], |r| r.get::<_, String>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(scopes)
}

/// Members of one import namespace that carry `source_id`, grouped by the
/// input holding their bytes, with the names the namespace's sidecars give.
fn scope_matches(
    conn: &Connection,
    scope: &str,
    source_id: &str,
    size: Option<u64>,
    matches: &mut BTreeMap<String, AssetMatch>,
) -> Result<()> {
    let mut stmt = conn.prepare_cached(
        "SELECT m.input,m.member,m.observation FROM import_member m
         WHERE m.import_id=?1 AND m.source_id=?2 ORDER BY m.input,m.member,m.observation",
    )?;
    let mut inputs = BTreeSet::new();
    for row in stmt.query_map(params![scope, source_id], |r| {
        <(String, String, String)>::try_from(r)
    })? {
        let (input, member, observation) = row?;
        let Some(current) = received_source(conn, &input, &observation)? else {
            continue;
        };
        if size.is_some_and(|size| current.length != size) {
            continue;
        }
        inputs.insert(input.clone());
        let asset = matches.entry(input.clone()).or_insert_with(|| AssetMatch {
            input,
            observation,
            body_offset: None,
            chain: current.chain,
            blob: current.blob,
            source_version: current.version,
            size: current.length,
            members: Vec::new(),
            names: Vec::new(),
            media_types: Vec::new(),
            declared_sizes: Vec::new(),
        });
        asset.members.push(member);
    }
    if inputs.is_empty() {
        return Ok(());
    }
    // A sidecar describes this ID throughout the namespace. Read it once
    // against its accepted revision, even with many same-ID members.
    let mut meta=conn.prepare_cached(
        "SELECT DISTINCT x.name,x.media_type,x.size FROM import_member m
         JOIN import_asset_metadata x ON x.input=m.input AND x.sidecar=m.sidecar AND x.revision=m.revision
         JOIN import_asset_sidecar s ON s.input=x.input AND s.sidecar=x.sidecar AND s.revision=x.revision
         WHERE m.import_id=?1 AND x.source_id=?2 AND m.sidecar IS NOT NULL AND m.body_hash IS NOT NULL
           AND s.error IS NULL AND s.version=?3")?;
    for row in meta.query_map(params![scope, source_id, super::RULES], |r| {
        <(Option<String>, Option<String>, Option<String>)>::try_from(r)
    })? {
        let (name, media, size) = row?;
        let size = size
            .map(|size| {
                size.parse::<u64>().map_err(|error| {
                    StoreError::stored(2, format!("invalid declared asset size {size:?}: {error}"))
                })
            })
            .transpose()?;
        for input in &inputs {
            let asset = matches.get_mut(input).expect("the member was matched");
            asset.names.extend(name.iter().cloned());
            asset.media_types.extend(media.iter().cloned());
            asset.declared_sizes.extend(size);
        }
    }
    Ok(())
}

/// The BLAKE3 hash of a pinned member's bytes, read in fixed-size chunks.
fn hash_member(
    reader: &AssetRead<'_>,
    input: &str,
    chain: i64,
    pin: &AssetSource,
) -> Result<BlobHash> {
    let size = pin.length;
    let mut source = reader
        .chain(input, chain, 0..size)?
        .reader(Arc::new(reader.archive.blobs()?));
    let mut buffer = [0u8; 64 * 1024];
    let mut digest = blake3::Hasher::new();
    let mut length = 0u64;
    loop {
        reader.check()?;
        let read = source.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
        length = length
            .checked_add(read as u64)
            .ok_or_else(|| crate::StoreError::stored_data("attachment size overflow"))?;
    }
    if length != size {
        return Err(crate::StoreError::stored_data(
            "pinned attachment length differs",
        ));
    }
    Ok(BlobHash(*digest.finalize().as_bytes()))
}

fn unique<T: Ord>(values: &mut Vec<T>) {
    values.sort_unstable();
    values.dedup();
}
