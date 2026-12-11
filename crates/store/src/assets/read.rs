use super::*;
use polylogue_model::attachment_binding::{AttachmentBinding, AttachmentNamespace, AttachmentSlot};
use polylogue_model::bundle::{self, Record};
use polylogue_model::{Attachment, BlobHash, MessageId};
use std::collections::{BTreeMap, BTreeSet, HashMap};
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
    pub source: Attachment,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    alternate_blob: Option<BlobHash>,
    pub state: AttachmentState,
    pub matches: Vec<AssetMatch>,
    pub binding: String,
}

impl AttachmentResolution {
    pub fn inline_blob(&self) -> Option<BlobHash> {
        self.source.blob.or(self.alternate_blob)
    }
}

impl Reader<'_> {
    /// Resolve a recorded attachment through current statements of the shown
    /// content. Historical observations cannot authorize removed bytes.
    pub fn attachment(
        &self,
        message: &MessageId,
        block: usize,
        attachment_index: usize,
    ) -> Result<AttachmentResolution> {
        let conn = self.conn()?;
        let (version,piece,source_input,source_chain,origin):(Vec<u8>,crate::content::ContentPiece,String,i64,String)=conn.query_row(
            concat!(
                "SELECT m.version_hash,b.content_group,b.content_start,b.content_length,b.data_length,i.id,m.source_chain,i.origin
                 FROM message m JOIN input_key i ON i.pk=m.input_pk JOIN block b ON b.pk IN (",
                crate::ordered_blocks::block_ids_at_source_position!("m.pk"),
                ") WHERE m.id=?1 AND m.version_hash IS NOT NULL",
            ),
            params![message.to_string(),block.to_string(),i64::try_from(block).ok()],
            |r| Ok((r.get(0)?, crate::content::ContentPiece::of(r, 1)?, r.get(5)?, r.get(6)?, r.get(7)?))).optional()?
            .ok_or_else(||StoreError::NotFound(format!("attachment block {message}:{block}")))?;
        let body = crate::ordered_blocks::body(
            conn,
            &mut crate::content::Reader::default(),
            piece,
            false,
        )?;
        let Some(source) = body.attachments().get(attachment_index).cloned() else {
            return Err(polylogue_model::Reason::NoSuchAttachment {
                message: message.to_string(),
                block,
                attachment: attachment_index,
            }
            .into());
        };
        let is_ai_studio = origin == polylogue_sources::ai_studio::ORIGIN;
        let chatgpt = message.origin().as_str() == polylogue_sources::chatgpt::ORIGIN;
        let declared_size = if chatgpt { source.size } else { None };
        let mut scopes = attachment_scopes(conn, &source_input, source_chain, is_ai_studio)?;
        let mut matches = BTreeMap::new();
        let identity = source.source_id.as_deref().filter(|id| !id.is_empty());
        let mut candidate_count = None;
        if let Some(source_id) = identity {
            if is_ai_studio {
                drive::matches(
                    self,
                    conn,
                    &source_input,
                    source_chain,
                    source_id,
                    &mut matches,
                )?;
            }
            if origin == bundle::FORMAT && source.blob.is_none() && !scopes.is_empty() {
                let slot = AttachmentSlot {
                    block: block as u64,
                    attachment: attachment_index as u64,
                    source_id: source_id.to_owned(),
                    size: source.size,
                };
                let candidates: BTreeSet<_> = self
                    .bundle_bindings(message, &version)?
                    .into_iter()
                    .filter(|claim| binding_matches_slot(claim, &slot))
                    .flat_map(|claim| claim.candidates.into_iter().map(|c| (c.hash, c.size)))
                    .filter(|&(_, size)| declared_size.is_none_or(|expected| size == expected))
                    .collect();
                for &(hash, size) in &candidates {
                    for scope in &scopes {
                        bundle_matches(conn, scope, hash, size, &mut matches)?;
                    }
                }
                candidate_count = Some(candidates.len());
            } else {
                let mut known = HashMap::new();
                for scope in &scopes {
                    if is_ai_studio {
                        takeout_matches(conn, scope, &source_input, source_id, &mut matches)?;
                    } else {
                        scope_matches(
                            conn,
                            scope,
                            source_id,
                            declared_size,
                            &mut known,
                            &mut matches,
                        )?;
                    }
                }
                if matches.is_empty()
                    && source.blob.is_none()
                    && chatgpt
                    && matches!(
                        origin.as_str(),
                        polylogue_sources::chatgpt::ORIGIN
                            | polylogue_sources::browser_capture::ORIGIN
                    )
                {
                    let alternatives = matching_chatgpt_export_scopes(conn, message)?;
                    for scope in &alternatives {
                        scope_matches(
                            conn,
                            scope,
                            source_id,
                            declared_size,
                            &mut known,
                            &mut matches,
                        )?;
                    }
                    if !matches.is_empty() {
                        scopes.extend(alternatives);
                        scopes.sort_unstable();
                        scopes.dedup();
                    }
                }
            }
        }
        let mut matches = matches.into_values().collect::<Vec<_>>();
        for asset in &mut matches {
            unique(&mut asset.members);
            unique(&mut asset.names);
            unique(&mut asset.media_types);
            unique(&mut asset.declared_sizes);
        }
        let captured_origin = match origin.as_str() {
            "claude-design" => Some("claude-design"),
            polylogue_sources::chatgpt::ORIGIN | polylogue_sources::browser_capture::ORIGIN
                if chatgpt =>
            {
                Some(polylogue_sources::browser_capture::ORIGIN)
            }
            _ => None,
        };
        let alternate_blobs = match (identity, captured_origin) {
            (Some(id), Some(capture)) if source.blob.is_none() && matches.is_empty() => {
                captured_attachment_blobs(conn, message, capture, id, source.size)?
            }
            _ => BTreeSet::new(),
        };
        let alternate_blob = if alternate_blobs.len() == 1 {
            alternate_blobs.first().copied()
        } else {
            None
        };
        let state = match (candidate_count, matches.len()) {
            _ if alternate_blobs.len() > 1 => AttachmentState::Ambiguous,
            _ if alternate_blob.is_some() => AttachmentState::Available,
            (Some(2..), _) | (_, 2..) => AttachmentState::Ambiguous,
            (_, 1) => AttachmentState::Available,
            (Some(0), _) => AttachmentState::Unknown,
            (_, 0) if scopes.is_empty() || identity.is_none() => AttachmentState::Unknown,
            _ => AttachmentState::Unavailable,
        };
        let mut binding = serde_json::to_vec(&(
            message,
            block,
            attachment_index,
            &version,
            &source,
            &scopes,
            &matches,
        ))?;
        if !alternate_blobs.is_empty() {
            binding.extend(serde_json::to_vec(&alternate_blobs)?);
        }
        let binding = blake3::hash(&binding).to_hex().to_string();
        Ok(AttachmentResolution {
            message: message.clone(),
            block,
            attachment_index,
            source,
            alternate_blob,
            state,
            matches,
            binding,
        })
    }

    fn bundle_bindings(
        &self,
        message: &MessageId,
        version: &[u8],
    ) -> Result<Vec<AttachmentBinding>> {
        let source = self
            .stored_record(crate::items::RecordTable::Message, &message.to_string())?
            .ok_or_else(|| StoreError::stored_data("bundle message has no stored source record"))?;
        match serde_json::from_slice::<Record>(&source.bytes)? {
            Record::Message(record)
                if record.message.id == *message
                    && record.source_version.0.as_slice() == version =>
            {
                Ok(record.bindings)
            }
            _ => Err(StoreError::stored_data(
                "bundle source record differs from the selected message",
            )),
        }
    }
}

/// A current capture can preserve a body omitted by the displayed statement.
/// Match the native file identity inside the same stated message and chat.
/// Distinct bodies for that identity are ambiguous.
fn captured_attachment_blobs(
    conn: &Connection,
    message: &MessageId,
    captured_origin: &str,
    source_id: &str,
    size: Option<u64>,
) -> Result<BTreeSet<BlobHash>> {
    let mut statement = conn.prepare_cached(
        "SELECT other.input_pk, other.chain, other.message_id
         FROM message shown JOIN session chat ON chat.pk = shown.session_pk
         JOIN message_other_parse other ON other.message_pk = shown.pk
         JOIN input_key source ON source.pk = other.input_pk
         JOIN parse_state parsed ON parsed.input_pk = other.input_pk AND parsed.chain = other.chain
         WHERE shown.id = ?1 AND chat.origin = ?2 AND source.origin = ?3
           AND other.session_id = coalesce(shown.stated_session, chat.id)
           AND other.message_id = coalesce(shown.stated_id, shown.id)
           AND parsed.state = 'parsed'
           AND other.chain = (SELECT revision.chain FROM inputs.revision revision
                              WHERE revision.input = source.id ORDER BY revision.number DESC LIMIT 1)",
    )?;
    let versions = statement.query_map(
        params![
            message.to_string(),
            message.origin().as_str(),
            captured_origin
        ],
        |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, i64>(1)?,
                row.get::<_, String>(2)?,
            ))
        },
    )?;
    let mut content = crate::content::Reader::default();
    let mut blobs = BTreeSet::new();
    for version in versions {
        let (input, chain, id) = version?;
        if let Some(parse) =
            crate::writer::parses::read_parse(conn, &mut content, input, chain, &id)?
        {
            blobs.extend(
                parse
                    .message
                    .blocks
                    .iter()
                    .flat_map(|block| block.attachments())
                    .filter_map(|attachment| {
                        if attachment.source_id.as_deref() == Some(source_id)
                            && size.is_none_or(|size| attachment.size == Some(size))
                        {
                            attachment.blob
                        } else {
                            None
                        }
                    }),
            );
        }
    }
    Ok(blobs)
}

/// Another native export can supply the selected slot only when its current
/// message statement attests the same block contents and original ordinals.
fn matching_chatgpt_export_scopes(
    conn: &Connection,
    message: &MessageId,
) -> Result<BTreeSet<String>> {
    let mut statement = conn.prepare_cached(
        "SELECT source.id, other.chain
         FROM message shown JOIN session conversation ON conversation.pk = shown.session_pk
         JOIN message_other_parse other ON other.message_pk = shown.pk
         JOIN input_key source ON source.pk = other.input_pk
         JOIN parse_state parsed ON parsed.input_pk = other.input_pk AND parsed.chain = other.chain
         WHERE shown.id = ?1 AND conversation.origin = ?2 AND source.origin = ?2
           AND other.session_id = coalesce(shown.stated_session, conversation.id)
           AND other.blocks_hash = shown.blocks_hash AND other.block_shape = shown.block_shape
           AND parsed.state = 'parsed'
           AND other.chain = (SELECT revision.chain FROM inputs.revision revision
                              WHERE revision.input = source.id ORDER BY revision.number DESC LIMIT 1)",
    )?;
    let sources = statement
        .query_map(
            params![message.to_string(), polylogue_sources::chatgpt::ORIGIN],
            |row| Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?)),
        )?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let mut scopes = BTreeSet::new();
    for (input, chain) in sources {
        scopes.extend(import_scopes(conn, &input, chain)?);
    }
    Ok(scopes)
}

fn binding_matches_slot(binding: &AttachmentBinding, slot: &AttachmentSlot) -> bool {
    binding.block == slot.block
        && binding.attachment == slot.attachment
        && binding.source_id == slot.source_id
}

/// A portable candidate grants access only through a matching member admitted
/// with the receiving import. Provider IDs and archive-wide blobs are not proof.
fn bundle_matches(
    conn: &Connection,
    scope: &str,
    hash: BlobHash,
    size: u64,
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
    let Some(current) = asset_source(conn, conn, &input, None)? else {
        return Ok(());
    };
    if current.length != size || current.blob != Some(hash) {
        return Ok(());
    }
    while let Some(member) = members.next()? {
        let pin = if size == 0 {
            let Some(pin) = super::empty::source(
                conn,
                conn,
                &input,
                current.chain,
                Some(&member.get::<_, String>(1)?),
                None,
            )?
            else {
                continue;
            };
            pin
        } else {
            current.clone()
        };
        matches
            .entry(input.clone())
            .or_insert_with(|| AssetMatch {
                input: input.clone(),
                chain: pin.chain,
                blob: pin.blob,
                source_version: pin.version,
                size,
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

/// AI Studio imports made before attachment support may have no projected
/// member for the prompt. The receiving observation still records the scope.
fn attachment_scopes(
    conn: &Connection,
    input: &str,
    chain: i64,
    ai_studio: bool,
) -> Result<Vec<String>> {
    if !ai_studio {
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

/// An AI Studio export records IDs but may hold the bodies under other names.
/// A sidecar names the exact original container and the expected body hash.
/// Both the prompt and the receiving member must be in that container.
/// An older import may have expanded an attachment that is itself a ZIP.
/// Its directory still records the whole hash, and a later receiving
/// observation must record the original member's complete bytes.
fn takeout_matches(
    conn: &Connection,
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
             AND sidecar.sidecar=metadata.sidecar AND sidecar.error IS NULL
         JOIN inputs.container_member body ON body.container=metadata.container
             AND ((body.kind='file' AND body.input=lower(hex(metadata.blob)))
                  OR (body.kind='container' AND body.nested=metadata.blob))
         JOIN inputs.observation admission ON admission.input=lower(hex(metadata.blob))
             AND json_extract(admission.details_json,'$.import.import_id')=?1
             AND json_extract(admission.details_json,'$.import.member')=CAST(body.path_bytes AS TEXT)
         WHERE prompt.input=?2 AND prompt.kind='file' AND metadata.source_id=?3
           AND CAST(prompt.path_bytes AS TEXT) GLOB 'Takeout/Drive/Google AI Studio/*'
           AND CAST(body.path_bytes AS TEXT) GLOB 'Takeout/Drive/Google AI Studio/*'
           AND metadata.size=CAST(body.length AS TEXT)
         ORDER BY admission.input, admission.id",
    )?;
    let rows = query.query_map(params![scope, prompt, source_id], |row| {
        <(String, String, String, u64, Vec<u8>)>::try_from(row)
    })?;
    for row in rows {
        let (input, observation, member, size, hash) = row?;
        let blob = BlobHash(hash.try_into().map_err(|_| {
            StoreError::stored_data("an AI Studio asset has an invalid stored hash")
        })?);
        if let Some(found) = matches.get_mut(&input) {
            found.members.push(member);
            continue;
        }
        let Some(source) = asset_source(conn, conn, &input, None)? else {
            continue;
        };
        let source = if size == 0 {
            let Some(bound) =
                super::empty::source(conn, conn, &input, source.chain, Some(&observation), None)?
            else {
                continue;
            };
            bound
        } else {
            source
        };
        if source.length != size || source.blob != Some(blob) {
            continue;
        }
        matches.insert(
            input.clone(),
            AssetMatch {
                input,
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
pub(super) fn import_scopes(conn: &Connection, input: &str, chain: i64) -> Result<Vec<String>> {
    let mut scopes = conn.prepare(
        "SELECT DISTINCT own.import_id FROM import_member own
        JOIN inputs.observation o ON o.id=own.observation AND o.input=own.input
        LEFT JOIN inputs.revision r ON r.input=o.input AND r.number=o.revision
        WHERE own.input=?1 AND coalesce(o.chain,r.chain)=?2
          AND json_extract(o.details_json,'$.import.import_id')=own.import_id
        ORDER BY own.import_id",
    )?;
    let scopes = scopes
        .query_map(params![input, chain], |r| r.get::<_, String>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(scopes)
}

/// Members of one import namespace that carry `source_id`, grouped by the
/// input holding their bytes, with the names the namespace's sidecars give.
pub(super) fn scope_matches(
    conn: &Connection,
    scope: &str,
    source_id: &str,
    size: Option<u64>,
    known: &mut std::collections::HashMap<String, Option<AssetSource>>,
    matches: &mut std::collections::BTreeMap<String, AssetMatch>,
) -> Result<()> {
    let mut stmt = conn.prepare(
        "SELECT DISTINCT m.input,m.member,m.observation FROM import_member m
        WHERE m.import_id=?1 AND m.source_id=?2
          AND EXISTS(SELECT 1 FROM inputs.revision r WHERE r.input=m.input)
        ORDER BY m.input,m.member,m.observation",
    )?;
    for row in stmt.query_map(params![scope, source_id], |r| {
        <(String, String, String)>::try_from(r)
    })? {
        let (input, member, observation) = row?;
        if !known.contains_key(&input) {
            known.insert(input.clone(), asset_source(conn, conn, &input, None)?);
        }
        let Some(mut current) = known[&input].clone() else {
            continue;
        };
        if size.is_some_and(|size| current.length != size) {
            continue;
        }
        if current.length == 0 {
            let Some(bound) =
                super::empty::source(conn, conn, &input, current.chain, Some(&observation), None)?
            else {
                continue;
            };
            current = bound;
        }
        let asset = matches.entry(input.clone()).or_insert_with(|| AssetMatch {
            input,
            chain: current.chain,
            blob: current.blob,
            source_version: current.version.clone(),
            size: current.length,
            members: Vec::new(),
            names: Vec::new(),
            media_types: Vec::new(),
            declared_sizes: Vec::new(),
        });
        asset.members.push(member);
        let mut meta=conn.prepare_cached("SELECT x.name,x.media_type,x.size,m.input,s.source_version FROM import_member m
            JOIN import_asset_metadata x ON x.input=m.input AND x.sidecar=m.sidecar
            JOIN import_asset_sidecar s ON s.input=x.input AND s.sidecar=x.sidecar AND s.error IS NULL
            WHERE m.import_id=?1 AND x.source_id=?2 AND m.sidecar IS NOT NULL
              AND EXISTS(SELECT 1 FROM inputs.revision r WHERE r.input=m.input)
            ORDER BY m.input,x.position")?;
        for row in meta.query_map(params![scope, source_id], |r| {
            <(
                Option<String>,
                Option<String>,
                Option<String>,
                String,
                String,
            )>::try_from(r)
        })? {
            let (name, media, size, input, recorded) = row?;
            if !known.contains_key(&input) {
                known.insert(input.clone(), asset_source(conn, conn, &input, None)?);
            }
            if known[&input].as_ref().map(|source| source.version.as_str())
                != Some(recorded.as_str())
            {
                continue;
            }
            asset.names.extend(name);
            asset.media_types.extend(media);
            if let Some(size) = size {
                asset.declared_sizes.push(size.parse().map_err(|error| {
                    crate::StoreError::stored(
                        2,
                        format!("invalid declared asset size {size:?}: {error}"),
                    )
                })?);
            }
        }
    }
    Ok(())
}

impl Reader<'_> {
    /// Stated bindings for the stored bytes behind a message's attachments, for
    /// slots no stored binding covers. Each import namespace that read the
    /// message's shown source states one binding per slot: its candidates are the
    /// complete bytes of the members carrying the slot's source ID, and none
    /// when no such member is stored.
    pub fn current_attachment_bindings(
        &self,
        message: &MessageId,
        source_version: BlobHash,
        slots: &[AttachmentSlot],
    ) -> Result<Vec<AttachmentBinding>> {
        use polylogue_model::attachment_binding::{AttachmentCandidate, StatedAttachmentSource};
        if slots.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.conn()?;
        let mut shown = conn.prepare(
            "SELECT i.id,m.source_chain,i.origin FROM message m
             JOIN input_key i ON i.pk=m.input_pk
             WHERE m.id=?1 AND m.version_hash=?2 ORDER BY i.id,m.source_chain",
        )?;
        let shown = shown
            .query_map(
                params![message.to_string(), source_version.0.as_slice()],
                |r| <(String, i64, String)>::try_from(r),
            )?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let mut stated = Vec::new();
        for (input, chain, origin) in shown {
            let is_ai_studio = origin == polylogue_sources::ai_studio::ORIGIN;
            let scopes = attachment_scopes(conn, &input, chain, is_ai_studio)?;
            if scopes.is_empty() {
                continue;
            }
            if origin == bundle::FORMAT {
                let bindings = self.bundle_bindings(message, &source_version.0)?;
                for scope in scopes {
                    let context = AttachmentNamespace {
                        input: input.clone(),
                        chain,
                        import_id: scope,
                    };
                    stated.extend(
                        bindings
                            .iter()
                            .filter(|claim| {
                                slots.iter().any(|slot| binding_matches_slot(claim, slot))
                            })
                            .cloned()
                            .map(|mut claim| {
                                claim.exported_from = context.clone();
                                claim
                            }),
                    );
                }
                continue;
            }
            for scope in scopes {
                let namespace = AttachmentNamespace {
                    input: input.clone(),
                    chain,
                    import_id: scope.clone(),
                };
                for slot in slots {
                    let mut known = std::collections::HashMap::new();
                    let mut matches = std::collections::BTreeMap::new();
                    if is_ai_studio {
                        takeout_matches(conn, &scope, &input, &slot.source_id, &mut matches)?;
                    } else {
                        let size =
                            if message.origin().as_str() == polylogue_sources::chatgpt::ORIGIN {
                                slot.size
                            } else {
                                None
                            };
                        scope_matches(
                            conn,
                            &scope,
                            &slot.source_id,
                            size,
                            &mut known,
                            &mut matches,
                        )?;
                    }
                    let mut candidates =
                        std::collections::BTreeMap::<([u8; 32], u64), AttachmentCandidate>::new();
                    for (_, mut asset) in matches {
                        unique(&mut asset.members);
                        unique(&mut asset.names);
                        unique(&mut asset.media_types);
                        unique(&mut asset.declared_sizes);
                        let hash = match asset.blob {
                            Some(hash) => hash,
                            None => {
                                let pin = AssetSource {
                                    chain: asset.chain,
                                    length: asset.size,
                                    version: asset.source_version.clone(),
                                    blob: None,
                                };
                                hash_member(self, &asset.input, asset.chain, &pin)?
                            }
                        };
                        candidates
                            .entry((hash.0, asset.size))
                            .or_insert_with(|| AttachmentCandidate {
                                hash,
                                size: asset.size,
                                sources: Vec::new(),
                            })
                            .sources
                            .push(StatedAttachmentSource {
                                namespace: Some(AttachmentNamespace {
                                    input: asset.input.clone(),
                                    chain: asset.chain,
                                    import_id: scope.clone(),
                                }),
                                input: asset.input,
                                chain: asset.chain,
                                source_version: asset.source_version,
                                members: asset.members,
                                names: asset.names,
                                media_types: asset.media_types,
                                declared_sizes: asset.declared_sizes,
                            });
                    }
                    stated.push(AttachmentBinding {
                        source_version,
                        namespace: namespace.clone(),
                        exported_from: namespace.clone(),
                        prior_exports: Vec::new(),
                        block: slot.block,
                        attachment: slot.attachment,
                        source_id: slot.source_id.clone(),
                        candidates: candidates.into_values().collect(),
                    });
                }
            }
        }
        Ok(stated)
    }
}

/// The BLAKE3 hash of a pinned member's bytes, read in fixed-size chunks.
fn hash_member(
    reader: &Reader<'_>,
    input: &str,
    chain: i64,
    pin: &AssetSource,
) -> Result<BlobHash> {
    if pin.length == 0 {
        return Ok(BlobHash::of(&super::empty::read(reader, pin)?));
    }
    let size = pin.length;
    let mut source = reader
        .stored_chain(input, chain, size)?
        .reader(Arc::new(reader.blob_reader()?));
    let mut buffer = [0u8; 64 * 1024];
    let mut digest = blake3::Hasher::new();
    let mut length = 0u64;
    loop {
        reader.conn()?;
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

fn unique<T: Ord + Clone>(values: &mut Vec<T>) {
    *values = values
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
}
