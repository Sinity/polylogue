//! Reference membership in a unit's own rows is shared by lowering, pinned reads and metadata fingerprints.
use polylogue_model::Reference;
use polylogue_query::ast::Unit;

pub(crate) fn membership(
    unit: Unit,
    reference: &Reference,
    bind: &mut dyn FnMut(String) -> String,
) -> Option<String> {
    if let Reference::Page(page) = reference {
        return page_members(
            unit,
            &bind(page.root.clone()),
            page.revision.clone().map(bind).as_deref(),
        );
    }
    if let Reference::Span { container, .. } = reference {
        return membership(unit, container, bind);
    }
    let block_match = match reference {
        Reference::Block { n, .. } => {
            let stored = i64::try_from(*n).map_or_else(|_| "NULL".into(), |n| n.to_string());
            format!(
                " AND (b.source_position='{n}' OR (b.source_position IS NULL AND b.position={stored}))"
            )
        }
        _ => String::new(),
    };
    let messages = match reference {
        Reference::Message(id) => Some(format!(
            "SELECT m.pk,m.session_pk FROM message m WHERE m.id={}",
            crate::chain_names::resolved_message_sql(id, bind)
        )),
        Reference::Block { message, .. } => Some(format!(
            "SELECT m.pk,m.session_pk FROM message m WHERE m.id={} AND EXISTS(SELECT 1 FROM block b WHERE b.message_pk=m.pk{block_match})",
            crate::chain_names::resolved_message_sql(message, bind)
        )),
        Reference::MessageRange { first, last } => {
            let first = crate::chain_names::resolved_message_sql(first, bind);
            let last = crate::chain_names::resolved_message_sql(last, bind);
            Some(format!(
                "SELECT m.pk,m.session_pk FROM message m JOIN message f ON f.id={first} JOIN message l ON l.id={last} WHERE m.session_pk=f.session_pk AND f.session_pk=l.session_pk AND (m.session_order,m.id)>=(f.session_order,f.id) AND (m.session_order,m.id)<=(l.session_order,l.id)"
            ))
        }
        _ => None,
    };
    Some(match unit {
        Unit::Sessions => match reference {
            Reference::Session(id) => {
                format!("SELECT pk FROM session WHERE id={}", bind(id.to_string()))
            }
            _ => {
                let messages = messages?;
                format!(
                    "SELECT q.session_pk AS pk FROM ({messages}) q JOIN message m ON m.pk=q.pk WHERE {}",
                    crate::session_sql::own_messages("m", None)
                )
            }
        },
        Unit::Messages => match reference {
            Reference::Session(id) => format!(
                "SELECT m.pk FROM message m JOIN session s ON s.pk=m.session_pk WHERE s.id={} AND {}",
                bind(id.to_string()),
                crate::session_sql::own_messages("m", None)
            ),
            _ => {
                let messages = messages?;
                format!("SELECT pk FROM ({messages})")
            }
        },
        Unit::ToolCalls if matches!(reference, Reference::ToolCall(..)) => {
            let Reference::ToolCall(session, call) = reference else {
                return None;
            };
            let bound = bind(session.to_string());
            let call = bind(call.clone());
            crate::session_sql::tool_call_membership(
                &bound,
                &call,
                session.origin().as_str() == "chatgpt",
            )
        }
        Unit::Blocks | Unit::ToolCalls => {
            let messages = messages?;
            if unit == Unit::Blocks {
                format!(
                    "SELECT b.pk FROM block b WHERE b.message_pk IN (SELECT pk FROM ({messages})){block_match}"
                )
            } else {
                format!(
                    "SELECT t.pk FROM tool_call t JOIN block b ON b.pk=t.call_block_pk WHERE b.message_pk IN (SELECT pk FROM ({messages})){block_match}"
                )
            }
        }
        Unit::Documents => {
            let Reference::Document(id) = reference else {
                return None;
            };
            format!("SELECT pk FROM document WHERE id={}", bind(id.to_string()))
        }
        Unit::Events => {
            let Reference::Event(id) = reference else {
                return None;
            };
            format!(
                "SELECT pk FROM event WHERE pk IN (SELECT value FROM json_each(pl_rows_found('event', {})))",
                bind(id.clone())
            )
        }
        Unit::Annotations => {
            let Reference::Annotation(revision) = reference else {
                return None;
            };
            let root = bind(revision.root.clone());
            let exact = revision
                .revision
                .as_ref()
                .map(|id| format!(" AND n.id={}", bind(id.clone())))
                .unwrap_or_default();
            format!("SELECT n.rowid AS pk FROM authored.annotation n WHERE n.root={root}{exact}")
        }
        Unit::Alternates => {
            let Reference::Alternate { revision, part } = reference else {
                return None;
            };
            let root = bind(revision.root.clone());
            let mut filter = format!("v.root={root}");
            if let Some(id) = &revision.revision {
                let id = bind(id.clone());
                filter.push_str(&format!(" AND v.id={id}"));
            }
            if let Some(part) = part {
                let part = i64::try_from(*part).ok()?;
                filter.push_str(&format!(
                    " AND EXISTS(SELECT 1 FROM authored.alternate_part p WHERE p.alternate=v.id AND p.position={part})"
                ));
            }
            format!("SELECT v.rowid AS pk FROM authored.alternate v WHERE {filter}")
        }
        Unit::Deliveries => {
            let Reference::Delivery(id) = reference else {
                return None;
            };
            format!(
                "SELECT rowid AS pk FROM authored.delivery WHERE id={}",
                bind(id.clone())
            )
        }
        _ => return None,
    })
}

/// Recorded conversation memberships include the statements attached to the
/// shown message and statements that name it without a projection.
pub(crate) fn message_sessions(message: &str) -> (&'static str, &str) {
    (
        "SELECT DISTINCT session.id FROM message_parse source
         JOIN session_name stated ON stated.stated_id=source.session_id JOIN session ON session.pk=stated.session_pk
         WHERE (pl_id_key(source.message_id)=pl_id_key(?1) AND source.message_id=?1)
            OR source.message_pk=(SELECT pk FROM message WHERE id=?1)
         ORDER BY session.id",
        message,
    )
}

/// Each reachable page contributes its current slots once, even in a cycle.
/// A session slot is a session, never an implicit expansion to its messages.
fn page_members(unit: Unit, name: &str, revision: Option<&str>) -> Option<String> {
    let selected = if let Some(id) = revision {
        format!("pg.root={name} AND pg.id={id}")
    } else {
        format!(
            "(pg.root={name} OR pl_lower(pg.key)=pl_lower({name}) OR {name}='*') AND pg.id IN (SELECT id FROM current_records)"
        )
    };
    let members=match unit {
        Unit::Slots=>"SELECT slot_key FROM placed",
        Unit::Annotations=>"SELECT slot_key FROM placed UNION SELECT n.rowid FROM authored.annotation n JOIN placed p
            ON p.target=pl_reference('annotation',n.root,n.id)
            OR (p.target=pl_reference('annotation',n.root) AND n.id IN (SELECT id FROM current_records))",
        Unit::Pages=>"SELECT n.rowid FROM authored.annotation n JOIN placed p
            ON p.target IN (pl_reference('page',n.root),pl_reference('page',n.key),pl_reference('page',n.root,n.id)) WHERE n.kind='page'",
        Unit::Sessions=>"SELECT s.pk FROM session s JOIN placed p ON p.target='session:'||s.id",
        Unit::Messages=>"SELECT m.pk FROM message m JOIN placed p ON m.id=pl_reference_message(p.target)
            UNION SELECT m.pk FROM placed p JOIN message f ON f.id=pl_range_endpoint(p.target,0)
            JOIN message l ON l.id=pl_range_endpoint(p.target,1) AND l.session_pk=f.session_pk
            JOIN message m ON m.session_pk=f.session_pk AND (m.session_order,m.id)>=(f.session_order,f.id)
            AND (m.session_order,m.id)<=(l.session_order,l.id)",
        Unit::Blocks=>"SELECT b.pk FROM placed p JOIN message m ON m.id=pl_reference_message(p.target)
            JOIN block b ON b.message_pk=m.pk AND coalesce(b.source_position,cast(b.position as text))=pl_reference_block(p.target)",
        Unit::ToolCalls=>"SELECT t.pk FROM placed p JOIN session s ON s.id=pl_reference_session(p.target)
            JOIN tool_call t ON t.session_pk=s.pk AND t.call_id=pl_reference_call(p.target)",
        Unit::Documents=>"SELECT d.pk FROM document d JOIN placed p ON p.target='document:'||d.id",
        Unit::Events=>"SELECT e.pk FROM event e JOIN placed p ON p.target='event:'||e.id",
        Unit::Deliveries=>"SELECT d.rowid FROM authored.delivery d JOIN placed p ON p.target='delivery:'||d.id",
        Unit::Results=>"SELECT r.rowid FROM authored.saved_result r JOIN placed p ON p.target='result:'||r.id",
        Unit::Alternates=>"SELECT a.rowid FROM authored.alternate a JOIN placed p ON p.target IN (pl_reference('alternate',a.root),pl_reference('alternate',a.root,a.id))",
        _=>return None,
    };
    let target = super::units::slot_target("slot");
    Some(format!("WITH RECURSIVE current_records(id) AS (
        SELECT id FROM authored.revision_standing WHERE kind='annotation' AND state='current'
    ), edges(owner,slot_key,target) AS (
        SELECT parent.ref,slot.rowid,{target} FROM authored.annotation slot
        JOIN current_records live ON live.id=slot.id
        JOIN authored.annotation_link parent ON parent.annotation=slot.id AND parent.role='slot_of'
        WHERE slot.kind='slot'
    ), reached(root) AS (
        SELECT pg.root FROM authored.annotation pg WHERE pg.kind='page' AND {selected}
        UNION
        SELECT child.root FROM reached JOIN edges e ON e.owner=pl_reference('page',reached.root)
        JOIN authored.annotation child ON child.kind='page' AND child.id IN (SELECT id FROM current_records)
          AND e.target IN (pl_reference('page',child.root),pl_reference('page',child.key),pl_reference('page',child.root,child.id))
    ), placed AS (
        SELECT e.slot_key,e.target FROM reached JOIN edges e ON e.owner=pl_reference('page',reached.root)
    ) {members}"))
}
