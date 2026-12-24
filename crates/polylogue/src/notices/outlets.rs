//! Commit each attempt before handing it to an external process. A crash
//! after handoff leaves an unknown outcome, never permission to retry.
use super::*;
use polylogue_model::{
    BlobHash,
    notice::{Metadata, Outlet},
    user::Delivery as PreparedDelivery,
};
use polylogue_reading::operation::Context;
use shared_signals::{
    AttemptResult, Channel, Decision, Delivery, DeliveryReceipt,
    notifications::{Notice, Outlets},
};
use signal_delivery::NotificationRequest;

fn prepare(
    d: &Daemon,
    checkpoint: &Checkpoint,
    delivery: Delivery,
) -> Result<PendingDelivery, HeldNoticeBody> {
    let fired = &delivery.fired;
    let mut refs: Vec<_> = fired
        .basis
        .iter()
        .map(|row| row.reference.clone())
        .collect();
    let mut reference = refs
        .first()
        .cloned()
        .unwrap_or_else(|| format!("delivery:{}", delivery.id()));
    let summary = format!("{} · {reference}", fired.rule_name);
    // Its row names a time, and `status` is where to look.
    if fired.trigger.rule.id == format!("builtin:{}", evaluate::CAPTURE_STALLED) {
        refs.clear();
        reference = "status".into();
    }
    let outlet = if delivery.decision == Decision::Run {
        let active = checkpoint
            .rules
            .iter()
            .find(|r| r.version == fired.trigger.rule)
            .ok_or("unknown outlet rule revision")?;
        let name = match fired.channel {
            Channel::Value => active.rule.target.clone(),
            Channel::Action => active.rule.command.clone(),
            _ => None,
        }
        .ok_or("no configured outlet for this channel")?;
        Some(Outlet {
            name,
            configuration: BlobHash::of(
                &serde_json::to_vec(&d.config.notices).map_err(|e| e.to_string())?,
            ),
        })
    } else {
        None
    };
    let notice = Notice {
        delivery_id: delivery.id().into(),
        product: "polylogue".into(),
        icon: String::new(),
        desktop_entry: None,
        rule: fired.rule_name.clone(),
        occurrence: fired.trigger.occurrence.id.clone(),
        summary: summary.clone(),
        body: String::new(),
        lines: vec![],
        command_hint: format!("polylogue {reference}"),
        reference,
        current: fired.current,
        transient: false,
        critical: false,
        outlets: Outlets::of(&delivery.decision),
        actions: vec![],
        showing: 0,
    };
    Ok(PendingDelivery {
        record: PreparedDelivery {
            recipient_kind: "operator".into(),
            recipient_id: None,
            sender: polylogue_model::DeliverySender::Signal,
            event: polylogue_model::DeliveryEvent::Signal,
            cwd: None,
            text: summary,
            refs,
            left_out: vec![],
            read_position: None,
            channel: None,
            control: None,
            chat: None,
        },
        metadata: Metadata {
            delivery,
            notice,
            outlet,
            execution: RunsHere::Live,
        },
    })
}

fn event(delivery: &Delivery, name: &str, at: i64, outcome: AttemptResult) -> Event {
    Event::Outlet {
        receipt: DeliveryReceipt {
            delivery_id: delivery.id().into(),
            at,
            outlet: name.into(),
            outcome,
        },
    }
}

pub(super) fn commit(
    d: &Daemon,
    context: &Context,
    prior: Option<BlobHash>,
    checkpoint: Checkpoint,
    deliveries: Vec<Delivery>,
) -> Result<Vec<PendingDelivery>, HeldNoticeBody> {
    let pending = deliveries
        .into_iter()
        .map(|delivery| prepare(d, &checkpoint, delivery))
        .collect::<Result<Vec<_>, _>>()?;
    let events = pending
        .iter()
        .filter_map(|p| {
            let delivery = &p.metadata.delivery;
            p.metadata
                .outlet
                .as_ref()
                .map(|outlet| event(delivery, &outlet.name, delivery.at, AttemptResult::Unknown))
        })
        .collect();
    persist(d, context, prior, checkpoint, pending.clone(), events)?;
    Ok(pending)
}

pub(super) async fn deliver(
    d: &Daemon,
    context: &Context,
    pending: Vec<PendingDelivery>,
    requests: &tokio::sync::mpsc::UnboundedSender<NotificationRequest>,
) -> Result<(), HeldNoticeBody> {
    for item in pending {
        let Metadata {
            delivery,
            notice,
            outlet,
            ..
        } = item.metadata;
        if delivery.decision.interrupts() {
            requests
                .send(NotificationRequest::Deliver(Box::new(notice)))
                .map_err(|error| format!("desktop delivery: {error}"))?;
        } else if let Some(outlet) = outlet {
            let result = match delivery.fired.channel {
                Channel::Value => {
                    d.config
                        .notices
                        .value(
                            &outlet.name,
                            serde_json::to_vec(&delivery).map_err(|e| e.to_string())?,
                            |_, _, _| async {
                                AttemptResult::NotSent(
                                    "standalone loopback targets are disabled".into(),
                                )
                            },
                        )
                        .await
                }
                Channel::Action => {
                    d.config
                        .notices
                        .action(&outlet.name, &notice.reference)
                        .await
                }
                _ => return Err("notice has no command or value".into()),
            };
            let (prior, checkpoint) = load_or_initial(d, &d.reads.reader()?, context)?;
            let at = d.config.requests.now().unix_ms();
            persist(
                d,
                context,
                prior,
                checkpoint,
                vec![],
                vec![event(&delivery, &outlet.name, at, result)],
            )?;
        }
    }
    Ok(())
}
