use super::*;

/// A decision always names the displayed delivery. Never substitute the next
/// request in a conversation if another client answered this one first.
pub fn held(listed: &Listed<'_>) -> String {
    let content = part("Held web turns", listed, |reply| {
        let rows = reply["rows"].as_array().map_or(&[][..], Vec::as_slice);
        maud::html! {
            @if rows.is_empty() { p { "No held web turns on this page." } }
            @for row in rows {
                @let turn = &row["chat"];
                @if let (Some(id),Some(provider),Some(text)) = (row["id"].as_str(),turn["provider"].as_str(),turn["text"].as_str()) {
                    article class="held-turn" {
                        h3 { (provider) " · " (turn["conversation"].as_str().unwrap_or("New conversation")) }
                        pre { (text) }
                        @if let Some(files) = turn["attachments"].as_array() {
                            @for file in files { p { (file["name"].as_str().unwrap_or("Attachment")) " · " (file["size"]) " bytes" } }
                        }
                        (decision(id,None,false))
                    }
                } @else { p role="alert" { "Turn details unavailable. Review the delivery before answering." } }
            }
        }.into_string()
    });
    maud::html! { div id="held" { (maud::PreEscaped(content)) } }.into_string()
}

fn decision(id: &str, session: Option<&str>, text: bool) -> maud::Markup {
    let path = if session.is_some() {
        "/api/v1/rows"
    } else {
        "/api/v1/internal/chat/answer"
    };
    maud::html! {
        form method="post" action=(path) data-answer="" {
            input type="hidden" name="id" value=(id);
            @if let Some(target) = session { input type="hidden" name="target" value=(target); }
            input type="hidden" name="request_id" value=(polylogue_store::user_writes::new_request_id());
            @if text {
                label { "Your answer " textarea name="value" required {} }
                button { "Send answer" }
            } @else {
                label { "Reason (optional) " input name="reason"; }
                button name="value" value="deny" { "Deny" }
                button name="value" value="allow" { @if session.is_some() { "Allow once" } @else { "Allow submission" } }
            }
        }
    }
}

pub fn permissions(listed: &Listed<'_>) -> String {
    let content = maud::html! {
        section class="home-section" {
            h2 { "Hosted requests" }
            (maud::PreEscaped(answer_content(&[(listed.answer, listed.command)])))
            @if let Some(reply) = listed.answer.value() {
                @let requests = reply["requests"].as_array().map_or(&[][..], Vec::as_slice);
                @if requests.is_empty() { p { "No pending hosted requests." } }
                @for item in requests {
                    @let session = item["session"].as_str().unwrap_or_default();
                    article class="held-turn" {
                        h3 { (session) }
                        @if let Some(id) = item["id"].as_str().filter(|_| !item["request"].is_null()) {
                            pre { (format!("{:#}",item["request"])) }
                            (decision(id,Some(session),item["asks_for_text"]==true))
                        } @else {
                            p role="alert" { (item["error"].as_str().unwrap_or("Request details unavailable. Check the host before answering.")) }
                        }
                    }
                }
            }
        }
    };
    maud::html! { div id="permissions" { (content) } }.into_string()
}
