//! Plain-text views of `measure` answers. Unknown prints as `unknown`,
//! never as 0; partial money says how many responses it could not price.

use polylogue_model::money::usd_display;
use serde_json::Value;

/// Any measurement as indented JSON, for those without a text view.
pub fn json(data: &Value) -> String {
    format!("{}\n", crate::terminal::json(data, true))
}

/// `usage` and `cost`: tokens by kind and cost by model.
pub fn usage(data: &Value) -> String {
    crate::terminal::escape(&usage_at(data, ""))
}

fn answer_zone(data: &Value) -> jiff::tz::TimeZone {
    data["zone"]
        .as_str()
        .and_then(|name| jiff::tz::TimeZone::get(name).ok())
        .unwrap_or(jiff::tz::TimeZone::UTC)
}

fn time(ms: &Value, zone: &jiff::tz::TimeZone) -> String {
    ms.as_i64()
        .and_then(polylogue_model::Timestamp::from_unix_ms)
        .map(|t| polylogue_model::local_minute(t, zone))
        .unwrap_or_else(|| "unknown".into())
}

/// Token counts in k, M and B. The unit is chosen from the rounded figure, so
/// 999_999 reads `1.0M`, never `1000.0k`.
pub(crate) fn tokens(n: u64) -> String {
    const UNITS: [(f64, &str, usize); 3] = [(1e3, "k", 1), (1e6, "M", 1), (1e9, "B", 2)];
    if n < 1_000 {
        return n.to_string();
    }
    let mut unit = 0;
    loop {
        let (scale, suffix, digits) = UNITS[unit];
        let shown = format!("{:.digits$}", n as f64 / scale);
        let rounds_up = shown.parse::<f64>().is_ok_and(|value| value >= 1000.0);
        if rounds_up && unit + 1 < UNITS.len() {
            unit += 1;
        } else {
            return format!("{shown}{suffix}");
        }
    }
}

/// A known amount (`{"nusd": …, "usd": …}`) for a person.
fn amount(value: &Value) -> Option<String> {
    value["nusd"].as_i64().map(usd_display)
}

fn money(m: &Value) -> String {
    let unpriced = m["unpriced_messages"].as_u64().unwrap_or(0);
    let unknown = m["response_total_unknown"].as_bool() == Some(true);
    if unknown {
        return match amount(&m["known"]) {
            Some(usd) => format!("{usd} known + unknown response usage"),
            None => "unknown (response grouping unknown)".into(),
        };
    }
    match amount(&m["known"]) {
        None if unpriced > 0 => format!("unknown ({unpriced} unpriced)"),
        None => "unknown".into(),
        Some(usd) if unpriced > 0 => format!("{usd} + {unpriced} unpriced"),
        Some(usd) => usd,
    }
}

fn token_count(l: &Value) -> String {
    let n = l["tokens"].as_u64().unwrap_or(0);
    let unknown = l["unknown_messages"].as_u64().unwrap_or(0);
    if l["response_total_unknown"].as_bool() == Some(true) {
        return if n == 0 {
            "unknown".into()
        } else {
            format!("{} known + unknown response usage", tokens(n))
        };
    }
    if unknown > 0 && n == 0 {
        "unknown".into()
    } else if unknown > 0 {
        format!("{} (+{unknown} unreported)", tokens(n))
    } else {
        tokens(n)
    }
}

fn usage_at(u: &Value, indent: &str) -> String {
    let l = &u["tokens"];
    let mut out = format!(
        "{indent}{} responses in {} sessions · input {} · cached {} · cache write {} · output {} · reasoning {}\n\
         {indent}API-equivalent {} · tool-reported {}",
        u["messages"]
            .as_u64()
            .map_or_else(|| "unknown".into(), |n| n.to_string()),
        u["sessions"],
        token_count(&l["input"]),
        token_count(&l["cached_input"]),
        token_count(&l["cache_write"]),
        token_count(&l["output"]),
        token_count(&l["reasoning"]),
        money(&u["api_cost"]),
        money(&u["reported_cost"]),
    );
    if let Some(h) = u["hidden_sessions"].as_u64().filter(|&h| h > 0) {
        out.push_str(&format!(" · includes {h} hidden session(s)"));
    }
    out.push('\n');
    out.push_str(&recorded_usage(&u["recorded_usage"], indent));
    if indent.is_empty() {
        for m in u["by_model"].as_array().into_iter().flatten() {
            out.push_str(&format!(
                "  {:<34} {:>8} responses  out {:>8}  {}\n",
                m["model"].as_str().unwrap_or("(no model)"),
                m["messages"],
                token_count(&m["tokens"]["output"]),
                money(&m["api_cost"])
            ));
        }
        out.push_str(&format!(
            "prices: {}\n",
            u["price_catalog"].as_str().unwrap_or("")
        ));
        if let Some(models) = unpriced_models(&u["unpriced_models"]) {
            out.push_str(&format!("cost unknown: {models} responses\n"));
        }
    }
    out
}

/// `[{model, reason, count}, ...]` as `model (reason, count), ...`, or
/// `None` when empty.
fn unpriced_models(models: &Value) -> Option<String> {
    let models = models
        .as_array()?
        .iter()
        .map(|m| {
            let reason =
                serde_json::from_value::<polylogue_model::price::Unpriced>(m["reason"].clone())
                    .map_or_else(|_| m["reason"].to_string(), |reason| reason.words());
            format!(
                "{} ({reason}, {})",
                m["model"].as_str().unwrap_or(""),
                m["count"]
            )
        })
        .collect::<Vec<_>>();
    (!models.is_empty()).then(|| models.join(", "))
}

fn recorded_usage(usage: &Value, indent: &str) -> String {
    let Some(n) = usage["observations"].as_u64().filter(|n| *n > 0) else {
        return String::new();
    };
    let known = &usage["known_usage"];
    let count = |value: &Value| {
        value
            .as_u64()
            .map(tokens)
            .unwrap_or_else(|| "unknown".into())
    };
    let mut text = format!(
        "{indent}{n} recorded usage observations ({} measured completion observations, {} unconfirmed); {} have unknown spend time\n{indent}recorded known tokens: input {}, cached {}, output {}, reasoning {}\n",
        usage["measured_completion_observations"],
        usage["unconfirmed_observations"],
        usage["untimed_observations"],
        count(&known["input"]),
        count(&known["cached_input"]),
        count(&known["output"]),
        count(&known["reasoning"])
    );
    let usd = amount(&usage["known_api_cost"]).unwrap_or_else(|| "unknown".into());
    text.push_str(&format!(
        "{indent}recorded known API-equivalent {usd} ({} unpriced observations)\n",
        usage["unpriced_observations"]
    ));
    if let Some(models) = unpriced_models(&usage["unpriced_models"]) {
        text.push_str(&format!("{indent}cost unknown: {models} observations\n"));
    }
    text
}

pub fn quota(o: &Value) -> String {
    crate::terminal::escape(&quota_text(o))
}

fn quota_text(o: &Value) -> String {
    let zone = answer_zone(o);
    let mut out = String::new();
    for t in o["tools"].as_array().into_iter().flatten() {
        out.push_str(t["tool"].as_str().unwrap_or(""));
        if let Some(p) = t["plan"].as_str() {
            out.push_str(&format!(" · plan {p}"));
        }
        if let Some(c) = t["credits"].as_object() {
            out.push_str(&format!(
                " · credits {} (as of {})",
                c["balance"].as_str().unwrap_or("?"),
                time(&c["measured_at"], &zone)
            ));
        }
        out.push('\n');
        out.push_str(&recorded_usage(&t["recorded_usage"], "  "));
        if let Some(n) = t["stale_samples"].as_u64().filter(|&n| n > 0) {
            out.push_str(&format!(
                "  ignored quota samples: {n} (reported reset predates the sample)\n"
            ));
        }
        for usage in t["unplaced"].as_array().into_iter().flatten() {
            out.push_str(&format!(
                "  {}: {} recorded use; provider time and reset unknown\n",
                usage["limit"].as_str().unwrap_or(""),
                usage["used_percent"]
                    .as_f64()
                    .map_or_else(|| "unknown".into(), |p| format!("{p:.1}%"))
            ));
        }
        for w in t["windows"].as_array().into_iter().flatten() {
            let minutes = w["window_minutes"].as_i64().unwrap_or(0);
            let name = match minutes {
                polylogue_model::FIVE_HOUR_MINUTES => "5-hour".to_owned(),
                polylogue_model::WEEK_MINUTES => "weekly".to_owned(),
                m => format!("{m}-minute"),
            };
            let used = match w["used_percent"].as_f64() {
                Some(p) => format!("{p:.0}% used, {:.0}% left", (100.0 - p).max(0.0)),
                None => "use unknown".into(),
            };
            out.push_str(&format!(
                "  {name} {} ({}): {used} · resets {}",
                w["limit"].as_str().unwrap_or(""),
                w["source"].as_str().unwrap_or(""),
                time(&w["resets_at"], &zone),
            ));
            if let Some(s) = w["status"].as_str() {
                out.push_str(&format!(" · {s}"));
            }
            if let Some(b) = w["burn_percent_per_hour"].as_f64() {
                out.push_str(&format!(" · burn {b:.1}%/h"));
            }
            if !w["exhausted_at"].is_null() {
                out.push_str(&format!(" · used up {}", time(&w["exhausted_at"], &zone)));
            } else if w["lasts_to_reset"].as_bool() == Some(true) {
                out.push_str(" · lasts to reset");
            }
            out.push('\n');
            if let Some(r) = w["tokens_per_hour"].as_f64() {
                out.push_str(&format!(
                    "    {} tokens/h, projected {} at reset",
                    tokens(r as u64),
                    tokens(w["projected_tokens"].as_u64().unwrap_or(0))
                ));
                if let Some(usd) = amount(&w["api_cost_per_hour"]) {
                    out.push_str(&format!(
                        " · at least {usd}/h API-equivalent (priced responses only)"
                    ));
                }
                out.push('\n');
            }
            if w["usage"].is_object() {
                out.push_str(&usage_at(&w["usage"], "    "));
            } else {
                out.push_str(
                    "    window usage unknown (recorded usage has no provider spend time)\n",
                );
            }
        }
    }
    out
}

/// FailingCommand commands grouped by repository, most recent failure first.
pub fn failing(data: &Value, zone: &jiff::tz::TimeZone) -> String {
    crate::terminal::escape(&failing_text(data, zone))
}

fn failing_text(data: &Value, zone: &jiff::tz::TimeZone) -> String {
    let items = data.as_array().map_or(&[][..], Vec::as_slice);
    if items.is_empty() {
        return "no command's latest run failed\n".into();
    }
    // Repositories in the order of their most recent failure. The root commit
    // is the identity; repositories that share a display name stay apart.
    let mut groups: Vec<(&str, &str, Vec<String>)> = Vec::new();
    for u in items {
        let identity = u["repository"].as_str().unwrap_or("?");
        let label = u["repo"].as_str().unwrap_or(identity);
        let exit = u["exit_code"]
            .as_i64()
            .map_or(String::new(), |c| format!(" (exit {c})"));
        let since = match u["last_ok_at"] {
            Value::Null => "never succeeded".to_owned(),
            ref at => format!("last ok {}", time(at, zone)),
        };
        let line = format!(
            "  {}  failed {}{exit} in {} · {} failure(s) since ok · {since}\n",
            u["command"].as_str().unwrap_or("?"),
            time(&u["at"], zone),
            u["session"].as_str().unwrap_or("?"),
            u["failures_since_ok"],
        );
        match groups.iter_mut().find(|(known, ..)| *known == identity) {
            Some((.., lines)) => lines.push(line),
            None => groups.push((identity, label, vec![line])),
        }
    }
    let mut out = String::new();
    for (_, label, lines) in groups {
        out.push_str(&format!("{label}\n"));
        out.extend(lines);
    }
    out
}

/// `responses`: one line per response, its time, model, tokens and cost.
pub fn responses(data: &Value, zone: &jiff::tz::TimeZone) -> String {
    crate::terminal::escape(&responses_text(data, zone))
}

fn responses_text(data: &Value, zone: &jiff::tz::TimeZone) -> String {
    let rows = data["responses"].as_array().map_or(&[][..], Vec::as_slice);
    if rows.is_empty() {
        return "no responses\n".into();
    }
    let count = |row: &Value, key: &str| {
        row[key]
            .as_u64()
            .map_or_else(|| "unknown".to_owned(), tokens)
    };
    let mut out = String::new();
    for row in rows {
        out.push_str(&format!(
            "{}  {}  {}  in {} · cache read {} · cache write {} · out {} · reasoning {}  {}  {}\n",
            time(&row["at"], zone),
            row["model"].as_str().unwrap_or("(not recorded)"),
            row["id"].as_str().unwrap_or("?"),
            count(row, "input_tokens"),
            count(row, "cache_read_tokens"),
            count(row, "cache_write_tokens"),
            count(row, "output_tokens"),
            count(row, "reasoning_tokens"),
            amount(&row["cost"]).unwrap_or_else(|| "unknown cost".to_owned()),
            row["session"].as_str().unwrap_or("?"),
        ));
    }
    out
}

fn number(value: &Value) -> String {
    if value.is_null() {
        "unknown".into()
    } else {
        value.to_string()
    }
}

/// Billing projections keep units apart and label estimates and missing inputs.
pub fn outlook(data: &Value) -> String {
    crate::terminal::escape(&outlook_text(data))
}

fn outlook_text(data: &Value) -> String {
    if let Some(reason) = data["reason"].as_str() {
        let detail = if reason == "no_cycle_anchor" {
            "Set cycle_anchor_day in plan.<provider>."
        } else {
            "Configure plan.<provider> and choose --option provider:method."
        };
        return format!("Cost outlook unavailable: {reason}. {detail}\n");
    }
    let billing_time = |value: &Value| {
        value
            .as_i64()
            .and_then(|ms| jiff::Timestamp::from_millisecond(ms).ok())
            .map(|t| {
                t.to_zoned(jiff::tz::TimeZone::UTC)
                    .strftime("%Y-%m-%d %H:%M UTC")
                    .to_string()
            })
            .unwrap_or_else(|| "unknown".into())
    };
    let mut out = format!(
        "{} (estimate), method {}\nUTC billing window {} to {}\n",
        data["provider"].as_str().unwrap_or(""),
        data["projection_method"].as_str().unwrap_or(""),
        billing_time(&data["window"]["start"]),
        billing_time(&data["window"]["end"])
    );
    for segment in data["segments"].as_array().into_iter().flatten() {
        out.push_str(&format!(
            "{}: {} to {}\n",
            segment["plan"]["name"].as_str().unwrap_or(""),
            billing_time(&segment["from"]),
            billing_time(&segment["until"])
        ));
        for population in ["responses", "recorded_reports"] {
            if let Some(units) = segment[population].as_object() {
                for (unit, values) in units {
                    let (label, money) = match unit.as_str() {
                        "api_nusd" => ("API-equivalent USD", true),
                        "reported_nusd" => ("provider-reported USD", true),
                        other => (other, false),
                    };
                    let amount = |v: &Value| if money { nano_money(v) } else { number(v) };
                    out.push_str(&format!("{population}, {label}: {}used {}, projected {} (estimate); {} known items, {} unknown; {} observed days, {} missing days\n",if values["lower_bound"].as_bool()==Some(true){"at least "}else{""},amount(&values["used"]),amount(&values["projected"]),values["known_items"],values["unknown_items"],values["observed_days"],values["missing_days"].as_array().map_or(0,Vec::len)));
                }
            }
        }
        out.push_str(&format!(
            "Subscription price share: {}. Unknown-boundary items: {}; unconfirmed reports: {}\n",
            nano_money(&segment["subscription_price_share_nusd"]),
            segment["unknown_boundary_items"],
            segment["unconfirmed_reports"]
        ));
        let p = &segment["budget_pressure"];
        if p.is_object() {
            out.push_str(&format!(
                "Your budget ({}): {}used {}, projected {}, budget {}\n",
                p["unit"].as_str().unwrap_or(""),
                if p["lower_bound"].as_bool() == Some(true) {
                    "at least "
                } else {
                    ""
                },
                number(&p["used"]),
                number(&p["projected"]),
                number(&p["budget"])
            ));
            if let Some(reason) = p["reason"].as_str() {
                out.push_str(&format!("{reason}\n"));
            }
            out.push_str(&format!(
                "Possible overage cost: {} (estimate)\n",
                nano_money(&p["projected_overage_cost_nusd"])
            ));
        }
    }
    out.push_str(&format!("Untimed responses: {}; untimed reports: {}; untimed unknown-boundary items: {}. Billing before the first plan setting: unknown.\n",number(&data["untimed_responses"]),number(&data["untimed_reports"]),number(&data["untimed_boundary_items"])));
    out
}

/// An exact amount: every nano-USD digit, for projections that state their own figures.
fn nano_money(value: &Value) -> String {
    value.as_i64().map_or_else(
        || "unknown".into(),
        |n| {
            let text = polylogue_model::money::usd_text(n);
            match text.strip_prefix('-') {
                Some(positive) => format!("-${positive}"),
                None => format!("${text}"),
            }
        },
    )
}

#[cfg(test)]
mod tests;
