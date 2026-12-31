//! The `orders` unit: one row for each instruction a subagent was given.
use super::*;
use polylogue_model::{Block, PromptKind, Usage};

/// The built-in price of this model: 250 nano-USD an input token, 1 250 an
/// output token.
const PRICED: &str = "claude-3-haiku-20240307";

fn told(session: &str, id: &str, at: i64, text: &str) -> Message {
    let blocks = vec![Block::Text { text: text.into() }];
    let mut message = message_in(session, id, Role::User, at, blocks);
    message.prompt_kind = Some(PromptKind::Model);
    message
}

fn answered(session: &str, id: &str, at: i64, output: u64) -> Message {
    let blocks = vec![Block::Text {
        text: format!("Answer {id}"),
    }];
    let mut message = message_in(session, id, Role::Assistant, at, blocks);
    message.model = Some(PRICED.into());
    message.usage = Usage {
        input: Some(0),
        output: Some(output),
        ..Usage::default()
    };
    message
}

fn session(id: &str, kind: SessionKind) -> Session {
    Session::new(SessionId::parse(id).unwrap(), kind)
}

#[test]
fn each_instruction_to_a_subagent_is_one_order_and_they_add_up_to_its_cost() {
    let mut f = WriterArchive::new();
    let helper = "test:helper";
    let peer = "Another Claude session sent a message while you were working:\nMy part is done.";
    let coordinator =
        "The coordinator sent a message while you were working:\nNow the second part.";
    // A person quotes the same sibling update in a later instruction.
    // The quote must neither hide the order nor charge it to the coordinator.
    let mut quote = told(helper, "test:third", 7_000, peer);
    quote.prompt_kind = Some(PromptKind::Prose);
    f.write_session(
        session(helper, SessionKind::Subagent),
        vec![
            told(helper, "test:first", 1_000, "Do the first part."),
            answered(helper, "test:a", 2_000, 1),
            // A sibling's news is no instruction.
            told(helper, "test:peer", 3_000, peer),
            told(
                helper,
                "test:news",
                3_500,
                "<agent-message from=\"a1\">\nMine too.",
            ),
            answered(helper, "test:b", 4_000, 2),
            told(helper, "test:second", 5_000, coordinator),
            answered(helper, "test:c", 6_000, 4),
            quote,
            answered(helper, "test:d", 8_000, 8),
        ],
    );
    // Its instruction is not in the source: still one order.
    f.write_session(
        session("test:untold", SessionKind::Subagent),
        vec![answered("test:untold", "test:e", 9_000, 16)],
    );
    // The usual case: one instruction, whose order is the whole session.
    let mut unpriced = answered("test:single", "test:h", 9_300, 1);
    unpriced.model = Some("a model without a price".into());
    f.write_session(
        session("test:single", SessionKind::Subagent),
        vec![
            told("test:single", "test:only", 9_100, "Do it all."),
            answered("test:single", "test:g", 9_200, 64),
            unpriced,
        ],
    );
    // A person's session takes no orders.
    f.write_session(
        session("test:main", SessionKind::Main),
        vec![answered("test:main", "test:f", 9_500, 32)],
    );
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let mut listing = options();
    listing.fields = Vec::new();
    listing.page_size = None;
    let rows = |text: &str| {
        r.query_page(&crate::query::compile(text, &listing).unwrap(), None)
            .unwrap()
            .rows
    };
    let orders = rows("orders where session.kind:subagent");
    let shown: Vec<_> = orders
        .iter()
        .map(|row| {
            (
                row["id"].as_str().unwrap(),
                row["answer"].as_str().unwrap(),
                row["cost"].as_i64().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        shown,
        [
            ("test:first", "test:b", 3 * 1_250),
            ("test:second", "test:c", 4 * 1_250),
            ("test:third", "test:d", 8 * 1_250),
            ("test:e", "test:e", 16 * 1_250),
            ("test:only", "test:h", 64 * 1_250),
        ]
    );
    assert_eq!(orders[0]["model"], PRICED);
    assert_eq!(orders[3]["cost_complete"], 1);
    assert_eq!(orders[4]["cost_complete"], 0);
    assert_eq!(orders[4]["unpriced_responses"], 1);
    let total = &group_rows(&r, "orders where session:test:helper | agg sum(cost)")[0];
    let whole = &group_rows(&r, "sessions where id:test:helper | agg sum(cost)")[0];
    assert_eq!(total["sum_cost"], whole["sum_cost"]);
}
