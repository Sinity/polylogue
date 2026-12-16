//! A connection the listener cannot take is that connection's failure:
//! the listener keeps accepting, and the daemon keeps running.

use super::*;

/// With every descriptor in use the listener cannot accept a waiting
/// connection; once descriptors are free again it accepts and answers it.
#[test]
fn a_connection_waiting_out_a_descriptor_shortage_is_answered() {
    use rustix::process::{Resource, Rlimit, getrlimit, setrlimit};
    let daemon = crate::test_daemon::start("accept under descriptor shortage");
    let original = getrlimit(Resource::Nofile);
    let open = std::fs::read_dir("/proc/self/fd").unwrap().count() as u64;
    setrlimit(
        Resource::Nofile,
        Rlimit {
            current: Some(open + 16),
            maximum: original.maximum,
        },
    )
    .unwrap();
    let mut held = Vec::new();
    while let Ok(file) = std::fs::File::open("/dev/null") {
        held.push(file);
    }
    // The client's own end takes the last free descriptor, leaving none
    // for the listener's end of the connection.
    held.pop();
    let client = crate::socket::connect(&daemon.daemon.address().socket);
    drop(held);
    setrlimit(Resource::Nofile, original).unwrap();
    let mut client = client.unwrap();
    assert_eq!(
        crate::test_answers::ok(answer_of(
            &mut client,
            &request_line(PING, serde_json::json!({}), "after-shortage"),
        )),
        serde_json::json!({})
    );
    let mut again = crate::socket::connect(&daemon.daemon.address().socket).unwrap();
    assert_eq!(
        crate::test_answers::ok(answer_of(
            &mut again,
            &request_line(PING, serde_json::json!({}), "next-client"),
        )),
        serde_json::json!({})
    );
}
