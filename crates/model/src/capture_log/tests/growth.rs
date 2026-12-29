use super::*;
use polylogue_growth::{Control, Fails, Family, Growth, Work};

#[test]
fn streamed_capture_frames() {
    let run = |size: u64, work: &mut Work, passes: u64, cut: bool| {
        let body = b"\0\nsynthetic capture".repeat(size as usize);
        let expected = format!("{:020} {}\n", body.len(), blake3::hash(&body).to_hex());
        let header = work.measure(|| Header::of(&body).encode());
        work.answer(&header, &expected.into_bytes());
        let sent = &body[..body.len() - usize::from(cut)];
        for _ in 0..passes {
            let valid = work.measure(|| {
                let frame = Header::decode(&header).unwrap();
                let mut verify = frame.verifier();
                for chunk in sent.chunks(127) {
                    verify.update(chunk);
                }
                verify.verifies()
            });
            work.count("verified_bytes", sent.len() as u64);
            work.answer(&valid, &true);
        }
    };
    Family {
        name: "encode.capture",
        size: "capture records",
        costs: &[("verified_bytes", Growth::Linear)],
    }
    .check(
        |n, w| run(n, w, 1, false),
        &[
            Control {
                name: "verifies each frame twice",
                fails: Fails::CostsMore("verified_bytes"),
                run: &|n, w| run(n, w, 2, false),
            },
            Control {
                name: "a short last frame",
                fails: Fails::Answers,
                run: &|n, w| run(n, w, 1, true),
            },
        ],
    );
}
