use super::*;

const PAGE: i64 = 4096;
const WINDOW: u64 = 512 << 20;
/// The frames of one window.
const FRAMES: i64 = (WINDOW / PAGE as u64) as i64;

/// A log file keeps its size after it has grown past the window. It is
/// copied when the frames written since the last copy fill a window; then
/// each commit's frames are copied until the log starts over; and from
/// then on nothing is copied until a window has filled again.
#[test]
fn a_log_is_copied_once_per_window_of_new_frames() {
    let grown = WINDOW + (64 << 20);
    // Under the window nothing is copied, whatever it holds.
    assert!(!full(WINDOW, WINDOW, Some(FRAMES + 1), PAGE, false));
    // The first time past the window, everything in the log is new.
    let held = uncopied(FRAMES + 1, 0, (0, -1));
    assert!(full(grown, WINDOW, Some(held), PAGE, false));
    // That checkpoint copied every frame. The log has not started over:
    // the frames the next commits add are copied as they come, so that the
    // writer finds the log wholly copied and starts it over.
    let copied = (0, FRAMES + 1);
    assert_eq!(uncopied(FRAMES + 41, 0, copied), 40);
    assert!(full(grown, WINDOW, Some(40), PAGE, true));
    assert!(!full(grown, WINDOW, Some(0), PAGE, true));
    // Started over, its frames count from zero again in the same large
    // file, and nothing is copied until they fill a window.
    assert_eq!(uncopied(40, 1, copied), 40);
    assert!(!full(grown, WINDOW, Some(40), PAGE, false));
    assert!(!full(grown, WINDOW, Some(FRAMES), PAGE, false));
    assert_eq!(uncopied(FRAMES + 1, 1, copied), FRAMES + 1);
    assert!(full(grown, WINDOW, Some(FRAMES + 1), PAGE, false));
    // A checkpoint a reader held back copied part of the log: what is left
    // counts toward the next window.
    let partly = (0, FRAMES / 2);
    assert_eq!(uncopied(FRAMES + FRAMES / 2 + 1, 0, partly), FRAMES + 1);
    // A log whose frames are not reported is judged by its size.
    assert!(full(grown, WINDOW, None, PAGE, false));
}
