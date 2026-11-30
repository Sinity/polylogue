use super::*;

const PAGE: i64 = 4096;
const WINDOW: u64 = 512 << 20;
/// The frames of one window.
const FRAMES: i64 = (WINDOW / PAGE as u64) as i64;

/// A log file keeps its size after it has grown past the window. It is
/// copied when the frames written since the last copy fill a window, not
/// at every commit from then on.
#[test]
fn a_log_is_copied_once_per_window_of_new_frames() {
    let grown = WINDOW + (64 << 20);
    // Under the window nothing is copied, whatever it holds.
    assert!(!full(WINDOW, WINDOW, Some(FRAMES + 1), PAGE));
    // The first time past the window, everything in the log is new.
    let held = uncopied(FRAMES + 1, 0, (0, 0));
    assert!(full(grown, WINDOW, Some(held), PAGE));
    // That checkpoint copied every frame; the next commits add a few
    // frames to a file that is still as large.
    let copied = (0, FRAMES + 1);
    assert_eq!(uncopied(FRAMES + 41, 0, copied), 40);
    assert!(!full(grown, WINDOW, Some(40), PAGE));
    // A log copied whole starts over at its next commit: its frames count
    // from zero again, in the same large file, and a window of them is due.
    assert_eq!(uncopied(40, 1, copied), 40);
    assert_eq!(uncopied(FRAMES + 1, 1, copied), FRAMES + 1);
    assert!(!full(grown, WINDOW, Some(FRAMES), PAGE));
    assert!(full(grown, WINDOW, Some(FRAMES + 1), PAGE));
    // A checkpoint a reader held back copied part of the log: what is left
    // counts toward the next window.
    let partly = (0, FRAMES / 2);
    assert_eq!(uncopied(FRAMES + FRAMES / 2 + 1, 0, partly), FRAMES + 1);
    // A log whose frames are not reported is judged by its size.
    assert!(full(grown, WINDOW, None, PAGE));
}
