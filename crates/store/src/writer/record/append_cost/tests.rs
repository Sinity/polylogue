use super::*;

#[test]
fn sessions_fall_in_buckets_by_their_messages_before() {
    assert_eq!(bucket(0), None);
    assert_eq!(bucket(1), Some(0));
    assert_eq!(bucket(9), Some(0));
    assert_eq!(bucket(10), Some(1));
    assert_eq!(bucket(999), Some(2));
    assert_eq!(bucket(1_000), Some(3));
    assert_eq!(bucket(99_999), Some(4));
    assert_eq!(bucket(100_000), Some(5));
    assert_eq!(bucket(40_000_000), Some(5));
}

/// Each figure lands in the bin whose range holds it, and the bins are
/// narrow enough for a median within 5%.
#[test]
fn a_figure_lies_in_its_bins_range() {
    for value in [0.0, 0.4, 1.0, 3.41, 17.0, 1_041.0, 2_971.0, 1e6, 3e11] {
        let (low, high) = bin_range(bin(value));
        assert!(low <= value && value < high, "{value} in [{low}, {high})");
        assert!((1.0 + high) / (1.0 + low) < 1.1);
    }
    assert_eq!(bin(-1.0), 0);
    assert_eq!(bin(f64::MAX), BINS - 1);
}

#[test]
fn the_median_is_read_from_the_middle_bin() {
    let mut steps = Distribution::EMPTY;
    // Five batches, one message each: 100, 2,900, 3,000, 3,100 and 90,000
    // steps.
    for amount in [100, 2_900, 3_000, 3_100, 90_000] {
        steps.add(amount, 1);
    }
    // A batch of 4 messages and 12,000 steps is 3,000 per message.
    steps.add(12_000, 4);
    let report = steps.report();
    assert_eq!(report.total, 111_100);
    assert_eq!(report.bins.iter().map(|(_, _, n)| n).sum::<u64>(), 6);
    let median = report.median.unwrap();
    assert!((median - 3_000.0).abs() / 3_000.0 < 0.05, "{median}");
    assert_eq!(median, super::median(&report.bins).unwrap());
    assert_eq!(super::median(&[]), None);
}

/// Each counter is the difference between two readings; SQLite's 32-bit
/// page counter may wrap between them.
#[test]
fn work_is_the_difference_between_two_readings() {
    let start = Counters {
        vm_steps: 10,
        rows: 4,
        pages: u32::MAX - 1,
    };
    let end = Counters {
        vm_steps: 3_010,
        rows: 29,
        pages: 3,
    };
    assert_eq!(
        Work::between(start, end),
        Work {
            vm_steps: 3_000,
            pages_read: 5,
            rows_written: 25,
        }
    );
}
