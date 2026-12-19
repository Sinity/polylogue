use super::*;

#[test]
fn the_process_allowance_uses_affinity_and_the_smallest_ancestor_limits() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let proc = root.join("proc");
    let cgroups = root.join("cgroup");
    let cpus = root.join("cpu");
    let write = |file: &Path, text: &str| {
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(file, text).unwrap();
    };
    write(&proc.join("self/status"), "Cpus_allowed_list:\t0-2,4-5\n");
    write(&proc.join("self/cgroup"), "0::/slice/build\n");
    write(&proc.join("meminfo"), "MemAvailable: 8388608 kB\n");
    for (cpu, siblings) in [(0, "0,4"), (1, "1,5"), (2, "2,6"), (4, "0,4"), (5, "1,5")] {
        write(
            &cpus.join(format!("cpu{cpu}/topology/core_cpus_list")),
            siblings,
        );
    }
    write(&cgroups.join("memory.max"), "max\n");
    write(&cgroups.join("slice/memory.max"), "6442450944\n");
    write(&cgroups.join("slice/build/memory.max"), "7516192768\n");
    write(&cgroups.join("cpu.max"), "400000 100000\n");
    write(&cgroups.join("slice/cpu.max"), "250000 100000\n");
    write(&cgroups.join("slice/build/cpu.max"), "max 100000\n");

    let allowance = || ProcessAllowance::read(&proc, &cgroups, &cpus, || None);
    assert_eq!(allowance().cores, Some(2));
    assert_eq!(allowance().memory_bytes, Some(6 << 30));
    assert_eq!(allowance().memory_budget().total(), 4608 << 20);

    write(&cgroups.join("slice/cpu.max"), "max 100000\n");
    write(&proc.join("meminfo"), "MemAvailable: 5242880 kB\n");
    assert_eq!(allowance().cores, Some(3));
    assert_eq!(allowance().memory_bytes, Some(5 << 30));

    write(&cgroups.join("slice/build/memory.high"), "4294967296\n");
    assert_eq!(allowance().memory_bytes, Some(4 << 30));
    write(&cgroups.join("slice/build/memory.high"), "max\n");
    assert_eq!(allowance().memory_bytes, Some(5 << 30));
}
