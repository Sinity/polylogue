use super::*;

fn write(file: &Path, text: &str) {
    fs::create_dir_all(file.parent().unwrap()).unwrap();
    fs::write(file, text).unwrap();
}

#[test]
fn the_process_allowance_uses_affinity_and_the_smallest_ancestor_cpu_quota() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let proc = root.join("proc");
    let cgroups = root.join("cgroup");
    let cpus = root.join("cpu");
    write(&proc.join("self/status"), "Cpus_allowed_list:\t0-2,4-5\n");
    write(&proc.join("self/cgroup"), "0::/slice/build\n");
    for (cpu, siblings) in [(0, "0,4"), (1, "1,5"), (2, "2,6"), (4, "0,4"), (5, "1,5")] {
        write(
            &cpus.join(format!("cpu{cpu}/topology/core_cpus_list")),
            siblings,
        );
    }
    write(&cgroups.join("cpu.max"), "400000 100000\n");
    write(&cgroups.join("slice/cpu.max"), "250000 100000\n");
    write(&cgroups.join("slice/build/cpu.max"), "max 100000\n");

    let allowance = || ProcessAllowance::read(&proc, &cgroups, &cpus, || None);
    assert_eq!(allowance().cores, Some(2));

    write(&cgroups.join("slice/cpu.max"), "max 100000\n");
    assert_eq!(allowance().cores, Some(3));
}

#[test]
fn process_memory_reads_the_kernel_counts_and_leaves_unreadable_ones_unknown() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let proc = root.join("proc");
    let cgroups = root.join("cgroup");
    write(
        &proc.join("self/status"),
        "VmHWM:\t  4096 kB\nVmRSS:\t  3072 kB\nRssAnon:\t  2048 kB\nRssFile:\t  1024 kB\nVmSwap:\t     0 kB\n",
    );
    assert_eq!(
        ProcessMemory::read(&proc, &cgroups),
        ProcessMemory {
            anonymous_bytes: Some(2 << 20),
            file_bytes: Some(1 << 20),
            swap_bytes: Some(0),
            peak_resident_bytes: Some(4 << 20),
            cgroup: None,
        }
    );

    write(
        &proc.join("self/cgroup"),
        "0::/app.slice/polylogue.service\n",
    );
    let group = cgroups.join("app.slice/polylogue.service");
    write(
        &group.join("memory.events"),
        "low 0\nhigh 7\nmax 2\noom 1\noom_kill 1\noom_group_kill 0\n",
    );
    write(
        &group.join("memory.pressure"),
        "some avg10=1.50 avg60=0.40 avg300=0.10 total=123456\nfull avg10=0.25 avg60=0.05 avg300=0.00 total=2345\n",
    );
    let memory = ProcessMemory::read(&proc, &cgroups);
    assert_eq!(
        memory.cgroup,
        Some(CgroupMemory {
            high_events: Some(7),
            max_events: Some(2),
            oom_events: Some(1),
            oom_kill_events: Some(1),
            pressure_some_avg10: Some(1.5),
            pressure_full_avg10: Some(0.25),
        })
    );

    // A cgroup without memory accounting reports nothing rather than zeros.
    fs::remove_file(group.join("memory.events")).unwrap();
    fs::remove_file(group.join("memory.pressure")).unwrap();
    assert_eq!(
        ProcessMemory::read(&proc, &cgroups).cgroup,
        Some(CgroupMemory::default())
    );
}
