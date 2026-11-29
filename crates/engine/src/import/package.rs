//! An import's files and the members of the containers among them. A
//! container is read straight from its file and not stored: each member
//! is decoded into a private encoded file before the first archive write,
//! and records where it sits in its container ([`polylogue_store::InContainer`]).
//! Payload memory is bounded by stream buffers.
use super::*;
use polylogue_store::{ContainerDirectory, InContainer};
use std::io::{Read, Seek};

pub(super) struct Member {
    pub path: PathBuf,
    pub bytes: polylogue_store::staging::PreparedBytes,
    pub origin: Option<&'static OriginSpec>,
    /// Where the member sits in its container, for a container's member.
    pub in_container: Option<InContainer>,
    /// Why a member with no origin is refused, when it is not that no
    /// declared structure matched.
    pub refusal: Option<String>,
}

impl Member {
    /// The member's name inside its container, from its raw name bytes, or
    /// `None` for a file given directly.
    pub fn container_name(&self) -> Option<String> {
        self.in_container
            .as_ref()
            .map(|container| member_name(std::ffi::OsStr::from_bytes(&container.path_bytes)))
    }
}

use std::os::unix::ffi::OsStrExt as _;

/// A file that may still need expanding. Container errors are deferred
/// until its package has had a chance to identify it as an attachment.
struct PendingMember {
    path: PathBuf,
    /// The member's prepared bytes; `None` for a file given directly that is
    /// a container, which is read from its file and never prepared whole.
    bytes: Option<polylogue_store::staging::PreparedBytes>,
    origin: Option<&'static OriginSpec>,
    in_container: Option<InContainer>,
    refusal: Option<String>,
    format: std::io::Result<Option<Container>>,
}

impl PendingMember {
    fn prepare(
        path: PathBuf,
        archive: &Archive,
        mut source: impl Read,
        in_container: Option<InContainer>,
    ) -> std::io::Result<Self> {
        let (bytes, format) = archive
            .prepare_write(|output| {
                // The longest container signature is four bytes. Feed them
                // back into the encoder so these are exactly the staged bytes.
                let mut magic = Vec::with_capacity(4);
                source.by_ref().take(4).read_to_end(&mut magic)?;
                std::io::copy(&mut magic.as_slice().chain(source), output)?;
                Ok(Container::of(&path, &magic))
            })
            .map_err(std::io::Error::other)?;
        Ok(Self {
            path,
            bytes: Some(bytes),
            origin: None,
            in_container,
            refusal: None,
            format,
        })
    }

    fn is_container(&self) -> bool {
        !matches!(self.format, Ok(None))
    }
}

/// What staging an import found: the members to store, and the files of a
/// directory import refused on their own.
pub(super) struct Staged {
    pub members: Vec<Member>,
    pub refused: Vec<(PathBuf, String)>,
}

/// Stages the files of `path`. In a directory, a file that cannot be read,
/// or a container that is corrupt or encrypted, is refused alone and the
/// other files are staged; inside a container, such a member refuses its
/// container (docs/capture.md, import).
pub(super) fn stage(
    path: &Path,
    archive: &Archive,
    origin: Option<&str>,
) -> std::io::Result<Staged> {
    let mut paths = Vec::new();
    let directory = path.is_dir();
    let root = if directory {
        files_under(path, &mut paths)?;
        path
    } else {
        paths.push(path.to_path_buf());
        path.parent().unwrap_or(Path::new(""))
    };
    let mut refused = Vec::new();
    let mut pending = Vec::new();
    for path in paths {
        match prepare_source(path.clone(), archive) {
            Ok(file) => pending.push(file),
            Err(error) if directory => refused.push((path, error.to_string())),
            Err(error) => return Err(error),
        }
    }
    let mut members = Vec::new();
    let mut seen = Expansion::default();
    classify(&mut pending, root, origin)?;
    for file in pending {
        let path = file.path.clone();
        let before = members.len();
        match expand(file, archive, origin, &mut seen, &mut members) {
            Ok(()) => {}
            Err(error) if directory => {
                members.truncate(before);
                refused.push((path, error.to_string()));
            }
            Err(error) => return Err(error),
        }
    }
    super::bundle::preflight(&mut members)?;
    Ok(Staged { members, refused })
}

fn expand_members(
    mut pending: Vec<PendingMember>,
    root: &Path,
    archive: &Archive,
    origin: Option<&str>,
    seen: &mut Expansion,
    out: &mut Vec<Member>,
) -> std::io::Result<()> {
    // Files at one container level share a package. Settle those roles before
    // expanding containers so uploaded archives are kept as attachment bytes.
    classify(&mut pending, root, origin)?;
    for pending in pending {
        expand(pending, archive, origin, seen, out)?;
    }
    Ok(())
}

/// A file given directly: a container is left in its file, to be read from
/// there; any other file is prepared.
fn prepare_source(path: PathBuf, archive: &Archive) -> std::io::Result<PendingMember> {
    let mut source = std::fs::File::open(&path)?;
    let before = FileFacts::of(&source.metadata()?);
    let mut magic = Vec::with_capacity(4);
    (&mut source).take(4).read_to_end(&mut magic)?;
    let format = Container::of(&path, &magic);
    if !matches!(format, Ok(None)) {
        return Ok(PendingMember {
            path,
            bytes: None,
            origin: None,
            in_container: None,
            refusal: None,
            format,
        });
    }
    source.rewind()?;
    let pending = PendingMember::prepare(path, archive, &mut source, None)?;
    let length = pending.bytes.as_ref().map_or(0, |bytes| bytes.len());
    unchanged(&source, before, length)?;
    Ok(pending)
}

/// What container expansion has seen so far. Work follows distinct content:
/// a container holding its own bytes (directly or through a chain of
/// containers) is refused, and a container already expanded at another path
/// in the same import is expanded once.
#[derive(Default)]
struct Expansion {
    ancestors: Vec<polylogue_model::BlobHash>,
    expanded: std::collections::HashSet<polylogue_model::BlobHash>,
}

/// Refuses a member whose declared decoded size cannot fit in the free
/// staging space, before any of it is decoded.
fn fits_in_staging(archive: &Archive, declared: u64) -> std::io::Result<()> {
    let directory = archive.staging_dir();
    std::fs::create_dir_all(&directory)?;
    let stats = rustix::fs::statvfs(&directory).map_err(std::io::Error::from)?;
    let free = stats.f_bavail.saturating_mul(stats.f_frsize);
    if declared > free {
        return Err(std::io::Error::new(
            std::io::ErrorKind::StorageFull,
            format!("container declares {declared} decoded bytes; staging has {free} free"),
        ));
    }
    Ok(())
}

/// The BLAKE3 hash and length of a file's bytes, read once.
fn hash_file(file: &mut std::fs::File) -> std::io::Result<(polylogue_model::BlobHash, u64)> {
    file.rewind()?;
    let mut hasher = blake3::Hasher::new();
    let length = std::io::copy(file, &mut hasher)?;
    file.rewind()?;
    Ok((
        polylogue_model::BlobHash(*hasher.finalize().as_bytes()),
        length,
    ))
}

/// Unix milliseconds of a ZIP member's stated time. The format records a
/// civil time with no zone; it is read as UTC.
fn zip_time(time: zip::DateTime) -> Option<i64> {
    let (year, month, day) = (
        i64::from(time.year()),
        i64::from(time.month()),
        i64::from(time.day()),
    );
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    // Days since 1970-01-01 of a proleptic Gregorian date.
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let of_era = year - era * 400;
    let of_year = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
    let of_cycle = of_era * 365 + of_era / 4 - of_era / 100 + of_year;
    let days = era * 146_097 + of_cycle - 719_468;
    let seconds = days * 86_400
        + i64::from(time.hour()) * 3_600
        + i64::from(time.minute()) * 60
        + i64::from(time.second());
    seconds.checked_mul(1000)
}

/// One member as the container lists it, before its bytes are read.
struct ListedMember {
    name: Vec<u8>,
    position: u64,
    length: u64,
    stored_length: Option<u64>,
    checksum: Option<String>,
    modified_at: Option<i64>,
}

fn expand(
    pending: PendingMember,
    archive: &Archive,
    origin: Option<&str>,
    seen: &mut Expansion,
    out: &mut Vec<Member>,
) -> std::io::Result<()> {
    let PendingMember {
        path,
        bytes,
        origin: member_origin,
        in_container,
        refusal,
        format,
    } = pending;
    let Some(container) = format? else {
        // A file, or a container kept whole as an attachment.
        let bytes = match bytes {
            Some(bytes) => bytes,
            None => {
                let mut file = std::fs::File::open(&path)?;
                PendingMember::prepare(path.clone(), archive, &mut file, None)?
                    .bytes
                    .expect("prepared")
            }
        };
        out.push(Member {
            path,
            bytes,
            origin: member_origin,
            in_container,
            refusal,
        });
        return Ok(());
    };
    // The container's bytes: its own file when it was given directly, else
    // its prepared member bytes. Neither is stored.
    let (mut file, hash, length): (Box<dyn ReadSeek>, _, _) = match &bytes {
        Some(bytes) => (
            Box::new(bytes.reader().map_err(std::io::Error::other)?),
            bytes.hash(),
            bytes.len(),
        ),
        None => {
            let mut source = std::fs::File::open(&path)?;
            let (hash, length) = hash_file(&mut source)?;
            (Box::new(source), hash, length)
        }
    };
    if seen.ancestors.contains(&hash) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("container {} contains its own bytes", path.display()),
        ));
    }
    if !seen.expanded.insert(hash) {
        // The same container at another path: its members are already staged.
        return Ok(());
    }
    // Where this container sits, for a container that is itself a member.
    let within = in_container.map(|mut place| {
        place.kind = "container".into();
        Box::new(place)
    });
    let root = PathBuf::from(format!("{}!", path.display()));
    let mut children = Vec::new();
    // The container's directory entries, recorded with its first member.
    let mut directories = Vec::new();
    let member_count;
    let display = |name: &[u8]| {
        String::from_utf8(name.to_vec())
            .unwrap_or_else(|_| name.iter().map(|byte| format!("%{byte:02X}")).collect())
    };
    if let Container::Zip = container {
        let mut zip = zip::ZipArchive::new(&mut file).map_err(std::io::Error::other)?;
        member_count = zip.len() as u64;
        let mut listed = Vec::new();
        let mut declared = 0u64;
        for i in 0..zip.len() {
            let member = zip.by_index_raw(i).map_err(std::io::Error::other)?;
            if member.is_dir() {
                directories.push(ContainerDirectory {
                    position: i as u64,
                    path_bytes: member.name_raw().to_vec(),
                    modified_at: member.last_modified().and_then(zip_time),
                });
            }
            if !member.is_file() {
                continue;
            }
            declared = declared.saturating_add(member.size());
            listed.push(ListedMember {
                name: member.name_raw().to_vec(),
                position: i as u64,
                length: member.size(),
                stored_length: Some(member.compressed_size()),
                checksum: Some(format!("crc32:{:08x}", member.crc32())),
                modified_at: member.last_modified().and_then(zip_time),
            });
        }
        fits_in_staging(archive, declared)?;
        // Conversations first, newest first where the container states
        // times; members a provider export names as attachments after.
        listed.sort_by_key(|member| {
            (
                is_attachment(&display(&member.name)),
                std::cmp::Reverse(member.modified_at),
                member.position,
            )
        });
        for listed in listed {
            let mut member = zip
                .by_index(listed.position as usize)
                .map_err(std::io::Error::other)?;
            let shown = display(&listed.name);
            let expected = listed.length;
            // One byte past the declaration is enough to know it lied.
            // A member name is provenance, even when it starts with a slash.
            let child = PendingMember::prepare(
                PathBuf::from(format!("{}/{shown}", root.display())),
                archive,
                (&mut member).take(expected.saturating_add(1)),
                None,
            )?;
            let prepared = child.bytes.as_ref().map_or(0, |bytes| bytes.len());
            if prepared != expected {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "member {shown} of {} decodes to a length different from its declared {expected}",
                        path.display()
                    ),
                ));
            }
            children.push((listed, child));
        }
    } else {
        let decoded: Box<dyn Read + '_> = match container {
            Container::Gzip => Box::new(flate2::read::MultiGzDecoder::new(&mut file)),
            Container::Zstd => Box::new(zstd::stream::read::Decoder::new(&mut file)?),
            Container::Zip | Container::Tar => Box::new(&mut file),
        };
        let mut tar = tar::Archive::new(decoded);
        let mut count = 0u64;
        for (i, entry) in tar.entries()?.enumerate() {
            count += 1;
            let mut entry = entry?;
            if entry.header().entry_type().is_dir() {
                directories.push(ContainerDirectory {
                    position: i as u64,
                    path_bytes: entry.path()?.as_os_str().as_encoded_bytes().to_vec(),
                    modified_at: entry
                        .header()
                        .mtime()
                        .ok()
                        .and_then(|seconds| i64::try_from(seconds).ok())
                        .and_then(|seconds| seconds.checked_mul(1000)),
                });
            }
            if !entry.header().entry_type().is_file() {
                continue;
            }
            let name = entry.path()?.as_os_str().as_encoded_bytes().to_vec();
            let length = entry.header().size()?;
            let modified_at = entry
                .header()
                .mtime()
                .ok()
                .and_then(|seconds| i64::try_from(seconds).ok())
                .and_then(|seconds| seconds.checked_mul(1000));
            fits_in_staging(archive, length)?;
            let child = PendingMember::prepare(
                PathBuf::from(format!("{}/{}", root.display(), display(&name))),
                archive,
                &mut entry,
                None,
            )?;
            children.push((
                ListedMember {
                    name,
                    position: i as u64,
                    length,
                    stored_length: None,
                    checksum: None,
                    modified_at,
                },
                child,
            ));
        }
        member_count = count;
        // A tar iterator stops at its end marker before the compression
        // footer. Drain the decoder so checksum/truncation failures still
        // refuse the whole package before it is imported.
        std::io::copy(&mut tar.into_inner(), &mut std::io::sink())?;
    }
    drop(file);
    let mut pending = Vec::new();
    for (listed, mut child) in children {
        child.in_container = Some(InContainer {
            container: hash,
            format: container.format().into(),
            container_length: length,
            member_count,
            position: listed.position,
            kind: "file".into(),
            path_bytes: listed.name,
            stored_length: listed.stored_length,
            checksum: listed.checksum,
            modified_at: listed.modified_at,
            within: within.clone(),
            directories: std::mem::take(&mut directories),
        });
        pending.push(child);
    }
    seen.ancestors.push(hash);
    expand_members(pending, &root, archive, origin, seen, out)?;
    seen.ancestors.pop();
    Ok(())
}

/// A source the container readers can seek in: its file, or prepared bytes.
trait ReadSeek: Read + Seek {}
impl<T: Read + Seek> ReadSeek for T {}

/// Whether a provider export names a member path as one of its attachments.
fn is_attachment(relative: &str) -> bool {
    ORIGINS.iter().any(|origin| {
        origin
            .assets
            .as_ref()
            .is_some_and(|assets| (assets.member_id)(relative).is_some())
    })
}

/// What a container is, from its first bytes; its name only says that it
/// is meant to be one.
#[derive(Clone, Copy)]
enum Container {
    Zip,
    Tar,
    Gzip,
    Zstd,
}

impl Container {
    /// `None` for a file that is no container. A file named as a ZIP
    /// archive whose bytes are not one is refused rather than read as
    /// something else.
    fn of(path: &Path, magic: &[u8]) -> std::io::Result<Option<Container>> {
        if magic.starts_with(ZIP_MAGIC) {
            return Ok(Some(Container::Zip));
        }
        let name = path.to_string_lossy();
        if path.extension().is_some_and(|e| e == "zip") {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("{name} is named as a ZIP archive and does not start like one"),
            ));
        }
        let tar = path.extension().is_some_and(|e| e == "tar" || e == "tgz")
            || name.ends_with(".tar.gz")
            || name.ends_with(".tar.zst");
        Ok(tar.then(|| {
            if magic.starts_with(&[0x1f, 0x8b]) {
                Container::Gzip
            } else if magic.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
                Container::Zstd
            } else {
                Container::Tar
            }
        }))
    }

    /// The container's format as `inputs.container` records it.
    fn format(self) -> &'static str {
        match self {
            Container::Zip => "zip",
            Container::Tar => "tar",
            Container::Gzip => "tgz",
            Container::Zstd => "tar.zst",
        }
    }
}

fn classify(
    pending: &mut [PendingMember],
    root: &Path,
    origin: Option<&str>,
) -> std::io::Result<()> {
    use polylogue_sources::origin::{Package, UnclaimedMemberRule};
    let mut package_roots = Vec::new();
    for member in pending.iter_mut().filter(|item| !item.is_container()) {
        let bytes = member
            .bytes
            .as_ref()
            .ok_or_else(|| std::io::Error::other("a file member is prepared"))?;
        member.origin = super::recognition::declared(
            &member.path,
            &mut bytes.reader().map_err(std::io::Error::other)?,
            origin,
        )?;
        if member.origin.is_none()
            && let Some(name) = origin
        {
            member.refusal = Some(format!(
                "origin {name} is not an importable origin or does not recognize this file"
            ));
        }
        if Package::root_name(file_name(&member.path)) {
            package_roots.push(member.path.parent().unwrap_or(Path::new("")).to_path_buf());
        }
        let mut prefix = PathBuf::new();
        for part in member.path.components() {
            prefix.push(part);
            if part.as_os_str() == Package::TAKEOUT {
                package_roots.push(prefix);
                break;
            }
        }
    }
    let keys: Vec<_> = pending
        .iter()
        .map(|item| {
            let path = &item.path;
            package_roots
                .iter()
                .filter(|root| path.starts_with(root))
                .max_by_key(|root| root.components().count())
                .cloned()
                .unwrap_or_else(|| path.parent().unwrap_or(Path::new("")).to_path_buf())
        })
        .collect();
    // Each group of members under one root: what each is on its own, and
    // whether one of them makes the others members kept with it.
    #[derive(Default)]
    struct Group<'a> {
        members: Vec<(&'a str, Option<&'static OriginSpec>)>,
        recognized: bool,
    }
    let mut groups = std::collections::BTreeMap::<&PathBuf, Group>::new();
    for (item, key) in pending
        .iter()
        .zip(&keys)
        .filter(|(item, _)| !item.is_container())
    {
        let member = item;
        let group = groups.entry(key).or_default();
        group.members.push((file_name(&member.path), member.origin));
        group.recognized |= member
            .origin
            .is_some_and(|origin| (origin.import.holds_package)(&member.path));
    }
    let mut packages = std::collections::BTreeMap::new();
    for (key, group) in &groups {
        let package = Package::of(key, &group.members)
            .map_err(|reason| std::io::Error::new(std::io::ErrorKind::InvalidData, reason))?;
        packages.insert(*key, (package, group.recognized));
    }
    let kept = polylogue_sources::origin::by_name(KEPT);
    for (item, key) in pending.iter_mut().zip(&keys) {
        let container = item.is_container();
        let member = item;
        let (package, recognized) = packages.get(key).copied().unwrap_or_default();
        if container {
            let attachment = package.is_some_and(|package| {
                let relative = member
                    .path
                    .strip_prefix(root)
                    .unwrap_or(&member.path)
                    .to_string_lossy();
                ORIGINS.iter().any(|origin| {
                    origin
                        .import
                        .member
                        .as_ref()
                        .is_some_and(|rule| rule.package == package)
                        && origin
                            .assets
                            .as_ref()
                            .is_some_and(|assets| (assets.member_id)(&relative).is_some())
                })
            });
            if attachment {
                member.format = Ok(None);
                member.origin = kept;
            }
            continue;
        }
        let alone = member.origin;
        let path = member.path.to_string_lossy();
        let name = file_name(&member.path);
        let generic = if alone.is_none() && recognized {
            kept
        } else {
            alone
        };
        member.origin = match package {
            Some(package) => ORIGINS
                .iter()
                .find(|origin| {
                    origin.import.member.as_ref().is_some_and(|rule| {
                        rule.package == package
                            && (rule.is)(&path, name, alone.is_some_and(|a| a.name == origin.name))
                    })
                })
                .or(match package.others(&path) {
                    UnclaimedMemberRule::Kept => kept,
                    UnclaimedMemberRule::Refused => None,
                    UnclaimedMemberRule::Alone => generic,
                }),
            None => generic,
        };
    }
    Ok(())
}

fn file_name(path: &Path) -> &str {
    path.file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("")
}

#[cfg(test)]
mod tests;
