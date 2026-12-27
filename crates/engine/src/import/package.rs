//! An import's files and the members of the containers among them. A
//! container is read straight from its file and not stored; each member
//! records where it sits in its container ([`polylogue_store::InContainer`]).
//! Members are handed on one at a time ([`walk`]), so an import commits
//! them as they come. A ZIP archive is read in two passes: the first lists
//! its directory, prepares its conversations and other non-attachment
//! members (whose content decides the package), and reads every attachment
//! through once to check it, storing nothing; the second prepares each
//! attachment from the archive and hands it on, so attachments are never all
//! held at once. A corrupt member is found in the first pass and refuses its
//! container before anything of it is handed on.
use super::*;

mod bundle;
use polylogue_store::{ContainerDirectory, InContainer, paths::HomePaths, staging::PreparedBytes};
use std::io::{Read, Seek};
use std::os::unix::fs::OpenOptionsExt as _;
use zip::{ZipReadOptions, read::OwnedZipFileEntry, unstable::read::ZipIterable};

pub(super) struct Member {
    pub path: PathBuf,
    pub bytes: PreparedBytes,
    pub origin: Option<&'static OriginSpec>,
    /// Where the member sits in its container, for a container's member.
    pub in_container: Option<InContainer>,
    /// Why a member with no origin is refused, when it is not that no
    /// declared structure matched.
    pub refusal: Option<String>,
    /// Why a member that looks like a container is kept as its bytes
    /// instead of expanded (a damaged archive), for the import's report.
    pub not_expanded: Option<String>,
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
    body: Received,
    origin: Option<&'static OriginSpec>,
    in_container: Option<InContainer>,
    refusal: Option<String>,
    format: std::io::Result<Option<Container>>,
}

/// Exactly one reading supplies a member. Large source containers and
/// deferred ZIP attachments are hashed without retaining their encoding.
enum Received {
    Prepared(PreparedBytes),
    File(polylogue_model::BlobHash, FileFacts),
    Zip(Box<Deferred>),
}

/// An attachment read in a ZIP archive's second pass: its place in the
/// archive, and the package and recognition its level settled.
struct Deferred {
    entry: OwnedZipFileEntry,
    hash: polylogue_model::BlobHash,
    length: u64,
    package: Option<polylogue_sources::origin::Package>,
    recognized: bool,
}

impl PendingMember {
    /// An attachment of a ZIP archive, checked and not yet prepared.
    fn deferred(
        path: PathBuf,
        entry: OwnedZipFileEntry,
        hash: polylogue_model::BlobHash,
        length: u64,
    ) -> Self {
        Self {
            path,
            origin: None,
            in_container: None,
            refusal: None,
            format: Ok(None),
            body: Received::Zip(Box::new(Deferred {
                entry,
                hash,
                length,
                package: None,
                recognized: false,
            })),
        }
    }

    fn prepare(
        path: PathBuf,
        archive: &HomePaths,
        mut source: impl Read,
        in_container: Option<InContainer>,
        expected: u64,
    ) -> std::io::Result<Self> {
        let (bytes, format) =
            polylogue_store::staging::prepare_write(archive, expected, |output| {
                // The longest container signature is four bytes. Feed them
                // back into the encoder so these are exactly the staged bytes.
                let mut magic = Vec::with_capacity(4);
                source.by_ref().take(4).read_to_end(&mut magic)?;
                std::io::copy(&mut magic.as_slice().chain(source), output)?;
                Ok(Container::of(&path, &magic))
            })
            .map_err(|error| match error {
                polylogue_store::StoreError::Io(error) => error,
                error => std::io::Error::other(error),
            })?;
        Ok(Self {
            path,
            body: Received::Prepared(bytes),
            origin: None,
            in_container,
            refusal: None,
            format,
        })
    }

    fn identity(&self) -> (polylogue_model::BlobHash, u64) {
        match &self.body {
            Received::Prepared(bytes) => (bytes.hash(), bytes.len()),
            Received::File(hash, facts) => (*hash, facts.size),
            Received::Zip(entry) => (entry.hash, entry.length),
        }
    }

    fn recognize(&mut self, named: Option<&str>) -> std::io::Result<()> {
        let Received::Prepared(bytes) = &self.body else {
            return Err(std::io::Error::other(
                "only prepared files can be recognized",
            ));
        };
        self.origin = super::recognition::declared(
            &self.path,
            &mut bytes.reader().map_err(std::io::Error::other)?,
            named,
            &mut Vec::new(),
        )?;
        if self.origin.is_none()
            && let Some(name) = named
        {
            self.refusal = Some(format!(
                "origin {name} is not an importable origin or does not recognize this file"
            ));
        }
        Ok(())
    }

    fn keep(&mut self) {
        self.format = Ok(None);
        self.origin = polylogue_sources::origin::by_name(KEPT);
        self.refusal = None;
    }

    fn into_member(self, archive: &HomePaths) -> std::io::Result<Member> {
        let bytes = match self.body {
            Received::Prepared(bytes) => bytes,
            Received::Zip(_) => {
                return Err(std::io::Error::other(
                    "a ZIP member must be prepared before delivery",
                ));
            }
            Received::File(hash, facts) => {
                // A package kept a top-level container as an opaque file.
                let mut file = SourceFile::open(&self.path)?;
                let (bytes, length) =
                    polylogue_store::staging::prepare_write(archive, facts.size, |output| {
                        Ok(std::io::copy(&mut file, output)?)
                    })
                    .map_err(std::io::Error::other)?;
                unchanged(&file.0, facts, length)?;
                if bytes.hash() != hash {
                    return Err(std::io::Error::other(
                        polylogue_store::StoreError::SourceChanged(
                            "package member changed after its receiving read",
                        ),
                    ));
                }
                bytes
            }
        };
        Ok(Member {
            bytes,
            path: self.path,
            origin: self.origin,
            in_container: self.in_container,
            refusal: self.refusal,
            not_expanded: None,
        })
    }

    fn is_container(&self) -> bool {
        !matches!(self.format, Ok(None))
    }
}

/// What a walk hands on: first what was read at the top (each file given
/// and its hash, a container by its own bytes), then each member.
pub(super) enum Walked {
    Top(Vec<(PathBuf, polylogue_model::BlobHash)>),
    Member(Box<Member>),
    /// A container's directory entries when none of its members was handed
    /// on: the first directory is the place, the others ride with it.
    Listing(Box<InContainer>),
}

/// Walks the files of `path` and hands each member to `sink` as soon as it
/// is prepared; returns the files of a directory refused on their own. In a
/// directory, a file that cannot be read, or a container that is corrupt or
/// encrypted, is refused alone and the other files are walked; inside a
/// container, such a member refuses its container (docs/capture.md,
/// import), before any member of it is handed on.
pub(super) fn walk(
    path: &Path,
    archive: &HomePaths,
    options: &crate::ImportOptions,
    sink: &mut dyn FnMut(Walked) -> std::io::Result<()>,
) -> std::io::Result<Vec<(PathBuf, std::io::Error)>> {
    let origin = options.origin.as_deref();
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
        check_current()?;
        if directory && options.refuse_links && path.is_symlink() {
            refused.push((
                path,
                std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "a symbolic link in the directory is not followed into a corpus; import the file it leads to by its own path",
                ),
            ));
            continue;
        }
        let read = prepare_source(path.clone(), archive);
        match read {
            Ok(file) => pending.push(file),
            Err(error) if directory => refused.push((path, error)),
            Err(error) => return Err(error),
        }
    }
    sink(Walked::Top(
        pending
            .iter()
            .map(|file| (file.path.clone(), file.identity().0))
            .collect(),
    ))?;
    let mut seen = Expansion::default();
    classify(&mut pending, root, origin)?;
    let (containers, files): (Vec<_>, Vec<_>) =
        pending.into_iter().partition(PendingMember::is_container);
    hand_on_files(files, archive, sink)?;
    for container in containers {
        check_current()?;
        let path = container.path.clone();
        match expand(container, archive, origin, &mut seen, sink) {
            Ok(()) => {}
            Err(error) if directory => refused.push((path, error)),
            Err(error) => return Err(error),
        }
    }
    Ok(refused)
}

/// Hands on the files of one level, a bundle's members claimed together.
fn hand_on_files(
    files: Vec<PendingMember>,
    archive: &HomePaths,
    sink: &mut dyn FnMut(Walked) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let members = files
        .into_iter()
        .map(|member| member.into_member(archive))
        .collect::<std::io::Result<Vec<_>>>()?;
    for member in members {
        sink(Walked::Member(Box::new(member)))?;
    }
    Ok(())
}

fn expand_members(
    mut pending: Vec<PendingMember>,
    root: &Path,
    archive: &HomePaths,
    origin: Option<&str>,
    seen: &mut Expansion,
    sink: &mut dyn FnMut(Walked) -> std::io::Result<()>,
) -> std::io::Result<()> {
    // Files at one container level share a package. Settle those roles before
    // expanding containers so uploaded archives are kept as attachment bytes.
    classify(&mut pending, root, origin)?;
    let (containers, files): (Vec<_>, Vec<_>) =
        pending.into_iter().partition(PendingMember::is_container);
    hand_on_files(files, archive, sink)?;
    for container in containers {
        expand(container, archive, origin, seen, sink)?;
    }
    Ok(())
}

/// A file given directly: a container is left in its file, to be read from
/// there; any other file is prepared.
fn prepare_source(path: PathBuf, archive: &HomePaths) -> std::io::Result<PendingMember> {
    let mut source = SourceFile::open(&path)?;
    let before = FileFacts::of(&source.metadata()?);
    let mut magic = Vec::with_capacity(4);
    (&mut source).take(4).read_to_end(&mut magic)?;
    let format = Container::of(&path, &magic);
    if !matches!(format, Ok(None)) {
        source.rewind()?;
        let (hash, length) = polylogue_model::BlobHash::of_reader(&mut source)?;
        unchanged(&source.0, before, length)?;
        return Ok(PendingMember {
            path,
            origin: None,
            in_container: None,
            refusal: None,
            format,
            body: Received::File(hash, before),
        });
    }
    source.rewind()?;
    let pending = PendingMember::prepare(path, archive, &mut source, None, before.size)?;
    unchanged(&source.0, before, pending.identity().1)?;
    Ok(pending)
}

/// An import may reopen a source for hashing or expansion. Check each opened
/// descriptor, including when the path changed since the directory walk.
struct SourceFile(std::fs::File);

impl SourceFile {
    fn open(path: &Path) -> std::io::Result<Self> {
        check_current()?;
        // Check the descriptor after a nonblocking open, so a pipe without
        // a writer cannot hold the import even if it replaced a regular file.
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(path)?;
        if !file.metadata()?.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "import source is not a regular file",
            ));
        }
        Ok(Self(file))
    }

    fn metadata(&self) -> std::io::Result<std::fs::Metadata> {
        self.0.metadata()
    }
}

impl Read for SourceFile {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        check_current()?;
        self.0.read(bytes)
    }
}

impl Seek for SourceFile {
    fn seek(&mut self, position: std::io::SeekFrom) -> std::io::Result<u64> {
        check_current()?;
        self.0.seek(position)
    }
}

/// Only ancestors can form a cycle. Equal containers at other positions
/// supply independent receiving evidence for their members.
#[derive(Default)]
struct Expansion {
    ancestors: Vec<polylogue_model::BlobHash>,
}

/// Refuses a member whose declared decoded size cannot fit in the free
/// staging space, before any of it is decoded.
fn fits_in_staging(archive: &HomePaths, declared: u64) -> std::io::Result<()> {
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
    archive: &HomePaths,
    origin: Option<&str>,
    seen: &mut Expansion,
    sink: &mut dyn FnMut(Walked) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let PendingMember {
        path,
        body,
        in_container,
        format,
        ..
    } = pending;
    let container = format?.expect("only containers reach expansion");
    // The container's bytes: its own file when it was given directly, else
    // its prepared member bytes. Neither is stored.
    let mut descriptor = None;
    let (mut file, hash, length): (Box<dyn ReadSeek>, _, _) = match &body {
        Received::Prepared(bytes) => (
            Box::new(bytes.reader().map_err(std::io::Error::other)?),
            bytes.hash(),
            bytes.len(),
        ),
        Received::Zip(_) => unreachable!("a ZIP attachment is never expanded"),
        Received::File(hash, facts) => {
            let file = SourceFile::open(&path)?;
            unchanged(&file.0, *facts, facts.size)?;
            descriptor = Some((file.0.try_clone()?, *facts));
            (Box::new(file), *hash, facts.size)
        }
    };
    if seen.ancestors.contains(&hash) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("container {} contains its own bytes", path.display()),
        ));
    }
    // Where this container sits, for a container that is itself a member.
    let within = in_container.clone().map(|mut place| {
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
        let entries = ZipIterable::try_new(&mut file, Default::default())
            .and_then(|mut zip| zip.files()?.collect::<zip::result::ZipResult<Vec<_>>>());
        let entries = match entries {
            Ok(entries) => entries,
            // A member that starts like a ZIP archive and cannot be read as
            // one (a damaged download kept in a Drive folder) is kept as its
            // bytes: its container was read without fault.
            Err(error) => {
                let Received::Prepared(bytes) = body else {
                    return Err(zip_error(error));
                };
                drop(file);
                return sink(Walked::Member(Box::new(Member {
                    path,
                    bytes,
                    origin: polylogue_sources::origin::by_name(KEPT),
                    in_container,
                    refusal: None,
                    not_expanded: Some(format!("not a readable ZIP archive: {error}")),
                })));
            }
        };
        member_count = entries.len() as u64;
        let mut listed = Vec::new();
        let mut declared = 0u64;
        for (i, member) in entries.into_iter().enumerate() {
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
            listed.push((
                ListedMember {
                    name: member.name_raw().to_vec(),
                    position: i as u64,
                    length: member.size(),
                    stored_length: Some(member.compressed_size()),
                    checksum: Some(format!("crc32:{:08x}", member.crc32())),
                    modified_at: member.last_modified().and_then(zip_time),
                },
                OwnedZipFileEntry::from(member),
            ));
        }
        fits_in_staging(archive, declared)?;
        // Conversations first, newest first where the container states
        // times; members a provider export names as attachments after.
        listed.sort_by_cached_key(|(member, _)| {
            (
                is_attachment(&display(&member.name)),
                std::cmp::Reverse(member.modified_at),
                member.position,
            )
        });
        // The first pass: non-attachments prepared (their content decides
        // the package), attachments read through to check them.
        for (listed, entry) in listed {
            let shown = display(&listed.name);
            let expected = listed.length;
            let read_failed = |error: std::io::Error| {
                std::io::Error::new(
                    error.kind(),
                    format!(
                        "member {shown} of {} declares {expected} decoded bytes: {error}",
                        path.display()
                    ),
                )
            };
            let mut member = entry
                .as_ref()
                .with_reader(&mut file, ZipReadOptions::default())
                .map_err(|error| read_failed(zip_error(error)))?;
            let wrong_length = || {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "member {shown} of {} decodes to a length different from its declared {expected}",
                        path.display()
                    ),
                )
            };
            // A member name is provenance, even when it starts with a slash.
            let child_path = PathBuf::from(format!("{}/{shown}", root.display()));
            // One byte past the declaration is enough to know it lied.
            let mut limited = (&mut member).take(expected.saturating_add(1));
            // A container is prepared whatever its name: whether it is kept
            // whole or expanded is its level's to decide.
            let mut magic = Vec::with_capacity(4);
            (&mut limited)
                .take(4)
                .read_to_end(&mut magic)
                .map_err(read_failed)?;
            let container = !matches!(Container::of(&child_path, &magic), Ok(None));
            if is_attachment(&shown) && !container {
                // Read through so a damaged member refuses the container now.
                let mut hasher = blake3::Hasher::new();
                hasher.update(&magic);
                let rest = std::io::copy(&mut limited, &mut hasher).map_err(read_failed)?;
                if magic.len() as u64 + rest != expected {
                    return Err(wrong_length());
                }
                drop(member);
                let hash = polylogue_model::BlobHash(*hasher.finalize().as_bytes());
                children.push((
                    listed,
                    PendingMember::deferred(child_path, entry, hash, expected),
                ));
                continue;
            }
            let child = PendingMember::prepare(
                child_path,
                archive,
                magic.as_slice().chain(limited),
                None,
                expected,
            )
            .map_err(read_failed)?;
            if child.identity().1 != expected {
                return Err(wrong_length());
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
                length,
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
    if let Some((descriptor, facts)) = descriptor {
        unchanged(&descriptor, facts, facts.size)?;
    }
    let mut pending = Vec::new();
    let place = |position, kind: &str, path_bytes, modified_at| InContainer {
        container: hash,
        format: container.format().into(),
        container_length: length,
        member_count,
        position,
        kind: kind.into(),
        path_bytes,
        stored_length: None,
        checksum: None,
        modified_at,
        within: within.clone(),
        directories: Vec::new(),
    };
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
            directories: Vec::new(),
        });
        pending.push(child);
    }
    // The container's directory entries travel with the first of its
    // members handed on, or with the first entry of a container nested in
    // it, whichever order the members take.
    let mut directories = Some(directories).filter(|directories| !directories.is_empty());
    let mut carry = |walked: &mut Walked| {
        let mut level = match walked {
            Walked::Member(member) => member.in_container.as_mut(),
            Walked::Listing(place) => Some(&mut **place),
            Walked::Top(_) => None,
        };
        while let Some(place) = level {
            if place.container == hash {
                if let Some(directories) = directories.take() {
                    place.directories.extend(directories);
                }
                break;
            }
            level = place.within.as_deref_mut();
        }
    };
    seen.ancestors.push(hash);
    let walked = {
        let mut sink = |mut walked: Walked| {
            carry(&mut walked);
            sink(walked)
        };
        if let Container::Zip = container {
            hand_on_zip(pending, &root, &mut file, archive, origin, seen, &mut sink)
        } else {
            drop(file);
            expand_members(pending, &root, archive, origin, seen, &mut sink)
        }
    };
    seen.ancestors.pop();
    walked?;
    // A container holding only directories still has its listing recorded.
    if let Some(mut directories) = directories {
        let first = directories.remove(0);
        let mut listing = place(
            first.position,
            "directory",
            first.path_bytes,
            first.modified_at,
        );
        listing.directories = directories;
        sink(Walked::Listing(Box::new(listing)))?;
    }
    Ok(())
}

/// A ZIP archive's second pass: its level classified, its files and nested
/// containers handed on, then each attachment prepared from the archive and
/// handed on in turn.
fn hand_on_zip(
    mut pending: Vec<PendingMember>,
    root: &Path,
    file: &mut Box<dyn ReadSeek>,
    archive: &HomePaths,
    origin: Option<&str>,
    seen: &mut Expansion,
    sink: &mut dyn FnMut(Walked) -> std::io::Result<()>,
) -> std::io::Result<()> {
    classify(&mut pending, root, origin)?;
    let (deferred, prepared): (Vec<_>, Vec<_>) = pending
        .into_iter()
        .partition(|member| matches!(member.body, Received::Zip(_)));
    let (containers, files): (Vec<_>, Vec<_>) =
        prepared.into_iter().partition(PendingMember::is_container);
    hand_on_files(files, archive, sink)?;
    for container in containers {
        expand(container, archive, origin, seen, sink)?;
    }
    for stub in deferred {
        let Received::Zip(place) = stub.body else {
            unreachable!("partitioned ZIP member");
        };
        polylogue_store::fault::check("import.member", &stub.path.to_string_lossy())
            .map_err(std::io::Error::other)?;
        let member = place
            .entry
            .as_ref()
            .with_reader(file, ZipReadOptions::default())
            .map_err(zip_error)?;
        let mut child = PendingMember::prepare(
            stub.path,
            archive,
            member.take(place.length.saturating_add(1)),
            stub.in_container,
            place.length,
        )?;
        if child.identity() != (place.hash, place.length) {
            return Err(std::io::Error::other(
                polylogue_store::StoreError::SourceChanged(
                    "ZIP member changed after its receiving read",
                ),
            ));
        }
        if stub.origin.is_some() {
            // The manifest already settled this member's role during the
            // first pass. It remains opaque regardless of its contents.
            child.origin = stub.origin;
        } else {
            child.recognize(origin)?;
            classify_member(&mut child, place.package, place.recognized);
        }
        sink(Walked::Member(Box::new(child.into_member(archive)?)))?;
    }
    Ok(())
}

/// A source the container readers can seek in: its file, or prepared bytes.
trait ReadSeek: Read + Seek {}
impl<T: Read + Seek> ReadSeek for T {}

fn zip_error(error: zip::result::ZipError) -> std::io::Error {
    match error {
        zip::result::ZipError::Io(error) => error,
        error => std::io::Error::new(std::io::ErrorKind::InvalidData, error),
    }
}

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
    use polylogue_sources::origin::Package;
    let mut package_roots = std::collections::HashSet::new();
    for member in pending.iter_mut().filter(|item| !item.is_container()) {
        // An attachment read in a ZIP archive's second pass is recognized
        // then; its name already counts here.
        if !matches!(member.body, Received::Zip(_)) {
            member.recognize(origin)?;
        }
        if Package::root_name(file_name(&member.path)) {
            package_roots.insert(member.path.parent().unwrap_or(Path::new("")).to_path_buf());
        }
        let mut prefix = PathBuf::new();
        for part in member.path.components() {
            prefix.push(part);
            if part.as_os_str() == Package::TAKEOUT {
                package_roots.insert(prefix);
                break;
            }
        }
    }
    let keys: Vec<_> = pending
        .iter()
        .map(|item| {
            let path = &item.path;
            path.ancestors()
                .find(|ancestor| package_roots.contains(*ancestor))
                .or_else(|| path.parent())
                .unwrap_or(Path::new(""))
                .to_path_buf()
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
        // Without an explicit package root, a group is one directory. A
        // Drive folder download can put uploads with no extension next to
        // its AI Studio prompt documents.
        let ai_studio_folder = package.is_none()
            && group.recognized
            && !package_roots.contains(key.as_path())
            && group
                .members
                .iter()
                .filter_map(|(_, origin)| *origin)
                .all(|origin| origin.name == polylogue_sources::ai_studio::ORIGIN);
        packages.insert(*key, (package, group.recognized, ai_studio_folder));
    }
    for (item, key) in pending.iter_mut().zip(&keys) {
        let container = item.is_container();
        let member = item;
        let (package, recognized, ai_studio_folder) =
            packages.get(key).copied().unwrap_or_default();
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
                            .is_some_and(|assets| (assets.keep_container)(&relative))
                })
            });
            let folder_upload = ai_studio_folder
                && member.in_container.is_some()
                && member.path.extension().is_none()
                && matches!(member.format, Ok(Some(Container::Zip)));
            if attachment || folder_upload {
                member.keep();
            }
            continue;
        }
        if let Received::Zip(place) = &mut member.body {
            place.package = package;
            place.recognized = recognized;
            continue;
        }
        classify_member(member, package, recognized);
    }
    bundle::preflight(pending)
}

/// Classify a member using the package and the origin it declares on its own.
fn classify_member(
    member: &mut PendingMember,
    package: Option<polylogue_sources::origin::Package>,
    recognized: bool,
) {
    use polylogue_sources::origin::{Package, UnclaimedMemberRule};
    let kept = polylogue_sources::origin::by_name(KEPT);
    let alone = member.origin;
    let name = file_name(&member.path);
    let path = member.path.to_string_lossy();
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
    if member.origin.is_none() && package == Some(Package::Takeout) {
        member.refusal = Some("Google Takeout product outside Polylogue's capture scope".into());
    }
}

fn file_name(path: &Path) -> &str {
    path.file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("")
}

#[cfg(test)]
mod tests;
