// Copyright (c) 2027 Damien Boureille
// Licensed under the MIT License.

//! `hf://[datasets/]<owner>/<name>[@<revision>]/<file>`, the syntax of
//! `HfFileSystem`, as in `hf://google/gemma-4-E2B-it/model.safetensors`.
//!
//! Files go to the `huggingface_hub` cache, with its layout and locks, so a
//! model downloaded from Python is reused:
//!
//! ```text
//! <cache>/models--<owner>--<name>/blobs/<etag>
//! <cache>/models--<owner>--<name>/snapshots/<commit>/<file> -> ../../blobs/<etag>
//! <cache>/models--<owner>--<name>/refs/<revision>
//! <cache>/.locks/models--<owner>--<name>/<etag>.lock
//! ```

use crate::core::error::SheafError;
use crate::sheaf_msg;
use std::io::{IsTerminal, Write};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

pub(crate) struct HubFile {
    /// `models` or `datasets`
    kind: &'static str,
    /// `<owner>/<name>`
    repo: String,
    revision: String,
    /// `/`-separated path in the repository
    file: String,
}

/// The environment variables read by huggingface_hub.
struct Settings {
    cache: PathBuf,
    endpoint: String,
    token: Option<String>,
    offline: bool,
}

/// What the Hub says about a file.
struct Metadata {
    commit: String,
    etag: String,
    size: u64,
}

/// A HEAD request that failed. Only `Unreachable` falls back to the cache.
enum HeadError {
    /// No answer, a server error, or an access refused, as when a token
    /// expired. huggingface_hub uses the cache in all these cases.
    Unreachable(String),
    /// The repository, revision or file doesn't exist, or moved.
    NotFound(String),
}

impl HubFile {
    /// `None` when `path` is not an `hf://` path.
    pub(crate) fn parse(path: &str) -> Result<Option<Self>, SheafError> {
        let Some(rest) = path.strip_prefix("hf://") else {
            return Ok(None);
        };
        let invalid = || error(format!("'{path}': expected hf://<owner>/<name>[@<revision>]/<file>"));
        let (kind, rest) = match rest.strip_prefix("datasets/") {
            Some(rest) => ("datasets", rest),
            None => ("models", rest),
        };
        let mut parts = rest.splitn(3, '/');
        let (Some(owner), Some(name), Some(file)) = (parts.next(), parts.next(), parts.next()) else {
            return Err(invalid());
        };
        let (name, revision) = name.split_once('@').unwrap_or((name, "main"));
        Self::new(kind, format!("{owner}/{name}"), revision.replace("%2F", "/"), file.to_string())
            .map(Some)
            .map_err(|_| invalid())
    }

    /// Each part becomes a path in the cache, so none may leave it. This
    /// matters for shard names, which come from a downloaded index.
    fn new(kind: &'static str, repo: String, revision: String, file: String) -> Result<Self, SheafError> {
        let repo_chars = repo.chars().all(|c| c.is_ascii_alphanumeric() || "/-_.".contains(c));
        if !(repo_chars && repo.matches('/').count() == 1 && is_relative(&repo)
            && is_relative(&revision) && is_relative(&file))
        {
            return Err(error(format!("invalid Hugging Face path {repo}@{revision}/{file}")));
        }
        Ok(Self { kind, repo, revision, file })
    }

    /// The file `name` next to this one, at `commit`, as a shard next to its index.
    pub(crate) fn sibling(&self, name: &str, commit: &str) -> Result<Self, SheafError> {
        let file = match self.file.rsplit_once('/') {
            Some((directory, _)) => format!("{directory}/{name}"),
            None => name.to_string(),
        };
        Self::new(self.kind, self.repo.clone(), commit.to_string(), file)
    }

    /// Local path and commit of the file, downloaded if missing, as
    /// `hf_hub_download`.
    pub(crate) fn fetch(&self) -> Result<(PathBuf, String), SheafError> {
        self.fetch_with(&Settings::from_env()?)
    }

    fn fetch_with(&self, settings: &Settings) -> Result<(PathBuf, String), SheafError> {
        let folder = format!("{}--{}", self.kind, self.repo.replace('/', "--"));
        let storage = settings.cache.join(&folder);
        let snapshot = |commit: &str| self.file.split('/').fold(storage.join("snapshots").join(commit), |p, s| p.join(s));
        let cached = || {
            let commit = if is_commit(&self.revision) {
                self.revision.clone()
            } else {
                std::fs::read_to_string(storage.join("refs").join(&self.revision)).ok()?.trim().to_string()
            };
            let path = snapshot(&commit);
            (is_commit(&commit) && path.exists()).then_some((path, commit))
        };

        if is_commit(&self.revision) && let Some(found) = cached() {
            return Ok(found);
        }
        if settings.offline {
            return cached().ok_or_else(|| error(format!("{self} is not in the cache and HF_HUB_OFFLINE is set")));
        }
        let metadata = match self.head(settings) {
            Ok(metadata) => metadata,
            Err(HeadError::NotFound(message)) => return Err(error(message)),
            Err(HeadError::Unreachable(message)) => {
                let found = cached().ok_or_else(|| error(message.clone()))?;
                sheaf_msg!("sheaf: {message}. Using the cached copy");
                return Ok(found);
            }
        };

        if is_commit(&self.revision) && metadata.commit != self.revision {
            return Err(error(format!("{self}: the Hub answered with commit {}", metadata.commit)));
        }
        // The ref moves only once the file is in the cache, so that a failed
        // download keeps the previous snapshot usable offline. Best effort, as
        // in huggingface_hub: a read-only cache still works.
        let found = |pointer: PathBuf| {
            if self.revision != metadata.commit {
                let _ = write_atomically(&storage.join("refs").join(&self.revision), &metadata.commit);
            }
            Ok((pointer, metadata.commit.clone()))
        };
        let pointer = snapshot(&metadata.commit);
        if pointer.exists() {
            return found(pointer);
        }
        let blob = storage.join("blobs").join(&metadata.etag);
        let _lock = lock(&settings.cache.join(".locks").join(&folder).join(format!("{}.lock", metadata.etag)))?;
        if !blob.exists() {
            self.download(settings, &blob, &metadata)?;
        }
        if !pointer.exists() {
            // snapshots/<commit>/<file> -> ../../blobs/<etag>, with one more
            // `..` per directory in <file>
            let up = "../".repeat(1 + self.file.split('/').count());
            let target = format!("{up}blobs/{}", metadata.etag);
            std::fs::create_dir_all(pointer.parent().unwrap())
                .and_then(|_| std::os::unix::fs::symlink(target, &pointer))
                .map_err(|e| error(format!("{self}: cannot link {}: {e}", pointer.display())))?;
        }
        found(pointer)
    }

    fn url(&self, settings: &Settings, revision: &str) -> String {
        let prefix = if self.kind == "datasets" { "datasets/" } else { "" };
        let revision = revision.replace('/', "%2F");
        format!("{}/{prefix}{}/resolve/{revision}/{}", settings.endpoint, self.repo, self.file)
    }

    fn head(&self, settings: &Settings) -> Result<Metadata, HeadError> {
        let url = self.url(settings, &self.revision);
        let output = curl(settings, &["--silent", "--show-error", "--head", "--max-time", "30",
                                      "--header", "Accept-Encoding: identity", &url], true)
            .map_err(|e| HeadError::Unreachable(e.to_string()))?;
        if !output.status.success() {
            let reason = String::from_utf8_lossy(&output.stderr);
            return Err(HeadError::Unreachable(format!("{self}: cannot reach the Hub: {}", reason.trim())));
        }
        let text = String::from_utf8_lossy(&output.stdout);
        // Behind a proxy, curl prints the proxy answer first.
        let block = text.split("\r\n\r\n").filter(|b| b.starts_with("HTTP/")).last().unwrap_or("");
        let status: u16 = block.split_whitespace().nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
        let header = |name: &str| block.lines().find_map(|line| {
            let (key, value) = line.split_once(':')?;
            key.trim().eq_ignore_ascii_case(name).then(|| value.trim())
        });
        let login = "Accept its license on huggingface.co, then set HF_TOKEN or run `hf auth login`";
        match status {
            404 => return Err(HeadError::NotFound(format!("{self}: not found on the Hub"))),
            401 | 403 => return Err(HeadError::Unreachable(format!("{self}: access refused. {login}"))),
            400.. => return Err(HeadError::Unreachable(format!("{self}: the Hub answered {status}"))),
            _ => {}
        }
        // A 3xx with the file metadata leads to the file storage. Its
        // Content-Length is the size of the redirect, hence X-Linked-Size.
        let size = header("x-linked-size").or(if status < 300 { header("content-length") } else { None });
        let etag = header("x-linked-etag").or(header("etag"))
            .map(|etag| etag.trim_start_matches("W/").trim_matches('"').to_string());
        match (header("x-repo-commit"), etag, size.and_then(|s| s.parse().ok())) {
            (Some(commit), Some(etag), Some(size))
                if is_commit(commit) && !etag.is_empty() && etag.bytes().all(|b| b.is_ascii_alphanumeric()) =>
            {
                Ok(Metadata { commit: commit.to_string(), etag, size })
            }
            // A 3xx without metadata comes from a renamed repository.
            _ if (300..400).contains(&status) => Err(HeadError::NotFound(format!(
                "{self}: the repository moved to {}, use its new name",
                header("location").unwrap_or("another name")
            ))),
            _ => Err(HeadError::Unreachable(format!("{self}: unexpected answer from the Hub ({status})"))),
        }
    }

    /// Downloads the file at the commit given by `head` into
    /// `<blob>.incomplete`, resuming an interrupted download, as
    /// huggingface_hub does.
    fn download(&self, settings: &Settings, blob: &Path, metadata: &Metadata) -> Result<(), SheafError> {
        let partial = PathBuf::from(format!("{}.incomplete", blob.display()));
        let length = |path: &Path| std::fs::metadata(path).map_or(0, |m| m.len());
        std::fs::create_dir_all(blob.parent().unwrap())
            .and_then(|_| std::fs::OpenOptions::new().create(true).append(true).open(&partial))
            .map_err(|e| error(format!("{self}: cannot create {}: {e}", partial.display())))?;
        if length(&partial) > metadata.size {
            let _ = std::fs::File::create(&partial);
        }
        if length(&partial) < metadata.size {
            let size = match metadata.size {
                size if size < 1_000_000 => format!("{:.1} KB", size as f64 / 1e3),
                size => format!("{:.1} MB", size as f64 / 1e6),
            };
            sheaf_msg!("sheaf: downloading {self} ({size})");
            let progress = if std::io::stderr().is_terminal() { "--progress-bar" } else { "--silent" };
            let output = curl(settings, &[progress, "--show-error", "--fail", "--location", "--continue-at", "-",
                                          "--output", &partial.to_string_lossy(),
                                          &self.url(settings, &metadata.commit)], false)?;
            if !output.status.success() {
                return Err(error(format!("{self}: download failed, run again to resume it")));
            }
        }
        if length(&partial) != metadata.size {
            let _ = std::fs::remove_file(&partial);
            return Err(error(format!("{self}: the downloaded file doesn't have the expected size")));
        }
        std::fs::rename(&partial, blob).map_err(|e| error(format!("{self}: {e}")))
    }
}

impl std::fmt::Display for HubFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let prefix = if self.kind == "datasets" { "datasets/" } else { "" };
        let revision = if self.revision == "main" { String::new() } else { format!("@{}", self.revision) };
        write!(f, "hf://{prefix}{}{revision}/{}", self.repo, self.file)
    }
}

impl Settings {
    fn from_env() -> Result<Self, SheafError> {
        let hf_home = match env_path("HF_HOME") {
            Some(path) => path,
            None => env_path("XDG_CACHE_HOME").or_else(|| env_path("HOME").map(|home| home.join(".cache")))
                .ok_or_else(|| error("cannot locate the Hugging Face cache: HOME is not set".into()))?
                .join("huggingface"),
        };
        let cache = env_path("HF_HUB_CACHE").or_else(|| env_path("HUGGINGFACE_HUB_CACHE"))
            .unwrap_or_else(|| hf_home.join("hub"));
        // HF_TOKEN, or the file written by `hf auth login`
        let token_path = env_path("HF_TOKEN_PATH").unwrap_or_else(|| hf_home.join("token"));
        let token = std::env::var("HF_TOKEN").ok().or_else(|| std::fs::read_to_string(token_path).ok())
            .map(|token| token.trim().to_string())
            .filter(|token| !token.is_empty());
        let endpoint = std::env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".into());
        let flag = |name: &str| std::env::var(name)
            .is_ok_and(|v| matches!(v.to_ascii_uppercase().as_str(), "1" | "ON" | "YES" | "TRUE"));
        Ok(Self {
            cache,
            endpoint: endpoint.trim_end_matches('/').to_string(),
            token,
            offline: flag("HF_HUB_OFFLINE") || flag("TRANSFORMERS_OFFLINE"),
        })
    }
}

/// Runs curl with the Hub token, if any, passed on standard input so that it
/// stays out of the process list. curl drops it on redirects to other hosts.
/// `-q`, which must come first, ignores the user's `.curlrc`.
fn curl(settings: &Settings, args: &[&str], capture: bool) -> Result<Output, SheafError> {
    let (stdout, stderr) = if capture { (Stdio::piped(), Stdio::piped()) } else { (Stdio::null(), Stdio::inherit()) };
    let mut child = Command::new("curl")
        .args(["-q", "--connect-timeout", "10", "--config", "-"])
        .args(args)
        .stdin(Stdio::piped()).stdout(stdout).stderr(stderr)
        .spawn()
        .map_err(|e| error(format!("curl is needed to download from the Hugging Face Hub: {e}")))?;
    let mut stdin = child.stdin.take().unwrap();
    if let Some(token) = &settings.token {
        let _ = writeln!(stdin, "header = \"Authorization: Bearer {}\"", token.replace(['"', '\\'], ""));
    }
    drop(stdin);
    child.wait_with_output().map_err(|e| error(format!("curl: {e}")))
}

/// `flock`, as the `filelock` package used by huggingface_hub, so Sheaf and
/// Python never download the same blob at once. Released when dropped.
fn lock(path: &Path) -> Result<std::fs::File, SheafError> {
    let open = || {
        std::fs::create_dir_all(path.parent().unwrap())?;
        std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(path)
    };
    let file = open().map_err(|e| error(format!("cannot open {}: {e}", path.display())))?;
    // SAFETY: the descriptor belongs to `file`, which outlives the call.
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        sheaf_msg!("sheaf: waiting for another download to finish");
        // SAFETY: as above.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) } != 0 {
            return Err(error(format!("cannot lock {}", path.display())));
        }
    }
    Ok(file)
}

/// Other processes read refs while we write them, so they are written to a
/// temporary file, then renamed.
fn write_atomically(path: &Path, content: &str) -> std::io::Result<()> {
    std::fs::create_dir_all(path.parent().unwrap())?;
    let temporary = PathBuf::from(format!("{}.{}.tmp", path.display(), std::process::id()));
    std::fs::write(&temporary, content)?;
    std::fs::rename(&temporary, path)
}

fn env_path(name: &str) -> Option<PathBuf> {
    let value = std::env::var(name).ok().filter(|value| !value.is_empty())?;
    match (value.strip_prefix("~/"), std::env::var("HOME")) {
        (Some(rest), Ok(home)) => Some(Path::new(&home).join(rest)),
        _ => Some(PathBuf::from(value)),
    }
}

/// A non-empty `/`-separated path without `.`, `..` or empty parts.
fn is_relative(path: &str) -> bool {
    path.split('/').all(|part| !part.is_empty() && part != "." && part != ".." && !part.contains(['\\', '\0']))
}

fn is_commit(revision: &str) -> bool {
    revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit())
}

fn error(message: String) -> SheafError {
    SheafError::Io(message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

    /// A fake Hub. `files` maps a resolve path at `main` to its content.
    /// HEAD answers for any revision with `COMMIT`, GET only at `COMMIT`.
    /// As on the real Hub, `.safetensors` files are LFS files: their resolve
    /// URL redirects to a CDN, here `/cdn/e<size>`. Requests are logged.
    struct FakeHub {
        endpoint: String,
        requests: Arc<Mutex<Vec<String>>>,
    }

    impl FakeHub {
        fn start(files: &[(&str, &'static [u8])]) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let endpoint = format!("http://{}", listener.local_addr().unwrap());
            let files: Vec<(String, &'static [u8])> = files.iter().map(|(p, c)| (p.to_string(), *c)).collect();
            let requests = Arc::new(Mutex::new(Vec::new()));
            let log = requests.clone();
            std::thread::spawn(move || {
                for stream in listener.incoming().flatten() {
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut lines = Vec::new();
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                            break;
                        }
                        lines.push(line.trim_end().to_string());
                    }
                    let Some(first) = lines.first() else { continue };
                    let (method, target) = first.split_once(' ').unwrap();
                    let target = target.split(' ').next().unwrap().to_string();
                    let range = lines.iter().find_map(|l| l.strip_prefix("Range: bytes=")).map(|r| {
                        r.trim_end_matches('-').parse::<usize>().unwrap()
                    });
                    log.lock().unwrap().push(format!("{method} {target}{}",
                        range.map_or(String::new(), |r| format!(" from {r}"))));
                    // (repository, revision, file) of a resolve URL
                    let split = |url: &str| -> Option<(String, String, String)> {
                        let (repo, rest) = url.split_once("/resolve/")?;
                        let (revision, file) = rest.split_once('/')?;
                        Some((repo.into(), revision.into(), file.into()))
                    };
                    let resolved = files.iter().find(|(path, _)| match (split(path), split(&target)) {
                        (Some((repo, _, file)), Some((asked_repo, revision, asked_file))) => {
                            repo == asked_repo && file == asked_file && (method == "HEAD" || revision == COMMIT)
                        }
                        _ => false,
                    });
                    let mut out = stream;
                    if let Some((path, content)) = resolved && path.ends_with(".safetensors") {
                        let size = content.len();
                        let _ = out.write_all(format!(
                            "HTTP/1.1 307 Temporary Redirect\r\nX-Repo-Commit: {COMMIT}\r\n\
                             X-Linked-Etag: \"e{size}\"\r\nX-Linked-Size: {size}\r\n\
                             Location: /cdn/e{size}\r\nContent-Length: 0\r\n\r\n"
                        ).as_bytes());
                        continue;
                    }
                    let cdn = files.iter().find(|(_, content)| target == format!("/cdn/e{}", content.len()));
                    let Some((_, content)) = resolved.or(cdn) else {
                        let _ = out.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
                        continue;
                    };
                    let start = range.unwrap_or(0).min(content.len());
                    let head = format!(
                        "HTTP/1.1 {}\r\nX-Repo-Commit: {COMMIT}\r\nETag: \"e{}\"\r\nContent-Length: {}\r\n\r\n",
                        match range {
                            Some(_) => format!("206 Partial Content\r\nContent-Range: bytes {start}-{}/{}",
                                               content.len() - 1, content.len()),
                            None => "200 OK".to_string(),
                        },
                        content.len(),
                        if method == "HEAD" { content.len() } else { content.len() - start },
                    );
                    let _ = out.write_all(head.as_bytes());
                    if method == "GET" {
                        let _ = out.write_all(&content[start..]);
                    }
                }
            });
            Self { endpoint, requests }
        }

        fn settings(&self, cache: &Path) -> Settings {
            Settings { cache: cache.to_path_buf(), endpoint: self.endpoint.clone(), token: None, offline: false }
        }

        fn requests(&self) -> Vec<String> {
            std::mem::take(&mut self.requests.lock().unwrap())
        }
    }

    fn temporary_cache(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("sheaf-hub-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        path
    }

    fn parse(path: &str) -> HubFile {
        HubFile::parse(path).unwrap().unwrap()
    }

    #[test]
    fn parses_paths() {
        assert!(HubFile::parse("model.safetensors").unwrap().is_none());
        let file = parse("hf://google/gemma-4-E2B-it/model.safetensors");
        assert_eq!((file.kind, file.repo.as_str(), file.revision.as_str()), ("models", "google/gemma-4-E2B-it", "main"));
        let file = parse("hf://datasets/owner/data@refs%2Fpr%2F3/train/part-0.npy");
        assert_eq!((file.kind, file.revision.as_str(), file.file.as_str()), ("datasets", "refs/pr/3", "train/part-0.npy"));
        assert_eq!(file.sibling("part-1.npy", COMMIT).unwrap().file, "train/part-1.npy");
    }

    #[test]
    fn rejects_paths_leaving_the_cache() {
        for path in ["hf://gpt2/config.json", "hf://owner/name", "hf://../name/file", "hf://owner/name/../x",
                     "hf://owner/name@../x/file", "hf://owner/name//file"] {
            assert!(HubFile::parse(path).is_err(), "{path} should be rejected");
        }
        // Shard names come from a downloaded index.
        let index = parse("hf://owner/name/model.safetensors.index.json");
        for shard in ["../../../../x", "a/../../b", "/etc/passwd", ""] {
            assert!(index.sibling(shard, COMMIT).is_err(), "{shard} should be rejected");
        }
    }

    #[test]
    fn downloads_at_the_commit_then_reads_the_cache() {
        let hub = FakeHub::start(&[("/owner/name/resolve/main/config.json", b"{\"a\": 1}")]);
        let cache = temporary_cache("pinned");
        let file = parse("hf://owner/name/config.json");

        let (path, commit) = file.fetch_with(&hub.settings(&cache)).unwrap();
        assert_eq!(commit, COMMIT);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{\"a\": 1}");
        assert_eq!(std::fs::read_to_string(cache.join("models--owner--name/refs/main")).unwrap(), COMMIT);
        // The GET asks for the commit the HEAD returned.
        assert_eq!(hub.requests(), [
            "HEAD /owner/name/resolve/main/config.json".to_string(),
            format!("GET /owner/name/resolve/{COMMIT}/config.json"),
        ]);

        // Offline, and for a pinned commit, the cache answers alone.
        let offline = Settings { offline: true, ..hub.settings(&cache) };
        assert_eq!(file.fetch_with(&offline).unwrap().0, path);
        let pinned = parse(&format!("hf://owner/name@{COMMIT}/config.json"));
        assert_eq!(pinned.fetch_with(&hub.settings(&cache)).unwrap().0, path);
        assert!(hub.requests().is_empty());

        // A file that doesn't exist is an error even with a cache.
        assert!(parse("hf://owner/name/missing.json").fetch_with(&hub.settings(&cache)).is_err());
        let _ = std::fs::remove_dir_all(cache);
    }

    /// What the Hub answers for LFS files, as for Gemma weights.
    #[test]
    fn follows_lfs_redirects() {
        let hub = FakeHub::start(&[("/owner/name/resolve/main/model.safetensors", b"weights")]);
        let cache = temporary_cache("lfs");
        let (path, _) = parse("hf://owner/name/model.safetensors").fetch_with(&hub.settings(&cache)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"weights");
        assert!(cache.join("models--owner--name/blobs/e7").exists());
        assert_eq!(hub.requests(), [
            "HEAD /owner/name/resolve/main/model.safetensors".to_string(),
            format!("GET /owner/name/resolve/{COMMIT}/model.safetensors"),
            "GET /cdn/e7".to_string(),
        ]);
        let _ = std::fs::remove_dir_all(cache);
    }

    #[test]
    fn rejects_another_commit_than_the_pinned_one() {
        let hub = FakeHub::start(&[("/owner/name/resolve/main/config.json", b"{}")]);
        let cache = temporary_cache("mismatch");
        let other = "89abcdef0123456789abcdef0123456789abcdef";
        let file = parse(&format!("hf://owner/name@{other}/config.json"));
        let message = file.fetch_with(&hub.settings(&cache)).unwrap_err().to_string();
        assert!(message.contains(COMMIT), "{message}");
        let _ = std::fs::remove_dir_all(cache);
    }

    /// A failed download leaves refs/main on the last snapshot that works.
    #[test]
    fn keeps_the_ref_when_a_download_fails() {
        let hub = FakeHub::start(&[("/owner/name/resolve/main/config.json", b"{}")]);
        let cache = temporary_cache("keep-ref");
        let reference = cache.join("models--owner--name/refs/main");
        write_atomically(&reference, "89abcdef0123456789abcdef0123456789abcdef").unwrap();
        // The blob directory is a file, so the download can't start.
        std::fs::write(cache.join("models--owner--name/blobs"), "").unwrap();
        assert!(parse("hf://owner/name/config.json").fetch_with(&hub.settings(&cache)).is_err());
        assert_eq!(std::fs::read_to_string(&reference).unwrap(), "89abcdef0123456789abcdef0123456789abcdef");
        let _ = std::fs::remove_dir_all(cache);
    }

    #[test]
    fn falls_back_to_the_cache_when_the_hub_is_unreachable() {
        let cache = temporary_cache("unreachable");
        let storage = cache.join("models--owner--name");
        std::fs::create_dir_all(storage.join(format!("snapshots/{COMMIT}"))).unwrap();
        std::fs::write(storage.join(format!("snapshots/{COMMIT}/config.json")), "{}").unwrap();
        write_atomically(&storage.join("refs/main"), COMMIT).unwrap();
        let unreachable = Settings {
            cache: cache.clone(), endpoint: "http://127.0.0.1:9".into(), token: None, offline: false,
        };
        assert!(parse("hf://owner/name/config.json").fetch_with(&unreachable).is_ok());
        assert!(parse("hf://owner/name/other.json").fetch_with(&unreachable).is_err());
        // A corrupted ref must not lead outside the snapshots.
        std::fs::write(storage.join("refs/main"), "../../..").unwrap();
        assert!(parse("hf://owner/name/config.json").fetch_with(&unreachable).is_err());
        let _ = std::fs::remove_dir_all(cache);
    }

    #[test]
    fn resumes_an_interrupted_download() {
        let content: &'static [u8] = b"0123456789";
        let hub = FakeHub::start(&[("/owner/name/resolve/main/weights.bin", content)]);
        let cache = temporary_cache("resume");
        let blobs = cache.join("models--owner--name/blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::write(blobs.join("e10.incomplete"), &content[..4]).unwrap();

        let (path, _) = parse("hf://owner/name/weights.bin").fetch_with(&hub.settings(&cache)).unwrap();
        assert_eq!(std::fs::read(path).unwrap(), content);
        assert_eq!(hub.requests()[1], format!("GET /owner/name/resolve/{COMMIT}/weights.bin from 4"));
        let _ = std::fs::remove_dir_all(cache);
    }

    #[test]
    fn downloads_empty_files() {
        let hub = FakeHub::start(&[("/owner/name/resolve/main/empty.txt", b"")]);
        let cache = temporary_cache("empty");
        let (path, _) = parse("hf://owner/name/empty.txt").fetch_with(&hub.settings(&cache)).unwrap();
        assert_eq!(std::fs::read(path).unwrap(), b"");
        let _ = std::fs::remove_dir_all(cache);
    }

    #[test]
    fn reports_renamed_repositories() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let _ = stream.read(&mut [0; 4096]);
                let _ = stream.write_all(b"HTTP/1.1 307 Temporary Redirect\r\n\
                    Location: /new/name/resolve/main/config.json\r\nContent-Length: 0\r\n\r\n");
            }
        });
        let cache = temporary_cache("renamed");
        let settings = Settings { cache: cache.clone(), endpoint, token: None, offline: false };
        let message = parse("hf://old/name/config.json").fetch_with(&settings).unwrap_err().to_string();
        assert!(message.contains("/new/name/"), "{message}");
        let _ = std::fs::remove_dir_all(cache);
    }
}
