//! ComfyUI media uploads and the file fallback for clients that fetch history outputs.
use std::collections::HashMap;
use std::io::{self, Write};
use std::path::Path;

use axum::body::{Body, Bytes};
use axum::extract::{Multipart, Query, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json as AxJson;
use serde_json::json;
use tokio::io::AsyncReadExt;

use super::AppState;
use crate::env::ServerEnv;

fn mime_for(name: &str) -> &'static str {
    match name.rsplit('.').next().unwrap_or("").to_ascii_lowercase().as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "bmp" => "image/bmp",
        "mp4" => "video/mp4",
        "webm" => "video/webm",
        "mov" => "video/quicktime",
        "mp3" => "audio/mpeg",
        "wav" => "audio/wav",
        "flac" => "audio/flac",
        "ogg" | "opus" => "audio/ogg",
        "json" => "application/json",
        "glb" => "model/gltf-binary",
        _ => "application/octet-stream",
    }
}

pub(super) async fn view(State(s): State<AppState>, Query(q): Query<HashMap<String, String>>) -> Response {
    let Some(filename) = q.get("filename") else {
        return StatusCode::BAD_REQUEST.into_response();
    };
    let ty = q.get("type").map(String::as_str).unwrap_or("output");
    let Some(dir) = s.env.dir_for_type(ty) else {
        return StatusCode::BAD_REQUEST.into_response();
    };
    let Some(path) = ServerEnv::safe_join(dir, q.get("subfolder").map(String::as_str).unwrap_or(""), filename) else {
        return StatusCode::FORBIDDEN.into_response();
    };
    let Ok(file) = tokio::fs::File::open(&path).await else { return StatusCode::NOT_FOUND.into_response() };
    let Ok(meta) = file.metadata().await else { return StatusCode::NOT_FOUND.into_response() };
    if !meta.is_file() {
        return StatusCode::NOT_FOUND.into_response();
    }
    // Read only as the client consumes data. Bound the response to the length
    // of this open file even if the path is replaced or appended to.
    let len = meta.len();
    let stream = futures_util::stream::try_unfold((file, len), |(mut file, left)| async move {
        if left == 0 {
            return Ok::<_, io::Error>(None);
        }
        let mut bytes = vec![0; left.min(128 * 1024) as usize];
        file.read_exact(&mut bytes).await?;
        let remaining = left - bytes.len() as u64;
        Ok(Some((Bytes::from(bytes), (file, remaining))))
    });
    let mut response = Response::new(Body::from_stream(stream));
    response.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static(mime_for(filename)));
    response.headers_mut().insert(header::CONTENT_LENGTH, len.into());
    response
}

/// Finish an overwrite in a sibling file. A write failure must leave the previous file intact.
fn replace_upload(path: &Path, write: impl FnOnce(&mut std::fs::File) -> io::Result<()>) -> io::Result<()> {
    let staging = path.with_file_name(format!(".upload-{}.tmp", uuid::Uuid::new_v4()));
    let mut file = std::fs::File::create_new(&staging)?;
    let result = (|| {
        if let Ok(meta) = path.metadata() {
            if meta.permissions().readonly() {
                return Err(io::Error::new(io::ErrorKind::PermissionDenied, "read-only upload target"));
            }
            file.set_permissions(meta.permissions())?;
        }
        write(&mut file)?;
        file.flush()?;
        drop(file);
        std::fs::rename(&staging, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(staging);
    }
    result
}

/// The filename has already passed safe_join. Number only its last component,
/// even when a client includes a folder whose name contains a dot.
fn create_upload(path: &Path, name: String, write: impl FnOnce(&mut std::fs::File) -> io::Result<()>) -> io::Result<String> {
    let start = name.rfind(['/', '\\']).map_or(0, |i| i + 1);
    let leaf = &name[start..];
    let (stem, ext) = leaf.rfind('.').map_or((leaf, ""), |i| leaf.split_at(i));
    let mut candidate = path.to_owned();
    let mut i = 0u64;
    // Publish the completed file without ever replacing a concurrent upload.
    let staging = path.with_file_name(format!(".upload-{}.tmp", uuid::Uuid::new_v4()));
    let mut file = std::fs::File::create_new(&staging)?;
    let result = write(&mut file).and_then(|()| file.flush());
    drop(file);
    let published = result.and_then(|()| loop {
        match std::fs::hard_link(&staging, &candidate) {
            Ok(()) => break Ok(()),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                i += 1;
                candidate.set_file_name(format!("{stem} ({i}){ext}"));
            }
            Err(e) => break Err(e),
        }
    });
    let _ = std::fs::remove_file(staging);
    published?;
    Ok(if i == 0 { name } else { format!("{}{stem} ({i}){ext}", &name[..start]) })
}

pub(super) async fn upload_image(State(s): State<AppState>, mut form: Multipart) -> Response {
    let mut file: Option<(String, Bytes)> = None;
    let mut overwrite = false;
    let mut subfolder = String::new();
    let mut ty = "input".to_string();
    loop {
        let field = match form.next_field().await {
            Ok(Some(field)) => field,
            Ok(None) => break,
            Err(e) => return e.into_response(),
        };
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "image" if file.is_some() => return StatusCode::BAD_REQUEST.into_response(),
            "image" => {
                let fname = field.file_name().unwrap_or("upload.png").to_string();
                match field.bytes().await {
                    Ok(b) => file = Some((fname, b)),
                    Err(e) => return e.into_response(),
                }
            }
            "overwrite" | "subfolder" | "type" => {
                let text = match field.text().await {
                    Ok(text) => text,
                    Err(e) => return e.into_response(),
                };
                match name.as_str() {
                    "overwrite" => overwrite = text == "1" || text.eq_ignore_ascii_case("true"),
                    "subfolder" => subfolder = text,
                    _ => ty = text,
                }
            }
            _ => {}
        }
    }
    let Some((fname, bytes)) = file else {
        return StatusCode::BAD_REQUEST.into_response();
    };
    let Some(dir) = s.env.dir_for_type(&ty) else {
        return StatusCode::BAD_REQUEST.into_response();
    };
    if matches!(fname.rsplit(['/', '\\']).next(), Some("" | ".")) {
        return StatusCode::BAD_REQUEST.into_response();
    }
    let Some(path) = ServerEnv::safe_join(dir, &subfolder, &fname) else {
        return StatusCode::FORBIDDEN.into_response();
    };

    // Start only after the entire multipart form has arrived. Keep opening,
    // writing and cleanup in one task so a disconnect cannot interrupt them.
    let saved = tokio::task::spawn_blocking(move || {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if overwrite {
            replace_upload(&path, |f| f.write_all(&bytes))?;
            Ok(fname)
        } else {
            create_upload(&path, fname, |f| f.write_all(&bytes))
        }
    }).await;
    match saved {
        Ok(Ok(name)) => AxJson(json!({ "name": name, "subfolder": subfolder, "type": ty })).into_response(),
        failure => {
            tracing::error!("saving upload failed: {failure:?}");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_numbered_upload_removes_only_the_new_file() {
        let dir = std::env::temp_dir().join(format!("upload-test-{}", uuid::Uuid::new_v4()));
        let folder = dir.join("nested.folder");
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("input");
        std::fs::write(&path, b"original").unwrap();
        let result = create_upload(&path, "nested.folder/input".into(), |f| {
            f.write_all(b"partial")?;
            assert!(!folder.join("input (1)").exists());
            Err(io::Error::other("simulated write error"))
        });
        assert!(result.is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"original");
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 1);
        let name = create_upload(&path, "nested.folder/input".into(), |f| f.write_all(b"new")).unwrap();
        assert_eq!(name, "nested.folder/input (1)");
        assert_eq!(std::fs::read(dir.join(name)).unwrap(), b"new");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn failed_upload_keeps_the_previous_file_and_removes_staging() {
        let dir = std::env::temp_dir().join(format!("upload-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("input.png");
        std::fs::write(&path, b"original").unwrap();
        let result = replace_upload(&path, |f| {
            f.write_all(b"partial")?;
            Err(io::Error::other("simulated write error"))
        });
        assert!(result.is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"original");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        replace_upload(&path, |f| f.write_all(b"new")).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"new");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
