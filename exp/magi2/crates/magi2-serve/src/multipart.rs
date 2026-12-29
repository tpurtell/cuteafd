//! Zero-dependency RFC 7578 `multipart/form-data` parser for `/v1/videos` and `/v1/videos/edits`.

use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct MultipartPart {
    pub name: String,
    pub filename: Option<String>,
    pub content_type: Option<String>,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, Default)]
pub struct ParsedMultipart {
    pub fields: BTreeMap<String, String>,
    pub files: BTreeMap<String, MultipartPart>,
}

/// Extracts `boundary=...` from a `Content-Type: multipart/form-data; boundary=...` header.
pub fn extract_boundary(content_type: &str) -> Option<String> {
    for part in content_type.split(';') {
        let trimmed = part.trim();
        if let Some(rest) = trimmed.strip_prefix("boundary=") {
            let unquoted = rest.trim().trim_matches('"');
            if !unquoted.is_empty() {
                return Some(unquoted.to_string());
            }
        }
    }
    None
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn parse_disposition(header_val: &str) -> (Option<String>, Option<String>) {
    let mut name = None;
    let mut filename = None;
    for seg in header_val.split(';') {
        let s = seg.trim();
        if let Some(v) = s.strip_prefix("name=") {
            name = Some(v.trim().trim_matches('"').to_string());
        } else if let Some(v) = s.strip_prefix("filename=") {
            filename = Some(v.trim().trim_matches('"').to_string());
        }
    }
    (name, filename)
}

pub fn parse_multipart_form(content_type: &str, body: &[u8]) -> Result<ParsedMultipart, String> {
    let boundary = extract_boundary(content_type)
        .ok_or_else(|| "missing multipart/form-data boundary".to_string())?;
    let delim = format!("--{boundary}");
    let delim_bytes = delim.as_bytes();

    let mut parsed = ParsedMultipart::default();
    let mut pos = find_bytes(body, delim_bytes)
        .ok_or_else(|| "multipart body does not contain opening boundary".to_string())?;
    pos += delim_bytes.len();

    loop {
        if body.get(pos..pos + 2) == Some(b"--") {
            break;
        }
        if body.get(pos..pos + 2) == Some(b"\r\n") {
            pos += 2;
        } else if body.get(pos..pos + 1) == Some(b"\n") {
            pos += 1;
        } else {
            return Err("malformed multipart boundary delimiter".into());
        }

        let header_end_rel = find_bytes(&body[pos..], b"\r\n\r\n")
            .ok_or_else(|| "missing multipart header/body separator".to_string())?;
        let headers_raw = std::str::from_utf8(&body[pos..pos + header_end_rel])
            .map_err(|_| "invalid UTF-8 in multipart headers".to_string())?;
        pos += header_end_rel + 4;

        let next_delim_rel = find_bytes(&body[pos..], delim_bytes)
            .ok_or_else(|| "missing closing multipart boundary".to_string())?;
        let mut part_end = pos + next_delim_rel;
        if part_end >= pos + 2 && &body[part_end - 2..part_end] == b"\r\n" {
            part_end -= 2;
        } else if part_end >= pos + 1 && &body[part_end - 1..part_end] == b"\n" {
            part_end -= 1;
        }
        let data = body[pos..part_end].to_vec();
        pos += next_delim_rel + delim_bytes.len();

        let mut field_name = None;
        let mut filename = None;
        let mut part_ct = None;
        for line in headers_raw.lines() {
            if let Some((k, v)) = line.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-disposition") {
                    let (n, f) = parse_disposition(v.trim());
                    field_name = n;
                    filename = f;
                } else if k.trim().eq_ignore_ascii_case("content-type") {
                    part_ct = Some(v.trim().to_string());
                }
            }
        }
        let name = field_name.ok_or_else(|| "multipart part missing name".to_string())?;
        if filename.is_some() {
            parsed.files.insert(
                name.clone(),
                MultipartPart {
                    name,
                    filename,
                    content_type: part_ct,
                    data,
                },
            );
        } else {
            let val = String::from_utf8(data)
                .map_err(|_| format!("multipart field {name:?} is not valid UTF-8"))?;
            parsed.fields.insert(name, val);
        }
    }

    Ok(parsed)
}
