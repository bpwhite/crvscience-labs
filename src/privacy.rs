//! `privacy` — keep local machine details out of published artifacts.
//!
//! Release JSON and telemetry are published on crvscience.com and GitHub, so captured tool
//! output must not carry absolute local paths (which include the operator's user name).

use std::path::PathBuf;

/// Default working directory for audit/sweep binaries when none is passed on the command line:
/// `<system temp>/bio-suite/<sub>`. Keeps operator-specific paths out of source code.
pub fn default_scratch_dir(sub: &str) -> PathBuf {
    let base = std::env::temp_dir().join("bio-suite");
    if sub.is_empty() { base } else { base.join(sub) }
}

/// Root of this crate (the crvscience-labs checkout).
pub fn labs_repo_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Root of the CRV Science web checkout: `CRV_WEB_ROOT` if set, else the parent of crvscience-labs.
pub fn web_root_dir() -> PathBuf {
    std::env::var_os("CRV_WEB_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| labs_repo_dir().parent().map(PathBuf::from).unwrap_or_else(labs_repo_dir))
}

/// Repository folder names; an absolute path inside one of them is rewritten repo-relative.
const REPO_MARKERS: [&str; 2] = ["crvscience-web", "crvscience-labs"];

fn is_path_char(c: char) -> bool {
    !(c.is_whitespace()
        || matches!(
            c,
            '"' | '\'' | '`' | '<' | '>' | '|' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';'
        ))
}

/// Rewrite one absolute path token: repo-relative when it sits inside the repository,
/// `[redacted-home]` when it terminates at an OS home directory (never leaking the username),
/// `[redacted-path]` for bare drive/UNC roots, and otherwise just its final component.
fn rewrite_path(token: &str) -> String {
    let parts: Vec<&str> = token.split(['\\', '/']).filter(|p| !p.is_empty()).collect();
    if let Some(i) = parts
        .iter()
        .rposition(|p| REPO_MARKERS.iter().any(|m| p.eq_ignore_ascii_case(m)))
    {
        let rest = &parts[i + 1..];
        return if rest.is_empty() { ".".to_string() } else { rest.join("/") };
    }
    // Strip leading Windows extended-path (`\\?\`, `\\.\`, `\\?\UNC\`) and drive/WSL mount prefixes
    // so bare home directories (`C:\Users\alice`, `/home/alice/`, `/Users/bob`, `\\?\C:\Users\alice`)
    // never leak the operator's OS username as the final path component.
    let mut norm: &[&str] = &parts;
    if norm.first().is_some_and(|p| matches!(*p, "?" | ".")) {
        norm = &norm[1..];
    }
    let is_unc_ext = norm
        .first()
        .is_some_and(|p| p.eq_ignore_ascii_case("unc"));
    if is_unc_ext {
        norm = &norm[1..];
    }
    if norm.len() >= 2
        && norm[0].eq_ignore_ascii_case("mnt")
        && norm[1].len() == 1
        && norm[1].as_bytes()[0].is_ascii_alphabetic()
    {
        norm = &norm[2..];
    } else if norm
        .first()
        .is_some_and(|p| p.len() == 2 && p.as_bytes()[0].is_ascii_alphabetic() && p.as_bytes()[1] == b':')
    {
        norm = &norm[1..];
    }
    if norm.is_empty() {
        return "[redacted-path]".to_string();
    }
    if norm.len() == 1 && norm[0].eq_ignore_ascii_case("root") {
        return "[redacted-home]".to_string();
    }
    if norm.len() == 2
        && (norm[0].eq_ignore_ascii_case("users") || norm[0].eq_ignore_ascii_case("home"))
    {
        return "[redacted-home]".to_string();
    }
    // UNC bare user directory (`\\fileserver\users\alice` or `\\?\UNC\fileserver\users\alice`)
    if norm.len() == 3
        && (token.starts_with(r"\\") || is_unc_ext)
        && (norm[1].eq_ignore_ascii_case("users") || norm[1].eq_ignore_ascii_case("home"))
    {
        return "[redacted-home]".to_string();
    }
    // Bare UNC server (`\\fileserver\`) without a leaf file name
    if norm.len() == 1 && (token.starts_with(r"\\") || is_unc_ext) {
        return "[redacted-path]".to_string();
    }
    norm.last().map(|s| (*s).to_string()).unwrap_or_default()
}

/// Replace absolute local paths (`C:\Users\...`, `C:/...`, `\\?\C:\...`, `\\?\UNC\...`,
/// `\\server\share\...`, `file:///...`, `/Users/...`, `/home/...`, `/root/...`, `/mnt/<drive>/...`)
/// in free text, such as captured stdout/stderr of external tools.
pub fn redact_local_paths(text: &str) -> String {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        let (byte_idx, ch) = chars[i];
        let at_boundary =
            i == 0 || !is_path_char(chars[i - 1].1) || matches!(chars[i - 1].1, '=' | ':');
        // Drive letters can follow progress counters directly ("…8C:\Users"), so only a preceding
        // letter (as in "http:") rules a Windows path out.
        let windows_abs = (i == 0 || !chars[i - 1].1.is_ascii_alphabetic())
            && i + 2 < chars.len()
            && ch.is_ascii_alphabetic()
            && chars[i + 1].1 == ':'
            && (chars[i + 2].1 == '\\' || chars[i + 2].1 == '/');
        let windows_ext = at_boundary
            && ((i + 4 < chars.len()
                && ch == '\\'
                && chars[i + 1].1 == '\\'
                && matches!(chars[i + 2].1, '?' | '.')
                && (chars[i + 3].1 == '\\' || chars[i + 3].1 == '/'))
                || (i + 6 < chars.len()
                    && ch == '\\'
                    && chars[i + 1].1 == '\\'
                    && chars[i + 2].1 == '\\'
                    && chars[i + 3].1 == '\\'
                    && matches!(chars[i + 4].1, '?' | '.')
                    && chars[i + 5].1 == '\\'));
        let windows_unc = at_boundary
            && ((i + 3 < chars.len()
                && ch == '\\'
                && chars[i + 1].1 == '\\'
                && chars[i + 2].1.is_ascii_alphanumeric())
                || (i + 5 < chars.len()
                    && ch == '\\'
                    && chars[i + 1].1 == '\\'
                    && chars[i + 2].1 == '\\'
                    && chars[i + 3].1 == '\\'
                    && chars[i + 4].1.is_ascii_alphanumeric()));
        let tail = if matches!(ch, '/' | 'f' | 'F') {
            Some(&text[byte_idx..])
        } else {
            None
        };
        let file_uri = at_boundary
            && tail.is_some_and(|t| {
                t.len() >= 8
                    && t.as_bytes()[..7].eq_ignore_ascii_case(b"file://")
                    && (t.as_bytes()[7] == b'/'
                        || (t.len() >= 10
                            && t.as_bytes()[7].is_ascii_alphabetic()
                            && t.as_bytes()[8] == b':'
                            && matches!(t.as_bytes()[9], b'/' | b'\\'))
                        || (t.len() >= 17
                            && t.as_bytes()[7..17].eq_ignore_ascii_case(b"localhost/")))
            });
        let unix_home = at_boundary
            && tail.is_some_and(|t| {
                t.starts_with("/Users/")
                    || t.starts_with("/home/")
                    || t.starts_with("/root/")
                    || (t.len() >= 7
                        && t.starts_with("/mnt/")
                        && t.as_bytes()[5].is_ascii_alphabetic()
                        && t.as_bytes()[6] == b'/')
            });
        if file_uri {
            let start_byte = byte_idx;
            while i < chars.len() && is_path_char(chars[i].1) {
                i += 1;
            }
            let end_byte = chars.get(i).map(|&(b, _)| b).unwrap_or(text.len());
            let token = &text[start_byte..end_byte];
            let without_scheme = &token[7..];
            let path_part = if without_scheme.len() >= 10
                && without_scheme.as_bytes()[..10].eq_ignore_ascii_case(b"localhost/")
            {
                &without_scheme[9..]
            } else {
                without_scheme
            };
            out.push_str(&rewrite_path(path_part));
            continue;
        }
        if windows_abs || windows_ext || windows_unc || unix_home {
            let start_byte = byte_idx;
            while i < chars.len() && is_path_char(chars[i].1) {
                i += 1;
            }
            let end_byte = chars.get(i).map(|&(b, _)| b).unwrap_or(text.len());
            out.push_str(&rewrite_path(&text[start_byte..end_byte]));
            continue;
        }
        out.push(ch);
        i += 1;
    }
    out
}

/// Classification for terms found in downloaded FASTA/GenBank headers or metadata logs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetadataContextClass {
    BenignScientificContext,
    ReviewRawHeader,
}

/// One detected metadata term with its benign-context classification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetadataContextFlag {
    pub term: String,
    pub class: MetadataContextClass,
}

fn has_sensitive_cred_marker(lower: &str) -> bool {
    const MARKERS: [&str; 24] = [
        "api_key=",
        "api-key=",
        "apikey=",
        "x-api-key=",
        "token=",
        "access_token=",
        "access-token=",
        "auth_token=",
        "auth-token=",
        "refresh_token=",
        "refresh-token=",
        "password=",
        "passwd=",
        "secret=",
        "client_secret=",
        "client-secret=",
        "private_key=",
        "private-key=",
        "session_id=",
        "session-id=",
        "bearer=",
        "email=",
        "auth=",
        "%40",
    ];
    MARKERS.iter().any(|m| lower.contains(m))
}

/// Redact compact JSON string values for sensitive credential keys in place — supporting both
/// unescaped (`{"api_key":"secret"}`) and backslash-escaped (`{\"api_key\":\"secret\"}`) JSON —
/// while preserving valid JSON structure and surrounding punctuation.
fn redact_compact_json_secrets(tok: &str) -> Option<String> {
    const JSON_KEY_NAMES: [&str; 20] = [
        "api_key",
        "api-key",
        "apikey",
        "x-api-key",
        "x-auth-token",
        "token",
        "access_token",
        "auth_token",
        "refresh_token",
        "password",
        "passwd",
        "secret",
        "client_secret",
        "private_key",
        "email",
        "authorization",
        "proxy-authorization",
        "bearer",
        "cookie",
        "set-cookie",
    ];
    let lower = tok.to_ascii_lowercase();
    if !JSON_KEY_NAMES.iter().any(|k| lower.contains(k)) {
        return None;
    }
    let bytes = tok.as_bytes();
    let mut out = String::with_capacity(tok.len());
    let mut i = 0usize;
    let mut changed = false;
    while i < bytes.len() {
        let mut matched: Option<(usize, bool)> = None;
        if bytes[i] == b'"' {
            for &name in &JSON_KEY_NAMES {
                let end = i + 1 + name.len() + 2;
                if end <= bytes.len()
                    && lower[i + 1..].starts_with(name)
                    && bytes[i + 1 + name.len()] == b'"'
                    && bytes[i + 1 + name.len() + 1] == b':'
                {
                    matched = Some((end - i, false));
                    break;
                }
            }
        } else if bytes[i] == b'\\' && i + 1 < bytes.len() && bytes[i + 1] == b'"' {
            for &name in &JSON_KEY_NAMES {
                let end = i + 2 + name.len() + 3;
                if end <= bytes.len()
                    && lower[i + 2..].starts_with(name)
                    && bytes[i + 2 + name.len()] == b'\\'
                    && bytes[i + 2 + name.len() + 1] == b'"'
                    && bytes[i + 2 + name.len() + 2] == b':'
                {
                    matched = Some((end - i, true));
                    break;
                }
            }
        }
        if let Some((key_len, escaped_quotes)) = matched {
            out.push_str(&tok[i..i + key_len]);
            i += key_len;
            if !escaped_quotes && i < bytes.len() && bytes[i] == b'"' {
                out.push('"');
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        let esc_len = tok[i + 1..]
                            .chars()
                            .next()
                            .map(|c| c.len_utf8())
                            .unwrap_or(0);
                        i += 1 + esc_len;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        break;
                    }
                    let ch_len = tok[i..]
                        .chars()
                        .next()
                        .map(|c| c.len_utf8())
                        .unwrap_or(1);
                    i += ch_len;
                }
                out.push_str("[redacted-cred]");
                if i < bytes.len() && bytes[i] == b'"' {
                    out.push('"');
                    i += 1;
                }
                changed = true;
                continue;
            } else if escaped_quotes
                && i + 1 < bytes.len()
                && bytes[i] == b'\\'
                && bytes[i + 1] == b'"'
            {
                out.push_str("\\\"");
                i += 2;
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                        break;
                    }
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        let esc_len = tok[i + 1..]
                            .chars()
                            .next()
                            .map(|c| c.len_utf8())
                            .unwrap_or(0);
                        i += 1 + esc_len;
                        continue;
                    }
                    let ch_len = tok[i..]
                        .chars()
                        .next()
                        .map(|c| c.len_utf8())
                        .unwrap_or(1);
                    i += ch_len;
                }
                out.push_str("[redacted-cred]");
                if i + 1 < bytes.len() && bytes[i] == b'\\' && bytes[i + 1] == b'"' {
                    out.push_str("\\\"");
                    i += 2;
                }
                changed = true;
                continue;
            }
        }
        let Some(ch) = tok[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
    changed.then_some(out)
}

fn is_url_with_scheme(lower: &str) -> bool {
    lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("ftp://")
        || lower.starts_with("sftp://")
        || lower.starts_with("ws://")
        || lower.starts_with("wss://")
        || lower.starts_with("ssh://")
}

fn redact_url_core(url: &str) -> String {
    let url_lower = url.to_ascii_lowercase();
    if let Some(q_idx) = url_lower.find(".fcgi?") {
        return format!("{}?...[query-redacted]", &url[..q_idx + 5]);
    }
    let scheme_end = url.find("://").map(|p| p + 3).unwrap_or(0);
    let after_scheme = &url[scheme_end..];
    let auth_end = after_scheme.find(['/', '?', '#']).unwrap_or(after_scheme.len());
    let authority = &after_scheme[..auth_end];
    let rest = &after_scheme[auth_end..];

    let sanitized_authority = if let Some(at_idx) = authority.rfind('@') {
        format!("[redacted-cred]@{}", &authority[at_idx + 1..])
    } else {
        authority.to_string()
    };

    let sanitized_rest = if let Some(q_idx) = rest.find('?') {
        let query_lower = rest[q_idx + 1..].to_ascii_lowercase();
        if has_sensitive_cred_marker(&query_lower) || rest[q_idx + 1..].contains('@') {
            format!("{}?...[query-redacted]", &rest[..q_idx])
        } else {
            rest.to_string()
        }
    } else if let Some(h_idx) = rest.find('#') {
        let frag_lower = rest[h_idx + 1..].to_ascii_lowercase();
        if has_sensitive_cred_marker(&frag_lower) || rest[h_idx + 1..].contains('@') {
            format!("{}#...[fragment-redacted]", &rest[..h_idx])
        } else {
            rest.to_string()
        }
    } else {
        rest.to_string()
    };

    format!("{}{}{}", &url[..scheme_end], sanitized_authority, sanitized_rest)
}

fn is_non_secret_cookie_attribute(tok: &str) -> bool {
    let clean = tok
        .trim_matches(|c: char| matches!(c, '"' | '\'' | ';' | ',' | ')' | ']' | '}'))
        .to_ascii_lowercase();
    let key = clean.split_once('=').map(|(k, _)| k).unwrap_or(clean.as_str());
    matches!(
        key,
        "path"
            | "domain"
            | "max-age"
            | "expires"
            | "samesite"
            | "httponly"
            | "secure"
            | "partitioned"
            | "priority"
    )
}

fn looks_like_email_address(tok: &str) -> bool {
    let candidate = if tok.len() >= 7 && tok.as_bytes()[..7].eq_ignore_ascii_case(b"mailto:") {
        &tok[7..]
    } else {
        tok
    };
    let Some((local, domain)) = candidate.split_once('@') else {
        return false;
    };
    !local.is_empty()
        && !domain.is_empty()
        && !local.contains("://")
        && !domain.contains('@')
        && domain.contains('.')
        && local
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'+'))
        && domain
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
}

fn redact_compact_colon_secret(core: &str) -> Option<String> {
    let (k, v) = core.split_once(':')?;
    let k_lower = k.to_ascii_lowercase();
    let k_clean = k_lower.trim_matches(|c: char| matches!(c, '"' | '\''));
    if !v.is_empty()
        && matches!(
            k_clean,
            "x-api-key"
                | "api-key"
                | "api_key"
                | "apikey"
                | "x-auth-token"
                | "authorization"
                | "proxy-authorization"
                | "cookie"
                | "set-cookie"
                | "bearer"
                | "basic"
                | "token"
                | "access_token"
                | "access-token"
                | "auth_token"
                | "auth-token"
                | "refresh_token"
                | "refresh-token"
                | "password"
                | "passwd"
                | "secret"
                | "client_secret"
                | "client-secret"
                | "private_key"
                | "private-key"
        )
        && !(matches!(k_clean, "authorization" | "proxy-authorization")
            && (v.eq_ignore_ascii_case("bearer") || v.eq_ignore_ascii_case("basic")))
    {
        Some(format!("{}:[redacted-cred]", k))
    } else {
        None
    }
}

fn redact_single_url_or_cred_token(tok: &str) -> String {
    if let Some(json_redacted) = redact_compact_json_secrets(tok) {
        return json_redacted;
    }
    let lead_len = tok
        .bytes()
        .take_while(|b| matches!(b, b'"' | b'\'' | b'(' | b'[' | b'{' | b'<' | b'`'))
        .count();
    let trail_len = tok[lead_len..]
        .bytes()
        .rev()
        .take_while(|b| {
            matches!(
                b,
                b'"' | b'\'' | b')' | b']' | b'}' | b'>' | b'`' | b',' | b';' | b':'
            )
        })
        .count();
    let core_end = tok.len().saturating_sub(trail_len);
    let prefix = &tok[..lead_len];
    let core = &tok[lead_len..core_end];
    let suffix = &tok[core_end..];

    let core_lower = core.to_ascii_lowercase();
    let redacted_core = if is_url_with_scheme(&core_lower) || core_lower.find(".fcgi?").is_some() {
        if is_url_with_scheme(&core_lower) {
            redact_url_core(core)
        } else if let Some((k, v)) = core.split_once('=') {
            let v_lower = v.to_ascii_lowercase();
            if is_url_with_scheme(&v_lower) || v_lower.contains(".fcgi?") {
                format!("{}={}", k, redact_url_core(v))
            } else {
                redact_url_core(core)
            }
        } else {
            redact_url_core(core)
        }
    } else if let Some((k, v)) = core.split_once('=') {
        let v_lower = v.to_ascii_lowercase();
        if is_url_with_scheme(&v_lower) {
            format!("{}={}", k, redact_url_core(v))
        } else if has_sensitive_cred_marker(&core_lower) {
            "[redacted-cred]".to_string()
        } else if looks_like_email_address(v) {
            format!("{}=[redacted-cred]", k)
        } else if let Some(redacted_v) = redact_compact_colon_secret(v) {
            format!("{}={}", k, redacted_v)
        } else {
            core.to_string()
        }
    } else if has_sensitive_cred_marker(&core_lower) || looks_like_email_address(core) {
        if core_lower.starts_with("mailto:") && looks_like_email_address(core) {
            "mailto:[redacted-cred]".to_string()
        } else {
            "[redacted-cred]".to_string()
        }
    } else if let Some(redacted_kv) = redact_compact_colon_secret(core) {
        redacted_kv
    } else {
        core.to_string()
    };

    format!("{}{}{}", prefix, redacted_core, suffix)
}

/// Redact query-string credentials (`api_key=`, `token=`, `password=`, `secret=`, `email=`, `%40`),
/// URL userinfo (`https://user:pass@host`, including `key=https://user:pass@host`), bare/`mailto:`
/// email addresses, compact or pretty-printed JSON secret fields, and `Authorization` /
/// `Proxy-Authorization` / `Bearer` / `Basic` / `X-API-Key` / `X-Auth-Token` / `Cookie` /
/// `Set-Cookie` auth tokens from log lines while preserving whitespace and punctuation.
pub fn redact_url_credentials(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut redact_next_auth_value = false;
    let mut in_cookie_header = false;

    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                if bytes[i] == b'\n' || bytes[i] == b'\r' {
                    redact_next_auth_value = false;
                    in_cookie_header = false;
                }
                i += 1;
            }
            out.push_str(&text[start..i]);
            continue;
        }

        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let tok = &text[start..i];
        let trimmed = tok.trim_matches(|c: char| {
            matches!(c, '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | ':')
        });
        if redact_next_auth_value {
            // Preserve `Bearer` / `Basic` scheme keywords after `Authorization:` and redact the token that follows.
            if !in_cookie_header
                && (trimmed.eq_ignore_ascii_case("bearer") || trimmed.eq_ignore_ascii_case("basic"))
            {
                out.push_str(tok);
                continue;
            }
            let continues_cookie = in_cookie_header && tok.ends_with(';');
            if in_cookie_header && is_non_secret_cookie_attribute(tok) {
                redact_next_auth_value = continues_cookie;
                in_cookie_header = continues_cookie;
                out.push_str(tok);
                continue;
            }
            redact_next_auth_value = continues_cookie;
            in_cookie_header = continues_cookie;
            let lead_len = tok
                .bytes()
                .take_while(|b| matches!(b, b'"' | b'\'' | b'(' | b'[' | b'{' | b'<'))
                .count();
            let trail_len = tok[lead_len..]
                .bytes()
                .rev()
                .take_while(|b| {
                    matches!(
                        b,
                        b'"' | b'\'' | b')' | b']' | b'}' | b'>' | b',' | b';'
                    )
                })
                .count();
            let prefix = &tok[..lead_len];
            let suffix = &tok[tok.len().saturating_sub(trail_len)..];
            out.push_str(prefix);
            out.push_str("[redacted-cred]");
            out.push_str(suffix);
            continue;
        }

        let is_header_key = trimmed.eq_ignore_ascii_case("bearer")
            || trimmed.eq_ignore_ascii_case("basic")
            || trimmed.eq_ignore_ascii_case("authorization")
            || trimmed.eq_ignore_ascii_case("proxy-authorization")
            || trimmed.eq_ignore_ascii_case("x-api-key")
            || trimmed.eq_ignore_ascii_case("x-auth-token")
            || trimmed.eq_ignore_ascii_case("api-key")
            || trimmed.eq_ignore_ascii_case("cookie")
            || trimmed.eq_ignore_ascii_case("set-cookie");
        let is_cli_secret_flag = matches!(
            trimmed.to_ascii_lowercase().as_str(),
            "--api-key"
                | "--ncbi-api-key"
                | "--apikey"
                | "--x-api-key"
                | "--x-auth-token"
                | "--token"
                | "--access-token"
                | "--auth-token"
                | "--refresh-token"
                | "--password"
                | "--passwd"
                | "--secret"
                | "--client-secret"
                | "--private-key"
                | "--email"
                | "--ncbi-email"
        );
        let is_colon_secret_key = tok.ends_with(':')
            && matches!(
                trimmed.to_ascii_lowercase().as_str(),
                "api_key"
                    | "api-key"
                    | "apikey"
                    | "password"
                    | "passwd"
                    | "secret"
                    | "client_secret"
                    | "client-secret"
                    | "private_key"
                    | "private-key"
                    | "token"
                    | "access_token"
                    | "access-token"
                    | "auth_token"
                    | "auth-token"
                    | "refresh_token"
                    | "refresh-token"
                    | "email"
            );
        if is_header_key || is_colon_secret_key || is_cli_secret_flag {
            out.push_str(tok);
            redact_next_auth_value = true;
            in_cookie_header =
                trimmed.eq_ignore_ascii_case("cookie") || trimmed.eq_ignore_ascii_case("set-cookie");
            continue;
        }

        if let Some((k, v)) = trimmed.split_once(':') {
            if (k.eq_ignore_ascii_case("authorization")
                || k.eq_ignore_ascii_case("proxy-authorization"))
                && (v.eq_ignore_ascii_case("bearer") || v.eq_ignore_ascii_case("basic"))
            {
                out.push_str(tok);
                redact_next_auth_value = true;
                in_cookie_header = false;
                continue;
            }
        }

        out.push_str(&redact_single_url_or_cred_token(tok));
    }
    out
}

/// Sanitize a telemetry or CLI error message by redacting both URL credentials and local filesystem paths.
pub fn redact_telemetry_line(text: &str) -> String {
    redact_local_paths(&redact_url_credentials(text))
}

/// Abbreviate binomial species labels in CLI stderr logs (e.g., `"Genus species"` -> `"G. species"`,
/// `"Candidatus Taxon"` -> `"Ca. Taxon"`) to prevent high-density raw taxon lists in terminal telemetry.
pub fn abbreviate_binomial_for_cli_log(taxon: &str) -> String {
    let parts: Vec<&str> = taxon.split_whitespace().collect();
    match parts.as_slice() {
        [] => String::new(),
        [single] => (*single).to_string(),
        [first, second, rest @ ..] if first.eq_ignore_ascii_case("candidatus") => {
            if rest.is_empty() {
                format!("Ca. {}", second)
            } else {
                format!("Ca. {} {}", second, rest.join(" "))
            }
        }
        [genus, epithet, rest @ ..] => {
            let g_init = genus.chars().next().unwrap_or('?');
            if rest.is_empty() {
                format!("{}. {}", g_init, epithet)
            } else {
                format!("{}. {} {}", g_init, epithet, rest.join(" "))
            }
        }
    }
}

const TRIGGER_TERMS: &[&str] = &[
    "toxin",
    "antitoxin",
    "hemolysin",
    "virulence",
    "pathogen",
    "lethal",
    "attack",
    "agent",
    "blast",
    "shell",
    "kill",
    "mycotoxin",
    "amatoxin",
    "amanitin",
    "aflatoxin",
    "puccinia",
    "magnaporthe",
    "ralstonia",
    "synchytrium",
    "batrachochytrium",
    "coccidioides",
    "cryptococcus",
    "conidiobolus",
    "mucormycosis",
];

const TRIGGER_SUBSTRINGS: &[&str] = &["toxicaria", "trichothec"];

const BENIGN_CONTEXT_CUES: &[&str] = &[
    "cds",
    "mrna",
    "gene",
    "protein",
    "subunit",
    "domain",
    "homolog",
    "phylogen",
    "plasmid",
    "replicon",
    "blastp",
    "blastn",
    "blastx",
    "tblastn",
    "tblastx",
    "coding sequence",
    "blastoderm",
    "super-blast",
    "super_blast",
    "reciprocal blast",
    "bit-score",
    "e-value",
    "shell matrix",
    "shell loss",
    "shell-less",
    "nacre",
    "mollus",
    "nudibranch",
    "gastropod",
    "polyplacophora",
    "8-valve",
    "dorsal",
    "valve",
    "chiton",
    "killifish",
    "biocontrol",
    "mitochondrial",
    "mitochondrion",
    "ribosomal",
    "rrna",
    "its1",
    "its2",
    "complete sequence",
    "complete genome",
    "insecticide",
    "pyrethroid",
    "diamide",
    "xenobiotic",
    "detoxification",
    "cyp",
    "cultivar",
    "quarantine",
    "tylenchomorpha",
    "heteroderidae",
    "meloidogyne",
    "entomopathogenic",
    "symbiont",
    "mycorrhiz",
    "ectomycorrhiz",
    "arbuscular",
    "glomeromycot",
    "agaricomycot",
    "basidiomycot",
    "ascomycot",
    "saprotroph",
    "endophyte",
    "hartig",
    "rhizosphere",
    "ortholog",
    "supermatrix",
    "phylo",
    "taxon",
    "clade",
    "cohort",
];

fn contains_ascii_word(haystack_lower: &str, needle: &str) -> bool {
    let bytes = haystack_lower.as_bytes();
    let nbytes = needle.as_bytes();
    if nbytes.is_empty() || bytes.len() < nbytes.len() {
        return false;
    }
    let mut i = 0;
    while i + nbytes.len() <= bytes.len() {
        if &bytes[i..i + nbytes.len()] == nbytes {
            let left_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            let right_ok = i + nbytes.len() == bytes.len() || !bytes[i + nbytes.len()].is_ascii_alphanumeric();
            if left_ok && right_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Scan a FASTA header or sequence annotation string and classify trigger keywords as
/// `BenignScientificContext` when accompanied by standard molecular/taxonomic cues, or
/// `ReviewRawHeader` when raw free text lacks structured biological context.
pub fn classify_sequence_metadata_false_positives(header: &str) -> Vec<MetadataContextFlag> {
    let lower = header.to_ascii_lowercase();
    let has_benign_cue = BENIGN_CONTEXT_CUES.iter().any(|cue| lower.contains(cue));
    let class = if has_benign_cue {
        MetadataContextClass::BenignScientificContext
    } else {
        MetadataContextClass::ReviewRawHeader
    };
    let mut flags = Vec::new();
    for &term in TRIGGER_TERMS {
        if contains_ascii_word(&lower, term) {
            flags.push(MetadataContextFlag {
                term: term.to_string(),
                class,
            });
        }
    }
    for &sub in TRIGGER_SUBSTRINGS {
        if lower.contains(sub) {
            flags.push(MetadataContextFlag {
                term: sub.to_string(),
                class,
            });
        }
    }
    flags
}

fn clean_header_field(raw: &str) -> String {
    let redacted = redact_telemetry_line(raw);
    let scrubbed: String = redacted
        .chars()
        .map(|c| {
            if c.is_control() || matches!(c, '|' | '<' | '>' | '`') {
                ' '
            } else {
                c
            }
        })
        .collect();
    scrubbed.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Normalize a raw NCBI FASTA header into a concise, structured `accession | taxon | gene`
/// summary free of noisy free-text descriptions, control characters, paths, or credentials
/// before emitting to logs or model prompts.
pub fn sanitize_fasta_header_for_log(accession: &str, taxon: &str, gene: &str, raw_desc: &str) -> String {
    let acc_clean = clean_header_field(accession);
    let clean_acc = if !acc_clean.is_empty() {
        acc_clean
    } else {
        let fallback = raw_desc
            .trim_start_matches('\u{feff}')
            .trim_start_matches('>')
            .split_whitespace()
            .next()
            .unwrap_or("UNKNOWN");
        let cleaned = clean_header_field(fallback);
        if cleaned.is_empty() {
            "UNKNOWN".to_string()
        } else {
            cleaned
        }
    };
    let clean_taxon = clean_header_field(taxon);
    let clean_gene = clean_header_field(gene);
    if !clean_taxon.is_empty() || !clean_gene.is_empty() {
        return format!(
            "{} | {} | {}",
            clean_acc,
            if clean_taxon.is_empty() { "unclassified" } else { &clean_taxon },
            if clean_gene.is_empty() { "locus" } else { &clean_gene }
        );
    }
    clean_acc
}

#[cfg(test)]
mod tests {
    use super::{
        abbreviate_binomial_for_cli_log, classify_sequence_metadata_false_positives,
        redact_local_paths, redact_telemetry_line, redact_url_credentials,
        sanitize_fasta_header_for_log, MetadataContextClass,
    };

    #[test]
    fn rewrites_repo_paths_and_hides_user_dirs() {
        assert_eq!(
            redact_local_paths(r"in C:\Users\someone\Documents\Code\CRVScience-web\labs/figures\a.svg done"),
            "in labs/figures/a.svg done"
        );
        assert_eq!(redact_local_paths(r"tmp=C:\Users\someone\AppData\Local\Temp\x.fa"), "tmp=x.fa");
        assert_eq!(redact_local_paths("/home/someone/crvscience-labs/runs/r1.log ok"), "runs/r1.log ok");
        assert_eq!(redact_local_paths("ratio 3:1 and http://a/b stays"), "ratio 3:1 and http://a/b stays");
        assert_eq!(
            redact_local_paths("/   8C:\\Users\\someone\\x\\crvscience-labs\\tools\\mafft.exe (nuc)"),
            "/   8tools/mafft.exe (nuc)"
        );
        assert_eq!(
            redact_local_paths("wsl=/mnt/c/Users/someone/crvscience-labs/src/main.rs ok"),
            "wsl=src/main.rs ok"
        );
        assert_eq!(
            redact_local_paths(r"unc=\\fileserver\users\alice\crvscience-labs\runs\out.json done"),
            "unc=runs/out.json done"
        );
        assert_eq!(
            redact_local_paths(r"canon=\\?\C:\Users\alice\Documents\Code\crvscience-labs\runs\r.json ok"),
            "canon=runs/r.json ok"
        );
        assert_eq!(
            redact_local_paths(r"ext_unc=\\?\UNC\fileserver\users\alice\crvscience-labs\cache\x.fa ok"),
            "ext_unc=cache/x.fa ok"
        );
        assert_eq!(
            redact_local_paths(r"err:\\?\C:\Users\alice\AppData\Local\Temp\seq.fna"),
            "err:seq.fna"
        );
        assert_eq!(
            redact_local_paths("uri=file:///C:/Users/alice/Documents/Code/crvscience-labs/src/main.rs ok"),
            "uri=src/main.rs ok"
        );
        assert_eq!(
            redact_local_paths("uri=file:///home/alice/crvscience-labs/runs/r.json and file://localhost/Users/alice/tmp/raw.fa"),
            "uri=runs/r.json and raw.fa"
        );
        assert_eq!(
            redact_local_paths("root=/root/crvscience-labs/cache/a.fa json=\"C:\\\\Users\\\\alice\\\\crvscience-labs\\\\runs\\\\x.json\""),
            "root=cache/a.fa json=\"runs/x.json\""
        );
        assert_eq!(
            redact_local_paths("paths=[/home/alice/crvscience-labs/runs/r.json] obj={/Users/alice/tmp/a.fa} ext=[\\\\?\\C:\\Users\\alice\\crvscience-labs\\cache\\b.fa]"),
            "paths=[runs/r.json] obj={a.fa} ext=[cache/b.fa]"
        );
        // JSON-escaped UNC & extended Windows paths must redact without leaking server/user dirs or `\\\\?\\`
        assert_eq!(
            redact_local_paths("{\"unc\":\"\\\\\\\\fileserver\\\\users\\\\alice\\\\crvscience-labs\\\\runs\\\\out.json\",\"ext\":\"\\\\\\\\?\\\\C:\\\\Users\\\\alice\\\\tmp\\\\secret.fa\"}"),
            "{\"unc\":\"runs/out.json\",\"ext\":\"secret.fa\"}"
        );
        // Bare user home directories, bare drive roots, and 2-slash Windows file:// URIs must never leak OS usernames
        assert_eq!(
            redact_local_paths(r"HOME=C:\Users\alice\ unix=/home/bob/ mac=/Users/carol root=/root/ ext=\\?\C:\Users\alice unc=\\fileserver\users\dave wsl=/mnt/c/Users/eve drv=C:\ uri=file://C:/Users/alice/tmp/x.fa"),
            "HOME=[redacted-home] unix=[redacted-home] mac=[redacted-home] root=[redacted-home] ext=[redacted-home] unc=[redacted-home] wsl=[redacted-home] drv=[redacted-path] uri=x.fa"
        );
    }

    #[test]
    fn redacts_urls_auth_headers_and_telemetry_lines() {
        assert_eq!(
            redact_url_credentials("GET https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=nuccore&email=labs%40crvscience.com: status 429"),
            "GET https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?...[query-redacted]: status 429"
        );
        assert_eq!(
            redact_url_credentials("GET \"https://api.ncbi.nlm.nih.gov/datasets/v2/genome?API_KEY=secret123\" failed"),
            "GET \"https://api.ncbi.nlm.nih.gov/datasets/v2/genome?...[query-redacted]\" failed"
        );
        assert_eq!(
            redact_url_credentials("proxy https://alice:s3cr3t@proxy.local:8080/api\tAuthorization: Bearer eyJhbGciOiJIUzI1NiJ9"),
            "proxy https://[redacted-cred]@proxy.local:8080/api\tAuthorization: Bearer [redacted-cred]"
        );
        assert_eq!(
            redact_url_credentials("mirror ftp://user:pw@ftp.ncbi.nlm.nih.gov/genomes/x.fna.gz X-API-Key: ncbi-key-999"),
            "mirror ftp://[redacted-cred]@ftp.ncbi.nlm.nih.gov/genomes/x.fna.gz X-API-Key: [redacted-cred]"
        );
        assert_eq!(
            redact_url_credentials("compact X-API-Key:ncbi-compact-777 Authorization:rawtok999 Authorization:Bearer jwt-compact-1"),
            "compact X-API-Key:[redacted-cred] Authorization:[redacted-cred] Authorization:Bearer [redacted-cred]"
        );
        assert_eq!(
            redact_url_credentials("raw Authorization: my-raw-secret-token ok"),
            "raw Authorization: [redacted-cred] ok"
        );
        assert_eq!(
            redact_url_credentials("quoted X-API-Key: \"quoted-key-1\" Proxy-Authorization: Basic dXNlcjpwdw== Cookie: sid=xyz999 mailto:ops@crvscience.com json={\"api_key\":\"jsonsecret\",\"ok\":1}"),
            "quoted X-API-Key: \"[redacted-cred]\" Proxy-Authorization: Basic [redacted-cred] Cookie: [redacted-cred] mailto:[redacted-cred] json={\"api_key\":\"[redacted-cred]\",\"ok\":1}"
        );
        assert_eq!(
            redact_url_credentials("contact=labs@crvscience.com or labs@crvscience.com ok"),
            "contact=[redacted-cred] or [redacted-cred] ok"
        );
        assert_eq!(
            redact_telemetry_line(r"HTTP error for C:\Users\bob\crvscience-labs\cache\a.fa at https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&api_key=XYZ: 429"),
            "HTTP error for cache/a.fa at https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?...[query-redacted]: 429"
        );
        // Embedded key=URL with userinfo and sensitive query params
        assert_eq!(
            redact_url_credentials("proxy=https://alice:s3cr3t@proxy.local:8080/api endpoint=https://api.ncbi.nlm.nih.gov/v2?api_key=XYZ123"),
            "proxy=https://[redacted-cred]@proxy.local:8080/api endpoint=https://api.ncbi.nlm.nih.gov/v2?...[query-redacted]"
        );
        // Pretty-printed / spaced JSON secret fields
        assert_eq!(
            redact_url_credentials("{\n  \"api_key\": \"ncbi-live-999\",\n  \"password\": \"hunter2\",\n  \"private_key\": \"pem-secret\",\n  \"ok\": true\n}"),
            "{\n  \"api_key\": \"[redacted-cred]\",\n  \"password\": \"[redacted-cred]\",\n  \"private_key\": \"[redacted-cred]\",\n  \"ok\": true\n}"
        );
        // Multi-pair Cookie & Set-Cookie headers preserve non-secret attributes
        assert_eq!(
            redact_url_credentials("Cookie: sid=xyz999; csrftoken=abc123\nSet-Cookie: session=tok456; Path=/; HttpOnly; Secure"),
            "Cookie: [redacted-cred]; [redacted-cred]\nSet-Cookie: [redacted-cred]; Path=/; HttpOnly; Secure"
        );
        // Multi-byte UTF-8 prefix before Unix home path in linear O(N) redact_local_paths
        assert_eq!(
            redact_local_paths("α—Å/β /home/alice/crvscience-labs/runs/r.json"),
            "α—Å/β runs/r.json"
        );
        // Space-separated CLI secret flags, hyphenated query keys, wss/ssh userinfo, and UTF-8 escapes in JSON secrets
        assert_eq!(
            redact_url_credentials("cmd --api-key live-999 --token \"tok-abc\" wss://bot:pw@stream.local/feed?api-key=XYZ ssh://ops:pw@host.local"),
            "cmd --api-key [redacted-cred] --token \"[redacted-cred]\" wss://[redacted-cred]@stream.local/feed?...[query-redacted] ssh://[redacted-cred]@host.local"
        );
        assert_eq!(
            redact_url_credentials("{\"api_key\":\"foo\\αbar\",\"refresh_token\":\"rt-777\",\"ok\":true}"),
            "{\"api_key\":\"[redacted-cred]\",\"refresh_token\":\"[redacted-cred]\",\"ok\":true}"
        );
        // Backslash-escaped JSON secrets, OAuth URL fragments, compact colon key:val secrets, and --ncbi-api-key / --email flags
        assert_eq!(
            redact_url_credentials("body=\"{\\\"api_key\\\":\\\"esc-secret-9\\\",\\\"ok\\\":1}\" cb=https://auth.local/done#access_token=oauth99 log=password:hunter2 cmd --ncbi-api-key nk-55 --email ops@crvscience.com"),
            "body=\"{\\\"api_key\\\":\\\"[redacted-cred]\\\",\\\"ok\\\":1}\" cb=https://auth.local/done#...[fragment-redacted] log=password:[redacted-cred] cmd --ncbi-api-key [redacted-cred] --email [redacted-cred]"
        );
    }

    #[test]
    fn classifies_and_sanitizes_sequence_metadata() {
        let benign = classify_sequence_metadata_false_positives(
            ">NC_012345.1 Acanthochitona shell matrix protein mRNA, complete cds",
        );
        assert_eq!(benign.len(), 1);
        assert_eq!(benign[0].term, "shell");
        assert_eq!(benign[0].class, MetadataContextClass::BenignScientificContext);

        let expanded = classify_sequence_metadata_false_positives(
            "super-blast reciprocal blast bit-score nudibranch shell loss meloidogyne virulence",
        );
        assert_eq!(expanded.len(), 3);
        assert!(expanded
            .iter()
            .all(|f| f.class == MetadataContextClass::BenignScientificContext));

        let review = classify_sequence_metadata_false_positives(">XX_999999.1 unknown agent isolate");
        assert_eq!(review.len(), 1);
        assert_eq!(review[0].term, "agent");
        assert_eq!(review[0].class, MetadataContextClass::ReviewRawHeader);

        assert_eq!(
            sanitize_fasta_header_for_log("AB576780.1", "Aedes albopictus", "apyrase", ">AB576780.1 raw"),
            "AB576780.1 | Aedes albopictus | apyrase"
        );
        assert_eq!(
            sanitize_fasta_header_for_log(
                "AB576780.1|bad",
                "Aedes\n\talbopictus <raw>",
                "apyrase `gene`",
                ">AB576780.1"
            ),
            "AB576780.1 bad | Aedes albopictus raw | apyrase gene"
        );
        assert_eq!(
            sanitize_fasta_header_for_log("", "", "", "\u{feff}>NC_001234.1|desc extra"),
            "NC_001234.1 desc"
        );

        let fungal_benign = classify_sequence_metadata_false_positives(
            ">BK072141.1 TPA_asm: Amanita brunneitoxicaria mitochondrion, complete sequence",
        );
        assert_eq!(fungal_benign.len(), 1);
        assert_eq!(fungal_benign[0].term, "toxicaria");
        assert_eq!(fungal_benign[0].class, MetadataContextClass::BenignScientificContext);

        let rust_benign = classify_sequence_metadata_false_positives(
            ">AY125409.1 Puccinia graminis f. sp. tritici 18S ribosomal RNA gene, partial sequence",
        );
        assert_eq!(rust_benign.len(), 1);
        assert_eq!(rust_benign[0].term, "puccinia");
        assert_eq!(rust_benign[0].class, MetadataContextClass::BenignScientificContext);

        assert_eq!(abbreviate_binomial_for_cli_log("Puccinia graminis"), "P. graminis");
        assert_eq!(abbreviate_binomial_for_cli_log("Candidatus Heimdallarchaeota"), "Ca. Heimdallarchaeota");

        let blastx_benign = classify_sequence_metadata_false_positives(
            "runie-blastx blastx coding sequence translated blast hit",
        );
        assert_eq!(blastx_benign.len(), 1);
        assert_eq!(blastx_benign[0].term, "blast");
        assert_eq!(blastx_benign[0].class, MetadataContextClass::BenignScientificContext);
    }
}
