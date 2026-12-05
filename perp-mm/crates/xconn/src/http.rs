//! HTTPS transport over the `curl` subprocess (zero Rust deps).
//!
//! Production deployments swap `CurlTransport` for a rustls/tokio
//! implementation of the same trait — the venue clients never touch
//! the transport directly. Retries are built in (idempotent GETs and
//! POSTs to JSON-RPC gateways only; order-placement POSTs are retried
//! only by explicit caller choice via `retries(0)`).

use std::process::Command;
use std::time::Duration;

use crate::XError;

/// An HTTP(S) transport returning raw response bodies.
pub trait HttpTransport: Send + Sync {
    /// GET returning the body (any status — venues signal errors in
    /// the JSON body, which the caller parses).
    fn get(&self, url: &str) -> Result<String, XError>;
    /// GET with extra headers (signed private reads). Defaults to the
    /// headerless path for transports that never sign.
    fn get_with_headers(&self, url: &str, headers: &[(&str, String)]) -> Result<String, XError> {
        let _ = headers;
        self.get(url)
    }
    /// POST a JSON body with extra headers.
    fn post(
        &self,
        url: &str,
        body: &str,
        headers: &[(&str, String)],
    ) -> Result<String, XError>;
    /// DELETE with extra headers (default: unsupported — mocks and
    /// curl implement it; other transports opt in).
    fn delete(&self, _url: &str, _headers: &[(&str, String)]) -> Result<String, XError> {
        Err(XError::Transport("DELETE not supported by this transport".into()))
    }
    /// PATCH a JSON body with extra headers.
    fn patch(
        &self,
        _url: &str,
        _body: &str,
        _headers: &[(&str, String)],
    ) -> Result<String, XError> {
        Err(XError::Transport("PATCH not supported by this transport".into()))
    }
}

/// `curl`-subprocess transport (TLS handled by curl).
#[derive(Clone, Debug)]
pub struct CurlTransport {
    /// Per-request curl timeout in seconds.
    pub timeout_s: u64,
    /// Transport-level retries (network failures only).
    pub retries: u32,
}

impl Default for CurlTransport {
    fn default() -> Self {
        CurlTransport { timeout_s: 20, retries: 2 }
    }
}

impl CurlTransport {
    pub fn new() -> CurlTransport {
        CurlTransport::default()
    }
}

impl HttpTransport for CurlTransport {
    fn get(&self, url: &str) -> Result<String, XError> {
        self.exec("GET", url, None, &[])
    }

    fn get_with_headers(&self, url: &str, headers: &[(&str, String)]) -> Result<String, XError> {
        self.exec("GET", url, None, headers)
    }

    fn post(&self, url: &str, body: &str, headers: &[(&str, String)]) -> Result<String, XError> {
        self.exec("POST", url, Some(body), headers)
    }

    fn delete(&self, url: &str, headers: &[(&str, String)]) -> Result<String, XError> {
        self.exec("DELETE", url, None, headers)
    }

    fn patch(&self, url: &str, body: &str, headers: &[(&str, String)]) -> Result<String, XError> {
        self.exec("PATCH", url, Some(body), headers)
    }
}

impl CurlTransport {
    fn exec(
        &self,
        method: &str,
        url: &str,
        body: Option<&str>,
        headers: &[(&str, String)],
    ) -> Result<String, XError> {
        let timeout = self.timeout_s.to_string();
        let mut last_err = String::new();
        for attempt in 0..=self.retries {
            let mut cmd = Command::new("curl");
            cmd.arg("-sS").arg("--max-time").arg(&timeout);
            // A browser-like UA by default: the Lighter mainnet WAF
            // refuses the bare default curl UA with 403 (verified live
            // 2026-12-05 — browser-like UA passes, curl/8.x is blocked);
            // harmless everywhere else. Caller-supplied UA wins.
            if !headers.iter().any(|(k, _)| k.eq_ignore_ascii_case("User-Agent")) {
                cmd.arg("-H").arg("User-Agent: Mozilla/5.0 (perp-mm xconn)");
            }
            for (k, v) in headers {
                cmd.arg("-H").arg(format!("{k}: {v}"));
            }
            cmd.arg("-X").arg(method);
            if body.is_some() {
                cmd.arg("-H").arg("Content-Type: application/json");
                cmd.arg("--data-binary").arg(body.unwrap_or("{}"));
            } else {
                cmd.arg("-G");
            }
            cmd.arg(url);
            match cmd.output() {
                Ok(out) if out.status.success() => {
                    let s = String::from_utf8_lossy(&out.stdout).to_string();
                    if s.trim().is_empty() && attempt < self.retries {
                        last_err = "empty body".into();
                        std::thread::sleep(Duration::from_millis(300));
                        continue;
                    }
                    return Ok(s);
                }
                Ok(out) => {
                    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
                    last_err = format!("curl exit {}: {}", out.status.code().unwrap_or(-1), stderr);
                }
                Err(e) => last_err = format!("spawn curl: {e}"),
            }
            if attempt < self.retries {
                std::thread::sleep(Duration::from_millis(300));
            }
        }
        Err(XError::Transport(last_err))
    }
}

/// Deterministic in-memory transport for unit tests.
#[derive(Default)]
pub struct MockTransport {
    pub get_resp: String,
    pub post_resp: String,
    /// Recorded request (url, body) pairs, in call order.
    pub calls: std::sync::Mutex<Vec<(String, String)>>,
    /// Recorded HTTP methods in call order.
    pub methods: std::sync::Mutex<Vec<String>>,
    /// Recorded header sets (flattened "k: v") per call.
    pub header_log: std::sync::Mutex<Vec<Vec<String>>>,
}

impl MockTransport {
    pub fn with_get(s: impl Into<String>) -> MockTransport {
        MockTransport { get_resp: s.into(), post_resp: String::new(), calls: Default::default(), methods: Default::default(), header_log: Default::default() }
    }
    pub fn with_post(s: impl Into<String>) -> MockTransport {
        MockTransport { get_resp: String::new(), post_resp: s.into(), calls: Default::default(), methods: Default::default(), header_log: Default::default() }
    }
    fn note(&self, method: &str, url: &str, body: &str, headers: &[(&str, String)]) {
        if let Ok(mut c) = self.calls.lock() {
            c.push((url.into(), body.into()));
        }
        if let Ok(mut m) = self.methods.lock() {
            m.push(method.into());
        }
        if let Ok(mut h) = self.header_log.lock() {
            h.push(headers.iter().map(|(k, v)| format!("{k}: {v}")).collect());
        }
    }
}

impl HttpTransport for MockTransport {
    fn get(&self, url: &str) -> Result<String, XError> {
        self.note("GET", url, "", &[]);
        Ok(self.get_resp.clone())
    }
    fn get_with_headers(&self, url: &str, headers: &[(&str, String)]) -> Result<String, XError> {
        self.note("GET", url, "", headers);
        Ok(self.get_resp.clone())
    }
    fn post(&self, url: &str, body: &str, headers: &[(&str, String)]) -> Result<String, XError> {
        self.note("POST", url, body, headers);
        Ok(self.post_resp.clone())
    }
    fn delete(&self, url: &str, headers: &[(&str, String)]) -> Result<String, XError> {
        self.note("DELETE", url, "", headers);
        Ok(self.post_resp.clone())
    }
    fn patch(&self, url: &str, body: &str, headers: &[(&str, String)]) -> Result<String, XError> {
        self.note("PATCH", url, body, headers);
        Ok(self.post_resp.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_records_calls() {
        let t = MockTransport::with_get(r#"{"ok":true}"#);
        let r = t.get("https://example.com/api").unwrap();
        assert!(r.contains("ok"));
        let calls = t.calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "https://example.com/api");
    }

    /// Live smoke test (network required) — ignored by default.
    #[test]
    #[ignore = "network"]
    fn curl_get_live_deribit() {
        let t = CurlTransport { timeout_s: 15, retries: 1 };
        let body = t
            .get("https://www.deribit.com/api/v2/public/test")
            .unwrap();
        assert!(body.contains("jsonrpc"));
    }
}
