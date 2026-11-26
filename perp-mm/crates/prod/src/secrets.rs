//! # Secrets vault — credentials, scopes, rotation
//!
//! API keys are the crown jewels (the report's words). This module
//! enforces the security P0s in code:
//!
//! * **Trade-only scope enforcement**: every [`Credential`] declares
//!   its permission scopes; a credential with withdrawal scope FAILS
//!   [`SecretStore::load`] — the desk refuses to boot with a
//!   withdrawal-capable key on the trading path, ever. (Defense in
//!   depth: the venue-side toggle is the real control; this is the
//!   belt to that suspender.)
//! * **No secrets in logs**: [`redact`] turns any string containing a
//!   secret into `***REDACTED***` before it reaches an audit line.
//! * **Rotation discipline**: credentials carry `rotated_at`; age
//!   beyond `max_age_days` raises [`RotationStatus::Overdue`] which
//!   the ops layer turns into an alert; the pre-canary checklist
//!   blocks on it.
//! * **IP allowlist declared**: the venues requiring IP allowlisting
//!   are declared per credential so the ops dashboard shows which
//!   venue configs are incomplete (`ip_allowlisted: false` blocks
//!   live order entry for that venue).
//!
//! Providers: [`EnvProvider`] (12-factor), [`FileProvider`] (0600
//! JSON on the trading host — the vault-lite for a single-host desk),
//! [`MemoryProvider`] (tests / canary). A HashiCorp-Vault-backed
//! provider slots in behind the same trait.

use std::collections::HashMap;

/// What a credential is allowed to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    /// Public market data only.
    Read,
    /// Place/cancel orders.
    Trade,
    /// Move funds off-venue. FORBIDDEN on the trading path.
    Withdraw,
}

/// One venue credential bundle.
#[derive(Clone, Debug)]
pub struct Credential {
    pub venue: String,
    /// e.g. HMAC key / secret / passphrase set (venue-specific).
    pub fields: HashMap<String, String>,
    pub scopes: Vec<Scope>,
    /// Whether the venue-side IP allowlist includes our egress IPs.
    pub ip_allowlisted: bool,
    /// Days since rotation.
    pub age_days: u32,
}

impl Credential {
    pub fn can_trade(&self) -> bool {
        self.scopes.contains(&Scope::Trade)
    }
    pub fn can_withdraw(&self) -> bool {
        self.scopes.contains(&Scope::Withdraw)
    }
}

/// Why a credential was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum SecretError {
    /// Withdrawal scope on the trading path — refuse to boot.
    WithdrawalScope { venue: String },
    /// Trading attempted without trade scope.
    NoTradeScope { venue: String },
    /// Credential missing entirely.
    Missing { venue: String },
    /// Required field absent (venue-specific, e.g. OKX passphrase).
    MissingField { venue: String, field: &'static str },
    /// Not allowlisted and live entry attempted.
    NotIpAllowlisted { venue: String },
}

impl std::fmt::Display for SecretError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SecretError::WithdrawalScope { venue } => {
                write!(f, "{venue}: credential has WITHDRAWAL scope — refused (trade-only keys on the trading path, always)")
            }
            SecretError::NoTradeScope { venue } => write!(f, "{venue}: credential lacks trade scope"),
            SecretError::Missing { venue } => write!(f, "{venue}: no credential configured"),
            SecretError::MissingField { venue, field } => write!(f, "{venue}: credential missing field '{field}'"),
            SecretError::NotIpAllowlisted { venue } => {
                write!(f, "{venue}: egress IP not allowlisted on the venue")
            }
        }
    }
}

/// Rotation status for the ops dashboard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotationStatus {
    Fresh,
    Due,
    Overdue,
}

/// Where credentials come from.
pub trait SecretProvider {
    /// Fetch the credential for a venue (no error for absent —
    /// [`SecretStore::load`] classifies).
    fn get(&self, venue: &str) -> Option<Credential>;
    /// List venues with credentials present.
    fn venues(&self) -> Vec<String>;
}

/// Environment-variable provider: reads `PROD_CRED_<VENUE>_KEY`,
/// `..._SECRET`, `..._PASSPHRASE`, `..._SCOPES` (comma list:
/// `read,trade`), `..._IP_ALLOWLISTED` (`1`/`0`), `..._AGE_DAYS`.
pub struct EnvProvider {
    prefix: String,
}

impl EnvProvider {
    pub fn new() -> EnvProvider {
        EnvProvider { prefix: "PROD_CRED".to_string() }
    }
}

impl Default for EnvProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl SecretProvider for EnvProvider {
    fn get(&self, venue: &str) -> Option<Credential> {
        let v = venue.to_uppercase().replace('-', "_");
        let key = std::env::var(format!("{}_{}_KEY", self.prefix, v)).ok()?;
        let mut fields = HashMap::new();
        fields.insert("key".to_string(), key);
        if let Ok(s) = std::env::var(format!("{}_{}_SECRET", self.prefix, v)) {
            fields.insert("secret".to_string(), s);
        }
        if let Ok(s) = std::env::var(format!("{}_{}_PASSPHRASE", self.prefix, v)) {
            fields.insert("passphrase".to_string(), s);
        }
        let scopes = std::env::var(format!("{}_{}_SCOPES", self.prefix, v))
            .unwrap_or_else(|_| "read,trade".into())
            .split(',')
            .map(|s| match s.trim() {
                "withdraw" => Scope::Withdraw,
                "trade" => Scope::Trade,
                _ => Scope::Read,
            })
            .collect();
        let ip = std::env::var(format!("{}_{}_IP_ALLOWLISTED", self.prefix, v))
            .map(|s| s == "1")
            .unwrap_or(false);
        let age = std::env::var(format!("{}_{}_AGE_DAYS", self.prefix, v))
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        Some(Credential { venue: venue.to_string(), fields, scopes, ip_allowlisted: ip, age_days: age })
    }

    fn venues(&self) -> Vec<String> {
        Vec::new() // enumeration via env is not practical; configure explicitly
    }
}

/// File provider: a 0600 JSON file mapping venue -> credential shape.
pub struct FileProvider {
    creds: HashMap<String, Credential>,
}

impl FileProvider {
    /// Load from a JSON file on disk. The file MUST have 0600 perms —
    /// [`FileProvider::load`] refuses world/group-readable files
    /// (fail-closed, like everything else here).
    pub fn load(path: &std::path::Path) -> Result<FileProvider, String> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Ok(meta) = std::fs::metadata(path) {
                let mode = meta.permissions().mode() & 0o777;
                if mode & 0o077 != 0 {
                    return Err(format!(
                        "credential file {path:?} has mode {mode:o} — must be 0600 (owner-only)"
                    ));
                }
            }
        }
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let v = xconn::json::parse(&text).map_err(|e| e)?;
        let mut creds = HashMap::new();
        if let Some(obj) = v.as_arr() {
            for row in obj {
                let venue = row.get("venue").and_then(|x| x.as_str()).unwrap_or("").to_string();
                if venue.is_empty() {
                    continue;
                }
                let mut fields = HashMap::new();
                if let Some(f) = row.get("fields").and_then(|f| f.as_arr()) {
                    for kv in f {
                        if let (Some(k), Some(val)) =
                            (kv.idx(0).and_then(|x| x.as_str()), kv.idx(1).and_then(|x| x.as_str()))
                        {
                            fields.insert(k.to_string(), val.to_string());
                        }
                    }
                }
                let scopes = row
                    .get("scopes")
                    .and_then(|s| s.as_arr())
                    .map(|a| {
                        a.iter()
                            .map(|s| match s.as_str().unwrap_or("read") {
                                "withdraw" => Scope::Withdraw,
                                "trade" => Scope::Trade,
                                _ => Scope::Read,
                            })
                            .collect()
                    })
                    .unwrap_or_else(|| vec![Scope::Read, Scope::Trade]);
                creds.insert(
                    venue.clone(),
                    Credential {
                        venue,
                        fields,
                        scopes,
                        ip_allowlisted: row.get("ip_allowlisted").and_then(|x| x.as_bool()).unwrap_or(false),
                        age_days: row.get("age_days").and_then(|x| x.as_f64()).unwrap_or(0.0) as u32,
                    },
                );
            }
        }
        Ok(FileProvider { creds })
    }
}

impl SecretProvider for FileProvider {
    fn get(&self, venue: &str) -> Option<Credential> {
        self.creds.get(venue).cloned()
    }
    fn venues(&self) -> Vec<String> {
        self.creds.keys().cloned().collect()
    }
}

/// In-memory provider (tests, canary harness).
#[derive(Default)]
pub struct MemoryProvider {
    pub creds: HashMap<String, Credential>,
}

impl SecretProvider for MemoryProvider {
    fn get(&self, venue: &str) -> Option<Credential> {
        self.creds.get(venue).cloned()
    }
    fn venues(&self) -> Vec<String> {
        self.creds.keys().cloned().collect()
    }
}

/// The store: validation layer over any provider.
pub struct SecretStore {
    provider: Box<dyn SecretProvider>,
    /// Loaded (validated) credentials.
    loaded: HashMap<String, Credential>,
    /// Max credential age before rotation is overdue.
    pub max_age_days: u32,
    /// Required fields per venue (venue -> field names).
    required_fields: HashMap<String, Vec<&'static str>>,
}

impl SecretStore {
    pub fn new(provider: Box<dyn SecretProvider>, max_age_days: u32) -> SecretStore {
        let mut required_fields = HashMap::new();
        required_fields.insert("okx".to_string(), vec!["key", "secret", "passphrase"]);
        required_fields.insert("gate".to_string(), vec!["key", "secret"]);
        SecretStore { provider, loaded: HashMap::new(), max_age_days, required_fields }
    }

    /// Load + validate every credential the provider knows. Any
    /// withdrawal-scoped credential is a hard error (fail-closed at
    /// boot). Returns the list of validated venues.
    pub fn load(&mut self) -> Result<Vec<String>, SecretError> {
        for venue in self.provider.venues() {
            let cred = self.provider.get(&venue).unwrap();
            if cred.can_withdraw() {
                return Err(SecretError::WithdrawalScope { venue });
            }
            if let Some(fields) = self.required_fields.get(&venue) {
                for f in fields {
                    if !cred.fields.contains_key(*f) {
                        return Err(SecretError::MissingField { venue: venue.clone(), field: f });
                    }
                }
            }
            self.loaded.insert(venue.clone(), cred);
        }
        Ok(self.loaded.keys().cloned().collect())
    }

    /// Load + validate one venue's credential for live order entry.
    pub fn load_venue(&mut self, venue: &str) -> Result<Credential, SecretError> {
        let Some(cred) = self.provider.get(venue) else {
            return Err(SecretError::Missing { venue: venue.to_string() });
        };
        if cred.can_withdraw() {
            return Err(SecretError::WithdrawalScope { venue: venue.to_string() });
        }
        if !cred.can_trade() {
            return Err(SecretError::NoTradeScope { venue: venue.to_string() });
        }
        if let Some(fields) = self.required_fields.get(venue) {
            for f in fields {
                if !cred.fields.contains_key(*f) {
                    return Err(SecretError::MissingField { venue: venue.to_string(), field: f });
                }
            }
        }
        self.loaded.insert(venue.to_string(), cred.clone());
        Ok(cred)
    }

    /// The credential needed to SIGN a request (trade path). Enforces
    /// trade scope + IP allowlist at use time.
    pub fn trading_credential(&self, venue: &str) -> Result<&Credential, SecretError> {
        match self.loaded.get(venue) {
            Some(c) if c.can_withdraw() => Err(SecretError::WithdrawalScope { venue: venue.into() }),
            Some(c) if !c.can_trade() => Err(SecretError::NoTradeScope { venue: venue.into() }),
            Some(c) if !c.ip_allowlisted => Err(SecretError::NotIpAllowlisted { venue: venue.into() }),
            Some(c) => Ok(c),
            None => Err(SecretError::Missing { venue: venue.into() }),
        }
    }

    /// Rotation status per venue.
    pub fn rotation_status(&self, venue: &str) -> Option<RotationStatus> {
        self.loaded.get(venue).map(|c| {
            if c.age_days >= self.max_age_days {
                RotationStatus::Overdue
            } else if c.age_days >= self.max_age_days * 3 / 4 {
                RotationStatus::Due
            } else {
                RotationStatus::Fresh
            }
        })
    }

    /// Secret values for redaction (key + secret + passphrase).
    pub fn secret_values(&self) -> Vec<String> {
        let mut out = Vec::new();
        for c in self.loaded.values() {
            for k in ["key", "secret", "passphrase"] {
                if let Some(v) = c.fields.get(k) {
                    if v.len() >= 8 {
                        out.push(v.clone());
                    }
                }
            }
        }
        out
    }
}

/// Redact any known secret appearing in a string before it is
/// journaled or logged.
pub fn redact(text: &str, secrets: &[String]) -> String {
    let mut out = text.to_string();
    for s in secrets {
        if !s.is_empty() && out.contains(s.as_str()) {
            out = out.replace(s.as_str(), "***REDACTED***");
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trade_cred(venue: &str) -> Credential {
        let mut fields = HashMap::new();
        fields.insert("key".into(), format!("{venue}-key-0123456789abcdef"));
        fields.insert("secret".into(), format!("{venue}-secret-0123456789abcdef"));
        Credential {
            venue: venue.into(),
            fields,
            scopes: vec![Scope::Read, Scope::Trade],
            ip_allowlisted: true,
            age_days: 10,
        }
    }

    #[test]
    fn withdrawal_scope_refuses_to_boot() {
        let mut provider = MemoryProvider::default();
        let mut cred = trade_cred("gate");
        cred.scopes.push(Scope::Withdraw);
        provider.creds.insert("gate".into(), cred);
        let mut store = SecretStore::new(Box::new(provider), 90);
        let err = store.load().unwrap_err();
        assert_eq!(err, SecretError::WithdrawalScope { venue: "gate".into() });
    }

    #[test]
    fn trade_scope_passes_and_use_time_checks_allowlist() {
        let mut provider = MemoryProvider::default();
        provider.creds.insert("gate".into(), trade_cred("gate"));
        let mut store = SecretStore::new(Box::new(provider), 90);
        let venues = store.load().unwrap();
        assert_eq!(venues, vec!["gate".to_string()]);
        // allowlisted credential is fine on the trade path
        assert!(store.trading_credential("gate").is_ok());
    }

    #[test]
    fn missing_ip_allowlist_blocks_trading_use() {
        let mut provider = MemoryProvider::default();
        let mut cred = trade_cred("okx");
        cred.ip_allowlisted = false;
        cred.fields.insert("passphrase".into(), "pp-0123456789".into());
        provider.creds.insert("okx".into(), cred);
        let mut store = SecretStore::new(Box::new(provider), 90);
        store.load().unwrap();
        assert_eq!(
            store.trading_credential("okx").unwrap_err(),
            SecretError::NotIpAllowlisted { venue: "okx".into() }
        );
    }

    #[test]
    fn okx_requires_passphrase() {
        let mut provider = MemoryProvider::default();
        provider.creds.insert("okx".into(), trade_cred("okx")); // no passphrase
        let mut store = SecretStore::new(Box::new(provider), 90);
        assert_eq!(
            store.load().unwrap_err(),
            SecretError::MissingField { venue: "okx".into(), field: "passphrase" }
        );
    }

    #[test]
    fn rotation_status_escalates_with_age() {
        let mut provider = MemoryProvider::default();
        let mut cred = trade_cred("gate");
        cred.age_days = 80;
        provider.creds.insert("gate".into(), cred.clone());
        let mut store = SecretStore::new(Box::new(provider), 90);
        store.load().unwrap();
        assert_eq!(store.rotation_status("gate"), Some(RotationStatus::Due));
        store.loaded.get_mut("gate").unwrap().age_days = 95;
        assert_eq!(store.rotation_status("gate"), Some(RotationStatus::Overdue));
        store.loaded.get_mut("gate").unwrap().age_days = 5;
        assert_eq!(store.rotation_status("gate"), Some(RotationStatus::Fresh));
    }

    #[test]
    fn redact_strips_secret_values() {
        let secrets = vec!["supersecretvalue123".to_string()];
        let line = "signed with supersecretvalue123 for venue gate";
        assert_eq!(redact(line, &secrets), "signed with ***REDACTED*** for venue gate");
    }

    #[test]
    fn file_provider_enforces_0600() {
        let dir = std::env::temp_dir().join(format!("prod-secrets-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("creds.json");
        std::fs::write(&path, "[]").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&path).unwrap().permissions();
            perms.set_mode(0o644);
            std::fs::set_permissions(&path, perms).unwrap();
            assert!(FileProvider::load(&path).is_err()); // world-readable: refuse
            let mut perms2 = std::fs::metadata(&path).unwrap().permissions();
            perms2.set_mode(0o600);
            std::fs::set_permissions(&path, perms2).unwrap();
            assert!(FileProvider::load(&path).is_ok());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn file_provider_parses_credentials() {
        let dir = std::env::temp_dir().join(format!("prod-secrets2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("creds.json");
        std::fs::write(
            &path,
            r#"[{"venue":"gate","fields":[["key","gate-key-abcdefgh"],["secret","gate-sec-abcdefgh"]],
                "scopes":["read","trade"],"ip_allowlisted":true,"age_days":12}]"#,
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&path).unwrap().permissions();
            perms.set_mode(0o600);
            std::fs::set_permissions(&path, perms).unwrap();
        }
        let provider = FileProvider::load(&path).unwrap();
        let cred = provider.get("gate").unwrap();
        assert!(cred.can_trade());
        assert!(!cred.can_withdraw());
        assert!(cred.ip_allowlisted);
        assert_eq!(cred.age_days, 12);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
