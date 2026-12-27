use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Language {
    Rust,
    TypeScript,
    JavaScript,
    Python,
    Java,
    Sql,
    Protobuf,
    Yaml,
    Dotenv,
    Properties,
}

/// One-based line and one-based byte column within the source file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Position {
    pub line: u32,
    pub column: u32,
}

/// Half-open byte range `[start_byte, end_byte)` plus 1-based line/byte-column positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceRange {
    pub start_byte: usize,
    pub end_byte: usize,
    pub start: Position,
    pub end: Position,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceLocation {
    pub repo: String,
    pub path: String,
    pub range: SourceRange,
}

/// `Precise` is reserved for facts supplied by a compiler/AST/LSP integration.
/// Textual extraction in this crate always emits `Heuristic`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    Precise,
    Heuristic,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FactMeta {
    pub location: SourceLocation,
    pub language: Language,
    pub framework: String,
    pub confidence: f32,
    pub precision: Precision,
    pub evidence: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HttpDirection {
    Client,
    Server,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HttpRouteFact {
    pub meta: FactMeta,
    pub direction: HttpDirection,
    /// Uppercase HTTP method, or `*` when the method is dynamic or unknown.
    pub method: String,
    /// Canonical route path: framework parameter syntax becomes `{}` per parameter segment.
    pub path: String,
    pub raw_path: String,
    pub host: Option<String>,
    pub base_url: Option<String>,
    pub handler: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RpcDirection {
    Client,
    Server,
    Definition,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RpcProtocol {
    Grpc,
    Protobuf,
    Trpc,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RpcFact {
    pub meta: FactMeta,
    pub direction: RpcDirection,
    pub protocol: RpcProtocol,
    pub service: String,
    pub method: Option<String>,
    pub package: Option<String>,
    pub request_type: Option<String>,
    pub response_type: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiDirection {
    Provider,
    Consumer,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiFact {
    pub meta: FactMeta,
    pub direction: DiDirection,
    pub key: String,
    pub implementation: Option<String>,
    pub qualifier: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfigDirection {
    Producer,
    Consumer,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConfigFact {
    pub meta: FactMeta,
    pub direction: ConfigDirection,
    /// Canonical lowercase key as written (for example `database.url` or `database_url`).
    pub key: String,
    /// Explicit environment variable spelling when known (for example `DATABASE_URL`).
    pub env_key: Option<String>,
    pub value: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SqlDirection {
    Reader,
    Writer,
    Migration,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SqlOperation {
    Select,
    Insert,
    Update,
    Delete,
    CreateTable,
    AlterTable,
    DropTable,
    Truncate,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SqlFact {
    pub meta: FactMeta,
    pub direction: SqlDirection,
    pub operation: SqlOperation,
    /// Lowercase, unquoted table name, optionally schema-qualified.
    pub table: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ServiceFact {
    HttpRoute(HttpRouteFact),
    Rpc(RpcFact),
    #[serde(rename = "dependency_injection")]
    DependencyInjection(DiFact),
    Config(ConfigFact),
    Sql(SqlFact),
}

impl ServiceFact {
    pub fn meta(&self) -> &FactMeta {
        match self {
            Self::HttpRoute(f) => &f.meta,
            Self::Rpc(f) => &f.meta,
            Self::DependencyInjection(f) => &f.meta,
            Self::Config(f) => &f.meta,
            Self::Sql(f) => &f.meta,
        }
    }

    pub(crate) fn meta_mut(&mut self) -> &mut FactMeta {
        match self {
            Self::HttpRoute(f) => &mut f.meta,
            Self::Rpc(f) => &mut f.meta,
            Self::DependencyInjection(f) => &mut f.meta,
            Self::Config(f) => &mut f.meta,
            Self::Sql(f) => &mut f.meta,
        }
    }

    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::HttpRoute(_) => "http_route",
            Self::Rpc(_) => "rpc",
            Self::DependencyInjection(_) => "dependency_injection",
            Self::Config(_) => "config",
            Self::Sql(_) => "sql",
        }
    }

    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    /// Deterministic 64-bit FNV-1a identifier over location, span, and semantic identity.
    pub fn stable_id(&self) -> String {
        let identity = match self {
            Self::HttpRoute(f) => format!(
                "http|{:?}|{}|{}|{}",
                f.direction,
                f.method,
                f.path,
                f.host.as_deref().unwrap_or("")
            ),
            Self::Rpc(f) => format!(
                "rpc|{:?}|{}|{}",
                f.direction,
                f.service,
                f.method.as_deref().unwrap_or("")
            ),
            Self::DependencyInjection(f) => format!(
                "di|{:?}|{}|{}|{}",
                f.direction,
                f.key,
                f.implementation.as_deref().unwrap_or(""),
                f.qualifier.as_deref().unwrap_or("")
            ),
            Self::Config(f) => format!(
                "config|{:?}|{}|{}",
                f.direction,
                f.key,
                f.env_key.as_deref().unwrap_or("")
            ),
            Self::Sql(f) => {
                format!("sql|{:?}|{:?}|{}", f.direction, f.operation, f.table)
            }
        };
        let loc = &self.meta().location;
        let input = format!(
            "{}|{}|{}|{}|{}",
            loc.repo, loc.path, loc.range.start_byte, loc.range.end_byte, identity
        );
        let mut hash: u64 = 0xcbf29ce484222325;
        for byte in input.as_bytes() {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
        format!("sg_{hash:016x}")
    }

    pub(crate) fn sort_key(&self) -> (usize, usize, String, String) {
        let range = &self.meta().location.range;
        (
            range.start_byte,
            range.end_byte,
            self.kind_name().to_string(),
            self.identity_for_dedup(),
        )
    }

    pub(crate) fn identity_for_dedup(&self) -> String {
        match self {
            Self::HttpRoute(f) => {
                format!(
                    "{:?}|{}|{}|{:?}|{:?}|{:?}",
                    f.direction, f.method, f.path, f.host, f.handler, f.base_url
                )
            }
            Self::Rpc(f) => format!(
                "{:?}|{}|{:?}|{:?}",
                f.direction, f.service, f.method, f.request_type
            ),
            Self::DependencyInjection(f) => format!(
                "{:?}|{}|{:?}|{:?}",
                f.direction, f.key, f.implementation, f.qualifier
            ),
            Self::Config(f) => {
                format!("{:?}|{}|{:?}|{:?}", f.direction, f.key, f.env_key, f.value)
            }
            Self::Sql(f) => format!("{:?}|{:?}|{}", f.direction, f.operation, f.table),
        }
    }
}
