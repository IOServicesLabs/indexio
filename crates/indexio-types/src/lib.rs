//! indexio-types: shared types and the posting-list byte codec.
//! This crate is the contract layer between the other crates.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

pub mod codec;
pub mod graph;
pub mod threads;

pub use graph::{
    compute_stable_id, graph_ids, graph_qnames, norm_qname, CompilerDoc, FileGraph, GraphImport, GraphNode,
    GraphRef, RefKind, IMPORT_FLAG_DEFAULT,
    IMPORT_FLAG_NAMESPACE, IMPORT_FLAG_REEXPORT, IMPORT_FLAG_SIDE_EFFECT, IMPORT_FLAG_TYPE_ONLY,
    IMPORT_FLAG_WILDCARD, NODE_FLAG_ASYNC, NODE_FLAG_EXPORTED, NODE_FLAG_GENERIC,
    NODE_FLAG_IMPL_BLOCK, NODE_FLAG_STATIC, NODE_FLAG_TEST, NODE_FLAG_TRAIT_IMPL,
    REF_FLAG_CONSTRUCTOR, REF_FLAG_JSX, REF_FLAG_MACRO, REF_FLAG_METHOD, REF_FLAG_SELF,
};

/// Global content key: first 16 bytes of blake3(content).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct BlobId(pub [u8; 16]);

impl BlobId {
    pub fn from_content(content: &[u8]) -> Self {
        let h = blake3::hash(content);
        let mut id = [0u8; 16];
        id.copy_from_slice(&h.as_bytes()[..16]);
        BlobId(id)
    }
    pub fn hex(&self) -> String {
        self.0.iter().map(|b| format!("{:02x}", b)).collect()
    }
}

impl std::fmt::Debug for BlobId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BlobId({})", &self.hex()[..8])
    }
}

impl std::fmt::Display for BlobId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.hex())
    }
}

/// Language identifier (stored as u16 in the doc table).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
#[repr(u16)]
#[derive(Default)]
pub enum Lang {
    #[default]
    Unknown = 0,
    Rust = 1,
    Python = 2,
    Go = 3,
    TsJs = 4,
    Java = 5,
    Cpp = 6,
    /// Any other text a session may search — docs, configs, scripts,
    /// SQL, markup, code in languages without a grammar here.
    /// Lexical index + window chunks; no symbols, calls or outline.
    Text = 7,
}

impl Lang {
    pub fn from_u16(v: u16) -> Lang {
        match v {
            1 => Lang::Rust,
            2 => Lang::Python,
            3 => Lang::Go,
            4 => Lang::TsJs,
            5 => Lang::Java,
            6 => Lang::Cpp,
            7 => Lang::Text,
            _ => Lang::Unknown,
        }
    }
    pub fn as_u16(self) -> u16 {
        self as u16
    }
    pub fn name(self) -> &'static str {
        match self {
            Lang::Unknown => "unknown",
            Lang::Rust => "rust",
            Lang::Python => "python",
            Lang::Go => "go",
            Lang::TsJs => "typescript",
            Lang::Java => "java",
            Lang::Cpp => "c++",
            Lang::Text => "text",
        }
    }
    pub fn from_name(s: &str) -> Lang {
        match s.to_ascii_lowercase().as_str() {
            "rust" | "rs" => Lang::Rust,
            "python" | "py" => Lang::Python,
            "go" | "golang" => Lang::Go,
            "typescript" | "ts" | "javascript" | "js" | "tsx" | "jsx" => Lang::TsJs,
            "java" => Lang::Java,
            "c" | "cpp" | "c++" | "cc" | "cxx" => Lang::Cpp,
            "text" | "txt" | "md" | "markdown" | "json" | "yaml" | "toml" | "sql" | "shell"
            | "sh" => Lang::Text,
            _ => Lang::Unknown,
        }
    }
    /// Files that carry credentials or key material and are never indexed,
    /// whatever their extension says: environment files,
    /// private keys and certificates, keystores, PGP material, Terraform
    /// state, netrc. Matched on the file name only.
    pub fn is_secret_path(path: &str) -> bool {
        let name = path.rsplit(['/', '\\']).next().unwrap_or(path);
        let lower = name.to_ascii_lowercase();
        if lower == ".env"
            || lower.starts_with(".env.")
            || lower.ends_with(".env")
            || lower == ".netrc"
            || lower == ".pgpass"
            || lower == ".npmrc"
            || lower == ".pypirc"
            || lower.starts_with("id_rsa")
            || lower.starts_with("id_dsa")
            || lower.starts_with("id_ecdsa")
            || lower.starts_with("id_ed25519")
        {
            return !lower.ends_with(".pub")
                && !lower.ends_with(".example")
                && !lower.ends_with(".sample")
                && !lower.ends_with(".template");
        }
        let ext = match lower.rfind('.') {
            Some(i) if i > 0 => &lower[i + 1..],
            _ => "",
        };
        matches!(
            ext,
            "pem"
                | "key"
                | "p12"
                | "pfx"
                | "jks"
                | "keystore"
                | "gpg"
                | "pgp"
                | "asc"
                | "der"
                | "crt"
                | "cer"
                | "kdbx"
                | "ovpn"
                | "tfstate"
        )
    }

    /// Documents a plain folder indexes by NAME only (their contents are not
    /// text): PDFs, office and e-book formats. A name-only entry makes them
    /// findable through `list_files` and a search for words of the file
    /// name; `read_span` on one says the contents are not indexed. Images,
    /// media and archives stay out: they are rarely what an agent looks up.
    pub fn is_name_only(path: &str) -> bool {
        if Lang::is_secret_path(path) {
            return false;
        }
        let name = path
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(path)
            .to_ascii_lowercase();
        let ext = match name.rfind('.') {
            Some(i) if i > 0 => &name[i + 1..],
            _ => "",
        };
        matches!(
            ext,
            "pdf"
                | "doc"
                | "docx"
                | "docm"
                | "dot"
                | "dotx"
                | "xls"
                | "xlsx"
                | "xlsm"
                | "ppt"
                | "pptx"
                | "pptm"
                | "odt"
                | "ods"
                | "odp"
                | "rtf"
                | "epub"
                | "pages"
                | "numbers"
                | "vsd"
                | "vsdx"
        )
    }

    pub fn from_path(path: &str) -> Lang {
        if Lang::is_secret_path(path) {
            return Lang::Unknown;
        }
        let name = path.rsplit(['/', '\\']).next().unwrap_or(path);
        let lower = name.to_ascii_lowercase();
        // generated / lock / minified files: never worth a lookup
        if lower.ends_with(".min.js")
            || lower.ends_with(".min.css")
            || lower.ends_with(".map")
            || lower.ends_with(".lock")
            || lower.ends_with("-lock.json")
            || lower.ends_with("-lock.yaml")
            || lower == "cargo.lock"
            || lower == "package-lock.json"
            || lower == "yarn.lock"
            || lower == "pnpm-lock.yaml"
        {
            return Lang::Unknown;
        }
        let ext = match lower.rfind('.') {
            Some(i) if i > 0 => &lower[i + 1..],
            _ => "",
        };
        match ext {
            "rs" => Lang::Rust,
            "py" | "pyi" => Lang::Python,
            "go" => Lang::Go,
            "ts" | "tsx" | "js" | "jsx" | "mts" | "cts" | "mjs" | "cjs" => Lang::TsJs,
            "java" => Lang::Java,
            "c" | "h" | "cc" | "cpp" | "cxx" | "hpp" | "hh" | "c++" => Lang::Cpp,
            // docs, configs, data, scripts, markup, styles
            "md" | "markdown" | "mdx" | "rst" | "txt" | "adoc" | "org"
            | "json" | "jsonc" | "json5" | "yaml" | "yml" | "toml" | "ini" | "cfg" | "conf" | "properties"
            | "xml" | "html" | "htm" | "css" | "scss" | "sass" | "less" | "svg" | "vue" | "svelte" | "astro"
            | "sh" | "bash" | "zsh" | "fish" | "ps1" | "psm1" | "bat" | "cmd"
            | "sql" | "graphql" | "gql" | "proto" | "thrift"
            | "tf" | "hcl" | "nix" | "cmake" | "gradle" | "sbt" | "make" | "mk" | "dockerfile"
            // code without a grammar here
            | "rb" | "php" | "kt" | "kts" | "swift" | "cs" | "fs" | "scala" | "dart" | "lua" | "r" | "jl"
            | "ex" | "exs" | "erl" | "hs" | "ml" | "mli" | "clj" | "cljs" | "edn" | "zig" | "sol" | "move"
            | "m" | "mm" | "pl" | "pm" | "vb" | "groovy" | "elm" | "nim" | "d" | "v" | "vhd" | "vhdl"
            // firmware, GPU, assembly, older languages, templates, tabular data
            | "ino" | "pde" | "cu" | "cuh" | "cl" | "glsl" | "hlsl" | "wgsl" | "metal"
            | "asm" | "s" | "f" | "f90" | "f95" | "f03" | "for" | "pas" | "tcl" | "awk"
            | "el" | "lisp" | "scm" | "rkt" | "coffee" | "pug" | "hbs" | "mustache" | "jinja" | "j2" | "twig"
            | "erb" | "haml" | "liquid" | "njk" | "ejs" | "tsv" | "csv" | "log"
            // templates, patches, build and platform configs agents open by
            // name (`.env.example`, `Caddyfile`, `.gitignore`, `driver.inf`)
            | "example" | "sample" | "template" | "tmpl" | "in" | "patch" | "diff" | "inf" | "webmanifest"
            | "spec" | "pro" | "gbnf" | "vim" | "ld" | "idl" | "sdp" => Lang::Text,
            "" => match lower.as_str() {
                "dockerfile" | "containerfile" | "makefile" | "justfile" | "rakefile" | "gemfile" | "procfile"
                | "caddyfile" | "jenkinsfile" | "vagrantfile" | "brewfile" | "podfile" | "codeowners" | "gradlew"
                | "readme" | "license" | "changelog" | "authors" | "contributing" | "notice"
                | ".gitignore" | ".dockerignore" | ".gitattributes" | ".editorconfig" | ".prettierrc" | ".eslintrc"
                | ".prettierignore" | ".eslintignore" | ".babelrc" | ".nvmrc" | ".clang-format" => Lang::Text,
                _ => Lang::Unknown,
            },
            // `Dockerfile.backend`, `Caddyfile.prod` (one suffix: not `Dockerfile.bak.png`)
            _ if lower.matches('.').count() == 1 && ["dockerfile.", "containerfile.", "caddyfile."].iter().any(|p| lower.starts_with(p)) => {
                Lang::Text
            }
            _ => Lang::Unknown,
        }
    }
    /// Files with symbols, calls and an outline (a tree-sitter grammar).
    pub fn is_code(self) -> bool {
        !matches!(self, Lang::Unknown | Lang::Text)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[repr(u8)]
pub enum SymbolKind {
    Fn = 0,
    Struct = 1,
    Class = 2,
    Enum = 3,
    Trait = 4,
    Impl = 5,
    Mod = 6,
    Const = 7,
    Type = 8,
    Method = 9,
    Var = 10,
    Interface = 11,
    /// A markdown heading: the outline of a document.
    Section = 12,
}

impl SymbolKind {
    pub fn from_u8(v: u8) -> SymbolKind {
        match v {
            0 => SymbolKind::Fn,
            1 => SymbolKind::Struct,
            2 => SymbolKind::Class,
            3 => SymbolKind::Enum,
            4 => SymbolKind::Trait,
            5 => SymbolKind::Impl,
            6 => SymbolKind::Mod,
            7 => SymbolKind::Const,
            8 => SymbolKind::Type,
            9 => SymbolKind::Method,
            10 => SymbolKind::Var,
            12 => SymbolKind::Section,
            _ => SymbolKind::Interface,
        }
    }
    pub fn as_u8(self) -> u8 {
        self as u8
    }
    pub fn name(self) -> &'static str {
        match self {
            SymbolKind::Fn => "fn",
            SymbolKind::Struct => "struct",
            SymbolKind::Class => "class",
            SymbolKind::Enum => "enum",
            SymbolKind::Trait => "trait",
            SymbolKind::Impl => "impl",
            SymbolKind::Mod => "mod",
            SymbolKind::Const => "const",
            SymbolKind::Type => "type",
            SymbolKind::Method => "method",
            SymbolKind::Var => "var",
            SymbolKind::Interface => "interface",
            SymbolKind::Section => "section",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SymbolRec {
    pub name: String,
    pub kind: SymbolKind,
    pub line: u32,
    pub col: u32,
    /// Enclosing definition path (e.g. "MyStruct::new"), "" at top level.
    pub scope: String,
}

/// Best-effort, name-based call edge. `caller` is "" for top-level calls.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CallRec {
    pub callee: String,
    pub caller: String,
    pub line: u32,
}

/// The unit cached in the CAS and consumed by the index writer.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ExtractedArtifact {
    /// Sorted unique grams (3..=8 bytes). No positions: the
    /// planner works on document sets and the verifier rescans content.
    pub ngrams: Vec<Vec<u8>>,
    pub symbols: Vec<SymbolRec>,
    pub calls: Vec<CallRec>,
    pub raw_len: u32,
    pub lang: Lang,
    pub graph: FileGraph,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DocMeta {
    pub blob: BlobId,
    pub repo_id: u32,
    pub path: String,
    pub lang: Lang,
    pub raw_len: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchHit {
    pub repo: String,
    pub path: String,
    pub line: u32,
    pub col: u32,
    pub snippet: String,
    pub score: f32,
    pub lang: Lang,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EngineStats {
    pub repos: Vec<String>,
    pub doc_count: u64,
    pub total_raw_bytes: u64,
    pub shard_count: u64,
    pub cas_entries: u64,
    pub cas_bytes: u64,
    pub index_bytes: u64,
}
