use serde::{Deserialize, Serialize};

use indexio_index::{DocWriteOptions, ShardWriter};
use indexio_types::{CompilerDoc, DocMeta, ExtractedArtifact};

/// Storage adapter isolating final persistence from import planning.
///
/// Uses real `indexio_types` types and compact `indexio_types::CompilerDoc`
/// (`node_keys`/`ref_keys` aligned with `artifact.graph`). Borrowed `compiler`
/// maps directly onto `ShardWriter::add_doc_with_extensions`'s
/// `Option<&CompilerDoc>` parameter without cloning at the trait boundary.
pub trait CompilerDocWriter {
    type Error;

    fn add_doc_with_compiler(
        &mut self,
        meta: &DocMeta,
        content: &[u8],
        artifact: &ExtractedArtifact,
        has_graph: bool,
        compiler: Option<&CompilerDoc>,
    ) -> Result<u32, Self::Error>;
}

/// Adapter implementing `CompilerDocWriter` for the landed
/// `indexio_index::ShardWriter` via `add_doc_with_extensions` (compressed
/// compiler slot) or `add_doc_with_options` (`DocWriteOptions` when raw
/// compiler slots are requested). Always passes `service_json: None`.
pub struct ShardWriterAdapter<'a> {
    writer: &'a mut ShardWriter,
    compress_compiler: bool,
}

impl<'a> ShardWriterAdapter<'a> {
    pub fn new(writer: &'a mut ShardWriter) -> Self {
        Self {
            writer,
            compress_compiler: true,
        }
    }

    pub fn with_compress_compiler(mut self, compress: bool) -> Self {
        self.compress_compiler = compress;
        self
    }
}

impl CompilerDocWriter for ShardWriterAdapter<'_> {
    type Error = std::io::Error;

    fn add_doc_with_compiler(
        &mut self,
        meta: &DocMeta,
        content: &[u8],
        artifact: &ExtractedArtifact,
        has_graph: bool,
        compiler: Option<&CompilerDoc>,
    ) -> Result<u32, Self::Error> {
        if self.compress_compiler {
            self.writer
                .add_doc_with_extensions(meta, content, artifact, has_graph, compiler, None)
        } else {
            let options = DocWriteOptions {
                has_graph: Some(has_graph),
                compiler: compiler.cloned(),
                service_json: None,
                compress_compiler: false,
                compress_service: true,
            };
            self.writer
                .add_doc_with_options(meta, content, artifact, &options)
        }
    }
}

/// Adapts a closure into a `CompilerDocWriter`.
pub struct FnCompilerDocWriter<F>(pub F);

impl<F, E> CompilerDocWriter for FnCompilerDocWriter<F>
where
    F: for<'a, 'b, 'c, 'd> FnMut(
        &'a DocMeta,
        &'b [u8],
        &'c ExtractedArtifact,
        bool,
        Option<&'d CompilerDoc>,
    ) -> Result<u32, E>,
{
    type Error = E;

    fn add_doc_with_compiler(
        &mut self,
        meta: &DocMeta,
        content: &[u8],
        artifact: &ExtractedArtifact,
        has_graph: bool,
        compiler: Option<&CompilerDoc>,
    ) -> Result<u32, Self::Error> {
        (self.0)(meta, content, artifact, has_graph, compiler)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriteReport {
    pub handles: Vec<u32>,
    pub documents_written: usize,
    pub compiler_docs_written: usize,
}

/// Error from `ImportPlan::write_to` retaining handles already written before
/// the failure so callers can decide retry/rollback behavior.
#[derive(Debug)]
pub struct WriteFailure<E> {
    pub error: E,
    pub partial_report: WriteReport,
}

impl<E: std::fmt::Display> std::fmt::Display for WriteFailure<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "compiler shard write failed after {} docs: {}",
            self.partial_report.documents_written, self.error
        )
    }
}

impl<E: std::error::Error + 'static> std::error::Error for WriteFailure<E> {}
