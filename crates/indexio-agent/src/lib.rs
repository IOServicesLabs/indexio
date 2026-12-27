#![forbid(unsafe_code)]

//! Agent-facing context economy and affected-test selection over an [`indexio_query::Engine`].
//!
//! Every read goes through the supplied `Engine` (its live `ShardSet` view and
//! public query methods), so ACL filters, worktree overlays, shadowed files,
//! and tombstones apply identically to every result and witness.

pub mod affected;
pub mod context;
mod packages;
mod util;

pub use affected::{
    affected_tests, affected_tests_with_content, AffectedRoot, AffectedTest, AffectedTestsOptions,
    AffectedTestsReport, AffectedTestsRequest, BuildTargetOwnership, ChangeCoverage, CoverageInfo,
    CoverageMode, TargetAmbiguity, TestMatchKind, TestWitness, TraversalStats, WitnessHop,
};
pub use context::{
    context_for_symbol, ContextImport, ContextOptions, ContextProvenance, ContextSource,
    ContextStatus, ContextTruncation, ModuleTarget, RelatedSymbol, SymbolContext, WitnessSite,
};
pub use indexio_query::GraphSelector;
pub use util::{estimate_tokens, is_test_path};

/// Resolve Cargo/npm/Python build-target ownership and a target-level test command
/// for a repo-relative file path, using only the supplied `Engine`'s live view.
pub fn build_target_for_path(
    engine: &indexio_query::Engine,
    repo: &str,
    path: &str,
) -> (Option<BuildTargetOwnership>, String) {
    let repos = std::collections::BTreeSet::from([repo.to_string()]);
    let index = packages::PackageIndex::build(engine, &repos);
    index.ownership_for(repo, path, None)
}
