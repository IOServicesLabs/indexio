use std::sync::Arc;

use indexio_service_graph::{
    deserialize_file_service_doc, serialize_file_service_doc, ClosureServiceView, FileServiceDoc,
    HttpDirection, Precision, ServiceDocError, ServiceDocLimits, ServiceFact, ServiceGraphCache,
    ServiceGraphView, ServiceLoadError, ServiceLoadOptions, ViewSnapshot, ViewToken,
    VisibleFileDoc, HARD_MAX_SERVICE_DOC_BYTES,
};

fn vf(repo: &str, path: &str, content_id: &str, source: &str) -> VisibleFileDoc {
    let doc = FileServiceDoc::extract(repo, path, content_id, source, ServiceDocLimits::default())
        .unwrap();
    let source_len = doc.source_len;
    VisibleFileDoc {
        repo: repo.to_string(),
        path: path.to_string(),
        content_id: content_id.to_string(),
        source_len,
        service_doc: Some(doc.to_bytes().unwrap()),
    }
}

fn http_count(graph: &indexio_service_graph::ServiceGraph, route: &str) -> usize {
    graph
        .facts()
        .iter()
        .filter(|f| matches!(f, ServiceFact::HttpRoute(h) if h.path == route))
        .count()
}

#[test]
fn per_file_json_is_deterministic_and_roundtrips() {
    let doc = FileServiceDoc::extract(
        "repo",
        ".env",
        "blob-abc",
        "DATABASE_URL=postgres://secret-host/db\nAPI_KEY=secret-value\n",
        ServiceDocLimits::default(),
    )
    .unwrap();
    assert!(doc
        .facts
        .iter()
        .all(|f| matches!(f, ServiceFact::Config(c) if c.value.is_none())));

    let a = serialize_file_service_doc(&doc).unwrap();
    let b = doc.to_bytes().unwrap();
    assert_eq!(a, b);
    let decoded = deserialize_file_service_doc(&a, ServiceDocLimits::default()).unwrap();
    assert_eq!(decoded, doc);
    assert_eq!(decoded.to_bytes().unwrap(), a);

    let rust =
        r#"fn x() { Router::new().route("/z", get(z)); Router::new().route("/a", get(a)); }"#;
    let d1 = FileServiceDoc::extract(
        "repo",
        "src/a.rs",
        "blob-1",
        rust,
        ServiceDocLimits::default(),
    )
    .unwrap();
    let mut reversed = d1.facts.clone();
    reversed.reverse();
    let d2 = FileServiceDoc::new(
        "repo",
        "./src/a.rs",
        "blob-1",
        rust.len() as u64,
        reversed,
        ServiceDocLimits::default(),
    )
    .unwrap();
    assert_eq!(d1.to_bytes().unwrap(), d2.to_bytes().unwrap());
    assert!(d1
        .facts
        .iter()
        .all(|f| f.meta().precision == Precision::Heuristic));
}

#[test]
fn json_corruption_checksum_unknown_fields_and_version_are_rejected() {
    let doc = FileServiceDoc::extract(
        "repo",
        "a.py",
        "blob-1",
        "@app.get('/a')\ndef a(): pass\n@app.get('/b')\ndef b(): pass\n",
        ServiceDocLimits::default(),
    )
    .unwrap();
    let valid = doc.to_bytes().unwrap();

    let mut value: serde_json::Value = serde_json::from_slice(&valid).unwrap();
    value["facts"][0]["meta"]["evidence"] = serde_json::json!("tampered");
    let tampered = serde_json::to_vec(&value).unwrap();
    assert_eq!(
        FileServiceDoc::from_bytes(&tampered),
        Err(ServiceDocError::ChecksumMismatch)
    );

    let mut trailing = valid.clone();
    trailing.extend_from_slice(b" extra");
    assert!(matches!(
        FileServiceDoc::from_bytes(&trailing),
        Err(ServiceDocError::InvalidJson(_))
    ));
    assert!(matches!(
        FileServiceDoc::from_bytes(&[0xff, 0xfe]),
        Err(ServiceDocError::InvalidJson(_))
    ));
    assert_eq!(
        FileServiceDoc::from_bytes(b""),
        Err(ServiceDocError::InvalidJson("empty input".into()))
    );

    let mut extra: serde_json::Value = serde_json::from_slice(&valid).unwrap();
    extra["unexpected"] = serde_json::json!(1);
    assert!(matches!(
        FileServiceDoc::from_bytes(&serde_json::to_vec(&extra).unwrap()),
        Err(ServiceDocError::InvalidJson(_))
    ));

    let mut version: serde_json::Value = serde_json::from_slice(&valid).unwrap();
    version["version"] = serde_json::json!(99);
    assert_eq!(
        FileServiceDoc::from_bytes(&serde_json::to_vec(&version).unwrap()),
        Err(ServiceDocError::UnsupportedVersion(99))
    );
}

#[test]
fn byte_fact_field_range_and_confidence_bounds_are_enforced() {
    let doc = FileServiceDoc::extract(
        "repo",
        "a.rs",
        "blob-bounds",
        r#"Router::new().route("/a", get(a)); Router::new().route("/b", get(b));"#,
        ServiceDocLimits::default(),
    )
    .unwrap();
    assert!(doc.facts.len() >= 2);
    let bytes = doc.to_bytes().unwrap();
    let tight_bytes = ServiceDocLimits {
        max_bytes: bytes.len() - 1,
        ..Default::default()
    };
    assert!(matches!(
        deserialize_file_service_doc(&bytes, tight_bytes),
        Err(ServiceDocError::TooManyBytes { .. })
    ));
    let one_fact = ServiceDocLimits {
        max_facts: 1,
        ..Default::default()
    };
    assert!(matches!(
        deserialize_file_service_doc(&bytes, one_fact),
        Err(ServiceDocError::TooManyFacts { .. })
    ));
    let impossible_cap = ServiceDocLimits {
        max_bytes: HARD_MAX_SERVICE_DOC_BYTES * 4,
        ..Default::default()
    };
    assert_eq!(
        impossible_cap.clamped().max_bytes,
        HARD_MAX_SERVICE_DOC_BYTES
    );

    let mut bad_range = doc.facts.clone();
    if let ServiceFact::HttpRoute(first) = &mut bad_range[0] {
        first.meta.location.range.end_byte = first.meta.location.range.end_byte.max(100_000);
    }
    assert_eq!(
        FileServiceDoc::new(
            "repo",
            "a.rs",
            "blob-bounds",
            doc.source_len,
            bad_range,
            ServiceDocLimits::default()
        ),
        Err(ServiceDocError::InvalidRange)
    );

    let mut bad_conf = doc.facts.clone();
    bad_conf[0].meta_mut_for_test(1.5);
    assert_eq!(
        FileServiceDoc::new(
            "repo",
            "a.rs",
            "blob-bounds",
            doc.source_len,
            bad_conf,
            ServiceDocLimits::default()
        ),
        Err(ServiceDocError::InvalidConfidence)
    );

    let mut wrong_repo = doc.facts.clone();
    wrong_repo[0].meta_mut_for_test_repo("other");
    assert_eq!(
        FileServiceDoc::new(
            "repo",
            "a.rs",
            "blob-bounds",
            doc.source_len,
            wrong_repo,
            ServiceDocLimits::default()
        ),
        Err(ServiceDocError::FactLocationMismatch)
    );
}

trait FactTestMut {
    fn meta_mut_for_test(&mut self, confidence: f32);
    fn meta_mut_for_test_repo(&mut self, repo: &str);
}
impl FactTestMut for ServiceFact {
    fn meta_mut_for_test(&mut self, confidence: f32) {
        match self {
            ServiceFact::HttpRoute(f) => f.meta.confidence = confidence,
            ServiceFact::Rpc(f) => f.meta.confidence = confidence,
            ServiceFact::DependencyInjection(f) => f.meta.confidence = confidence,
            ServiceFact::Config(f) => f.meta.confidence = confidence,
            ServiceFact::Sql(f) => f.meta.confidence = confidence,
        }
    }
    fn meta_mut_for_test_repo(&mut self, repo: &str) {
        match self {
            ServiceFact::HttpRoute(f) => f.meta.location.repo = repo.into(),
            ServiceFact::Rpc(f) => f.meta.location.repo = repo.into(),
            ServiceFact::DependencyInjection(f) => f.meta.location.repo = repo.into(),
            ServiceFact::Config(f) => f.meta.location.repo = repo.into(),
            ServiceFact::Sql(f) => f.meta.location.repo = repo.into(),
        }
    }
}

fn load_with(
    cache: &mut ServiceGraphCache,
    scope: &str,
    generation: u64,
    acl_generation: u64,
    files: Vec<VisibleFileDoc>,
) -> Result<Arc<ServiceGraphView>, ServiceLoadError> {
    let view = ClosureServiceView::new(
        scope,
        ViewToken {
            generation,
            acl_generation,
        },
        move || Ok(files.clone()),
    );
    cache.load_view(&view)
}

#[test]
fn cache_reuses_content_ids_and_invalidates_edit_delete_and_shadow() {
    let scope = "engine-1:principal-a";
    let mut cache = ServiceGraphCache::new(scope, ServiceLoadOptions::default()).unwrap();
    let server_old = vf(
        "app",
        "src/server.rs",
        "blob-server-1",
        r#"fn app() { Router::new().route("/users/{id}", get(show)); }"#,
    );
    let client_orders = vf(
        "web",
        "client.py",
        "blob-client-1",
        "import requests\nrequests.get('https://api.example.com/orders/7')\n",
    );

    let v1 = load_with(
        &mut cache,
        scope,
        1,
        1,
        vec![server_old.clone(), client_orders.clone()],
    )
    .unwrap();
    assert!(http_count(&v1.graph, "/users/{}") >= 1);
    assert_eq!(http_count(&v1.graph, "/orders/{}"), 0);
    let report_repeat = load_with(
        &mut cache,
        scope,
        1,
        1,
        vec![client_orders.clone(), server_old.clone()],
    )
    .unwrap();
    assert!(report_repeat.report.graph_reused);
    assert_eq!(report_repeat.report.parsed_service_docs_this_load, 0);
    assert_eq!(report_repeat.report.reused_cache_entries_this_load, 2);
    assert!(Arc::ptr_eq(&v1.graph, &report_repeat.graph));

    // Edit only the server file. The unchanged Python client is reused and now links to the new route.
    let server_new = vf(
        "app",
        "src/server.rs",
        "blob-server-2",
        r#"fn app() { Router::new().route("/orders/{id}", get(order)); }"#,
    );
    let v2 = load_with(
        &mut cache,
        scope,
        2,
        1,
        vec![server_new, client_orders.clone()],
    )
    .unwrap();
    assert_eq!(http_count(&v2.graph, "/users/{}"), 0);
    assert_eq!(http_count(&v2.graph, "/orders/{}"), 1);
    assert_eq!(v2.report.parsed_service_docs_this_load, 1);
    assert_eq!(v2.report.reused_cache_entries_this_load, 1);
    let client_match = v2
        .graph
        .match_all()
        .into_iter()
        .find(|m| matches!(v2.graph.fact(m.source_index), Some(ServiceFact::HttpRoute(h)) if h.direction == HttpDirection::Client))
        .unwrap();
    assert_eq!(
        client_match.result.status,
        indexio_service_graph::MatchStatus::Unique
    );

    // Delete removes facts without touching unrelated files.
    let unrelated = vf("other", "a.ts", "blob-other-1", "app.get('/keep', keep);");
    let v_keep = load_with(
        &mut cache,
        scope,
        3,
        1,
        vec![client_orders.clone(), unrelated.clone()],
    )
    .unwrap();
    assert_eq!(http_count(&v_keep.graph, "/orders/{}"), 0);
    assert_eq!(http_count(&v_keep.graph, "/keep"), 1);

    // Shadowing: an overlay replaces the base path with a new content ID; the base route must not survive.
    let base = vf("app", "src/app.ts", "base-blob", "app.get('/base', base);");
    let overlay = vf(
        "app",
        "src/app.ts",
        "overlay-blob",
        "app.get('/overlay', over);",
    );
    let v_base = load_with(&mut cache, scope, 4, 1, vec![base]).unwrap();
    assert_eq!(http_count(&v_base.graph, "/base"), 1);
    let v_overlay = load_with(&mut cache, scope, 5, 1, vec![overlay]).unwrap();
    assert_eq!(http_count(&v_overlay.graph, "/base"), 0);
    assert_eq!(http_count(&v_overlay.graph, "/overlay"), 1);

    // A shadow-hidden deletion appears as omission from the visible iterator.
    let v_shadow_deleted = load_with(&mut cache, scope, 6, 1, Vec::new()).unwrap();
    assert_eq!(http_count(&v_shadow_deleted.graph, "/overlay"), 0);
    assert!(v_shadow_deleted.graph.is_empty());
}

#[test]
fn acl_generation_and_scope_changes_never_leak_or_reuse_stale_graphs() {
    let scope_a = "engine-1:principal-a";
    let scope_b = "engine-1:principal-b";
    let mut cache = ServiceGraphCache::new(scope_a, ServiceLoadOptions::default()).unwrap();
    let private_doc = vf(
        "private",
        "secret.py",
        "blob-private",
        "@app.get('/secret')\ndef s(): pass\n",
    );
    let public_doc = vf(
        "public",
        "pub.py",
        "blob-public",
        "@app.get('/public')\ndef p(): pass\n",
    );

    let v1 = load_with(
        &mut cache,
        scope_a,
        10,
        1,
        vec![private_doc.clone(), public_doc.clone()],
    )
    .unwrap();
    assert_eq!(http_count(&v1.graph, "/secret"), 1);

    // ACL narrows visibility and increments acl_generation: no prior entries are reused.
    let v2 = load_with(&mut cache, scope_a, 11, 2, vec![public_doc.clone()]).unwrap();
    assert_eq!(http_count(&v2.graph, "/secret"), 0);
    assert_eq!(http_count(&v2.graph, "/public"), 1);
    assert_eq!(v2.report.reused_cache_entries_this_load, 0);
    assert!(!v2.report.graph_reused);
    assert!(!Arc::ptr_eq(&v1.graph, &v2.graph));
    assert_eq!(v2.view.acl_generation, 2);

    // Even an ACL generation bump with unchanged files forces a fresh graph/entry generation.
    let v3 = load_with(&mut cache, scope_a, 12, 3, vec![public_doc.clone()]).unwrap();
    assert!(!v3.report.graph_reused);
    assert_eq!(v3.report.reused_cache_entries_this_load, 0);

    // Cross-scope snapshot against an existing cache fails closed and leaves cache usable.
    let leaked = load_with(&mut cache, scope_b, 1, 1, vec![private_doc.clone()]);
    assert_eq!(leaked.unwrap_err(), ServiceLoadError::ScopeMismatch);
    let v3_again = load_with(&mut cache, scope_a, 12, 3, vec![public_doc.clone()]).unwrap();
    assert_eq!(http_count(&v3_again.graph, "/secret"), 0);

    // A separate principal cache never sees principal A's private facts.
    let mut cache_b = ServiceGraphCache::new(scope_b, ServiceLoadOptions::default()).unwrap();
    let vb = load_with(&mut cache_b, scope_b, 1, 1, vec![public_doc]).unwrap();
    assert_eq!(http_count(&vb.graph, "/public"), 1);
    assert_eq!(http_count(&vb.graph, "/secret"), 0);

    // Old immutable Arc handles are not mutated in place; callers holding them owned an explicit old view.
    assert_eq!(http_count(&v1.graph, "/secret"), 1);
}

#[test]
fn corrupt_stale_and_missing_docs_are_bounded_and_cached_until_bytes_change() {
    let scope = "engine:viewer";
    let mut cache = ServiceGraphCache::new(scope, ServiceLoadOptions::default()).unwrap();
    let good = vf(
        "app",
        "good.py",
        "cid-good",
        "@app.get('/good')\ndef g(): pass\n",
    );
    let mut corrupt = good.clone();
    corrupt.repo = "app".into();
    corrupt.path = "corrupt.py".into();
    corrupt.service_doc = Some(b"{\"version\":1".to_vec());

    let mut wrong_blob = vf(
        "app",
        "stale.py",
        "cid-new",
        "@app.get('/stale')\ndef s(): pass\n",
    );
    let old_doc = FileServiceDoc::extract(
        "app",
        "stale.py",
        "cid-old",
        "@app.get('/stale')\ndef s(): pass\n",
        ServiceDocLimits::default(),
    )
    .unwrap();
    wrong_blob.service_doc = Some(old_doc.to_bytes().unwrap());

    let filled_source = "@app.get('/filled')\ndef f(): pass\n";
    let missing = VisibleFileDoc {
        repo: "app".into(),
        path: "missing.py".into(),
        content_id: "cid-missing".into(),
        source_len: filled_source.len() as u64,
        service_doc: None,
    };

    let v1 = load_with(
        &mut cache,
        scope,
        1,
        1,
        vec![
            good.clone(),
            corrupt.clone(),
            wrong_blob.clone(),
            missing.clone(),
        ],
    )
    .unwrap();
    assert_eq!(v1.report.visible_files, 4);
    assert_eq!(v1.report.loaded_service_docs, 1);
    assert_eq!(v1.report.missing_service_docs, 1);
    assert_eq!(v1.report.rejected_service_docs, 2);
    assert_eq!(v1.report.rejected_service_docs, v1.issues.len());
    assert_eq!(http_count(&v1.graph, "/good"), 1);
    assert_eq!(http_count(&v1.graph, "/stale"), 0);

    // Rejected/missing statuses are cached too: second load parses zero JSON payloads.
    let v2 = load_with(
        &mut cache,
        scope,
        1,
        1,
        vec![
            good.clone(),
            corrupt.clone(),
            wrong_blob.clone(),
            missing.clone(),
        ],
    )
    .unwrap();
    assert_eq!(v2.report.parsed_service_docs_this_load, 0);
    assert_eq!(v2.report.rejected_service_docs, 2);

    // Backfilling only the missing doc (same source content ID, new opaque bytes) invalidates just that entry.
    let mut missing_fixed = missing.clone();
    missing_fixed.service_doc = Some(
        FileServiceDoc::extract(
            "app",
            "missing.py",
            "cid-missing",
            filled_source,
            ServiceDocLimits::default(),
        )
        .unwrap()
        .to_bytes()
        .unwrap(),
    );
    let v3 = load_with(
        &mut cache,
        scope,
        2,
        1,
        vec![good, corrupt, wrong_blob, missing_fixed],
    )
    .unwrap();
    assert_eq!(v3.report.parsed_service_docs_this_load, 1);
    assert_eq!(http_count(&v3.graph, "/filled"), 1);

    // Adapter error and duplicate paths abort the snapshot atomically.
    let dup = load_with(
        &mut cache,
        scope,
        3,
        1,
        vec![vf("app", "dup.py", "c1", ""), vf("app", "dup.py", "c2", "")],
    );
    assert_eq!(dup.unwrap_err(), ServiceLoadError::DuplicateVisiblePath);
    let bad_iter = cache.load_iter(
        ViewToken {
            generation: 4,
            acl_generation: 1,
        },
        vec![
            Ok(vf("app", "other.py", "c-other", "")),
            Err(ServiceLoadError::adapter("simulated storage read failure")),
        ],
    );
    assert!(bad_iter.is_err());
    let after = load_with(&mut cache, scope, 2, 1, vec![]);
    assert!(after.is_ok());
}

#[test]
fn shared_cache_and_trait_snapshots_work_for_generic_iterators() {
    use indexio_service_graph::SharedServiceGraphCache;
    let scope = "engine-shared:acl-user";
    let shared = SharedServiceGraphCache::new(scope, ServiceLoadOptions::default()).unwrap();
    let files = vec![Ok(vf("r", "a.py", "b1", "@app.get('/x')\ndef x(): pass\n"))];
    let snap = ViewSnapshot::from_iter_bounded(
        scope,
        ViewToken {
            generation: 1,
            acl_generation: 1,
        },
        files,
        10,
    )
    .unwrap();
    let view: Arc<ServiceGraphView> = shared.load_snapshot(snap).unwrap();
    assert_eq!(http_count(&view.graph, "/x"), 1);
    assert_eq!(shared.stats().unwrap().graph_rebuilds_total, 1);

    let snap_with_duplicate = ViewSnapshot {
        view_scope: scope.into(),
        token: ViewToken {
            generation: 2,
            acl_generation: 1,
        },
        files: Vec::new(),
    };
    let _ = ViewSnapshot {
        view_scope: "other".into(),
        ..snap_with_duplicate
    };
}

#[test]
fn aggregate_doc_byte_budget_bounds_iterators_and_cache_loads() {
    let a = vf("r", "a.py", "ba", "@app.get('/a')\ndef a(): pass\n");
    let b = vf("r", "b.py", "bb", "@app.get('/b')\ndef b(): pass\n");
    let a_len = a.service_doc.as_ref().unwrap().len();
    let b_len = b.service_doc.as_ref().unwrap().len();
    let budget = a_len + b_len - 1;

    let iter_err = ViewSnapshot::from_iter_bounded_bytes(
        "scope",
        ViewToken {
            generation: 1,
            acl_generation: 1,
        },
        vec![Ok(a.clone()), Ok(b.clone())],
        10,
        budget,
    )
    .unwrap_err();
    assert_eq!(
        iter_err,
        ServiceLoadError::TotalDocBytesExceeded { max: budget }
    );

    let options = ServiceLoadOptions {
        max_total_doc_bytes: budget,
        ..Default::default()
    };
    let mut cache = ServiceGraphCache::new("scope", options).unwrap();
    let over = cache.load_snapshot(ViewSnapshot {
        view_scope: "scope".into(),
        token: ViewToken {
            generation: 1,
            acl_generation: 1,
        },
        files: vec![a.clone(), b],
    });
    assert_eq!(
        over.unwrap_err(),
        ServiceLoadError::TotalDocBytesExceeded { max: budget }
    );

    let ok = load_with(&mut cache, "scope", 2, 1, vec![a]).unwrap();
    assert_eq!(http_count(&ok.graph, "/a"), 1);
}
