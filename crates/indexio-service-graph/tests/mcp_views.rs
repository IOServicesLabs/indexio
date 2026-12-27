use indexio_service_graph::{
    ConfigDirection, FileServiceDoc, HttpDirection, MatchStatus, MatchTargetsQuery, Precision,
    QueryError, RouteLookupQuery, ServiceDocLimits, ServiceFact, ServiceGraphCache,
    ServiceLoadOptions, SqlDirection, TraceEdgeKind, TraceOptions, TraceRequest,
    TraceTruncationReason, ViewSnapshot, ViewToken, VisibleFileDoc, HARD_MAX_MCP_LIMIT,
};

fn vf(repo: &str, path: &str, content_id: &str, source: &str) -> VisibleFileDoc {
    let doc = FileServiceDoc::extract(repo, path, content_id, source, ServiceDocLimits::default())
        .unwrap();
    VisibleFileDoc {
        repo: repo.to_string(),
        path: path.to_string(),
        content_id: content_id.to_string(),
        source_len: source.len() as u64,
        service_doc: Some(doc.to_bytes().unwrap()),
    }
}

fn view_for(
    files: Vec<VisibleFileDoc>,
    options: ServiceLoadOptions,
) -> std::sync::Arc<indexio_service_graph::ServiceGraphView> {
    let mut cache = ServiceGraphCache::new("engine:test-scope", options).unwrap();
    let snap = ViewSnapshot {
        view_scope: "engine:test-scope".into(),
        token: ViewToken {
            generation: 1,
            acl_generation: 1,
        },
        files,
    };
    cache.load_snapshot(snap).unwrap()
}

fn fact_id_of(
    view: &indexio_service_graph::ServiceGraphView,
    predicate: impl Fn(&ServiceFact) -> bool,
) -> String {
    view.graph
        .facts()
        .iter()
        .find(|f| predicate(f))
        .map(ServiceFact::stable_id)
        .expect("fact")
}

#[test]
fn five_lookups_pagination_and_cursor_binding_are_bounded() {
    let files = vec![
        vf(
            "srv",
            "a.rs",
            "c1",
            r#"Router::new().route("/items/{id}", get(item)).route("/items", get(list));"#,
        ),
        vf(
            "web",
            "b.py",
            "c2",
            "import requests\nrequests.get('https://api.example.com/items/1')\n",
        ),
        vf(
            "rpc",
            "p.proto",
            "c3",
            "package demo; service Greeter { rpc Hello(Req) returns (Res); }",
        ),
        vf("cfg", ".env", "c4", "API_TOKEN=super-secret-value\n"),
        vf(
            "sql",
            "q.sql",
            "c5",
            "INSERT INTO products (id) VALUES (1); SELECT id FROM products;",
        ),
    ];
    let view = view_for(files, ServiceLoadOptions::default());

    let routes = view
        .lookup_routes(&RouteLookupQuery {
            method: Some("get".into()),
            path: Some("/items/{}".into()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(routes.items.len(), 1);
    assert_eq!(routes.items[0].content_id.as_deref(), Some("c1"));
    assert_eq!(routes.items[0].fact.meta().precision, Precision::Heuristic);

    let page1 = view
        .lookup_routes(&RouteLookupQuery {
            page: indexio_service_graph::PageRequest {
                limit: Some(1),
                cursor: None,
            },
            ..Default::default()
        })
        .unwrap();
    assert_eq!(page1.items.len(), 1);
    assert_eq!(page1.limit, 1);
    assert!(page1.has_more);
    let mut cursor = page1.next_cursor.clone();
    let mut ids = vec![page1.items[0].fact_id.clone()];
    while let Some(c) = cursor {
        let page = view
            .lookup_routes(&RouteLookupQuery {
                page: indexio_service_graph::PageRequest {
                    limit: Some(1),
                    cursor: Some(c),
                },
                ..Default::default()
            })
            .unwrap();
        for item in page.items {
            ids.push(item.fact_id);
        }
        cursor = page.next_cursor;
    }
    let unique: std::collections::BTreeSet<_> = ids.iter().collect();
    assert_eq!(unique.len(), ids.len());

    assert!(view
        .lookup_rpc(&indexio_service_graph::RpcLookupQuery {
            service: Some("Greeter".into()),
            ..Default::default()
        })
        .unwrap()
        .items
        .iter()
        .any(|f| matches!(f.fact, ServiceFact::Rpc(_))));
    assert_eq!(
        view.lookup_di(&indexio_service_graph::DiLookupQuery {
            key: Some("Missing".into()),
            ..Default::default()
        })
        .unwrap()
        .items
        .len(),
        0
    );
    let cfg = view
        .lookup_config(&indexio_service_graph::ConfigLookupQuery {
            env_key: Some("api_token".into()),
            direction: Some(ConfigDirection::Producer),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(cfg.items.len(), 1);
    assert!(
        matches!(&cfg.items[0].fact, ServiceFact::Config(c) if c.value.is_none()),
        "config secret values are redacted on load"
    );
    let sql = view
        .lookup_sql(&indexio_service_graph::SqlLookupQuery {
            table: Some("products".into()),
            direction: Some(SqlDirection::Writer),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(sql.items.len(), 1);

    // Cap oversized limits and bind cursors to view generation and query filters.
    let capped = view
        .lookup_routes(&RouteLookupQuery {
            page: indexio_service_graph::PageRequest {
                limit: Some(100_000),
                cursor: None,
            },
            ..Default::default()
        })
        .unwrap();
    assert!(capped.limit <= HARD_MAX_MCP_LIMIT);
    assert_eq!(
        view.lookup_routes(&RouteLookupQuery {
            page: indexio_service_graph::PageRequest {
                limit: Some(0),
                cursor: None
            },
            ..Default::default()
        }),
        Err(QueryError::InvalidLimit)
    );
    let cursor = page1.next_cursor.unwrap();
    assert_eq!(
        view.lookup_routes(&RouteLookupQuery {
            method: Some("POST".into()),
            page: indexio_service_graph::PageRequest {
                limit: Some(1),
                cursor: Some(cursor)
            },
            ..Default::default()
        }),
        Err(QueryError::InvalidCursor)
    );

    // Same files under a new generation invalidate cursors from the previous view.
    let view2 = {
        let mut cache =
            ServiceGraphCache::new("engine:test-scope", ServiceLoadOptions::default()).unwrap();
        let snap = ViewSnapshot {
            view_scope: "engine:test-scope".into(),
            token: ViewToken {
                generation: 2,
                acl_generation: 1,
            },
            files: vec![vf("srv", "a.rs", "c1", "app.get('/other', x);")],
        };
        cache.load_snapshot(snap).unwrap()
    };
    assert!(view2
        .lookup_routes(&RouteLookupQuery {
            page: indexio_service_graph::PageRequest {
                limit: Some(1),
                cursor: None
            },
            ..Default::default()
        })
        .unwrap()
        .next_cursor
        .is_none());
}

#[test]
fn cursor_from_old_generation_is_rejected_even_for_same_filter() {
    let files = vec![vf(
        "r",
        "a.py",
        "b1",
        "@app.get('/a')\ndef a(): pass\n@app.get('/b')\ndef b(): pass\n",
    )];
    let scope = "engine:cursor";
    let mut cache = ServiceGraphCache::new(scope, ServiceLoadOptions::default()).unwrap();
    let v1 = cache
        .load_snapshot(ViewSnapshot {
            view_scope: scope.into(),
            token: ViewToken {
                generation: 1,
                acl_generation: 1,
            },
            files: files.clone(),
        })
        .unwrap();
    let p1 = v1
        .lookup_routes(&RouteLookupQuery {
            page: indexio_service_graph::PageRequest {
                limit: Some(1),
                cursor: None,
            },
            ..Default::default()
        })
        .unwrap();
    let cursor = p1.next_cursor.unwrap();
    let v2 = cache
        .load_snapshot(ViewSnapshot {
            view_scope: scope.into(),
            token: ViewToken {
                generation: 2,
                acl_generation: 1,
            },
            files,
        })
        .unwrap();
    let res = v2.lookup_routes(&RouteLookupQuery {
        page: indexio_service_graph::PageRequest {
            limit: Some(1),
            cursor: Some(cursor),
        },
        ..Default::default()
    });
    assert_eq!(res.unwrap_err(), QueryError::InvalidCursor);
}

#[test]
fn match_schemas_preserve_ambiguity_and_heuristic_labels_when_bounded() {
    let files = vec![
        vf(
            "s1",
            "a.py",
            "b1",
            "@app.get('/users/{id}')\ndef a(): pass\n",
        ),
        vf(
            "s2",
            "b.py",
            "b2",
            "@app.get('/users/{name}')\ndef b(): pass\n",
        ),
        vf(
            "c",
            "c.py",
            "b3",
            "import requests\nrequests.get('/users/42')\n",
        ),
    ];
    let mut options = ServiceLoadOptions::default();
    options.query_bounds.max_match_candidates = 1;
    let view = view_for(files, options);

    let client_id = fact_id_of(
        &view,
        |f| matches!(f, ServiceFact::HttpRoute(h) if h.direction == HttpDirection::Client),
    );
    let m = view.match_fact_id(&client_id).unwrap();
    assert_eq!(m.status, MatchStatus::Ambiguous);
    assert_eq!(m.precision, Precision::Heuristic);
    assert_eq!(m.compatible_count, 2);
    assert_eq!(
        m.candidates.len(),
        1,
        "candidate output bounded without claiming unique"
    );
    assert!(m.candidates_truncated);
    assert_eq!(m.candidates[0].fact.meta().precision, Precision::Heuristic);
    assert_eq!(
        m.candidates[0]
            .content_id
            .as_deref()
            .map(|s| s.starts_with('b')),
        Some(true)
    );

    let direct = view
        .match_targets(&MatchTargetsQuery::Http {
            method: "GET".into(),
            path: "/users/42".into(),
            host: None,
        })
        .unwrap();
    assert_eq!(direct.status, MatchStatus::Ambiguous);
    assert_eq!(direct.compatible_count, 2);
    assert!(view.match_fact_id("sg_missing").is_err());
    let provider_id = fact_id_of(
        &view,
        |f| matches!(f, ServiceFact::HttpRoute(h) if h.direction == HttpDirection::Server),
    );
    let provider_match = view.match_fact_id(&provider_id).unwrap();
    assert!(!provider_match.supported_source);
    assert_eq!(provider_match.status, MatchStatus::Unmatched);
}

#[test]
fn cross_language_rpc_trace_and_strict_sql_trace_work() {
    let proto = "syntax = \"proto3\"; package demo; service Greeter { rpc SayHello(HelloReq) returns (HelloRes); }";
    let py_client = "import greeter_pb2_grpc\nstub = greeter_pb2_grpc.GreeterStub(channel)\nreply = stub.SayHello(req)\n";
    let java_server = r#"
        class GreeterService extends GreeterGrpc.GreeterImplBase {
            @Override public void sayHello(HelloReq req, StreamObserver<HelloRes> out) {}
        }
    "#;
    let rust_sql = r#"fn q() { sqlx::query("SELECT id FROM users WHERE id = 1"); }"#;
    let java_sql = r#"class W { void go() { jdbc.update("INSERT INTO users (id) VALUES (2)"); } }"#;
    let view = view_for(
        vec![
            vf("proto", "greeter.proto", "cid-proto", proto),
            vf("py", "client.py", "cid-py", py_client),
            vf("java", "Server.java", "cid-java", java_server),
            vf("rs", "q.rs", "cid-rs", rust_sql),
            vf("j", "W.java", "cid-j", java_sql),
        ],
        ServiceLoadOptions::default(),
    );

    let rpc_client = fact_id_of(
        &view,
        |f| matches!(f, ServiceFact::Rpc(r) if r.direction == indexio_service_graph::RpcDirection::Client && r.method.as_deref() == Some("SayHello")),
    );
    let trace = view
        .trace(&TraceRequest {
            fact_ids: vec![rpc_client],
            options: TraceOptions {
                max_depth: 4,
                max_nodes: 20,
                ..Default::default()
            },
        })
        .unwrap();
    assert!(trace
        .nodes
        .iter()
        .any(|n| n.fact.meta().location.repo == "py"
            || matches!(&n.fact, ServiceFact::Rpc(r) if r.meta.location.repo == "py")));
    assert!(trace
        .edges
        .iter()
        .any(|e| e.kind == TraceEdgeKind::RpcClientToService));
    assert!(trace
        .edges
        .iter()
        .any(|e| e.kind == TraceEdgeKind::RpcServerToDefinition));
    assert!(trace
        .edges
        .iter()
        .all(|e| e.precision == Precision::Heuristic));
    assert!(trace
        .nodes
        .iter()
        .all(|n| n.fact.meta().precision == Precision::Heuristic));
    assert!(trace
        .nodes
        .iter()
        .any(|n| n.fact.meta().location.repo == "java"));
    assert!(trace
        .nodes
        .iter()
        .any(|n| n.fact.meta().location.repo == "proto"));

    // Strict SQL reader -> writer link crosses Rust and Java without same-file assumptions.
    let sql_reader = fact_id_of(
        &view,
        |f| matches!(f, ServiceFact::Sql(s) if s.direction == SqlDirection::Reader),
    );
    let sql_trace = view
        .trace(&TraceRequest {
            fact_ids: vec![sql_reader],
            options: TraceOptions::default(),
        })
        .unwrap();
    assert_eq!(sql_trace.edges.len(), 1);
    assert_eq!(sql_trace.edges[0].kind, TraceEdgeKind::SqlReaderToWriter);
    assert_eq!(sql_trace.nodes.len(), 2);

    // Same-file opt-in reaches facts via explicit non-causal co-occurrence edges.
    let http_files = vec![
        vf("py", "web.py", "hc", "import requests\nrequests.get('https://api.example.com/users/42')\n"),
        vf("rs", "srv.rs", "hs", "fn app() { Router::new().route(\"/users/{id}\", get(show)); }\nfn db() { sqlx::query(\"SELECT id FROM users\"); }\n"),
    ];
    let hv = view_for(http_files, ServiceLoadOptions::default());
    let http_client = fact_id_of(
        &hv,
        |f| matches!(f, ServiceFact::HttpRoute(h) if h.direction == HttpDirection::Client),
    );
    let deep = hv
        .trace(&TraceRequest {
            fact_ids: vec![http_client],
            options: TraceOptions {
                include_same_file: true,
                max_depth: 5,
                ..Default::default()
            },
        })
        .unwrap();
    assert!(deep
        .edges
        .iter()
        .any(|e| e.kind == TraceEdgeKind::HttpClientToServer));
    assert!(deep
        .edges
        .iter()
        .any(|e| e.kind == TraceEdgeKind::SameFileCooccurrence));
    assert!(deep
        .edges
        .iter()
        .all(|e| e.precision == Precision::Heuristic));

    // Ambiguous trace branches both stay present and budgets report truncation.
    let amb_files = vec![
        vf("s1", "a.py", "x1", "@app.get('/u/{id}')\ndef a(): pass\n"),
        vf("s2", "b.py", "x2", "@app.get('/u/{name}')\ndef b(): pass\n"),
        vf("c", "c.py", "x3", "import requests\nrequests.get('/u/1')\n"),
    ];
    let av = view_for(amb_files, ServiceLoadOptions::default());
    let amb_client = fact_id_of(
        &av,
        |f| matches!(f, ServiceFact::HttpRoute(h) if h.direction == HttpDirection::Client),
    );
    let amb_trace = av
        .trace(&TraceRequest {
            fact_ids: vec![amb_client.clone()],
            options: TraceOptions::default(),
        })
        .unwrap();
    let server_edges = amb_trace
        .edges
        .iter()
        .filter(|e| e.kind == TraceEdgeKind::HttpClientToServer)
        .count();
    assert_eq!(server_edges, 2);

    let bounded = av
        .trace(&TraceRequest {
            fact_ids: vec![amb_client],
            options: TraceOptions {
                max_depth: 1,
                max_nodes: 2,
                max_edges: 2,
                max_neighbors_per_node: 1,
                include_same_file: false,
            },
        })
        .unwrap();
    assert!(bounded.truncated);
    assert!(
        bounded
            .truncation_reasons
            .contains(&TraceTruncationReason::NeighborBudget)
            || bounded
                .truncation_reasons
                .contains(&TraceTruncationReason::NodeBudget)
    );
    assert_eq!(
        view.trace(&TraceRequest {
            fact_ids: (0..100).map(|i| format!("sg_{i:016x}")).collect(),
            options: TraceOptions::default()
        })
        .unwrap_err(),
        QueryError::TooManyTraceStarts { max: 32 }
    );
}
