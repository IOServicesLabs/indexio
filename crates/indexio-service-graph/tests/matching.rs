use indexio_service_graph::{
    config_env_key, join_route_paths, normalize_config_key, normalize_route_path,
    normalize_table_name, route_paths_compatible, FactMeta, HttpDirection, HttpRouteFact, Language,
    MatchStatus, Position, Precision, ServiceFact, ServiceGraph, SourceInput, SourceLocation,
    SourceRange,
};

#[test]
fn normalization_helpers_are_cross_framework() {
    assert_eq!(
        normalize_route_path("/users/{id}/posts/<int:post_id>/"),
        "/users/{}/posts/{}"
    );
    assert_eq!(
        normalize_route_path("https://API.Example.com:443/v1/users/:id?x=1"),
        "/v1/users/{}"
    );
    assert_eq!(normalize_route_path("/files/${fileId}"), "/files/{}");
    assert!(route_paths_compatible("/users/{id}", "/users/42"));
    assert!(!route_paths_compatible("/users/{id}", "/orders/42"));
    assert_eq!(join_route_paths("/api/", "/users/:id"), "/api/users/{}");
    assert_eq!(normalize_config_key("Database.URL"), "database.url");
    assert_eq!(config_env_key("database.url"), "DATABASE_URL");
    assert_eq!(normalize_table_name("\"Public\".\"Users\""), "public.users");
}

fn graph_from_files(files: &[(&str, &str)]) -> ServiceGraph {
    let inputs: Vec<SourceInput<'_>> = files
        .iter()
        .map(|(path, content)| SourceInput { path, content })
        .collect();
    ServiceGraph::from_sources("repo", inputs)
}

fn only_client_match(
    graph: &ServiceGraph,
    predicate: impl Fn(&ServiceFact) -> bool,
) -> indexio_service_graph::MatchResult {
    let results: Vec<_> = graph
        .match_all()
        .into_iter()
        .filter(|m| graph.fact(m.source_index).is_some_and(&predicate))
        .collect();
    assert_eq!(
        results.len(),
        1,
        "expected one matching source, got {results:?}"
    );
    results.into_iter().next().unwrap().result
}

#[test]
fn connects_cross_language_http_clients_and_servers() {
    let graph = graph_from_files(&[
        (
            "server.rs",
            r#"
            use axum::{routing::get, Router};
            fn app() -> Router { Router::new().route("/users/{id}", get(show)) }
        "#,
        ),
        (
            "client.py",
            "import requests\nrequests.get('https://api.example.com/users/42')\n",
        ),
    ]);
    let result = only_client_match(
        &graph,
        |f| matches!(f, ServiceFact::HttpRoute(h) if h.direction == HttpDirection::Client),
    );
    assert_eq!(result.status, MatchStatus::Unique);
    assert_eq!(result.candidates.len(), 1);
    let target = graph.fact(result.candidates[0].fact_index).unwrap();
    assert!(
        matches!(target, ServiceFact::HttpRoute(h) if h.meta.framework == "axum" && h.method == "GET")
    );

    // Method mismatches and missing hosts/paths do not link.
    assert_eq!(
        graph.find_http_servers("POST", "/users/42", None).status,
        MatchStatus::Unmatched
    );
    assert_eq!(
        graph.find_http_servers("GET", "/orders/42", None).status,
        MatchStatus::Unmatched
    );
    // Routes declared without a host bind host-agnostically, so they still match hosted clients.
    assert_eq!(
        graph
            .find_http_servers("GET", "/users/42", Some("other.example.com"))
            .status,
        MatchStatus::Unique
    );
}

#[test]
fn http_ambiguity_and_literal_specificity() {
    let ambiguous_graph = graph_from_files(&[
        (
            "a.rs",
            "fn x() { Router::new().route(\"/users/{id}\", get(a)); }",
        ),
        (
            "b.rs",
            "fn x() { Router::new().route(\"/users/{name}\", get(b)); }",
        ),
        ("client.ts", "fetch('/users/42');"),
    ]);
    let result = only_client_match(
        &ambiguous_graph,
        |f| matches!(f, ServiceFact::HttpRoute(h) if h.direction == HttpDirection::Client),
    );
    assert_eq!(result.status, MatchStatus::Ambiguous);
    assert_eq!(result.candidates.len(), 2);

    let specific_graph = graph_from_files(&[
        ("a.ts", "app.get('/users/:id', byId);"),
        ("b.py", "@app.get('/users/me')\ndef me(): pass\n"),
        ("c.py", "import requests\nrequests.get('/users/me')\n"),
    ]);
    let specific = only_client_match(
        &specific_graph,
        |f| matches!(f, ServiceFact::HttpRoute(h) if h.direction == HttpDirection::Client),
    );
    assert_eq!(specific.status, MatchStatus::Unique);
    let target = specific_graph
        .fact(specific.candidates[0].fact_index)
        .unwrap();
    assert!(matches!(target, ServiceFact::HttpRoute(h) if h.raw_path == "/users/me"));
}

#[test]
fn config_producers_and_consumers_link_with_ambiguity() {
    let unique = graph_from_files(&[
        (".env", "DATABASE_URL=postgres://db/prod\n"),
        (
            "client.py",
            "import os\nurl = os.environ.get('DATABASE_URL')\n",
        ),
        ("application.yml", "app:\n  feature:\n    enabled: true\n"),
        (
            "Consumer.java",
            "class C { @Value(\"${app.feature.enabled}\") String enabled; }",
        ),
    ]);
    let all = unique.match_all();
    let env_matches: Vec<_> = all
        .iter()
        .filter(|m| m.relation == "config_consumer_to_producer")
        .collect();
    assert_eq!(env_matches.len(), 2);
    assert!(env_matches
        .iter()
        .all(|m| m.result.status == MatchStatus::Unique));

    let ambiguous = graph_from_files(&[
        (".env.dev", "API_KEY=one\n"),
        ("prod.env", "API_KEY=two\n"),
        ("client.ts", "const k = process.env.API_KEY;\n"),
    ]);
    let result = ambiguous.find_config_producers("API_KEY", Some("API_KEY"));
    assert_eq!(result.status, MatchStatus::Ambiguous);
    assert_eq!(result.candidates.len(), 2);
}

#[test]
fn di_and_sql_matching_returns_ties_and_no_guesses() {
    let di_graph = graph_from_files(&[
        (
            "providers.java",
            r#"
            class Config {
                @Bean Repo repoA() { return null; }
                @Bean Repo repoB() { return null; }
            }
        "#,
        ),
        (
            "consumer.ts",
            "class C { constructor(@Inject(Repo) r: Repo) {} }",
        ),
    ]);
    let di_result = di_graph.find_di_providers("Repo", None);
    assert_eq!(di_result.status, MatchStatus::Ambiguous);
    assert_eq!(di_result.candidates.len(), 2);
    assert_eq!(
        di_graph.find_di_providers("MissingToken", None).status,
        MatchStatus::Unmatched
    );

    let sql_unique = graph_from_files(&[
        (
            "write.rs",
            r#"fn f() { sqlx::query("INSERT INTO public.events (id) VALUES ($1)"); }"#,
        ),
        ("read.py", "db.execute('SELECT id FROM public.events')\n"),
        (
            "other.rs",
            r#"fn g() { sqlx::query("UPDATE other_table SET x = 1"); }"#,
        ),
    ]);
    let sql_matches: Vec<_> = sql_unique
        .match_all()
        .into_iter()
        .filter(|m| m.relation == "sql_reader_to_writer")
        .collect();
    assert_eq!(
        sql_matches.len(),
        1,
        "graph facts: {:#?}",
        sql_unique.facts()
    );
    assert_eq!(sql_matches[0].result.status, MatchStatus::Unique);

    let sql_ambiguous = graph_from_files(&[
        (
            "w1.rs",
            r#"fn f() { sqlx::query("INSERT INTO events (id) VALUES (1)"); }"#,
        ),
        (
            "w2.java",
            r#"class W { void x() { jdbc.update("INSERT INTO events (id) VALUES (2)"); } }"#,
        ),
        ("r.py", "db.execute('SELECT * FROM events')\n"),
    ]);
    let result = sql_ambiguous.find_sql_writers("events");
    assert_eq!(result.status, MatchStatus::Ambiguous);
    assert_eq!(result.candidates.len(), 2);

    // Different explicit schemas never collapse merely by sharing a table suffix.
    let schema_graph = graph_from_files(&[(
        "w.rs",
        r#"fn f() { sqlx::query("INSERT INTO sales.orders (id) VALUES (1)"); }"#,
    )]);
    assert_eq!(
        schema_graph.find_sql_writers("billing.orders").status,
        MatchStatus::Unmatched
    );
}

#[test]
fn rpc_matching_prefers_method_and_server_over_definition() {
    let proto = "package shop.v1; service Orders { rpc GetOrder(GetReq) returns (Order); rpc Cancel(CancelReq) returns (Empty); }";
    let server_py =
        "def serve(server):\n    shop_pb2_grpc.add_OrdersServicer_to_server(impl, server)\n";
    let client_py =
        "import shop_pb2_grpc\nstub = shop_pb2_grpc.OrdersStub(channel)\nstub.GetOrder(req)\n";
    let graph = graph_from_files(&[
        ("orders.proto", proto),
        ("server.py", server_py),
        ("client.py", client_py),
    ]);
    let client_matches: Vec<_> = graph
        .match_all()
        .into_iter()
        .filter(|m| {
            m.relation == "rpc_client_to_service"
                && graph
                    .fact(m.source_index)
                    .is_some_and(|f| matches!(f, ServiceFact::Rpc(r) if r.method.is_some()))
        })
        .collect();
    assert_eq!(client_matches.len(), 1);
    assert_eq!(client_matches[0].result.status, MatchStatus::Unique);
    let target = graph
        .fact(client_matches[0].result.candidates[0].fact_index)
        .unwrap();
    assert!(
        matches!(target, ServiceFact::Rpc(r) if r.direction == indexio_service_graph::RpcDirection::Server)
    );

    let full_path_graph = graph_from_files(&[
        ("orders.proto", proto),
        (
            "generic.rs",
            "async fn f(c: C) { c.call(\"/shop.v1.Orders/GetOrder\", body).await; }",
        ),
    ]);
    let result = full_path_graph.find_rpc_servers("shop.v1.Orders", Some("GetOrder"));
    assert_eq!(result.status, MatchStatus::Unique);
    assert!(
        matches!(full_path_graph.fact(result.candidates[0].fact_index), Some(ServiceFact::Rpc(r)) if r.direction == indexio_service_graph::RpcDirection::Definition)
    );

    // Two method-specific servers of the same RPC are ambiguous, never first-wins.
    let two_servers = graph_from_files(&[
        ("a.py", "pb2.add_OrdersServicer_to_server(a, s1)\n"),
        ("b.py", "pb2.add_OrdersServicer_to_server(b, s2)\n"),
    ]);
    assert_eq!(
        two_servers.find_rpc_servers("Orders", None).status,
        MatchStatus::Ambiguous
    );
}

#[test]
fn caller_supplied_precise_facts_are_supported() {
    let precise = ServiceFact::HttpRoute(HttpRouteFact {
        meta: FactMeta {
            location: SourceLocation {
                repo: "repo".into(),
                path: "src/resolved.rs".into(),
                range: SourceRange {
                    start_byte: 0,
                    end_byte: 4,
                    start: Position { line: 1, column: 1 },
                    end: Position { line: 1, column: 5 },
                },
            },
            language: Language::Rust,
            framework: "ast-resolver".into(),
            confidence: 1.0,
            precision: Precision::Precise,
            evidence: "route".into(),
        },
        direction: HttpDirection::Server,
        method: "GET".into(),
        path: "/precise".into(),
        raw_path: "/precise".into(),
        host: None,
        base_url: None,
        handler: Some("resolved".into()),
    });
    let graph = ServiceGraph::new(vec![precise]);
    let result = graph.find_http_servers("GET", "/precise", None);
    assert_eq!(result.status, MatchStatus::Unique);
    assert_eq!(graph.match_all().len(), 0);
}
