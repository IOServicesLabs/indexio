use indexio_service_graph::{
    extract_file, extract_sources, ConfigDirection, DiDirection, HttpDirection, HttpRouteFact,
    Precision, ServiceFact, SourceInput, SqlDirection, SqlOperation,
};

fn http_facts(source: &str, path: &str) -> Vec<HttpRouteFact> {
    extract_file("acme", path, source)
        .into_iter()
        .filter_map(|f| match f {
            ServiceFact::HttpRoute(h) => Some(h),
            _ => None,
        })
        .collect()
}

#[test]
fn rust_axum_actix_rocket_clients_config_and_sql() {
    let axum = r#"
        use axum::{routing::{get, post}, Router};
        fn app<'a>(state: &'a str) -> Router {
            // .route("/comment-fake", get(fake))
            Router::new()
                .route("/users/{id}", get(get_user).post(create_user))
                .nest("/admin", Router::new().route("/jobs", delete(purge)))
        }
        async fn clients() {
            let _ = reqwest::get("https://api.example.com/users/42").await;
            let client = reqwest::Client::new();
            let _ = client.post("https://api.example.com/users").send().await;
        }
        fn config() { let _ = std::env::var("DATABASE_URL"); }
        async fn db() {
            sqlx::query("INSERT INTO public.users (name) VALUES ($1)").await;
        }
    "#;
    let http = http_facts(axum, "src/server.rs");
    assert!(http.iter().any(|h| {
        h.direction == HttpDirection::Server
            && h.method == "GET"
            && h.path == "/users/{}"
            && h.meta.framework == "axum"
            && h.handler.as_deref() == Some("get_user")
    }));
    assert!(http.iter().any(|h| {
        h.direction == HttpDirection::Server && h.method == "POST" && h.path == "/users/{}"
    }));
    assert!(http.iter().any(|h| {
        h.direction == HttpDirection::Server && h.method == "DELETE" && h.path == "/admin/jobs"
    }));
    assert!(http.iter().any(|h| {
        h.direction == HttpDirection::Client
            && h.method == "GET"
            && h.host.as_deref() == Some("api.example.com")
            && h.path == "/users/42"
    }));
    assert!(http.iter().any(|h| {
        h.direction == HttpDirection::Client && h.method == "POST" && h.path == "/users"
    }));
    assert!(!http.iter().any(|h| h.path.contains("comment-fake")));

    let facts = extract_file("acme", "src/server.rs", axum);
    assert!(facts.iter().any(|f| matches!(f,
        ServiceFact::Config(c) if c.direction == ConfigDirection::Consumer && c.env_key.as_deref() == Some("DATABASE_URL"))));
    assert!(facts.iter().any(|f| matches!(f,
        ServiceFact::Sql(s) if s.direction == SqlDirection::Writer && s.table == "public.users" && s.operation == SqlOperation::Insert)));

    let actix = r#"
        use actix_web::{get, web, App};
        #[get("/items/{id}")]
        async fn item() {}
        fn app() -> App { App::new().service(web::resource("/legacy").route(web::put().to(update_item))) }
    "#;
    let actix_http = http_facts(actix, "src/actix.rs");
    assert!(actix_http
        .iter()
        .any(|h| h.meta.framework == "actix-web" && h.method == "GET" && h.path == "/items/{}"));
    assert!(actix_http
        .iter()
        .any(|h| h.meta.framework == "actix-web" && h.method == "PUT" && h.path == "/legacy"));

    let rocket = r#"
        #[macro_use] extern crate rocket;
        #[post("/items/<id>")]
        fn update() {}
    "#;
    let rocket_http = http_facts(rocket, "src/rocket.rs");
    assert_eq!(rocket_http.len(), 1);
    assert_eq!(rocket_http[0].meta.framework, "rocket");
    assert_eq!(rocket_http[0].method, "POST");
    assert_eq!(rocket_http[0].path, "/items/{}");
}

#[test]
fn typescript_express_nest_fetch_axios_di_and_config() {
    let express = r#"
        import express from 'express';
        const app = express();
        const router = express.Router();
        app.get('/api/users/:id', showUser);
        app.post('/api/users', createUser);
        router.route('/health').get(health);
        // app.get('/comment-route', nope)
        fetch('/api/users/42');
        fetch('/api/users', { method: 'POST' });
        const api = axios.create({ baseURL: 'https://api.example.com/v1' });
        api.get('/orders/9');
        axios.post('/api/login', {});
        const url = '/dynamic'; fetch(url);
        process.env.DATABASE_URL;
        config.get('cache.ttl');
        new Map().get('NOT_A_ROUTE');
    "#;
    let facts = extract_file("acme", "web/client.ts", express);
    let http: Vec<&HttpRouteFact> = facts
        .iter()
        .filter_map(|f| match f {
            ServiceFact::HttpRoute(h) => Some(h),
            _ => None,
        })
        .collect();
    assert!(http
        .iter()
        .any(|h| h.meta.framework == "express" && h.method == "GET" && h.path == "/api/users/{}"));
    assert!(http
        .iter()
        .any(|h| h.meta.framework == "express" && h.method == "POST" && h.path == "/api/users"));
    assert!(http
        .iter()
        .any(|h| h.meta.framework == "express" && h.path == "/health"));
    assert!(http
        .iter()
        .any(|h| h.meta.framework == "fetch" && h.method == "GET" && h.path == "/api/users/42"));
    assert!(http
        .iter()
        .any(|h| h.meta.framework == "fetch" && h.method == "POST" && h.path == "/api/users"));
    assert!(http.iter().any(|h| h.meta.framework == "axios"
        && h.method == "GET"
        && h.host.as_deref() == Some("api.example.com")
        && h.path == "/v1/orders/9"));
    assert!(http
        .iter()
        .any(|h| h.meta.framework == "axios" && h.method == "POST" && h.path == "/api/login"));
    assert!(!http
        .iter()
        .any(|h| h.raw_path.contains("dynamic") || h.path.contains("comment")));
    assert!(facts.iter().any(|f| matches!(f, ServiceFact::Config(c) if c.env_key.as_deref() == Some("DATABASE_URL") && c.direction == ConfigDirection::Consumer)));
    assert!(facts.iter().any(|f| matches!(f, ServiceFact::Config(c) if c.key == "cache.ttl" && c.direction == ConfigDirection::Consumer)));

    let nest = r#"
        import { Controller, Get, Post, Injectable, Module, Inject } from '@nestjs/common';
        @Controller('users')
        export class UsersController {
            constructor(@Inject(USER_REPO) private repo: UserRepo) {}
            @Get(':id') findOne() {}
            @Post() create() {}
        }
        @Injectable()
        export class UserService {}
        @Module({ providers: [{ provide: USER_REPO, useClass: SqlUserRepo }] })
        export class AppModule {}
    "#;
    let nest_facts = extract_file("acme", "src/users.controller.ts", nest);
    let nest_http: Vec<&HttpRouteFact> = nest_facts
        .iter()
        .filter_map(|f| match f {
            ServiceFact::HttpRoute(h) => Some(h),
            _ => None,
        })
        .collect();
    assert!(
        nest_http
            .iter()
            .any(|h| h.meta.framework == "nestjs" && h.method == "GET" && h.path == "/users/{}"),
        "nest routes: {nest_http:#?}"
    );
    assert!(nest_http
        .iter()
        .any(|h| h.meta.framework == "nestjs" && h.method == "POST" && h.path == "/users"));
    assert!(nest_facts.iter().any(|f| matches!(f, ServiceFact::DependencyInjection(d) if d.direction == DiDirection::Provider && d.key == "USER_REPO" && d.implementation.as_deref() == Some("SqlUserRepo"))));
    assert!(nest_facts.iter().any(|f| matches!(f, ServiceFact::DependencyInjection(d) if d.direction == DiDirection::Consumer && d.key == "USER_REPO")));
    assert!(nest_facts.iter().any(|f| matches!(f, ServiceFact::DependencyInjection(d) if d.direction == DiDirection::Provider && d.key == "UserService")));

    let js = http_facts("app.delete('/js-only', handler);", "server.js");
    assert!(js
        .iter()
        .any(|h| h.method == "DELETE" && h.path == "/js-only"));
}

#[test]
fn python_flask_fastapi_requests_di_config_and_sql() {
    let flask = r#"
from flask import Flask, Blueprint
app = Flask(__name__)
bp = Blueprint('api', __name__, url_prefix='/v1')

@app.route('/orders/<int:order_id>', methods=['GET', 'POST'])
def order(order_id):
    return {}

# @app.get('/commented')
"#;
    let flask_http = http_facts(flask, "app/views.py");
    assert!(flask_http
        .iter()
        .any(|h| h.meta.framework == "flask" && h.method == "GET" && h.path == "/orders/{}"));
    assert!(flask_http
        .iter()
        .any(|h| h.meta.framework == "flask" && h.method == "POST" && h.path == "/orders/{}"));
    assert_eq!(flask_http.len(), 2);

    let fastapi = r#"
import os, requests
from fastapi import FastAPI, Depends
app = FastAPI()

@app.get('/items/{item_id}')
def get_item(item_id: str, db=Depends(get_db)):
    return requests.get('https://api.example.com/items/1')

def get_db():
    return None

url = os.getenv('DATABASE_URL')
cursor.execute("SELECT * FROM items WHERE id = %s")
"#;
    let facts = extract_file("acme", "app/main.py", fastapi);
    assert!(facts.iter().any(|f| matches!(f, ServiceFact::HttpRoute(h) if h.meta.framework == "fastapi" && h.path == "/items/{}")));
    assert!(facts.iter().any(|f| matches!(f, ServiceFact::HttpRoute(h) if h.meta.framework == "requests" && h.direction == HttpDirection::Client)));
    assert!(facts.iter().any(|f| matches!(f, ServiceFact::DependencyInjection(d) if d.direction == DiDirection::Consumer && d.key == "get_db")));
    assert!(facts.iter().any(|f| matches!(f, ServiceFact::DependencyInjection(d) if d.direction == DiDirection::Provider && d.key == "get_db")));
    assert!(facts.iter().any(|f| matches!(f, ServiceFact::Config(c) if c.key == "database_url" && c.env_key.as_deref() == Some("DATABASE_URL"))));
    assert!(facts.iter().any(|f| matches!(f, ServiceFact::Sql(s) if s.direction == SqlDirection::Reader && s.table == "items")));
}

#[test]
fn java_spring_feign_di_config_and_rpc() {
    let java = r#"
import org.springframework.web.bind.annotation.*;
import org.springframework.stereotype.Service;
import org.springframework.beans.factory.annotation.*;

@RestController
@RequestMapping("/api")
public class UserController {
    private final UserPort users;
    public UserController(UserPort users) { this.users = users; }
    @GetMapping("/users/{id}")
    public String getUser() { return ""; }
    @PostMapping(path = "/users")
    public String create() { return ""; }
    @Value("${app.feature:off}")
    private String feature;
    public void q(org.springframework.jdbc.core.JdbcTemplate jdbc) {
        jdbc.query("SELECT * FROM public.users WHERE id = ?", new Object[0]);
    }
}

@Service
class DefaultUserService implements UserPort {}

@FeignClient(name = "billing", url = "https://billing.internal/base")
@RequestMapping("/billing")
interface BillingClient {
    @GetMapping("/invoices/{id}")
    String invoice();
}
"#;
    let facts = extract_file("acme", "src/main/java/UserController.java", java);
    assert!(facts.iter().any(|f| matches!(f, ServiceFact::HttpRoute(h) if h.direction == HttpDirection::Server && h.meta.framework == "spring" && h.method == "GET" && h.path == "/api/users/{}")));
    assert!(facts.iter().any(|f| matches!(f, ServiceFact::HttpRoute(h) if h.direction == HttpDirection::Server && h.method == "POST" && h.path == "/api/users")));
    assert!(facts.iter().any(|f| matches!(f, ServiceFact::HttpRoute(h) if h.direction == HttpDirection::Client && h.meta.framework == "spring-openfeign" && h.host.as_deref() == Some("billing.internal") && h.path.ends_with("/billing/invoices/{}"))));
    assert!(facts.iter().any(|f| matches!(f, ServiceFact::DependencyInjection(d) if d.direction == DiDirection::Consumer && d.key == "UserPort")));
    assert!(facts.iter().any(|f| matches!(f, ServiceFact::DependencyInjection(d) if d.direction == DiDirection::Provider && d.key == "UserPort" && d.implementation.as_deref() == Some("DefaultUserService"))));
    assert!(facts.iter().any(|f| matches!(f, ServiceFact::Config(c) if c.key == "app.feature" && c.direction == ConfigDirection::Consumer)));
    assert!(facts.iter().any(|f| matches!(f, ServiceFact::Sql(s) if s.direction == SqlDirection::Reader && s.table == "public.users")));

    let rpc_java = r#"
        class GreeterClientHolder {
            private GreeterGrpc.GreeterBlockingStub stub = GreeterGrpc.newBlockingStub(channel);
            void call() { stub.sayHello(request); }
        }
        class GreeterService extends GreeterGrpc.GreeterImplBase {
            @Override public void sayHello(HelloRequest req, StreamObserver<HelloReply> out) {}
        }
    "#;
    let rpc_facts = extract_file("acme", "src/GreeterRpc.java", rpc_java);
    assert!(rpc_facts.iter().any(|f| matches!(f, ServiceFact::Rpc(r) if r.direction == indexio_service_graph::RpcDirection::Client && r.service == "Greeter" && r.method.as_deref() == Some("SayHello"))));
    assert!(rpc_facts.iter().any(|f| matches!(f, ServiceFact::Rpc(r) if r.direction == indexio_service_graph::RpcDirection::Server && r.service == "Greeter" && r.method.as_deref() == Some("SayHello"))));
}

#[test]
fn sql_proto_and_config_file_formats() {
    let sql = r#"
        -- CREATE TABLE ignored_table (id int);
        CREATE TABLE users (id bigint PRIMARY KEY, name text);
        INSERT INTO public.users (id, name) VALUES (1, 'a');
        UPDATE public.users SET name = 'b' WHERE id = 1;
        SELECT u.id, o.total FROM public.users u JOIN orders o ON o.user_id = u.id;
    "#;
    let sql_facts = extract_file("acme", "db/migrations/001_init.sql", sql);
    assert!(sql_facts.iter().any(|f| matches!(f, ServiceFact::Sql(s) if s.operation == SqlOperation::CreateTable && s.direction == SqlDirection::Migration && s.table == "users")));
    assert!(!sql_facts
        .iter()
        .any(|f| matches!(f, ServiceFact::Sql(s) if s.table == "ignored_table")));
    assert!(sql_facts.iter().any(|f| matches!(f, ServiceFact::Sql(s) if s.direction == SqlDirection::Writer && s.table == "public.users")));
    assert!(sql_facts.iter().any(|f| matches!(f, ServiceFact::Sql(s) if s.direction == SqlDirection::Reader && s.table == "orders")));

    let proto = r#"
        syntax = "proto3";
        package acme.users.v1;
        // service Fake { rpc Nope (A) returns (B); }
        service UserService {
            rpc GetUser(GetUserRequest) returns (GetUserReply);
            rpc StreamUsers(stream Empty) returns (stream User);
        }
    "#;
    let proto_facts = extract_file("acme", "proto/users.proto", proto);
    assert_eq!(proto_facts.len(), 2);
    assert!(proto_facts.iter().all(|f| matches!(f, ServiceFact::Rpc(r) if r.direction == indexio_service_graph::RpcDirection::Definition && r.service == "acme.users.v1.UserService" && r.meta.precision == Precision::Heuristic)));

    let dotenv = extract_file(
        "acme",
        "config/.env.production",
        "DATABASE_URL=postgres://db/app\n# SECRET=bad\n",
    );
    assert_eq!(dotenv.len(), 1);
    assert!(
        matches!(&dotenv[0], ServiceFact::Config(c) if c.direction == ConfigDirection::Producer && c.env_key.as_deref() == Some("DATABASE_URL"))
    );

    let yaml = extract_file(
        "acme",
        "application.yml",
        "server:\n  port: 8080\n  ssl:\n    enabled: true\n# ignored: yes\nother: value\n",
    );
    assert!(yaml
        .iter()
        .any(|f| matches!(f, ServiceFact::Config(c) if c.key == "server.port")));
    assert!(yaml
        .iter()
        .any(|f| matches!(f, ServiceFact::Config(c) if c.key == "server.ssl.enabled")));
    assert!(yaml
        .iter()
        .any(|f| matches!(f, ServiceFact::Config(c) if c.key == "other")));
    assert_eq!(yaml.len(), 3);

    let props = extract_file(
        "acme",
        "application.properties",
        "spring.datasource.url=jdbc:postgresql://localhost/db\n#x=y\n",
    );
    assert_eq!(props.len(), 1);
}

#[test]
fn negatives_spans_precision_and_json_roundtrip() {
    let negative_rust = r#"
        fn lifetime_test<'a>(input: &'a str) -> &'a str { input }
        // Router::new().route("/from-comment", get(handler));
        /* reqwest::get("https://evil.example"); */
        let x = map.get("SELECT * FROM not_a_query_table");
        let y = "just a plain string";
    "#;
    assert!(extract_file("acme", "src/negative.rs", negative_rust).is_empty());

    let negative_py =
        "# requests.get('https://example.com')\n# os.getenv('SECRET')\nx = d.get('KEY')\n";
    assert!(extract_file("acme", "negative.py", negative_py).is_empty());

    let source = "const x = 1;\napp.get('/real/:id', handler);\n";
    let facts = extract_file("my-repo", "./src\\routes.ts", source);
    assert_eq!(facts.len(), 1);
    let meta = facts[0].meta();
    assert_eq!(meta.location.path, "src/routes.ts");
    assert_eq!(meta.location.range.start.line, 2);
    assert_eq!(meta.precision, Precision::Heuristic);
    assert!(meta.confidence > 0.0 && meta.confidence <= 1.0);
    assert!(meta.location.range.start_byte < meta.location.range.end_byte);
    let json = facts[0].to_json().unwrap();
    assert_eq!(ServiceFact::from_json(&json).unwrap(), facts[0]);
    assert_eq!(
        facts[0].stable_id(),
        ServiceFact::from_json(&json).unwrap().stable_id()
    );
}

#[test]
fn non_ascii_sql_context_uses_utf8_boundaries() {
    for padding in 0..8 {
        let source = format!(
            "fn query() {{\n    let note = \"{}\";\n    sqlx::query(\"SELECT id FROM users WHERE id = 1\");\n}}\n",
            format!("{}{}", "ú".repeat(200), "x".repeat(padding))
        );
        let facts = extract_file("acme", "src/unicode.rs", &source);
        assert!(facts.iter().any(|fact| matches!(
            fact,
            ServiceFact::Sql(sql) if sql.table == "users" && sql.operation == SqlOperation::Select
        )));
        for fact in facts {
            let range = fact.meta().location.range;
            assert!(source.is_char_boundary(range.start_byte));
            assert!(source.is_char_boundary(range.end_byte));
        }
    }
}

#[test]
fn batch_extraction_is_order_independent() {
    let a = SourceInput {
        path: "b.py",
        content: "import requests\nrequests.get('https://x.test/a')\n",
    };
    let b = SourceInput {
        path: "a.ts",
        content: "fetch('/a');\n",
    };
    let forward = extract_sources("repo", [a, b]);
    let reverse = extract_sources("repo", [b, a]);
    assert_eq!(forward, reverse);
    assert!(forward.iter().all(|f| f.meta().location.repo == "repo"));
}
