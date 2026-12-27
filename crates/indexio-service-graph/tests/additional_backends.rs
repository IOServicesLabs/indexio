use indexio_service_graph::{extract_file, HttpDirection, RpcDirection, ServiceFact, SqlDirection};

#[test]
fn tonic_ts_grpc_and_sql_and_axios_request() {
    let tonic = r#"
        use tonic::transport::Server;
        fn server() {
            let svc = GreeterServer::new(MyGreeter);
        }
        async fn client() {
            let mut client = GreeterClient::connect("https://localhost:50051").await.unwrap();
            let _ = client.say_hello(request).await;
        }
    "#;
    let tonic_facts = extract_file("acme", "src/grpc.rs", tonic);
    assert!(tonic_facts.iter().any(|f| matches!(f, ServiceFact::Rpc(r) if r.direction == RpcDirection::Server && r.service == "Greeter" && r.meta.framework == "tonic")));
    assert!(tonic_facts.iter().any(|f| matches!(f, ServiceFact::Rpc(r) if r.direction == RpcDirection::Client && r.service == "Greeter" && r.method.as_deref() == Some("SayHello"))));

    let ts = r#"
        import { Client } from '@grpc/grpc-js';
        const client = new OrdersClient('localhost:50051', creds);
        client.getOrder({ id: 1 }, callback);
        pool.query('SELECT id FROM orders WHERE id = $1', [1]);
        pool.query('UPDATE orders SET status = $1 WHERE id = $2', ['ok', 1]);
        axios.request({ url: '/config/reload', method: 'PUT' });
    "#;
    let ts_facts = extract_file("acme", "src/rpc-client.ts", ts);
    assert!(ts_facts.iter().any(|f| matches!(f, ServiceFact::Rpc(r) if r.direction == RpcDirection::Client && r.service == "Orders" && r.method.as_deref() == Some("GetOrder"))));
    assert!(ts_facts.iter().any(|f| matches!(f, ServiceFact::Sql(s) if s.direction == SqlDirection::Reader && s.table == "orders")));
    assert!(ts_facts.iter().any(|f| matches!(f, ServiceFact::Sql(s) if s.direction == SqlDirection::Writer && s.table == "orders")));
    assert!(ts_facts.iter().any(|f| matches!(f, ServiceFact::HttpRoute(h) if h.direction == HttpDirection::Client && h.method == "PUT" && h.path == "/config/reload")));

    let py_rpc = r#"
import helloworld_pb2_grpc
stub = helloworld_pb2_grpc.GreeterStub(channel)
reply = stub.SayHello(req)
"#;
    let py_facts = extract_file("acme", "client.py", py_rpc);
    assert!(py_facts.iter().any(|f| matches!(f, ServiceFact::Rpc(r) if r.direction == RpcDirection::Client && r.service == "Greeter" && r.method.as_deref() == Some("SayHello"))));
}
