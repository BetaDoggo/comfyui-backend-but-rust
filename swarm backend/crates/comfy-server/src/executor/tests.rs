use super::*;
use crate::config::Config;
use crate::mock_engine::MockEngine;
use crate::nodes::NodeOutput;
use crate::schema::link;

fn item(id: &str, prompt: Json) -> QueueItem {
    QueueItem {
        number: 0, prompt_id: id.into(), prompt, outputs: vec!["4".into()], extra_data: Json::Null, client_id: None,
    }
}

#[test]
fn unrelated_adapter_changes_keep_loaders_hot() {
    use swarm_engine_api::ModelFolder;
    let root = std::env::temp_dir().join(format!("adapter-cache-{}", uuid::Uuid::new_v4()));
    let env = Arc::new(ServerEnv::from_config(&Config::for_tests(&root)).unwrap());
    let dir = root.join("models/loras");
    std::fs::create_dir_all(&dir).unwrap();
    let used = dir.join("used.bin");
    std::fs::write(&used, b"one").unwrap();
    let ex = Executor::new(Arc::new(NodeRegistry::default()), Arc::new(MockEngine::new(0)),
        env, Arc::new(PromptQueue::new(1)), Arc::new(Hub::default()));
    ex.execution_env().models.resolve(ModelFolder::Loras, "used.bin").unwrap();
    ex.cache.lock().unwrap().insert("loader".into(), vec![Value::Int(1)]);
    std::fs::write(dir.join("other.bin"), b"new").unwrap();
    assert_eq!(ex.execution_env().models.list(ModelFolder::Loras).len(), 2);
    assert!(ex.cache.lock().unwrap().get("loader").is_some());
    std::fs::write(used, b"replacement").unwrap();
    ex.execution_env();
    assert!(ex.cache.lock().unwrap().is_empty());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn adding_an_unrelated_vae_keeps_the_checkpoint_but_replacing_a_used_one_invalidates_it() {
    use swarm_engine_api::ModelFolder;
    let root = std::env::temp_dir().join(format!("vae-cache-{}", uuid::Uuid::new_v4()));
    let env = Arc::new(ServerEnv::from_config(&Config::for_tests(&root)).unwrap());
    let dir = root.join("models/VAE");
    std::fs::create_dir_all(&dir).unwrap();
    let used = dir.join("a.bin");
    std::fs::write(&used, b"fixture").unwrap();
    let ex = Executor::new(Arc::new(NodeRegistry::default()), Arc::new(MockEngine::new(0)),
        env, Arc::new(PromptQueue::new(1)), Arc::new(Hub::default()));
    ex.execution_env().models.resolve(ModelFolder::Vae, "a.bin").unwrap();
    ex.cache.lock().unwrap().insert("checkpoint".into(), vec![Value::Int(1)]);
    std::fs::write(dir.join("b.bin"), b"fixture").unwrap();
    assert_eq!(ex.execution_env().models.list(ModelFolder::Vae).len(), 2);
    assert!(ex.cache.lock().unwrap().get("checkpoint").is_some());
    std::fs::write(used, b"updated fixture").unwrap();
    ex.execution_env();
    assert!(ex.cache.lock().unwrap().is_empty());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn queued_text_calls_invalidate_loaders_on_file_changes() {
    let root = std::env::temp_dir().join(format!("call-cache-{}", uuid::Uuid::new_v4()));
    let env = Arc::new(ServerEnv::from_config(&Config::for_tests(&root)).unwrap());
    let folder = root.join("models/text_encoders");
    std::fs::create_dir_all(&folder).unwrap();
    let file = folder.join("test.bin");
    std::fs::write(&file, b"first").unwrap();
    let queue = Arc::new(PromptQueue::new(1));
    let ex = Arc::new(Executor::new(Arc::new(NodeRegistry::default()), Arc::new(MockEngine::new(0)),
        env, queue.clone(), Arc::new(Hub::default())));
    let worker = std::thread::spawn({
        let ex = ex.clone();
        move || ex.run_forever()
    });
    let call = || {
        let (tx, rx) = std::sync::mpsc::channel();
        assert!(queue.call(1, Box::new(move |_| tx.send(()).unwrap())));
        rx.recv_timeout(Duration::from_secs(5)).unwrap();
    };
    call();
    ex.cache.lock().unwrap().insert("loader".into(), vec![Value::Int(1)]);
    call();
    assert!(ex.cache.lock().unwrap().get("loader").is_some());
    std::fs::write(file, b"updated").unwrap();
    call();
    queue.shutdown();
    worker.join().unwrap();
    assert!(ex.cache.lock().unwrap().is_empty());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn oom_requests_vram_release_without_replaying_the_job() {
    let root = std::env::temp_dir().join(format!("oom-test-{}", uuid::Uuid::new_v4()));
    let env = Arc::new(ServerEnv::from_config(&Config::for_tests(&root)).unwrap());
    let mut registry = NodeRegistry::default();
    registry.add(&env, |_| NodeSchema::new("Out", "Out", "").output_node(), |_, _| {
        Err(swarm_engine_api::EngineError::Internal(anyhow::anyhow!("CUDA out of memory")).into())
    });
    let queue = Arc::new(PromptQueue::new(1));
    let ex = Executor::new(Arc::new(registry), Arc::new(MockEngine::new(0)), env, queue.clone(), Arc::new(Hub::default()));
    let entry = ex.run_prompt(&item("oom", json!({"4":{"class_type":"Out","inputs":{}}})));
    assert_eq!(entry.status_str, "error");
    assert!(matches!(queue.next_work(Some(Duration::ZERO)), Some(Work::Free(FreeRequest { unload_models: false, free_memory: true }))));
    assert!(queue.next_work(Some(Duration::ZERO)).is_none());
    assert_eq!(idle_after(Some(0)), None);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn planning_panic_finishes_history_and_worker_continues() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let root = std::env::temp_dir().join(format!("worker-test-{}", uuid::Uuid::new_v4()));
    let env = Arc::new(ServerEnv::from_config(&Config::for_tests(&root)).unwrap());
    let mut registry = NodeRegistry::default();
    let fail = Arc::new(AtomicBool::new(false));
    let trigger = fail.clone();
    registry.add(&env, move |_| {
        if trigger.swap(false, Ordering::SeqCst) {
            panic!("simulated schema failure");
        }
        NodeSchema::new("Out", "Out", "").output_node()
    }, |_, _| Ok(NodeOutput::empty()));
    fail.store(true, Ordering::SeqCst);
    let queue = Arc::new(PromptQueue::new(2));
    let ex = Executor::new(Arc::new(registry), Arc::new(MockEngine::new(0)), env, queue.clone(), Arc::new(Hub::default()));
    for id in ["first", "second"] {
        assert!(queue.push(item(id, json!({"4":{"class_type":"Out","inputs":{}}}))));
    }
    let worker = std::thread::spawn(move || ex.run_forever());
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while queue.remaining() != 0 && !worker.is_finished() && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    queue.shutdown();
    worker.join().unwrap();
    let history = queue.history_json(None, None, None);
    std::fs::remove_dir_all(root).unwrap();
    assert_eq!(queue.remaining(), 0);
    assert_eq!(history["first"]["status"]["status_str"], "error");
    assert_eq!(history["first"]["status"]["messages"][0][0], "execution_error");
    assert_eq!(history["second"]["status"]["completed"], true);
}

#[test]
fn linked_values_obey_destination_bounds() {
    let root = std::env::temp_dir().join(format!("linked-test-{}", uuid::Uuid::new_v4()));
    let env = Arc::new(ServerEnv::from_config(&Config::for_tests(&root)).unwrap());
    let ex = Executor::new(Arc::new(NodeRegistry::default()), Arc::new(MockEngine::new(0)), env, Arc::new(PromptQueue::new(1)), Arc::new(Hub::default()));
    let graph = graph::parse(&json!({"4":{"class_type":"Out","inputs":{"x":["1",0]}}})).unwrap();
    let schema = NodeSchema::new("Out", "Out", "").input(crate::schema::int("x", 0, 0, i64::MAX));
    let resolve = |schema: &NodeSchema, values: Vec<Value>| {
        let results = HashMap::from([("1".into(), vec![values])]);
        ex.resolve_inputs("4", &graph.nodes["4"], schema, &results, 0)
    };
    for x in [0, 9007199254740993, i64::MAX] {
        let inputs = resolve(&schema, vec![Value::Int(x)]).unwrap();
        assert_eq!(inputs.int("x").unwrap(), x);
    }
    assert!(resolve(&schema, vec![Value::Int(-1)]).is_err());
    let list = schema.input_list();
    assert!(resolve(&list, vec![Value::Int(0), Value::Int(-1)]).is_err());
    let float = NodeSchema::new("Out", "Out", "").input(crate::schema::float("x", 0., 0., 1., 0.1));
    for x in [f64::NAN, f64::INFINITY, 1.01] {
        assert!(resolve(&float, vec![Value::Float(x)]).is_err());
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn shared_results_survive_until_the_last_consumer() {
    let graph = graph::parse(&json!({
        "src":{"class_type":"Source","inputs":{}},
        "a":{"class_type":"Pair","inputs":{"x":["src",0],"y":["src",0]}},
        "b":{"class_type":"Out","inputs":{"x":["src",0]}}
    })).unwrap();
    let schemas = [
        NodeSchema::new("Source", "Source", "").output("INT", "x"),
        NodeSchema::new("Pair", "Pair", "").input(link("x", "INT")).input(link("y", "INT")).output_node(),
        NodeSchema::new("Out", "Out", "").input(link("x", "INT")).output_node(),
    ].into_iter().map(|s| (s.class.clone(), s)).collect();
    let graph::Plan { graph, mut uses, .. } = graph::plan(graph, &schemas).unwrap();
    let mut results = Results::from([("src".into(), vec![vec![Value::Int(7)]])]);
    assert_eq!(uses["src"], 3);
    release_inputs("a", &graph, &schemas, &mut uses, &mut results);
    assert_eq!(uses["src"], 1);
    assert!(matches!(results["src"][0][0], Value::Int(7)));
    release_inputs("b", &graph, &schemas, &mut uses, &mut results);
    assert!(uses.is_empty());
    assert!(results["src"].is_empty());
}

#[test]
fn skipped_branches_release_upstream_values_but_keep_independent_outputs_live() {
    let g = graph::parse(&json!({
        "src":{"class_type":"Source","inputs":{}},
        "branch":{"class_type":"Step","inputs":{"x":["src",0]}},
        "deep":{"class_type":"Step","inputs":{"x":["branch",0]}},
        "other":{"class_type":"Source","inputs":{}},
        "save":{"class_type":"Save","inputs":{"x":["other",0]}},
        "switch":{"class_type":"ComfySwitchNode","inputs":{
            "switch":true,"on_true":["src",0],"on_false":["deep",0]
        }},
        "second":{"class_type":"ComfySwitchNode","inputs":{
            "switch":true,"on_true":["switch",0],"on_false":["save",0]
        }}
    })).unwrap();
    let schemas = [
        NodeSchema::new("Source", "Source", "").output("INT", "x"),
        NodeSchema::new("Step", "Step", "").input(link("x", "INT")).output("INT", "x"),
        NodeSchema::new("Save", "Save", "").input(link("x", "INT")).output("INT", "x").output_node(),
        NodeSchema::new("ComfySwitchNode", "Switch", "")
            .input(crate::schema::boolean("switch", false))
            .input(link("on_true", "INT")).input(link("on_false", "INT")).output("INT", "x").output_node(),
    ].into_iter().map(|s| (s.class.clone(), s)).collect();
    let graph::Plan { graph, mut uses, .. } = graph::plan(g, &schemas).unwrap();
    let mut results = Results::from([
        ("src".into(), vec![vec![Value::Int(7)]]),
        ("other".into(), vec![vec![Value::Int(8)]]),
    ]);
    let (missing, chosen) = graph::ready_inputs(&graph.nodes["switch"], &results);
    assert!(missing.is_empty());
    assert!(!chosen.inputs.contains_key("on_false"));
    release_inputs("switch", &graph, &schemas, &mut uses, &mut results);
    assert!(results["src"].is_empty());
    assert!(!uses.contains_key("branch"));
    results.insert("switch".into(), vec![vec![Value::Int(7)]]);
    release_inputs("second", &graph, &schemas, &mut uses, &mut results);
    assert_eq!(uses["other"], 1);
    assert!(!results["other"].is_empty());
    release_inputs("save", &graph, &schemas, &mut uses, &mut results);
    assert!(results["other"].is_empty() && uses.is_empty());
}

#[test]
fn empty_list_propagates_through_skipped_nodes() {
    let root = std::env::temp_dir().join(format!("list-test-{}", uuid::Uuid::new_v4()));
    let env = Arc::new(ServerEnv::from_config(&Config::for_tests(&root)).unwrap());
    let mut registry = NodeRegistry::default();
    registry.add(&env, |_| NodeSchema::new("Empty", "Empty", "").output_list("INT", "x"),
        |_, _| Ok(NodeOutput::one(Value::Int(0)).with_list(0, vec![])));
    registry.add(&env, |_| NodeSchema::new("Map", "Map", "").input(link("x", "INT")).output("INT", "x"),
        |_, _| panic!("empty lists must skip mapped nodes"));
    registry.add(&env, |_| NodeSchema::new("Collect", "Collect", "").input(link("x", "INT")).input_list().output_node(),
        |i, _| {
            assert!(i.list("x")?.is_empty());
            let mut out = NodeOutput::empty();
            out.ui = Some(json!({"count":0}));
            Ok(out)
        });
    let prompt = json!({
        "1":{"class_type":"Empty","inputs":{}},
        "2":{"class_type":"Map","inputs":{"x":["1",0]}},
        "3":{"class_type":"Map","inputs":{"x":["2",0]}},
        "4":{"class_type":"Collect","inputs":{"x":["3",0]}}
    });
    let ex = Executor::new(Arc::new(registry), Arc::new(MockEngine::new(0)), env, Arc::new(PromptQueue::new(1)), Arc::new(Hub::default()));
    let entry = ex.run_prompt(&item("test", prompt));
    std::fs::remove_dir_all(root).unwrap();
    assert!(entry.completed, "{:?}", entry.messages);
    assert_eq!(entry.outputs["4"]["count"], 0);
}
