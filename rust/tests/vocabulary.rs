use senlin_tokenizer_rs::{Coverage, Tokenizer, Trainer};
use std::fs;

#[test]
fn load_save_and_train() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("model.json");
    let t = Tokenizer::new();
    assert_eq!(t.special_id("bos"), Some(129732));
    assert_eq!(t.special_id("assistant"), Some(129735));
    assert_eq!(t.model_vocab_size(), 129739);
    t.save(&file).unwrap();
    let re = Tokenizer::from_file(&file).unwrap();
    assert_eq!(re.fingerprint(), t.fingerprint());
    assert_eq!(
        fs::read(&file).unwrap(),
        include_bytes!("../../src/senlin_tokenizer/pieces.json")
    );
    let mut trainer = Trainer::new();
    for _ in 0..4 {
        trainer
            .feed("画新西兰。新西兰 124 新西兰 abcdef abcdef x")
            .unwrap();
    }
    let u = trainer
        .train(2400, Coverage::Observed)
        .unwrap()
        .with_special_tokens(&["extra".into()])
        .unwrap();
    assert!(u.vocab_size() <= 2400);
    assert!(u.encode("新西兰").len() < 3);
    assert!(u.encode("123abc").len() >= 2);
    assert!(u.encode("extra").iter().all(|&i| i < u.vocab_size()));
    u.save(&file).unwrap();
    let again = Tokenizer::from_file(&file).unwrap();
    assert_eq!(again.fingerprint(), u.fingerprint());
    assert_eq!(again.special_id("extra"), Some(u.vocab_size() + 7));
    assert_eq!(
        again.decode(&u.encode("𠮷新西兰 a 🦀")).unwrap(),
        "𠮷新西兰 a 🦀"
    );
}

#[test]
fn rejects_bad_files_and_corpus() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("bad");
    for data in [
        "{}",
        "{bad",
        r#"{"version":2,"max_span":8,"pieces":[["a",-1]],"escape_log_prior":-1}"#,
        r#"{"version":1,"max_span":8,"pieces":[["",-2]],"escape_log_prior":-1}"#,
        r#"{"version":1,"max_span":8,"pieces":[["a",-1],["a",-1]],"escape_log_prior":-1}"#,
    ] {
        fs::write(&file, data).unwrap();
        assert!(Tokenizer::from_file(&file).is_err());
    }
    assert!(Trainer::new().train(5000, Coverage::Observed).is_err());
    assert!(Tokenizer::new()
        .with_special_tokens(&["pad".into()])
        .is_err());
    let mut trainer = Trainer::new();
    trainer.feed("a").unwrap();
    assert!(trainer.train(2112, Coverage::Release).is_err());
}

#[test]
fn degenerate_samples_still_encode() {
    for unit in ["a", "汉", "🤖", "\0"] {
        let s = unit.repeat(10);
        let mut trainer = Trainer::new();
        trainer.feed(&s).unwrap();
        let t = trainer.train(3000, Coverage::Observed).unwrap();
        assert_eq!(t.decode(&t.encode(&s)).unwrap(), s);
    }
}
