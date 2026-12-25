use senlin_tokenizer_rs::{BatchOptions, ChatTemplate, Example, Message, Padding, Side, Tokenizer};

#[test]
fn parallel_and_safe_truncation() {
    let t = Tokenizer::new();
    let ds = vec!["新西兰𠮷", "𠮷", "𠮷新西兰", ""];
    assert_eq!(t.decode_batch(&t.encode_batch(&ds), false).unwrap(), ds);
    for side in [Side::Left, Side::Right] {
        let o = BatchOptions {
            max_length: Some(1),
            truncation: Some(side),
            padding: Padding::MaxLength,
            ..Default::default()
        };
        let b = t.batch(&ds, &o).unwrap();
        assert_eq!(
            b.input_ids,
            if side == Side::Right {
                vec![83297, 129734, 129734, 129734]
            } else {
                vec![129734, 129734, 83297, 129734]
            }
        );
        assert!(b.loss_mask.iter().all(|&x| !x));
    }
}

#[test]
fn packed_documents_never_predict_each_other() {
    let t = Tokenizer::new();
    let b = t
        .batch(
            &["新西兰", "𠮷", "新西兰"],
            &BatchOptions {
                pack: true,
                max_length: Some(7),
                padding: Padding::MaxLength,
                add_special_tokens: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(b.row_offsets, [0, 7, 14]);
    assert_eq!(b.cu_seqlens, [0, 3, 7, 10]);
    assert_eq!(b.position_ids, [0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 0, 0, 0, 0]);
    assert_eq!(
        b.labels,
        [
            -100, 83297, 129733, -100, 130, 2039, 129733, -100, 83297, 129733, -100, -100, -100,
            -100
        ]
    );
    assert_eq!(
        b.sequence_ids,
        [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, -1, -1, -1, -1]
    );
    assert!(t
        .collate(
            vec![Example {
                ids: vec![130],
                loss_mask: vec![true]
            }],
            &BatchOptions::default()
        )
        .is_err());
}

#[test]
fn sft_and_replay() {
    let t = Tokenizer::new();
    let templ = ChatTemplate::default();
    let mut messages = vec![Message::text("user", "New ")];
    let prefix = t
        .apply_chat_template(
            &messages,
            &ChatTemplate {
                add_generation_prompt: true,
                ..Default::default()
            },
        )
        .unwrap();
    messages.push(Message::ids("assistant", vec![17165, 20666, 14872]));
    let answer = t.apply_chat_template(&messages, &templ).unwrap();
    assert!(answer.ids.starts_with(&prefix.ids));
    assert_eq!(
        answer.ids[prefix.ids.len()..],
        [17165, 20666, 14872, 129733]
    );
    assert!(!answer.loss_mask[..prefix.ids.len()].iter().any(|&x| x));
    assert!(answer.loss_mask[prefix.ids.len()..].iter().all(|&x| x));
}
