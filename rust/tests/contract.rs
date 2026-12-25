use senlin_tokenizer_rs::{DecodeError, Tokenizer};

#[test]
fn known_ids_and_exact_ties() {
    let t = Tokenizer::new();
    assert_eq!(t.vocab_size(), 129732);
    assert_eq!(t.encode("森林"), [56556]);
    assert_eq!(t.decode(&[17531, 17390]).unwrap(), "森林");
    assert_eq!(t.encode("新西兰"), [83297]);
    assert_eq!(t.encode("New Zealand"), [56875, 66138]);
    assert_eq!(t.encode("研究生命起源"), [54119, 57286, 64029]);
    assert_eq!(t.encode("00000"), [2160, 75675]);
    assert_eq!(t.encode("     "), [2144, 53960]);
    assert_eq!(t.encode("11111"), [54074, 75964]);
    assert_eq!(t.encode("e\u{301} é"), [2213, 2881, 63442]);
    assert_eq!(t.encode("𠮷🌏"), [130, 2039, 51540]);
    assert_eq!(t.encode("\u{10FFFF}"), [1087, 2111]);
    assert_eq!(t.decode(&[17165, 20666, 14872]).unwrap(), "新西兰");
    assert_eq!(t.decode(&[0, 1088]).unwrap(), "\0");
}

#[test]
fn round_trip_preserves_scalars() {
    let t = Tokenizer::new();
    for s in [
        "",
        "a\0\r\n\u{FEFF}👨‍👩‍👧",
        "hello 新西兰\n𠮷",
        "ไทย 한국어 مرحبا भारत",
    ] {
        assert_eq!(t.decode(&t.encode(s)).unwrap(), s);
    }
}

#[test]
fn rejects_corrupted_streams() {
    use DecodeError::*;
    let t = Tokenizer::new();
    for (ids, err) in [
        (&[129732][..], InvalidId),
        (&[u32::MAX], InvalidId),
        (&[1087], Incomplete),
        (&[2111], UnexpectedLow),
        (&[0, 2112], ExpectedLow),
        (&[54, 1088], InvalidScalar),
        (&[55, 2111], InvalidScalar),
    ] {
        assert_eq!(t.decode(ids), Err(err));
    }
}
