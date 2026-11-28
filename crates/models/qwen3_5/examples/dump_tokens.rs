//! Print the token ids of each line of a probe file, for comparing against a
//! reference tokenizer.

fn main() {
    let mut arguments = std::env::args().skip(1);
    let path = arguments.next().expect("tokenizer path");
    let probe = arguments.next().expect("probe file");
    let document = std::fs::read_to_string(&path).expect("tokenizer.json");
    let tokenizer = qwen3_5::tokenizer::Tokenizer::from_json(&document).expect("tokenizer loads");
    for line in std::fs::read_to_string(&probe)
        .expect("probe file")
        .split('\n')
    {
        let ids = tokenizer.encode(line).expect("encode");
        println!("{line}: {ids:?}");
    }
}
