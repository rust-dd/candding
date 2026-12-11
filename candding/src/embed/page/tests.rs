use candle_core::Device;
use tempfile::tempdir;
use tokenizers::AddedToken;
use tokenizers::Tokenizer;
use tokenizers::models::wordlevel::WordLevel;
use tokenizers::pre_tokenizers::whitespace::Whitespace;

use super::tokens::PageTokens;

#[test]
fn query_truncation_preserves_the_attended_suffix_and_batch_padding_is_masked() {
  let vocab = [
    "<pad>", "<image>", "<bos>", "<unk>", "Query", ":", "invoice", "amount", "\n", "Describe",
    "the", "image", ".",
  ];
  let model = WordLevel::builder()
    .vocab(
      vocab
        .iter()
        .enumerate()
        .map(|(i, token)| (token.to_string(), i as u32))
        .collect(),
    )
    .unk_token("<unk>".into())
    .build()
    .unwrap();
  let mut tokenizer = Tokenizer::new(model);
  tokenizer.with_pre_tokenizer(Some(Whitespace));
  tokenizer
    .add_special_tokens(["<pad>", "<image>", "<bos>", "\n"].map(|s| AddedToken::from(s, true)))
    .unwrap();
  let dir = tempdir().unwrap();
  let file = dir.path().join("tokenizer.json");
  tokenizer.save(&file, false).unwrap();
  let tokens = PageTokens::load(&file, 4, 1, 32, 16).unwrap();
  let ids = tokens
    .queries(&["invoice amount invoice amount", ""])
    .unwrap();
  assert_eq!(ids[0], [vec![2, 4, 5, 6, 7], vec![0; 10], vec![8]].concat());
  assert_eq!(ids[1], [vec![2, 4, 5], vec![0; 10], vec![8]].concat());
  let batch = tokens.batch(&ids, &Device::Cpu).unwrap();
  assert_eq!(batch.lengths, [16, 14]);
  let masks = batch.attention_mask.to_vec2::<u32>().unwrap();
  assert_eq!(masks[0], vec![1; 16]);
  assert_eq!(masks[1], [vec![1; 14], vec![0; 2]].concat());
  assert_eq!(
    tokens
      .pages(1, &Device::Cpu)
      .unwrap()
      .input_ids
      .to_vec2::<u32>()
      .unwrap()[0],
    [1, 1, 1, 1, 2, 9, 10, 11, 12, 8]
  );
  assert!(PageTokens::load(&file, 4, 1, 32, 2).is_err());
}
