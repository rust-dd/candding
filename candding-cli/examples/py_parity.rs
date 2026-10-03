//! candding's own outputs for the Python parity tests in `candding-py/tests`, read from a JSON request on stdin.
//! Every f32 prints as its bit pattern, so the comparison is exact.

use std::io::Read;

use anyhow::Result;
use anyhow::bail;
use candding::Bm25TextEmbedding;
use candding::MultiVectorEmbedding;
use candding::MultiVectorTextEmbedding;
use candding::SparseEmbedding;
use candding::SparseTextEmbedding;
use candding::TextCrossEncoder;
use candding::TextEmbedding;
use candding::device;
use candding::multi_vector::late_interaction_score_for;
use candding::registry;
use serde::Deserialize;
use serde_json::Value;
use serde_json::json;

#[derive(Deserialize)]
struct Request {
  kind: String,
  #[serde(default)]
  model: String,
  #[serde(default)]
  texts: Vec<String>,
  #[serde(default)]
  query: String,
}

fn main() -> Result<()> {
  let mut input = String::new();
  std::io::stdin().read_to_string(&mut input)?;
  let request: Request = serde_json::from_str(&input)?;
  let output = match request.kind.as_str() {
    "dense" => dense(&request)?,
    "sparse" => sparse(&request)?,
    "bm25" => bm25(&request),
    "multi_vector" => multi_vector(&request)?,
    "rerank" => rerank(&request)?,
    "catalog" => catalog()?,
    other => bail!("unknown kind `{other}`"),
  };
  println!("{output}");
  Ok(())
}

fn bits(values: &[f32]) -> Vec<u32> {
  values.iter().map(|value| value.to_bits()).collect()
}

fn dense(request: &Request) -> Result<Value> {
  let model = TextEmbedding::builder(&request.model)
    .device(device::cpu())
    .build()?;
  let texts = &request.texts;
  let rows = |rows: Vec<Vec<f32>>| -> Vec<Vec<u32>> { rows.iter().map(|row| bits(row)).collect() };
  Ok(json!({
    "embed": rows(model.embed(texts, None)?),
    "query_embed": rows(model.query_embed(texts, None)?),
    "passage_embed": rows(model.passage_embed(texts, None)?),
    "token_count": model.token_count(texts)?,
    "query_token_count": model.query_token_count(texts)?,
    "passage_token_count": model.passage_token_count(texts)?,
  }))
}

fn sparse_rows(rows: &[SparseEmbedding]) -> Value {
  rows
    .iter()
    .map(|row| json!({ "indices": row.indices, "values": bits(&row.values) }))
    .collect()
}

fn sparse(request: &Request) -> Result<Value> {
  let model = SparseTextEmbedding::builder(&request.model)
    .device(device::cpu())
    .build()?;
  let texts = &request.texts;
  Ok(json!({
    "embed": sparse_rows(&model.embed(texts, None)?),
    "query_embed": sparse_rows(&model.query_embed(texts, None)?),
    "passage_embed": sparse_rows(&model.passage_embed(texts, None)?),
    "token_count": model.token_count(texts)?,
  }))
}

fn bm25(request: &Request) -> Value {
  let model = Bm25TextEmbedding::builder().build();
  let texts = &request.texts;
  json!({
    "embed": sparse_rows(&model.embed(texts)),
    "query_embed": sparse_rows(&model.query_embed(texts)),
    "passage_embed": sparse_rows(&model.passage_embed(texts)),
  })
}

fn matrices(embeddings: &[MultiVectorEmbedding]) -> Value {
  embeddings
    .iter()
    .map(|embedding| {
      let values: Vec<u32> = embedding.rows().flat_map(bits).collect();
      json!({ "rows": embedding.row_count(), "dim": embedding.dim(), "values": values })
    })
    .collect()
}

fn multi_vector(request: &Request) -> Result<Value> {
  let model = MultiVectorTextEmbedding::builder(&request.model)
    .device(device::cpu())
    .build()?;
  let texts = &request.texts;
  let (queries, passages) = (
    model.query_embed(texts, None)?,
    model.passage_embed(texts, None)?,
  );
  let descriptor = model.descriptor();
  let score = |query, passage| {
    late_interaction_score_for(
      descriptor.score_reduction,
      query,
      passage,
      descriptor.masked_document_row_fill,
    )
    .to_bits()
  };
  let scores: Vec<Vec<u32>> = queries
    .iter()
    .map(|query| {
      passages
        .iter()
        .map(|passage| score(query, passage))
        .collect()
    })
    .collect();
  Ok(json!({
    "embed": matrices(&model.embed(texts, None)?),
    "query_embed": matrices(&queries),
    "passage_embed": matrices(&passages),
    "token_count": model.token_count(texts)?,
    "score": scores,
  }))
}

/// Scores in input order: the test ranks them itself, as an oracle for the binding's sort.
fn rerank(request: &Request) -> Result<Value> {
  let model = TextCrossEncoder::builder(&request.model)
    .device(device::cpu())
    .build()?;
  let (query, documents) = (request.query.as_str(), &request.texts);
  let scores: Vec<u32> = model
    .rerank(query, documents, None)?
    .iter()
    .map(|score| score.value().to_bits())
    .collect();
  Ok(json!({
    "rerank": scores,
    "pair_token_count": model.pair_token_count(query, documents)?,
    "pair_window_count": model.pair_window_count(query, documents)?,
  }))
}

fn catalog() -> Result<Value> {
  Ok(json!({
    "dense": registry::dense::all(),
    "sparse": registry::sparse::all(),
    "multi_vector": registry::multi_vector::all(),
    "rerank": registry::rerank::all(),
  }))
}
