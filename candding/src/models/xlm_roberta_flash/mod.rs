//! `jinaai/xlm-roberta-flash-implementation`'s own encoder, ported today for `jinaai/jina-colbert-v2` and any
//! sibling checkpoint whose `config.json` names the same remote code. The README this checkpoint publishes calls
//! it "a ColBERT-style model but based on JinaBERT," and that sentence is wrong in a way that matters: measurement
//! (`.superpowers/sdd/phase-4-facts.md` §3, and this family's own reading of the reference source, cited on each
//! struct below) shows no learned position table at all, one fused query/key/value projection per layer instead
//! of three separate ones, and the tokenizer, vocabulary and hidden sizes of XLM-RoBERTa-large rather than
//! JinaBERT's WordPiece/ALiBi shape. It shares a name prefix and a tokenizer family with `models::xlm_roberta`,
//! and shares nothing else: that family's own position scheme (a learned table, numbered from `pad_token_id + 1`)
//! cannot express this one's computed rotary positions, so this is its own family rather than a third branch
//! inside an existing one.
//!
//! This module is the encoder alone. The ColBERT head (a bias-free `Linear(1024, 128)` over every token position),
//! the registry entry, the reference fixture and the documentation are a later milestone's work; nothing here
//! wires this family into `models::load_encoder` or `registry::Family`, both of which need a dispatch key this
//! checkpoint's own `config.json` does not carry — it has no `model_type` field at all, unlike every other family
//! this crate ports.

mod attention;
mod config;
mod embeddings;
mod layer;
mod model;

pub use config::XlmRobertaFlashConfig;
pub use model::XlmRobertaFlashModel;
