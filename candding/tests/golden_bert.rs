mod support;

use candding::CanddingError;
use candding::TextEmbedding;
use support::Tolerance;

macro_rules! golden_dense {
  ($module:ident, $id:literal) => {
    mod $module {
      use super::*;

      const ID: &str = $id;

      fn model() -> TextEmbedding {
        TextEmbedding::builder(ID)
          .device(support::test_device())
          .build()
          .expect("model loads")
      }

      fn tolerance() -> Tolerance {
        support::tolerance_for(&support::test_device())
      }

      fn texts() -> Vec<String> {
        support::load_inputs()
          .into_iter()
          .map(|item| item.text)
          .collect()
      }

      fn check_rows(label: &str, actual: &[Vec<f32>], expected: &[Vec<f32>]) {
        let tol = tolerance();
        assert_eq!(actual.len(), expected.len(), "{label}: row count");
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
          support::assert_close(&format!("{ID} {label}[{i}]"), a, e, &tol);
        }
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn raw_matches_reference() {
        let model = model();
        let reference = support::load_reference(ID);
        assert_eq!(model.dim(), reference.meta.dim);
        check_rows("raw", &model.embed(&texts(), None).unwrap(), &reference.raw);
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn query_matches_reference() {
        let reference = support::load_reference(ID);
        check_rows(
          "query",
          &model().query_embed(&texts(), None).unwrap(),
          &reference.query,
        );
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn passage_matches_reference() {
        let reference = support::load_reference(ID);
        check_rows(
          "passage",
          &model().passage_embed(&texts(), None).unwrap(),
          &reference.passage,
        );
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn single_matches_batch() {
        let model = model();
        let texts = texts();
        let batched = model.embed(&texts, Some(4)).unwrap();
        let tol = tolerance();
        for (i, text) in texts.iter().enumerate() {
          let alone = model.embed(&[text], None).unwrap();
          let diff = support::max_abs_diff(&alone[0], &batched[i]);
          assert!(
            diff <= tol.single_vs_batch,
            "{ID} input {i}: single vs batch max_abs {diff:.2e}"
          );
        }
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn unit_norm_when_normalized() {
        let model = model();
        if !model.descriptor().normalize {
          return;
        }
        let tol = tolerance();
        for (i, row) in model.embed(&texts(), None).unwrap().iter().enumerate() {
          let n = support::norm(row);
          assert!((n - 1.0).abs() <= tol.norm, "{ID} input {i}: norm {n}");
        }
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn deterministic() {
        let model = model();
        let texts = texts();
        assert_eq!(
          model.embed(&texts, None).unwrap(),
          model.embed(&texts, None).unwrap()
        );
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn long_input_is_truncated_to_max_length() {
        let model = model();
        let reference = support::load_reference(ID);
        let long = support::load_inputs()
          .into_iter()
          .find(|item| item.name == "long")
          .unwrap()
          .text;
        assert_eq!(model.max_length(), reference.meta.max_length);
        assert_eq!(
          model.token_count(&[long]).unwrap(),
          vec![model.max_length()]
        );
        assert_eq!(model.token_count(&[""]).unwrap(), vec![2]);
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn matryoshka_is_rejected_without_support() {
        let model = model();
        if model.descriptor().mrl {
          return;
        }
        assert!(matches!(
          model.embed_dim(&["x"], 64, None).unwrap_err(),
          CanddingError::MrlUnsupported(_)
        ));
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn sts_smoke() {
        let model = model();
        let reference = support::load_reference(ID);
        let pairs = support::load_sts();
        let left: Vec<String> = pairs.iter().map(|p| p.a.clone()).collect();
        let right: Vec<String> = pairs.iter().map(|p| p.b.clone()).collect();
        let left = model.embed(&left, None).unwrap();
        let right = model.embed(&right, None).unwrap();
        let sims: Vec<f64> = left
          .iter()
          .zip(&right)
          .map(|(a, b)| support::cosine(a, b) as f64)
          .collect();
        let gold: Vec<f64> = pairs.iter().map(|p| p.score).collect();
        let rho = support::spearman(&sims, &gold);
        let floor = reference.meta.sts_spearman - tolerance().sts_slack;
        assert!(
          rho >= floor,
          "{ID}: sts spearman {rho:.4} below {floor:.4} (reference {:.4})",
          reference.meta.sts_spearman
        );
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn snapshot_head_on_cpu() {
        if !support::test_device().is_cpu() {
          return;
        }
        let rows = model().embed(&texts()[..1], None).unwrap();
        support::assert_snapshot_close(&format!("{}_raw_head", stringify!($module)), &rows[0][..8]);
      }
    }
  };
}

golden_dense!(bge_small_en_v1_5, "BAAI/bge-small-en-v1.5");
golden_dense!(all_minilm_l6_v2, "sentence-transformers/all-MiniLM-L6-v2");
golden_dense!(bge_base_en_v1_5, "BAAI/bge-base-en-v1.5");
golden_dense!(bge_large_en_v1_5, "BAAI/bge-large-en-v1.5");
golden_dense!(bge_small_zh_v1_5, "BAAI/bge-small-zh-v1.5");
golden_dense!(gte_base, "thenlper/gte-base");
golden_dense!(gte_large, "thenlper/gte-large");
golden_dense!(mxbai_embed_large_v1, "mixedbread-ai/mxbai-embed-large-v1");
golden_dense!(
  snowflake_arctic_embed_xs,
  "Snowflake/snowflake-arctic-embed-xs"
);
golden_dense!(
  snowflake_arctic_embed_s,
  "Snowflake/snowflake-arctic-embed-s"
);
golden_dense!(
  snowflake_arctic_embed_m,
  "Snowflake/snowflake-arctic-embed-m"
);
golden_dense!(
  snowflake_arctic_embed_l,
  "Snowflake/snowflake-arctic-embed-l"
);
golden_dense!(
  paraphrase_multilingual_minilm_l12_v2,
  "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
);
