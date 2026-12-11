use super::TextEmbedding;
use crate::error::CanddingError;
use crate::error::Result;
use crate::models::TaskEncoder;
use crate::models::tasks::PASSAGE_TASK;
use crate::models::tasks::QUERY_TASK;
use crate::template;

#[derive(Clone, Copy)]
pub(super) enum Input<'a> {
  Plain,
  Query(Option<&'a str>),
  Passage,
  Task(&'a str),
}

pub(super) type SelectedAdapter<'a> = (&'a dyn TaskEncoder, usize);

impl TextEmbedding {
  /// Count and encode render exactly the same text. A task's prefix is prepended once, using its checkpoint string.
  pub(super) fn prepare<S: AsRef<str>>(
    &self,
    texts: &[S],
    role: Input,
  ) -> Result<(Vec<String>, Option<SelectedAdapter<'_>>)> {
    let model = self.encoder.task_encoder();
    let name = match role {
      Input::Task(name) => Some(name),
      Input::Query(_) if model.is_some() => Some(QUERY_TASK),
      Input::Passage if model.is_some() => Some(PASSAGE_TASK),
      _ => None,
    };
    let adapter = name
      .map(|name| {
        model
          .and_then(|encoder| {
            let index = encoder.tasks().iter().position(|task| task.name == name)?;
            Some((encoder, index))
          })
          .ok_or_else(|| CanddingError::UnsupportedTask {
            model: self.descriptor.id.clone(),
            task: name.to_string(),
            supported: model
              .map_or(&[][..], TaskEncoder::tasks)
              .iter()
              .map(|t| t.name.clone())
              .collect(),
          })
      })
      .transpose()?;
    let texts = match (role, adapter) {
      (Input::Task(_), Some((encoder, index))) => {
        let prefix = &encoder.tasks()[index].prefix;
        texts
          .iter()
          .map(|text| format!("{prefix}{}", text.as_ref()))
          .collect()
      }
      _ => {
        let (template, instruction) = match role {
          Input::Query(instruction) => (
            self.descriptor.query_template.as_deref(),
            instruction.or(self.descriptor.default_instruction.as_deref()),
          ),
          Input::Passage => (self.descriptor.passage_template.as_deref(), None),
          _ => (None, None),
        };
        texts
          .iter()
          .map(|text| template::apply(template, instruction, text.as_ref()))
          .collect()
      }
    };
    Ok((texts, adapter))
  }

  pub(super) fn count<S: AsRef<str>>(&self, texts: &[S], role: Input) -> Result<Vec<usize>> {
    let (texts, _) = self.prepare(texts, role)?;
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    self.tokenizer.count(&refs)
  }
}
