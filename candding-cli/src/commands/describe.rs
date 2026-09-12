use anyhow::Context;
use anyhow::Result;
use candding::registry;

use crate::cli::DescribeArgs;

pub fn run(args: DescribeArgs) -> Result<()> {
  let descriptor = registry::lookup(&args.model).with_context(|| {
    format!(
      "`{}` is not in the registry; run `candding list-models`",
      args.model
    )
  })?;
  if args.json {
    println!("{}", serde_json::to_string_pretty(&descriptor)?);
    return Ok(());
  }
  println!("id: {}", descriptor.id);
  println!("family: {:?}", descriptor.family);
  println!("dim: {}", descriptor.dim);
  println!("pooling: {:?}", descriptor.pooling);
  println!("normalize: {}", descriptor.normalize);
  println!(
    "layer norm after pooling: {}",
    descriptor.layer_norm_after_pooling
  );
  println!("max length: {}", descriptor.default_max_length);
  println!(
    "query template: {}",
    descriptor.query_template.as_deref().unwrap_or("-")
  );
  println!(
    "passage template: {}",
    descriptor.passage_template.as_deref().unwrap_or("-")
  );
  println!("license: {}", descriptor.license);
  println!("size: {:.2} GB", descriptor.size_gb);
  println!("phase: {}", descriptor.phase);
  println!(
    "backends: cpu={:?} metal={:?} cuda={:?}",
    descriptor.backends.cpu, descriptor.backends.metal, descriptor.backends.cuda
  );
  println!("default dtype: {}", descriptor.default_dtype.as_str());
  println!(
    "dtypes: f32={:?} f16={:?} bf16={:?}",
    descriptor.dtypes.f32, descriptor.dtypes.f16, descriptor.dtypes.bf16
  );
  Ok(())
}
