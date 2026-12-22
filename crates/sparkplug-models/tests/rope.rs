//! The runtime's reading of RoPE: from the canonical parameters an artifact stores to the table its
//! kernels must have, against the same independent tables the converter is held to, and the refusal
//! of an artifact whose table is another rotation's.
mod common;

use common::*;
use serde_json::{json, Value};
use sparkplug_core::error::WeightError;
use sparkplug_core::ids::{ArchId, BlockIdx, RecipeId};
use sparkplug_core::weights::{HostRegion, MetaKind, Residency, TensorDesc, TensorRole, TensorView, WeightStore};
use sparkplug_format::convert::dense::canonical_from_hf;
use sparkplug_format::fixture::dense::{RopeKind, Variant};
use sparkplug_format::MemStore;
use sparkplug_models::{DenseArch, DenseDims, RopeScaling};

#[test]
fn the_runtime_computes_the_reference_tables_bit_for_bit() {
    let cases: Vec<Value> = serde_json::from_str(include_str!("../../sparkplug-format/tests/data/rope_tables.json")).unwrap();
    let mut yarn = 0;
    for case in &cases {
        let (name, hd) = (case["name"].as_str().unwrap(), case["head_dim"].as_u64().unwrap() as u32);
        let config = json!({"model_type": "llama", "hidden_size": 4096, "num_hidden_layers": 2, "head_dim": hd, "intermediate_size": 64,
            "num_attention_heads": 4, "num_key_value_heads": 2, "rms_norm_eps": 1e-5, "vocab_size": 512,
            "max_position_embeddings": case["max_position_embeddings"], "rope_parameters": case["rope_parameters"]});
        let dims = DenseDims::from_params(&canonical_from_hf(config.to_string().as_bytes()).unwrap()).unwrap();
        let hex = |v: &Value| u32::from_str_radix(v.as_str().unwrap(), 16).unwrap();
        let want: Vec<u32> = case["inv_freq"].as_array().unwrap().iter().map(hex).collect();
        let got: Vec<u32> = dims.rope.inv_freq(hd).iter().map(|f| f.to_bits()).collect();
        assert_eq!(got, want, "{name}");
        assert_eq!((dims.rope.attention_factor() as f32).to_bits(), hex(&case["attention_factor"]), "{name}: attention factor");
        yarn += matches!(dims.rope.scaling, RopeScaling::Yarn { .. }) as u32;
    }
    assert!(cases.len() >= 18 && yarn >= 11, "{} cases, {yarn} of them YaRN", cases.len());
}

/// An artifact with other parameters than the ones it was converted with.
struct Reparametrised {
    store: MemStore,
    params: Vec<u8>,
}

impl WeightStore for Reparametrised {
    fn arch_id(&self) -> ArchId {
        self.store.arch_id()
    }
    fn recipe(&self) -> RecipeId {
        self.store.recipe()
    }
    fn tensor(&self, role: TensorRole, layer: Option<BlockIdx>) -> Result<TensorView<'_>, WeightError> {
        self.store.tensor(role, layer)
    }
    fn tensors(&self) -> &[TensorDesc] {
        self.store.tensors()
    }
    fn metadata(&self, kind: MetaKind) -> Option<&[u8]> {
        if kind == MetaKind::Params {
            Some(&self.params)
        } else {
            self.store.metadata(kind)
        }
    }
    fn residency(&self) -> Residency {
        self.store.residency()
    }
    fn total_bytes(&self) -> u64 {
        self.store.total_bytes()
    }
    fn payload_region(&self) -> HostRegion {
        self.store.payload_region()
    }
}

#[test]
fn an_artifact_whose_table_is_another_rotation_is_refused() {
    let open = |v: Variant, edit: &dyn Fn(&mut Value)| {
        let store = MemStore::from_bytes(&dense_artifact(v)).unwrap();
        let mut p: Value = serde_json::from_slice(store.metadata(MetaKind::Params).unwrap()).unwrap();
        edit(&mut p);
        DenseArch::from_store(&Reparametrised { store, params: serde_json::to_vec(&p).unwrap() })
    };
    for rope in [RopeKind::Plain, RopeKind::Theta1M, RopeKind::Llama3, RopeKind::Yarn, RopeKind::YarnUnscaled] {
        let v = Variant { rope, ..Variant::NATIVE };
        let a = open(v, &|_| {}).unwrap();
        assert_eq!(a.dims.rope.theta, rope.theta(), "{rope:?}");
        let e = open(v, &|p| p["rope_theta"] = json!(500_000.0)).unwrap_err().to_string();
        assert!(e.contains("ROPE_INV_FREQ is not the table") && e.contains("convert the checkpoint again"), "{rope:?}: {e}");
    }
    // Dropping the scaling, or meeting one it does not know, is no more acceptable than another base.
    let yarn = Variant { rope: RopeKind::Yarn, ..Variant::NATIVE };
    assert!(open(yarn, &|p| p["rope_scaling"] = Value::Null).is_err());
    let e = open(yarn, &|p| p["rope_scaling"]["rope_type"] = json!("longrope")).unwrap_err().to_string();
    assert!(e.contains("not one this runtime knows"), "{e}");
}
