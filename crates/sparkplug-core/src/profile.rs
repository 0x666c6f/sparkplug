//! Runtime profiles (ADR-011): which execution path an engine runs over its weights — the sparse
//! routed-expert path (`moe`) or the dense path (`dense`) — and how `auto` resolves from the
//! artifact.
//!
//! A runtime profile is not a recipe: the recipe says how the weights are stored, the runtime
//! profile says how a step is executed over them. It is resolved once, in `Engine::open`, from the
//! artifact's tensor table, stays fixed for the engine's life, and labels its telemetry.
use std::fmt;

use crate::weights::{TensorDesc, TensorRole};

/// The runtime profile a caller asks for (`--profile`, `EngineConfig::runtime_profile`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RuntimeProfile {
    /// Inferred from the artifact: `moe` if any block holds a router or routed experts, `dense` otherwise.
    #[default]
    Auto,
    /// The sparse path: router, routed-expert gather, the step's rows share the experts they route to.
    Moe,
    /// The dense path: no router and no expert gather in the step program.
    Dense,
}

impl RuntimeProfile {
    pub const ALL: [RuntimeProfile; 3] = [RuntimeProfile::Auto, RuntimeProfile::Moe, RuntimeProfile::Dense];

    pub fn name(self) -> &'static str {
        match self {
            RuntimeProfile::Auto => "auto",
            RuntimeProfile::Moe => "moe",
            RuntimeProfile::Dense => "dense",
        }
    }

    pub fn from_name(s: &str) -> Option<RuntimeProfile> {
        RuntimeProfile::ALL.into_iter().find(|p| p.name() == s)
    }

    /// Resolves the request against what the artifact holds. An explicit profile wins over the
    /// inference wherever the artifact can run under it: `moe` on an artifact without routed
    /// experts runs with an idle router path, `dense` on routed experts is refused — the dense
    /// step program has no kernel that could compute them.
    pub fn resolve(self, evidence: ProfileEvidence) -> Result<ProfileResolution, ProfileError> {
        let resolved = match self {
            RuntimeProfile::Auto => evidence.inferred(),
            RuntimeProfile::Moe => ResolvedProfile::Moe,
            RuntimeProfile::Dense if evidence.has_routed_experts() => {
                return Err(ProfileError::DenseWithRoutedExperts { routed_blocks: evidence.routed_blocks });
            }
            RuntimeProfile::Dense => ResolvedProfile::Dense,
        };
        Ok(ProfileResolution { requested: self, resolved, evidence })
    }
}

/// The profile an engine runs: a [`RuntimeProfile`] after resolution, never `auto`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum ResolvedProfile {
    /// The path of every engine before ADR-011: both known architectures hold routed experts.
    #[default]
    Moe = 0,
    Dense = 1,
}

impl ResolvedProfile {
    pub const ALL: [ResolvedProfile; 2] = [ResolvedProfile::Moe, ResolvedProfile::Dense];

    pub fn name(self) -> &'static str {
        match self {
            ResolvedProfile::Moe => "moe",
            ResolvedProfile::Dense => "dense",
        }
    }

    /// Whether the step program holds the router and the routed-expert kernels (K05–K08).
    pub fn routes_experts(self) -> bool {
        self == ResolvedProfile::Moe
    }
}

/// What an artifact's tensor table says about its feed-forward sublayers: the only input of the
/// inference. The counts are block indices, the MTP block included (WEIGHT_FORMAT.md §4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ProfileEvidence {
    /// Blocks that route: they hold a router (`MOE_GATE`) or routed experts (`MOE_EXPERTS`).
    pub routed_blocks: u32,
    /// Blocks whose FFN is a dense MLP (an `MLP_W1` tensor).
    pub dense_blocks: u32,
}

impl ProfileEvidence {
    pub fn from_tensors(tensors: &[TensorDesc]) -> ProfileEvidence {
        let blocks_with = |roles: &[TensorRole]| {
            let mut layers: Vec<u16> = tensors.iter().filter(|t| roles.iter().any(|r| *r as u16 == t.role)).map(|t| t.layer).collect();
            layers.sort_unstable();
            layers.dedup();
            layers.len() as u32
        };
        ProfileEvidence { routed_blocks: blocks_with(&[TensorRole::MoeGate, TensorRole::MoeExperts]), dense_blocks: blocks_with(&[TensorRole::MlpW1]) }
    }

    pub fn has_routed_experts(&self) -> bool {
        self.routed_blocks > 0
    }

    /// What `auto` resolves to: one routing block is enough to need the sparse path.
    pub fn inferred(&self) -> ResolvedProfile {
        if self.has_routed_experts() {
            ResolvedProfile::Moe
        } else {
            ResolvedProfile::Dense
        }
    }
}

/// A requested profile resolved against an artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProfileResolution {
    pub requested: RuntimeProfile,
    pub resolved: ResolvedProfile,
    pub evidence: ProfileEvidence,
}

impl ProfileResolution {
    /// The profile was named by the caller, not inferred.
    pub fn is_explicit(&self) -> bool {
        self.requested != RuntimeProfile::Auto
    }

    /// An explicit profile that differs from what `auto` picks for this artifact (`moe` without
    /// routed experts): a control arm, worth a warning outside an experiment.
    pub fn overrides_inference(&self) -> bool {
        self.resolved != self.evidence.inferred()
    }
}

/// Why a runtime profile cannot serve an artifact or a configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileError {
    /// `dense` was asked of an artifact with blocks that route.
    DenseWithRoutedExperts { routed_blocks: u32 },
    /// Router settings were changed, but the resolved profile runs no router to apply them to.
    RouterSettingsWithoutRouter,
}

impl fmt::Display for ProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProfileError::DenseWithRoutedExperts { routed_blocks } => write!(
                f,
                "the dense runtime profile cannot serve this artifact: {routed_blocks} block(s) hold a router or routed experts and the dense step program \
                 has no kernel for either (use the moe profile, or auto)"
            ),
            ProfileError::RouterSettingsWithoutRouter => {
                write!(f, "the dense runtime profile has no router: the router settings must stay at their defaults (refused, not ignored)")
            }
        }
    }
}

impl std::error::Error for ProfileError {}

/// A tensor descriptor that says only what it is for and in which block (unit tests).
#[cfg(test)]
pub(crate) fn test_tensor(role: TensorRole, layer: u16) -> TensorDesc {
    TensorDesc {
        name: format!("{role:?}.{layer}"),
        role: role as u16,
        layer,
        format: 1,
        section_index: 0,
        rank: 1,
        offset: 0,
        bytes: 0,
        shape: [1, 0, 0, 0],
        group: 0,
        tile_rows: 0,
        stride_bytes: 0,
        sub_offsets: [0; 4],
        aux: 0,
        crc32c: 0,
        flags: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::test_tensor as tensor;
    use super::*;
    use crate::weights::LAYER_GLOBAL;

    /// A trunk shaped like NemoChonk-Nano's FFN sublayers: dense MLPs at the ends, latent MoE between.
    fn hybrid() -> Vec<TensorDesc> {
        let mut t = vec![tensor(TensorRole::EmbedTok, LAYER_GLOBAL), tensor(TensorRole::HeadInt4, LAYER_GLOBAL)];
        for b in [0, 1, 38, 39] {
            t.extend([tensor(TensorRole::MlpW1, b), tensor(TensorRole::MlpW2, b)]);
        }
        for b in [3, 4, 5, 7] {
            t.extend([tensor(TensorRole::MoeGate, b), tensor(TensorRole::MoeSharedW1, b), tensor(TensorRole::MoeExperts, b)]);
        }
        t
    }

    fn dense_only() -> Vec<TensorDesc> {
        let mut t = vec![tensor(TensorRole::EmbedTok, LAYER_GLOBAL), tensor(TensorRole::HeadInt4, LAYER_GLOBAL)];
        for b in 0..6 {
            t.extend([tensor(TensorRole::MlpW1, b), tensor(TensorRole::MlpW2, b)]);
        }
        t
    }

    #[test]
    fn names_round_trip_and_auto_is_the_default() {
        assert_eq!(RuntimeProfile::default(), RuntimeProfile::Auto);
        assert_eq!(RuntimeProfile::ALL.map(RuntimeProfile::name), ["auto", "moe", "dense"]);
        for p in RuntimeProfile::ALL {
            assert_eq!(RuntimeProfile::from_name(p.name()), Some(p));
        }
        assert_eq!(RuntimeProfile::from_name("MoE"), None, "names are lower case, like every other flag value");
        assert_eq!(RuntimeProfile::from_name("sparse"), None);
        assert_eq!(ResolvedProfile::ALL.map(ResolvedProfile::name), ["moe", "dense"]);
        assert!(ResolvedProfile::Moe.routes_experts() && !ResolvedProfile::Dense.routes_experts());
    }

    #[test]
    fn evidence_counts_blocks_not_tensors() {
        let e = ProfileEvidence::from_tensors(&hybrid());
        assert_eq!(e, ProfileEvidence { routed_blocks: 4, dense_blocks: 4 });
        assert!(e.has_routed_experts());
        // A second descriptor for the same block is still one block.
        let mut twice = hybrid();
        twice.push(tensor(TensorRole::MoeExperts, 3));
        assert_eq!(ProfileEvidence::from_tensors(&twice).routed_blocks, 4);
        assert_eq!(ProfileEvidence::from_tensors(&dense_only()), ProfileEvidence { routed_blocks: 0, dense_blocks: 6 });
        assert_eq!(ProfileEvidence::from_tensors(&[]), ProfileEvidence::default());
    }

    #[test]
    fn a_router_or_routed_experts_make_a_block_route() {
        // The adapter calls a block MoE by its gate; either tensor needs a kernel only the sparse path has.
        let gate = [tensor(TensorRole::MoeGate, 2), tensor(TensorRole::MlpW1, 0)];
        assert_eq!(ProfileEvidence::from_tensors(&gate), ProfileEvidence { routed_blocks: 1, dense_blocks: 1 });
        let experts = [tensor(TensorRole::MoeExperts, 5)];
        assert_eq!(ProfileEvidence::from_tensors(&experts).inferred(), ResolvedProfile::Moe);
        // Shared experts and the latent projections are plain linear layers: no evidence of routing.
        let linear = [tensor(TensorRole::MoeSharedW1, 2), tensor(TensorRole::MoeLatentDown, 2), tensor(TensorRole::MlpW1, 0)];
        assert_eq!(ProfileEvidence::from_tensors(&linear).inferred(), ResolvedProfile::Dense);
    }

    #[test]
    fn auto_follows_the_artifact() {
        let moe = RuntimeProfile::Auto.resolve(ProfileEvidence::from_tensors(&hybrid())).unwrap();
        assert_eq!((moe.requested, moe.resolved), (RuntimeProfile::Auto, ResolvedProfile::Moe));
        assert!(!moe.is_explicit() && !moe.overrides_inference());
        let dense = RuntimeProfile::Auto.resolve(ProfileEvidence::from_tensors(&dense_only())).unwrap();
        assert_eq!(dense.resolved, ResolvedProfile::Dense);
        assert!(!dense.is_explicit() && !dense.overrides_inference());
        // One block of routed experts among dense ones is enough.
        let one = ProfileEvidence { routed_blocks: 1, dense_blocks: 30 };
        assert_eq!(RuntimeProfile::Auto.resolve(one).unwrap().resolved, ResolvedProfile::Moe);
    }

    #[test]
    fn an_explicit_profile_wins_where_the_artifact_can_run_under_it() {
        let (routed, dense) = (ProfileEvidence::from_tensors(&hybrid()), ProfileEvidence::from_tensors(&dense_only()));
        let r = RuntimeProfile::Moe.resolve(routed).unwrap();
        assert!(r.is_explicit() && !r.overrides_inference());
        assert_eq!(r.resolved, ResolvedProfile::Moe);
        let r = RuntimeProfile::Dense.resolve(dense).unwrap();
        assert!(r.is_explicit() && !r.overrides_inference());
        assert_eq!(r.resolved, ResolvedProfile::Dense);
        // The control arm: the sparse path on a dense artifact, router idle.
        let r = RuntimeProfile::Moe.resolve(dense).unwrap();
        assert_eq!(r.resolved, ResolvedProfile::Moe);
        assert!(r.is_explicit() && r.overrides_inference());
    }

    #[test]
    fn dense_is_refused_on_routed_experts() {
        let e = RuntimeProfile::Dense.resolve(ProfileEvidence::from_tensors(&hybrid())).unwrap_err();
        assert_eq!(e, ProfileError::DenseWithRoutedExperts { routed_blocks: 4 });
        let text = e.to_string();
        assert!(text.contains("4 block(s) hold a router or routed experts") && text.contains("use the moe profile"), "{text}");
        assert!(ProfileError::RouterSettingsWithoutRouter.to_string().contains("refused, not ignored"));
    }
}
