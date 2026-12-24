//! Why a request had to read tokens of its prompt that the prefix cache could have saved it (ADR-007).
use super::ring::LossNote;

/// Why tokens of a prompt were read and not restored. The names are labels of `/metrics`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum LossReason {
    /// They are cached, but the last restore point that the request can use lies before them. On the checkpoint grid that
    /// is up to 63 tokens at every turn.
    NoCheckpoint = 0,
    /// A slot had them, and gave them up: for another conversation, or to go back to an earlier point of this one.
    EvictedSlot = 1,
    /// The RAM tier had them last.
    EvictedRam = 2,
    /// The SSD had them last.
    EvictedSsd = 3,
    /// They come after the token where the prompt leaves the closest cached text, which goes on differently there.
    Differs = 4,
    /// They may have been cached once: too much has been evicted since to tell.
    Unknown = 5,
    /// Nothing like them was cached since the server started: text that is new. No loss.
    NeverSeen = 6,
}

impl LossReason {
    pub const COUNT: usize = 7;
    pub const ALL: [LossReason; LossReason::COUNT] = [
        LossReason::NoCheckpoint,
        LossReason::EvictedSlot,
        LossReason::EvictedRam,
        LossReason::EvictedSsd,
        LossReason::Differs,
        LossReason::Unknown,
        LossReason::NeverSeen,
    ];

    /// All but the text that is new.
    pub const LOST: [LossReason; LossReason::COUNT - 1] =
        [LossReason::NoCheckpoint, LossReason::EvictedSlot, LossReason::EvictedRam, LossReason::EvictedSsd, LossReason::Differs, LossReason::Unknown];

    pub fn name(self) -> &'static str {
        match self {
            LossReason::NoCheckpoint => "no_checkpoint",
            LossReason::EvictedSlot => "evicted_slot",
            LossReason::EvictedRam => "evicted_ram",
            LossReason::EvictedSsd => "evicted_ssd",
            LossReason::Differs => "differs",
            LossReason::Unknown => "unknown",
            LossReason::NeverSeen => "never_seen",
        }
    }
}

/// The tokens of a prompt that were read, by why. The last token of a prompt is always computed and never counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheLoss {
    /// The first position of the prompt that no cached text had when the request came, whether it could be resumed there
    /// or not.
    pub at: u64,
    /// By [`LossReason`].
    pub tokens: [u32; LossReason::COUNT],
}

impl CacheLoss {
    /// What cost the most tokens, of two alike the first of [`LossReason::ALL`]. New text is the reason only if there is no
    /// other.
    pub fn reason(&self) -> LossReason {
        let most = LossReason::LOST.into_iter().rev().max_by_key(|&r| self.tokens[r as usize]);
        most.filter(|&r| self.tokens[r as usize] > 0).unwrap_or(LossReason::NeverSeen)
    }

    /// The reason, the place and its tokens for the span; `None` for text that is all new.
    pub fn note(&self) -> Option<LossNote> {
        let reason = self.reason();
        (reason != LossReason::NeverSeen).then(|| LossNote { reason, at: self.at, tokens: self.tokens[reason as usize] as u64 })
    }

    pub(super) fn json(&self) -> String {
        let read = LossReason::ALL.into_iter().filter(|&r| self.tokens[r as usize] > 0);
        let tokens: Vec<String> = read.map(|r| format!("\"{}\":{}", r.name(), self.tokens[r as usize])).collect();
        format!("{{\"reason\":\"{}\",\"at\":{},\"tokens\":{{{}}}}}", self.reason().name(), self.at, tokens.join(","))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reason_is_what_cost_the_most_and_new_text_only_if_nothing_was_lost() {
        let of = |parts: &[(LossReason, u32)]| {
            let mut loss = CacheLoss { at: 960, tokens: [0; LossReason::COUNT] };
            parts.iter().for_each(|(r, n)| loss.tokens[*r as usize] = *n);
            loss
        };
        use LossReason::*;
        assert_eq!(of(&[(NoCheckpoint, 40), (NeverSeen, 5_000)]).reason(), NoCheckpoint);
        assert_eq!(of(&[(NoCheckpoint, 40), (Differs, 41)]).reason(), Differs);
        assert_eq!(of(&[(EvictedSlot, 40), (Unknown, 40)]).reason(), EvictedSlot);
        assert_eq!(of(&[(NeverSeen, 1)]).reason(), NeverSeen);
        assert!(LossReason::ALL.iter().enumerate().all(|(i, r)| *r as usize == i));
        let loss = of(&[(NoCheckpoint, 40), (NeverSeen, 5_000)]);
        assert_eq!(loss.note(), Some(LossNote { reason: NoCheckpoint, at: 960, tokens: 40 }));
        assert_eq!(of(&[(NeverSeen, 1)]).note(), None);
        assert_eq!(loss.json(), r#"{"reason":"no_checkpoint","at":960,"tokens":{"no_checkpoint":40,"never_seen":5000}}"#);
    }
}
