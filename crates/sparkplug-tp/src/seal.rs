//! The seal on a message between two ranks: with it the receiver refuses values that are not what was
//! sent, and those of a peer that no longer computes the same as it does.
//!
//! Both faults are silent without it. A transport sees to it that the flag comes behind the payload; what
//! the payload holds it does not know. And the sum of two halves that do not belong together is a number
//! like any other: the generation goes on, with other tokens.
//!
//! - **Damaged**: a flipped bit, or a payload of which a part or all is still that of an earlier message,
//!   behind a flag that is right. Whether a kernel that sees the flag of a network adapter also sees all of
//!   the payload is open until gate G-T0 (ADR-009, question 3).
//! - **Diverged**: ADR-009 has both ranks run the router, the indexer and the sampler, each for itself, and
//!   relies on them to continue from identical bits. A follower that was given another prompt, or whose
//!   router takes another expert at a near-tie, sends partial sums that fit nothing the leader has.
//!
//! A seal is [`WORDS`] words behind the values, as FP32 bit patterns like the rest of the message:
//!
//! ```text
//! [ values ][ witness, 2 words ][ checksum, 2 words ]
//! ```
//!
//! - The **checksum** is the [`digest`] of all words in front of it. It starts from the flag value, so an
//!   earlier message of the mailbox does not pass for this one, however whole it is.
//! - The **witness** ([`Witness`]) is a digest of what the sender has computed that its peer must have
//!   computed too. The receiver holds it to its own.
//!
//! The checksum is looked at first, so [`TpError::Damaged`] speaks of the link and [`TpError::Diverged`] of
//! the ranks. Neither shows a partial sum that its rank has computed wrongly: both ranks add the same wrong
//! values and stay in step. And a seal keeps nobody out who wants to forge one.
use crate::rankops::Rng;
use crate::TpError;

/// What a seal adds to a message, in 32-bit words.
pub const WORDS: usize = 4;

/// The bit patterns of `values`.
pub fn bits(values: &[f32]) -> impl Iterator<Item = u32> + '_ {
    values.iter().map(|v| v.to_bits())
}

/// A sum over `words`. Each is mixed with its place by a function of 64 bits that is one to one, and the
/// results are added. So two runs that differ in one word never have the same sum, and two that differ in
/// more have it by chance, once in 2⁶⁴. The additions may come in any order: the threads of a kernel can
/// share them out.
pub fn digest(seed: u64, words: impl IntoIterator<Item = u32>) -> u64 {
    // One step of SplitMix64.
    let mix = |x: u64| Rng::new(x).next_u64();
    let start = mix(seed);
    words.into_iter().zip(0u64..).fold(start, |sum, (word, place)| sum.wrapping_add(mix(start ^ (place << 32 | word as u64))))
}

/// A digest of everything a rank has computed for itself that its peer must have computed too, in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Witness(u64);

impl Witness {
    pub fn fold(&mut self, words: impl IntoIterator<Item = u32>) {
        self.0 = digest(self.0, words);
    }
}

/// Puts the seal behind the values of message `seq`.
pub fn close(message: &mut Vec<f32>, seq: u64, witness: Witness) {
    message.extend(split(witness.0));
    let checksum = digest(seq, bits(message));
    message.extend(split(checksum));
}

/// The values of message `seq` on mailbox `channel` of rank `src`, if they are as rank `src` sent them and
/// its witness was `witness`.
pub fn open(message: &[f32], src: usize, channel: usize, seq: u64, witness: Witness) -> Result<&[f32], TpError> {
    let parts = message.split_last_chunk().and_then(|(front, checksum)| front.split_last_chunk().map(|(values, theirs)| (front, values, theirs, checksum)));
    match parts {
        Some((front, values, theirs, checksum)) if join(checksum) == digest(seq, bits(front)) => {
            if join(theirs) == witness.0 {
                Ok(values)
            } else {
                Err(TpError::Diverged { src, channel, seq })
            }
        }
        _ => Err(TpError::Damaged { src, channel, seq }),
    }
}

/// 64 bits as two words, the low one first.
fn split(value: u64) -> [f32; 2] {
    [value as u32, (value >> 32) as u32].map(f32::from_bits)
}

fn join(words: &[f32; 2]) -> u64 {
    let [low, high] = words.map(f32::to_bits);
    (high as u64) << 32 | low as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRC: usize = 1;
    const CHANNEL: usize = 5;
    const DAMAGED: fn(u64) -> Result<&'static [f32], TpError> = |seq| Err(TpError::Damaged { src: SRC, channel: CHANNEL, seq });

    fn witness(of: u32) -> Witness {
        let mut witness = Witness::default();
        witness.fold([of]);
        witness
    }

    /// A sealed message of `n` values with every kind of bit pattern, NaNs and subnormals included.
    fn sealed(n: u32, seq: u64, witness: Witness) -> Vec<f32> {
        let mut message: Vec<f32> = (0..n).map(|i| f32::from_bits((i ^ seq as u32).wrapping_mul(0x9E37_79B9) ^ i.rotate_left(13))).collect();
        close(&mut message, seq, witness);
        message
    }

    fn open(message: &[f32], seq: u64, witness: Witness) -> Result<&[f32], TpError> {
        super::open(message, SRC, CHANNEL, seq, witness)
    }

    /// Two builds have to agree on them, and so has a kernel that forms them.
    #[test]
    fn the_sums_are_these() {
        assert_eq!(digest(0, []), 0xe220_a839_7b1d_cdaf, "the first number of SplitMix64 from 0");
        let by_hand = |seed: u64, words: &[u32]| {
            let mix = |x: u64| {
                let x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let x = (x ^ x >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                let x = (x ^ x >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
                x ^ x >> 31
            };
            // From the last word to the first: the order is free.
            let terms = words.iter().enumerate().rev().map(|(i, &w)| mix(mix(seed) ^ ((i as u64) << 32 | w as u64)));
            terms.fold(mix(seed), u64::wrapping_add)
        };
        for words in [&[][..], &[0], &[0, 0], &[1, 2, 3], &[u32::MAX; 9]] {
            assert_eq!(digest(7, words.iter().copied()), by_hand(7, words), "{words:?}");
        }
        let mut message = vec![1.0, -2.5, 0.0];
        close(&mut message, 129, witness(3));
        assert_eq!(message[3..].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), [0x9bee_6230, 0xaa30_fe89, 0xddf2_482f, 0xf281_a3be]);
    }

    #[test]
    fn a_sealed_message_opens_bit_for_bit() {
        for n in [0, 1, 2, 63, 64, 65] {
            let message = sealed(n, 9, witness(1));
            assert_eq!(message.len(), n as usize + WORDS);
            assert!(open(&message, 9, witness(1)).unwrap().iter().zip(&message).all(|(a, b)| a.to_bits() == b.to_bits()), "{n} values");
            assert_eq!(open(&message, 9, witness(1)).unwrap().len(), n as usize);
        }
    }

    /// Any one word of a message, those of the seal included, in any one bit and in all of them.
    #[test]
    fn no_damage_to_one_word_goes_unseen() {
        let message = sealed(33, 4, witness(1));
        for at in 0..message.len() {
            for flip in (0..32).map(|bit| 1 << bit).chain([u32::MAX]) {
                let mut damaged = message.clone();
                damaged[at] = f32::from_bits(damaged[at].to_bits() ^ flip);
                // The words of the witness as well: that is damage, not another opinion.
                assert_eq!(open(&damaged, 4, witness(1)), DAMAGED(4), "word {at} ^ {flip:#x}");
            }
        }
    }

    /// The flag is right and the payload is not there yet, in part or at all: what is in its place is the
    /// message before, or nothing.
    #[test]
    fn a_torn_or_stale_message_is_damaged() {
        let (before, message) = (sealed(40, 7, witness(1)), sealed(40, 135, witness(1)));
        for old in [&before[..], &[0.0; 40 + WORDS]] {
            for arrived in 0..message.len() {
                let torn = [&message[..arrived], &old[arrived..]].concat();
                assert_eq!(open(&torn, 135, witness(1)), DAMAGED(135), "{arrived} words of the message");
                let torn = [&old[..arrived], &message[arrived..]].concat();
                assert_eq!(open(&torn, 135, witness(1)).is_ok(), arrived == 0, "all but {arrived} words of the message");
            }
        }
        // Two values that have changed places, and a message without room for a seal.
        let mut swapped = message.clone();
        swapped.swap(3, 30);
        assert_eq!(open(&swapped, 135, witness(1)), DAMAGED(135));
        for words in 0..WORDS {
            assert_eq!(open(&message[..words], 135, witness(1)), DAMAGED(135));
        }
    }

    #[test]
    fn a_peer_with_another_witness_has_diverged() {
        let message = sealed(16, 3, witness(1));
        assert_eq!(open(&message, 3, witness(2)), Err(TpError::Diverged { src: SRC, channel: CHANNEL, seq: 3 }));
        assert_eq!(open(&message, 3, Witness::default()), Err(TpError::Diverged { src: SRC, channel: CHANNEL, seq: 3 }));
        // A witness knows the order of what it was given, and where one part of it ends.
        let fold = |parts: &[&[u32]]| {
            let mut witness = Witness::default();
            parts.iter().for_each(|part| witness.fold(part.iter().copied()));
            witness
        };
        let all = [fold(&[&[1, 2], &[3]]), fold(&[&[1], &[2, 3]]), fold(&[&[3], &[1, 2]]), fold(&[&[1, 2, 3]]), fold(&[&[1, 2], &[3], &[]]), fold(&[])];
        for (i, a) in all.iter().enumerate() {
            assert!(all[i + 1..].iter().all(|b| a != b), "{i}");
        }
        assert_eq!(fold(&[&[1, 2], &[3]]), all[0]);
    }
}
