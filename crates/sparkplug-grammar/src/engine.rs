//! The sessions of this crate as constraints of the engine (feature `engine`): a request brings one as its
//! `GenerateRequest::constraint` (docs/V2_GRAMMAR_CONSTRAINED.md §7.2).
use sparkplug_core::constraint::Constraint;
use sparkplug_core::ids::TokenId;

use crate::{AnswerSession, SpecGrammarSession};

macro_rules! constraint {
    ($session:ident) => {
        impl Constraint for $session {
            fn masks(&mut self, drafts: &[TokenId], masks: &mut [u64]) {
                self.mask_chain(drafts, masks);
            }

            fn draft(&mut self, drafts: &mut [TokenId], len: usize) -> usize {
                let follow = self.check_chain(&drafts[..len]);
                self.fast_forward(drafts, follow)
            }

            /// By the tokens alone. What is certain behind them is asked of every alternative of the schema, byte
            /// by byte, and of these there can be thousands.
            fn allowed(&mut self, tokens: &[TokenId]) -> usize {
                self.check_chain(tokens)
            }

            /// The engine emits only what was allowed. If one of them cannot come here it has gone wrong, and what
            /// follows is not what the request was promised. Then nothing is allowed any more: the request ends
            /// with an error, and the others go on.
            fn commit(&mut self, emitted: &[TokenId]) {
                let taken = $session::commit(self, emitted);
                if !taken {
                    self.close();
                }
                debug_assert!(taken, "the engine emitted {emitted:?}, which cannot come here");
            }

            fn boxed(&self) -> Box<dyn Constraint> {
                Box::new(self.clone())
            }
        }
    };
}

constraint!(AnswerSession);
constraint!(SpecGrammarSession);
