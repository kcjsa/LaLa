use std::collections::BTreeMap;

const BYTE_VOCAB_SIZE: usize = 256;

#[derive(Clone, Debug)]
pub struct ByteBpeTokenizer {
    pub(crate) merges: Vec<(u16, u16)>,
    pub(crate) pieces: Vec<Vec<u8>>,
    valid_utf8_pieces: Vec<bool>,
    pub(crate) has_eos: bool,
}

impl Default for ByteBpeTokenizer {
    fn default() -> Self {
        let pieces = (0..BYTE_VOCAB_SIZE)
            .map(|byte| vec![byte as u8])
            .collect::<Vec<_>>();
        Self {
            merges: Vec::new(),
            valid_utf8_pieces: pieces
                .iter()
                .map(|piece| std::str::from_utf8(piece).is_ok())
                .collect(),
            pieces,
            has_eos: false,
        }
    }
}

impl ByteBpeTokenizer {
    pub(crate) fn from_checkpoint_parts(
        merges: Vec<(u16, u16)>,
        pieces: Vec<Vec<u8>>,
        has_eos: bool,
    ) -> Self {
        let valid_utf8_pieces = pieces
            .iter()
            .map(|piece| std::str::from_utf8(piece).is_ok())
            .collect();
        Self {
            merges,
            pieces,
            valid_utf8_pieces,
            has_eos,
        }
    }

    pub fn train(
        corpus: &str,
        target_vocab_size: usize,
        max_documents: Option<usize>,
        max_bytes_per_document: Option<usize>,
    ) -> Self {
        Self::train_seeded(
            corpus,
            target_vocab_size,
            max_documents,
            max_bytes_per_document,
            1,
        )
    }

    pub fn train_seeded(
        corpus: &str,
        target_vocab_size: usize,
        max_documents: Option<usize>,
        max_bytes_per_document: Option<usize>,
        seed: u64,
    ) -> Self {
        let mut tokenizer = Self::default();
        tokenizer.has_eos = true;
        let mut documents: Vec<Vec<u16>> =
            crate::select_documents(corpus, max_documents, max_bytes_per_document, seed)
                .iter()
                .map(|document| {
                    document
                        .as_bytes()
                        .iter()
                        .map(|byte| *byte as u16)
                        .collect()
                })
                .collect();
        let target_vocab_size = target_vocab_size
            .clamp(BYTE_VOCAB_SIZE, crate::VOCAB_SIZE)
            .saturating_sub(1)
            .max(BYTE_VOCAB_SIZE);

        while tokenizer.pieces.len() < target_vocab_size {
            let mut pair_counts = BTreeMap::<(u16, u16), usize>::new();
            for document in &documents {
                for pair in document.windows(2) {
                    *pair_counts.entry((pair[0], pair[1])).or_default() += 1;
                }
            }

            let Some((pair, count)) = pair_counts.into_iter().max_by(
                |(left_pair, left_count), (right_pair, right_count)| {
                    left_count
                        .cmp(right_count)
                        .then_with(|| left_pair.cmp(right_pair))
                },
            ) else {
                break;
            };
            if count < 2 {
                break;
            }

            let new_token = tokenizer.pieces.len() as u16;
            let mut piece = tokenizer.pieces[pair.0 as usize].clone();
            piece.extend_from_slice(&tokenizer.pieces[pair.1 as usize]);
            let is_valid_utf8 = std::str::from_utf8(&piece).is_ok();
            tokenizer.pieces.push(piece);
            tokenizer.valid_utf8_pieces.push(is_valid_utf8);
            tokenizer.merges.push(pair);

            for document in &mut documents {
                let mut merged = Vec::with_capacity(document.len());
                let mut index = 0;
                while index < document.len() {
                    if index + 1 < document.len() && (document[index], document[index + 1]) == pair
                    {
                        merged.push(new_token);
                        index += 2;
                    } else {
                        merged.push(document[index]);
                        index += 1;
                    }
                }
                *document = merged;
            }
        }

        tokenizer
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut tokens: Vec<u16> = text.as_bytes().iter().map(|byte| *byte as u16).collect();
        for (merge_index, pair) in self.merges.iter().enumerate() {
            let new_token = (BYTE_VOCAB_SIZE + merge_index) as u16;
            let mut merged = Vec::with_capacity(tokens.len());
            let mut index = 0;
            while index < tokens.len() {
                if index + 1 < tokens.len() && (tokens[index], tokens[index + 1]) == *pair {
                    merged.push(new_token);
                    index += 2;
                } else {
                    merged.push(tokens[index]);
                    index += 1;
                }
            }
            tokens = merged;
        }
        tokens.into_iter().map(usize::from).collect()
    }

    pub fn decode(&self, tokens: &[usize]) -> String {
        let mut bytes = Vec::new();
        for token in tokens {
            if self.eos_id() == Some(*token) {
                continue;
            }
            assert!(
                *token < self.pieces.len(),
                "token is outside the tokenizer vocabulary"
            );
            bytes.extend_from_slice(&self.pieces[*token]);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len() + usize::from(self.has_eos)
    }

    pub fn is_valid_utf8_piece(&self, token: usize) -> bool {
        self.valid_utf8_pieces.get(token).copied().unwrap_or(false)
    }

    pub fn eos_id(&self) -> Option<usize> {
        self.has_eos.then_some(self.pieces.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_merges_and_round_trips_japanese() {
        let corpus = "こんにちはこんにちは\n\nこんにちはこんにちは";
        let tokenizer = ByteBpeTokenizer::train(corpus, 512, None, None);
        let text = "こんにちは！";
        let tokens = tokenizer.encode(text);

        assert!(tokenizer.vocab_size() > BYTE_VOCAB_SIZE);
        assert!(tokens.len() < text.len());
        assert_eq!(tokenizer.decode(&tokens), text);
    }

    #[test]
    fn unseen_text_uses_base_byte_tokens() {
        let tokenizer = ByteBpeTokenizer::train("ああああ", 512, None, None);
        let text = "未知";

        assert_eq!(tokenizer.decode(&tokenizer.encode(text)), text);
    }

    #[test]
    fn eos_is_a_special_token_outside_encoded_text() {
        let tokenizer = ByteBpeTokenizer::train("お話です。", 512, None, None);
        let tokens = tokenizer.encode("お話です。");
        let eos = tokenizer.eos_id().unwrap();

        assert_eq!(eos + 1, tokenizer.vocab_size());
        assert!(!tokens.contains(&eos));
        assert_eq!(
            tokenizer.decode(&[tokens.as_slice(), &[eos]].concat()),
            "お話です。"
        );
    }

    #[test]
    fn caches_utf8_piece_validity_for_every_token() {
        let tokenizer = ByteBpeTokenizer::train("こんにちは！", 512, None, None);

        assert!(tokenizer.is_valid_utf8_piece(b'a' as usize));
        assert!(!tokenizer.is_valid_utf8_piece(0x80));
        for token in 0..tokenizer.pieces.len() {
            assert_eq!(
                tokenizer.is_valid_utf8_piece(token),
                std::str::from_utf8(&tokenizer.pieces[token]).is_ok()
            );
        }
        assert!(!tokenizer.is_valid_utf8_piece(tokenizer.vocab_size()));
    }
}
