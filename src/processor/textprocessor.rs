use ndarray::{Array2};
use std::error::Error;
use tokenizers::Tokenizer;
use crate::transformer::SIGLIP;

pub struct TextProcessor {
    tokenizer: Tokenizer,
    max_len: usize,
}

impl TextProcessor {
    pub fn new(tokenizer_path: &str, max_len: usize) -> Result<Self, Box<dyn Error>> {
        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| format!("Tokenizer load error: {}", e))?;
        Ok(Self { tokenizer, max_len })
    }

    fn tokenize(&self, text: &str) -> Result<Array2<i32>, Box<dyn Error>> {
        let encoding = self.tokenizer.encode(text, true)
            .map_err(|e| format!("Tokenize error: {}", e))?;
        let tokens = encoding.get_ids();
        let mut token_ids = vec![0i32; self.max_len];
        for (i, &token) in tokens.iter().enumerate().take(self.max_len) {
            token_ids[i] = token as i32;
        }
        Ok(Array2::from_shape_vec((1, self.max_len), token_ids)?)
    }

    pub fn encode(&self, model: &SIGLIP, text: &str) -> Result<Vec<f32>, Box<dyn Error>> {
        let text_ids = self.tokenize(text)?;
        let text_features = model.encode_text(&text_ids)?;
        Ok(text_features.row(0).to_vec())
    }
}