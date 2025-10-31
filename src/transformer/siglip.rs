use std::fs;
use safetensors::SafeTensors;
use ndarray::{Array1, Array2, Array3, Array4, s};
use crate::transformer::{LayerNorm, FeedForwardNetwork, MultiHeadAttention};

pub struct SIGLIP {
    vision_model: VisionModel,
    text_model: TextModel,
}

pub struct VisionModel {
    embed_dim: usize,
    num_heads: usize,
    hidden_dim: usize,
    num_layers: usize,
    patch_embed: Array2<f32>,
    pos_embed: Array2<f32>,
    layers: Vec<TransformerBlock>,
    ln_final: LayerNorm,
}

pub struct TextModel {
    embed_dim: usize,
    num_heads: usize,
    hidden_dim: usize,
    num_layers: usize,
    vocab_size: usize,
    token_embed: Array2<f32>,
    pos_embed: Array2<f32>,
    layers: Vec<TransformerBlock>,
    ln_final: LayerNorm,
}

pub struct TransformerBlock {
    ln1: LayerNorm,
    attention: MultiHeadAttention,
    ln2: LayerNorm,
    ffn: FeedForwardNetwork,
}

impl SIGLIP {
    pub fn load_from_safetensors(
        model_path: &str,
        config_path: &str,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let data = fs::read(model_path)?;
        let tensors = SafeTensors::deserialize(&data)?;
        let config: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(config_path)?)?;

        let vision_config = &config["vision_config"];
        let text_config = &config["text_config"];

        let vision_model = VisionModel::load(&tensors, vision_config)?;
        let text_model = TextModel::load(&tensors, text_config)?;

        Ok(Self {
            vision_model,
            text_model
        })
    }

    pub fn encode_image(&self, x: &Array4<f32>) -> Result<Array2<f32>, Box<dyn std::error::Error>> {
        self.vision_model.forward(x)
    }

    pub fn encode_text(&self, input_ids: &Array2<i32>) -> Result<Array2<f32>, Box<dyn std::error::Error>> {
        self.text_model.forward(input_ids)
    }

    pub fn similarity(&self, image_features: &Array2<f32>, text_features: &Array2<f32>) -> Result<Array2<f32>, Box<dyn std::error::Error>> {
        let (img_batch, img_dim) = image_features.dim();
        let (txt_batch, txt_dim) = text_features.dim();
        
        assert_eq!(img_dim, txt_dim, "Image and text feature dimensions must match");

        let mut similarities = Array2::zeros((img_batch, txt_batch));

        for i in 0..img_batch {
            for j in 0..txt_batch {
                let img_vec = image_features.slice(s![i, ..]);
                let txt_vec = text_features.slice(s![j, ..]);

                let dot_product: f32 = img_vec.iter().zip(txt_vec.iter()).map(|(a, b)| a * b).sum();
                let img_norm = (img_vec.iter().map(|x| x * x).sum::<f32>()).sqrt();
                let txt_norm = (txt_vec.iter().map(|x| x * x).sum::<f32>()).sqrt();

                similarities[[i, j]] = dot_product / (img_norm * txt_norm + 1e-8);
            }
        }

        Ok(similarities)
    }
}

impl VisionModel {
    fn load(tensors: &SafeTensors, config: &serde_json::Value) -> Result<Self, Box<dyn std::error::Error>> {
        let embed_dim = config["hidden_size"].as_u64().unwrap_or(768) as usize;
        let num_heads = config["num_attention_heads"].as_u64().unwrap_or(12) as usize;
        let num_layers = config["num_hidden_layers"].as_u64().unwrap_or(12) as usize;
        let hidden_dim = config["intermediate_size"].as_u64().unwrap_or(3072) as usize;

        let patch_embed_4d = Self::load_4d_tensor(tensors, "vision_model.embeddings.patch_embedding.weight")?;
        let (out_c, in_c, kh, kw) = patch_embed_4d.dim();
        let patch_embed = patch_embed_4d.into_shape_with_order((out_c, in_c * kh * kw))?;

        let pos_embed = Self::load_2d_tensor(tensors, "vision_model.embeddings.position_embedding.weight")?;

        let ln_final = LayerNorm::new(
            Self::load_1d_to_2d(tensors, "vision_model.post_layernorm.weight")?,
            Self::load_1d_to_2d(tensors, "vision_model.post_layernorm.bias")?,
            1e-5,
        );

        let mut layers = Vec::new();
        for i in 0..num_layers {
            let prefix = format!("vision_model.encoder.layers.{}", i);

            let ln1 = LayerNorm::new(
                Self::load_1d_to_2d(tensors, &format!("{}.layer_norm1.weight", prefix))?,
                Self::load_1d_to_2d(tensors, &format!("{}.layer_norm1.bias", prefix))?,
                1e-5,
            );

            let q_proj = Self::load_2d_tensor(tensors, &format!("{}.self_attn.q_proj.weight", prefix))?;
            let k_proj = Self::load_2d_tensor(tensors, &format!("{}.self_attn.k_proj.weight", prefix))?;
            let v_proj = Self::load_2d_tensor(tensors, &format!("{}.self_attn.v_proj.weight", prefix))?;
            let out_proj = Self::load_2d_tensor(tensors, &format!("{}.self_attn.out_proj.weight", prefix))?;
            let attention = MultiHeadAttention::from_weights(embed_dim, num_heads, q_proj, k_proj, v_proj, out_proj);

            let ln2 = LayerNorm::new(
                Self::load_1d_to_2d(tensors, &format!("{}.layer_norm2.weight", prefix))?,
                Self::load_1d_to_2d(tensors, &format!("{}.layer_norm2.bias", prefix))?,
                1e-5,
            );

            let fc1 = Self::load_2d_tensor(tensors, &format!("{}.mlp.fc1.weight", prefix))?;
            let fc2 = Self::load_2d_tensor(tensors, &format!("{}.mlp.fc2.weight", prefix))?;
            let ffn = FeedForwardNetwork::from_weights(fc1, fc2);

            layers.push(TransformerBlock { ln1, attention, ln2, ffn });
        }

        Ok(Self {
            embed_dim, num_heads, hidden_dim, num_layers,
            patch_embed, pos_embed, layers, ln_final,
        })
    }

    pub fn forward(&self, x: &Array4<f32>) -> Result<Array2<f32>, Box<dyn std::error::Error>> {
        let (batch_size, _, height, width) = x.dim();
        let num_patches = (height / 16) * (width / 16);

        let mut patches = Array3::zeros((batch_size, num_patches, self.embed_dim));

        for b in 0..batch_size {
            let mut idx = 0;
            for ph in 0..(height / 16) {
                for pw in 0..(width / 16) {
                    let h_start = ph * 16;
                    let w_start = pw * 16;
                    let mut patch = vec![0.0; 3 * 16 * 16];
                    let mut i = 0;
                    for c in 0..3 {
                        for h in h_start..h_start + 16 {
                            for w in w_start..w_start + 16 {
                                patch[i] = x[[b, c, h, w]];
                                i += 1;
                            }
                        }
                    }
                    let pv = Array2::from_shape_vec((1, 3 * 16 * 16), patch)?;
                    let emb = pv.dot(&self.patch_embed);
                    patches.slice_mut(s![b, idx, ..]).assign(&emb.slice(s![0, ..]));
                    idx += 1;
                }
            }
        }

        let mut hidden = patches;
        for block in &self.layers {
            let ln1_out = block.ln1.forward(&hidden)?;
            let attn_out = block.attention.forward(&ln1_out)?;
            hidden = &hidden + &attn_out;

            let ln2_out = block.ln2.forward(&hidden)?;
            let ffn_out = block.ffn.forward(&ln2_out)?;
            hidden = &hidden + &ffn_out;
        }

        let final_out = self.ln_final.forward(&hidden)?;
        let mut output = Array2::zeros((batch_size, self.embed_dim));
        for b in 0..batch_size {
            output.slice_mut(s![b, ..]).assign(&final_out.slice(s![b, 0, ..]));
        }
        Ok(output)
    }

    fn bytes_to_f32(data: &[u8]) -> Vec<f32> {
        data.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn load_1d_tensor(t: &SafeTensors, n: &str) -> Result<Array1<f32>, Box<dyn std::error::Error>> {
        let v = t.tensor(n)?;
        Ok(Array1::from_vec(Self::bytes_to_f32(v.data())))
    }

    fn load_1d_to_2d(t: &SafeTensors, n: &str) -> Result<Array2<f32>, Box<dyn std::error::Error>> {
        let a = Self::load_1d_tensor(t, n)?;
        let len = a.len();
        Ok(a.into_shape_with_order((1, len))?)
    }

    fn load_2d_tensor(t: &SafeTensors, n: &str) -> Result<Array2<f32>, Box<dyn std::error::Error>> {
        let v = t.tensor(n)?;
        let s = v.shape();
        let arr = Array2::from_shape_vec((s[0], s[1]), Self::bytes_to_f32(v.data()))?;
        Ok(arr.t().to_owned())
    }

    fn load_4d_tensor(t: &SafeTensors, n: &str) -> Result<Array4<f32>, Box<dyn std::error::Error>> {
        let v = t.tensor(n)?;
        let s = v.shape();
        Ok(Array4::from_shape_vec((s[0], s[1], s[2], s[3]), Self::bytes_to_f32(v.data()))?)
    }
}

impl TextModel {
    fn load(tensors: &SafeTensors, config: &serde_json::Value) -> Result<Self, Box<dyn std::error::Error>> {
        let embed_dim = config["hidden_size"].as_u64().unwrap_or(768) as usize;
        let num_heads = config["num_attention_heads"].as_u64().unwrap_or(12) as usize;
        let num_layers = config["num_hidden_layers"].as_u64().unwrap_or(12) as usize;
        let hidden_dim = config["intermediate_size"].as_u64().unwrap_or(3072) as usize;
        let vocab_size = config["vocab_size"].as_u64().unwrap_or(32000) as usize;

        let token_embed_raw = Self::load_2d_tensor(tensors, "text_model.embeddings.token_embedding.weight")?;
        let token_embed = token_embed_raw.t().to_owned();
        
        let pos_embed_raw = Self::load_2d_tensor(tensors, "text_model.embeddings.position_embedding.weight")?;
        let pos_embed = pos_embed_raw.t().to_owned();

        let ln_final = LayerNorm::new(
            Self::load_1d_to_2d(tensors, "text_model.final_layer_norm.weight")?,
            Self::load_1d_to_2d(tensors, "text_model.final_layer_norm.bias")?,
            1e-5,
        );

        let mut layers = Vec::new();
        for i in 0..num_layers {
            let prefix = format!("text_model.encoder.layers.{}", i);

            let ln1 = LayerNorm::new(
                Self::load_1d_to_2d(tensors, &format!("{}.layer_norm1.weight", prefix))?,
                Self::load_1d_to_2d(tensors, &format!("{}.layer_norm1.bias", prefix))?,
                1e-5,
            );

            let q_proj = Self::load_2d_tensor(tensors, &format!("{}.self_attn.q_proj.weight", prefix))?;
            let k_proj = Self::load_2d_tensor(tensors, &format!("{}.self_attn.k_proj.weight", prefix))?;
            let v_proj = Self::load_2d_tensor(tensors, &format!("{}.self_attn.v_proj.weight", prefix))?;
            let out_proj = Self::load_2d_tensor(tensors, &format!("{}.self_attn.out_proj.weight", prefix))?;
            let attention = MultiHeadAttention::from_weights(embed_dim, num_heads, q_proj, k_proj, v_proj, out_proj);

            let ln2 = LayerNorm::new(
                Self::load_1d_to_2d(tensors, &format!("{}.layer_norm2.weight", prefix))?,
                Self::load_1d_to_2d(tensors, &format!("{}.layer_norm2.bias", prefix))?,
                1e-5,
            );

            let fc1 = Self::load_2d_tensor(tensors, &format!("{}.mlp.fc1.weight", prefix))?;
            let fc2 = Self::load_2d_tensor(tensors, &format!("{}.mlp.fc2.weight", prefix))?;
            let ffn = FeedForwardNetwork::from_weights(fc1, fc2);

            layers.push(TransformerBlock { ln1, attention, ln2, ffn });
        }

        Ok(Self {
            embed_dim, num_heads, hidden_dim, num_layers, vocab_size,
            token_embed, pos_embed, layers, ln_final,
        })
    }

    pub fn forward(&self, input_ids: &Array2<i32>) -> Result<Array2<f32>, Box<dyn std::error::Error>> {
        let (batch_size, seq_len) = input_ids.dim();

        let mut embeddings = Array3::zeros((batch_size, seq_len, self.embed_dim));
        for b in 0..batch_size {
            for s in 0..seq_len {
                let token_id = input_ids[[b, s]] as usize;
                if token_id < self.vocab_size {
                    let emb_row = self.token_embed.slice(s![token_id, ..]);
                    embeddings.slice_mut(s![b, s, ..])
                        .assign(&emb_row);
                }
            }
        }

        let max_pos = self.pos_embed.nrows();
        for b in 0..batch_size {
            for s in 0..seq_len {
                let pos_idx = s.min(max_pos - 1);
                let pos_vec = self.pos_embed.slice(s![pos_idx, ..]);
                for d in 0..self.embed_dim {
                    embeddings[[b, s, d]] += pos_vec[d];
                }
            }
        }

        let mut hidden = embeddings;
        for block in &self.layers {
            let ln1_out = block.ln1.forward(&hidden)?;
            let attn_out = block.attention.forward(&ln1_out)?;
            hidden = &hidden + &attn_out;

            let ln2_out = block.ln2.forward(&hidden)?;
            let ffn_out = block.ffn.forward(&ln2_out)?;
            hidden = &hidden + &ffn_out;
        }

        let final_out = self.ln_final.forward(&hidden)?;
        
        let mut output = Array2::zeros((batch_size, self.embed_dim));
        for b in 0..batch_size {
            let final_token = final_out.slice(s![b, seq_len - 1, ..]);
            for d in 0..self.embed_dim {
                output[[b, d]] = final_token[d];
            }
        }
        Ok(output)
    }

    fn bytes_to_f32(data: &[u8]) -> Vec<f32> {
        data.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn load_1d_tensor(t: &SafeTensors, n: &str) -> Result<Array1<f32>, Box<dyn std::error::Error>> {
        let v = t.tensor(n)?;
        Ok(Array1::from_vec(Self::bytes_to_f32(v.data())))
    }

    fn load_1d_to_2d(t: &SafeTensors, n: &str) -> Result<Array2<f32>, Box<dyn std::error::Error>> {
        let a = Self::load_1d_tensor(t, n)?;
        let len = a.len();
        Ok(a.into_shape_with_order((1, len))?)
    }

    fn load_2d_tensor(t: &SafeTensors, n: &str) -> Result<Array2<f32>, Box<dyn std::error::Error>> {
        let v = t.tensor(n)?;
        let s = v.shape();
        let arr = Array2::from_shape_vec((s[0], s[1]), Self::bytes_to_f32(v.data()))?;
        Ok(arr.t().to_owned())
    }
}