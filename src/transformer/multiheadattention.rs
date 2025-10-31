use ndarray::{Array2, Array3, s};

pub struct MultiHeadAttention {
    embed_dim: usize,
    num_heads: usize,
    w_q: Array2<f32>,
    w_k: Array2<f32>,
    w_v: Array2<f32>,
    w_out: Array2<f32>,
}

impl MultiHeadAttention {
    pub fn from_weights(
        embed_dim: usize,
        num_heads: usize,
        w_q: Array2<f32>,
        w_k: Array2<f32>,
        w_v: Array2<f32>,
        w_out: Array2<f32>,
    ) -> Self {
        assert_eq!(embed_dim % num_heads, 0, "embed_dim must be divisible by num_heads");
        Self { embed_dim, num_heads, w_q, w_k, w_v, w_out }
    }

    pub fn forward(&self, x: &Array3<f32>) -> Result<Array3<f32>, Box<dyn std::error::Error>> {
        let (batch_size, seq_len, embed_dim) = x.dim();
        let head_dim = embed_dim / self.num_heads;

        let q = self.linear_transform(x, &self.w_q, batch_size, seq_len)?;
        let k = self.linear_transform(x, &self.w_k, batch_size, seq_len)?;
        let v = self.linear_transform(x, &self.w_v, batch_size, seq_len)?;

        let q_heads = self.reshape_heads(&q, batch_size, seq_len, head_dim);
        let k_heads = self.reshape_heads(&k, batch_size, seq_len, head_dim);
        let v_heads = self.reshape_heads(&v, batch_size, seq_len, head_dim);

        let mut output = Array3::zeros((batch_size, seq_len, embed_dim));

        for b in 0..batch_size {
            for h in 0..self.num_heads {
                let q_h = q_heads[b][h].clone();
                let k_h = k_heads[b][h].clone();
                let v_h = v_heads[b][h].clone();

                let scores = q_h.dot(&k_h.t()) / (head_dim as f32).sqrt();
                let weights = self.softmax(&scores);
                let head_out = weights.dot(&v_h);

                for i in 0..seq_len {
                    for d in 0..head_dim {
                        output[[b, i, h * head_dim + d]] = head_out[[i, d]];
                    }
                }
            }
        }

        let final_output = self.linear_transform(&output, &self.w_out, batch_size, seq_len)?;
        Ok(final_output)
    }

    fn linear_transform(
        &self,
        x: &Array3<f32>,
        w: &Array2<f32>,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<Array3<f32>, Box<dyn std::error::Error>> {
        let mut output = Array3::zeros((batch_size, seq_len, self.embed_dim));

        for b in 0..batch_size {
            let x_batch = x.slice(s![b, .., ..]);
            let result = x_batch.dot(w);
            output.slice_mut(s![b, .., ..]).assign(&result);
        }

        Ok(output)
    }

    fn reshape_heads(
        &self,
        x: &Array3<f32>,
        batch_size: usize,
        seq_len: usize,
        head_dim: usize,
    ) -> Vec<Vec<Array2<f32>>> {
        let mut heads = Vec::new();

        for b in 0..batch_size {
            let mut batch_heads = Vec::new();
            let batch_data = x.slice(s![b, .., ..]);

            for h in 0..self.num_heads {
                let start = h * head_dim;
                let end = (h + 1) * head_dim;
                let head = batch_data.slice(s![0..seq_len, start..end]).to_owned();
                batch_heads.push(head);
            }

            heads.push(batch_heads);
        }

        heads
    }

    fn softmax(&self, x: &Array2<f32>) -> Array2<f32> {
        let (rows, cols) = x.dim();
        let mut output = Array2::zeros((rows, cols));

        for i in 0..rows {
            let row = x.row(i);
            let max_val = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));

            let mut sum_exp = 0.0f32;
            let mut exp_vals = vec![0.0f32; cols];

            for j in 0..cols {
                let exp_val = (row[j] - max_val).exp();
                exp_vals[j] = exp_val;
                sum_exp += exp_val;
            }

            for j in 0..cols {
                output[[i, j]] = exp_vals[j] / sum_exp;
            }
        }

        output
    }
}