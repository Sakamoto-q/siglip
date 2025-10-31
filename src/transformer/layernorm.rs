use ndarray::{Array2, Array3, s};

pub struct LayerNorm {
    gamma: Array2<f32>,
    beta: Array2<f32>,
    eps: f32,
}

impl LayerNorm {
    pub fn new(gamma: Array2<f32>, beta: Array2<f32>, eps: f32) -> Self {
        Self { gamma, beta, eps }
    }

    pub fn forward(&self, x: &Array3<f32>) -> Result<Array3<f32>, Box<dyn std::error::Error>> {
        let (batch_size, seq_len, embed_dim) = x.dim();
        let mut output = Array3::zeros((batch_size, seq_len, embed_dim));

        for b in 0..batch_size {
            for s in 0..seq_len {
                let x_row = x.slice(s![b, s, ..]);
                let mean = x_row.mean().unwrap_or(0.0);
                let variance = x_row.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / embed_dim as f32;
                let std_dev = (variance + self.eps).sqrt();

                let gamma_row = self.gamma.slice(s![0, ..]);
                let beta_row = self.beta.slice(s![0, ..]);

                for d in 0..embed_dim {
                    output[[b, s, d]] = gamma_row[d] * (x_row[d] - mean) / std_dev + beta_row[d];
                }
            }
        }

        Ok(output)
    }
}