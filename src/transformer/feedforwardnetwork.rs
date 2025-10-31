use ndarray::{Array2, Array3, s};

pub struct FeedForwardNetwork {
    w1: Array2<f32>,
    w2: Array2<f32>,
}

impl FeedForwardNetwork {
    pub fn from_weights(w1: Array2<f32>, w2: Array2<f32>) -> Self {
        Self { w1, w2 }
    }

    pub fn forward(&self, x: &Array3<f32>) -> Result<Array3<f32>, Box<dyn std::error::Error>> {
        let (batch_size, seq_len, embed_dim) = x.dim();
        let hidden_dim = self.w1.ncols();

        let mut hidden = Array3::zeros((batch_size, seq_len, hidden_dim));
        for b in 0..batch_size {
            let x_batch = x.slice(s![b, .., ..]);
            let result = x_batch.dot(&self.w1);
            hidden.slice_mut(s![b, .., ..]).assign(&result);
        }

        let activated = hidden.mapv(|x| self.gelu(x));

        let mut output = Array3::zeros((batch_size, seq_len, embed_dim));
        for b in 0..batch_size {
            let activated_batch = activated.slice(s![b, .., ..]);
            let result = activated_batch.dot(&self.w2);
            output.slice_mut(s![b, .., ..]).assign(&result);
        }

        Ok(output)
    }

    fn gelu(&self, x: f32) -> f32 {
        let cdf = 0.5 * (1.0 + ((std::f32::consts::PI / 2.0).sqrt() * (x + 0.044715 * x.powi(3))).tanh());
        x * cdf
    }
}