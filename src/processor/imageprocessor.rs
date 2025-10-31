use ndarray::{Array4};
use std::error::Error;
use crate::transformer::SIGLIP;

pub struct ImageProcessor;

impl ImageProcessor {
    fn load_image_as_tensor(path: &str, resize_width: u32, resize_height: u32) -> Result<Array4<f32>, Box<dyn Error>> {
        let img = image::open(path)?
            .resize_exact(resize_width, resize_height, image::imageops::FilterType::Lanczos3)
            .to_rgb8();
        let (w, h) = img.dimensions();
        let mut tensor = Array4::<f32>::zeros((1, 3, h as usize, w as usize));
        for (x, y, pixel) in img.enumerate_pixels() {
            for c in 0..3 {
                tensor[[0, c, y as usize, x as usize]] = pixel[c] as f32 / 255.0;
            }
        }
        Ok(tensor)
    }

    pub fn encode(model: &SIGLIP, path: &str, resize_width: u32, resize_height: u32) -> Result<Vec<f32>, Box<dyn Error>> {
        let tensor = Self::load_image_as_tensor(path, resize_width, resize_height)?;
        let image_features = model.encode_image(&tensor)?;
        Ok(image_features.row(0).to_vec())
    }
}