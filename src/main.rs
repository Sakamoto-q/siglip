mod processor;
mod transformer;

use transformer::SIGLIP;
use processor::{TextProcessor, ImageProcessor};

use std::error::Error;
use std::time::Instant;

fn main() -> Result<(), Box<dyn Error>> {
    let tokenizer = TextProcessor::new("siglip-patch16-224/tokenizer.json", 64)?;

    let model = SIGLIP::load_from_safetensors(
        "siglip-patch16-224/model.safetensors",
        "siglip-patch16-224/config.json",
    )?;

    let image_descriptions = vec![
        ("3360734-2.jpg".to_string(), "cat".to_string()),
    ];

    for (image_path, description) in image_descriptions {
        let image_start = Instant::now();
        let image_vec = ImageProcessor::encode(&model, &image_path, 224, 224)?;
        println!("Image Vec ({:.3?}): {:?}", image_start.elapsed(), &image_vec[..10]);

        let text_start = Instant::now();
        let text_vec = tokenizer.encode(&model, &description)?;
        println!("Text Vec  ({:.3?}): {:?}", text_start.elapsed(), &text_vec[..10]);
    }

    Ok(())
}
