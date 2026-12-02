use ndarray::Array;
use rustyml::prelude::neural_network::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let x = Array::ones((4, 8)).into_dyn();
    let y = Array::ones((4, 2)).into_dyn();

    let mut builder = GraphBuilder::new();
    let input = builder.input(Shape::known(x.shape()));
    let hidden = builder.add(
        Dense::new(8, Activation::ReLU)?.with_random_state(7),
        &[input],
    );
    let sum = builder.add(Add::new(), &[input, hidden]);
    let output = builder.add(
        Dense::new(2, Activation::Linear)?.with_random_state(8),
        &[sum],
    );
    let mut model = builder.build(&[output])?;

    model.compile(SGD::new(0.01, 0.0, false, 0.0)?, MeanSquaredError::new());
    let initial_loss = model.evaluate(&[&x], &[&y])?;
    let history = model.fit(&[&x], &[&y], 10)?;
    let final_loss = model.evaluate(&[&x], &[&y])?;
    let predictions = model.predict(&[&x])?;

    assert!(final_loss < initial_loss);
    assert_eq!(predictions[0].shape(), &[4, 2]);
    println!("epochs: {}", history.loss().len());
    println!("loss decreased: {}", final_loss < initial_loss);
    println!("prediction shape: {:?}", predictions[0].shape());
    Ok(())
}
