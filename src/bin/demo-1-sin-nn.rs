use burn::{
    backend::{Autodiff, NdArray},
    module::Module,
    nn::{Linear, LinearConfig},
    optim::{AdamConfig, GradientsParams, Optimizer},
    tensor::{Tensor, TensorData, activation, backend::Backend},
};
use plotters::prelude::*;
use std::f32::consts::PI;

type BackendImpl = NdArray<f32>;
type AutodiffBackend = Autodiff<BackendImpl>;

#[derive(Module, Debug)]
struct Model<B: Backend> {
    input: Linear<B>,
    output: Linear<B>,
}

impl<B: Backend> Model<B> {
    fn new(device: &B::Device) -> Self {
        Self {
            input: LinearConfig::new(1, 16).init(device),
            output: LinearConfig::new(16, 1).init(device),
        }
    }

    fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let hidden = activation::relu(self.input.forward(x));
        self.output.forward(hidden)
    }
}

fn generate_data(num_samples: usize) -> (Vec<f32>, Vec<f32>) {
    let mut x_values = Vec::with_capacity(num_samples);
    let mut y_values = Vec::with_capacity(num_samples);

    for index in 0..num_samples {
        let t = index as f32 / (num_samples.saturating_sub(1)) as f32;
        let x = -PI + 2.0 * PI * t;
        x_values.push(x);
        y_values.push(x.sin());
    }

    (x_values, y_values)
}

fn to_tensor<B: Backend>(values: &[f32], device: &B::Device) -> Tensor<B, 2> {
    let data = TensorData::new(values.to_vec(), [values.len(), 1]);
    Tensor::<B, 2>::from_data(data, device)
}

fn train(
    model: Model<AutodiffBackend>,
    x_train: Tensor<AutodiffBackend, 2>,
    y_train: Tensor<AutodiffBackend, 2>,
    epochs: usize,
) -> Model<AutodiffBackend> {
    let mut model = model;
    let mut optimizer = AdamConfig::new().init();

    for epoch in 1..=epochs {
        let predictions = model.forward(x_train.clone());
        let loss = (predictions - y_train.clone()).powf_scalar(2.0).mean();

        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &model);
        model = optimizer.step(0.01, model, grads);

        if epoch % 50 == 0 {
            let loss_value = loss.into_scalar();
            println!("Epoch {epoch:4} | loss = {loss_value:.6}");
        }
    }

    model
}

fn plot_results(
    x_values: &[f32],
    true_values: &[f32],
    predicted_values: &[f32],
) -> Result<(), Box<dyn std::error::Error>> {
    let root = BitMapBackend::new("sin_fit.png", (960, 640)).into_drawing_area();
    root.fill(&WHITE)?;

    let mut chart = ChartBuilder::on(&root)
        .caption("Burn MLP Fit: y = sin(x)", ("sans-serif", 32))
        .margin(20)
        .x_label_area_size(40)
        .y_label_area_size(40)
        .build_cartesian_2d(-PI..PI, -1.2f32..1.2f32)?;

    chart.configure_mesh().x_desc("x").y_desc("y").draw()?;

    chart
        .draw_series(LineSeries::new(
            x_values
                .iter()
                .zip(true_values.iter())
                .map(|(&x, &y)| (x, y)),
            &BLUE,
        ))?
        .label("sin(x)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], BLUE));

    chart
        .draw_series(LineSeries::new(
            x_values
                .iter()
                .zip(predicted_values.iter())
                .map(|(&x, &y)| (x, y)),
            &RED,
        ))?
        .label("prediction")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], RED));

    chart
        .configure_series_labels()
        .background_style(WHITE.mix(0.8))
        .border_style(BLACK)
        .draw()?;

    root.present()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = Default::default();
    let num_samples = 200;

    let (x_values, y_values) = generate_data(num_samples);
    let x_train = to_tensor::<AutodiffBackend>(&x_values, &device);
    let y_train = to_tensor::<AutodiffBackend>(&y_values, &device);

    let model = Model::<AutodiffBackend>::new(&device);
    let trained_model = train(model, x_train.clone(), y_train, 500);

    let predictions = trained_model.forward(x_train);
    let prediction_data = predictions.to_data();
    let predicted_values = prediction_data
        .to_vec::<f32>()
        .expect("predictions should contain f32 values");

    plot_results(&x_values, &y_values, &predicted_values)?;
    println!("Saved plot to sin_fit.png");

    Ok(())
}
