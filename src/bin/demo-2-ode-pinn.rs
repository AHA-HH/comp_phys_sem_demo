use burn::{
    backend::{Autodiff, NdArray},
    module::Module,
    nn::{Linear, LinearConfig},
    optim::{AdamConfig, GradientsParams, Optimizer},
    tensor::{Tensor, TensorData, activation, backend::Backend},
};
use plotters::prelude::*;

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

    fn forward_with_derivative(&self, x: Tensor<B, 2>) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let hidden_linear = self.input.forward(x);
        let hidden = activation::relu(hidden_linear.clone());
        let y = self.output.forward(hidden);

        let device = hidden_linear.device();
        let relu_grad = Tensor::<B, 2>::zeros(hidden_linear.shape(), &device)
            .mask_fill(hidden_linear.greater_elem(0.0), 1.0);

        let dy_dx = relu_grad
            .mul(self.input.weight.val())
            .matmul(self.output.weight.val());

        (y, dy_dx)
    }
}

fn generate_data(num_samples: usize) -> Vec<f32> {
    let mut x_values = Vec::with_capacity(num_samples);

    for index in 0..num_samples {
        let t = index as f32 / (num_samples.saturating_sub(1)) as f32;
        x_values.push(t);
    }

    x_values
}

fn to_tensor<B: Backend>(values: &[f32], device: &B::Device) -> Tensor<B, 2> {
    let data = TensorData::new(values.to_vec(), [values.len(), 1]);
    Tensor::<B, 2>::from_data(data, device)
}

fn compute_dy_dx_autodiff(
    model: &Model<AutodiffBackend>,
    x: Tensor<AutodiffBackend, 2>,
) -> Tensor<BackendImpl, 2> {
    let x = x.require_grad();
    let y = model.forward(x.clone());
    let grads = y.sum().backward();

    x.grad(&grads)
        .expect("input gradients should be available for require_grad inputs")
}

fn train(
    model: Model<AutodiffBackend>,
    x_train: Tensor<AutodiffBackend, 2>,
    epochs: usize,
) -> Model<AutodiffBackend> {
    let mut model = model;
    let mut optimizer = AdamConfig::new().init();
    let device = x_train.device();
    let x0 = Tensor::<AutodiffBackend, 2>::from_data(TensorData::new(vec![0.0], [1, 1]), &device);
    let y0_target =
        Tensor::<AutodiffBackend, 2>::from_data(TensorData::new(vec![1.0], [1, 1]), &device);

    for epoch in 1..=epochs {
        let (y, dy_dx) = model.forward_with_derivative(x_train.clone());

        // Burn 0.20 exposes input gradients as detached tensors, so the training residual
        // uses the explicit network derivative while `compute_dy_dx_autodiff` shows the
        // equivalent autodiff extraction for the same model.
        let physics_loss = (dy_dx + y.clone()).powf_scalar(2.0).mean();

        let y0 = model.forward(x0.clone());
        let boundary_loss = (y0 - y0_target.clone()).powf_scalar(2.0).mean();

        let loss = physics_loss + boundary_loss.mul_scalar(10.0);
        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &model);
        model = optimizer.step(0.001, model, grads);

        if epoch % 100 == 0 {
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
    let root = BitMapBackend::new("pinn_solution.png", (960, 640)).into_drawing_area();
    root.fill(&WHITE)?;

    let mut chart = ChartBuilder::on(&root)
        .caption("Burn PINN: dy/dx = -y, y(0) = 1", ("sans-serif", 32))
        .margin(20)
        .x_label_area_size(40)
        .y_label_area_size(40)
        .build_cartesian_2d(0.0f32..1.0f32, 0.3f32..1.05f32)?;

    chart.configure_mesh().x_desc("x").y_desc("y").draw()?;

    chart
        .draw_series(LineSeries::new(
            x_values
                .iter()
                .zip(true_values.iter())
                .map(|(&x, &y)| (x, y)),
            &BLUE,
        ))?
        .label("exp(-x)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], BLUE));

    chart
        .draw_series(LineSeries::new(
            x_values
                .iter()
                .zip(predicted_values.iter())
                .map(|(&x, &y)| (x, y)),
            &RED,
        ))?
        .label("PINN prediction")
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
    let num_samples = 100;

    let x_values = generate_data(num_samples);
    let x_train = to_tensor::<AutodiffBackend>(&x_values, &device).require_grad();

    let model = Model::<AutodiffBackend>::new(&device);
    let trained_model = train(model, x_train.clone(), 1_000);

    let predictions = trained_model.forward(x_train.clone());
    let prediction_data = predictions.to_data();
    let predicted_values = prediction_data
        .to_vec::<f32>()
        .expect("predictions should contain f32 values");

    let true_values = x_values.iter().map(|&x| (-x).exp()).collect::<Vec<_>>();

    let autodiff_dy_dx = compute_dy_dx_autodiff(&trained_model, x_train);
    let dy_dx_values = autodiff_dy_dx
        .to_data()
        .to_vec::<f32>()
        .expect("input gradients should contain f32 values");
    println!("Sample autodiff dy/dx at x=0: {:.6}", dy_dx_values[0]);

    plot_results(&x_values, &true_values, &predicted_values)?;
    println!("Saved plot to pinn_solution.png");

    Ok(())
}
