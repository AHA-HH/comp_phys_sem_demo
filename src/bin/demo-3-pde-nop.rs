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
    layer1: Linear<B>,
    layer2: Linear<B>,
    output: Linear<B>,
}

impl<B: Backend> Model<B> {
    fn new(device: &B::Device) -> Self {
        Self {
            layer1: LinearConfig::new(2, 32).init(device),
            layer2: LinearConfig::new(32, 32).init(device),
            output: LinearConfig::new(32, 1).init(device),
        }
    }

    fn forward(&self, xt: Tensor<B, 2>) -> Tensor<B, 2> {
        let (u, _, _, _) = self.solution_and_derivatives(xt);
        u
    }

    fn solution_and_derivatives(
        &self,
        xt: Tensor<B, 2>,
    ) -> (Tensor<B, 2>, Tensor<B, 2>, Tensor<B, 2>, Tensor<B, 2>) {
        let batch_size = xt.shape().dims::<2>()[0];
        let x = xt.clone().slice([0..batch_size, 0..1]);
        let t = xt.slice([0..batch_size, 1..2]);

        let z1 = self.layer1.forward(Tensor::cat(vec![x.clone(), t.clone()], 1));
        let a1 = activation::relu(z1.clone());
        let mask1 = Tensor::<B, 2>::zeros(z1.shape(), &z1.device()).mask_fill(z1.greater_elem(0.0), 1.0);

        let w1 = self.layer1.weight.val();
        let w1_x = w1.clone().slice([0..1, 0..32]).repeat_dim(0, batch_size);
        let w1_t = w1.slice([1..2, 0..32]).repeat_dim(0, batch_size);
        let da1_dx = mask1.clone().mul(w1_x);
        let da1_dt = mask1.mul(w1_t);

        let z2 = self.layer2.forward(a1);
        let a2 = activation::relu(z2.clone());
        let mask2 = Tensor::<B, 2>::zeros(z2.shape(), &z2.device()).mask_fill(z2.greater_elem(0.0), 1.0);

        let dz2_dx = da1_dx.matmul(self.layer2.weight.val());
        let dz2_dt = da1_dt.matmul(self.layer2.weight.val());
        let da2_dx = mask2.clone().mul(dz2_dx);
        let da2_dt = mask2.mul(dz2_dt);

        let n = self.output.forward(a2);
        let dn_dx = da2_dx.matmul(self.output.weight.val());
        let dn_dt = da2_dt.matmul(self.output.weight.val());

        let sine = x.clone().mul_scalar(PI).sin();
        let envelope = x.clone().mul_scalar(1.0).mul_scalar(1.0) * (Tensor::<B, 2>::ones(x.shape(), &x.device()) - x.clone());
        let envelope = envelope.mul(t.clone());
        let envelope_x = (Tensor::<B, 2>::ones(x.shape(), &x.device()) - x.clone().mul_scalar(2.0)).mul(t.clone());
        let envelope_t = x.clone() * (Tensor::<B, 2>::ones(x.shape(), &x.device()) - x.clone());
        let envelope_xx = Tensor::<B, 2>::ones(x.shape(), &x.device()).mul_scalar(-2.0).mul(t.clone());

        let u = sine.clone() + envelope.clone().mul(n.clone());
        let du_dt = envelope_t.mul(n.clone()) + envelope.clone().mul(dn_dt);
        let d2u_dx2 = sine.mul_scalar(-(PI * PI))
            + envelope_xx.mul(n.clone())
            + envelope_x.mul_scalar(2.0).mul(dn_dx.clone());

        (u, du_dt, d2u_dx2, dn_dx)
    }
}

fn to_tensor<B: Backend>(pairs: &[[f32; 2]], device: &B::Device) -> Tensor<B, 2> {
    let data = pairs.iter().flat_map(|pair| pair.iter()).copied().collect::<Vec<_>>();
    Tensor::<B, 2>::from_data(TensorData::new(data, [pairs.len(), 2]), device)
}

fn values_to_tensor<B: Backend>(values: &[f32], device: &B::Device) -> Tensor<B, 2> {
    Tensor::<B, 2>::from_data(TensorData::new(values.to_vec(), [values.len(), 1]), device)
}

fn generate_collocation_points(num_points: usize) -> Vec<[f32; 2]> {
    (0..num_points)
        .map(|index| {
            let i = index as f32;
            let x = (i * 0.754_877_7).fract();
            let t = (i * 0.569_840_3 + 0.31).fract();
            [x, t]
        })
        .collect()
}

fn generate_initial_points(num_points: usize) -> Vec<[f32; 2]> {
    (0..num_points)
        .map(|index| {
            let x = index as f32 / (num_points.saturating_sub(1)) as f32;
            [x, 0.0]
        })
        .collect()
}

fn generate_boundary_points(num_points: usize) -> Vec<[f32; 2]> {
    let mut points = Vec::with_capacity(num_points * 2);

    for index in 0..num_points {
        let t = index as f32 / (num_points.saturating_sub(1)) as f32;
        points.push([0.0, t]);
        points.push([1.0, t]);
    }

    points
}

fn true_solution(x: f32, t: f32) -> f32 {
    (-(PI * PI) * t).exp() * (PI * x).sin()
}

fn compute_autodiff_gradient_check(
    model: &Model<AutodiffBackend>,
    xt: Tensor<AutodiffBackend, 2>,
) -> Tensor<BackendImpl, 2> {
    let xt = xt.require_grad();
    let u = model.forward(xt.clone());
    let grads = u.sum().backward();

    xt.grad(&grads)
        .expect("tracked input tensor should produce gradients")
}

fn train(
    model: Model<AutodiffBackend>,
    collocation_points: Tensor<AutodiffBackend, 2>,
    initial_points: Tensor<AutodiffBackend, 2>,
    initial_targets: Tensor<AutodiffBackend, 2>,
    boundary_points: Tensor<AutodiffBackend, 2>,
    epochs: usize,
) -> Model<AutodiffBackend> {
    let mut model = model;
    let mut optimizer = AdamConfig::new().init();

    for epoch in 1..=epochs {
        let (_, du_dt, d2u_dx2, _) = model.solution_and_derivatives(collocation_points.clone());
        let physics_loss = (du_dt - d2u_dx2).powf_scalar(2.0).mean();

        let u_initial = model.forward(initial_points.clone());
        let initial_loss = (u_initial - initial_targets.clone()).powf_scalar(2.0).mean();

        let u_boundary = model.forward(boundary_points.clone());
        let boundary_loss = u_boundary.powf_scalar(2.0).mean();

        let loss = physics_loss + initial_loss + boundary_loss;
        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &model);
        model = optimizer.step(0.001, model, grads);

        if epoch % 100 == 0 {
            println!("Epoch {epoch:4} | loss = {:.6}", loss.into_scalar());
        }
    }

    model
}

fn plot_results(
    x_values: &[f32],
    predictions_t0: &[f32],
    predictions_t05: &[f32],
    predictions_t1: &[f32],
) -> Result<(), Box<dyn std::error::Error>> {
    let true_t0 = x_values
        .iter()
        .map(|&x| (x, true_solution(x, 0.0)))
        .collect::<Vec<_>>();
    let true_t05 = x_values
        .iter()
        .map(|&x| (x, true_solution(x, 0.5)))
        .collect::<Vec<_>>();
    let true_t1 = x_values
        .iter()
        .map(|&x| (x, true_solution(x, 1.0)))
        .collect::<Vec<_>>();

    let pred_t0 = x_values
        .iter()
        .zip(predictions_t0.iter())
        .map(|(&x, &u)| (x, u))
        .collect::<Vec<_>>();
    let pred_t05 = x_values
        .iter()
        .zip(predictions_t05.iter())
        .map(|(&x, &u)| (x, u))
        .collect::<Vec<_>>();
    let pred_t1 = x_values
        .iter()
        .zip(predictions_t1.iter())
        .map(|(&x, &u)| (x, u))
        .collect::<Vec<_>>();

    let root = BitMapBackend::new("pinn_heat.png", (1100, 700)).into_drawing_area();
    root.fill(&WHITE)?;

    let mut chart = ChartBuilder::on(&root)
        .caption("Heat Equation PINN Demo", ("sans-serif", 32))
        .margin(20)
        .x_label_area_size(40)
        .y_label_area_size(40)
        .build_cartesian_2d(0.0f32..1.0f32, -0.05f32..1.05f32)?;

    chart.configure_mesh().x_desc("x").y_desc("u(x, t)").draw()?;

    chart
        .draw_series(LineSeries::new(true_t0, &BLUE))?
        .label("true t=0.0")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], BLUE));
    chart
        .draw_series(LineSeries::new(true_t05, &CYAN))?
        .label("true t=0.5")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], CYAN));
    chart
        .draw_series(LineSeries::new(true_t1, &GREEN))?
        .label("true t=1.0")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], GREEN));
    chart
        .draw_series(LineSeries::new(pred_t0, &RED))?
        .label("pred t=0.0")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], RED));
    chart
        .draw_series(LineSeries::new(pred_t05, &MAGENTA))?
        .label("pred t=0.5")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], MAGENTA));
    chart
        .draw_series(LineSeries::new(pred_t1, &BLACK))?
        .label("pred t=1.0")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], BLACK));

    chart
        .configure_series_labels()
        .background_style(WHITE.mix(0.85))
        .border_style(BLACK)
        .draw()?;

    root.present()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = Default::default();

    let collocation_raw = generate_collocation_points(400);
    let initial_raw = generate_initial_points(100);
    let boundary_raw = generate_boundary_points(100);

    let initial_targets = initial_raw
        .iter()
        .map(|[x, _]| (PI * x).sin())
        .collect::<Vec<_>>();

    let collocation = to_tensor::<AutodiffBackend>(&collocation_raw, &device).require_grad();
    let initial_points = to_tensor::<AutodiffBackend>(&initial_raw, &device);
    let initial_targets = values_to_tensor::<AutodiffBackend>(&initial_targets, &device);
    let boundary_points = to_tensor::<AutodiffBackend>(&boundary_raw, &device);

    let model = Model::<AutodiffBackend>::new(&device);
    let trained_model = train(
        model,
        collocation.clone(),
        initial_points,
        initial_targets,
        boundary_points,
        1_500,
    );

    let x_values = (0..101).map(|i| i as f32 / 100.0).collect::<Vec<_>>();
    let eval_t0 = x_values.iter().map(|&x| [x, 0.0]).collect::<Vec<_>>();
    let eval_t05 = x_values.iter().map(|&x| [x, 0.5]).collect::<Vec<_>>();
    let eval_t1 = x_values.iter().map(|&x| [x, 1.0]).collect::<Vec<_>>();

    let pred_t0 = trained_model
        .forward(to_tensor::<AutodiffBackend>(&eval_t0, &device))
        .to_data()
        .to_vec::<f32>()
        .expect("predictions should contain f32 values");
    let pred_t05 = trained_model
        .forward(to_tensor::<AutodiffBackend>(&eval_t05, &device))
        .to_data()
        .to_vec::<f32>()
        .expect("predictions should contain f32 values");
    let pred_t1 = trained_model
        .forward(to_tensor::<AutodiffBackend>(&eval_t1, &device))
        .to_data()
        .to_vec::<f32>()
        .expect("predictions should contain f32 values");

    let gradient_check = compute_autodiff_gradient_check(&trained_model, collocation);
    let grad_sample = gradient_check
        .to_data()
        .to_vec::<f32>()
        .expect("gradient check should contain f32 values");
    println!(
        "Sample autodiff input gradient at first collocation point: du/dx = {:.6}, du/dt = {:.6}",
        grad_sample[0], grad_sample[1]
    );

    plot_results(&x_values, &pred_t0, &pred_t05, &pred_t1)?;
    println!("Saved plot to pinn_heat.png");

    Ok(())
}
