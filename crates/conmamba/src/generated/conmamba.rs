// Generated from ONNX "model/.staging/conmamba.onnx" by burn-onnx
extern crate alloc;
use burn::prelude::*;
use burn::nn::LayerNorm;
use burn::nn::LayerNormConfig;
use burn::nn::Linear;
use burn::nn::LinearConfig;
use burn::nn::PaddingConfig1d;
use burn::nn::PaddingConfig2d;
use burn::nn::conv::Conv1d;
use burn::nn::conv::Conv1dConfig;
use burn::nn::conv::Conv2d;
use burn::nn::conv::Conv2dConfig;
use burn::tensor::Bytes;
use burn::tensor::activation::log_softmax;
use burn::tensor::signal::rfft;
use burn_store::BurnpackStore;
use burn_store::ModuleSnapshot;


#[derive(Module, Debug)]
pub struct Submodule1 {
    constant168: burn::module::Param<Tensor<1, Int>>,
    constant15: burn::module::Param<Tensor<2, Int>>,
    constant194: burn::module::Param<Tensor<1, Int>>,
    constant208: burn::module::Param<Tensor<1, Int>>,
    constant178: burn::module::Param<Tensor<1, Int>>,
    constant198: burn::module::Param<Tensor<1, Int>>,
    constant166: burn::module::Param<Tensor<1>>,
    constant195: burn::module::Param<Tensor<1>>,
    linear1: Linear,
    constant199: burn::module::Param<Tensor<1>>,
    conv2d1: Conv2d,
    conv2d2: Conv2d,
    #[module(skip)]
    device: Device,
}
impl Submodule1 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let constant168: burn::module::Param<Tensor<1, Int>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
                Int,
            >::from_data(
                burn::tensor::TensorData::from([400i64]),
                (device, burn::tensor::DType::I64),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant15: burn::module::Param<Tensor<2, Int>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                2,
                Int,
            >::zeros([1, 400], (device, burn::tensor::DType::I64)),
            device.clone(),
            false,
            [1, 400].into(),
        );
        let constant194: burn::module::Param<Tensor<1, Int>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
                Int,
            >::zeros([1], (device, burn::tensor::DType::I64)),
            device.clone(),
            false,
            [1].into(),
        );
        let constant208: burn::module::Param<Tensor<1, Int>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
                Int,
            >::zeros([1], (device, burn::tensor::DType::I64)),
            device.clone(),
            false,
            [1].into(),
        );
        let constant178: burn::module::Param<Tensor<1, Int>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
                Int,
            >::zeros([1], (device, burn::tensor::DType::I64)),
            device.clone(),
            false,
            [1].into(),
        );
        let constant198: burn::module::Param<Tensor<1, Int>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
                Int,
            >::zeros([1], (device, burn::tensor::DType::I64)),
            device.clone(),
            false,
            [1].into(),
        );
        let constant166: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([400], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [400].into(),
        );
        let constant195: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([2f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let linear1 = LinearConfig::new(257, 80).with_bias(false).init(device);
        let constant199: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([0.000009999999747378752f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let conv2d1 = Conv2dConfig::new([1, 768], [3, 3])
            .with_stride([2, 2])
            .with_padding(PaddingConfig2d::Valid)
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv2d2 = Conv2dConfig::new([768, 768], [3, 3])
            .with_stride([2, 2])
            .with_padding(PaddingConfig2d::Valid)
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(true)
            .init(device);
        Self {
            constant168,
            constant15,
            constant194,
            constant208,
            constant178,
            constant198,
            constant166,
            constant195,
            linear1,
            constant199,
            conv2d1,
            conv2d2,
            device: device.clone(),
        }
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(
        &self,
        wav: Tensor<2>,
        wav_lengths: Tensor<1, Int>,
    ) -> (
        Tensor<3>,
        Tensor<3, Bool>,
        Tensor<3, Int>,
        Tensor<1, Int>,
        i64,
        i64,
        i64,
        Tensor<4, Bool>,
        [i64; 4],
        [i64; 4],
        [i64; 3],
        [i64; 4],
        Tensor<1>,
        Tensor<1>,
        Tensor<1, Int>,
    ) {
        let shape1_out1: [i64; 1] = {
            let axes = &wav.clone().dims()[1..2];
            let mut output = [0i64; 1];
            for i in 0..1 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape2_out1: [i64; 1] = {
            let axes = &wav.clone().dims()[0..1];
            let mut output = [0i64; 1];
            for i in 0..1 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape3_out1: [i64; 2] = {
            let axes = &wav.clone().dims()[0..2];
            let mut output = [0i64; 2];
            for i in 0..2 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let constant168_out1 = self.constant168.val();
        let sub1_out1 = wav_lengths.sub(constant168_out1);
        let squeeze1_out1 = shape1_out1[0] as i64;
        let squeeze2_out1 = shape2_out1[0] as i64;
        let constant200_out1: [i64; 1] = [1i64];
        let gather1_out1: [i64; 1usize] = constant200_out1
            .iter()
            .map(|&idx| {
                let actual_idx = if idx < 0 {
                    (shape3_out1.len() as i64 + idx) as usize
                } else {
                    idx as usize
                };
                shape3_out1[actual_idx]
            })
            .collect::<alloc::vec::Vec<_>>()
            .try_into()
            .unwrap();
        let constant173_out1 = 160i64;
        let div1_out1 = sub1_out1.clone().div_scalar(constant173_out1);
        let mod1_out1 = sub1_out1.clone().remainder_scalar(constant173_out1);
        let constant172_out1 = 0i64;
        let less1_out1 = sub1_out1.lower_elem(constant172_out1);
        let constant183_out1 = -400i64;
        let add1_out1 = constant183_out1 + squeeze1_out1;
        let constant206_out1 = 2i64;
        let mul1_out1 = constant206_out1 * squeeze2_out1;
        let squeeze3_out1 = gather1_out1[0] as i64;
        let cast76_out1 = mod1_out1.bool();
        let constant216_out1 = true;
        let equal1_out1 = less1_out1.equal_elem(constant216_out1);
        let constant204_out1 = 320i64;
        let div2_out1 = add1_out1 / constant204_out1;
        let div3_out1 = add1_out1 / constant173_out1;
        let constant171_out1 = 399i64;
        let sub2_out1 = squeeze3_out1 - constant171_out1;
        let and1_out1 = equal1_out1.bool_and(cast76_out1);
        let constant205_out1 = -3i64;
        let add2_out1 = constant205_out1 + div2_out1;
        let constant182_out1 = 1i64;
        let add3_out1 = constant182_out1 + div3_out1;
        let range1_out1 = {
            let start = 0i64;
            let delta = 160i64;
            assert!(delta != 0);
            let n = (((sub2_out1 as i128 - start as i128) as f64) / delta as f64)
                .ceil()
                .max(0.0) as i64;
            Tensor::arange(0..n, &self.device)
                .cast(burn::tensor::DType::I64)
                .mul_scalar(delta)
                .add_scalar(start)
        };
        let cast77_out1 = and1_out1.int().cast(burn::tensor::DType::I64);
        let div4_out1 = add2_out1 / constant206_out1;
        let range2_out1 = {
            let start = 0i64;
            let delta = 1i64;
            assert!(delta != 0);
            let n = (((add3_out1 as i128 - start as i128) as f64) / delta as f64)
                .ceil()
                .max(0.0) as i64;
            Tensor::arange(0..n, &self.device)
                .cast(burn::tensor::DType::I64)
                .mul_scalar(delta)
                .add_scalar(start)
        };
        let unsqueeze1_out1: Tensor<2, Int> = range1_out1.unsqueeze_dims::<2>(&[1]);
        let sub3_out1 = div1_out1.sub(cast77_out1);
        let add4_out1 = constant182_out1 + div4_out1;
        let unsqueeze2_out1: Tensor<2, Int> = range2_out1.unsqueeze_dims::<2>(&[0]);
        let constant15_out1 = self.constant15.val();
        let add5_out1 = unsqueeze1_out1.add(constant15_out1);
        let add6_out1 = sub3_out1.add_scalar(constant182_out1);
        let range3_out1 = {
            let start = 0i64;
            let delta = 1i64;
            assert!(delta != 0);
            let n = (((add4_out1 as i128 - start as i128) as f64) / delta as f64)
                .ceil()
                .max(0.0) as i64;
            Tensor::arange(0..n, &self.device)
                .cast(burn::tensor::DType::I64)
                .mul_scalar(delta)
                .add_scalar(start)
        };
        let constant192_out1 = 3i64;
        let sub4_out1 = add4_out1 - constant192_out1;
        let sub5_out1 = add4_out1 - constant206_out1;
        let gather2_out1 = {
            let axis_size = wav.dims()[1] as i64;
            let negative = add5_out1.clone().lower_elem(0i64);
            let corrected = add5_out1.clone() + axis_size;
            let indices = add5_out1.mask_where(negative, corrected);
            wav.take::<2, 3>(1, indices)
        };
        let sub6_out1 = add6_out1.clone().sub_scalar(constant182_out1);
        let unsqueeze3_out1: Tensor<2, Int> = add6_out1.unsqueeze_dims::<2>(&[1]);
        let constant194_out1 = self.constant194.val();
        let concat1_out1 = {
            let scalar_as_tensor_0: Tensor<1, Int> = Tensor::from_data(
                burn::tensor::TensorData::from([squeeze2_out1]),
                (&self.device, burn::tensor::DType::I64),
            );
            let scalar_as_tensor_1: Tensor<1, Int> = Tensor::from_data(
                burn::tensor::TensorData::from([add4_out1]),
                (&self.device, burn::tensor::DType::I64),
            );
            burn::tensor::Tensor::cat(
                [scalar_as_tensor_0, scalar_as_tensor_1, constant194_out1].into(),
                0,
            )
        };
        let constant207_out1: [i64; 1] = [1536i64];
        let concat2_out1: [i64; 3usize] = [
            &[mul1_out1][..],
            &[add4_out1][..],
            &constant207_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat3_out1: [i64; 4usize] = [
            &[mul1_out1][..],
            &[add4_out1][..],
            &constant200_out1[..],
            &constant207_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let constant208_out1 = self.constant208.val();
        let concat4_out1 = {
            let scalar_as_tensor_0: Tensor<1, Int> = Tensor::from_data(
                burn::tensor::TensorData::from([squeeze2_out1]),
                (&self.device, burn::tensor::DType::I64),
            );
            let scalar_as_tensor_1: Tensor<1, Int> = Tensor::from_data(
                burn::tensor::TensorData::from([add4_out1]),
                (&self.device, burn::tensor::DType::I64),
            );
            burn::tensor::Tensor::cat(
                [scalar_as_tensor_0, scalar_as_tensor_1, constant208_out1].into(),
                0,
            )
        };
        let constant196_out1: [i64; 1] = [64i64];
        let constant212_out1: [i64; 1] = [24i64];
        let concat5_out1: [i64; 4usize] = [
            &[mul1_out1][..],
            &[add4_out1][..],
            &constant212_out1[..],
            &constant196_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let constant178_out1 = self.constant178.val();
        let constant198_out1 = self.constant198.val();
        let concat6_out1 = {
            let scalar_as_tensor_0: Tensor<1, Int> = Tensor::from_data(
                burn::tensor::TensorData::from([mul1_out1]),
                (&self.device, burn::tensor::DType::I64),
            );
            let scalar_as_tensor_3: Tensor<1, Int> = Tensor::from_data(
                burn::tensor::TensorData::from([add4_out1]),
                (&self.device, burn::tensor::DType::I64),
            );
            burn::tensor::Tensor::cat(
                [
                    scalar_as_tensor_0,
                    constant178_out1,
                    constant198_out1,
                    scalar_as_tensor_3,
                ]
                    .into(),
                0,
            )
        };
        let concat7_out1: [i64; 4usize] = [
            &[mul1_out1][..],
            &[add4_out1][..],
            &constant200_out1[..],
            &constant196_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let unsqueeze4_out1: Tensor<2, Int> = range3_out1
            .clone()
            .unsqueeze_dims::<2>(&[0]);
        let unsqueeze5_out1: Tensor<2, Int> = range3_out1.unsqueeze_dims::<2>(&[1]);
        let reducemean1_out1 = { gather2_out1.clone().mean_dim(2usize) };
        let div5_out1 = sub6_out1.clone().div_scalar(constant206_out1);
        let mod2_out1 = sub6_out1.clone().remainder_scalar(constant206_out1);
        let less2_out1 = sub6_out1.lower_elem(constant172_out1);
        let unsqueeze6_out1: Tensor<3, Int> = unsqueeze3_out1
            .clone()
            .unsqueeze_dims::<3>(&[2]);
        let greaterorequal1_out1 = unsqueeze2_out1.greater_equal(unsqueeze3_out1);
        let greaterorequal2_out1 = unsqueeze5_out1
            .greater_equal(unsqueeze4_out1.clone());
        let sub7_out1 = gather2_out1.sub(reducemean1_out1);
        let cast78_out1 = mod2_out1.bool();
        let constant217_out1 = true;
        let equal2_out1 = less2_out1.equal_elem(constant217_out1);
        let cast79_out1 = unsqueeze6_out1.float().cast(burn::tensor::DType::F32);
        let unsqueeze7_out1: Tensor<3, Bool> = greaterorequal1_out1
            .unsqueeze_dims::<3>(&[2]);
        let unsqueeze8_out1: Tensor<3, Bool> = greaterorequal2_out1
            .unsqueeze_dims::<3>(&[0]);
        let constant166_out1 = self.constant166.val();
        let mul2_out1 = sub7_out1
            .mul((constant166_out1).unsqueeze_dims(&[0isize, 1isize]));
        let and2_out1 = equal2_out1.bool_and(cast78_out1);
        let unsqueeze9_out1: Tensor<4, Bool> = unsqueeze8_out1.unsqueeze_dims::<4>(&[3]);
        let pad1_out1 = mul2_out1
            .pad(
                [(0usize, 0usize), (0usize, 0usize), (0usize, 112usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let cast80_out1 = and2_out1.int().cast(burn::tensor::DType::I64);
        let unsqueeze10_out1: Tensor<4> = pad1_out1.unsqueeze_dims::<4>(&[-1]);
        let sub8_out1 = div5_out1.sub(cast80_out1);
        let sub9_out1 = sub8_out1.sub_scalar(constant182_out1);
        let div6_out1 = sub9_out1.clone().div_scalar(constant206_out1);
        let mod3_out1 = sub9_out1.clone().remainder_scalar(constant206_out1);
        let less3_out1 = sub9_out1.lower_elem(constant172_out1);
        let dft1_out1 = {
            let signal = unsqueeze10_out1.squeeze_dims::<3usize>(&[3isize]);
            let (re, im) = rfft(signal, 2usize, None);
            Tensor::<3usize>::stack::<4usize>([re, im].to_vec(), 3usize)
        };
        let cast81_out1 = mod3_out1.bool();
        let equal3_out1 = less3_out1.equal_elem(constant217_out1);
        let reducel21_out1 = {
            let input_dtype = dft1_out1.dtype();
            dft1_out1
                .square()
                .sum_dim(3usize)
                .squeeze_dims::<3usize>(&[3])
                .cast(burn::tensor::DType::F32)
                .sqrt()
                .cast(input_dtype)
        };
        let and3_out1 = equal3_out1.bool_and(cast81_out1);
        let constant195_out1 = self.constant195.val();
        let pow1_out1 = reducel21_out1
            .powf((constant195_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let cast82_out1 = and3_out1.int().cast(burn::tensor::DType::I64);
        let linear1_out1 = self.linear1.forward(pow1_out1);
        let sub10_out1 = div6_out1.sub(cast82_out1);
        let clip1_out1 = linear1_out1.clamp_min(0.0000000001000000013351432f64);
        let unsqueeze11_out1: Tensor<2, Int> = sub10_out1
            .clone()
            .unsqueeze_dims::<2>(&[1]);
        let log1_out1 = clip1_out1.log();
        let sub11_out1 = unsqueeze11_out1.clone().sub_scalar(constant182_out1);
        let less4_out1 = unsqueeze4_out1.clone().lower(unsqueeze11_out1.clone());
        let greaterorequal3_out1 = unsqueeze4_out1
            .clone()
            .greater_equal(unsqueeze11_out1);
        let cast42_out1 = 0f32;
        let where1_out1 = log1_out1
            .clone()
            .mask_fill(unsqueeze7_out1.clone(), cast42_out1);
        let sub12_out1 = sub11_out1.sub(unsqueeze4_out1.clone());
        let unsqueeze12_out1: Tensor<3, Bool> = greaterorequal3_out1
            .unsqueeze_dims::<3>(&[2]);
        let reducesum1_out1 = { where1_out1.sum_dim(1usize) };
        let where2_out1 = unsqueeze4_out1.mask_where(less4_out1, sub12_out1);
        let div7_out1 = reducesum1_out1.div(cast79_out1.clone());
        let unsqueeze13_out1: Tensor<3, Int> = where2_out1.unsqueeze_dims::<3>(&[2]);
        let sub13_out1 = log1_out1.sub(div7_out1);
        let expand13_out1 = {
            let onnx_shape: [i64; 3usize] = TryInto::<
                [i64; 3usize],
            >::try_into(concat1_out1.to_data().convert::<i64>().as_slice().unwrap())
                .unwrap();
            let input_dims = unsqueeze13_out1.dims();
            let mut shape = onnx_shape;
            #[allow(clippy::needless_range_loop)]
            for i in 0..3usize {
                let dim_offset = i;
                if shape[dim_offset] == 1 && input_dims[i] > 1 {
                    shape[dim_offset] = input_dims[i] as i64;
                }
            }
            unsqueeze13_out1.expand(shape)
        };
        let pow2_out1 = sub13_out1
            .clone()
            .powf((constant195_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let cast41_out1 = 0f32;
        let where3_out1 = pow2_out1.mask_fill(unsqueeze7_out1.clone(), cast41_out1);
        let reducesum2_out1 = { where3_out1.sum_dim(1usize) };
        let div8_out1 = reducesum2_out1.div(cast79_out1);
        let constant199_out1 = self.constant199.val();
        let add7_out1 = div8_out1
            .add((constant199_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt1_out1 = add7_out1.sqrt();
        let div9_out1 = sub13_out1.div(sqrt1_out1);
        let cast40_out1 = 0f32;
        let where4_out1 = div9_out1.mask_fill(unsqueeze7_out1, cast40_out1);
        let unsqueeze14_out1: Tensor<4> = where4_out1.unsqueeze_dims::<4>(&[1]);
        let conv2d1_out1 = self.conv2d1.forward(unsqueeze14_out1);
        let relu1_out1 = burn::tensor::activation::relu(conv2d1_out1);
        let conv2d2_out1 = self.conv2d2.forward(relu1_out1);
        let relu2_out1 = burn::tensor::activation::relu(conv2d2_out1);
        let transpose2_out1 = relu2_out1.permute([0, 2, 1, 3]);
        let shape_data = concat4_out1.to_data();
        let shape_array = shape_data.as_slice::<i64>().unwrap();
        let reshape7_out1 = transpose2_out1
            .reshape([
                shape_array[0] as usize,
                shape_array[1] as usize,
                shape_array[2] as usize,
            ]);
        (
            reshape7_out1,
            unsqueeze12_out1,
            expand13_out1,
            concat6_out1,
            sub4_out1,
            sub5_out1,
            div4_out1,
            unsqueeze9_out1,
            concat5_out1,
            concat7_out1,
            concat2_out1,
            concat3_out1,
            constant195_out1,
            constant199_out1,
            sub10_out1,
        )
    }
}
#[derive(Module, Debug)]
pub struct Submodule2 {
    linear2: Linear,
    layernormalization1: LayerNorm,
    linear3: Linear,
    linear4: Linear,
    constant213: burn::module::Param<Tensor<1>>,
    layernormalization2: LayerNorm,
    linear5: Linear,
    constant19: burn::module::Param<Tensor<1>>,
    conv1d1: Conv1d,
    constant177: burn::module::Param<Tensor<1>>,
    constant23: burn::module::Param<Tensor<1>>,
    constant191: burn::module::Param<Tensor<1>>,
    constant188: burn::module::Param<Tensor<1>>,
    constant22: burn::module::Param<Tensor<2>>,
    constant24: burn::module::Param<Tensor<1>>,
    linear6: Linear,
    #[module(skip)]
    device: Device,
}
impl Submodule2 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let linear2 = LinearConfig::new(14592, 768).with_bias(true).init(device);
        let layernormalization1 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear3 = LinearConfig::new(768, 3072).with_bias(true).init(device);
        let linear4 = LinearConfig::new(3072, 768).with_bias(true).init(device);
        let constant213: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([0.5f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let layernormalization2 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear5 = LinearConfig::new(768, 3224).with_bias(false).init(device);
        let constant19: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([24], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [24].into(),
        );
        let conv1d1 = Conv1dConfig::new(1664, 4992, 4)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Valid)
            .with_dilation(1)
            .with_groups(1664)
            .with_bias(false)
            .init(device);
        let constant177: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([20f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant23: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([24], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [24].into(),
        );
        let constant191: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([f64::NEG_INFINITY]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant188: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([40.79215621948242f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant22: burn::module::Param<Tensor<2>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                2,
            >::zeros([24, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [24, 1].into(),
        );
        let constant24: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([1536], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1536].into(),
        );
        let linear6 = LinearConfig::new(1536, 768).with_bias(false).init(device);
        Self {
            linear2,
            layernormalization1,
            linear3,
            linear4,
            constant213,
            layernormalization2,
            linear5,
            constant19,
            conv1d1,
            constant177,
            constant23,
            constant191,
            constant188,
            constant22,
            constant24,
            linear6,
            device: device.clone(),
        }
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(
        &self,
        reshape7_out1: Tensor<3>,
        unsqueeze12_out1: Tensor<3, Bool>,
        expand13_out1: Tensor<3, Int>,
        concat6_out1: Tensor<1, Int>,
        sub4_out1: i64,
        sub5_out1: i64,
        div4_out1: i64,
        unsqueeze9_out1: Tensor<4, Bool>,
        concat5_out1: [i64; 4],
        concat7_out1: [i64; 4],
        concat2_out1: [i64; 3],
        concat3_out1: [i64; 4],
        constant195_out1: Tensor<1>,
        constant199_out1: Tensor<1>,
    ) -> (Tensor<3>, Tensor<1>, Tensor<1>, Tensor<1>, Tensor<1>, [i64; 1]) {
        let linear2_out1 = self.linear2.forward(reshape7_out1);
        let cast39_out1 = 0f32;
        let where5_out1 = linear2_out1.mask_fill(unsqueeze12_out1.clone(), cast39_out1);
        let layernormalization1_out1 = {
            let dtype = where5_out1.clone().dtype();
            self.layernormalization1
                .forward(where5_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear3_out1 = self.linear3.forward(layernormalization1_out1);
        let sigmoid1_out1 = burn::tensor::activation::sigmoid(linear3_out1.clone());
        let mul3_out1 = linear3_out1.mul(sigmoid1_out1);
        let linear4_out1 = self.linear4.forward(mul3_out1);
        let constant213_out1 = self.constant213.val();
        let mul4_out1 = linear4_out1
            .mul((constant213_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add8_out1 = where5_out1.add(mul4_out1);
        let layernormalization2_out1 = {
            let dtype = add8_out1.clone().dtype();
            self.layernormalization2
                .forward(add8_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let cast38_out1 = 0f32;
        let where6_out1 = layernormalization2_out1
            .mask_fill(unsqueeze12_out1, cast38_out1);
        let gatherelements1_out1 = {
            let axis_size = where6_out1.clone().dims()[1] as i64;
            let negative = expand13_out1.clone().clone().lower_elem(0i64);
            let corrected = expand13_out1.clone().clone() + axis_size;
            let indices = expand13_out1.clone().mask_where(negative, corrected);
            where6_out1.clone().gather(1, indices)
        };
        let concat8_out1 = burn::tensor::Tensor::cat(
            [where6_out1, gatherelements1_out1].into(),
            0,
        );
        let linear5_out1 = self.linear5.forward(concat8_out1);
        let sequenceat1_out1 = linear5_out1.clone().slice(s![.., .., 0..1536]);
        let sequenceat2_out1 = linear5_out1.clone().slice(s![.., .., 1536..3200]);
        let sequenceat3_out1 = linear5_out1.slice(s![.., .., 3200..3224]);
        let sigmoid2_out1 = burn::tensor::activation::sigmoid(sequenceat1_out1.clone());
        let transpose3_out1 = sequenceat2_out1.permute([0, 2, 1]);
        let constant19_out1 = self.constant19.val();
        let add9_out1 = sequenceat3_out1
            .add((constant19_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul5_out1 = sequenceat1_out1.mul(sigmoid2_out1);
        let pad2_out1 = transpose3_out1
            .pad(
                [(0usize, 0usize), (0usize, 0usize), (3usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let conv1d1_out1 = self.conv1d1.forward(pad2_out1);
        let constant177_out1 = self.constant177.val();
        let greater1_out1 = add9_out1
            .clone()
            .greater((constant177_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let softplus1_out1 = burn::tensor::activation::softplus(add9_out1.clone(), 1.0);
        let shape_data = concat6_out1.to_data();
        let shape_array = shape_data.as_slice::<i64>().unwrap();
        let reshape8_out1 = conv1d1_out1
            .reshape([
                shape_array[0] as usize,
                shape_array[1] as usize,
                shape_array[2] as usize,
                shape_array[3] as usize,
            ]);
        let slice1_out1 = reshape8_out1.clone().slice(s![.., .., 2..3, ..]);
        let slice2_out1 = reshape8_out1.clone().slice(s![.., .., 1..2, ..]);
        let slice3_out1 = reshape8_out1.slice(s![.., .., 0..1, ..]);
        let where7_out1 = softplus1_out1.mask_where(greater1_out1, add9_out1);
        let transpose4_out1 = slice1_out1.permute([2, 0, 3, 1]);
        let transpose5_out1 = slice2_out1.permute([2, 0, 3, 1]);
        let transpose6_out1 = slice3_out1.permute([2, 0, 3, 1]);
        let clip2_out1 = where7_out1.clamp_min(0f64);
        let squeeze5_out1 = transpose4_out1.squeeze_dims::<3>(&[0]);
        let squeeze6_out1 = transpose5_out1.squeeze_dims::<3>(&[0]);
        let squeeze7_out1 = transpose6_out1.squeeze_dims::<3>(&[0]);
        let unsqueeze15_out1: Tensor<4> = clip2_out1.clone().unsqueeze_dims::<4>(&[1]);
        let constant23_out1 = self.constant23.val();
        let mul7_out1 = clip2_out1
            .mul((constant23_out1).unsqueeze_dims(&[0isize, 1isize]));
        let slice4_out1 = squeeze5_out1
            .clone()
            .slice(s![.., 0.. (sub4_out1 as usize), ..]);
        let slice5_out1 = squeeze5_out1
            .clone()
            .slice(s![.., 0.. (sub5_out1 as usize), ..]);
        let slice6_out1 = squeeze5_out1
            .clone()
            .slice(s![.., 0.. (div4_out1 as usize), ..]);
        let slice7_out1 = squeeze6_out1
            .clone()
            .slice(s![.., 0.. (sub4_out1 as usize), ..]);
        let slice8_out1 = squeeze6_out1
            .clone()
            .slice(s![.., 0.. (sub5_out1 as usize), ..]);
        let slice9_out1 = squeeze6_out1
            .clone()
            .slice(s![.., 0.. (div4_out1 as usize), ..]);
        let slice10_out1 = squeeze7_out1.clone().slice(s![.., 3.., ..]);
        let slice11_out1 = squeeze7_out1.clone().slice(s![.., 2.., ..]);
        let slice12_out1 = squeeze7_out1.clone().slice(s![.., 1.., ..]);
        let mul8_out1 = squeeze7_out1.mul(squeeze6_out1);
        let cumsum1_out1 = mul7_out1.cumsum(1);
        let mul9_out1 = slice10_out1.mul(slice7_out1);
        let mul10_out1 = slice11_out1.mul(slice8_out1);
        let mul11_out1 = slice12_out1.mul(slice9_out1);
        let reducesum3_out1 = { mul8_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2]) };
        let unsqueeze16_out1: Tensor<4> = cumsum1_out1.clone().unsqueeze_dims::<4>(&[1]);
        let unsqueeze17_out1: Tensor<4> = cumsum1_out1.unsqueeze_dims::<4>(&[2]);
        let reducesum4_out1 = { mul9_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2]) };
        let reducesum5_out1 = {
            mul10_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let reducesum6_out1 = {
            mul11_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let sub14_out1 = unsqueeze17_out1.sub(unsqueeze16_out1);
        let pad4_out1 = reducesum4_out1
            .pad(
                [(0usize, 0usize), (3usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(f32::NEG_INFINITY),
            );
        let pad5_out1 = reducesum5_out1
            .pad(
                [(0usize, 0usize), (2usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(f32::NEG_INFINITY),
            );
        let pad6_out1 = reducesum6_out1
            .pad(
                [(0usize, 0usize), (1usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(f32::NEG_INFINITY),
            );
        let unsqueeze18_out1: Tensor<3> = reducesum3_out1.unsqueeze_dims::<3>(&[-1]);
        let constant191_out1 = self.constant191.val();
        let where8_out1 = constant191_out1
            .clone()
            .unsqueeze_dims(&[0isize, 1isize, 2isize])
            .mask_where(unsqueeze9_out1, sub14_out1);
        let unsqueeze19_out1: Tensor<3> = pad4_out1.unsqueeze_dims::<3>(&[-1]);
        let unsqueeze20_out1: Tensor<3> = pad5_out1.unsqueeze_dims::<3>(&[-1]);
        let unsqueeze21_out1: Tensor<3> = pad6_out1.unsqueeze_dims::<3>(&[-1]);
        let exp1_out1 = where8_out1.exp();
        let concat9_out1 = burn::tensor::Tensor::cat(
            [unsqueeze18_out1, unsqueeze21_out1, unsqueeze20_out1, unsqueeze19_out1]
                .into(),
            2,
        );
        let constant188_out1 = self.constant188.val();
        let div11_out1 = concat9_out1
            .div((constant188_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let softmax1_out1 = burn::tensor::activation::softmax(div11_out1, 2);
        let slice13_out1 = softmax1_out1.clone().slice(s![.., 3.., ..]);
        let slice14_out1 = softmax1_out1.clone().slice(s![.., 2.., ..]);
        let slice15_out1 = softmax1_out1.clone().slice(s![.., 1.., ..]);
        let slice16_out1 = softmax1_out1.slice(s![.., .., 0..1]);
        let gather3_out1 = {
            let sliced = slice13_out1.slice(s![.., .., 3]);
            sliced.squeeze_dim::<2usize>(2)
        };
        let gather4_out1 = {
            let sliced = slice14_out1.slice(s![.., .., 2]);
            sliced.squeeze_dim::<2usize>(2)
        };
        let gather5_out1 = {
            let sliced = slice15_out1.slice(s![.., .., 1]);
            sliced.squeeze_dim::<2usize>(2)
        };
        let mul12_out1 = slice16_out1.mul(squeeze5_out1);
        let unsqueeze22_out1: Tensor<3> = gather3_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze23_out1: Tensor<3> = gather4_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze24_out1: Tensor<3> = gather5_out1.unsqueeze_dims::<3>(&[2]);
        let mul13_out1 = unsqueeze22_out1.mul(slice4_out1);
        let mul14_out1 = unsqueeze23_out1.mul(slice5_out1);
        let mul15_out1 = unsqueeze24_out1.mul(slice6_out1);
        let pad7_out1 = mul13_out1
            .pad(
                [(0usize, 0usize), (3usize, 0usize), (0usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let pad8_out1 = mul14_out1
            .pad(
                [(0usize, 0usize), (2usize, 0usize), (0usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let pad9_out1 = mul15_out1
            .pad(
                [(0usize, 0usize), (1usize, 0usize), (0usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let add10_out1 = mul12_out1.add(pad9_out1);
        let add11_out1 = add10_out1.add(pad8_out1);
        let add12_out1 = add11_out1.add(pad7_out1);
        let sigmoid3_out1 = burn::tensor::activation::sigmoid(add12_out1.clone());
        let mul16_out1 = add12_out1.mul(sigmoid3_out1);
        let sequenceat4_out1 = mul16_out1.clone().slice(s![.., .., 0..1536]);
        let sequenceat5_out1 = mul16_out1.clone().slice(s![.., .., 1600..1664]);
        let sequenceat6_out1 = mul16_out1.slice(s![.., .., 1536..1600]);
        let reshape9_out1 = sequenceat4_out1.reshape(concat5_out1);
        let reshape10_out1 = sequenceat5_out1.reshape(concat7_out1);
        let reshape11_out1 = sequenceat6_out1.reshape(concat7_out1);
        let constant22_out1 = self.constant22.val();
        let mul17_out1 = (constant22_out1)
            .unsqueeze_dims(&[0isize, 1isize])
            .mul(reshape9_out1.clone());
        let shape5_out1: [i64; 1] = {
            let axes = &reshape10_out1.clone().dims()[3..4];
            let mut output = [0i64; 1];
            for i in 0..1 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape6_out1: [i64; 2] = {
            let axes = &reshape10_out1.clone().dims()[0..2];
            let mut output = [0i64; 2];
            for i in 0..2 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze25_out1: Tensor<5> = reshape10_out1.unsqueeze_dims::<5>(&[3]);
        let shape7_out1: [i64; 1] = {
            let axes = &reshape11_out1.clone().dims()[3..4];
            let mut output = [0i64; 1];
            for i in 0..1 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape8_out1: [i64; 2] = {
            let axes = &reshape11_out1.clone().dims()[0..2];
            let mut output = [0i64; 2];
            for i in 0..2 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze26_out1: Tensor<5> = reshape11_out1.unsqueeze_dims::<5>(&[3]);
        let constant180_out1: [i64; 1] = [-1i64];
        let concat10_out1: [i64; 4usize] = [
            &shape6_out1[..],
            &constant180_out1[..],
            &shape5_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let expand14_out1 = {
            let onnx_shape: [i64; 5usize] = [1, 1, 1, 24, 1];
            let input_dims = unsqueeze25_out1.dims();
            let mut shape = onnx_shape;
            #[allow(clippy::needless_range_loop)]
            for i in 0..5usize {
                let dim_offset = i;
                if shape[dim_offset] == 1 && input_dims[i] > 1 {
                    shape[dim_offset] = input_dims[i] as i64;
                }
            }
            unsqueeze25_out1.expand(shape)
        };
        let concat11_out1: [i64; 4usize] = [
            &shape8_out1[..],
            &constant180_out1[..],
            &shape7_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let expand15_out1 = {
            let onnx_shape: [i64; 5usize] = [1, 1, 1, 24, 1];
            let input_dims = unsqueeze26_out1.dims();
            let mut shape = onnx_shape;
            #[allow(clippy::needless_range_loop)]
            for i in 0..5usize {
                let dim_offset = i;
                if shape[dim_offset] == 1 && input_dims[i] > 1 {
                    shape[dim_offset] = input_dims[i] as i64;
                }
            }
            unsqueeze26_out1.expand(shape)
        };
        let reshape12_out1 = expand14_out1.reshape(concat10_out1);
        let reshape13_out1 = expand15_out1.reshape(concat11_out1);
        let einsum1_out1: Tensor<4> = Tensor::einsum(
            "bthn,bshn->btsh",
            [reshape12_out1.into(), reshape13_out1.into()],
        );
        let mul18_out1 = einsum1_out1.mul(exp1_out1);
        let mul19_out1 = mul18_out1.mul(unsqueeze15_out1);
        let einsum2_out1: Tensor<4> = Tensor::einsum(
            "btsh,bshp->bthp",
            [mul19_out1.into(), reshape9_out1.into()],
        );
        let add13_out1 = einsum2_out1.add(mul17_out1);
        let reshape14_out1 = add13_out1.reshape(concat2_out1);
        let mul20_out1 = reshape14_out1.mul(mul5_out1);
        let reshape15_out1 = mul20_out1.reshape(concat3_out1);
        let pow3_out1 = reshape15_out1
            .clone()
            .powf((constant195_out1).unsqueeze_dims(&[0isize, 1isize, 2isize]));
        let reducemean2_out1 = { pow3_out1.mean_dim(3usize) };
        let add14_out1 = reducemean2_out1
            .add((constant199_out1).unsqueeze_dims(&[0isize, 1isize, 2isize]));
        let sqrt2_out1 = add14_out1.sqrt();
        let div12_out1 = reshape15_out1.div(sqrt2_out1);
        let reshape16_out1 = div12_out1.reshape(concat2_out1);
        let constant24_out1 = self.constant24.val();
        let mul21_out1 = reshape16_out1
            .mul((constant24_out1).unsqueeze_dims(&[0isize, 1isize]));
        let linear6_out1 = self.linear6.forward(mul21_out1);
        let dim_size = linear6_out1.dims()[0];
        let chunk = dim_size.div_ceil(2);
        let sizes: alloc::vec::Vec<usize> = (0..2)
            .map(|i| chunk.min(dim_size.saturating_sub(i * chunk)))
            .collect();
        let split_tensors = {
            let mut start = 0;
            sizes
                .into_iter()
                .map(|size: usize| {
                    let end = start + size;
                    let part = linear6_out1.clone().slice_dim(0, start..end);
                    start = end;
                    part
                })
                .collect::<alloc::vec::Vec<_>>()
        };
        let [split1_out1, split1_out2] = split_tensors.try_into().unwrap();
        let gatherelements2_out1 = {
            let axis_size = split1_out2.dims()[1] as i64;
            let negative = expand13_out1.clone().lower_elem(0i64);
            let corrected = expand13_out1.clone() + axis_size;
            let indices = expand13_out1.mask_where(negative, corrected);
            split1_out2.gather(1, indices)
        };
        let add15_out1 = split1_out1.add(gatherelements2_out1);
        let add16_out1 = add8_out1.add(add15_out1);
        (
            add16_out1,
            constant213_out1,
            constant177_out1,
            constant191_out1,
            constant188_out1,
            constant180_out1,
        )
    }
}
#[derive(Module, Debug)]
pub struct Submodule3 {
    layernormalization3: LayerNorm,
    linear7: Linear,
    conv1d2: Conv1d,
    layernormalization4: LayerNorm,
    linear8: Linear,
    layernormalization5: LayerNorm,
    linear9: Linear,
    linear10: Linear,
    layernormalization6: LayerNorm,
    layernormalization7: LayerNorm,
    linear11: Linear,
    linear12: Linear,
    layernormalization8: LayerNorm,
    linear13: Linear,
    constant45: burn::module::Param<Tensor<1>>,
    conv1d3: Conv1d,
    constant73: burn::module::Param<Tensor<1>>,
    constant13: burn::module::Param<Tensor<2>>,
    constant49: burn::module::Param<Tensor<1>>,
    linear14: Linear,
    #[module(skip)]
    device: Device,
}
impl Submodule3 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let layernormalization3 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear7 = LinearConfig::new(768, 1536).with_bias(true).init(device);
        let conv1d2 = Conv1dConfig::new(768, 768, 31)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(15, 15))
            .with_dilation(1)
            .with_groups(768)
            .with_bias(false)
            .init(device);
        let layernormalization4 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear8 = LinearConfig::new(768, 768).with_bias(true).init(device);
        let layernormalization5 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear9 = LinearConfig::new(768, 3072).with_bias(true).init(device);
        let linear10 = LinearConfig::new(3072, 768).with_bias(true).init(device);
        let layernormalization6 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let layernormalization7 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear11 = LinearConfig::new(768, 3072).with_bias(true).init(device);
        let linear12 = LinearConfig::new(3072, 768).with_bias(true).init(device);
        let layernormalization8 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear13 = LinearConfig::new(768, 3224).with_bias(false).init(device);
        let constant45: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([24], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [24].into(),
        );
        let conv1d3 = Conv1dConfig::new(1664, 4992, 4)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Valid)
            .with_dilation(1)
            .with_groups(1664)
            .with_bias(false)
            .init(device);
        let constant73: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([24], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [24].into(),
        );
        let constant13: burn::module::Param<Tensor<2>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                2,
            >::zeros([24, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [24, 1].into(),
        );
        let constant49: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([1536], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1536].into(),
        );
        let linear14 = LinearConfig::new(1536, 768).with_bias(false).init(device);
        Self {
            layernormalization3,
            linear7,
            conv1d2,
            layernormalization4,
            linear8,
            layernormalization5,
            linear9,
            linear10,
            layernormalization6,
            layernormalization7,
            linear11,
            linear12,
            layernormalization8,
            linear13,
            constant45,
            conv1d3,
            constant73,
            constant13,
            constant49,
            linear14,
            device: device.clone(),
        }
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(
        &self,
        add16_out1: Tensor<3>,
        unsqueeze12_out1: Tensor<3, Bool>,
        constant213_out1: Tensor<1>,
        expand13_out1: Tensor<3, Int>,
        constant177_out1: Tensor<1>,
        concat6_out1: Tensor<1, Int>,
        sub4_out1: i64,
        sub5_out1: i64,
        div4_out1: i64,
        unsqueeze9_out1: Tensor<4, Bool>,
        constant191_out1: Tensor<1>,
        constant188_out1: Tensor<1>,
        concat5_out1: [i64; 4],
        concat7_out1: [i64; 4],
        constant180_out1: [i64; 1],
        concat2_out1: [i64; 3],
        concat3_out1: [i64; 4],
        constant195_out1: Tensor<1>,
        constant199_out1: Tensor<1>,
    ) -> Tensor<3> {
        let layernormalization3_out1 = {
            let dtype = add16_out1.clone().dtype();
            self.layernormalization3
                .forward(add16_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear7_out1 = self.linear7.forward(layernormalization3_out1);
        let split_tensors = linear7_out1.split_with_sizes([768, 768].into(), 2);
        let [split2_out1, split2_out2] = split_tensors.try_into().unwrap();
        let sigmoid4_out1 = burn::tensor::activation::sigmoid(split2_out2);
        let mul22_out1 = split2_out1.mul(sigmoid4_out1);
        let cast37_out1 = 0f32;
        let where9_out1 = mul22_out1.mask_fill(unsqueeze12_out1.clone(), cast37_out1);
        let transpose7_out1 = where9_out1.permute([0, 2, 1]);
        let conv1d2_out1 = self.conv1d2.forward(transpose7_out1);
        let transpose8_out1 = conv1d2_out1.permute([0, 2, 1]);
        let layernormalization4_out1 = {
            let dtype = transpose8_out1.dtype();
            self.layernormalization4
                .forward(transpose8_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let sigmoid5_out1 = burn::tensor::activation::sigmoid(
            layernormalization4_out1.clone(),
        );
        let mul23_out1 = layernormalization4_out1.mul(sigmoid5_out1);
        let linear8_out1 = self.linear8.forward(mul23_out1);
        let add17_out1 = add16_out1.add(linear8_out1);
        let layernormalization5_out1 = {
            let dtype = add17_out1.clone().dtype();
            self.layernormalization5
                .forward(add17_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear9_out1 = self.linear9.forward(layernormalization5_out1);
        let sigmoid6_out1 = burn::tensor::activation::sigmoid(linear9_out1.clone());
        let mul24_out1 = linear9_out1.mul(sigmoid6_out1);
        let linear10_out1 = self.linear10.forward(mul24_out1);
        let mul25_out1 = linear10_out1
            .mul((constant213_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add18_out1 = add17_out1.add(mul25_out1);
        let layernormalization6_out1 = {
            let dtype = add18_out1.dtype();
            self.layernormalization6
                .forward(add18_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let cast36_out1 = 0f32;
        let where10_out1 = layernormalization6_out1
            .mask_fill(unsqueeze12_out1.clone(), cast36_out1);
        let layernormalization7_out1 = {
            let dtype = where10_out1.clone().dtype();
            self.layernormalization7
                .forward(where10_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear11_out1 = self.linear11.forward(layernormalization7_out1);
        let sigmoid7_out1 = burn::tensor::activation::sigmoid(linear11_out1.clone());
        let mul26_out1 = linear11_out1.mul(sigmoid7_out1);
        let linear12_out1 = self.linear12.forward(mul26_out1);
        let mul27_out1 = linear12_out1
            .mul((constant213_out1).unsqueeze_dims(&[0isize, 1isize]));
        let add19_out1 = where10_out1.add(mul27_out1);
        let layernormalization8_out1 = {
            let dtype = add19_out1.clone().dtype();
            self.layernormalization8
                .forward(add19_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let cast35_out1 = 0f32;
        let where11_out1 = layernormalization8_out1
            .mask_fill(unsqueeze12_out1, cast35_out1);
        let gatherelements3_out1 = {
            let axis_size = where11_out1.clone().dims()[1] as i64;
            let negative = expand13_out1.clone().clone().lower_elem(0i64);
            let corrected = expand13_out1.clone().clone() + axis_size;
            let indices = expand13_out1.clone().mask_where(negative, corrected);
            where11_out1.clone().gather(1, indices)
        };
        let concat12_out1 = burn::tensor::Tensor::cat(
            [where11_out1, gatherelements3_out1].into(),
            0,
        );
        let linear13_out1 = self.linear13.forward(concat12_out1);
        let sequenceat7_out1 = linear13_out1.clone().slice(s![.., .., 0..1536]);
        let sequenceat8_out1 = linear13_out1.clone().slice(s![.., .., 1536..3200]);
        let sequenceat9_out1 = linear13_out1.slice(s![.., .., 3200..3224]);
        let sigmoid8_out1 = burn::tensor::activation::sigmoid(sequenceat7_out1.clone());
        let transpose9_out1 = sequenceat8_out1.permute([0, 2, 1]);
        let constant45_out1 = self.constant45.val();
        let add20_out1 = sequenceat9_out1
            .add((constant45_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul28_out1 = sequenceat7_out1.mul(sigmoid8_out1);
        let pad10_out1 = transpose9_out1
            .pad(
                [(0usize, 0usize), (0usize, 0usize), (3usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let conv1d3_out1 = self.conv1d3.forward(pad10_out1);
        let greater2_out1 = add20_out1
            .clone()
            .greater((constant177_out1).unsqueeze_dims(&[0isize, 1isize]));
        let softplus2_out1 = burn::tensor::activation::softplus(add20_out1.clone(), 1.0);
        let shape_data = concat6_out1.to_data();
        let shape_array = shape_data.as_slice::<i64>().unwrap();
        let reshape17_out1 = conv1d3_out1
            .reshape([
                shape_array[0] as usize,
                shape_array[1] as usize,
                shape_array[2] as usize,
                shape_array[3] as usize,
            ]);
        let slice17_out1 = reshape17_out1.clone().slice(s![.., .., 2..3, ..]);
        let slice18_out1 = reshape17_out1.clone().slice(s![.., .., 1..2, ..]);
        let slice19_out1 = reshape17_out1.slice(s![.., .., 0..1, ..]);
        let where12_out1 = softplus2_out1.mask_where(greater2_out1, add20_out1);
        let transpose10_out1 = slice17_out1.permute([2, 0, 3, 1]);
        let transpose11_out1 = slice18_out1.permute([2, 0, 3, 1]);
        let transpose12_out1 = slice19_out1.permute([2, 0, 3, 1]);
        let clip3_out1 = where12_out1.clamp_min(0f64);
        let squeeze8_out1 = transpose10_out1.squeeze_dims::<3>(&[0]);
        let squeeze9_out1 = transpose11_out1.squeeze_dims::<3>(&[0]);
        let squeeze10_out1 = transpose12_out1.squeeze_dims::<3>(&[0]);
        let unsqueeze27_out1: Tensor<4> = clip3_out1.clone().unsqueeze_dims::<4>(&[1]);
        let constant73_out1 = self.constant73.val();
        let mul30_out1 = clip3_out1
            .mul((constant73_out1).unsqueeze_dims(&[0isize, 1isize]));
        let slice20_out1 = squeeze8_out1
            .clone()
            .slice(s![.., 0.. (sub4_out1 as usize), ..]);
        let slice21_out1 = squeeze8_out1
            .clone()
            .slice(s![.., 0.. (sub5_out1 as usize), ..]);
        let slice22_out1 = squeeze8_out1
            .clone()
            .slice(s![.., 0.. (div4_out1 as usize), ..]);
        let slice23_out1 = squeeze9_out1
            .clone()
            .slice(s![.., 0.. (sub4_out1 as usize), ..]);
        let slice24_out1 = squeeze9_out1
            .clone()
            .slice(s![.., 0.. (sub5_out1 as usize), ..]);
        let slice25_out1 = squeeze9_out1
            .clone()
            .slice(s![.., 0.. (div4_out1 as usize), ..]);
        let slice26_out1 = squeeze10_out1.clone().slice(s![.., 3.., ..]);
        let slice27_out1 = squeeze10_out1.clone().slice(s![.., 2.., ..]);
        let slice28_out1 = squeeze10_out1.clone().slice(s![.., 1.., ..]);
        let mul31_out1 = squeeze10_out1.mul(squeeze9_out1);
        let cumsum2_out1 = mul30_out1.cumsum(1);
        let mul32_out1 = slice26_out1.mul(slice23_out1);
        let mul33_out1 = slice27_out1.mul(slice24_out1);
        let mul34_out1 = slice28_out1.mul(slice25_out1);
        let reducesum7_out1 = {
            mul31_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let unsqueeze28_out1: Tensor<4> = cumsum2_out1.clone().unsqueeze_dims::<4>(&[1]);
        let unsqueeze29_out1: Tensor<4> = cumsum2_out1.unsqueeze_dims::<4>(&[2]);
        let reducesum8_out1 = {
            mul32_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let reducesum9_out1 = {
            mul33_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let reducesum10_out1 = {
            mul34_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let sub15_out1 = unsqueeze29_out1.sub(unsqueeze28_out1);
        let pad12_out1 = reducesum8_out1
            .pad(
                [(0usize, 0usize), (3usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(f32::NEG_INFINITY),
            );
        let pad13_out1 = reducesum9_out1
            .pad(
                [(0usize, 0usize), (2usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(f32::NEG_INFINITY),
            );
        let pad14_out1 = reducesum10_out1
            .pad(
                [(0usize, 0usize), (1usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(f32::NEG_INFINITY),
            );
        let unsqueeze30_out1: Tensor<3> = reducesum7_out1.unsqueeze_dims::<3>(&[-1]);
        let where13_out1 = constant191_out1
            .unsqueeze_dims(&[0isize, 1isize, 2isize])
            .mask_where(unsqueeze9_out1, sub15_out1);
        let unsqueeze31_out1: Tensor<3> = pad12_out1.unsqueeze_dims::<3>(&[-1]);
        let unsqueeze32_out1: Tensor<3> = pad13_out1.unsqueeze_dims::<3>(&[-1]);
        let unsqueeze33_out1: Tensor<3> = pad14_out1.unsqueeze_dims::<3>(&[-1]);
        let exp2_out1 = where13_out1.exp();
        let concat13_out1 = burn::tensor::Tensor::cat(
            [unsqueeze30_out1, unsqueeze33_out1, unsqueeze32_out1, unsqueeze31_out1]
                .into(),
            2,
        );
        let div14_out1 = concat13_out1
            .div((constant188_out1).unsqueeze_dims(&[0isize, 1isize]));
        let softmax2_out1 = burn::tensor::activation::softmax(div14_out1, 2);
        let slice29_out1 = softmax2_out1.clone().slice(s![.., 3.., ..]);
        let slice30_out1 = softmax2_out1.clone().slice(s![.., 2.., ..]);
        let slice31_out1 = softmax2_out1.clone().slice(s![.., 1.., ..]);
        let slice32_out1 = softmax2_out1.slice(s![.., .., 0..1]);
        let gather6_out1 = {
            let sliced = slice29_out1.slice(s![.., .., 3]);
            sliced.squeeze_dim::<2usize>(2)
        };
        let gather7_out1 = {
            let sliced = slice30_out1.slice(s![.., .., 2]);
            sliced.squeeze_dim::<2usize>(2)
        };
        let gather8_out1 = {
            let sliced = slice31_out1.slice(s![.., .., 1]);
            sliced.squeeze_dim::<2usize>(2)
        };
        let mul35_out1 = slice32_out1.mul(squeeze8_out1);
        let unsqueeze34_out1: Tensor<3> = gather6_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze35_out1: Tensor<3> = gather7_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze36_out1: Tensor<3> = gather8_out1.unsqueeze_dims::<3>(&[2]);
        let mul36_out1 = unsqueeze34_out1.mul(slice20_out1);
        let mul37_out1 = unsqueeze35_out1.mul(slice21_out1);
        let mul38_out1 = unsqueeze36_out1.mul(slice22_out1);
        let pad15_out1 = mul36_out1
            .pad(
                [(0usize, 0usize), (3usize, 0usize), (0usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let pad16_out1 = mul37_out1
            .pad(
                [(0usize, 0usize), (2usize, 0usize), (0usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let pad17_out1 = mul38_out1
            .pad(
                [(0usize, 0usize), (1usize, 0usize), (0usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let add21_out1 = mul35_out1.add(pad17_out1);
        let add22_out1 = add21_out1.add(pad16_out1);
        let add23_out1 = add22_out1.add(pad15_out1);
        let sigmoid9_out1 = burn::tensor::activation::sigmoid(add23_out1.clone());
        let mul39_out1 = add23_out1.mul(sigmoid9_out1);
        let sequenceat10_out1 = mul39_out1.clone().slice(s![.., .., 0..1536]);
        let sequenceat11_out1 = mul39_out1.clone().slice(s![.., .., 1600..1664]);
        let sequenceat12_out1 = mul39_out1.slice(s![.., .., 1536..1600]);
        let reshape18_out1 = sequenceat10_out1.reshape(concat5_out1);
        let reshape19_out1 = sequenceat11_out1.reshape(concat7_out1);
        let reshape20_out1 = sequenceat12_out1.reshape(concat7_out1);
        let constant13_out1 = self.constant13.val();
        let mul40_out1 = (constant13_out1)
            .unsqueeze_dims(&[0isize, 1isize])
            .mul(reshape18_out1.clone());
        let shape9_out1: [i64; 1] = {
            let axes = &reshape19_out1.clone().dims()[3..4];
            let mut output = [0i64; 1];
            for i in 0..1 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape10_out1: [i64; 2] = {
            let axes = &reshape19_out1.clone().dims()[0..2];
            let mut output = [0i64; 2];
            for i in 0..2 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze37_out1: Tensor<5> = reshape19_out1.unsqueeze_dims::<5>(&[3]);
        let shape11_out1: [i64; 1] = {
            let axes = &reshape20_out1.clone().dims()[3..4];
            let mut output = [0i64; 1];
            for i in 0..1 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape12_out1: [i64; 2] = {
            let axes = &reshape20_out1.clone().dims()[0..2];
            let mut output = [0i64; 2];
            for i in 0..2 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze38_out1: Tensor<5> = reshape20_out1.unsqueeze_dims::<5>(&[3]);
        let concat14_out1: [i64; 4usize] = [
            &shape10_out1[..],
            &constant180_out1[..],
            &shape9_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let expand16_out1 = {
            let onnx_shape: [i64; 5usize] = [1, 1, 1, 24, 1];
            let input_dims = unsqueeze37_out1.dims();
            let mut shape = onnx_shape;
            #[allow(clippy::needless_range_loop)]
            for i in 0..5usize {
                let dim_offset = i;
                if shape[dim_offset] == 1 && input_dims[i] > 1 {
                    shape[dim_offset] = input_dims[i] as i64;
                }
            }
            unsqueeze37_out1.expand(shape)
        };
        let concat15_out1: [i64; 4usize] = [
            &shape12_out1[..],
            &constant180_out1[..],
            &shape11_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let expand17_out1 = {
            let onnx_shape: [i64; 5usize] = [1, 1, 1, 24, 1];
            let input_dims = unsqueeze38_out1.dims();
            let mut shape = onnx_shape;
            #[allow(clippy::needless_range_loop)]
            for i in 0..5usize {
                let dim_offset = i;
                if shape[dim_offset] == 1 && input_dims[i] > 1 {
                    shape[dim_offset] = input_dims[i] as i64;
                }
            }
            unsqueeze38_out1.expand(shape)
        };
        let reshape21_out1 = expand16_out1.reshape(concat14_out1);
        let reshape22_out1 = expand17_out1.reshape(concat15_out1);
        let einsum3_out1: Tensor<4> = Tensor::einsum(
            "bthn,bshn->btsh",
            [reshape21_out1.into(), reshape22_out1.into()],
        );
        let mul41_out1 = einsum3_out1.mul(exp2_out1);
        let mul42_out1 = mul41_out1.mul(unsqueeze27_out1);
        let einsum4_out1: Tensor<4> = Tensor::einsum(
            "btsh,bshp->bthp",
            [mul42_out1.into(), reshape18_out1.into()],
        );
        let add24_out1 = einsum4_out1.add(mul40_out1);
        let reshape23_out1 = add24_out1.reshape(concat2_out1);
        let mul43_out1 = reshape23_out1.mul(mul28_out1);
        let reshape24_out1 = mul43_out1.reshape(concat3_out1);
        let pow4_out1 = reshape24_out1
            .clone()
            .powf((constant195_out1).unsqueeze_dims(&[0isize, 1isize, 2isize]));
        let reducemean3_out1 = { pow4_out1.mean_dim(3usize) };
        let add25_out1 = reducemean3_out1
            .add((constant199_out1).unsqueeze_dims(&[0isize, 1isize, 2isize]));
        let sqrt3_out1 = add25_out1.sqrt();
        let div15_out1 = reshape24_out1.div(sqrt3_out1);
        let reshape25_out1 = div15_out1.reshape(concat2_out1);
        let constant49_out1 = self.constant49.val();
        let mul44_out1 = reshape25_out1
            .mul((constant49_out1).unsqueeze_dims(&[0isize, 1isize]));
        let linear14_out1 = self.linear14.forward(mul44_out1);
        let dim_size = linear14_out1.dims()[0];
        let chunk = dim_size.div_ceil(2);
        let sizes: alloc::vec::Vec<usize> = (0..2)
            .map(|i| chunk.min(dim_size.saturating_sub(i * chunk)))
            .collect();
        let split_tensors = {
            let mut start = 0;
            sizes
                .into_iter()
                .map(|size: usize| {
                    let end = start + size;
                    let part = linear14_out1.clone().slice_dim(0, start..end);
                    start = end;
                    part
                })
                .collect::<alloc::vec::Vec<_>>()
        };
        let [split3_out1, split3_out2] = split_tensors.try_into().unwrap();
        let gatherelements4_out1 = {
            let axis_size = split3_out2.dims()[1] as i64;
            let negative = expand13_out1.clone().lower_elem(0i64);
            let corrected = expand13_out1.clone() + axis_size;
            let indices = expand13_out1.mask_where(negative, corrected);
            split3_out2.gather(1, indices)
        };
        let add26_out1 = split3_out1.add(gatherelements4_out1);
        let add27_out1 = add19_out1.add(add26_out1);
        add27_out1
    }
}
#[derive(Module, Debug)]
pub struct Submodule4 {
    layernormalization9: LayerNorm,
    linear15: Linear,
    conv1d4: Conv1d,
    layernormalization10: LayerNorm,
    linear16: Linear,
    layernormalization11: LayerNorm,
    linear17: Linear,
    linear18: Linear,
    layernormalization12: LayerNorm,
    layernormalization13: LayerNorm,
    linear19: Linear,
    linear20: Linear,
    layernormalization14: LayerNorm,
    linear21: Linear,
    constant70: burn::module::Param<Tensor<1>>,
    conv1d5: Conv1d,
    constant101: burn::module::Param<Tensor<1>>,
    constant48: burn::module::Param<Tensor<2>>,
    constant74: burn::module::Param<Tensor<1>>,
    linear22: Linear,
    #[module(skip)]
    device: Device,
}
impl Submodule4 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let layernormalization9 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear15 = LinearConfig::new(768, 1536).with_bias(true).init(device);
        let conv1d4 = Conv1dConfig::new(768, 768, 31)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(15, 15))
            .with_dilation(1)
            .with_groups(768)
            .with_bias(false)
            .init(device);
        let layernormalization10 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear16 = LinearConfig::new(768, 768).with_bias(true).init(device);
        let layernormalization11 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear17 = LinearConfig::new(768, 3072).with_bias(true).init(device);
        let linear18 = LinearConfig::new(3072, 768).with_bias(true).init(device);
        let layernormalization12 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let layernormalization13 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear19 = LinearConfig::new(768, 3072).with_bias(true).init(device);
        let linear20 = LinearConfig::new(3072, 768).with_bias(true).init(device);
        let layernormalization14 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear21 = LinearConfig::new(768, 3224).with_bias(false).init(device);
        let constant70: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([24], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [24].into(),
        );
        let conv1d5 = Conv1dConfig::new(1664, 4992, 4)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Valid)
            .with_dilation(1)
            .with_groups(1664)
            .with_bias(false)
            .init(device);
        let constant101: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([24], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [24].into(),
        );
        let constant48: burn::module::Param<Tensor<2>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                2,
            >::zeros([24, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [24, 1].into(),
        );
        let constant74: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([1536], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1536].into(),
        );
        let linear22 = LinearConfig::new(1536, 768).with_bias(false).init(device);
        Self {
            layernormalization9,
            linear15,
            conv1d4,
            layernormalization10,
            linear16,
            layernormalization11,
            linear17,
            linear18,
            layernormalization12,
            layernormalization13,
            linear19,
            linear20,
            layernormalization14,
            linear21,
            constant70,
            conv1d5,
            constant101,
            constant48,
            constant74,
            linear22,
            device: device.clone(),
        }
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(
        &self,
        add27_out1: Tensor<3>,
        unsqueeze12_out1: Tensor<3, Bool>,
        constant213_out1: Tensor<1>,
        expand13_out1: Tensor<3, Int>,
        constant177_out1: Tensor<1>,
        concat6_out1: Tensor<1, Int>,
        sub4_out1: i64,
        sub5_out1: i64,
        div4_out1: i64,
        unsqueeze9_out1: Tensor<4, Bool>,
        constant191_out1: Tensor<1>,
        constant188_out1: Tensor<1>,
        concat5_out1: [i64; 4],
        concat7_out1: [i64; 4],
        constant180_out1: [i64; 1],
        concat2_out1: [i64; 3],
        concat3_out1: [i64; 4],
        constant195_out1: Tensor<1>,
        constant199_out1: Tensor<1>,
    ) -> Tensor<3> {
        let layernormalization9_out1 = {
            let dtype = add27_out1.clone().dtype();
            self.layernormalization9
                .forward(add27_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear15_out1 = self.linear15.forward(layernormalization9_out1);
        let split_tensors = linear15_out1.split_with_sizes([768, 768].into(), 2);
        let [split4_out1, split4_out2] = split_tensors.try_into().unwrap();
        let sigmoid10_out1 = burn::tensor::activation::sigmoid(split4_out2);
        let mul45_out1 = split4_out1.mul(sigmoid10_out1);
        let cast34_out1 = 0f32;
        let where14_out1 = mul45_out1.mask_fill(unsqueeze12_out1.clone(), cast34_out1);
        let transpose13_out1 = where14_out1.permute([0, 2, 1]);
        let conv1d4_out1 = self.conv1d4.forward(transpose13_out1);
        let transpose14_out1 = conv1d4_out1.permute([0, 2, 1]);
        let layernormalization10_out1 = {
            let dtype = transpose14_out1.dtype();
            self.layernormalization10
                .forward(transpose14_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let sigmoid11_out1 = burn::tensor::activation::sigmoid(
            layernormalization10_out1.clone(),
        );
        let mul46_out1 = layernormalization10_out1.mul(sigmoid11_out1);
        let linear16_out1 = self.linear16.forward(mul46_out1);
        let add28_out1 = add27_out1.add(linear16_out1);
        let layernormalization11_out1 = {
            let dtype = add28_out1.clone().dtype();
            self.layernormalization11
                .forward(add28_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear17_out1 = self.linear17.forward(layernormalization11_out1);
        let sigmoid12_out1 = burn::tensor::activation::sigmoid(linear17_out1.clone());
        let mul47_out1 = linear17_out1.mul(sigmoid12_out1);
        let linear18_out1 = self.linear18.forward(mul47_out1);
        let mul48_out1 = linear18_out1
            .mul((constant213_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add29_out1 = add28_out1.add(mul48_out1);
        let layernormalization12_out1 = {
            let dtype = add29_out1.dtype();
            self.layernormalization12
                .forward(add29_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let cast33_out1 = 0f32;
        let where15_out1 = layernormalization12_out1
            .mask_fill(unsqueeze12_out1.clone(), cast33_out1);
        let layernormalization13_out1 = {
            let dtype = where15_out1.clone().dtype();
            self.layernormalization13
                .forward(where15_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear19_out1 = self.linear19.forward(layernormalization13_out1);
        let sigmoid13_out1 = burn::tensor::activation::sigmoid(linear19_out1.clone());
        let mul49_out1 = linear19_out1.mul(sigmoid13_out1);
        let linear20_out1 = self.linear20.forward(mul49_out1);
        let mul50_out1 = linear20_out1
            .mul((constant213_out1).unsqueeze_dims(&[0isize, 1isize]));
        let add30_out1 = where15_out1.add(mul50_out1);
        let layernormalization14_out1 = {
            let dtype = add30_out1.clone().dtype();
            self.layernormalization14
                .forward(add30_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let cast32_out1 = 0f32;
        let where16_out1 = layernormalization14_out1
            .mask_fill(unsqueeze12_out1, cast32_out1);
        let gatherelements5_out1 = {
            let axis_size = where16_out1.clone().dims()[1] as i64;
            let negative = expand13_out1.clone().clone().lower_elem(0i64);
            let corrected = expand13_out1.clone().clone() + axis_size;
            let indices = expand13_out1.clone().mask_where(negative, corrected);
            where16_out1.clone().gather(1, indices)
        };
        let concat16_out1 = burn::tensor::Tensor::cat(
            [where16_out1, gatherelements5_out1].into(),
            0,
        );
        let linear21_out1 = self.linear21.forward(concat16_out1);
        let sequenceat13_out1 = linear21_out1.clone().slice(s![.., .., 0..1536]);
        let sequenceat14_out1 = linear21_out1.clone().slice(s![.., .., 1536..3200]);
        let sequenceat15_out1 = linear21_out1.slice(s![.., .., 3200..3224]);
        let sigmoid14_out1 = burn::tensor::activation::sigmoid(
            sequenceat13_out1.clone(),
        );
        let transpose15_out1 = sequenceat14_out1.permute([0, 2, 1]);
        let constant70_out1 = self.constant70.val();
        let add31_out1 = sequenceat15_out1
            .add((constant70_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul51_out1 = sequenceat13_out1.mul(sigmoid14_out1);
        let pad18_out1 = transpose15_out1
            .pad(
                [(0usize, 0usize), (0usize, 0usize), (3usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let conv1d5_out1 = self.conv1d5.forward(pad18_out1);
        let greater3_out1 = add31_out1
            .clone()
            .greater((constant177_out1).unsqueeze_dims(&[0isize, 1isize]));
        let softplus3_out1 = burn::tensor::activation::softplus(add31_out1.clone(), 1.0);
        let shape_data = concat6_out1.to_data();
        let shape_array = shape_data.as_slice::<i64>().unwrap();
        let reshape26_out1 = conv1d5_out1
            .reshape([
                shape_array[0] as usize,
                shape_array[1] as usize,
                shape_array[2] as usize,
                shape_array[3] as usize,
            ]);
        let slice33_out1 = reshape26_out1.clone().slice(s![.., .., 2..3, ..]);
        let slice34_out1 = reshape26_out1.clone().slice(s![.., .., 1..2, ..]);
        let slice35_out1 = reshape26_out1.slice(s![.., .., 0..1, ..]);
        let where17_out1 = softplus3_out1.mask_where(greater3_out1, add31_out1);
        let transpose16_out1 = slice33_out1.permute([2, 0, 3, 1]);
        let transpose17_out1 = slice34_out1.permute([2, 0, 3, 1]);
        let transpose18_out1 = slice35_out1.permute([2, 0, 3, 1]);
        let clip4_out1 = where17_out1.clamp_min(0f64);
        let squeeze11_out1 = transpose16_out1.squeeze_dims::<3>(&[0]);
        let squeeze12_out1 = transpose17_out1.squeeze_dims::<3>(&[0]);
        let squeeze13_out1 = transpose18_out1.squeeze_dims::<3>(&[0]);
        let unsqueeze39_out1: Tensor<4> = clip4_out1.clone().unsqueeze_dims::<4>(&[1]);
        let constant101_out1 = self.constant101.val();
        let mul53_out1 = clip4_out1
            .mul((constant101_out1).unsqueeze_dims(&[0isize, 1isize]));
        let slice36_out1 = squeeze11_out1
            .clone()
            .slice(s![.., 0.. (sub4_out1 as usize), ..]);
        let slice37_out1 = squeeze11_out1
            .clone()
            .slice(s![.., 0.. (sub5_out1 as usize), ..]);
        let slice38_out1 = squeeze11_out1
            .clone()
            .slice(s![.., 0.. (div4_out1 as usize), ..]);
        let slice39_out1 = squeeze12_out1
            .clone()
            .slice(s![.., 0.. (sub4_out1 as usize), ..]);
        let slice40_out1 = squeeze12_out1
            .clone()
            .slice(s![.., 0.. (sub5_out1 as usize), ..]);
        let slice41_out1 = squeeze12_out1
            .clone()
            .slice(s![.., 0.. (div4_out1 as usize), ..]);
        let slice42_out1 = squeeze13_out1.clone().slice(s![.., 3.., ..]);
        let slice43_out1 = squeeze13_out1.clone().slice(s![.., 2.., ..]);
        let slice44_out1 = squeeze13_out1.clone().slice(s![.., 1.., ..]);
        let mul54_out1 = squeeze13_out1.mul(squeeze12_out1);
        let cumsum3_out1 = mul53_out1.cumsum(1);
        let mul55_out1 = slice42_out1.mul(slice39_out1);
        let mul56_out1 = slice43_out1.mul(slice40_out1);
        let mul57_out1 = slice44_out1.mul(slice41_out1);
        let reducesum11_out1 = {
            mul54_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let unsqueeze40_out1: Tensor<4> = cumsum3_out1.clone().unsqueeze_dims::<4>(&[1]);
        let unsqueeze41_out1: Tensor<4> = cumsum3_out1.unsqueeze_dims::<4>(&[2]);
        let reducesum12_out1 = {
            mul55_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let reducesum13_out1 = {
            mul56_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let reducesum14_out1 = {
            mul57_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let sub16_out1 = unsqueeze41_out1.sub(unsqueeze40_out1);
        let pad20_out1 = reducesum12_out1
            .pad(
                [(0usize, 0usize), (3usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(f32::NEG_INFINITY),
            );
        let pad21_out1 = reducesum13_out1
            .pad(
                [(0usize, 0usize), (2usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(f32::NEG_INFINITY),
            );
        let pad22_out1 = reducesum14_out1
            .pad(
                [(0usize, 0usize), (1usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(f32::NEG_INFINITY),
            );
        let unsqueeze42_out1: Tensor<3> = reducesum11_out1.unsqueeze_dims::<3>(&[-1]);
        let where18_out1 = constant191_out1
            .unsqueeze_dims(&[0isize, 1isize, 2isize])
            .mask_where(unsqueeze9_out1, sub16_out1);
        let unsqueeze43_out1: Tensor<3> = pad20_out1.unsqueeze_dims::<3>(&[-1]);
        let unsqueeze44_out1: Tensor<3> = pad21_out1.unsqueeze_dims::<3>(&[-1]);
        let unsqueeze45_out1: Tensor<3> = pad22_out1.unsqueeze_dims::<3>(&[-1]);
        let exp3_out1 = where18_out1.exp();
        let concat17_out1 = burn::tensor::Tensor::cat(
            [unsqueeze42_out1, unsqueeze45_out1, unsqueeze44_out1, unsqueeze43_out1]
                .into(),
            2,
        );
        let div17_out1 = concat17_out1
            .div((constant188_out1).unsqueeze_dims(&[0isize, 1isize]));
        let softmax3_out1 = burn::tensor::activation::softmax(div17_out1, 2);
        let slice45_out1 = softmax3_out1.clone().slice(s![.., 3.., ..]);
        let slice46_out1 = softmax3_out1.clone().slice(s![.., 2.., ..]);
        let slice47_out1 = softmax3_out1.clone().slice(s![.., 1.., ..]);
        let slice48_out1 = softmax3_out1.slice(s![.., .., 0..1]);
        let gather9_out1 = {
            let sliced = slice45_out1.slice(s![.., .., 3]);
            sliced.squeeze_dim::<2usize>(2)
        };
        let gather10_out1 = {
            let sliced = slice46_out1.slice(s![.., .., 2]);
            sliced.squeeze_dim::<2usize>(2)
        };
        let gather11_out1 = {
            let sliced = slice47_out1.slice(s![.., .., 1]);
            sliced.squeeze_dim::<2usize>(2)
        };
        let mul58_out1 = slice48_out1.mul(squeeze11_out1);
        let unsqueeze46_out1: Tensor<3> = gather9_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze47_out1: Tensor<3> = gather10_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze48_out1: Tensor<3> = gather11_out1.unsqueeze_dims::<3>(&[2]);
        let mul59_out1 = unsqueeze46_out1.mul(slice36_out1);
        let mul60_out1 = unsqueeze47_out1.mul(slice37_out1);
        let mul61_out1 = unsqueeze48_out1.mul(slice38_out1);
        let pad23_out1 = mul59_out1
            .pad(
                [(0usize, 0usize), (3usize, 0usize), (0usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let pad24_out1 = mul60_out1
            .pad(
                [(0usize, 0usize), (2usize, 0usize), (0usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let pad25_out1 = mul61_out1
            .pad(
                [(0usize, 0usize), (1usize, 0usize), (0usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let add32_out1 = mul58_out1.add(pad25_out1);
        let add33_out1 = add32_out1.add(pad24_out1);
        let add34_out1 = add33_out1.add(pad23_out1);
        let sigmoid15_out1 = burn::tensor::activation::sigmoid(add34_out1.clone());
        let mul62_out1 = add34_out1.mul(sigmoid15_out1);
        let sequenceat16_out1 = mul62_out1.clone().slice(s![.., .., 0..1536]);
        let sequenceat17_out1 = mul62_out1.clone().slice(s![.., .., 1600..1664]);
        let sequenceat18_out1 = mul62_out1.slice(s![.., .., 1536..1600]);
        let reshape27_out1 = sequenceat16_out1.reshape(concat5_out1);
        let reshape28_out1 = sequenceat17_out1.reshape(concat7_out1);
        let reshape29_out1 = sequenceat18_out1.reshape(concat7_out1);
        let constant48_out1 = self.constant48.val();
        let mul63_out1 = (constant48_out1)
            .unsqueeze_dims(&[0isize, 1isize])
            .mul(reshape27_out1.clone());
        let shape13_out1: [i64; 1] = {
            let axes = &reshape28_out1.clone().dims()[3..4];
            let mut output = [0i64; 1];
            for i in 0..1 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape14_out1: [i64; 2] = {
            let axes = &reshape28_out1.clone().dims()[0..2];
            let mut output = [0i64; 2];
            for i in 0..2 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze49_out1: Tensor<5> = reshape28_out1.unsqueeze_dims::<5>(&[3]);
        let shape15_out1: [i64; 1] = {
            let axes = &reshape29_out1.clone().dims()[3..4];
            let mut output = [0i64; 1];
            for i in 0..1 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape16_out1: [i64; 2] = {
            let axes = &reshape29_out1.clone().dims()[0..2];
            let mut output = [0i64; 2];
            for i in 0..2 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze50_out1: Tensor<5> = reshape29_out1.unsqueeze_dims::<5>(&[3]);
        let concat18_out1: [i64; 4usize] = [
            &shape14_out1[..],
            &constant180_out1[..],
            &shape13_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let expand18_out1 = {
            let onnx_shape: [i64; 5usize] = [1, 1, 1, 24, 1];
            let input_dims = unsqueeze49_out1.dims();
            let mut shape = onnx_shape;
            #[allow(clippy::needless_range_loop)]
            for i in 0..5usize {
                let dim_offset = i;
                if shape[dim_offset] == 1 && input_dims[i] > 1 {
                    shape[dim_offset] = input_dims[i] as i64;
                }
            }
            unsqueeze49_out1.expand(shape)
        };
        let concat19_out1: [i64; 4usize] = [
            &shape16_out1[..],
            &constant180_out1[..],
            &shape15_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let expand19_out1 = {
            let onnx_shape: [i64; 5usize] = [1, 1, 1, 24, 1];
            let input_dims = unsqueeze50_out1.dims();
            let mut shape = onnx_shape;
            #[allow(clippy::needless_range_loop)]
            for i in 0..5usize {
                let dim_offset = i;
                if shape[dim_offset] == 1 && input_dims[i] > 1 {
                    shape[dim_offset] = input_dims[i] as i64;
                }
            }
            unsqueeze50_out1.expand(shape)
        };
        let reshape30_out1 = expand18_out1.reshape(concat18_out1);
        let reshape31_out1 = expand19_out1.reshape(concat19_out1);
        let einsum5_out1: Tensor<4> = Tensor::einsum(
            "bthn,bshn->btsh",
            [reshape30_out1.into(), reshape31_out1.into()],
        );
        let mul64_out1 = einsum5_out1.mul(exp3_out1);
        let mul65_out1 = mul64_out1.mul(unsqueeze39_out1);
        let einsum6_out1: Tensor<4> = Tensor::einsum(
            "btsh,bshp->bthp",
            [mul65_out1.into(), reshape27_out1.into()],
        );
        let add35_out1 = einsum6_out1.add(mul63_out1);
        let reshape32_out1 = add35_out1.reshape(concat2_out1);
        let mul66_out1 = reshape32_out1.mul(mul51_out1);
        let reshape33_out1 = mul66_out1.reshape(concat3_out1);
        let pow5_out1 = reshape33_out1
            .clone()
            .powf((constant195_out1).unsqueeze_dims(&[0isize, 1isize, 2isize]));
        let reducemean4_out1 = { pow5_out1.mean_dim(3usize) };
        let add36_out1 = reducemean4_out1
            .add((constant199_out1).unsqueeze_dims(&[0isize, 1isize, 2isize]));
        let sqrt4_out1 = add36_out1.sqrt();
        let div18_out1 = reshape33_out1.div(sqrt4_out1);
        let reshape34_out1 = div18_out1.reshape(concat2_out1);
        let constant74_out1 = self.constant74.val();
        let mul67_out1 = reshape34_out1
            .mul((constant74_out1).unsqueeze_dims(&[0isize, 1isize]));
        let linear22_out1 = self.linear22.forward(mul67_out1);
        let dim_size = linear22_out1.dims()[0];
        let chunk = dim_size.div_ceil(2);
        let sizes: alloc::vec::Vec<usize> = (0..2)
            .map(|i| chunk.min(dim_size.saturating_sub(i * chunk)))
            .collect();
        let split_tensors = {
            let mut start = 0;
            sizes
                .into_iter()
                .map(|size: usize| {
                    let end = start + size;
                    let part = linear22_out1.clone().slice_dim(0, start..end);
                    start = end;
                    part
                })
                .collect::<alloc::vec::Vec<_>>()
        };
        let [split5_out1, split5_out2] = split_tensors.try_into().unwrap();
        let gatherelements6_out1 = {
            let axis_size = split5_out2.dims()[1] as i64;
            let negative = expand13_out1.clone().lower_elem(0i64);
            let corrected = expand13_out1.clone() + axis_size;
            let indices = expand13_out1.mask_where(negative, corrected);
            split5_out2.gather(1, indices)
        };
        let add37_out1 = split5_out1.add(gatherelements6_out1);
        let add38_out1 = add30_out1.add(add37_out1);
        add38_out1
    }
}
#[derive(Module, Debug)]
pub struct Submodule5 {
    layernormalization15: LayerNorm,
    linear23: Linear,
    conv1d6: Conv1d,
    layernormalization16: LayerNorm,
    linear24: Linear,
    layernormalization17: LayerNorm,
    linear25: Linear,
    linear26: Linear,
    layernormalization18: LayerNorm,
    layernormalization19: LayerNorm,
    linear27: Linear,
    linear28: Linear,
    layernormalization20: LayerNorm,
    linear29: Linear,
    constant99: burn::module::Param<Tensor<1>>,
    conv1d7: Conv1d,
    constant20: burn::module::Param<Tensor<1>>,
    constant126: burn::module::Param<Tensor<2>>,
    constant103: burn::module::Param<Tensor<1>>,
    linear30: Linear,
    #[module(skip)]
    device: Device,
}
impl Submodule5 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let layernormalization15 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear23 = LinearConfig::new(768, 1536).with_bias(true).init(device);
        let conv1d6 = Conv1dConfig::new(768, 768, 31)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(15, 15))
            .with_dilation(1)
            .with_groups(768)
            .with_bias(false)
            .init(device);
        let layernormalization16 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear24 = LinearConfig::new(768, 768).with_bias(true).init(device);
        let layernormalization17 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear25 = LinearConfig::new(768, 3072).with_bias(true).init(device);
        let linear26 = LinearConfig::new(3072, 768).with_bias(true).init(device);
        let layernormalization18 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let layernormalization19 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear27 = LinearConfig::new(768, 3072).with_bias(true).init(device);
        let linear28 = LinearConfig::new(3072, 768).with_bias(true).init(device);
        let layernormalization20 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear29 = LinearConfig::new(768, 3224).with_bias(false).init(device);
        let constant99: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([24], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [24].into(),
        );
        let conv1d7 = Conv1dConfig::new(1664, 4992, 4)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Valid)
            .with_dilation(1)
            .with_groups(1664)
            .with_bias(false)
            .init(device);
        let constant20: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([24], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [24].into(),
        );
        let constant126: burn::module::Param<Tensor<2>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                2,
            >::zeros([24, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [24, 1].into(),
        );
        let constant103: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([1536], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1536].into(),
        );
        let linear30 = LinearConfig::new(1536, 768).with_bias(false).init(device);
        Self {
            layernormalization15,
            linear23,
            conv1d6,
            layernormalization16,
            linear24,
            layernormalization17,
            linear25,
            linear26,
            layernormalization18,
            layernormalization19,
            linear27,
            linear28,
            layernormalization20,
            linear29,
            constant99,
            conv1d7,
            constant20,
            constant126,
            constant103,
            linear30,
            device: device.clone(),
        }
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(
        &self,
        add38_out1: Tensor<3>,
        unsqueeze12_out1: Tensor<3, Bool>,
        constant213_out1: Tensor<1>,
        expand13_out1: Tensor<3, Int>,
        constant177_out1: Tensor<1>,
        concat6_out1: Tensor<1, Int>,
        sub4_out1: i64,
        sub5_out1: i64,
        div4_out1: i64,
        unsqueeze9_out1: Tensor<4, Bool>,
        constant191_out1: Tensor<1>,
        constant188_out1: Tensor<1>,
        concat5_out1: [i64; 4],
        concat7_out1: [i64; 4],
        constant180_out1: [i64; 1],
        concat2_out1: [i64; 3],
        concat3_out1: [i64; 4],
        constant195_out1: Tensor<1>,
        constant199_out1: Tensor<1>,
    ) -> Tensor<3> {
        let layernormalization15_out1 = {
            let dtype = add38_out1.clone().dtype();
            self.layernormalization15
                .forward(add38_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear23_out1 = self.linear23.forward(layernormalization15_out1);
        let split_tensors = linear23_out1.split_with_sizes([768, 768].into(), 2);
        let [split6_out1, split6_out2] = split_tensors.try_into().unwrap();
        let sigmoid16_out1 = burn::tensor::activation::sigmoid(split6_out2);
        let mul68_out1 = split6_out1.mul(sigmoid16_out1);
        let cast31_out1 = 0f32;
        let where19_out1 = mul68_out1.mask_fill(unsqueeze12_out1.clone(), cast31_out1);
        let transpose19_out1 = where19_out1.permute([0, 2, 1]);
        let conv1d6_out1 = self.conv1d6.forward(transpose19_out1);
        let transpose20_out1 = conv1d6_out1.permute([0, 2, 1]);
        let layernormalization16_out1 = {
            let dtype = transpose20_out1.dtype();
            self.layernormalization16
                .forward(transpose20_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let sigmoid17_out1 = burn::tensor::activation::sigmoid(
            layernormalization16_out1.clone(),
        );
        let mul69_out1 = layernormalization16_out1.mul(sigmoid17_out1);
        let linear24_out1 = self.linear24.forward(mul69_out1);
        let add39_out1 = add38_out1.add(linear24_out1);
        let layernormalization17_out1 = {
            let dtype = add39_out1.clone().dtype();
            self.layernormalization17
                .forward(add39_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear25_out1 = self.linear25.forward(layernormalization17_out1);
        let sigmoid18_out1 = burn::tensor::activation::sigmoid(linear25_out1.clone());
        let mul70_out1 = linear25_out1.mul(sigmoid18_out1);
        let linear26_out1 = self.linear26.forward(mul70_out1);
        let mul71_out1 = linear26_out1
            .mul((constant213_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add40_out1 = add39_out1.add(mul71_out1);
        let layernormalization18_out1 = {
            let dtype = add40_out1.dtype();
            self.layernormalization18
                .forward(add40_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let cast30_out1 = 0f32;
        let where20_out1 = layernormalization18_out1
            .mask_fill(unsqueeze12_out1.clone(), cast30_out1);
        let layernormalization19_out1 = {
            let dtype = where20_out1.clone().dtype();
            self.layernormalization19
                .forward(where20_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear27_out1 = self.linear27.forward(layernormalization19_out1);
        let sigmoid19_out1 = burn::tensor::activation::sigmoid(linear27_out1.clone());
        let mul72_out1 = linear27_out1.mul(sigmoid19_out1);
        let linear28_out1 = self.linear28.forward(mul72_out1);
        let mul73_out1 = linear28_out1
            .mul((constant213_out1).unsqueeze_dims(&[0isize, 1isize]));
        let add41_out1 = where20_out1.add(mul73_out1);
        let layernormalization20_out1 = {
            let dtype = add41_out1.clone().dtype();
            self.layernormalization20
                .forward(add41_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let cast29_out1 = 0f32;
        let where21_out1 = layernormalization20_out1
            .mask_fill(unsqueeze12_out1, cast29_out1);
        let gatherelements7_out1 = {
            let axis_size = where21_out1.clone().dims()[1] as i64;
            let negative = expand13_out1.clone().clone().lower_elem(0i64);
            let corrected = expand13_out1.clone().clone() + axis_size;
            let indices = expand13_out1.clone().mask_where(negative, corrected);
            where21_out1.clone().gather(1, indices)
        };
        let concat20_out1 = burn::tensor::Tensor::cat(
            [where21_out1, gatherelements7_out1].into(),
            0,
        );
        let linear29_out1 = self.linear29.forward(concat20_out1);
        let sequenceat19_out1 = linear29_out1.clone().slice(s![.., .., 0..1536]);
        let sequenceat20_out1 = linear29_out1.clone().slice(s![.., .., 1536..3200]);
        let sequenceat21_out1 = linear29_out1.slice(s![.., .., 3200..3224]);
        let sigmoid20_out1 = burn::tensor::activation::sigmoid(
            sequenceat19_out1.clone(),
        );
        let transpose21_out1 = sequenceat20_out1.permute([0, 2, 1]);
        let constant99_out1 = self.constant99.val();
        let add42_out1 = sequenceat21_out1
            .add((constant99_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul74_out1 = sequenceat19_out1.mul(sigmoid20_out1);
        let pad26_out1 = transpose21_out1
            .pad(
                [(0usize, 0usize), (0usize, 0usize), (3usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let conv1d7_out1 = self.conv1d7.forward(pad26_out1);
        let greater4_out1 = add42_out1
            .clone()
            .greater((constant177_out1).unsqueeze_dims(&[0isize, 1isize]));
        let softplus4_out1 = burn::tensor::activation::softplus(add42_out1.clone(), 1.0);
        let shape_data = concat6_out1.to_data();
        let shape_array = shape_data.as_slice::<i64>().unwrap();
        let reshape35_out1 = conv1d7_out1
            .reshape([
                shape_array[0] as usize,
                shape_array[1] as usize,
                shape_array[2] as usize,
                shape_array[3] as usize,
            ]);
        let slice49_out1 = reshape35_out1.clone().slice(s![.., .., 2..3, ..]);
        let slice50_out1 = reshape35_out1.clone().slice(s![.., .., 1..2, ..]);
        let slice51_out1 = reshape35_out1.slice(s![.., .., 0..1, ..]);
        let where22_out1 = softplus4_out1.mask_where(greater4_out1, add42_out1);
        let transpose22_out1 = slice49_out1.permute([2, 0, 3, 1]);
        let transpose23_out1 = slice50_out1.permute([2, 0, 3, 1]);
        let transpose24_out1 = slice51_out1.permute([2, 0, 3, 1]);
        let clip5_out1 = where22_out1.clamp_min(0f64);
        let squeeze14_out1 = transpose22_out1.squeeze_dims::<3>(&[0]);
        let squeeze15_out1 = transpose23_out1.squeeze_dims::<3>(&[0]);
        let squeeze16_out1 = transpose24_out1.squeeze_dims::<3>(&[0]);
        let unsqueeze51_out1: Tensor<4> = clip5_out1.clone().unsqueeze_dims::<4>(&[1]);
        let constant20_out1 = self.constant20.val();
        let mul76_out1 = clip5_out1
            .mul((constant20_out1).unsqueeze_dims(&[0isize, 1isize]));
        let slice52_out1 = squeeze14_out1
            .clone()
            .slice(s![.., 0.. (sub4_out1 as usize), ..]);
        let slice53_out1 = squeeze14_out1
            .clone()
            .slice(s![.., 0.. (sub5_out1 as usize), ..]);
        let slice54_out1 = squeeze14_out1
            .clone()
            .slice(s![.., 0.. (div4_out1 as usize), ..]);
        let slice55_out1 = squeeze15_out1
            .clone()
            .slice(s![.., 0.. (sub4_out1 as usize), ..]);
        let slice56_out1 = squeeze15_out1
            .clone()
            .slice(s![.., 0.. (sub5_out1 as usize), ..]);
        let slice57_out1 = squeeze15_out1
            .clone()
            .slice(s![.., 0.. (div4_out1 as usize), ..]);
        let slice58_out1 = squeeze16_out1.clone().slice(s![.., 3.., ..]);
        let slice59_out1 = squeeze16_out1.clone().slice(s![.., 2.., ..]);
        let slice60_out1 = squeeze16_out1.clone().slice(s![.., 1.., ..]);
        let mul77_out1 = squeeze16_out1.mul(squeeze15_out1);
        let cumsum4_out1 = mul76_out1.cumsum(1);
        let mul78_out1 = slice58_out1.mul(slice55_out1);
        let mul79_out1 = slice59_out1.mul(slice56_out1);
        let mul80_out1 = slice60_out1.mul(slice57_out1);
        let reducesum15_out1 = {
            mul77_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let unsqueeze52_out1: Tensor<4> = cumsum4_out1.clone().unsqueeze_dims::<4>(&[1]);
        let unsqueeze53_out1: Tensor<4> = cumsum4_out1.unsqueeze_dims::<4>(&[2]);
        let reducesum16_out1 = {
            mul78_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let reducesum17_out1 = {
            mul79_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let reducesum18_out1 = {
            mul80_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let sub17_out1 = unsqueeze53_out1.sub(unsqueeze52_out1);
        let pad28_out1 = reducesum16_out1
            .pad(
                [(0usize, 0usize), (3usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(f32::NEG_INFINITY),
            );
        let pad29_out1 = reducesum17_out1
            .pad(
                [(0usize, 0usize), (2usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(f32::NEG_INFINITY),
            );
        let pad30_out1 = reducesum18_out1
            .pad(
                [(0usize, 0usize), (1usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(f32::NEG_INFINITY),
            );
        let unsqueeze54_out1: Tensor<3> = reducesum15_out1.unsqueeze_dims::<3>(&[-1]);
        let where23_out1 = constant191_out1
            .unsqueeze_dims(&[0isize, 1isize, 2isize])
            .mask_where(unsqueeze9_out1, sub17_out1);
        let unsqueeze55_out1: Tensor<3> = pad28_out1.unsqueeze_dims::<3>(&[-1]);
        let unsqueeze56_out1: Tensor<3> = pad29_out1.unsqueeze_dims::<3>(&[-1]);
        let unsqueeze57_out1: Tensor<3> = pad30_out1.unsqueeze_dims::<3>(&[-1]);
        let exp4_out1 = where23_out1.exp();
        let concat21_out1 = burn::tensor::Tensor::cat(
            [unsqueeze54_out1, unsqueeze57_out1, unsqueeze56_out1, unsqueeze55_out1]
                .into(),
            2,
        );
        let div20_out1 = concat21_out1
            .div((constant188_out1).unsqueeze_dims(&[0isize, 1isize]));
        let softmax4_out1 = burn::tensor::activation::softmax(div20_out1, 2);
        let slice61_out1 = softmax4_out1.clone().slice(s![.., 3.., ..]);
        let slice62_out1 = softmax4_out1.clone().slice(s![.., 2.., ..]);
        let slice63_out1 = softmax4_out1.clone().slice(s![.., 1.., ..]);
        let slice64_out1 = softmax4_out1.slice(s![.., .., 0..1]);
        let gather12_out1 = {
            let sliced = slice61_out1.slice(s![.., .., 3]);
            sliced.squeeze_dim::<2usize>(2)
        };
        let gather13_out1 = {
            let sliced = slice62_out1.slice(s![.., .., 2]);
            sliced.squeeze_dim::<2usize>(2)
        };
        let gather14_out1 = {
            let sliced = slice63_out1.slice(s![.., .., 1]);
            sliced.squeeze_dim::<2usize>(2)
        };
        let mul81_out1 = slice64_out1.mul(squeeze14_out1);
        let unsqueeze58_out1: Tensor<3> = gather12_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze59_out1: Tensor<3> = gather13_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze60_out1: Tensor<3> = gather14_out1.unsqueeze_dims::<3>(&[2]);
        let mul82_out1 = unsqueeze58_out1.mul(slice52_out1);
        let mul83_out1 = unsqueeze59_out1.mul(slice53_out1);
        let mul84_out1 = unsqueeze60_out1.mul(slice54_out1);
        let pad31_out1 = mul82_out1
            .pad(
                [(0usize, 0usize), (3usize, 0usize), (0usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let pad32_out1 = mul83_out1
            .pad(
                [(0usize, 0usize), (2usize, 0usize), (0usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let pad33_out1 = mul84_out1
            .pad(
                [(0usize, 0usize), (1usize, 0usize), (0usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let add43_out1 = mul81_out1.add(pad33_out1);
        let add44_out1 = add43_out1.add(pad32_out1);
        let add45_out1 = add44_out1.add(pad31_out1);
        let sigmoid21_out1 = burn::tensor::activation::sigmoid(add45_out1.clone());
        let mul85_out1 = add45_out1.mul(sigmoid21_out1);
        let sequenceat22_out1 = mul85_out1.clone().slice(s![.., .., 0..1536]);
        let sequenceat23_out1 = mul85_out1.clone().slice(s![.., .., 1600..1664]);
        let sequenceat24_out1 = mul85_out1.slice(s![.., .., 1536..1600]);
        let reshape36_out1 = sequenceat22_out1.reshape(concat5_out1);
        let reshape37_out1 = sequenceat23_out1.reshape(concat7_out1);
        let reshape38_out1 = sequenceat24_out1.reshape(concat7_out1);
        let constant126_out1 = self.constant126.val();
        let mul86_out1 = (constant126_out1)
            .unsqueeze_dims(&[0isize, 1isize])
            .mul(reshape36_out1.clone());
        let shape17_out1: [i64; 1] = {
            let axes = &reshape37_out1.clone().dims()[3..4];
            let mut output = [0i64; 1];
            for i in 0..1 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape18_out1: [i64; 2] = {
            let axes = &reshape37_out1.clone().dims()[0..2];
            let mut output = [0i64; 2];
            for i in 0..2 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze61_out1: Tensor<5> = reshape37_out1.unsqueeze_dims::<5>(&[3]);
        let shape19_out1: [i64; 1] = {
            let axes = &reshape38_out1.clone().dims()[3..4];
            let mut output = [0i64; 1];
            for i in 0..1 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape20_out1: [i64; 2] = {
            let axes = &reshape38_out1.clone().dims()[0..2];
            let mut output = [0i64; 2];
            for i in 0..2 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze62_out1: Tensor<5> = reshape38_out1.unsqueeze_dims::<5>(&[3]);
        let concat22_out1: [i64; 4usize] = [
            &shape18_out1[..],
            &constant180_out1[..],
            &shape17_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let expand20_out1 = {
            let onnx_shape: [i64; 5usize] = [1, 1, 1, 24, 1];
            let input_dims = unsqueeze61_out1.dims();
            let mut shape = onnx_shape;
            #[allow(clippy::needless_range_loop)]
            for i in 0..5usize {
                let dim_offset = i;
                if shape[dim_offset] == 1 && input_dims[i] > 1 {
                    shape[dim_offset] = input_dims[i] as i64;
                }
            }
            unsqueeze61_out1.expand(shape)
        };
        let concat23_out1: [i64; 4usize] = [
            &shape20_out1[..],
            &constant180_out1[..],
            &shape19_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let expand21_out1 = {
            let onnx_shape: [i64; 5usize] = [1, 1, 1, 24, 1];
            let input_dims = unsqueeze62_out1.dims();
            let mut shape = onnx_shape;
            #[allow(clippy::needless_range_loop)]
            for i in 0..5usize {
                let dim_offset = i;
                if shape[dim_offset] == 1 && input_dims[i] > 1 {
                    shape[dim_offset] = input_dims[i] as i64;
                }
            }
            unsqueeze62_out1.expand(shape)
        };
        let reshape39_out1 = expand20_out1.reshape(concat22_out1);
        let reshape40_out1 = expand21_out1.reshape(concat23_out1);
        let einsum7_out1: Tensor<4> = Tensor::einsum(
            "bthn,bshn->btsh",
            [reshape39_out1.into(), reshape40_out1.into()],
        );
        let mul87_out1 = einsum7_out1.mul(exp4_out1);
        let mul88_out1 = mul87_out1.mul(unsqueeze51_out1);
        let einsum8_out1: Tensor<4> = Tensor::einsum(
            "btsh,bshp->bthp",
            [mul88_out1.into(), reshape36_out1.into()],
        );
        let add46_out1 = einsum8_out1.add(mul86_out1);
        let reshape41_out1 = add46_out1.reshape(concat2_out1);
        let mul89_out1 = reshape41_out1.mul(mul74_out1);
        let reshape42_out1 = mul89_out1.reshape(concat3_out1);
        let pow6_out1 = reshape42_out1
            .clone()
            .powf((constant195_out1).unsqueeze_dims(&[0isize, 1isize, 2isize]));
        let reducemean5_out1 = { pow6_out1.mean_dim(3usize) };
        let add47_out1 = reducemean5_out1
            .add((constant199_out1).unsqueeze_dims(&[0isize, 1isize, 2isize]));
        let sqrt5_out1 = add47_out1.sqrt();
        let div21_out1 = reshape42_out1.div(sqrt5_out1);
        let reshape43_out1 = div21_out1.reshape(concat2_out1);
        let constant103_out1 = self.constant103.val();
        let mul90_out1 = reshape43_out1
            .mul((constant103_out1).unsqueeze_dims(&[0isize, 1isize]));
        let linear30_out1 = self.linear30.forward(mul90_out1);
        let dim_size = linear30_out1.dims()[0];
        let chunk = dim_size.div_ceil(2);
        let sizes: alloc::vec::Vec<usize> = (0..2)
            .map(|i| chunk.min(dim_size.saturating_sub(i * chunk)))
            .collect();
        let split_tensors = {
            let mut start = 0;
            sizes
                .into_iter()
                .map(|size: usize| {
                    let end = start + size;
                    let part = linear30_out1.clone().slice_dim(0, start..end);
                    start = end;
                    part
                })
                .collect::<alloc::vec::Vec<_>>()
        };
        let [split7_out1, split7_out2] = split_tensors.try_into().unwrap();
        let gatherelements8_out1 = {
            let axis_size = split7_out2.dims()[1] as i64;
            let negative = expand13_out1.clone().lower_elem(0i64);
            let corrected = expand13_out1.clone() + axis_size;
            let indices = expand13_out1.mask_where(negative, corrected);
            split7_out2.gather(1, indices)
        };
        let add48_out1 = split7_out1.add(gatherelements8_out1);
        let add49_out1 = add41_out1.add(add48_out1);
        add49_out1
    }
}
#[derive(Module, Debug)]
pub struct Submodule6 {
    layernormalization21: LayerNorm,
    linear31: Linear,
    conv1d8: Conv1d,
    layernormalization22: LayerNorm,
    linear32: Linear,
    layernormalization23: LayerNorm,
    linear33: Linear,
    linear34: Linear,
    layernormalization24: LayerNorm,
    layernormalization25: LayerNorm,
    linear35: Linear,
    linear36: Linear,
    layernormalization26: LayerNorm,
    linear37: Linear,
    constant125: burn::module::Param<Tensor<1>>,
    conv1d9: Conv1d,
    constant88: burn::module::Param<Tensor<1>>,
    constant8: burn::module::Param<Tensor<2>>,
    constant127: burn::module::Param<Tensor<1>>,
    linear38: Linear,
    #[module(skip)]
    device: Device,
}
impl Submodule6 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let layernormalization21 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear31 = LinearConfig::new(768, 1536).with_bias(true).init(device);
        let conv1d8 = Conv1dConfig::new(768, 768, 31)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(15, 15))
            .with_dilation(1)
            .with_groups(768)
            .with_bias(false)
            .init(device);
        let layernormalization22 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear32 = LinearConfig::new(768, 768).with_bias(true).init(device);
        let layernormalization23 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear33 = LinearConfig::new(768, 3072).with_bias(true).init(device);
        let linear34 = LinearConfig::new(3072, 768).with_bias(true).init(device);
        let layernormalization24 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let layernormalization25 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear35 = LinearConfig::new(768, 3072).with_bias(true).init(device);
        let linear36 = LinearConfig::new(3072, 768).with_bias(true).init(device);
        let layernormalization26 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear37 = LinearConfig::new(768, 3224).with_bias(false).init(device);
        let constant125: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([24], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [24].into(),
        );
        let conv1d9 = Conv1dConfig::new(1664, 4992, 4)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Valid)
            .with_dilation(1)
            .with_groups(1664)
            .with_bias(false)
            .init(device);
        let constant88: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([24], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [24].into(),
        );
        let constant8: burn::module::Param<Tensor<2>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                2,
            >::zeros([24, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [24, 1].into(),
        );
        let constant127: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([1536], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1536].into(),
        );
        let linear38 = LinearConfig::new(1536, 768).with_bias(false).init(device);
        Self {
            layernormalization21,
            linear31,
            conv1d8,
            layernormalization22,
            linear32,
            layernormalization23,
            linear33,
            linear34,
            layernormalization24,
            layernormalization25,
            linear35,
            linear36,
            layernormalization26,
            linear37,
            constant125,
            conv1d9,
            constant88,
            constant8,
            constant127,
            linear38,
            device: device.clone(),
        }
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(
        &self,
        add49_out1: Tensor<3>,
        unsqueeze12_out1: Tensor<3, Bool>,
        constant213_out1: Tensor<1>,
        expand13_out1: Tensor<3, Int>,
        constant177_out1: Tensor<1>,
        concat6_out1: Tensor<1, Int>,
        sub4_out1: i64,
        sub5_out1: i64,
        div4_out1: i64,
        unsqueeze9_out1: Tensor<4, Bool>,
        constant191_out1: Tensor<1>,
        constant188_out1: Tensor<1>,
        concat5_out1: [i64; 4],
        concat7_out1: [i64; 4],
        constant180_out1: [i64; 1],
        concat2_out1: [i64; 3],
        concat3_out1: [i64; 4],
        constant195_out1: Tensor<1>,
        constant199_out1: Tensor<1>,
    ) -> Tensor<3> {
        let layernormalization21_out1 = {
            let dtype = add49_out1.clone().dtype();
            self.layernormalization21
                .forward(add49_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear31_out1 = self.linear31.forward(layernormalization21_out1);
        let split_tensors = linear31_out1.split_with_sizes([768, 768].into(), 2);
        let [split8_out1, split8_out2] = split_tensors.try_into().unwrap();
        let sigmoid22_out1 = burn::tensor::activation::sigmoid(split8_out2);
        let mul91_out1 = split8_out1.mul(sigmoid22_out1);
        let cast28_out1 = 0f32;
        let where24_out1 = mul91_out1.mask_fill(unsqueeze12_out1.clone(), cast28_out1);
        let transpose25_out1 = where24_out1.permute([0, 2, 1]);
        let conv1d8_out1 = self.conv1d8.forward(transpose25_out1);
        let transpose26_out1 = conv1d8_out1.permute([0, 2, 1]);
        let layernormalization22_out1 = {
            let dtype = transpose26_out1.dtype();
            self.layernormalization22
                .forward(transpose26_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let sigmoid23_out1 = burn::tensor::activation::sigmoid(
            layernormalization22_out1.clone(),
        );
        let mul92_out1 = layernormalization22_out1.mul(sigmoid23_out1);
        let linear32_out1 = self.linear32.forward(mul92_out1);
        let add50_out1 = add49_out1.add(linear32_out1);
        let layernormalization23_out1 = {
            let dtype = add50_out1.clone().dtype();
            self.layernormalization23
                .forward(add50_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear33_out1 = self.linear33.forward(layernormalization23_out1);
        let sigmoid24_out1 = burn::tensor::activation::sigmoid(linear33_out1.clone());
        let mul93_out1 = linear33_out1.mul(sigmoid24_out1);
        let linear34_out1 = self.linear34.forward(mul93_out1);
        let mul94_out1 = linear34_out1
            .mul((constant213_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add51_out1 = add50_out1.add(mul94_out1);
        let layernormalization24_out1 = {
            let dtype = add51_out1.dtype();
            self.layernormalization24
                .forward(add51_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let cast27_out1 = 0f32;
        let where25_out1 = layernormalization24_out1
            .mask_fill(unsqueeze12_out1.clone(), cast27_out1);
        let layernormalization25_out1 = {
            let dtype = where25_out1.clone().dtype();
            self.layernormalization25
                .forward(where25_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear35_out1 = self.linear35.forward(layernormalization25_out1);
        let sigmoid25_out1 = burn::tensor::activation::sigmoid(linear35_out1.clone());
        let mul95_out1 = linear35_out1.mul(sigmoid25_out1);
        let linear36_out1 = self.linear36.forward(mul95_out1);
        let mul96_out1 = linear36_out1
            .mul((constant213_out1).unsqueeze_dims(&[0isize, 1isize]));
        let add52_out1 = where25_out1.add(mul96_out1);
        let layernormalization26_out1 = {
            let dtype = add52_out1.clone().dtype();
            self.layernormalization26
                .forward(add52_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let cast26_out1 = 0f32;
        let where26_out1 = layernormalization26_out1
            .mask_fill(unsqueeze12_out1, cast26_out1);
        let gatherelements9_out1 = {
            let axis_size = where26_out1.clone().dims()[1] as i64;
            let negative = expand13_out1.clone().clone().lower_elem(0i64);
            let corrected = expand13_out1.clone().clone() + axis_size;
            let indices = expand13_out1.clone().mask_where(negative, corrected);
            where26_out1.clone().gather(1, indices)
        };
        let concat24_out1 = burn::tensor::Tensor::cat(
            [where26_out1, gatherelements9_out1].into(),
            0,
        );
        let linear37_out1 = self.linear37.forward(concat24_out1);
        let sequenceat25_out1 = linear37_out1.clone().slice(s![.., .., 0..1536]);
        let sequenceat26_out1 = linear37_out1.clone().slice(s![.., .., 1536..3200]);
        let sequenceat27_out1 = linear37_out1.slice(s![.., .., 3200..3224]);
        let sigmoid26_out1 = burn::tensor::activation::sigmoid(
            sequenceat25_out1.clone(),
        );
        let transpose27_out1 = sequenceat26_out1.permute([0, 2, 1]);
        let constant125_out1 = self.constant125.val();
        let add53_out1 = sequenceat27_out1
            .add((constant125_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul97_out1 = sequenceat25_out1.mul(sigmoid26_out1);
        let pad34_out1 = transpose27_out1
            .pad(
                [(0usize, 0usize), (0usize, 0usize), (3usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let conv1d9_out1 = self.conv1d9.forward(pad34_out1);
        let greater5_out1 = add53_out1
            .clone()
            .greater((constant177_out1).unsqueeze_dims(&[0isize, 1isize]));
        let softplus5_out1 = burn::tensor::activation::softplus(add53_out1.clone(), 1.0);
        let shape_data = concat6_out1.to_data();
        let shape_array = shape_data.as_slice::<i64>().unwrap();
        let reshape44_out1 = conv1d9_out1
            .reshape([
                shape_array[0] as usize,
                shape_array[1] as usize,
                shape_array[2] as usize,
                shape_array[3] as usize,
            ]);
        let slice65_out1 = reshape44_out1.clone().slice(s![.., .., 2..3, ..]);
        let slice66_out1 = reshape44_out1.clone().slice(s![.., .., 1..2, ..]);
        let slice67_out1 = reshape44_out1.slice(s![.., .., 0..1, ..]);
        let where27_out1 = softplus5_out1.mask_where(greater5_out1, add53_out1);
        let transpose28_out1 = slice65_out1.permute([2, 0, 3, 1]);
        let transpose29_out1 = slice66_out1.permute([2, 0, 3, 1]);
        let transpose30_out1 = slice67_out1.permute([2, 0, 3, 1]);
        let clip6_out1 = where27_out1.clamp_min(0f64);
        let squeeze17_out1 = transpose28_out1.squeeze_dims::<3>(&[0]);
        let squeeze18_out1 = transpose29_out1.squeeze_dims::<3>(&[0]);
        let squeeze19_out1 = transpose30_out1.squeeze_dims::<3>(&[0]);
        let unsqueeze63_out1: Tensor<4> = clip6_out1.clone().unsqueeze_dims::<4>(&[1]);
        let constant88_out1 = self.constant88.val();
        let mul99_out1 = clip6_out1
            .mul((constant88_out1).unsqueeze_dims(&[0isize, 1isize]));
        let slice68_out1 = squeeze17_out1
            .clone()
            .slice(s![.., 0.. (sub4_out1 as usize), ..]);
        let slice69_out1 = squeeze17_out1
            .clone()
            .slice(s![.., 0.. (sub5_out1 as usize), ..]);
        let slice70_out1 = squeeze17_out1
            .clone()
            .slice(s![.., 0.. (div4_out1 as usize), ..]);
        let slice71_out1 = squeeze18_out1
            .clone()
            .slice(s![.., 0.. (sub4_out1 as usize), ..]);
        let slice72_out1 = squeeze18_out1
            .clone()
            .slice(s![.., 0.. (sub5_out1 as usize), ..]);
        let slice73_out1 = squeeze18_out1
            .clone()
            .slice(s![.., 0.. (div4_out1 as usize), ..]);
        let slice74_out1 = squeeze19_out1.clone().slice(s![.., 3.., ..]);
        let slice75_out1 = squeeze19_out1.clone().slice(s![.., 2.., ..]);
        let slice76_out1 = squeeze19_out1.clone().slice(s![.., 1.., ..]);
        let mul100_out1 = squeeze19_out1.mul(squeeze18_out1);
        let cumsum5_out1 = mul99_out1.cumsum(1);
        let mul101_out1 = slice74_out1.mul(slice71_out1);
        let mul102_out1 = slice75_out1.mul(slice72_out1);
        let mul103_out1 = slice76_out1.mul(slice73_out1);
        let reducesum19_out1 = {
            mul100_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let unsqueeze64_out1: Tensor<4> = cumsum5_out1.clone().unsqueeze_dims::<4>(&[1]);
        let unsqueeze65_out1: Tensor<4> = cumsum5_out1.unsqueeze_dims::<4>(&[2]);
        let reducesum20_out1 = {
            mul101_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let reducesum21_out1 = {
            mul102_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let reducesum22_out1 = {
            mul103_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let sub18_out1 = unsqueeze65_out1.sub(unsqueeze64_out1);
        let pad36_out1 = reducesum20_out1
            .pad(
                [(0usize, 0usize), (3usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(f32::NEG_INFINITY),
            );
        let pad37_out1 = reducesum21_out1
            .pad(
                [(0usize, 0usize), (2usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(f32::NEG_INFINITY),
            );
        let pad38_out1 = reducesum22_out1
            .pad(
                [(0usize, 0usize), (1usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(f32::NEG_INFINITY),
            );
        let unsqueeze66_out1: Tensor<3> = reducesum19_out1.unsqueeze_dims::<3>(&[-1]);
        let where28_out1 = constant191_out1
            .unsqueeze_dims(&[0isize, 1isize, 2isize])
            .mask_where(unsqueeze9_out1, sub18_out1);
        let unsqueeze67_out1: Tensor<3> = pad36_out1.unsqueeze_dims::<3>(&[-1]);
        let unsqueeze68_out1: Tensor<3> = pad37_out1.unsqueeze_dims::<3>(&[-1]);
        let unsqueeze69_out1: Tensor<3> = pad38_out1.unsqueeze_dims::<3>(&[-1]);
        let exp5_out1 = where28_out1.exp();
        let concat25_out1 = burn::tensor::Tensor::cat(
            [unsqueeze66_out1, unsqueeze69_out1, unsqueeze68_out1, unsqueeze67_out1]
                .into(),
            2,
        );
        let div23_out1 = concat25_out1
            .div((constant188_out1).unsqueeze_dims(&[0isize, 1isize]));
        let softmax5_out1 = burn::tensor::activation::softmax(div23_out1, 2);
        let slice77_out1 = softmax5_out1.clone().slice(s![.., 3.., ..]);
        let slice78_out1 = softmax5_out1.clone().slice(s![.., 2.., ..]);
        let slice79_out1 = softmax5_out1.clone().slice(s![.., 1.., ..]);
        let slice80_out1 = softmax5_out1.slice(s![.., .., 0..1]);
        let gather15_out1 = {
            let sliced = slice77_out1.slice(s![.., .., 3]);
            sliced.squeeze_dim::<2usize>(2)
        };
        let gather16_out1 = {
            let sliced = slice78_out1.slice(s![.., .., 2]);
            sliced.squeeze_dim::<2usize>(2)
        };
        let gather17_out1 = {
            let sliced = slice79_out1.slice(s![.., .., 1]);
            sliced.squeeze_dim::<2usize>(2)
        };
        let mul104_out1 = slice80_out1.mul(squeeze17_out1);
        let unsqueeze70_out1: Tensor<3> = gather15_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze71_out1: Tensor<3> = gather16_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze72_out1: Tensor<3> = gather17_out1.unsqueeze_dims::<3>(&[2]);
        let mul105_out1 = unsqueeze70_out1.mul(slice68_out1);
        let mul106_out1 = unsqueeze71_out1.mul(slice69_out1);
        let mul107_out1 = unsqueeze72_out1.mul(slice70_out1);
        let pad39_out1 = mul105_out1
            .pad(
                [(0usize, 0usize), (3usize, 0usize), (0usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let pad40_out1 = mul106_out1
            .pad(
                [(0usize, 0usize), (2usize, 0usize), (0usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let pad41_out1 = mul107_out1
            .pad(
                [(0usize, 0usize), (1usize, 0usize), (0usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let add54_out1 = mul104_out1.add(pad41_out1);
        let add55_out1 = add54_out1.add(pad40_out1);
        let add56_out1 = add55_out1.add(pad39_out1);
        let sigmoid27_out1 = burn::tensor::activation::sigmoid(add56_out1.clone());
        let mul108_out1 = add56_out1.mul(sigmoid27_out1);
        let sequenceat28_out1 = mul108_out1.clone().slice(s![.., .., 0..1536]);
        let sequenceat29_out1 = mul108_out1.clone().slice(s![.., .., 1600..1664]);
        let sequenceat30_out1 = mul108_out1.slice(s![.., .., 1536..1600]);
        let reshape45_out1 = sequenceat28_out1.reshape(concat5_out1);
        let reshape46_out1 = sequenceat29_out1.reshape(concat7_out1);
        let reshape47_out1 = sequenceat30_out1.reshape(concat7_out1);
        let constant8_out1 = self.constant8.val();
        let mul109_out1 = (constant8_out1)
            .unsqueeze_dims(&[0isize, 1isize])
            .mul(reshape45_out1.clone());
        let shape21_out1: [i64; 1] = {
            let axes = &reshape46_out1.clone().dims()[3..4];
            let mut output = [0i64; 1];
            for i in 0..1 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape22_out1: [i64; 2] = {
            let axes = &reshape46_out1.clone().dims()[0..2];
            let mut output = [0i64; 2];
            for i in 0..2 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze73_out1: Tensor<5> = reshape46_out1.unsqueeze_dims::<5>(&[3]);
        let shape23_out1: [i64; 1] = {
            let axes = &reshape47_out1.clone().dims()[3..4];
            let mut output = [0i64; 1];
            for i in 0..1 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape24_out1: [i64; 2] = {
            let axes = &reshape47_out1.clone().dims()[0..2];
            let mut output = [0i64; 2];
            for i in 0..2 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze74_out1: Tensor<5> = reshape47_out1.unsqueeze_dims::<5>(&[3]);
        let concat26_out1: [i64; 4usize] = [
            &shape22_out1[..],
            &constant180_out1[..],
            &shape21_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let expand22_out1 = {
            let onnx_shape: [i64; 5usize] = [1, 1, 1, 24, 1];
            let input_dims = unsqueeze73_out1.dims();
            let mut shape = onnx_shape;
            #[allow(clippy::needless_range_loop)]
            for i in 0..5usize {
                let dim_offset = i;
                if shape[dim_offset] == 1 && input_dims[i] > 1 {
                    shape[dim_offset] = input_dims[i] as i64;
                }
            }
            unsqueeze73_out1.expand(shape)
        };
        let concat27_out1: [i64; 4usize] = [
            &shape24_out1[..],
            &constant180_out1[..],
            &shape23_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let expand23_out1 = {
            let onnx_shape: [i64; 5usize] = [1, 1, 1, 24, 1];
            let input_dims = unsqueeze74_out1.dims();
            let mut shape = onnx_shape;
            #[allow(clippy::needless_range_loop)]
            for i in 0..5usize {
                let dim_offset = i;
                if shape[dim_offset] == 1 && input_dims[i] > 1 {
                    shape[dim_offset] = input_dims[i] as i64;
                }
            }
            unsqueeze74_out1.expand(shape)
        };
        let reshape48_out1 = expand22_out1.reshape(concat26_out1);
        let reshape49_out1 = expand23_out1.reshape(concat27_out1);
        let einsum9_out1: Tensor<4> = Tensor::einsum(
            "bthn,bshn->btsh",
            [reshape48_out1.into(), reshape49_out1.into()],
        );
        let mul110_out1 = einsum9_out1.mul(exp5_out1);
        let mul111_out1 = mul110_out1.mul(unsqueeze63_out1);
        let einsum10_out1: Tensor<4> = Tensor::einsum(
            "btsh,bshp->bthp",
            [mul111_out1.into(), reshape45_out1.into()],
        );
        let add57_out1 = einsum10_out1.add(mul109_out1);
        let reshape50_out1 = add57_out1.reshape(concat2_out1);
        let mul112_out1 = reshape50_out1.mul(mul97_out1);
        let reshape51_out1 = mul112_out1.reshape(concat3_out1);
        let pow7_out1 = reshape51_out1
            .clone()
            .powf((constant195_out1).unsqueeze_dims(&[0isize, 1isize, 2isize]));
        let reducemean6_out1 = { pow7_out1.mean_dim(3usize) };
        let add58_out1 = reducemean6_out1
            .add((constant199_out1).unsqueeze_dims(&[0isize, 1isize, 2isize]));
        let sqrt6_out1 = add58_out1.sqrt();
        let div24_out1 = reshape51_out1.div(sqrt6_out1);
        let reshape52_out1 = div24_out1.reshape(concat2_out1);
        let constant127_out1 = self.constant127.val();
        let mul113_out1 = reshape52_out1
            .mul((constant127_out1).unsqueeze_dims(&[0isize, 1isize]));
        let linear38_out1 = self.linear38.forward(mul113_out1);
        let dim_size = linear38_out1.dims()[0];
        let chunk = dim_size.div_ceil(2);
        let sizes: alloc::vec::Vec<usize> = (0..2)
            .map(|i| chunk.min(dim_size.saturating_sub(i * chunk)))
            .collect();
        let split_tensors = {
            let mut start = 0;
            sizes
                .into_iter()
                .map(|size: usize| {
                    let end = start + size;
                    let part = linear38_out1.clone().slice_dim(0, start..end);
                    start = end;
                    part
                })
                .collect::<alloc::vec::Vec<_>>()
        };
        let [split9_out1, split9_out2] = split_tensors.try_into().unwrap();
        let gatherelements10_out1 = {
            let axis_size = split9_out2.dims()[1] as i64;
            let negative = expand13_out1.clone().lower_elem(0i64);
            let corrected = expand13_out1.clone() + axis_size;
            let indices = expand13_out1.mask_where(negative, corrected);
            split9_out2.gather(1, indices)
        };
        let add59_out1 = split9_out1.add(gatherelements10_out1);
        let add60_out1 = add52_out1.add(add59_out1);
        add60_out1
    }
}
#[derive(Module, Debug)]
pub struct Submodule7 {
    layernormalization27: LayerNorm,
    linear39: Linear,
    conv1d10: Conv1d,
    layernormalization28: LayerNorm,
    linear40: Linear,
    layernormalization29: LayerNorm,
    linear41: Linear,
    linear42: Linear,
    layernormalization30: LayerNorm,
    layernormalization31: LayerNorm,
    linear43: Linear,
    linear44: Linear,
    layernormalization32: LayerNorm,
    linear45: Linear,
    constant150: burn::module::Param<Tensor<1>>,
    conv1d11: Conv1d,
    constant170: burn::module::Param<Tensor<1>>,
    #[module(skip)]
    device: Device,
}
impl Submodule7 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let layernormalization27 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear39 = LinearConfig::new(768, 1536).with_bias(true).init(device);
        let conv1d10 = Conv1dConfig::new(768, 768, 31)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(15, 15))
            .with_dilation(1)
            .with_groups(768)
            .with_bias(false)
            .init(device);
        let layernormalization28 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear40 = LinearConfig::new(768, 768).with_bias(true).init(device);
        let layernormalization29 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear41 = LinearConfig::new(768, 3072).with_bias(true).init(device);
        let linear42 = LinearConfig::new(3072, 768).with_bias(true).init(device);
        let layernormalization30 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let layernormalization31 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear43 = LinearConfig::new(768, 3072).with_bias(true).init(device);
        let linear44 = LinearConfig::new(3072, 768).with_bias(true).init(device);
        let layernormalization32 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear45 = LinearConfig::new(768, 3224).with_bias(false).init(device);
        let constant150: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([24], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [24].into(),
        );
        let conv1d11 = Conv1dConfig::new(1664, 4992, 4)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Valid)
            .with_dilation(1)
            .with_groups(1664)
            .with_bias(false)
            .init(device);
        let constant170: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([24], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [24].into(),
        );
        Self {
            layernormalization27,
            linear39,
            conv1d10,
            layernormalization28,
            linear40,
            layernormalization29,
            linear41,
            linear42,
            layernormalization30,
            layernormalization31,
            linear43,
            linear44,
            layernormalization32,
            linear45,
            constant150,
            conv1d11,
            constant170,
            device: device.clone(),
        }
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(
        &self,
        add60_out1: Tensor<3>,
        unsqueeze12_out1: Tensor<3, Bool>,
        constant213_out1: Tensor<1>,
        expand13_out1: Tensor<3, Int>,
        constant177_out1: Tensor<1>,
        concat6_out1: Tensor<1, Int>,
        sub4_out1: i64,
        sub5_out1: i64,
        div4_out1: i64,
        unsqueeze9_out1: Tensor<4, Bool>,
        constant191_out1: Tensor<1>,
        constant188_out1: Tensor<1>,
    ) -> (Tensor<3>, Tensor<4>, Tensor<4>, Tensor<3>, Tensor<3>) {
        let layernormalization27_out1 = {
            let dtype = add60_out1.clone().dtype();
            self.layernormalization27
                .forward(add60_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear39_out1 = self.linear39.forward(layernormalization27_out1);
        let split_tensors = linear39_out1.split_with_sizes([768, 768].into(), 2);
        let [split10_out1, split10_out2] = split_tensors.try_into().unwrap();
        let sigmoid28_out1 = burn::tensor::activation::sigmoid(split10_out2);
        let mul114_out1 = split10_out1.mul(sigmoid28_out1);
        let cast25_out1 = 0f32;
        let where29_out1 = mul114_out1.mask_fill(unsqueeze12_out1.clone(), cast25_out1);
        let transpose31_out1 = where29_out1.permute([0, 2, 1]);
        let conv1d10_out1 = self.conv1d10.forward(transpose31_out1);
        let transpose32_out1 = conv1d10_out1.permute([0, 2, 1]);
        let layernormalization28_out1 = {
            let dtype = transpose32_out1.dtype();
            self.layernormalization28
                .forward(transpose32_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let sigmoid29_out1 = burn::tensor::activation::sigmoid(
            layernormalization28_out1.clone(),
        );
        let mul115_out1 = layernormalization28_out1.mul(sigmoid29_out1);
        let linear40_out1 = self.linear40.forward(mul115_out1);
        let add61_out1 = add60_out1.add(linear40_out1);
        let layernormalization29_out1 = {
            let dtype = add61_out1.clone().dtype();
            self.layernormalization29
                .forward(add61_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear41_out1 = self.linear41.forward(layernormalization29_out1);
        let sigmoid30_out1 = burn::tensor::activation::sigmoid(linear41_out1.clone());
        let mul116_out1 = linear41_out1.mul(sigmoid30_out1);
        let linear42_out1 = self.linear42.forward(mul116_out1);
        let mul117_out1 = linear42_out1
            .mul((constant213_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add62_out1 = add61_out1.add(mul117_out1);
        let layernormalization30_out1 = {
            let dtype = add62_out1.dtype();
            self.layernormalization30
                .forward(add62_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let cast24_out1 = 0f32;
        let where30_out1 = layernormalization30_out1
            .mask_fill(unsqueeze12_out1.clone(), cast24_out1);
        let layernormalization31_out1 = {
            let dtype = where30_out1.clone().dtype();
            self.layernormalization31
                .forward(where30_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear43_out1 = self.linear43.forward(layernormalization31_out1);
        let sigmoid31_out1 = burn::tensor::activation::sigmoid(linear43_out1.clone());
        let mul118_out1 = linear43_out1.mul(sigmoid31_out1);
        let linear44_out1 = self.linear44.forward(mul118_out1);
        let mul119_out1 = linear44_out1
            .mul((constant213_out1).unsqueeze_dims(&[0isize, 1isize]));
        let add63_out1 = where30_out1.add(mul119_out1);
        let layernormalization32_out1 = {
            let dtype = add63_out1.clone().dtype();
            self.layernormalization32
                .forward(add63_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let cast23_out1 = 0f32;
        let where31_out1 = layernormalization32_out1
            .mask_fill(unsqueeze12_out1, cast23_out1);
        let gatherelements11_out1 = {
            let axis_size = where31_out1.clone().dims()[1] as i64;
            let negative = expand13_out1.clone().lower_elem(0i64);
            let corrected = expand13_out1.clone() + axis_size;
            let indices = expand13_out1.mask_where(negative, corrected);
            where31_out1.clone().gather(1, indices)
        };
        let concat28_out1 = burn::tensor::Tensor::cat(
            [where31_out1, gatherelements11_out1].into(),
            0,
        );
        let linear45_out1 = self.linear45.forward(concat28_out1);
        let sequenceat31_out1 = linear45_out1.clone().slice(s![.., .., 0..1536]);
        let sequenceat32_out1 = linear45_out1.clone().slice(s![.., .., 1536..3200]);
        let sequenceat33_out1 = linear45_out1.slice(s![.., .., 3200..3224]);
        let sigmoid32_out1 = burn::tensor::activation::sigmoid(
            sequenceat31_out1.clone(),
        );
        let transpose33_out1 = sequenceat32_out1.permute([0, 2, 1]);
        let constant150_out1 = self.constant150.val();
        let add64_out1 = sequenceat33_out1
            .add((constant150_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul120_out1 = sequenceat31_out1.mul(sigmoid32_out1);
        let pad42_out1 = transpose33_out1
            .pad(
                [(0usize, 0usize), (0usize, 0usize), (3usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let conv1d11_out1 = self.conv1d11.forward(pad42_out1);
        let greater6_out1 = add64_out1
            .clone()
            .greater((constant177_out1).unsqueeze_dims(&[0isize, 1isize]));
        let softplus6_out1 = burn::tensor::activation::softplus(add64_out1.clone(), 1.0);
        let shape_data = concat6_out1.to_data();
        let shape_array = shape_data.as_slice::<i64>().unwrap();
        let reshape53_out1 = conv1d11_out1
            .reshape([
                shape_array[0] as usize,
                shape_array[1] as usize,
                shape_array[2] as usize,
                shape_array[3] as usize,
            ]);
        let slice81_out1 = reshape53_out1.clone().slice(s![.., .., 2..3, ..]);
        let slice82_out1 = reshape53_out1.clone().slice(s![.., .., 1..2, ..]);
        let slice83_out1 = reshape53_out1.slice(s![.., .., 0..1, ..]);
        let where32_out1 = softplus6_out1.mask_where(greater6_out1, add64_out1);
        let transpose34_out1 = slice81_out1.permute([2, 0, 3, 1]);
        let transpose35_out1 = slice82_out1.permute([2, 0, 3, 1]);
        let transpose36_out1 = slice83_out1.permute([2, 0, 3, 1]);
        let clip7_out1 = where32_out1.clamp_min(0f64);
        let squeeze20_out1 = transpose34_out1.squeeze_dims::<3>(&[0]);
        let squeeze21_out1 = transpose35_out1.squeeze_dims::<3>(&[0]);
        let squeeze22_out1 = transpose36_out1.squeeze_dims::<3>(&[0]);
        let unsqueeze75_out1: Tensor<4> = clip7_out1.clone().unsqueeze_dims::<4>(&[1]);
        let constant170_out1 = self.constant170.val();
        let mul122_out1 = clip7_out1
            .mul((constant170_out1).unsqueeze_dims(&[0isize, 1isize]));
        let slice84_out1 = squeeze20_out1
            .clone()
            .slice(s![.., 0.. (sub4_out1 as usize), ..]);
        let slice85_out1 = squeeze20_out1
            .clone()
            .slice(s![.., 0.. (sub5_out1 as usize), ..]);
        let slice86_out1 = squeeze20_out1
            .clone()
            .slice(s![.., 0.. (div4_out1 as usize), ..]);
        let slice87_out1 = squeeze21_out1
            .clone()
            .slice(s![.., 0.. (sub4_out1 as usize), ..]);
        let slice88_out1 = squeeze21_out1
            .clone()
            .slice(s![.., 0.. (sub5_out1 as usize), ..]);
        let slice89_out1 = squeeze21_out1
            .clone()
            .slice(s![.., 0.. (div4_out1 as usize), ..]);
        let slice90_out1 = squeeze22_out1.clone().slice(s![.., 3.., ..]);
        let slice91_out1 = squeeze22_out1.clone().slice(s![.., 2.., ..]);
        let slice92_out1 = squeeze22_out1.clone().slice(s![.., 1.., ..]);
        let mul123_out1 = squeeze22_out1.mul(squeeze21_out1);
        let cumsum6_out1 = mul122_out1.cumsum(1);
        let mul124_out1 = slice90_out1.mul(slice87_out1);
        let mul125_out1 = slice91_out1.mul(slice88_out1);
        let mul126_out1 = slice92_out1.mul(slice89_out1);
        let reducesum23_out1 = {
            mul123_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let unsqueeze76_out1: Tensor<4> = cumsum6_out1.clone().unsqueeze_dims::<4>(&[1]);
        let unsqueeze77_out1: Tensor<4> = cumsum6_out1.unsqueeze_dims::<4>(&[2]);
        let reducesum24_out1 = {
            mul124_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let reducesum25_out1 = {
            mul125_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let reducesum26_out1 = {
            mul126_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let sub19_out1 = unsqueeze77_out1.sub(unsqueeze76_out1);
        let pad44_out1 = reducesum24_out1
            .pad(
                [(0usize, 0usize), (3usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(f32::NEG_INFINITY),
            );
        let pad45_out1 = reducesum25_out1
            .pad(
                [(0usize, 0usize), (2usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(f32::NEG_INFINITY),
            );
        let pad46_out1 = reducesum26_out1
            .pad(
                [(0usize, 0usize), (1usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(f32::NEG_INFINITY),
            );
        let unsqueeze78_out1: Tensor<3> = reducesum23_out1.unsqueeze_dims::<3>(&[-1]);
        let where33_out1 = constant191_out1
            .unsqueeze_dims(&[0isize, 1isize, 2isize])
            .mask_where(unsqueeze9_out1, sub19_out1);
        let unsqueeze79_out1: Tensor<3> = pad44_out1.unsqueeze_dims::<3>(&[-1]);
        let unsqueeze80_out1: Tensor<3> = pad45_out1.unsqueeze_dims::<3>(&[-1]);
        let unsqueeze81_out1: Tensor<3> = pad46_out1.unsqueeze_dims::<3>(&[-1]);
        let exp6_out1 = where33_out1.exp();
        let concat29_out1 = burn::tensor::Tensor::cat(
            [unsqueeze78_out1, unsqueeze81_out1, unsqueeze80_out1, unsqueeze79_out1]
                .into(),
            2,
        );
        let div26_out1 = concat29_out1
            .div((constant188_out1).unsqueeze_dims(&[0isize, 1isize]));
        let softmax6_out1 = burn::tensor::activation::softmax(div26_out1, 2);
        let slice93_out1 = softmax6_out1.clone().slice(s![.., 3.., ..]);
        let slice94_out1 = softmax6_out1.clone().slice(s![.., 2.., ..]);
        let slice95_out1 = softmax6_out1.clone().slice(s![.., 1.., ..]);
        let slice96_out1 = softmax6_out1.slice(s![.., .., 0..1]);
        let gather18_out1 = {
            let sliced = slice93_out1.slice(s![.., .., 3]);
            sliced.squeeze_dim::<2usize>(2)
        };
        let gather19_out1 = {
            let sliced = slice94_out1.slice(s![.., .., 2]);
            sliced.squeeze_dim::<2usize>(2)
        };
        let gather20_out1 = {
            let sliced = slice95_out1.slice(s![.., .., 1]);
            sliced.squeeze_dim::<2usize>(2)
        };
        let mul127_out1 = slice96_out1.mul(squeeze20_out1);
        let unsqueeze82_out1: Tensor<3> = gather18_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze83_out1: Tensor<3> = gather19_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze84_out1: Tensor<3> = gather20_out1.unsqueeze_dims::<3>(&[2]);
        let mul128_out1 = unsqueeze82_out1.mul(slice84_out1);
        let mul129_out1 = unsqueeze83_out1.mul(slice85_out1);
        let mul130_out1 = unsqueeze84_out1.mul(slice86_out1);
        let pad47_out1 = mul128_out1
            .pad(
                [(0usize, 0usize), (3usize, 0usize), (0usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let pad48_out1 = mul129_out1
            .pad(
                [(0usize, 0usize), (2usize, 0usize), (0usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let pad49_out1 = mul130_out1
            .pad(
                [(0usize, 0usize), (1usize, 0usize), (0usize, 0usize)],
                burn::tensor::ops::PadMode::Constant(0f32),
            );
        let add65_out1 = mul127_out1.add(pad49_out1);
        let add66_out1 = add65_out1.add(pad48_out1);
        let add67_out1 = add66_out1.add(pad47_out1);
        (add67_out1, exp6_out1, unsqueeze75_out1, mul120_out1, add63_out1)
    }
}
#[derive(Module, Debug)]
pub struct Submodule8 {
    constant82: burn::module::Param<Tensor<2>>,
    constant152: burn::module::Param<Tensor<1>>,
    linear46: Linear,
    layernormalization33: LayerNorm,
    linear47: Linear,
    conv1d12: Conv1d,
    layernormalization34: LayerNorm,
    linear48: Linear,
    layernormalization35: LayerNorm,
    linear49: Linear,
    linear50: Linear,
    layernormalization36: LayerNorm,
    layernormalization37: LayerNorm,
    linear51: Linear,
    #[module(skip)]
    device: Device,
}
impl Submodule8 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let constant82: burn::module::Param<Tensor<2>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                2,
            >::zeros([24, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [24, 1].into(),
        );
        let constant152: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([1536], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1536].into(),
        );
        let linear46 = LinearConfig::new(1536, 768).with_bias(false).init(device);
        let layernormalization33 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear47 = LinearConfig::new(768, 1536).with_bias(true).init(device);
        let conv1d12 = Conv1dConfig::new(768, 768, 31)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(15, 15))
            .with_dilation(1)
            .with_groups(768)
            .with_bias(false)
            .init(device);
        let layernormalization34 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear48 = LinearConfig::new(768, 768).with_bias(true).init(device);
        let layernormalization35 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear49 = LinearConfig::new(768, 3072).with_bias(true).init(device);
        let linear50 = LinearConfig::new(3072, 768).with_bias(true).init(device);
        let layernormalization36 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let layernormalization37 = LayerNormConfig::new(768)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear51 = LinearConfig::new(768, 1804).with_bias(true).init(device);
        Self {
            constant82,
            constant152,
            linear46,
            layernormalization33,
            linear47,
            conv1d12,
            layernormalization34,
            linear48,
            layernormalization35,
            linear49,
            linear50,
            layernormalization36,
            layernormalization37,
            linear51,
            device: device.clone(),
        }
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(
        &self,
        add67_out1: Tensor<3>,
        concat5_out1: [i64; 4],
        concat7_out1: [i64; 4],
        constant180_out1: [i64; 1],
        exp6_out1: Tensor<4>,
        unsqueeze75_out1: Tensor<4>,
        concat2_out1: [i64; 3],
        mul120_out1: Tensor<3>,
        concat3_out1: [i64; 4],
        constant195_out1: Tensor<1>,
        constant199_out1: Tensor<1>,
        expand13_out1: Tensor<3, Int>,
        add63_out1: Tensor<3>,
        unsqueeze12_out1: Tensor<3, Bool>,
        constant213_out1: Tensor<1>,
    ) -> Tensor<3> {
        let sigmoid33_out1 = burn::tensor::activation::sigmoid(add67_out1.clone());
        let mul131_out1 = add67_out1.mul(sigmoid33_out1);
        let sequenceat34_out1 = mul131_out1.clone().slice(s![.., .., 0..1536]);
        let sequenceat35_out1 = mul131_out1.clone().slice(s![.., .., 1600..1664]);
        let sequenceat36_out1 = mul131_out1.slice(s![.., .., 1536..1600]);
        let reshape54_out1 = sequenceat34_out1.reshape(concat5_out1);
        let reshape55_out1 = sequenceat35_out1.reshape(concat7_out1);
        let reshape56_out1 = sequenceat36_out1.reshape(concat7_out1);
        let constant82_out1 = self.constant82.val();
        let mul132_out1 = (constant82_out1)
            .unsqueeze_dims(&[0isize, 1isize])
            .mul(reshape54_out1.clone());
        let shape25_out1: [i64; 1] = {
            let axes = &reshape55_out1.clone().dims()[3..4];
            let mut output = [0i64; 1];
            for i in 0..1 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape26_out1: [i64; 2] = {
            let axes = &reshape55_out1.clone().dims()[0..2];
            let mut output = [0i64; 2];
            for i in 0..2 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze85_out1: Tensor<5> = reshape55_out1.unsqueeze_dims::<5>(&[3]);
        let shape27_out1: [i64; 1] = {
            let axes = &reshape56_out1.clone().dims()[3..4];
            let mut output = [0i64; 1];
            for i in 0..1 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape28_out1: [i64; 2] = {
            let axes = &reshape56_out1.clone().dims()[0..2];
            let mut output = [0i64; 2];
            for i in 0..2 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze86_out1: Tensor<5> = reshape56_out1.unsqueeze_dims::<5>(&[3]);
        let concat30_out1: [i64; 4usize] = [
            &shape26_out1[..],
            &constant180_out1[..],
            &shape25_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let expand24_out1 = {
            let onnx_shape: [i64; 5usize] = [1, 1, 1, 24, 1];
            let input_dims = unsqueeze85_out1.dims();
            let mut shape = onnx_shape;
            #[allow(clippy::needless_range_loop)]
            for i in 0..5usize {
                let dim_offset = i;
                if shape[dim_offset] == 1 && input_dims[i] > 1 {
                    shape[dim_offset] = input_dims[i] as i64;
                }
            }
            unsqueeze85_out1.expand(shape)
        };
        let concat31_out1: [i64; 4usize] = [
            &shape28_out1[..],
            &constant180_out1[..],
            &shape27_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let expand25_out1 = {
            let onnx_shape: [i64; 5usize] = [1, 1, 1, 24, 1];
            let input_dims = unsqueeze86_out1.dims();
            let mut shape = onnx_shape;
            #[allow(clippy::needless_range_loop)]
            for i in 0..5usize {
                let dim_offset = i;
                if shape[dim_offset] == 1 && input_dims[i] > 1 {
                    shape[dim_offset] = input_dims[i] as i64;
                }
            }
            unsqueeze86_out1.expand(shape)
        };
        let reshape57_out1 = expand24_out1.reshape(concat30_out1);
        let reshape58_out1 = expand25_out1.reshape(concat31_out1);
        let einsum11_out1: Tensor<4> = Tensor::einsum(
            "bthn,bshn->btsh",
            [reshape57_out1.into(), reshape58_out1.into()],
        );
        let mul133_out1 = einsum11_out1.mul(exp6_out1);
        let mul134_out1 = mul133_out1.mul(unsqueeze75_out1);
        let einsum12_out1: Tensor<4> = Tensor::einsum(
            "btsh,bshp->bthp",
            [mul134_out1.into(), reshape54_out1.into()],
        );
        let add68_out1 = einsum12_out1.add(mul132_out1);
        let reshape59_out1 = add68_out1.reshape(concat2_out1);
        let mul135_out1 = reshape59_out1.mul(mul120_out1);
        let reshape60_out1 = mul135_out1.reshape(concat3_out1);
        let pow8_out1 = reshape60_out1
            .clone()
            .powf((constant195_out1).unsqueeze_dims(&[0isize, 1isize, 2isize]));
        let reducemean7_out1 = { pow8_out1.mean_dim(3usize) };
        let add69_out1 = reducemean7_out1
            .add((constant199_out1).unsqueeze_dims(&[0isize, 1isize, 2isize]));
        let sqrt7_out1 = add69_out1.sqrt();
        let div27_out1 = reshape60_out1.div(sqrt7_out1);
        let reshape61_out1 = div27_out1.reshape(concat2_out1);
        let constant152_out1 = self.constant152.val();
        let mul136_out1 = reshape61_out1
            .mul((constant152_out1).unsqueeze_dims(&[0isize, 1isize]));
        let linear46_out1 = self.linear46.forward(mul136_out1);
        let dim_size = linear46_out1.dims()[0];
        let chunk = dim_size.div_ceil(2);
        let sizes: alloc::vec::Vec<usize> = (0..2)
            .map(|i| chunk.min(dim_size.saturating_sub(i * chunk)))
            .collect();
        let split_tensors = {
            let mut start = 0;
            sizes
                .into_iter()
                .map(|size: usize| {
                    let end = start + size;
                    let part = linear46_out1.clone().slice_dim(0, start..end);
                    start = end;
                    part
                })
                .collect::<alloc::vec::Vec<_>>()
        };
        let [split11_out1, split11_out2] = split_tensors.try_into().unwrap();
        let gatherelements12_out1 = {
            let axis_size = split11_out2.dims()[1] as i64;
            let negative = expand13_out1.clone().lower_elem(0i64);
            let corrected = expand13_out1.clone() + axis_size;
            let indices = expand13_out1.mask_where(negative, corrected);
            split11_out2.gather(1, indices)
        };
        let add70_out1 = split11_out1.add(gatherelements12_out1);
        let add71_out1 = add63_out1.add(add70_out1);
        let layernormalization33_out1 = {
            let dtype = add71_out1.clone().dtype();
            self.layernormalization33
                .forward(add71_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear47_out1 = self.linear47.forward(layernormalization33_out1);
        let split_tensors = linear47_out1.split_with_sizes([768, 768].into(), 2);
        let [split12_out1, split12_out2] = split_tensors.try_into().unwrap();
        let sigmoid34_out1 = burn::tensor::activation::sigmoid(split12_out2);
        let mul137_out1 = split12_out1.mul(sigmoid34_out1);
        let cast22_out1 = 0f32;
        let where34_out1 = mul137_out1.mask_fill(unsqueeze12_out1.clone(), cast22_out1);
        let transpose37_out1 = where34_out1.permute([0, 2, 1]);
        let conv1d12_out1 = self.conv1d12.forward(transpose37_out1);
        let transpose38_out1 = conv1d12_out1.permute([0, 2, 1]);
        let layernormalization34_out1 = {
            let dtype = transpose38_out1.dtype();
            self.layernormalization34
                .forward(transpose38_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let sigmoid35_out1 = burn::tensor::activation::sigmoid(
            layernormalization34_out1.clone(),
        );
        let mul138_out1 = layernormalization34_out1.mul(sigmoid35_out1);
        let linear48_out1 = self.linear48.forward(mul138_out1);
        let add72_out1 = add71_out1.add(linear48_out1);
        let layernormalization35_out1 = {
            let dtype = add72_out1.clone().dtype();
            self.layernormalization35
                .forward(add72_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear49_out1 = self.linear49.forward(layernormalization35_out1);
        let sigmoid36_out1 = burn::tensor::activation::sigmoid(linear49_out1.clone());
        let mul139_out1 = linear49_out1.mul(sigmoid36_out1);
        let linear50_out1 = self.linear50.forward(mul139_out1);
        let mul140_out1 = linear50_out1
            .mul((constant213_out1).unsqueeze_dims(&[0isize, 1isize]));
        let add73_out1 = add72_out1.add(mul140_out1);
        let layernormalization36_out1 = {
            let dtype = add73_out1.dtype();
            self.layernormalization36
                .forward(add73_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let cast21_out1 = 0f32;
        let where35_out1 = layernormalization36_out1
            .mask_fill(unsqueeze12_out1, cast21_out1);
        let layernormalization37_out1 = {
            let dtype = where35_out1.dtype();
            self.layernormalization37
                .forward(where35_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear51_out1 = self.linear51.forward(layernormalization37_out1);
        let logsoftmax1_out1 = log_softmax(linear51_out1, 2);
        logsoftmax1_out1
    }
}

#[derive(Module, Debug)]
pub struct Model {
    submodule1: Submodule1,
    submodule2: Submodule2,
    submodule3: Submodule3,
    submodule4: Submodule4,
    submodule5: Submodule5,
    submodule6: Submodule6,
    submodule7: Submodule7,
    submodule8: Submodule8,
    #[module(skip)]
    device: Device,
}


extern crate std;

impl Default for Model {
    fn default() -> Self {
        Self::from_file("model/conmamba.bpk", &Default::default())
    }
}

impl Model {
    /// Load model weights from a burnpack file.
    pub fn from_file<P: AsRef<std::path::Path>>(file: P, device: &Device) -> Self {
        let mut model = Self::new(device);
        let mut store = BurnpackStore::from_file(&file);
        model
            .load_from(&mut store)
            .unwrap_or_else(|e| {
                panic!("Failed to load burnpack file {}: {e}", file.as_ref().display())
            });
        model
    }

    /// Load model weights from in-memory bytes.
    ///
    /// The bytes must be the contents of a `.bpk` file.
    pub fn from_bytes(bytes: Bytes, device: &Device) -> Self {
        let mut model = Self::new(device);
        let mut store = BurnpackStore::from_bytes(Some(bytes));
        model
            .load_from(&mut store)
            .unwrap_or_else(|e| panic!("Failed to load burnpack bytes: {e}"));
        model
    }
}

impl Model {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let submodule1 = Submodule1::new(device);
        let submodule2 = Submodule2::new(device);
        let submodule3 = Submodule3::new(device);
        let submodule4 = Submodule4::new(device);
        let submodule5 = Submodule5::new(device);
        let submodule6 = Submodule6::new(device);
        let submodule7 = Submodule7::new(device);
        let submodule8 = Submodule8::new(device);
        Self {
            submodule1,
            submodule2,
            submodule3,
            submodule4,
            submodule5,
            submodule6,
            submodule7,
            submodule8,
            device: device.clone(),
        }
    }

    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(
        &self,
        wav: Tensor<2>,
        wav_lengths: Tensor<1, Int>,
    ) -> (Tensor<3>, Tensor<1, Int>) {
        let (
            reshape7_out1,
            unsqueeze12_out1,
            expand13_out1,
            concat6_out1,
            sub4_out1,
            sub5_out1,
            div4_out1,
            unsqueeze9_out1,
            concat5_out1,
            concat7_out1,
            concat2_out1,
            concat3_out1,
            constant195_out1,
            constant199_out1,
            sub10_out1,
        ) = self.submodule1.forward(wav, wav_lengths);
        let (
            add16_out1,
            constant213_out1,
            constant177_out1,
            constant191_out1,
            constant188_out1,
            constant180_out1,
        ) = self
            .submodule2
            .forward(
                reshape7_out1,
                unsqueeze12_out1.clone(),
                expand13_out1.clone(),
                concat6_out1.clone(),
                sub4_out1.clone(),
                sub5_out1.clone(),
                div4_out1.clone(),
                unsqueeze9_out1.clone(),
                concat5_out1.clone(),
                concat7_out1.clone(),
                concat2_out1.clone(),
                concat3_out1.clone(),
                constant195_out1.clone(),
                constant199_out1.clone(),
            );
        let add27_out1 = self
            .submodule3
            .forward(
                add16_out1,
                unsqueeze12_out1.clone(),
                constant213_out1.clone(),
                expand13_out1.clone(),
                constant177_out1.clone(),
                concat6_out1.clone(),
                sub4_out1.clone(),
                sub5_out1.clone(),
                div4_out1.clone(),
                unsqueeze9_out1.clone(),
                constant191_out1.clone(),
                constant188_out1.clone(),
                concat5_out1.clone(),
                concat7_out1.clone(),
                constant180_out1.clone(),
                concat2_out1.clone(),
                concat3_out1.clone(),
                constant195_out1.clone(),
                constant199_out1.clone(),
            );
        let add38_out1 = self
            .submodule4
            .forward(
                add27_out1,
                unsqueeze12_out1.clone(),
                constant213_out1.clone(),
                expand13_out1.clone(),
                constant177_out1.clone(),
                concat6_out1.clone(),
                sub4_out1.clone(),
                sub5_out1.clone(),
                div4_out1.clone(),
                unsqueeze9_out1.clone(),
                constant191_out1.clone(),
                constant188_out1.clone(),
                concat5_out1.clone(),
                concat7_out1.clone(),
                constant180_out1.clone(),
                concat2_out1.clone(),
                concat3_out1.clone(),
                constant195_out1.clone(),
                constant199_out1.clone(),
            );
        let add49_out1 = self
            .submodule5
            .forward(
                add38_out1,
                unsqueeze12_out1.clone(),
                constant213_out1.clone(),
                expand13_out1.clone(),
                constant177_out1.clone(),
                concat6_out1.clone(),
                sub4_out1.clone(),
                sub5_out1.clone(),
                div4_out1.clone(),
                unsqueeze9_out1.clone(),
                constant191_out1.clone(),
                constant188_out1.clone(),
                concat5_out1.clone(),
                concat7_out1.clone(),
                constant180_out1.clone(),
                concat2_out1.clone(),
                concat3_out1.clone(),
                constant195_out1.clone(),
                constant199_out1.clone(),
            );
        let add60_out1 = self
            .submodule6
            .forward(
                add49_out1,
                unsqueeze12_out1.clone(),
                constant213_out1.clone(),
                expand13_out1.clone(),
                constant177_out1.clone(),
                concat6_out1.clone(),
                sub4_out1.clone(),
                sub5_out1.clone(),
                div4_out1.clone(),
                unsqueeze9_out1.clone(),
                constant191_out1.clone(),
                constant188_out1.clone(),
                concat5_out1.clone(),
                concat7_out1.clone(),
                constant180_out1.clone(),
                concat2_out1.clone(),
                concat3_out1.clone(),
                constant195_out1.clone(),
                constant199_out1.clone(),
            );
        let (add67_out1, exp6_out1, unsqueeze75_out1, mul120_out1, add63_out1) = self
            .submodule7
            .forward(
                add60_out1,
                unsqueeze12_out1.clone(),
                constant213_out1.clone(),
                expand13_out1.clone(),
                constant177_out1,
                concat6_out1,
                sub4_out1,
                sub5_out1,
                div4_out1,
                unsqueeze9_out1,
                constant191_out1,
                constant188_out1,
            );
        let logsoftmax1_out1 = self
            .submodule8
            .forward(
                add67_out1,
                concat5_out1,
                concat7_out1,
                constant180_out1,
                exp6_out1,
                unsqueeze75_out1,
                concat2_out1,
                mul120_out1,
                concat3_out1,
                constant195_out1,
                constant199_out1,
                expand13_out1,
                add63_out1,
                unsqueeze12_out1,
                constant213_out1,
            );
        (logsoftmax1_out1, sub10_out1)
    }
}
