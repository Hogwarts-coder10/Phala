// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "phala/nn/layers.hpp"
#include "phala/nn/optim.hpp"
#include "phala/nn/tensor.hpp"

namespace nb = nanobind;
using namespace phala::nn;

namespace {

nb::ndarray<nb::numpy, const Scalar>
make_readonly_view(const std::vector<Scalar> &buf,
                   const std::vector<std::size_t> &shape, nb::handle owner) {
  return nb::ndarray<nb::numpy, const Scalar>(buf.data(), shape.size(),
                                              shape.data(), owner);
}

Tensor tensor_from_numpy(
    const nb::ndarray<const Scalar, nb::c_contig, nb::device::cpu> &arr,
    bool requires_grad) {
  if (arr.ndim() == 0 || arr.ndim() > 2) {
    throw std::invalid_argument(
        "Tensor.from_numpy expects a 1D or 2D contiguous float64 array.");
  }
  std::vector<std::size_t> shape(arr.ndim());
  std::size_t total = 1;
  for (std::size_t i = 0; i < arr.ndim(); ++i) {
    shape[i] = arr.shape(i);
    total *= shape[i];
  }
  std::vector<Scalar> data(total);
  std::memcpy(data.data(), arr.data(), total * sizeof(Scalar));
  return Tensor(std::move(shape), std::move(data), requires_grad);
}

} // namespace

void bind_nn(nb::module_ &m) {
  auto nn_mod = m.def_submodule(
      "nn", "Lean C++20 tensor and reverse-mode autograd core.");

  nb::enum_<Activation>(nn_mod, "Activation")
      .value("None_", Activation::None)
      .value("ReLU", Activation::ReLU)
      .value("LeakyReLU", Activation::LeakyReLU)
      .value("GeLU", Activation::GeLU)
      .value("Tanh", Activation::Tanh)
      .value("Softmax", Activation::SoftMax);

  nb::class_<Tensor>(nn_mod, "Tensor")
      .def(nb::init<>())
      .def(nb::init<std::vector<std::size_t>, bool>(), nb::arg("shape"),
           nb::arg("requires_grad") = false)
      .def(nb::init<std::vector<std::size_t>, std::vector<Scalar>, bool>(),
           nb::arg("shape"), nb::arg("data"), nb::arg("requires_grad") = false)
      .def_static("zeros", &Tensor::zeros, nb::arg("shape"),
                  nb::arg("requires_grad") = false)
      .def_static("ones", &Tensor::ones, nb::arg("shape"),
                  nb::arg("requires_grad") = false)
      .def_static("scalar", &Tensor::scalar, nb::arg("value"),
                  nb::arg("requires_grad") = false)
      .def_static("from_numpy", &tensor_from_numpy, nb::arg("array"),
                  nb::arg("requires_grad") = false)
      .def_prop_ro("shape", &Tensor::shape)
      .def_prop_ro("ndim", &Tensor::ndim)
      .def_prop_ro("size", &Tensor::size)
      .def_prop_ro("requires_grad", &Tensor::requires_grad)
      .def(
          "numpy",
          [](const Tensor &t) {
            return make_readonly_view(t.data(), t.shape(), nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def(
          "grad_numpy",
          [](const Tensor &t) {
            return make_readonly_view(t.grad(), t.shape(), nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def("item", &Tensor::item)
      .def("zero_grad", &Tensor::zero_grad)
      .def("backward", &Tensor::backward)
      .def("detach_graph", &Tensor::detach_graph)
      .def("copy_from_numpy", [](Tensor &t,
                                 const nb::ndarray<const Scalar, nb::c_contig,
                                                   nb::device::cpu> &arr) {
        if (arr.size() != t.size()) {
          throw std::invalid_argument("copy_from_numpy: size mismatch.");
        }
        std::memcpy(t.data().data(), arr.data(), t.size() * sizeof(Scalar));
      });

  // Ops & activations
  nn_mod.def("add", &add);
  nn_mod.def("add_bias", &add_bias);
  nn_mod.def("sub", &sub);
  nn_mod.def("mul", &mul);
  nn_mod.def("matmul", &matmul);
  nn_mod.def("relu", &relu);
  nn_mod.def("leaky_relu", &leaky_relu, nb::arg("x"),
             nb::arg("negative_slope") = 0.01);
  nn_mod.def("gelu", &gelu);
  nn_mod.def("tanh", &tanh_act);
  nn_mod.def("softmax", &softmax);
  nn_mod.def("sum", &sum);
  nn_mod.def("mean", &mean);
  nn_mod.def("mse_loss", &mse_loss);
  nn_mod.def("huber_loss", &huber_loss, nb::arg("pred"), nb::arg("target"),
             nb::arg("delta") = 1.0);

  // RL-specific ops
  nn_mod.def("detach", &detach);
  nn_mod.def("exp", &exp_op);
  nn_mod.def("log", &log_op);
  nn_mod.def("clamp", &clamp, nb::arg("x"), nb::arg("min_val"),
             nb::arg("max_val"));
  nn_mod.def("log_softmax", &log_softmax);
  nn_mod.def("gather", &gather, nb::arg("x"), nb::arg("indices"));
  nn_mod.def("clip_grad_norm", &clip_grad_norm, nb::arg("params"),
             nb::arg("max_norm"));

  nn_mod.def("dueling_combine", &dueling_combine, nb::arg("value"),
             nb::arg("advantage"));
  nn_mod.def("weighted_mse_loss", &weighted_mse_loss, nb::arg("pred"),
             nb::arg("target"), nb::arg("weights"));
  nn_mod.def("weighted_huber_loss", &weighted_huber_loss, nb::arg("pred"),
             nb::arg("target"), nb::arg("weights"), nb::arg("delta") = 1.0);

  nb::class_<Linear>(nn_mod, "Linear")
      .def(nb::init<std::size_t, std::size_t, bool, std::uint64_t>(),
           nb::arg("in_features"), nb::arg("out_features"),
           nb::arg("use_relu_init") = true, nb::arg("seed") = 42)
      .def("forward", &Linear::forward)
      .def("parameters", &Linear::parameters)
      .def("zero_grad", &Linear::zero_grad)
      .def_prop_ro("in_features", &Linear::in_features)
      .def_prop_ro("out_features", &Linear::out_features)
      .def_prop_ro("weight", [](const Linear &l) { return l.weight(); })
      .def_prop_ro("bias", [](const Linear &l) { return l.bias(); });

  nb::class_<MLP>(nn_mod, "MLP")
      .def(nb::init<const std::vector<std::size_t> &, Activation, Activation,
                    std::uint64_t>(),
           nb::arg("layer_sizes"),
           nb::arg("hidden_activation") = Activation::ReLU,
           nb::arg("output_activation") = Activation::None,
           nb::arg("seed") = 42)
      .def("forward", &MLP::forward)
      .def("parameters", &MLP::parameters)
      .def("zero_grad", &MLP::zero_grad)
      .def("hard_update_from", &MLP::hard_update_from)
      .def("soft_update_from", &MLP::soft_update_from, nb::arg("source"),
           nb::arg("tau"))
      .def_prop_ro("input_dim", &MLP::input_dim)
      .def_prop_ro("output_dim", &MLP::output_dim);

  nb::class_<SGD>(nn_mod, "SGD")
      .def(nb::init<std::vector<Tensor>, Scalar, Scalar>(), nb::arg("params"),
           nb::arg("lr") = 1e-2, nb::arg("max_grad_norm") = 0.0)
      .def("step", &SGD::step)
      .def("zero_grad", &SGD::zero_grad)
      .def_prop_rw("lr", &SGD::lr, &SGD::set_lr);

  nb::class_<Adam>(nn_mod, "Adam")
      .def(nb::init<std::vector<Tensor>, Scalar, Scalar, Scalar, Scalar,
                    Scalar>(),
           nb::arg("params"), nb::arg("lr") = 1e-3, nb::arg("beta1") = 0.9,
           nb::arg("beta2") = 0.999, nb::arg("eps") = 1e-8,
           nb::arg("max_grad_norm") = 0.0)
      .def("step", &Adam::step)
      .def("zero_grad", &Adam::zero_grad)
      .def_prop_rw("lr", &Adam::lr, &Adam::set_lr)
      .def_prop_ro("step_count", &Adam::step_count);
}
