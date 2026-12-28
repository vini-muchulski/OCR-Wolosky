#pragma once

#include <cstdio>
#include <cstring>
#include "dl_module_creator.hpp"
#include "dl_module_resize.hpp"

namespace indra
{
inline int resize_ops = 0;

class Resize2x final : public dl::module::Resize
{
public:
  explicit Resize2x(const char *node)
      : dl::module::Resize(node, dl::RESIZE_NEAREST, {1, 1, 2, 2}, {}, false, dl::QUANT_TYPE_SYMM_16BIT) {}

  void forward(dl::ModelContext *context, dl::runtime_mode_t) override
  {
    auto *input = context->get_tensor(m_inputs_index[0]);
    auto *output = context->get_tensor(m_outputs_index[0]);
    const auto &shape = input->get_shape();
    const auto *src = input->get_element_ptr<int16_t>();
    auto *dst = output->get_element_ptr<int16_t>();
    constexpr int channels = 24;
    const int row = 2 * shape[2] * channels;
    for (int y = 0; y < shape[1]; ++y)
    {
      auto *line = dst + 2 * y * row;
      for (int x = 0; x < shape[2]; ++x)
      {
        auto *pair = line + 2 * x * channels;
        std::memcpy(pair, src, channels * sizeof(int16_t));
        std::memcpy(pair + channels, src, channels * sizeof(int16_t));
        src += channels;
      }
      std::memcpy(line + row, line, row * sizeof(int16_t));
    }
  }
};

inline void register_detector_resize()
{
  auto *factory = dl::module::ModuleCreator::get_instance();
  factory->register_dl_modules();
  factory->register_module("Resize", [](fbs::FbsModel *model, std::string node) -> dl::module::Module * {
    dl::quant_type_t quant = dl::QUANT_TYPE_NONE;
    model->get_operation_attribute(node, "quant_type", quant);
    if (quant != dl::QUANT_TYPE_SYMM_16BIT)
      return dl::module::Resize::deserialize(model, node);

    std::vector<std::string> inputs, outputs;
    model->get_operation_inputs_and_outputs(node, inputs, outputs);
    if (inputs.empty() || outputs.size() != 1)
      return nullptr;
    const auto in = model->get_value_info_shape(inputs[0]);
    const auto out = model->get_value_info_shape(outputs[0]);
    dl::resize_mode_t mode = dl::RESIZE_LINEAR;
    std::string coords, nearest;
    model->get_operation_attribute(node, "mode", mode);
    model->get_operation_attribute(node, "coordinate_transformation_mode", coords);
    model->get_operation_attribute(node, "nearest_mode", nearest);
    if (mode != dl::RESIZE_NEAREST || coords != "asymmetric" || nearest != "floor" ||
        in.size() != 4 || in[0] != 1 || in[3] != 24 ||
        out != std::vector<int>{1, 2 * in[1], 2 * in[2], 24} ||
        model->get_value_info_exponent(inputs[0]) != model->get_value_info_exponent(outputs[0]))
    {
      printf("ERRO: Resize INT16 incompativel em %s\n", node.c_str());
      return nullptr;
    }
    ++resize_ops;
    return new Resize2x(node.c_str());
  });
}
}
