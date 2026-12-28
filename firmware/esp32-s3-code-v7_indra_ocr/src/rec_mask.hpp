#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>
#include "dl_module_creator.hpp"
#include "dl_module_elemwise.hpp"
#include "dl_module_transpose.hpp"

namespace indra
{
inline int valid_steps = 0;
inline int mask_ops = 0;
inline std::set<std::string> transposed_masks;

class MaskMul final : public dl::module::Mul
{
public:
  explicit MaskMul(const char *node)
      : dl::module::Mul(node, dl::MODULE_NON_INPLACE, dl::QUANT_TYPE_SYMM_16BIT) {}

  void forward(dl::ModelContext *context, dl::runtime_mode_t mode) override
  {
    auto *x = context->get_tensor(m_inputs_index[0]);
    auto *mask = context->get_tensor(m_inputs_index[1]);
    auto *out = context->get_tensor(m_outputs_index[0]);
    const auto &shape = x->get_shape();
    const auto &ms = mask->get_shape();
    if (valid_steps <= 0 || valid_steps > 160 || x->get_dtype() != dl::DATA_TYPE_INT16 ||
        out->get_dtype() != dl::DATA_TYPE_INT16 || shape.size() != 3 || shape[0] != 1 ||
        shape != out->get_shape() || ms.size() != 3 || mask->get_size() != 160 ||
        !((ms[1] == 160 && shape[1] == 160) || (ms[2] == 160 && shape[2] == 160)))
    {
      dl::module::Mul::forward(context, mode);
      return;
    }
    const auto *src = x->get_element_ptr<int16_t>();
    auto *dst = out->get_element_ptr<int16_t>();
    const int rows = ms[1] == 160 ? 1 : shape[1];
    const int width = x->get_size() / rows;
    const int keep = valid_steps * (width / 160);
    const int shift = x->get_exponent() - out->get_exponent();
    for (int i = 0; i < rows; ++i)
    {
      if (shift == 0)
        std::copy_n(src, keep, dst);
      else
        for (int j = 0; j < keep; ++j)
          dst[j] = static_cast<int16_t>(std::clamp(std::floor(std::ldexp(float(src[j]), shift) + 0.5f),
                                                   -32768.0f, 32767.0f));
      std::fill(dst + keep, dst + width, 0);
      src += width;
      dst += width;
    }
  }
};

inline void register_mask_ops()
{
  auto *factory = dl::module::ModuleCreator::get_instance();
  factory->register_dl_modules();
  factory->register_module("Transpose", [](fbs::FbsModel *model, std::string node) {
    std::vector<std::string> inputs, outputs;
    model->get_operation_inputs_and_outputs(node, inputs, outputs);
    if (inputs.size() == 1 && inputs.front() == "mask" && outputs.size() == 1)
      transposed_masks.insert(outputs.front());
    return dl::module::Transpose::deserialize(model, node);
  });
  factory->register_module("Mul", [](fbs::FbsModel *model, std::string node) -> dl::module::Module * {
    std::vector<std::string> inputs, outputs;
    model->get_operation_inputs_and_outputs(node, inputs, outputs);
    if (inputs.size() == 2 && (inputs[1] == "mask" || transposed_masks.count(inputs[1])))
    {
      ++mask_ops;
      return new MaskMul(node.c_str());
    }
    return dl::module::Mul::deserialize(model, node);
  });
}
}
