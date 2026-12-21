"""Sửa đầu vào model Piper pinyin (zh_CN-chaowen) để sherpa-onnx chạy qua đường "vits" thường
(lexicon nhiều ký tự, cắt từ bằng jieba) thay vì đường Piper (chỉ nhận ký hiệu một ký tự):
- đầu vào thành (x, x_length, noise_scale, length_scale, noise_scale_w) như sherpa truyền,
  ghép ba số thành "scales" của Piper;
- tự thêm ký hiệu đầu câu "^" (id 1) và cuối câu "$" (id 2) như Piper khi huấn luyện.
Dùng: make(model_in, model_out, meta: dict). Không đổi trọng số."""
import onnx
from onnx import TensorProto, helper


def make(src, dest, meta):
    m = onnx.load(src)
    g = m.graph
    names = [i.name for i in g.input]
    assert names[:3] == ['input', 'input_lengths', 'scales'], names
    old_in, old_len, old_scales = g.input[0], g.input[1], g.input[2]
    for n in g.node:
        n.input[:] = [{'input': 'x_full', 'input_lengths': 'x_len_full', 'scales': 'scales_cat'}.get(i, i)
                      for i in n.input]
    new_inputs = [
        helper.make_tensor_value_info('x', TensorProto.INT64, [1, 'T']),
        helper.make_tensor_value_info('x_length', TensorProto.INT64, [1]),
        helper.make_tensor_value_info('noise_scale', TensorProto.FLOAT, [1]),
        helper.make_tensor_value_info('length_scale', TensorProto.FLOAT, [1]),
        helper.make_tensor_value_info('noise_scale_w', TensorProto.FLOAT, [1]),
    ]
    extra = list(g.input[3:])  # sid nếu có
    del g.input[:]
    g.input.extend(new_inputs + extra)
    pre = [
        helper.make_node('Constant', [], ['bos'], value=helper.make_tensor('bos_v', TensorProto.INT64, [1, 1], [1])),
        helper.make_node('Constant', [], ['eos'], value=helper.make_tensor('eos_v', TensorProto.INT64, [1, 1], [2])),
        helper.make_node('Constant', [], ['two'], value=helper.make_tensor('two_v', TensorProto.INT64, [1], [2])),
        helper.make_node('Concat', ['bos', 'x', 'eos'], ['x_full'], axis=1),
        helper.make_node('Add', ['x_length', 'two'], ['x_len_full']),
        helper.make_node('Concat', ['noise_scale', 'length_scale', 'noise_scale_w'], ['scales_cat'], axis=0),
    ]
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(pre + nodes)
    del m.metadata_props[:]
    for k, v in meta.items():
        p = m.metadata_props.add(); p.key, p.value = k, v
    onnx.checker.check_model(m)
    onnx.save(m, dest)
