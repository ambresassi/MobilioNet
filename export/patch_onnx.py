"""Rewrites an exported ONNX for Unity/Sentis: folds ImageNet normalization into
the input, and argmax plus a downsample into the seg output. No weights change.
"""
import argparse

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--dst", required=True)
args = ap.parse_args()
SRC = args.src
DST = args.dst

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def describe(model, label):
    print(f"=== {label} ===")
    print("inputs:")
    for inp in model.graph.input:
        t = inp.type.tensor_type
        dims = [d.dim_value if d.dim_value else d.dim_param for d in t.shape.dim]
        print(f"  {inp.name!r} dtype={onnx.TensorProto.DataType.Name(t.elem_type)} shape={dims}")
    print("outputs:")
    for out in model.graph.output:
        t = out.type.tensor_type
        dims = [d.dim_value if d.dim_value else d.dim_param for d in t.shape.dim]
        print(f"  {out.name!r} dtype={onnx.TensorProto.DataType.Name(t.elem_type)} shape={dims}")


model = onnx.load(SRC)
describe(model, "ORIGINAL")

INPUT_NAME = "image"
SEG_OUT = "seg"
DEPTH_OUT = "depth"

graph = model.graph

# --- 1. Bake ImageNet normalization into the graph ---------------------
# External input "image" now carries raw [0,1] pixels. Rename the tensor
# the rest of the network actually consumes so it doesn't collide with the
# (still raw) external input of the same name.
NORMALIZED = "image_normalized"
for node in graph.node:
    node.input[:] = [NORMALIZED if i == INPUT_NAME else i for i in node.input]

graph.initializer.append(numpy_helper.from_array(IMAGENET_MEAN, name="imagenet_mean"))
graph.initializer.append(numpy_helper.from_array(IMAGENET_STD, name="imagenet_std"))

sub_node = helper.make_node(
    "Sub", inputs=[INPUT_NAME, "imagenet_mean"], outputs=["image_centered"], name="Normalize_Sub"
)
div_node = helper.make_node(
    "Div", inputs=["image_centered", "imagenet_std"], outputs=[NORMALIZED], name="Normalize_Div"
)
graph.node.insert(0, div_node)
graph.node.insert(0, sub_node)

# graph.input for "image" is unchanged in name/shape/dtype: still float32 1x3x480x480.

# --- 2 & 3. Bake argmax + nearest-neighbor downsample into seg head ----
SEG_LOGITS = "seg_logits"
for node in graph.node:
    node.output[:] = [SEG_LOGITS if o == SEG_OUT else o for o in node.output]

argmax_node = helper.make_node(
    "ArgMax",
    inputs=[SEG_LOGITS],
    outputs=["seg_argmax"],
    axis=1,
    keepdims=0,
    name="Seg_ArgMax",
)

# onnxruntime's CPU Resize kernel has no int64 implementation, so cast to
# float32 around the resize (safe: class indices are small integers with
# exact float32 representations) and cast back to int64 for the output.
cast_to_float_node = helper.make_node(
    "Cast", inputs=["seg_argmax"], outputs=["seg_argmax_f"], to=onnx.TensorProto.FLOAT, name="Seg_CastToFloat"
)

graph.initializer.append(
    numpy_helper.from_array(np.array([1, 120, 120], dtype=np.int64), name="seg_resize_sizes")
)
resize_node = helper.make_node(
    "Resize",
    inputs=["seg_argmax_f", "", "", "seg_resize_sizes"],
    outputs=["seg_resized_f"],
    mode="nearest",
    name="Seg_Resize",
)
cast_to_int_node = helper.make_node(
    "Cast", inputs=["seg_resized_f"], outputs=[SEG_OUT], to=onnx.TensorProto.INT64, name="Seg_CastToInt64"
)
graph.node.append(argmax_node)
graph.node.append(cast_to_float_node)
graph.node.append(resize_node)
graph.node.append(cast_to_int_node)

# --- 4. depth output is untouched by the above -------------------------

# --- Update graph.output value_info -------------------------------------
new_outputs = []
for out in graph.output:
    if out.name == SEG_OUT:
        new_outputs.append(
            helper.make_tensor_value_info(SEG_OUT, onnx.TensorProto.INT64, [1, 120, 120])
        )
    else:
        new_outputs.append(out)
del graph.output[:]
graph.output.extend(new_outputs)

# --- 5. Save -------------------------------------------------------------
onnx.checker.check_model(model)
onnx.save(model, DST)

patched = onnx.load(DST)
describe(patched, "PATCHED")

# Sanity-run with onnxruntime to confirm actual I/O and a forward pass work.
sess = ort.InferenceSession(DST, providers=["CPUExecutionProvider"])
print("=== onnxruntime session I/O ===")
for i in sess.get_inputs():
    print(f"  input  {i.name!r} {i.type} {i.shape}")
for o in sess.get_outputs():
    print(f"  output {o.name!r} {o.type} {o.shape}")

dummy = np.random.rand(1, 3, 480, 480).astype(np.float32)
seg, depth = sess.run([SEG_OUT, DEPTH_OUT], {INPUT_NAME: dummy})
print("seg:", seg.shape, seg.dtype, "depth:", depth.shape, depth.dtype)
print(f"Saved patched model to {DST}")
