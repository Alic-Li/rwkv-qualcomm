#!/usr/bin/env bash
set -eo pipefail
cd /workspace/rwkv-qualcomm

# 1. Set up QAIRT and the input paths.
source /opt/venv-qairt253/bin/activate
export QNN_SDK_ROOT=/opt/qairt/2.53.0.261127
export PATH="$QNN_SDK_ROOT/bin/x86_64-linux-clang:$PATH"
export LD_LIBRARY_PATH="$QNN_SDK_ROOT/lib/x86_64-linux-clang"
export OMP_NUM_THREADS=8

stem=rwkv7-g1m-7.2b-20261130-ctx65536
model="/workspace/models/$stem.pth"
enc=work_7b_v253_59g
# Give each full rebuild independent DLC, context, and schematic names.
name="rwkv7_g1m_7b_v253_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
out="output/${name}_sm8850"

test -s "$model"
test -s "$enc/$stem.encodings"
test -s "$enc/${stem}_prefill.encodings"
test -s hexagon/HTP/RwkvWkvOpPackage/build/x86_64-linux-clang/libQnnRwkvWkvOpPackage.so
qnn-context-binary-generator --version
mkdir -p output
mkdir "$out"
mkdir "$out/schematic" "$out/.qairt-python"
echo "Build output: $out"
printf '%s\n' 'import onnx.version' > "$out/.qairt-python/sitecustomize.py"
export PYTHONPATH="$PWD/$out/.qairt-python:$QNN_SDK_ROOT/lib/python"

# 2. Convert the decode and prefill graphs to DLC.
python -u convert_model_dlc.py "$model" --chunks 8 --qnn_float_width 16 --wkv_customop --ext_embedding --heads_per_split 8 --output_name "$name" --quant_encodings "$enc/$stem.encodings" 2>&1 | tee "$out/decode-dlc.log"
python -u convert_model_dlc.py "$model" --chunks 8 --qnn_float_width 16 --wkv_customop --ext_embedding --heads_per_split 8 --output_name "$name" --prefill_model --prefill_seq_length 16 --quant_encodings "$enc/${stem}_prefill.encodings" 2>&1 | tee "$out/prefill-dlc.log"

# 3. Compile the eight SM8850 contexts with Optrace.
python -u make_context_cache_binary_dlc.py --use_optrace --wkv_customop --output_name chunk1of8 "onnx/${name}_chunk1of8_embedding/${name}_embedding_chunk1of8.dlc,onnx/${name}_chunk1of8_embedding_prefill/${name}_embedding_prefill_chunk1of8.dlc" "$out" SM8850 2>&1 | tee "$out/chunk1of8.log"
test -s "$out/chunk1of8.bin"
python -u make_context_cache_binary_dlc.py --use_optrace --wkv_customop --output_name chunk2of8 "onnx/${name}_chunk2of8_embedding/${name}_embedding_chunk2of8.dlc,onnx/${name}_chunk2of8_embedding_prefill/${name}_embedding_prefill_chunk2of8.dlc" "$out" SM8850 2>&1 | tee "$out/chunk2of8.log"
test -s "$out/chunk2of8.bin"
python -u make_context_cache_binary_dlc.py --use_optrace --wkv_customop --output_name chunk3of8 "onnx/${name}_chunk3of8_embedding/${name}_embedding_chunk3of8.dlc,onnx/${name}_chunk3of8_embedding_prefill/${name}_embedding_prefill_chunk3of8.dlc" "$out" SM8850 2>&1 | tee "$out/chunk3of8.log"
test -s "$out/chunk3of8.bin"
python -u make_context_cache_binary_dlc.py --use_optrace --wkv_customop --output_name chunk4of8 "onnx/${name}_chunk4of8_embedding/${name}_embedding_chunk4of8.dlc,onnx/${name}_chunk4of8_embedding_prefill/${name}_embedding_prefill_chunk4of8.dlc" "$out" SM8850 2>&1 | tee "$out/chunk4of8.log"
test -s "$out/chunk4of8.bin"
python -u make_context_cache_binary_dlc.py --use_optrace --wkv_customop --output_name chunk5of8 "onnx/${name}_chunk5of8_embedding/${name}_embedding_chunk5of8.dlc,onnx/${name}_chunk5of8_embedding_prefill/${name}_embedding_prefill_chunk5of8.dlc" "$out" SM8850 2>&1 | tee "$out/chunk5of8.log"
test -s "$out/chunk5of8.bin"
python -u make_context_cache_binary_dlc.py --use_optrace --wkv_customop --output_name chunk6of8 "onnx/${name}_chunk6of8_embedding/${name}_embedding_chunk6of8.dlc,onnx/${name}_chunk6of8_embedding_prefill/${name}_embedding_prefill_chunk6of8.dlc" "$out" SM8850 2>&1 | tee "$out/chunk6of8.log"
test -s "$out/chunk6of8.bin"
python -u make_context_cache_binary_dlc.py --use_optrace --wkv_customop --output_name chunk7of8 "onnx/${name}_chunk7of8_embedding/${name}_embedding_chunk7of8.dlc,onnx/${name}_chunk7of8_embedding_prefill/${name}_embedding_prefill_chunk7of8.dlc" "$out" SM8850 2>&1 | tee "$out/chunk7of8.log"
test -s "$out/chunk7of8.bin"
python -u make_context_cache_binary_dlc.py --use_optrace --wkv_customop --output_name chunk8of8 "onnx/${name}_chunk8of8_embedding/${name}_embedding_chunk8of8.dlc,onnx/${name}_chunk8of8_embedding_prefill/${name}_embedding_prefill_chunk8of8.dlc" "$out" SM8850 2>&1 | tee "$out/chunk8of8.log"
test -s "$out/chunk8of8.bin"

mv -- "${name}"_embedding_*_schematic.bin "$out/schematic/"
test "$(find "$out/schematic" -maxdepth 1 -name "${name}_embedding_*_schematic.bin" | wc -l)" -eq 16

# 4. Read the required spill/fill size and pack the contexts and embedding.
qnn-context-binary-utility --context_binary "$out/chunk1of8.bin" --json_file "$out/chunk1of8.json"
qnn-context-binary-utility --context_binary "$out/chunk2of8.bin" --json_file "$out/chunk2of8.json"
qnn-context-binary-utility --context_binary "$out/chunk3of8.bin" --json_file "$out/chunk3of8.json"
qnn-context-binary-utility --context_binary "$out/chunk4of8.bin" --json_file "$out/chunk4of8.json"
qnn-context-binary-utility --context_binary "$out/chunk5of8.bin" --json_file "$out/chunk5of8.json"
qnn-context-binary-utility --context_binary "$out/chunk6of8.bin" --json_file "$out/chunk6of8.json"
qnn-context-binary-utility --context_binary "$out/chunk7of8.bin" --json_file "$out/chunk7of8.json"
qnn-context-binary-utility --context_binary "$out/chunk8of8.bin" --json_file "$out/chunk8of8.json"
spill_fill=$(python -c 'import json, sys; from pathlib import Path; print(max(g["info"]["graphBlobInfo"]["info"]["spillFillBufferSize"] for p in sys.argv[1:] for g in json.loads(Path(p).read_text())["info"]["graphs"]))' "$out"/chunk*of8.json)
model_files="$out/chunk1of8.bin,$out/chunk2of8.bin,$out/chunk3of8.bin,$out/chunk4of8.bin,$out/chunk5of8.bin,$out/chunk6of8.bin,$out/chunk7of8.bin,$out/chunk8of8.bin"
pack="$out/${name}_a16w4_sm8850_optrace.rmpack"

python -u pack_model_file.py --hidden_size 4096 --vocab_size 65536 --quant_type a16w4 --target_platform SM8850 --model_files "$model_files" --spill_fill_buffer_size "$spill_fill" --external_embedding_file "onnx/${name}_chunk1of8.uint16.emb" --external_embedding_dtype uint16 --output "$pack.partial"
mv -- "$pack.partial" "$pack"
ls -lh "$pack"
