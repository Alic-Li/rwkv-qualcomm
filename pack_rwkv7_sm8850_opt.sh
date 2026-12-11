#!/usr/bin/env bash
set -eo pipefail
cd /workspace/rwkv-qualcomm

source /opt/venv-qairt253/bin/activate
export QNN_SDK_ROOT=/opt/qairt/2.53.0.261127
export PATH="$QNN_SDK_ROOT/bin/x86_64-linux-clang:$PATH"
export LD_LIBRARY_PATH="$QNN_SDK_ROOT/lib/x86_64-linux-clang"
export OMP_NUM_THREADS=16
export RWKV_QNN_ENABLE_DLBC=1

stem=rwkv7-g1m-7.2b-20261130-ctx65536
model="/workspace/models/$stem.pth"
enc=work_7b_v253_59g
name="rwkv7_g1m_7b_v253_opt_c4_p64_dlbc"
out="output/${name}_sm8850"

rm -rf "$out"
mkdir -p "$out" "$out/.qairt-python"
printf '%s\n' 'import onnx.version' > "$out/.qairt-python/sitecustomize.py"
export PYTHONPATH="$PWD/$out/.qairt-python:$QNN_SDK_ROOT/lib/python"

echo "=== [1/4] Exporting Decode DLC (4 chunks) ==="
python -u convert_model_dlc.py "$model" --chunks 4 --qnn_float_width 16 --wkv_customop --ext_embedding --heads_per_split 8 --output_name "$name" --quant_encodings "$enc/$stem.encodings" > "$out/decode-dlc.log" 2>&1

echo "=== [2/4] Exporting Prefill DLC (4 chunks, seq_len=64) ==="
python -u convert_model_dlc.py "$model" --chunks 4 --qnn_float_width 16 --wkv_customop --ext_embedding --heads_per_split 8 --output_name "$name" --prefill_model --prefill_seq_length 64 --quant_encodings "$enc/${stem}_prefill.encodings" > "$out/prefill-dlc.log" 2>&1

echo "=== [3/4] Compiling 4 SM8850 contexts (2 in parallel) ==="
python -u make_context_cache_binary_dlc.py --wkv_customop --output_name chunk1of4 "onnx/${name}_chunk1of4_embedding/${name}_embedding_chunk1of4.dlc,onnx/${name}_chunk1of4_embedding_prefill/${name}_embedding_prefill_chunk1of4.dlc" "$out" SM8850 > "$out/chunk1of4.log" 2>&1 &
pid1=$!
python -u make_context_cache_binary_dlc.py --wkv_customop --output_name chunk2of4 "onnx/${name}_chunk2of4_embedding/${name}_embedding_chunk2of4.dlc,onnx/${name}_chunk2of4_embedding_prefill/${name}_embedding_prefill_chunk2of4.dlc" "$out" SM8850 > "$out/chunk2of4.log" 2>&1 &
pid2=$!
wait $pid1 $pid2
test -s "$out/chunk1of4.bin"
test -s "$out/chunk2of4.bin"

python -u make_context_cache_binary_dlc.py --wkv_customop --output_name chunk3of4 "onnx/${name}_chunk3of4_embedding/${name}_embedding_chunk3of4.dlc,onnx/${name}_chunk3of4_embedding_prefill/${name}_embedding_prefill_chunk3of4.dlc" "$out" SM8850 > "$out/chunk3of4.log" 2>&1 &
pid3=$!
python -u make_context_cache_binary_dlc.py --wkv_customop --output_name chunk4of4 "onnx/${name}_chunk4of4_embedding/${name}_embedding_chunk4of4.dlc,onnx/${name}_chunk4of4_embedding_prefill/${name}_embedding_prefill_chunk4of4.dlc" "$out" SM8850 > "$out/chunk4of4.log" 2>&1 &
pid4=$!
wait $pid3 $pid4
test -s "$out/chunk3of4.bin"
test -s "$out/chunk4of4.bin"

echo "=== [4/4] Packing .rmpack ==="
for i in 1 2 3 4; do
  qnn-context-binary-utility --context_binary "$out/chunk${i}of4.bin" --json_file "$out/chunk${i}of4.json"
done
spill_fill=$(python -c 'import json, sys; from pathlib import Path; print(max(g["info"]["graphBlobInfo"]["info"]["spillFillBufferSize"] for p in sys.argv[1:] for g in json.loads(Path(p).read_text())["info"]["graphs"]))' "$out"/chunk*of4.json)
model_files="$out/chunk1of4.bin,$out/chunk2of4.bin,$out/chunk3of4.bin,$out/chunk4of4.bin"
pack="$out/${name}_a16w4_sm8850.rmpack"

python -u pack_model_file.py --hidden_size 4096 --vocab_size 65536 --quant_type a16w4 --target_platform SM8850 --model_files "$model_files" --spill_fill_buffer_size "$spill_fill" --external_embedding_file "onnx/${name}_chunk1of4.uint16.emb" --external_embedding_dtype uint16 --output "$pack.partial"
mv -- "$pack.partial" "$pack"
ls -lh "$pack"
