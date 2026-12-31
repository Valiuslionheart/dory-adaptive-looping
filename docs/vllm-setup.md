# Dory2.0 vLLM setup notes

These instructions follow the official [Dory2.0 model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16).

## Supported vLLM build

The model card currently says Dory2.0 support is still under review upstream.
Until it lands in a normal vLLM release, it points to the \`dory2-rebase-20261103\`
branch of the \`fladhak/vllm\` fork.

Run the following in a compatible Linux environment (for example, Ubuntu under
WSL2 on Windows):

~~~bash
export VLLM_USE_PRECOMPILED=1
export VLLM_PRECOMPILED_WHEEL_COMMIT=0b5a44fe08c86883a71223ec2920865ca5c1a227
python -m pip install "git+https://github.com/fladhak/vllm.git@dory2-rebase-20261103"
~~~

vLLM does not support Windows natively. Its installation documentation points
Windows users to WSL with a compatible Linux distribution.

## Start a Dory2.0 server

The official launch example is:

~~~bash
vllm serve nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 \
  --dtype bfloat16 \
  --max-model-len 262144 \
  --hf-overrides '{"n_recurrent_loops": 4, "recurrent_kv_cache_mode": "per_loop"}' \
  --speculative-config '{"method": "loop_draft", "num_speculative_tokens": 3, "draft_loops": 1}' \
  --enable-prefix-caching \
  --attention-config '{"backend": "FLASH_ATTN"}' \
  --reasoning-parser nemotron_v3 \
  --tool-call-parser qwen3_coder \
  --enable-auto-tool-choice
~~~

For a first controller smoke test, you can simplify the launch and use a
smaller \`--max-model-len\` to reduce KV-cache requirements. Keep the
\`n_recurrent_loops: 4\` and \`recurrent_kv_cache_mode: per_loop\` overrides:
the server must be configured to support the maximum loop budget that the
controller may request.

The adapter sends a request with:

~~~json
{
  "vllm_xargs": {
    "num_loops": 3
  }
}
~~~

The selected value is set independently for each request and must be between
1 and 4. It is not necessary to restart the server between requests.

## Hardware note

The BF16 checkpoint has 4 billion parameters, so the weights alone are
approximately 8 GB at two bytes per parameter; runtime memory is additional.
NVIDIA also publishes a smaller NVFP4 export, but native NVFP4 compute requires
Blackwell-class hardware or newer. Check the current hardware and runtime
support matrix before choosing a checkpoint.

A machine with less available VRAM may need a remote GPU server or a separately
validated compatible quantization/offload configuration. The controller
itself can run on a different machine from the inference server.

## First end-to-end test

After the server reports ready, from the repository root run:

~~~bash
python run_adaptive.py \
  --url http://127.0.0.1:8000 \
  --model nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 \
  --dry-run
~~~

The above previews only the routing decisions. Remove \`--dry-run\` to send
requests to the live server and write \`results/adaptive.csv\`.

## References

- [Dory2.0 model card and vLLM instructions](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)
- [vLLM installation requirements](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)
- [NVIDIA NVFP4 format and hardware support](https://developer.nvidia.com/nvfp4)
