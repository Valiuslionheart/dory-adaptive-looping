# Adaptive loop controller for Dory 2.0

A small, experimental controller that allocates Dory2.0's 1–4 recurrent loops
per request. The current milestone is **Level 1: request-level adaptive
selection**.

**Status:** fixed-loop baseline plus a deterministic heuristic controller.
No learned policy or benchmark claims yet.

## Level 1: adaptive inference (vLLM)

Dory2.0's documented vLLM extension accepts a per-request loop budget through
the vllm_xargs.num_loops field. Run the adaptive controller against a Dory2.0
server that supports this extension:

~~~bash
python run_adaptive.py \
  --url http://127.0.0.1:8000 \
  --model nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 \
  --questions questions.jsonl \
  --out results/adaptive.csv
~~~

Preview decisions without contacting a model server:

~~~bash
python run_adaptive.py --dry-run
~~~

The runner uses only the Python standard library. It defaults to temperature
1.0 and top-p 0.95, matching NVIDIA's model-card recommendation. Pass
--api-key or set OPENAI_API_KEY for a protected server.

See [Dory2.0 vLLM setup notes](docs/vllm-setup.md) for the currently documented
Dory-enabled vLLM branch and server launch requirements.

### Important runtime note

Dory2.0 support is not yet part of a standard vLLM release according to the
model card. Use the Dory2-enabled branch documented there, and verify the
supported install instructions before upgrading it.

The documented llama.cpp interface sets dory2.num_loops at server startup,
so it cannot use this request-level controller without restarting the server
for each request. Use llama.cpp for fixed-loop experiments only.

## Fixed-loop baselines

~~~bash
# vLLM: compare fixed 1, 2, and 4 loop budgets
python run_loops.py --backend vllm --loops 1 2 4

# llama.cpp: start/restart the server at a chosen loop count, then run:
python run_loops.py --backend llamacpp --loops 2
~~~

Use identical sampling parameters for fair comparisons. Both runners default
to temperature 1.0 and top-p 0.95.

## Tests

~~~bash
python -m unittest discover -s tests -v
~~~

## Design and limitations

See [docs/level-1-design.md](docs/level-1-design.md). The initial controller is
a transparent heuristic baseline, not a learned difficulty model. It selects
one budget before generation; token-level and mid-generation adaptation are
future research.

## Credits

Model: NVIDIA Nemotron Labs Dory 2.0 (OpenMDW-1.1). Weights are not included.
Built with AI assistance; see commit history for implementation contributions.
