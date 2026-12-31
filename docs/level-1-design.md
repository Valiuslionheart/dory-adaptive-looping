# Level 1 design

## Goal

Choose one valid Dory2.0 loop budget (1–4) before each request and pass that
budget to a compatible inference server. Level 1 is request-level routing:
one decision per prompt, not token-level or mid-generation adaptation.

## Data flow

1. Read a question from JSONL.
2. DifficultyEstimator extracts transparent prompt signals and returns a
   LoopDecision containing the loop count, score, level, and reasons.
3. VLLMClient sends the prompt to the OpenAI-compatible chat-completions
   endpoint with vllm_xargs.num_loops.
4. The runner records the chosen budget, decision explanation, response,
   latency, token usage, and exact-match result when an expected answer exists.

## Controller policy

The initial policy is deterministic and deliberately simple. It uses lexical
reasoning cues, code markers, explicit constraints, multiple subtasks, and
prompt length as weak signals. Clearly short direct requests can receive one
loop; ordinary requests default to two; stronger signals map to three or four.

The score is an engineering heuristic, not a calibrated probability or a
claim to understand semantic difficulty. It is exposed in every result so
it can be audited and replaced later.

## Runtime compatibility

The adaptive runner currently targets the Dory2.0 vLLM extension documented by
NVIDIA. It passes vllm_xargs: { num_loops: K } on each request.

The llama.cpp Dory2.0 interface documented by NVIDIA configures
dory2.num_loops at server startup. It therefore remains usable with
run_loops.py for fixed-loop baselines, but it is not a per-request adaptive
backend in this milestone.

## Evaluation

Compare:
- fixed 1 loop,
- fixed 2 loops,
- fixed 4 loops,
- Level-1 adaptive routing.

Use the same model, dataset, prompt, output limit, temperature, and top-p
settings across runs. Keep raw CSV results. Exact-match accuracy is only a
first-pass metric; inspect response mismatches manually before drawing
conclusions. Report accuracy, average latency, output tokens, loop distribution,
and (when possible) cost per correct answer.

## Known limitations

- Heuristic routing can misclassify prompts.
- Prompt wording can influence the decision.
- No confidence-based retry or verifier is included.
- No learning or training is performed.
- Level 3 fine-grained allocation is intentionally out of scope.
