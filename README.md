# Adaptive loop controller for Dory 2.0

Question: can choosing the loop count per question beat fixed loop counts on
accuracy per second?

**Status:** baseline script only. No adaptive controller and no results yet.

## Run
Start a Dory 2.0 server as described on NVIDIA's model card, then:

    # vLLM
    python run_loops.py --backend vllm --loops 1 2 4
    # llama.cpp: restart the server for each loop count
    python run_loops.py --backend llamacpp --loops 1

`correct` is an exact string match, so check mismatches by hand.

## Credits
Model: NVIDIA Nemotron Labs Dory 2.0 (OpenMDW-1.1). Weights are not included here.
Built with AI assistance.
