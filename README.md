# Grounding-Aware Principles for Multi-Route Reasoning in Vision-Language Agents

**NeurIPS 2026** · [Inference](#ask-a-question) · [Evaluation](EVALUATION.md) · [Citation](#citation) · [MIT license](LICENSE)

Mingjia Shi¹, Yinhan He¹, Yaochen Zhu¹, Cassie Dong², Jundong Li¹

¹ University of Virginia · ² Meta

**GAP** searches for short reasoning principles at inference time. A frozen grounding model supplies an object count and image dimensions for initialization. Each principle guides multiple reasoning paths over the original image. GAP ranks principles by the validity of their object references, agreement across principles, diversity within a principle and answer uncertainty. It retains the strongest principles and generates new candidates from them.

The final answer comes from the highest-ranked principle in the last generation. Validating an object ID checks that the reference exists. It does not establish that every claim about the object is true.

## Setup

Use Python 3.11 or 3.12. The commands below assume a Bash shell, a local SAM 2.1 checkpoint and a GPU with enough memory for Qwen3-VL-8B-Instruct. Install a PyTorch and torchvision pair compatible with your hardware. Run the commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export MODEL_ID="$PWD/checkpoints/sam2.1-hiera-large"
```

Place [SAM 2.1 Hiera Large](https://huggingface.co/facebook/sam2.1-hiera-large) and its processor files in that directory, or point `MODEL_ID` to your own local copy. The benchmark mask generator works offline.

Start [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) in a separate environment with a compatible vLLM installation. You can substitute a local checkpoint path for the first argument. Keep the served model name unchanged.

```bash
vllm serve Qwen/Qwen3-VL-8B-Instruct \
  --served-model-name Qwen3-VL-8B-Instruct \
  --host 127.0.0.1 --port 8001 --max-model-len 32768 \
  --max-num-seqs 48 --gpu-memory-utilization 0.74 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --enforce-eager --enable-prefix-caching
```

## Ask a question

Run each command in its own terminal with `.venv` active. The first service generates masks on CPU, the second labels object crops and the third runs the search. If you use a custom checkpoint path, set `MODEL_ID` in the first terminal.

```bash
DEVICE_ID=-1 python -m uvicorn run.sam_amg:app --host 127.0.0.1 --port 8010
python -m uvicorn run.proxy_qwen_sam:app --host 127.0.0.1 --port 8020
python -m uvicorn run.gap:app --host 127.0.0.1 --port 8030
```

Replace `scene.jpg` with an image on your machine.

```bash
curl -fsS http://127.0.0.1:8030/vqa \
  -F 'image=@scene.jpg' \
  -F 'question=Is there a bicycle in the image?' \
  -F 'return_traces=false'
```

Read `final_answer` in the JSON response. Set `return_traces=true` to inspect the candidates and selection in each generation. If the grounding model detects no objects, GAP returns `uncertain`.

## Reproduce the evaluation

The [evaluation guide](EVALUATION.md) covers POPE, HallusionBench and the discriminative split of AMBER. The batch runner uses the vLLM server on port 8001 and precomputes masks locally. You can skip all three interactive services.

```bash
python -m pip install -r requirements-eval.txt
python prepare.py POPE
python masks.py --bench POPE
python predict.py --bench POPE --seed 42 --limit 2
```

Remove `--limit 2` to run the full benchmark. The direct Instruct baseline and GAP use the same image and question. The two methods have different generation costs. The batch runner records request seeds, token caps and observed token counts for search and direct inference.

| Component | Default |
| --- | --- |
| Grounding | Up to 3 masks by area, 16-pixel crop padding |
| Search | 2 generations with 4 principles each, retaining 2 and proposing 2 between generations |
| Reasoning | 2 routes in one model response per principle, sharing a 2,000-token cap |
| Selection | Equal weights for three rewards and one uncertainty penalty, without a final summarizer |

[Search implementation](run/gap.py) · [Prompt templates](run/template.py) · [Batch inference](predict.py) · [Scoring](score_main.py)

Run the offline tests without checkpoints or a model server.

```bash
python -B -m unittest discover -s tests -v
```

## Citation

```bibtex
@inproceedings{shi2026gap,
  title     = {Grounding-Aware Principles for Multi-Route Reasoning in Vision-Language Agents},
  author    = {Shi, Mingjia and He, Yinhan and Zhu, Yaochen and Dong, Cassie and Li, Jundong},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## License

The code is available under the [MIT License](LICENSE). The original copyright notice and the prompt file retain the earlier project name SAP. Model weights, datasets and third-party packages are distributed separately under their respective licenses.
