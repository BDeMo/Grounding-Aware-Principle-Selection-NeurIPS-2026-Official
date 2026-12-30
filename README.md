# Grounding-Aware Principles for Multi-Route Reasoning in Vision-Language Agents

**NeurIPS 2026** · [Project page](https://bdemo.github.io/Grounding-Aware-Principle-Selection-NeurIPS-2026-Official/) · [Camera-ready paper (PDF)](https://bdemo.github.io/Grounding-Aware-Principle-Selection-NeurIPS-2026-Official/GAP-Camera-Ready.pdf)

Mingjia Shi¹, Yinhan He¹, Yaochen Zhu¹, Cassie Dong², Jundong Li¹

¹ University of Virginia · ² Meta

[Launchers](#choose-a-launcher) · [Inference](#ask-a-question) · [Evaluation](EVALUATION.md) · [Citation](#citation) · [MIT license](LICENSE)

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

## Choose a launcher

| Deployment | Entry point | Default layout |
| --- | --- | --- |
| One GPU | [single_gpu.py](scripts/single_gpu.py) | GPU 0, port 8001 |
| Multiple GPUs on one host | [multi_gpu.py](scripts/multi_gpu.py) | GPUs 0 and 1, ports 8001 and 8002 |
| Multiple hosts | [multi_node.py](scripts/multi_node.py) | One or more GPUs per host, one client coordinating all hosts |

Run `serve` on Linux in an environment with vLLM. Each GPU loads a full copy of [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct). Use the same checkpoint on every GPU. Pass `--model /path/to/checkpoint` for local weights. Add `--dry-run` to any command to inspect the device mapping and endpoints before launch.

The default `joint` mode reproduces the paper's request structure. Four principles run concurrently, with two routes and a diversity rating in each response. GAP waits for the entire generation and ranks results in principle order.

For independent routes, add `--route-mode parallel` to `api` or `predict` on any launcher. With the default population, this sends eight route requests concurrently per generation. The same model then rates diversity in four concurrent text-only requests, one per principle. This experimental mode can change answers and increases the search cost from 10 to 26 requests per grounded question. See [how to compare latency](EVALUATION.md#optional-parallel-routes).

### One GPU

```bash
python scripts/single_gpu.py serve
```

### Multiple GPUs on one host

```bash
python scripts/multi_gpu.py serve --gpus 0,1,2,3
```

GPU indices refer to the devices visible to the process. For example, with `CUDA_VISIBLE_DEVICES=3,6`, use `--gpus 0,1`. The first selected device listens on `--base-port` (default 8001) and the rest use consecutive ports. Repeat the same options for the client. Keep ports 8010, 8020 and 8030 free for interactive inference.

### Multiple hosts

Run one command on each host, replacing the example IPs with the hosts' private addresses. Restrict the vLLM ports to trusted clients. The servers receive the original images and prompts.

```bash
# Host A
python scripts/multi_node.py serve --host 10.0.0.11 --gpus 0,1
# Host B
python scripts/multi_node.py serve --host 10.0.0.12 --gpus 0,1
```

Wait until every server has loaded the model before running a client. Check each address with `curl -fsS http://10.0.0.11:8001/v1/models`, substituting the host and port. On the client, list all reachable server roots in one variable.

```bash
URLS=http://10.0.0.11:8001,http://10.0.0.11:8002,http://10.0.0.12:8001,http://10.0.0.12:8002
```

You can also keep each host's servers on loopback using the single-host launchers and pass the addresses of SSH tunnels to `multi_node.py`.

## Ask a question

With the model servers ready, run each command in a separate terminal on the client with `.venv` active. Set `MODEL_ID` in the first terminal. The first service generates masks on CPU, the proxy labels crops on the first replica and the API runs the search.

```bash
DEVICE_ID=-1 python -m uvicorn run.sam_amg:app --host 127.0.0.1 --port 8010
python scripts/single_gpu.py proxy
python scripts/single_gpu.py api
```

For the four-GPU example, run `python scripts/multi_gpu.py proxy --gpus 0,1,2,3` and `python scripts/multi_gpu.py api --gpus 0,1,2,3` as the last two commands. For multiple hosts, set `URLS` in both terminals and run `python scripts/multi_node.py proxy --urls "$URLS"` and `python scripts/multi_node.py api --urls "$URLS"`. Check the configured replica count at `http://127.0.0.1:8030/health`.

Replace `scene.jpg` with an image on your machine.

```bash
curl -fsS http://127.0.0.1:8030/vqa \
  -F 'image=@scene.jpg' \
  -F 'question=Is there a bicycle in the image?' \
  -F 'return_traces=false'
```

Read `final_answer` in the JSON response. Set `return_traces=true` to inspect the candidates and selection in each generation. Joint traces list `principle_replicas` in population order. Parallel traces list `route_replicas[principle][route]` and `diversity_replicas[principle]`. All indices start at zero. If the grounding model detects no objects, GAP returns `uncertain`.

## Reproduce the evaluation

The [evaluation guide](EVALUATION.md) covers POPE, HallusionBench and the discriminative split of AMBER. Prepare masks and run one prediction process on the client. You can skip all three interactive services.

```bash
python -m pip install -r requirements-eval.txt
python prepare.py POPE
python masks.py --bench POPE

# Choose one command matching the deployment above.
python scripts/single_gpu.py predict --bench POPE --seed 42 --limit 2
python scripts/multi_gpu.py predict --gpus 0,1,2,3 --bench POPE --seed 42 --limit 2
python scripts/multi_node.py predict --urls "$URLS" --bench POPE --seed 42 --limit 2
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
