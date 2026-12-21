# Does single-pose fine-tuning improve ControlNet pose accuracy?

Signal Processing Mini Project · Stable Diffusion 1.5 · OpenPose ControlNet 1.1 · Lean Adjoint Matching

We fine-tuned five independent models on one skeleton each. On 100 unseen poses, the average reduction in joint error was **−0.037 px** (paired 95% CI **[−0.181, +0.110]**). The data do not show a clear average improvement. Positive gains indicate lower error.

## Reproduce the results on a CPU

From the repository root, use Python 3.11 or newer. The quick check runs offline with the standard library.

```bash
git clone https://github.com/W0N9058/Diffusion-Mini-Project.git
cd Diffusion-Mini-Project
python3 reproduce.py
```

If you downloaded the ZIP, extract it and run the last command inside the extracted directory. Expect **5801 matched pairs**, **−0.036823 px** and **PASS | runs/analysis**. The script checks the 105 skeletons, reclassifies recorded reliability tests, computes 17-joint distances from HRNet coordinates, checks training logs and compares paired results with archived references.

For the full statistics, use Python 3.11 with the pinned NumPy and SciPy versions.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python repro/src/check_inputs.py
python repro/src/test_metrics.py
python reproduce.py --full
```

The full run checks the transfer results against [reference.json](repro/records/reference.json) and writes these files to `runs/analysis/`.

| File | Contents |
|---|---|
| `summary.json` | Baseline counts, training windows, same-pose and unseen-pose gains, reward ablation |
| `paired_training.json` | Checkpoint comparisons, confidence intervals and common-seed contrasts |
| `results.json` | Transfer metrics, bootstrap intervals, stability transitions, Spearman correlations and pose bias |
| `by_pose.json`, `paired.json` | Pose-level summaries and matched observations |

## Results

Each column compares the pretrained model with the corresponding 500-update model at λ = 5. The training-pose column evaluates the model's own input. The last three columns use E001–E100.

| Model | Own pose pairs | Own gain (px) | Unseen poses with pairs | Unseen pairs | Unseen gain (px) |
|---|---:|---:|---:|---:|---:|
| T01 | 6 | +0.321 | 97 | 1,149 | −0.081 |
| T02 | 15 | +0.534 | 95 | 1,176 | +0.202 |
| T03 | 18 | −0.278 | 93 | 1,149 | −0.089 |
| T04 | 15 | −0.237 | 97 | 1,151 | −0.108 |
| T05 | 17 | −0.048 | 96 | 1,176 | −0.109 |

Across 71 stable training-pose pairs, mean error changed from **9.870 to 9.863 px**. At 100 updates, gains on seeds stable across baseline and all three reward strengths (λ = 5, 25, 50) were +0.645, +0.121, −0.095 px for T02 and −0.470, −0.171, −0.210 px for T03. Increasing reward strength had no consistent benefit across these two poses.

### Study design

- **Inputs.** The [selection manifest](repro/inputs/selection.json) fixes the final 105 poses from a pool of 3,102 eligible COCO poses. T05 was replaced before generation for pose diversity. The original T03 had no stable baseline estimates and was replaced before training. Training and test images are disjoint. Aspect-preserving resizing and padding retain the person's placement and scale.
- **Training.** Only the 12 down-block and one mid-block ControlNet output convolutions are trainable. The reward is −λ times the mean Euclidean joint error in pixels divided by 512. Training uses 30 Euler–Maruyama steps, four sampled regression times per accepted trajectory and AdamW at 1e−5. Filtering conditions the update distribution on successful estimation and can introduce selection bias.
- **Evaluation.** PNDM, 30 steps, CFG 7.5, control scale 1.0, 512 × 512, prompt “a realistic photograph of one person”, seeds 0–19. A stable image passes the safety filter, contains one person at confidence ≥0.8 and passes cross-model, flip and box-jitter checks at ≤5% each. The gate does not use target error. Of 2,100 baseline attempts, 1,366 passed.
- **Pairing.** Accuracy requires stable estimates for both models at the same input and seed. Failed estimates contribute to stability statistics only. Pixel error averages the 17 Euclidean joint errors. NME divides this mean by the square root of the target box area. PCK uses 5% of that length. See [metrics.py](repro/src/metrics.py) for position, scale and aligned shape errors.
- **Inference.** For transfer we average gains over paired seeds within pose, then equally over eligible poses per model, then equally over models. We resample evaluation poses jointly across models 10,000 times. Secondary analyses include sample weighting, at least five pairs per pose, exploratory distance correlations, and movement toward the learned pose compared with the other four poses. Training-pose intervals resample paired seeds.

### What is included

[Inputs](repro/inputs/) include the rendered controls, target coordinates, generation plan and training settings. The CPU path starts from [recorded observations](repro/records/). The compressed JSON Lines files contain 3,685 training attempts (2,900 accepted updates) and 12,660 evaluation records. The latter comprise 2,100 baseline, 400 same-pose, 160 additional reward ablation and 10,000 transfer samples. Shared baselines and λ = 5 checkpoints are counted once. Raw photographs, generated images, model weights and optimizer snapshots are excluded from the distribution.

## Optional GPU reproduction

To regenerate images and retrain, use Linux, Bash, curl, Python 3.11 and a CUDA 12.8-compatible NVIDIA driver. The experiments ran on an RTX 4080 SUPER (16 GB). Allow several hours and at least 20 GB free for models and outputs in addition to the Python environment. Review upstream model and data terms before downloading.

```bash
python3.11 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install -r requirements-gpu.txt
bash gpu.sh test
bash gpu.sh fetch
bash gpu.sh smoke
```

`fetch` verifies files against the [URL and digest manifest](repro/inputs/weights.json). The default cache is `runs/models/`. Set `POSE_MODELS` to an existing compatible cache to reuse it. The smoke test generates E001 seeds 0–4 in `runs/smoke/base/E001/`.

```bash
# Short training and evaluation example. Arguments are pose, lambda, update limit.
bash gpu.sh train T02 5 1
bash gpu.sh train T02 5 50
bash gpu.sh self T02 5 --step 50 --first-batch
bash gpu.sh monitor T02 5 0 50

# Full run, including all five main models and four ablations
bash gpu.sh all
```

The full run resumes saved training state, reuses verified samples and calls `python reproduce.py --fresh --full`. Checkpoints and attempts are under `runs/training/`, images and estimates under `runs/samples/`, and new statistics under `runs/new-analysis/`. Use a separate checkout for a different configuration. The archived records stay unchanged.

**Validation scope.** The CPU analysis reproduces the archived statistics. GPU spot checks with cached weights matched the original pixels on five baseline and five T01 transfer samples. The first T02 update and resume were tested. The λ = 5 first-step loss was approximately 0.00556 versus 0.00546 in the log. GPU training can vary numerically, and the complete training sweep was not repeated for packaging.

## Sources

- [Adjoint Matching](https://arxiv.org/abs/2409.08861v5) and [ControlNet 1.1](https://github.com/lllyasviel/ControlNet-v1-1-nightly)
- Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014. [COCO annotations](https://cocodataset.org/#termsofuse) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), filtered, projected to the 512-pixel canvas and converted to OpenPose controls.
- [HRNet](https://github.com/HRNet/HRNet-Human-Pose-Estimation), [MMPose](https://github.com/open-mmlab/mmpose) and [Torchvision](https://github.com/pytorch/vision). External resources retain their upstream terms.
