# SUNDIAL poster demo

A local web page that renders a prompt with **untuned SD3.5 Medium** and **SUNDIAL** (SFT v2 step 600 + RL with the SSIS
reward, step 300: `sftrl_ssis_s300` in `sundial_eval`) side by side, with the same seed. The models run on a Modal
GPU (L40S). The page and the samples run on the laptop.

```
python -m sundial.demo.server                  # open http://localhost:8051
python -m sundial.demo.server --keep-warm      # poster session: GPU stays up until Ctrl-C (no cold starts, billed)
```

| File | What |
|---|---|
| `modal_demo.py` | GPU side. Loads both transformers once and uses the evaluation sampler (40 steps, guidance 4.5, 512 px). |
| `server.py` | Local server, standard library only. Serves the page, forwards prompts to Modal and saves results in `runs/demo/history/`. |
| `static/index.html` | The page. |
| `build_samples.py` | The 8 sample prompts and their test-set images, read from `sundial_eval.zip` into `runs/demo/`. No GPU needed. |

## Set-up (already done on the `andrew` Modal account)

```
MODAL_PROFILE=andrew modal volume put sundial-train runs/sftrl_ssis/step300/adapter_model.safetensors /demo/sftrl_ssis_step300/adapter_model.safetensors
MODAL_PROFILE=andrew modal volume put sundial-train runs/sftrl_ssis/step300/adapter_config.json /demo/sftrl_ssis_step300/adapter_config.json
SUNDIAL_HF_SECRET=huggingface-aryaman MODAL_PROFILE=andrew modal deploy sundial/demo/modal_demo.py
python -m sundial.demo.build_samples
```

- **SD3.5 Medium and the SFT LoRA:** already on that account's volumes (`sundial-hf-cache`, `sundial-train:/sft_v2_step600/lora`).
- **The RL LoRA:** from `sundial_eval.zip` (`models/sftrl_ssis_step300`). It is an RL LoRA on top of SFT: SFT is merged first, then this one.

## Timing and cost

- **Cold start:** about 35 s (loading weights).
- **One comparison:** about 6 s (two images, about 3 s each).
- **Billing:** only while a container is up. It shuts down after 10 idle minutes (`SCALEDOWN`), so a burst of use costs about $0.33 plus about 6 s per comparison. With `--keep-warm` it stays up until the server stops, which costs roughly $2 an hour on an L40S.
- **Repeats are free:** asking again for the same prompt and seed reuses the saved result.

## Notes

- **The samples are picked to show the effect.** They are test prompts where SUNDIAL is correct by SSIS on both seeds and the untuned model is not; they are not a random draw. The page's numbers are the test-set rates over all 1,536 directed images.
- **Live images are close to the scored ones but not identical.** For a test prompt with seed 1000 or 1001 they match the evaluation images closely. Pixels differ slightly because of the GPU type, the batch size and the merged LoRA.
