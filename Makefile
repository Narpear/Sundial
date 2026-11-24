# Sundial. `make help` lists the steps in order. Each target runs one command (shown below), so
# you can also copy the command if `make` is not available.

PY ?= python
SET ?= base200
LABELER ?=
PORT ?= 8765

.PHONY: eval-ssis eval-test960 help env-data env-train env-verifier check-env test prompts images sets pack unpack \
        practice label status preview finalize adjudicate demo demo-label clean-demo \
        ssis-demo ssis verifier-eval verifier-overlays

help:
	@echo "Steps, in order (README.md explains each one):"
	@echo "  1  make env-data            create your environment (env-train on the GPU machine)"
	@echo "  2  make test                check the code works on your machine"
	@echo "  3  make prompts             build the prompt set (already in git; only if prompts change)"
	@echo "  4  make images              GPU machine: generate the 212 images to label"
	@echo "  5  make sets && make pack   GPU machine: build the label sets and zip the images"
	@echo "  6  make unpack              everyone: unpack the zips from the drive"
	@echo "  7  make practice LABELER=you   together: the 12-image practice round"
	@echo "  8  make label LABELER=you      alone: label the 210 images"
	@echo "  9  make status / make finalize / make adjudicate / make finalize"
	@echo "  10 make ssis-demo / make ssis / make verifier-eval   SSIS on Modal, then score it vs our labels"
	@echo "  11 make eval-ssis / make eval-test960   score image sets (base vs LGTM) with the direction reward"
	@echo "Try the labelling page without a GPU: make demo && make demo-label LABELER=you"

# ---- 1. environments
env-data:
	conda env create -f envs/data.yml

env-train:
	conda env create -f envs/train.yml

env-verifier:
	conda env create -f envs/verifier.yml

check-env:
	$(PY) scripts/check_env.py

# ---- 2. tests: about 10 seconds, needs only pytest
test:
	$(PY) -m pytest -q

# ---- 3. prompt set -> data/prompts/
prompts:
	$(PY) scripts/build_prompts.py

# ---- 4. images to label (sundial-train env, NVIDIA GPU) -> runs/label_images/
images:
	$(PY) scripts/generate_label_images.py

# ---- 5. label sets -> data/labelsets/base200, data/labelsets/practice; then zip the images
sets:
	$(PY) scripts/build_label_set.py --set base200
	$(PY) scripts/build_label_set.py --set practice --purpose practice --repeats 0

pack:
	$(PY) -m zipfile -c data/base200_images.zip data/labelsets/base200/images
	$(PY) -m zipfile -c data/practice_images.zip data/labelsets/practice/images
	@echo "Upload data/base200_images.zip and data/practice_images.zip to the shared drive."

# ---- 6. everyone: put both zips in data/, then
unpack:
	$(PY) -m zipfile -e data/base200_images.zip data/labelsets/base200/
	$(PY) -m zipfile -e data/practice_images.zip data/labelsets/practice/

# ---- 7-8. labelling (every click is saved; Ctrl+C to stop; run again to continue)
practice:
	$(PY) scripts/label.py --set practice --labeler $(LABELER) --port $(PORT)

label:
	$(PY) scripts/label.py --set $(SET) --labeler $(LABELER) --port $(PORT)

# ---- 9. results -> data/final/base200/
status:
	$(PY) scripts/label_status.py --set $(SET)

preview:
	$(PY) scripts/finalize_labels.py --set $(SET) --allow-incomplete

finalize:
	$(PY) scripts/finalize_labels.py --set $(SET)

adjudicate:
	$(PY) scripts/label.py --set $(SET) --adjudicate --port $(PORT)

# ---- 10. the SSIS verifier vs our labels (SSIS runs on Modal: pip install modal && modal token new)
ssis-demo:
	modal run sundial/verifier/modal_app.py --step demo

ssis:
	modal run sundial/verifier/modal_app.py --step detect --set $(SET)

verifier-eval:
	$(PY) scripts/evaluate_verifier.py --set $(SET)

verifier-overlays:
	$(PY) scripts/verifier_overlays.py --images data/labelsets/$(SET)/images --run runs/verifier/$(SET) \
	    --report data/verifier/$(SET)/report.json --sheet runs/verifier/$(SET)/sheet.jpg

# ---- 11. compare image sets with the direction reward (SSIS on Modal, then plain Python + matplotlib)
#      images: unzip data/sd35_<set>_test960_images.zip into runs/eval_images/test960/sd35_<set>/
#      ({images/, manifest.jsonl}); see data/eval/test960/README.md
T960 := runs/eval_images/test960
P960 := data/eval/test960/pairs
EVAL_SETS ?= sd35_base sd35_lgtm adithya-sd3.5-m
eval-ssis:
	for m in $(EVAL_SETS); do modal run sundial/verifier/modal_app.py --step folder \
	    --images $(T960)/$$m --out $(P960)/$$m.jsonl; done

eval-test960:
	$(PY) scripts/eval_rdir.py --methods sd35_base=$(T960)/sd35_base sd35_lgtm=$(T960)/sd35_lgtm \
	    adithya-sd3.5-m=$(T960)/adithya-sd3.5-m \
	    --labels "sd35_base=SD3.5-M" "sd35_lgtm=SD3.5-M + LGTM" "adithya-sd3.5-m=adithya-sd3.5-m" --pairs $(P960) \
	    --title "the 960 test prompts (SD3.5-M, base vs LGTM)" --out data/eval/test960/sd35

# ---- demo: the whole labelling flow on drawn images, no GPU (ignored by git)
demo:
	$(PY) scripts/generate_label_images.py --demo
	$(PY) scripts/build_label_set.py --run runs/demo_label_images --set demo --force

demo-label:
	$(PY) scripts/label.py --set demo --labeler $(LABELER) --port $(PORT)

clean-demo:
	rm -rf runs/demo_label_images data/labelsets/demo data/labels/demo data/final/demo
