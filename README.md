# Job titles from skill narratives

A working prototype for challenge option B. People write short narratives about their experience in a set of skill areas. The system rates each narrative as novice, competent, expert or master, then assigns a job title for every discipline that applies.

The design, and how it answers each of the nine discussion points, is in [docs/design.md](docs/design.md). This page covers what was built, how to run it, and what it measured.

**All data here is synthetic.** The numbers show that the pipeline works and let the models be compared with each other. They do not estimate accuracy on real narratives.

## How it works

```
narratives -> [1: ML classifier] -> skill profile -> [2: title rules] -> review gate -> titles
```

1. **A classifier rates each narrative.** It outputs calibrated probabilities over the four levels, a separate estimate of whether the narrative has enough evidence to rate at all, and the sentences the rating rests on.
2. **Rules assign titles.** A YAML file ([config/ladders.yaml](config/ladders.yaml)) defines which skills each discipline needs and what each title requires. This stage uses no model.
3. **A review gate decides what a person must check.** It re-runs the rules with each plausible alternative rating. If the title would change, the decision goes to review.

## Run it

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; use bin/activate elsewhere
pip install -e ".[dev]"

python -m titling.data.synthetic                     # write data/{train,val,test}.jsonl
python -m titling.train --model tfidf --no-mlflow    # train the baseline, a few seconds
pytest                                               # 67 tests, a few seconds, no GPU needed

uvicorn titling.api:app                              # serves artifacts/champion
# then open http://127.0.0.1:8000/ for the demo page, or call the API directly:
curl -X POST localhost:8000/assess -H "Content-Type: application/json" -d @examples/request.json
```

## Demo page

![The demo page showing a title sent to review](docs/demo.png)

The service hosts a single page at `/`. The left side is one text box per skill area; the right side shows the result of the last assessment:

- **Titles.** One card per discipline that applies, with the ladder, the rung reached, the rule that matched, what blocks the next title, and whether a person should check it and why.
- **Skill ratings.** For each narrative, the level, the probability of each level, and the narrative with its supporting sentences highlighted.

Five built-in examples each show one behaviour: two disciplines at once, mixed evidence that goes to review, claims without evidence, a missing core skill, and flattery that does not move the ratings. `/?example=2` opens the page with the second one loaded. The interactive API reference is at `/docs`.

The rest needs the training extras. For a GPU, install PyTorch from its own index first.

```bash
pip install -e ".[train,dev]"
python -m titling.train --model encoder --head coral          # fine-tune, about 3 minutes on one GPU
python -m titling.optimize --model artifacts/models/<run>     # ONNX export, INT8, benchmark
python -m titling.train --model ensemble --members artifacts/models/<run>-onnx-int8 artifacts/models/<tfidf run>
python -m titling.compare                                     # every model, one table
mlflow ui --backend-store-uri sqlite:///mlflow.db             # experiments and registry
```

## What a response looks like

For [examples/request.json](examples/request.json), a person who wrote about engineering and product skills, the service returns one decision per discipline:

| Discipline | Title | Rule | Next title | Blocked by |
|---|---|---|---|---|
| Engineering | Staff Engineer | ENG-4 | Principal Engineer | system design needs master (rated expert); leadership needs expert (rated competent); communication needs expert (rated competent) |
| Product management | Product Manager | PM-2 | Senior Product Manager | product strategy needs expert (rated competent) |

The same person's data analysis narrative was "I am an expert in data analysis." It is returned as `insufficient_evidence`, not as expert and not as novice: a claim about one's level is not evidence of it. Each rated skill comes with the quoted sentence that supports it.

## Results

Test set: 300 people, 1,528 narratives, 361 title decisions. A third of the evidence sentences in it use phrasing that never appears in training.

**Skill ratings**

| Model | QWK | Accuracy | Errors of 2+ levels | Calibration error before / after | Unrateable F1 |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.966 | 93.1% | 0.2% | 0.110 / 0.010 | 0.967 |
| DistilRoBERTa, softmax head | 0.968 | 92.9% | 0.0% | 0.051 / 0.016 | 0.997 |
| DistilRoBERTa, ordinal (CORAL) head | 0.973 | 94.0% | 0.0% | 0.080 / 0.006 | 1.000 |
| The same, INT8 on ONNX Runtime | 0.971 | 93.5% | 0.0% | 0.078 / 0.009 | 1.000 |
| **INT8 encoder + TF-IDF, averaged (serving)** | **0.977** | **94.8%** | **0.0%** | 0.028 / 0.010 | **1.000** |

QWK is quadratic weighted kappa, which penalises a miss by two levels four times as much as a miss by one. Calibration error is ECE; "after" is after temperature scaling.

**Titles**

| Model | Title accuracy before review | Assigned without review | Accuracy of those | Title errors caught by review |
|---|---|---|---|---|
| TF-IDF + logistic regression | 94.2% | 70.4% | 98.4% | 81% |
| DistilRoBERTa, softmax head | 95.3% | 73.1% | 96.2% | 41% |
| DistilRoBERTa, ordinal head | 95.8% | 72.3% | 96.6% | 40% |
| The same, INT8 | 96.1% | 72.6% | 96.9% | 43% |
| **INT8 encoder + TF-IDF, averaged (serving)** | **97.2%** | **70.9%** | **99.2%** | **80%** |

84 of the 361 decisions (23%) have a core skill that is missing or unrateable, so the correct outcome is "no title, needs review" whatever the model. That puts a ceiling of 77% on the share that can be assigned without review.

With 361 decisions, a one-point difference in title accuracy is three or four people. The gap between the single encoders and the ensemble in errors caught is large enough to act on; the smaller differences are not.

## What the tests and the gate caught

Four things went wrong during the build. Each was caught by a check that was already in place, which is the argument for building the checks first.

**1. The encoder is accurate, and confidently wrong when it is wrong.** The fine-tuned encoders beat the baseline on every skill-level metric and passed every bar of the promotion gate. But the review gate caught only 40% of their title errors, against 81% for the baseline. 39% of the encoder's wrong ratings had confidence above 0.9; for the baseline it was 17%. The encoder is well calibrated on average (ECE 0.006) and still does not know which individual cases are hard, mostly narratives that mix evidence from two levels. Low average calibration error is not the same as useful uncertainty.

The fix was to average the encoder with the baseline, which costs microseconds. Where they disagree, probability spreads over two levels, and that is what the review gate looks for. Errors caught went from 40% to 80%, and accuracy of automatic titles from 96.6% to 99.2%. "Share of title errors caught by review" is now a bar in the promotion gate. The two models use equal weights; the weight was not tuned.

**2. The first ordinal model collapsed, and the gate refused it.** The first CORAL run reached QWK 0.81 with 44% accuracy. Its three thresholds were learning at the head's rate of 1e-3, and Adam moves a parameter by roughly its learning rate per step, so in a few hundred steps they could not move far enough apart. The model could effectively only predict the two extreme levels. The gate failed it on four checks and the previous champion stayed in place. The fix was to initialise the thresholds from class frequencies and give them their own learning rate. The failed run is still in MLflow as version 3.

**3. The baseline penalises padding.** A behaviour test wraps a narrative in flattering, empty sentences and checks the rating does not move. For the TF-IDF baseline, 3.3% of ratings dropped by more than half a level, and master-level narratives lost the most: the extra words dilute the weight of the real evidence. The encoder and the ensemble pass this test. It is recorded as a known failure for the baseline ([tests/test_model_behaviour.py](tests/test_model_behaviour.py)).

**4. The calibrator was fitted on the wrong data.** Validation data was first generated like training data, without the held-out phrasing. Temperature scaling then made calibration on the test set worse (0.014 to 0.026), because it had learned how reliable the model is on text it has memorised. Validation now matches the test distribution, and calibration error drops from 0.110 to 0.010.

## Serving cost

One request of 40 narratives, on the development machine (RTX 5080; ONNX Runtime on CPU with default threading):

| Variant | Size | Median | 95th percentile | QWK |
|---|---|---|---|---|
| PyTorch FP32, CPU | 329 MB | 361 ms | 460 ms | 0.973 |
| ONNX FP32, CPU | 326 MB | 344 ms | 461 ms | 0.973 |
| ONNX INT8, CPU | 82 MB | 177 ms | 247 ms | 0.971 |
| PyTorch mixed precision, GPU | 329 MB | 8.5 ms | 10 ms | 0.973 |

Quantization made the model 4x smaller and 2x faster on CPU for 0.002 QWK. The quantized model needs no GPU and no PyTorch at serving time.

**Load test** (Locust, one API process, the serving ensemble on CPU, evidence extraction on):

| Load | Assessments/s | Median | 95th percentile | Failures |
|---|---|---|---|---|
| 1 user | 2.6 | 70 ms | 120 ms | 0 |
| 20 users | 11.7 | 1,300 ms | 1,700 ms | 0 |

Latency is for a typical request of about five narratives. One process saturates at about 12 assessments a second. Under 20 users, nearly all the latency is time spent queueing for the model, which runs one request at a time. That is the measurement that justifies the next two steps in the design: more replicas behind a load balancer, and batching across requests in an inference server.

## What is in the repository

| Path | What it holds |
|---|---|
| [config/](config/) | Skill taxonomy with rubrics, and the title ladders |
| [src/titling/schemas.py](src/titling/schemas.py) | The contracts between the stages |
| [src/titling/title_engine.py](src/titling/title_engine.py) | Stage 2: eligibility, ladder evaluation, config lint |
| [src/titling/sensitivity.py](src/titling/sensitivity.py) | The review gate |
| [src/titling/classifiers/](src/titling/classifiers/) | TF-IDF, fine-tuned encoder, ONNX runtime, ensemble, LLM |
| [src/titling/calibration.py](src/titling/calibration.py), [evidence.py](src/titling/evidence.py) | Temperature scaling; evidence spans by occlusion |
| [src/titling/train.py](src/titling/train.py), [tracking.py](src/titling/tracking.py) | Training, the promotion gate, MLflow tracking and registry |
| [src/titling/evaluate.py](src/titling/evaluate.py), [compare.py](src/titling/compare.py) | Skill-level and title-level evaluation |
| [src/titling/optimize.py](src/titling/optimize.py) | ONNX export, quantization, benchmark |
| [src/titling/api.py](src/titling/api.py), [static/demo.html](src/titling/static/demo.html) | HTTP service, audit log, Prometheus metrics; the demo page |
| [src/titling/exemplars.py](src/titling/exemplars.py) | Exemplar retrieval, standing in for a vector database |
| [src/titling/data/](src/titling/data/) | Synthetic data generator |
| [tests/](tests/) | 67 tests: rules, properties, data, model behaviour, service |
| [loadtest/](loadtest/), [Dockerfile](Dockerfile) | Locust scenario; serving image |

## Not done

- **Real data.** Everything above is measured on generated text. Real narratives will be harder, and the ranking of the models may change.
- **The LLM classifier has not been run against the live API.** It is tested with a stand-in client. To run it: `pip install anthropic`, sign in with `ant auth login` or set `ANTHROPIC_API_KEY`, then `python scripts/eval_llm.py --people 40 --few-shot`. It calls a paid API.
- **The Dockerfile has not been built.** Docker was not available on the development machine.
- **10 skill areas, not 40**, across three disciplines.
- **The review gate tests one rating at a time.** Two ratings that are each safe alone but decisive together are not caught.
- **Review thresholds are defaults, not tuned.** They should be set per model from the accuracy-against-coverage curve that evaluation already produces, to hit a target accuracy for automatic titles.
- **No reviewer interface, no label store, no drift alerts, no deployment.** These are described in the design document.

The next experiment I would run: flag a rating for review when removing a single sentence changes it. The occlusion pass that finds evidence already computes this, and it targets the mixed-evidence cases the gate still misses.
