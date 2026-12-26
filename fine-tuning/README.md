# Banking message router: LoRA and QLoRA fine-tuning

A small open language model fine-tuned to read a customer's message and name one of 77 banking intents, such as `card_arrival` or `transfer_fee_charged`. It covers data preparation, training, evaluation, 4-bit quantization and an HTTP service.

This is a personal portfolio project, not work done for an employer.

## Results

All rows are scored on the same 3,080 held-out test messages.

| Run | Accuracy | 95% interval | Macro F1 | Weights | Messages/s |
|---|---|---|---|---|---|
| Untuned Flan-T5-base, short prompt | 4.0% | 3.3 to 4.7% | 0.035 | 495 MB | 66 |
| Untuned Flan-T5-base, all 77 intents listed in prompt | 9.0% | 8.0 to 10.1% | 0.079 | 495 MB | 7 |
| TF-IDF + logistic regression (classical reference) | 88.6% | 87.5 to 89.7% | 0.886 | n/a | about 100,000 |
| **LoRA** | **90.8%** | 89.8 to 91.8% | 0.908 | 522 MB | 55 |
| LoRA adapter on a 4-bit base | 90.6% | 89.6 to 91.6% | 0.907 | 282 MB | 18 |
| **QLoRA (trained and run in 4-bit)** | **91.2%** | 90.1 to 92.2% | 0.912 | 282 MB | 16 |

What this shows, and what it does not:

- Fine-tuning took this model from 9% to about 91%. The untuned score is low partly because the model is small and has 77 choices. No larger or hosted model was tested here.
- The gain over a simple classical classifier is about 2 to 3 points, at a far higher compute cost. For plain routing at high volume, that simpler model is a serious option.
- QLoRA and LoRA are level: the difference is +0.36 points, with a 95% interval of -0.23 to +0.97. Each is one training run, so variation between random seeds is not measured.
- 4-bit storage cuts the base weights from 495 MB to 255 MB (the table includes the adapter). On this CPU, 4-bit ran about three times slower and did not lower training memory.
- The untuned rows were forced to output a valid intent. Without that constraint the untuned model scored 2.2%.
- Many remaining mistakes are between near-identical intents, for example `why_verify_identity` predicted as `verify_my_identity` (9 of 40).

## How it was done

- **Model:** Flan-T5-base, 248M parameters, Apache-2.0. Rank-16 LoRA on all attention and feed-forward layers trains 6.8M parameters, 2.7% of the total including the adapter.
- **Data:** Banking77 by PolyAI (CC BY 4.0), real public English customer queries. 9,331 training, 616 validation and 3,080 test messages. 56 training rows that repeated a test message or another training row were removed.
- **Training:** 3 epochs, batch size 16, learning rate 1e-3, on 4 CPU cores with no GPU: 33 minutes for LoRA, 43 minutes for QLoRA (4-bit NF4 with double quantization).
- **Selection:** the epoch with the best validation accuracy is kept. The test set was not used to choose anything.
- **Output control:** decoding can only produce one of the 77 valid intents.
- **Recovery:** an interrupted training run continues from its last finished epoch.
- **Serving:** the merged LoRA model runs behind FastAPI. Over 300 one-at-a-time requests on the same CPU, median response was 137 ms and the 95th percentile 198 ms.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q      # 8 tests on a tiny model, no download
./run_all.sh             # retrains and rescores everything, about 2 hours on 4 CPU cores

python -m intent_lora.merge --adapter adapters/lora --out merged
MODEL_PATH=merged uvicorn intent_lora.serve:app
curl -X POST localhost:8000/route -H 'content-type: application/json' \
  -d '{"message": "My card still has not arrived"}'
```

The weights used here were converted from Google's original Flan-T5 release with `intent_lora/convert_flan.py`. The commands above use the Hugging Face copy of the model, which was not separately tested.

## GPU notebook: not run

`qlora_gpu_notebook.ipynb` applies the same code to the larger Flan-T5-large on a free Colab T4 GPU. **It has not been run**, so there are no GPU results to quote. The QLoRA result above is from the CPU run.

## Limits

English only, and only these 77 intents: an unrelated message still gets one of them. The service has no authentication and is a demo, not a production deployment.

## Credits

Banking77: Casanueva et al., 2020, *Efficient Intent Detection with Dual Sentence Encoders*. The CSV files in `data/` are unmodified copies from PolyAI's `task-specific-datasets` repository.
