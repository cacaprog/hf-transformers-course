Fine tunning a pretrained model

https://huggingface.co/learn/llm-course/en/chapter3/1

By the end of this chapter, you’ll be able to fine-tune models on your own datasets using both high-level APIs and custom training loops, applying the latest best practices in the field.

---


[!idea]continuar de:  Understanding Learning Curves
https://huggingface.co/learn/llm-course/en/chapter3/5



# Chapter 3

**In a training loop, what is the correct order of operations?**

Forward pass → Backward pass → Optimizer step → Scheduler step → Zero gradients
    This is the proper order: compute loss, compute gradients, update parameters, update learning rate, then clear gradients.


**What is the main difference between Adam and AdamW optimizers?**

AdamW includes decoupled weight decay regularization
    AdamW separates weight decay from the gradient-based parameter updates, leading to better regularization.


**What does the 🤗 Accelerate library primarily help with?**
Enabling distributed training across multiple GPUs/TPUs with minimal code changes.
    Accelerate handles distributed training complexity, allowing your code to run on single or multiple devices seamlessly.


**Why do we move batches to the device in a training loop?**
Because the model and data must be on the same device (CPU/GPU) for computation.
    PyTorch requires tensors to be on the same device for operations to work.


**What does model.eval() do before evaluation?**
It changes the behavior of layers like dropout and batch normalization for inference
    eval() mode disables dropout and uses running statistics for batch norm instead of computing them from the current batch.


**What is the purpose of torch.no_grad() during evaluation?**
To save memory and speed up computation by disabling gradient tracking.
    Since we don't need gradients for evaluation, disabling them saves memory and computation.


**What changes when you use 🤗 Accelerate in your training loop?**
You wrap key objects with accelerator.prepare() and use accelerator.backward() instead of loss.backward().
    These are the main changes - prepare your objects and use accelerator.backward() for proper distributed training.


#### 💡 Key Takeaways:

- Manual training loops give you complete control but require understanding of the proper sequence: forward → backward → optimizer step → scheduler step → zero gradients
- AdamW with weight decay is the recommended optimizer for transformer models
- Always use model.eval() and torch.no_grad() during evaluation for correct behavior and efficiency
- 🤗 Accelerate makes distributed training accessible with minimal code changes
- Device management (moving tensors to GPU/CPU) is crucial for PyTorch operations
- Modern techniques like mixed precision, gradient accumulation, and gradient clipping can significantly improve training efficiency

---

# Learning curves in practice (section 3.5)

Course page: https://huggingface.co/learn/llm-course/en/chapter3/5
Notebook: [section7.ipynb](section7.ipynb)

## What the experiment does

We fine-tune `answerdotai/ModernBERT-base` to recognise the programming language of a code file (about 150 classes). We train it three times, changing only the data size or the learning rate, to see how each choice shapes the curves.

| Run | Training rows | Learning rate | Optimizer steps | Purpose |
|---|---|---|---|---|
| `overfitting` | 100 | 5e-5 | 35 | Too little data: the model memorises |
| `underfitting` | 100 | 1e-7 | 35 | Steps too small: the model barely changes |
| `just-right` | 10,000 | 5e-5 | 3,125 | Enough data and a sensible learning rate |

All runs use 5 epochs, batch size 16 and the same 1,000 evaluation rows.

**Counting steps:** steps per epoch = rows / batch size, rounded up. So 100 / 16 → 7 steps, × 5 epochs = 35. And 10,000 / 16 = 625 steps, × 5 = 3,125.

## Core concepts

**Training loss** is the error on the data the model learns from. **Evaluation loss** is the error on data it never trains on. The first tells you whether the model is learning, the second whether that learning generalises.

**Loss and F1 measure different things.** Loss also depends on how confident the model is; F1 only looks at the final predicted class. Loss can therefore change while F1 stays the same, and eval loss can rise while F1 holds steady if the model gets more confident about its mistakes.

**Know your starting point.** A classifier guessing evenly over N classes has a loss of about ln(N). For 150 classes, ln(150) ≈ 5.0. A loss stuck near 5 means the model has learned almost nothing.

**The gap** between training and evaluation loss is the main sign of overfitting. A small gap is normal.

## How to read the curves

| Pattern | Diagnosis | What to try |
|---|---|---|
| Both losses fall, then flatten close together | Healthy | Stop when eval stops improving |
| Training loss keeps falling, eval loss flattens or rises | Overfitting | More data, fewer epochs, early stopping, weight decay, dropout |
| Both losses stay high and flat | Underfitting | Higher learning rate, more steps, larger model |
| Both losses are still falling at the end | Stopped too early | Train longer |
| Loss jumps wildly or becomes NaN | Unstable | Lower learning rate, warmup, larger batch, gradient clipping |

Some step-to-step noise is normal, because each training loss point comes from only a few batches. Look at the trend.

## What we saw

Results of the full runs. Training loss is the average of the values logged during each epoch, which is less noisy than the single last value.

**Overfitting (100 rows)**

| Epoch | Training loss | Eval loss | Eval F1 |
|---|---|---|---|
| 1 | 4.34 | 3.18 | 0.18 |
| 2 | 2.62 | 2.63 | 0.36 |
| 3 | 1.61 | 2.37 | 0.44 |
| 4 | 0.71 | 2.14 | 0.48 |
| 5 | 0.33 | 2.04 | 0.50 |

Training loss drops far below eval loss, which slows down around 2. The gap at the end is about 1.7. Eval loss was still falling slowly, so the model was still learning something useful, but 100 rows can't teach it to generalise well across about 150 classes.

**Underfitting (100 rows, learning rate 1e-7)**

| Epoch | Training loss | Eval loss | Eval F1 |
|---|---|---|---|
| 1 | 5.28 | 5.24 | 0.008 |
| 5 | 5.27 | 5.22 | 0.007 |

Nothing moves. The loss is at random-guess level (ln(150) ≈ 5.0) because the updates are too small to change the weights.

**Just right (10,000 rows)**

| Epoch | Training loss | Eval loss | Eval F1 |
|---|---|---|---|
| 1 | 0.711 | 0.369 | 0.895 |
| 2 | 0.238 | 0.306 | 0.915 |
| 3 | 0.112 | **0.297** | 0.921 |
| 4 | 0.047 | 0.325 | **0.929** |
| 5 | 0.010 | 0.364 | 0.927 |

By far the best model, but **it starts overfitting after epoch 3**: training loss heads to zero while eval loss turns back up. This is the classic U-shaped eval curve.

Questions answered from the curves:
- [x] **How large is the gap, compared with the overfitting run?** About 0.35 at epoch 5, against 1.7. Smaller, but it grows every epoch from epoch 2 on.
- [x] **At which epoch does eval loss stop improving?** Epoch 3 (0.297).
- [x] **Do the best eval loss and the best F1 fall on the same epoch?** No. Loss is best at epoch 3, F1 at epoch 4. After epoch 3 the model gets about as many answers right, but is more confident when it is wrong, and loss punishes that.

**Which checkpoint is best?** `load_best_model_at_end` restored epoch 4 (`checkpoint-2500`), because we chose F1 as the metric. The F1 difference between epochs 3, 4 and 5 is under 0.01, or only a few of the 1,000 eval rows, so it may be noise. Epoch 3 is an equally good choice, and the better one if you need trustworthy confidence scores.

**Lessons**
- More data made the biggest difference: with the same learning rate and epochs, F1 went from 0.50 to 0.93. Part of that comes from the extra steps (3,125 against 35).
- Three epochs were enough. The last two cost about 40% of the training time for almost no gain.
- Final numbers alone would have hidden the turning point. Look at the whole curve.

## What we fixed in the notebook, and why

| Problem | Fix | Lesson |
|---|---|---|
| `ImportError: HfFolder` | It was removed in `huggingface_hub` 1.0; the replacement is `get_token()`. We no longer need either, since Hub upload is off | Tutorials age. Compare your library version with the one the tutorial used |
| Labels were strings (`"Python"`) | Map them to integers with `label2id`, and keep `id2label` to read predictions | Models work with class ids, not names |
| Some rows had no text or label | Filter them out before tokenizing | Inspect the data before training |
| `model` and `limited_dataset` were deleted, then reused | Reload the model in each section and keep the small dataset | Run notebooks top to bottom from a fresh kernel to catch this |
| Runs could share weights, folders and charts | Fresh model, own `output_dir`, own `run_name`, and `wandb.finish()` between runs | Experiments are only comparable when they are isolated |
| Logging every 100 steps, but only 35 steps in the run | `logging_steps=5` | Set the logging interval from the total number of steps |
| F1 was given every true label as the class list | Remove `labels=labels` | A wrong metric is worse than a crash, because nothing warns you |
| 128k rows of long files | 10,000 rows, at most 512 tokens each | Get a small experiment working before scaling up |

## Training settings explained

- **`learning_rate=5e-5`**: the size of each update. About 1e-5 to 5e-5 is a common starting range for fine-tuning BERT-style models.
- **`per_device_train_batch_size=16`**: rows processed together. More is faster but needs more GPU memory.
- **`gradient_accumulation_steps`**: adds up gradients over several small batches before updating. Effective batch size = batch size × accumulation steps (on one GPU). The original 1 × 16 and our 16 × 1 are both 16; ours is faster because the GPU works in parallel.
- **`bf16=True`**: mixed precision. Uses less memory and is usually faster on GPUs that support it.
- **`eval_strategy="epoch"`** and **`save_strategy="epoch"`**: evaluate and save once per epoch.
- **`load_best_model_at_end=True`** with **`metric_for_best_model="f1"`**: when training ends, restore the checkpoint with the best F1, which may not be the last one. The save and eval schedules must match.
- **`save_total_limit=2`**: keep few checkpoints. Each run here takes about 3.4 GB.
- **`push_to_hub=False`**: keep everything local while experimenting.

## Best practices

**Before training**
1. Look at the data: missing values, label types, class balance, text lengths.
2. Test the whole pipeline on a tiny sample first.
3. Try to overfit a small batch on purpose. If the model can't, suspect a bug in the data, labels or training code.

**During training**
1. Always plot training and evaluation loss together.
2. Change one thing at a time, and start each run from fresh pretrained weights.
3. Fix the random seed and give runs meaningful names.
4. Stop a run that is clearly failing.

**When evaluating**
1. Choose a metric that suits the problem. Our classes are very unbalanced (Java has about 20,000 rows, some languages only a few). Weighted F1 mostly reflects the common classes; macro F1 counts every class equally, so it exposes weak rare ones.
2. Use three splits in real projects: **train** to learn, **validation** to choose settings and checkpoints, **test** once at the end. This notebook picks the best checkpoint on the test split, so its final score is slightly optimistic. That's fine for learning, not for reporting results.

**Possible improvements to this notebook**
- **Dynamic padding:** we pad every row to 512 tokens, which is simple but wasteful. `DataCollatorWithPadding` pads each batch only to its longest row.
- **Early stopping:** `EarlyStoppingCallback(early_stopping_patience=2)` ends training after two evaluations without improvement.

## Quick review

**Training loss is falling but eval loss is rising. What is happening?**
Overfitting: the model is memorising the training data instead of learning patterns that generalise.

**Both losses are flat at about ln(number of classes). What does that mean?**
The model is guessing. Check the learning rate first, then the labels and data.

**Why reload the model before each experiment?**
Otherwise the new run continues from weights the previous run already trained, and the comparison is meaningless.

**Why can the last checkpoint be worse than an earlier one?**
The model may start overfitting before training ends. `load_best_model_at_end` protects against this.
