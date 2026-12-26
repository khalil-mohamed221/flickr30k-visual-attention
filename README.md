# Image captioning with visual attention

**What happens if a hard-attention model rewards the wrong image region?** This repository documents a team reimplementation of *Show, Attend and Tell* on Flickr30k and provides a small, runnable demonstration of a training bug I corrected.

[Run the demo](#run-the-demo) · [Gradient checks](test_attention.py) · [Research and attribution](#research-and-attribution)

## Run the demo

From this directory, use Python 3.9 or newer. The example uses three synthetic regions. It requires no GPU, model weights, network connection or dataset.

```bash
python attention_demo.py
python -m unittest -v
```

Suppose the model assigns probabilities of 60%, 25% and 15% to three image regions. A fixed draw of 0.70 selects the second region. The first region has the highest probability, but the second one actually influenced this step.

For a positive advantage, the update should increase the probability of the sampled action. In [the example](attention_demo.py), the correct update increases the second region’s probability. Using the most likely region instead decreases it. The tests check the gradient against a numerical derivative and verify the direction of the update.

This standalone teaching example isolates one decision. It does not load a trained captioning model or regenerate the original evaluation.

## Original team experiment

I trained four captioning variants with PyTorch, using a frozen VGG16 image encoder, 29,000 Flickr30k training images and 15 epochs per model. The three recurrent variants used an LSTM. We also compared a Transformer decoder.

```mermaid
flowchart TD
    A["Flickr30k image"] --> B["Frozen VGG16 features"]
    B --> C["LSTM baseline"]
    B --> D["Soft attention"]
    B --> E["Sampled hard attention"]
    B --> F["Transformer decoder"]
    C --> G["Generated caption"]
    D --> G
    E --> G
    F --> G
```

| Variant | What it tests |
|---|---|
| LSTM baseline | How far can an image representation condition a recurrent decoder? |
| Soft attention | Can a weighted average of regions help the decoder focus on relevant features? |
| Hard attention | Can a sampled region guide each step using REINFORCE? |
| Transformer | How does an alternative decoder behave with the same image encoder? |

## Why I withheld the original BLEU comparison

All four saved runs completed 15 epochs. Checking the evaluation code uncovered three problems that affect how to read the results.

1. **Caption IDs entered the text.** The CSV reader kept everything after the first comma. For an indexed row like `a.jpg,2,two dogs run`, the text started with `2,two`. Generated captions learned that pattern too. [The new parser](captions.py) handles indexed CSV, quoted commas, pipe-separated records and token files. It rejects ambiguous numeric prefixes instead of silently deleting genuine numbers.
2. **The vocabulary used the full corpus.** The original split shuffled image IDs with seed 42. It had the same sizes as a commonly used split, with no verified match to its IDs. The new preparation separates images before counting words and records all 769 unused IDs.
3. **Decoding differed.** Baseline and hard attention used greedy decoding, soft attention used beam width three, and the Transformer ran both on 500 images. The Transformer alone moved by 2.12 BLEU-4 points between those settings. That makes decoder choice a confounder.

The hard-attention run used a batch-level reward, with a moving baseline and an entropy bonus. At inference it used the expected feature vector. The controlled rerun protocol calls for rebuilding the training vocabulary, retraining, restoring the best validation checkpoint and evaluating all 1,000 test images with the same greedy settings. New training results are pending.

## Check caption preparation

Run `python -m unittest -v` for ten offline checks. With your own authorized copy of the [Flickr30k mirror](https://www.kaggle.com/datasets/eeshawn/flickr30k), run `python captions.py /path/to/captions.txt`. Inspect the header and first rows if the parser flags a schema mismatch. Use `--schema indexed` only after confirming a separate integer field. These tools contain no dataset, model weights or adapted training notebooks.

## Research and attribution

- Kelvin Xu et al., [Show, Attend and Tell: Neural Image Caption Generation with Visual Attention](https://proceedings.mlr.press/v37/xuc15.html), ICML 2015. The basis for the soft and hard attention experiments.
- Oriol Vinyals et al., [Show and Tell: A Neural Image Caption Generator](https://openaccess.thecvf.com/content_cvpr_2015/papers/Vinyals_Show_and_Tell_2015_CVPR_paper.pdf), CVPR 2015. The baseline follows this approach.
- Ashish Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017. Background for the separate Transformer comparison.
- The course project extended existing code. Starting points included Leena Exclusive’s Kaggle notebook *Deep Learning Project* and a collaborator’s hard-attention implementation. My work included training, comparing decoders and correcting which region contributed to the policy-gradient update. The demo, preparation utility and tests here were prepared with AI assistance to illustrate that issue.
