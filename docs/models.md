# Models

All models are pretrained and used without further training. The licenses were read from the model
pages on Hugging Face on 2026-12-23. Check them again before commercial use, because they can change.

| Task | Default model | Parameters | Weights in memory | License |
|---|---|---|---|---|
| Speech to text | [openai/whisper-base](https://huggingface.co/openai/whisper-base) | 73 M | about 0.3 GB | Apache-2.0 |
| Sentiment | [cardiffnlp/twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) | 125 M | about 0.5 GB | CC BY 4.0 |
| Story and title | [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | 1.5 B | about 3.1 GB | Apache-2.0 |

Memory is calculated from the parameter count: 4 bytes each for the first two models and 2 bytes
(bfloat16) for the story model. PyTorch and the inputs need additional memory.

**License notes.** StoryVoice's own code is MIT licensed. Model weights are downloaded by the user
and are not part of this repository, so their licenses do not change the project's license. CC BY 4.0
requires attribution: the sentiment model was created by Cardiff NLP (see
[TweetNLP](https://arxiv.org/abs/2206.14774) and [TimeLMs](https://arxiv.org/abs/2202.03829)).

## Why these models

### whisper-base

**What it does:** Whisper is an encoder-decoder transformer that converts audio into text with
punctuation. It was trained on many languages.

**Why:** It is the smallest Whisper size that is reliably useful for clear English speech, and it
runs faster than real time on an ordinary CPU. `whisper-tiny` needs less memory but makes more
mistakes. `whisper-small` is more accurate, but about three times as large.

**Limitations:** It struggles with noise, strong accents and unusual names, and it can invent text
when there is little speech.

### twitter-roberta-base-sentiment-latest

**What it does:** This RoBERTa classifier assigns probabilities to negative, neutral and positive.

**Why:** It has a real *neutral* class. The popular DistilBERT SST-2 model only knows positive and
negative, so it would force a tone onto plain descriptions, which story ideas often are.

**Limitations:** It is English only and was trained on tweets. Story ideas are a different kind of
text. Irony and mixed emotions are difficult for it.

### Qwen2.5-1.5B-Instruct

**What it does:** This decoder-only language model follows written instructions and generates text
token by token.

**Why:** It follows multi-part instructions much better than classic generators such as GPT-2, which
only continue text. It is openly licensed, has a 32,768-token context window, and is small enough
for a computer with 8 GB of free memory. In a side-by-side test for this project, the 0.5B version
was faster but mixed up its characters more often.

**Limitations:** It can lose track of details, use clichés, miss the target length and reproduce
bias from its training data. English works best in this app.

## Measured speed

These are single measurements, not a benchmark. They come from a Windows 11 PC with an
AMD processor (16 threads), 15 GB of memory and no supported GPU, using Python 3.12, PyTorch 2.16.0,
Transformers 5.27.1 and Streamlit 1.69.0. Models were already downloaded.

| Step | Result |
|---|---|
| Transcribe 8 seconds of synthetic speech | 3.3 s, including warm-up |
| Sentiment of one sentence | 0.1 s after warm-up |
| Qwen2.5-1.5B story, bfloat16 | 4.5 tokens/s |
| Qwen2.5-1.5B story, float32 | 3.1 tokens/s |
| Qwen2.5-0.5B story, bfloat16 | 10.8 tokens/s |

The GPU code path has not been tested, because no supported GPU was available.

## Hardware

| Setup | Memory | Speech model | Story model |
|---|---|---|---|
| Small | 4 GB | `openai/whisper-tiny` | `Qwen/Qwen2.5-0.5B-Instruct` |
| Default | 8 GB or more | `openai/whisper-base` | `Qwen/Qwen2.5-1.5B-Instruct` |
| NVIDIA GPU | 6 GB or more of GPU memory | `openai/whisper-small` | `Qwen/Qwen2.5-1.5B-Instruct` |

These are estimates based on model size.

## Use other models

Set the IDs in `.env` and restart the app. No code changes are needed:

```ini
STORYVOICE_SPEECH_MODEL=openai/whisper-small
STORYVOICE_STORY_MODEL=HuggingFaceTB/SmolLM2-1.7B-Instruct
```

- **Speech:** any Whisper checkpoint. English-only checkpoints (ending in `.en`) are not supported,
  because the app passes a language setting that they reject.
- **Sentiment:** a text classification model with the labels negative, neutral and positive, or
  `LABEL_0` to `LABEL_2` in that order.
- **Story:** an instruction-tuned causal language model with a chat template.

Check the license of every alternative. For example, `Qwen/Qwen2.5-3B-Instruct` uses a research
license that does not allow commercial use, unlike the 1.5B version.
