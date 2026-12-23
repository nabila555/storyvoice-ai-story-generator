# NLP workflow

```mermaid
sequenceDiagram
    actor User
    participant Page as Create Story page
    participant STT as Whisper
    participant Sent as RoBERTa
    participant Gen as Qwen2.5
    participant DB as SQLite

    User->>Page: Record or upload audio
    Page->>STT: 16 kHz mono waveform
    STT-->>Page: Transcription
    User->>Page: Correct text, choose settings
    Page->>Sent: Idea
    Sent-->>Page: Label, confidence, scores
    Page->>Gen: Idea and genre
    Gen-->>Page: Plan, checked against the idea
    Page->>Gen: Prompt (idea, plan, tone, genre, length, style)
    Gen-->>Page: Story, piece by piece
    Page->>Gen: Start of the story
    Gen-->>Page: Title
    Page->>DB: Save story
    DB-->>User: Story in the library
```

## How the three tasks connect

Each task produces the input of the next one. Speech recognition turns sound into the **idea**.
Sentiment analysis turns the idea into a **tone**. Text generation receives both, plus the user's
choices, as one **prompt**. Because the hand-over between steps is plain text, the user can
inspect and correct it, and each model can be replaced on its own.

Errors also travel along this chain. If Whisper mishears a word, both later steps work with the
wrong word. That is why the transcription can be edited.

## 1. Audio transcription

Code: `src/services/audio_service.py`, `src/models/speech_to_text.py`

1. **Validate.** The extension and size are checked first. The real test is decoding, because a
   text file can be named `idea.wav`.
2. **Decode, mix, resample.** SoundFile reads the samples (PyAV for M4A). Channels are averaged to mono, and the
   signal is resampled to the 16,000 samples per second that Whisper was trained on.
3. **Reject silence.** Whisper tends to invent sentences for silent audio, so recordings below a
   loudness threshold are refused.
4. **Extract features.** The pipeline converts the waveform to a log-Mel spectrogram, a picture of
   which frequencies are loud at which moment.
5. **Encode and decode.** Whisper's encoder reads the spectrogram, and its decoder writes the text
   token by token.
6. **Long audio.** Whisper sees 30 seconds at a time. For longer recordings, predicted timestamps
   show where the next window should start.

## 2. Sentiment classification

Code: `src/models/sentiment_analysis.py`

1. The tokenizer splits the text into subword tokens and truncates it to 512.
2. RoBERTa computes a representation of the text in which every token is informed by all others.
3. A classification layer turns it into three numbers, called logits.
4. Softmax converts the logits into probabilities that add up to 1. The largest is the label, and
   its probability is the confidence.

A confidence of 0.9 means that the model strongly prefers one label. It does not mean that the
label is right in 90% of cases, and it says nothing certain about the writer's feelings.

## 3. Text generation

Code: `src/models/text_generation.py`

1. **Plan.** The model first writes six short lines: hero, setting, problem, reason, choice and
   ending. The request includes one worked example, because small models copy an example more
   reliably than they follow rules. Planning uses a low temperature.
2. **Check the plan.** The code counts how many key words of the idea appear in the plan. Below 60%,
   it asks again, up to three times, and keeps the best plan. This is a simple word comparison. It
   notices a missing letter or clock, but not a logical mistake.
3. **Build the story prompt.** `build_story_prompt` combines the genre, tone, style and length with
   rules for the beginning, middle and ending. The idea and plan come last, where small models pay
   the most attention.
4. **Apply the chat template.** Instruction-tuned models expect special markers around system and
   user messages. The tokenizer knows the right format for its model.
5. **Check the context window.** Prompt and output share one limit. The output budget shrinks if
   needed, and an idea that leaves no room is refused with an explanation.
6. **Sample tokens.** The model predicts probabilities for the next token, one is drawn, and the
   process repeats:
   - *Temperature* is the creativity slider. Low values favor likely tokens.
   - *Top-p 0.92* ignores the unlikely tail of the distribution.
   - *Repetition penalty 1.05* discourages loops.
   - *Min-p 0.05* skips tokens that are far less likely than the best one.
   - *Minimum length* keeps the model from stopping before the selected length is reached.
7. **Clean up.** Section headings and a copied idea are removed. If the token limit was reached, the text is cut after
   the last complete sentence.
8. **Name the story.** A last, short request shows the model the opening and the ending, and asks for a
   title based on an important object, place or moment.
