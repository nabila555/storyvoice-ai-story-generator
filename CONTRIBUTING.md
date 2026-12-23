# Contributing to StoryVoice

Bug reports, ideas and pull requests are welcome.

## Set up

Follow the installation steps in the [README](README.md#installation), then install the
development tools:

```bash
pip install -r requirements-dev.txt
```

## Make a change

1. Fork the repository and create a branch, for example `feature/export-pdf`.
2. Make a focused change. Add or update tests for new behavior.
3. Run the same checks as the CI workflow:

   ```bash
   ruff check .
   ruff format --check .
   pytest
   ```

4. Open a pull request that explains what changed and why.

## Guidelines

- Keep the layers separate: only `app.py`, `views/` and `src/ui/` may import Streamlit.
- Raise a subclass of `StoryVoiceError` for expected problems. Its message is shown to users.
- Put tunable values in `config.py`.
- Tests must not download models or use the network. Use the fakes in `tests/conftest.py`.
- Escape user and model text before placing it in custom HTML.
- When you propose another model, include its license and memory needs in `docs/models.md`.

Never commit recordings, databases, model weights, `.env` files or tokens.

## Report a bug

Include your operating system, Python version, model IDs, the steps to reproduce the problem and
the log output. Remove personal text from logs before you share them.
