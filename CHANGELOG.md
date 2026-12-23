# Changelog

This file follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [1.2.0] - 2026-12-23

### Added

- Stories are planned before they are written. A plan that ignores the user's idea is replaced.
- A minimum length, so that a story cannot stop before the selected length is reached.

### Changed

- New story prompt with clear rules for the hero, setting, conflict, choice and ending.
- Titles are based on the opening and the ending instead of the opening alone.
- The default creativity is 0.6 instead of 0.8, which gives more coherent stories.

## [1.1.0] - 2026-12-23

### Added

- M4A uploads, the format used by many phones and by Windows Sound Recorder.

### Changed

- Recording and uploading are shown side by side on the Create Story page.

## [1.0.0] - 2026-12-23

### Added

- Speech-to-text with Whisper for recorded and uploaded audio (WAV, MP3, FLAC, OGG).
- Three-class sentiment analysis with confidence, explanation and chart.
- Story generation with eight genres, three lengths, writing styles, a creativity setting,
  automatic titles and live text output.
- Story library with search, genre filter, reading view, TXT download, copy and delete.
- Optional session isolation for public deployments.
- Unit and page tests that run without downloading models, plus a GitHub Actions workflow.
