# Contributing to ClarityFrame

Start with the [setup guide](README.md). You can contribute without model weights by testing geometry, scene cuts, alignment or checkpoint handling with synthetic inputs.

1. Check existing issues and the [roadmap](ROADMAP.md). For a bug, include the command, expected and actual behavior, OS, device, Python and FFmpeg versions. Remove personal paths.
2. Fork the repository and create a focused branch from main.
3. Add a regression test for the behavior you change. Run both checks below from the repository root. Include new V15 Python modules in files.txt.
4. Open a pull request against main. Explain the change, list passed and skipped tests and note any hardware limitations. For visual changes, include baseline settings, frame ranges, runtime and any regressions.

```sh
python -m unittest -v
ruff check $(cat files.txt)
git diff --cached --check
```

Review staged files before committing. Keep credentials, personal data, media, checkpoints, logs and datasets out of Git. The ignore list is restrictive by design. Add explicit entries for new documentation. Use synthetic fixtures or share reproducible instructions for footage you have rights to use.

Submit only code you have permission to contribute under the [MIT license](LICENSE).
