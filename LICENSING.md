# License scope

The [MIT license](contributionbench/LICENSE) covers the new toolkit source in `contributionbench/*.py`, its calculator, decision explorer, Idea Lab and Prompt Lab HTML and JavaScript source, the HTML and JavaScript it generates, its packaging configuration, the GitHub Action and its Python entry point, the toolkit tests and example Python programs, and the accompanying toolkit documentation in the root and `docs/`.

The grant excludes the research archive under `research/`, data files (including saved measurements and demonstration fixtures), model weights and third-party libraries. Each retains its own applicable terms. Model weights are never distributed here.

## Reusing the toolkit

The wheel includes the files in `contributionbench/fixtures/`. The standalone HTML pages embed demonstration records. Packaging those records with the toolkit does not extend the code license to them. No separate redistribution license for these records is granted here.

To reuse the Python analysis code with your own data, keep the MIT notice and supply your own inputs to the library functions. If redistributing the code alone, omit the bundled fixtures and prebuilt demo pages. The example commands and offline labs depend on those records. Replace them with appropriately licensed examples before shipping those features.

Toolkit-generated reports contain values and labels supplied by the user. This license does not change rights in that material.
