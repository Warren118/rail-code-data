# RAIL

**Rational- and Human-Anchored Inspection of Cognitive Bias in LLM Multi-Agent Systems**  
AAAI 2027 · [Project page and interactive demo](https://warren118.github.io/rail-project/)

RAIL studies how cognitive biases emerge and change as LLM agents interact. It
profiles agent behavior across rounds against rational and empirical human
references, then uses controlled interventions to estimate how much
representation, inference, and action contribute to the observed bias. The
paper evaluates RAIL on controlled probes and applications in social simulation
(MiroFish), trading (TradingAgents), and software development (ChatDev).

## Quick start

With Python 3.10 or later, run these commands from the repository root.

```bash
python -m pip install -r environment/requirements.txt
python tests/smoke_test.py
```

The smoke test runs on the included data without model API credentials. It
checks data schemas, selected reported values, and the application comparison
table. For additional offline analyses, see the scripts for
[anchor sensitivity](scripts/reproduce_anchor_sensitivity.py),
[multiple comparisons and split-repeat reliability](scripts/reproduce_multiplicity_and_split.py),
and [human agreement](src/human_validation/analyze_ratings.py).

## Repository contents

| Directory | Contents |
| --- | --- |
| [src/](src/) | Controlled probes, attribution, application analysis, and human-rating analysis |
| [data/](data/) | Sanitized trial records, structured application outcomes, and anonymized human ratings |
| [configs/](configs/) and [prompts/](prompts/) | Experiment settings and prompt templates |
| [scripts/](scripts/), [tests/](tests/), and [expected_results/](expected_results/) | Reproduction scripts, checks, and reference results |

The released application records support verification and selected
recomputations. Rerunning the original model generations and complete
application workflows requires external models and dependencies. See
[THIRD_PARTY.md](THIRD_PARTY.md) for those dependencies and
[example.env](environment/example.env) for the provider settings.

## License

Author-written code is [MIT-licensed](LICENSE_CODE). Author-generated structured
data are released under [CC BY 4.0](LICENSE_DATA), subject to the applicable
[third-party terms](THIRD_PARTY.md).
