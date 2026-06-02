# Question set format

`questions.yaml` is the single source of truth for what the benchmark runs.
Every entry must use this schema:

| field            | type | required | meaning                                                                 |
| ---------------- | ---- | -------- | ----------------------------------------------------------------------- |
| `id`             | str  | yes      | Stable identifier (e.g. `q-001`). Never renumbered or reused.           |
| `is_sample`      | bool | yes      | `true` for placeholder rows. Must be `false` in the published set.      |
| `question`       | str  | yes      | Verbatim prompt body. Whitespace-normalised by the loader.              |
| `jurisdiction`   | str  | yes      | One of `Cth`, `NSW`, `Vic`, `Qld`, `WA`, `SA`, `Tas`, `ACT`, `NT`.      |
| `practice_area`  | str  | yes      | Free-text label (e.g. `Constitutional`, `Criminal`).                    |
| `difficulty`     | str  | yes      | `easy`, `medium`, or `hard`.                                            |
| `correct_answer` | str  | yes      | Locked human-written reference answer. Used by the grader as an anchor. |
| `primary_sources`| list | yes      | Authorities the answer derives from. See below.                         |
| `notes`          | str  | no       | Grader caveats (e.g. acceptable alternative citations).                 |

Each entry in `primary_sources`:

| field      | type | required | meaning                                              |
| ---------- | ---- | -------- | ---------------------------------------------------- |
| `type`     | str  | yes      | `case` or `legislation`.                             |
| `citation` | str  | yes      | Canonical short form (parser-normalisable).          |
| `pinpoint` | str  | no       | Paragraph, page, or judge reference.                 |

## Authoring rules (for the published set)

1. **Write from primary sources.** Do not draft answers from secondary
   summaries, textbooks, or LLM output. The benchmark is only as honest
   as the answer key.
2. **Lock answers before any run.** Once a question is included in a
   run, its `correct_answer` is frozen. If a real-world legal change
   invalidates the question, retire the `id` and add a new one rather
   than editing in place.
3. **Cite at least one primary source.** A question whose answer cannot
   be tied to a specific authority should not be in the set.
4. **Keep `is_sample: false` for all real questions.** The runner
   refuses to run a mixed set unless `--allow-samples` is passed.

## Replacing the sample set

```
mv data/questions.yaml data/questions.sample.yaml   # archive the samples
$EDITOR data/questions.yaml                         # write the real set
```
