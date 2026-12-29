# Review of release confirmation against pytest

On [dd22479](https://github.com/neuron-sim/neuron-sim/commit/dd224790c1f549fcbf049b937d925f5352c1cc52), a passing case can confirm a different parameter that never ran. I would fix that first because the report gives the release reviewer no indication that evidence is missing.

The examples below use a temporary test tree and real pytest JUnit output. They demonstrate what the tools accept. I did not establish that any published release used these inputs.

## 1. An exact parameter selection can inherit another case's result

The probe defines two parameter IDs, `a` and `a][b`, and runs only the second. JUnit contains `test_pick[a][b]`. Asking for `test_pick[a]` returns **passed**. The expected status is **not run**.

[`matches`](../tools/release_run/confirm.py#L385-L387) applies the [documented prefix rule](../tools/release_run/confirm/README.md#L46-L48) even after the selector has specified a parameter. The second opening bracket here belongs to the parameter text. It does not introduce a child case.

Require equality once the selector contains a parameter. Keep prefix matching for files, classes and unparameterized function selectors. Update the rule in the README and test all three selectors against the same XML. The bare function and the exact second case should still pass.

## 2. A leading dot changes tier validation and report lookup

For the same chip test, a CPU item using `tests/chip/test_probe.py::test_chip` gets one validation problem. Adding `./` gives zero. For a CPU case that actually ran, adding `./` changes **passed** to **not run**.

[`resolve`](../tools/release_run/nodeids.py#L852-L870) checks a Path but returns the original spelling. [Tier validation](../tools/release_run/confirm.py#L260-L267) compares a literal prefix and [status lookup](../tools/release_run/confirm.py#L414-L426) uses the literal file key.

Either reject noncanonical file paths during validation or normalize the file portion consistently before both comparisons. Preserve the parameter text verbatim. Cover both `./tests/` and `tests//` in the regression test.

## 3. A single argument in a tuple produces the wrong case ID

For `@pytest.mark.parametrize(("x",), [(7,)])`, pytest runs `test_row[7]`. The resolver rejects that ID and accepts `test_row[x0]`, which pytest did not collect.

[`_parametrize`](../tools/release_run/nodeids.py#L432-L439) reduces the string and tuple forms to the same argument list. [`_element_id`](../tools/release_run/nodeids.py#L492-L504) then treats the entire tuple as a single value. Preserve whether the decorator used a scalar argument name. Unpack the row for the sequence form, or mark it unchecked until the distinction is supported. Test the string form `"x"` alongside `("x",)` because the tuple value should keep its fallback ID in the former.

## Reproduction

Run this Python block from the repository root with pytest installed. I used Python 3.13.12 and pytest 9.0.2 on Windows. The two generated tests pass. The printed lines show how release confirmation interprets their results.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

from tools.release_run import confirm, junit, nodeids

def item(node):
    return dict(id="probe", area="api", check="Check the selected case.",
                tier="cpu", nodes=[node])

def problems(node):
    return confirm.check_entries(root, [confirm.Entry("probe.json", 1, item(node))]).problems

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    path = "tests/test_probe.py"
    chip = "tests/chip/test_probe.py"
    (root / "tests/chip").mkdir(parents=True)
    (root / chip).write_text("def test_chip(): pass\n", encoding="utf-8")
    (root / path).write_text("""
import pytest

@pytest.mark.parametrize("x", [1, 2], ids=["a", "a][b"])
def test_pick(x): pass

@pytest.mark.parametrize(("x",), [(7,)])
def test_row(x): pass
""", encoding="utf-8")
    base = path + "::test_pick"
    selected = base + "[a][b]"
    row = path + "::test_row[7]"
    subprocess.run([sys.executable, "-m", "pytest", "-q", selected, row,
                    "--junitxml=cpu.xml"], cwd=root, check=True)
    cases = junit.read(root / "cpu.xml", root=root)
    print("ran", [c.nodeid for c in cases])
    for node in [base + "[a]", selected, "./" + selected]:
        assert not problems(node)
        print(node, confirm.statuses([item(node)], cases)[0]["status"])
    print("chip problems", [len(problems(p + "::test_chip")) for p in [chip, "./" + chip]])
    for node in [row, path + "::test_row[x0]"]:
        print(node, nodeids.resolve(root, node).ok)
```

Observed output after pytest finishes

```text
ran ['tests/test_probe.py::test_pick[a][b]', 'tests/test_probe.py::test_row[7]']
tests/test_probe.py::test_pick[a] passed
tests/test_probe.py::test_pick[a][b] passed
./tests/test_probe.py::test_pick[a][b] not run
chip problems [1, 0]
tests/test_probe.py::test_row[7] False
tests/test_probe.py::test_row[x0] True
```
