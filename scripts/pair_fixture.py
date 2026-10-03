#!/usr/bin/env python3
"""Write the pair encodings `tokenizer::tests::budgets` compares `TextTokenizer::encode_pairs` against."""

import json
import sys
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_reference  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

FIXTURES = Path(__file__).resolve().parent.parent / "candding" / "tests" / "fixtures"
OUT = FIXTURES / "pair_truncation.json"
# From the smallest budget a pair accepts to one past the largest that 3/4 of it and the specials fill (12, 16).
BUDGETS = {
    "tiny_tokenizer.json": [4, 5, 11, 12, 13, 20],
    "tiny_tokenizer_double_separator.json": [5, 8, 15, 16, 17, 20],
}


def words(n: int) -> str:
    return " ".join(["a", "b", "c", "d"][i % 4] for i in range(n))


PAIRS = [
    ("", ""),
    (words(24), ""),
    (words(24), "hello world"),
    ("hello world", words(24)),
    (words(24), words(24)),
    ("the cats sat", "on the mat"),
]


def main() -> None:
    cases = []
    for name, budgets in BUDGETS.items():
        backend = Tokenizer.from_file(str(FIXTURES / name))
        for max_length in budgets:
            for policy, encode_pair in gen_reference.PAIR_ENCODERS.items():
                for query, document in PAIRS:
                    encoding = encode_pair(backend, max_length, query, document)
                    cases.append(
                        {
                            "tokenizer": name,
                            "policy": policy,
                            "max_length": max_length,
                            "query": query,
                            "document": document,
                            "ids": encoding.ids,
                            "type_ids": encoding.type_ids,
                            "attention_mask": encoding.attention_mask,
                        }
                    )
    header = {"generated_by": "scripts/pair_fixture.py", "tokenizers": metadata.version("tokenizers")}
    lines = ",\n".join(json.dumps(case) for case in cases)
    OUT.write_text(json.dumps(header)[:-1] + ', "cases": [\n' + lines + "\n]}\n")
    print(f"wrote {OUT} with {len(cases)} cases")


if __name__ == "__main__":
    main()
