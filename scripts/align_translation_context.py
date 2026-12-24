#!/usr/bin/env python3
"""Contextually align Quran.com English word glosses to fluent translations."""

import argparse
import json
import re
import sys
import unicodedata

import simalign
import torch
from simalign import SentenceAligner


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*")
FUNCTION_WORDS = {
    "a", "am", "an", "the", "all", "any", "and", "are", "as", "at", "be", "been",
    "being", "by", "did", "do", "does", "for", "from", "had", "has", "have", "in",
    "into", "is", "nor", "of", "on", "or", "so", "that", "to", "upon", "was", "were", "with",
    "about", "above", "after", "against", "before", "below", "beneath", "between", "beyond",
    "during", "through", "throughout", "under", "until", "within", "without",
}
PRONOUNS = {
    "i", "me", "my", "mine", "he", "him", "his", "she", "her", "hers", "it", "its",
    "they", "them", "their", "theirs", "we", "us", "our", "ours", "you", "your", "yours",
}


def lexemes(text):
    normalized = unicodedata.normalize("NFKD", text or "")
    normalized = "".join(character for character in normalized if unicodedata.category(character) != "Mn")
    return [match.group(0).lower() for match in TOKEN_PATTERN.finditer(normalized)]


def alignment_gloss(text):
    """Remove Quran.com grammar helpers before semantic word ownership."""
    return re.sub(r"\[[^\]]*\]|\([^)]*\)", "", text or "")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--layer", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Translation alignment requires CUDA, but torch.cuda.is_available() is false")
    request = json.load(sys.stdin)
    aligner = SentenceAligner(
        model=args.model,
        token_type="bpe",
        matching_methods="mai",
        device=args.device,
        layer=args.layer,
    )
    result = {
        "schemaVersion": 1,
        "provenance": {
            "tool": "simalign",
            "toolVersion": getattr(simalign, "__version__", "0.4"),
            "modelPath": args.model,
            "device": args.device,
            "layer": args.layer,
            "method": "inter_local_monotonic_itermax_guarded_mwmf_then_cross_variant_inter",
            "alignmentDirection": "canonical_word_gloss_english_to_canonical_translation_english",
        },
        "verses": {},
    }
    for verse in request.get("verses", []):
        source_tokens = []
        source_owners = []
        for owner, word in enumerate(verse.get("words", [])):
            for token in lexemes(alignment_gloss(word.get("english", ""))):
                source_tokens.append(token)
                source_owners.append(owner)
        verse_result = {}
        variant_states = {}
        for variant in verse.get("variants", []):
            target_tokens = lexemes(variant.get("english", ""))
            alignments = aligner.get_word_aligns(source_tokens, target_tokens)

            def accepted_owners(pairs, content_only=False):
                owners_by_target = {}
                for source_index, target_index in pairs:
                    source_token = source_tokens[source_index]
                    target_token = target_tokens[target_index]
                    target_is_content = target_token not in FUNCTION_WORDS and target_token not in PRONOUNS
                    source_is_content = source_token not in FUNCTION_WORDS and source_token not in PRONOUNS
                    if target_is_content != source_is_content:
                        continue
                    if content_only and (not target_is_content or not source_is_content):
                        continue
                    owners_by_target.setdefault(target_index, set()).add(source_owners[source_index])
                return {
                    target_index: next(iter(owners))
                    for target_index, owners in owners_by_target.items()
                    if len(owners) == 1
                }

            mutual = accepted_owners(alignments.get("inter", []))
            itermax = accepted_owners(alignments.get("itermax", []), content_only=True)
            evidence = [[target_index, owner, "inter"] for target_index, owner in sorted(mutual.items())]
            accepted = dict(mutual)
            # Itermax adds useful contextual recall, but at an open edge it can
            # force an unrelated leftover token onto a missing Arabic owner.
            # Accept paraphrases only when adjacent stronger anchors place the
            # candidate in a small, monotonic local window. This admits genuine
            # contextual renderings such as “the-returning” -> “Accepting [of
            # Repentance]” while rejecting an out-of-order edge pairing such as
            # “Recall” -> “Indeed”.
            for target_index, owner in sorted(itermax.items()):
                if target_index in accepted:
                    continue
                source_matches = [
                    source_tokens[source_index]
                    for source_index, candidate_target in alignments.get("itermax", [])
                    if candidate_target == target_index and source_owners[source_index] == owner
                ]
                exact_surface = target_tokens[target_index] in source_matches
                left_indices = [index for index in accepted if index < target_index]
                right_indices = [index for index in accepted if index > target_index]
                left_owner = accepted[max(left_indices)] if left_indices else None
                right_owner = accepted[min(right_indices)] if right_indices else None
                locally_bracketed = (
                    left_owner is not None
                    and right_owner is not None
                    and left_owner <= owner <= right_owner
                    and right_owner - left_owner <= 2
                )
                if not exact_surface and not locally_bracketed:
                    continue
                method = "itermax_content_exact" if exact_surface else "itermax_content_local_monotonic"
                evidence.append([target_index, owner, method])
                accepted[target_index] = owner
            accepted_content_owners = {
                owner for target_index, owner in accepted.items()
                if target_tokens[target_index] not in FUNCTION_WORDS and target_tokens[target_index] not in PRONOUNS
            }
            mwmf_candidates = accepted_owners(alignments.get("mwmf", []), content_only=True)
            # Maximum-weight matching is useful for paraphrases such as
            # “people” -> “mankind”, but it is not trusted globally because it
            # always tries to pair words.  Admit it only to fill the sole
            # missing canonical owner between two stronger, ordered anchors.
            for target_index, owner in sorted(mwmf_candidates.items()):
                if target_index in accepted or owner in accepted_content_owners:
                    continue
                left = [
                    accepted[index] for index in accepted
                    if index < target_index and accepted[index] < owner
                ]
                right = [
                    accepted[index] for index in accepted
                    if index > target_index and accepted[index] > owner
                ]
                if not left or not right:
                    continue
                left_owner = max(left)
                right_owner = min(right)
                single_owner_gap = right_owner - left_owner == 2 and owner == left_owner + 1
                local_modifier_reversal = right_owner == left_owner and owner == left_owner + 1
                if not single_owner_gap and not local_modifier_reversal:
                    continue
                method = "mwmf_single_owner_gap" if single_owner_gap else "mwmf_local_modifier_reversal"
                evidence.append([target_index, owner, method])
                accepted[target_index] = owner
                accepted_content_owners.add(owner)
            evidence.sort(key=lambda item: item[0])
            verse_result[variant["name"]] = {
                "tokens": target_tokens,
                "evidence": evidence,
                "mutualPairCount": len(alignments.get("inter", [])),
                "itermaxPairCount": len(alignments.get("itermax", [])),
                "acceptedTokenOwners": len(evidence),
            }
            variant_states[variant["name"]] = {
                "tokens": target_tokens,
                "owners": {target_index: owner for target_index, owner, _method in evidence},
            }

        # A literal canonical edition can disambiguate a fluent edition without
        # adding a hand-maintained synonym rule. Transfer only mutual
        # cross-edition alignments from an already owned donor token to an
        # otherwise unowned content token (for example “open enemy” ->
        # “evident enemy”).
        for target_name, target_state in variant_states.items():
            target_evidence = verse_result[target_name]["evidence"]
            target_owners = target_state["owners"]
            proposed = {}
            for source_name, source_state in variant_states.items():
                if source_name == target_name:
                    continue
                cross = aligner.get_word_aligns(source_state["tokens"], target_state["tokens"])
                for source_index, target_index in cross.get("inter", []):
                    if target_index in target_owners or source_index not in source_state["owners"]:
                        continue
                    target_token = target_state["tokens"][target_index]
                    if target_token in FUNCTION_WORDS or target_token in PRONOUNS:
                        continue
                    proposed.setdefault(target_index, set()).add(source_state["owners"][source_index])
            for target_index, candidate_owners in sorted(proposed.items()):
                if len(candidate_owners) != 1:
                    continue
                owner = next(iter(candidate_owners))
                target_evidence.append([target_index, owner, "cross_variant_inter"])
                target_owners[target_index] = owner
            target_evidence.sort(key=lambda item: item[0])
            verse_result[target_name]["acceptedTokenOwners"] = len(target_evidence)
        result["verses"][verse["verseKey"]] = verse_result
    json.dump(result, sys.stdout, ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
